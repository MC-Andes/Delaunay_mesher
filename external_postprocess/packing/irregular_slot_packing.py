"""Inicialización 3D certificada por capas y continuación residual exacta.

La ruta primaria usa capas Y y MaxRects X-Z. Ante agotamiento certificado,
congela todas las capas inferiores, revierte la capa terminal y reconstruye el
espacio libre restando cada ``slot`` congelado de todas las cajas que intersecta.
Las cajas libres pueden solaparse, pero ninguna contiene volumen ocupado; la
continuación coloca una sola vez las partículas revertidas y no colocadas.

El módulo sólo construye un estado inicial certificado. No mueve partículas
mediante física, no optimiza penetraciones y no modifica ni escala geometrías.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from itertools import permutations
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .base import box_bounds as _normalize_box_bounds


_EPS = 64.0 * np.finfo(float).eps
_MEB_STRATEGY = "deterministic_maximal_empty_boxes_3d"
_MEB_FREE_SPACE_RULE = (
    "subtract_each_slot_from_all_intersecting_free_boxes_then_prune_contained"
)
_MEB_PARTICLE_ORDER = (
    "descending_minimum_oriented_slot_volume_then_longest_then_shortest"
)
_MEB_FIT_SCORE = (
    "best_short_side_then_free_volume_waste_then_middle_and_long_residual"
)
_MEB_ORIENTATION_SUBSET = (
    "six_proper_axis_permutations_for_vertices_or_all_precomputed_extents"
)
_GLOBAL_LAYERS_STRATEGY = "deterministic_global_layers_maxrect"
_TERMINAL_LAYER_CONTINUATION_STRATEGY = (
    "deterministic_terminal_layer_exact_continuation"
)
_CERTIFIED_PORTFOLIO_ORDER = (
    _GLOBAL_LAYERS_STRATEGY,
    _TERMINAL_LAYER_CONTINUATION_STRATEGY,
)
_CERTIFIED_PORTFOLIO_POLICY = (
    "one_global_layers_maxrect_then_one_terminal_layer_exact_continuation_"
    "after_certified_layer_exhaustion"
)
_GLOBAL_LAYER_CORNER_POLICY = (
    "lower_xz_corner_with_height_slack_first_layer_candidate"
)
_FROZEN_RECONSTRUCTION_ORDER = "original_deterministic_layer_placement_order"
_FORBIDDEN_SLOT_GATE_RESCUE_KEY_TOKENS = (
    "guillotine",
    "restart",
    "retry",
    "rescue",
    "fallback",
    "pybullet",
    "sqp",
    "sat",
)


class IrregularSlotPackingError(ValueError):
    """Indica entrada inválida o agotamiento estructural del empaque certificado."""

    def __init__(
        self,
        message: str,
        *,
        report: Mapping[str, Any] | None = None,
        partial_state: _LayerPackingPartialState | None = None,
    ):
        super().__init__(message)
        self.report = dict(report or {})
        self._partial_state = partial_state


def _readonly_vector(value: object, name: str, *, positive: bool = False) -> np.ndarray:
    result = np.array(value, dtype=float, copy=True)
    if result.shape != (3,):
        raise IrregularSlotPackingError(f"{name} must contain exactly three values")
    if not np.all(np.isfinite(result)):
        raise IrregularSlotPackingError(f"{name} must be finite")
    if positive and np.any(result <= 0.0):
        raise IrregularSlotPackingError(f"{name} must be strictly positive")
    result.setflags(write=False)
    return result


def _readonly_orientation(value: object) -> np.ndarray:
    result = np.array(value, dtype=float, copy=True)
    if result.shape != (3, 3) or not np.all(np.isfinite(result)):
        raise IrregularSlotPackingError("orientation must be a finite 3x3 matrix")
    if not np.allclose(result.T @ result, np.eye(3), rtol=0.0, atol=2.0e-10):
        raise IrregularSlotPackingError("orientation must be orthonormal")
    if not math.isclose(float(np.linalg.det(result)), 1.0, rel_tol=0.0, abs_tol=2.0e-10):
        raise IrregularSlotPackingError("orientation must be a proper rotation")
    result.setflags(write=False)
    return result


@dataclass(frozen=True, eq=False)
class OrientedExtent:
    """AABB de una forma local después de aplicar ``orientation``.

    ``extents`` contiene los tres largos completos. ``center_offset`` es el
    centro de esa AABB en coordenadas rotadas, medido desde el origen local del
    grano. Para cajas centradas puede omitirse.
    """

    orientation: np.ndarray
    extents: np.ndarray
    center_offset: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self) -> None:
        object.__setattr__(self, "orientation", _readonly_orientation(self.orientation))
        object.__setattr__(
            self,
            "extents",
            _readonly_vector(self.extents, "extents", positive=True),
        )
        object.__setattr__(
            self,
            "center_offset",
            _readonly_vector(self.center_offset, "center_offset"),
        )


@dataclass(frozen=True, eq=False)
class IrregularSlotRequest:
    """Solicitud para un grano, definida por vértices o AABB orientadas.

    Debe proporcionarse exactamente una de ``vertices`` y
    ``oriented_extents``. Los vértices se interpretan en el sistema local del
    grano; no se recentran ni se alteran.
    """

    particle_id: int | str
    vertices: np.ndarray | None = None
    facets: tuple[tuple[int, ...], ...] = ()
    oriented_extents: tuple[OrientedExtent, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.particle_id, bool) or not isinstance(
            self.particle_id, (int, str, np.integer)
        ):
            raise IrregularSlotPackingError("particle_id must be an integer or string")
        if isinstance(self.particle_id, str) and not self.particle_id:
            raise IrregularSlotPackingError("particle_id cannot be empty")
        if isinstance(self.particle_id, np.integer):
            object.__setattr__(self, "particle_id", int(self.particle_id))

        extents = tuple(_coerce_oriented_extent(item) for item in self.oriented_extents)
        has_vertices = self.vertices is not None
        if has_vertices == bool(extents):
            raise IrregularSlotPackingError(
                "provide exactly one of vertices and oriented_extents"
            )
        if has_vertices:
            vertices = np.array(self.vertices, dtype=float, copy=True)
            if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4:
                raise IrregularSlotPackingError("vertices must be an (n, 3) array with n >= 4")
            if not np.all(np.isfinite(vertices)):
                raise IrregularSlotPackingError("vertices must be finite")
            centered = vertices - np.mean(vertices, axis=0)
            if np.linalg.matrix_rank(centered, tol=_EPS * max(1.0, float(np.max(np.abs(centered))))) < 3:
                raise IrregularSlotPackingError("vertices must span three dimensions")
            vertices.setflags(write=False)
            object.__setattr__(self, "vertices", vertices)
            facets: list[tuple[int, ...]] = []
            for raw_face in self.facets:
                face = tuple(int(index) for index in raw_face)
                if len(face) < 3:
                    raise IrregularSlotPackingError("each facet must contain at least three vertices")
                if any(index < 0 or index >= len(vertices) for index in face):
                    raise IrregularSlotPackingError("facet index out of range")
                facets.append(face)
            object.__setattr__(self, "facets", tuple(facets))
        elif self.facets:
            raise IrregularSlotPackingError("facets require vertices")
        object.__setattr__(self, "oriented_extents", extents)


@dataclass(frozen=True, eq=False)
class IrregularSlotPlacement:
    """Transformación rígida y certificado AABB de un grano."""

    particle_id: int | str
    translation: np.ndarray
    orientation: np.ndarray
    aabb_lower: np.ndarray
    aabb_upper: np.ndarray
    slot_lower: np.ndarray
    slot_upper: np.ndarray
    orientation_index: int

    def __post_init__(self) -> None:
        for name in (
            "translation",
            "aabb_lower",
            "aabb_upper",
            "slot_lower",
            "slot_upper",
        ):
            object.__setattr__(self, name, _readonly_vector(getattr(self, name), name))
        object.__setattr__(self, "orientation", _readonly_orientation(self.orientation))
        if np.any(self.aabb_upper <= self.aabb_lower):
            raise IrregularSlotPackingError("placed AABB must have positive extents")
        if np.any(self.slot_upper <= self.slot_lower):
            raise IrregularSlotPackingError("slot must have positive extents")
        if np.any(self.aabb_lower < self.slot_lower - _EPS) or np.any(
            self.aabb_upper > self.slot_upper + _EPS
        ):
            raise IrregularSlotPackingError("placed AABB is outside its slot")

    @property
    def position(self) -> np.ndarray:
        """Alias de ``translation`` para consumidores de estados rígidos."""

        return self.translation


@dataclass(frozen=True)
class IrregularSlotPackingResult:
    placements: tuple[IrregularSlotPlacement, ...]
    report: Mapping[str, Any]

    @property
    def positions(self) -> np.ndarray:
        result = np.asarray([item.translation for item in self.placements], dtype=float)
        result.setflags(write=False)
        return result

    @property
    def orientations(self) -> np.ndarray:
        result = np.asarray([item.orientation for item in self.placements], dtype=float)
        result.setflags(write=False)
        return result


@dataclass(frozen=True)
class _FreeBox:
    lower: np.ndarray
    upper: np.ndarray

    @property
    def lengths(self) -> np.ndarray:
        return self.upper - self.lower

    @property
    def volume(self) -> float:
        return math.prod(float(value) for value in self.lengths)


@dataclass(frozen=True)
class _FreeRectangle:
    """Rectángulo libre XZ; varios rectángulos pueden solaparse entre sí."""

    lower: np.ndarray
    upper: np.ndarray

    @property
    def lengths(self) -> np.ndarray:
        return self.upper - self.lower

    @property
    def area(self) -> float:
        return math.prod(float(value) for value in self.lengths)


@dataclass
class _Layer:
    """Capa Y y representación MaxRects de su región libre XZ."""

    lower: float
    height: float
    free_rectangles: list[_FreeRectangle]


_PARTIAL_STATE_AUTHORITY = object()


@dataclass(frozen=True)
class _LayerPackingPartialState:
    """Estado interno que liga el agotamiento a las colocaciones ya calculadas."""

    authority: object
    requests: tuple[IrregularSlotRequest, ...]
    ranked: tuple[IrregularSlotRequest, ...]
    candidate_map: Mapping[str, tuple[OrientedExtent, ...]]
    packing_indices: Mapping[str, tuple[int, ...]]
    placements: tuple[IrregularSlotPlacement, ...]
    layer_bounds: tuple[tuple[float, float], ...]
    box_lower: np.ndarray
    box_upper: np.ndarray
    slot_region_lower: np.ndarray
    slot_region_upper: np.ndarray
    separation: float
    tolerance: float
    coordinate_roundoff_tolerance: float
    split_tolerance: float
    orientation_candidates: int
    minimum_requested_volume: float
    failure_report: Mapping[str, Any]


def _coerce_oriented_extent(item: object) -> OrientedExtent:
    if isinstance(item, OrientedExtent):
        return item
    if isinstance(item, Mapping):
        try:
            return OrientedExtent(
                orientation=np.asarray(item["orientation"], dtype=float),
                extents=np.asarray(item["extents"], dtype=float),
                center_offset=np.asarray(item.get("center_offset", np.zeros(3)), dtype=float),
            )
        except KeyError as exc:
            raise IrregularSlotPackingError(
                "oriented extent mappings require orientation and extents"
            ) from exc
    raise IrregularSlotPackingError("oriented_extents must contain OrientedExtent values")


def _field(item: object, name: str, default: object = None) -> object:
    if isinstance(item, Mapping):
        return item.get(name, default)
    return getattr(item, name, default)


def _coerce_request(item: object, ordinal: int) -> IrregularSlotRequest:
    if isinstance(item, IrregularSlotRequest):
        return item
    if isinstance(item, np.ndarray):
        return IrregularSlotRequest(ordinal, vertices=item)
    particle_id = _field(item, "particle_id", ordinal)
    vertices = _field(item, "vertices")
    facets = _field(item, "facets", ())
    oriented_extents = _field(item, "oriented_extents", ())
    return IrregularSlotRequest(
        particle_id=particle_id,  # type: ignore[arg-type]
        vertices=None if vertices is None else np.asarray(vertices, dtype=float),
        facets=tuple(tuple(int(index) for index in face) for face in facets),  # type: ignore[arg-type]
        oriented_extents=tuple(oriented_extents),  # type: ignore[arg-type]
    )


def _box_bounds(box: object) -> tuple[np.ndarray, np.ndarray]:
    """Normaliza exactamente el contrato de caja compartido por los backends."""

    try:
        lower, upper = _normalize_box_bounds(box, 3)
    except (TypeError, ValueError) as exc:
        raise IrregularSlotPackingError(str(exc)) from exc
    lower.setflags(write=False)
    upper.setflags(write=False)
    return lower, upper


def _box_lengths(box: object) -> np.ndarray:
    lower, upper = _box_bounds(box)
    lengths = np.array(upper - lower, copy=True)
    lengths.setflags(write=False)
    return lengths


def _stable_id_key(particle_id: int | str) -> str:
    return json.dumps(
        ["integer", int(particle_id)]
        if isinstance(particle_id, (int, np.integer))
        else ["string", particle_id],
        ensure_ascii=True,
        separators=(",", ":"),
    )


def _meb_particle_order_key(particle_id: int | str) -> tuple[int, int | str]:
    """Orden total del prototipo: enteros numéricos antes que cadenas."""

    if isinstance(particle_id, (int, np.integer)) and not isinstance(
        particle_id, bool
    ):
        return 0, int(particle_id)
    return 1, str(particle_id)


def _reported_vector3(value: object) -> np.ndarray | None:
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if result.shape != (3,) or not np.all(np.isfinite(result)):
        return None
    return result


def _forbidden_slot_gate_rescue_paths(gate: Mapping[object, object]) -> tuple[str, ...]:
    """Localiza claves de rescate en cualquier nivel del reporte del gate."""

    paths: list[str] = []
    visited: set[int] = set()

    def visit(value: object, path: str) -> None:
        if isinstance(value, Mapping):
            identity = id(value)
            if identity in visited:
                return
            visited.add(identity)
            for key, nested in value.items():
                key_text = str(key)
                nested_path = f"{path}.{key_text}"
                if any(
                    token in key_text.lower()
                    for token in _FORBIDDEN_SLOT_GATE_RESCUE_KEY_TOKENS
                ):
                    paths.append(nested_path)
                visit(nested, nested_path)
            return
        if isinstance(value, (list, tuple)):
            identity = id(value)
            if identity in visited:
                return
            visited.add(identity)
            for index, nested in enumerate(value):
                visit(nested, f"{path}[{index}]")

    visit(gate, "slot_capacity_gate")
    return tuple(sorted(set(paths)))


def maximal_empty_boxes_certificate_problems(
    initialization: object,
    *,
    particle_count: object,
    seed: object,
    box_lower: object,
    box_upper: object,
    separation: object,
    tolerance: object,
) -> tuple[str, ...]:
    """Devuelve divergencias del certificado MEB 3D de cierre seguro."""

    problems: list[str] = []
    if not isinstance(initialization, Mapping):
        return ("initialization is not a mapping",)
    gate = initialization.get("slot_capacity_gate")
    if not isinstance(gate, Mapping):
        return ("slot_capacity_gate is missing or is not a mapping",)

    count_valid = (
        isinstance(particle_count, (int, np.integer))
        and not isinstance(particle_count, bool)
        and int(particle_count) > 0
    )
    seed_valid = isinstance(seed, (int, np.integer)) and not isinstance(seed, bool)
    expected_lower = _reported_vector3(box_lower)
    expected_upper = _reported_vector3(box_upper)
    bounds_valid = bool(
        expected_lower is not None
        and expected_upper is not None
        and np.all(expected_upper > expected_lower)
    )
    separation_valid = (
        isinstance(separation, (int, float, np.number))
        and not isinstance(separation, bool)
        and math.isfinite(float(separation))
        and float(separation) >= 0.0
    )
    tolerance_valid = (
        isinstance(tolerance, (int, float, np.number))
        and not isinstance(tolerance, bool)
        and math.isfinite(float(tolerance))
        and float(tolerance) >= 0.0
    )
    for valid, message in (
        (count_valid, "top-level particle_count is invalid"),
        (seed_valid, "top-level seed is invalid"),
        (bounds_valid, "top-level box bounds are invalid"),
        (separation_valid, "top-level separation is invalid"),
        (tolerance_valid, "top-level tolerance is invalid"),
    ):
        if not valid:
            problems.append(message)

    if gate.get("valid") is not True:
        problems.append("slot_capacity_gate.valid is not true")
    if gate.get("strategy") != _MEB_STRATEGY:
        problems.append("slot_capacity_gate.strategy changed")
    if gate.get("dimension") != 3:
        problems.append("slot_capacity_gate.dimension is not 3")
    if not count_valid or gate.get("particle_count") != int(particle_count):
        problems.append("slot_capacity_gate.particle_count differs")
    if not seed_valid or gate.get("seed") != int(seed):
        problems.append("slot_capacity_gate.seed differs")
    if initialization.get("placement_seed") != seed:
        problems.append("initialization placement_seed differs")
    if initialization.get("sat_separated_growth") is not None:
        problems.append("sat_separated_growth fallback is not null")

    gate_lower = _reported_vector3(gate.get("box_lower"))
    gate_upper = _reported_vector3(gate.get("box_upper"))
    gate_slot_lower = _reported_vector3(gate.get("slot_region_lower"))
    gate_slot_upper = _reported_vector3(gate.get("slot_region_upper"))
    if not bounds_valid or gate_lower is None or not np.array_equal(
        gate_lower, expected_lower
    ):
        problems.append("slot_capacity_gate.box_lower differs")
    if not bounds_valid or gate_upper is None or not np.array_equal(
        gate_upper, expected_upper
    ):
        problems.append("slot_capacity_gate.box_upper differs")
    if bounds_valid and separation_valid:
        half_separation = 0.5 * float(separation)
        if gate_slot_lower is None or not np.array_equal(
            gate_slot_lower, expected_lower + half_separation
        ):
            problems.append("slot_capacity_gate.slot_region_lower differs")
        if gate_slot_upper is None or not np.array_equal(
            gate_slot_upper, expected_upper - half_separation
        ):
            problems.append("slot_capacity_gate.slot_region_upper differs")
    else:
        problems.append("slot region cannot be certified")

    if not separation_valid or gate.get("separation") != float(separation):
        problems.append("slot_capacity_gate.separation differs")
    if not tolerance_valid or gate.get("tolerance") != float(tolerance):
        problems.append("slot_capacity_gate.tolerance differs")
    for name in (
        "aabb_inside_container",
        "aabb_pairwise_interior_disjoint",
        "deterministic_ordering_by_particle_id",
        "maximal_empty_boxes_capacity_gate",
        "free_boxes_may_overlap",
    ):
        if gate.get(name) is not True:
            problems.append(f"slot_capacity_gate.{name} is not true")
    for name in (
        "certified_pairwise_aabb_separation",
        "certified_wall_clearance",
    ):
        if not separation_valid or gate.get(name) != float(separation):
            problems.append(f"slot_capacity_gate.{name} differs")
    for name, expected in (
        ("free_space_rule", _MEB_FREE_SPACE_RULE),
        ("particle_order", _MEB_PARTICLE_ORDER),
        ("fit_score", _MEB_FIT_SCORE),
        ("orientation_subset", _MEB_ORIENTATION_SUBSET),
    ):
        if gate.get(name) != expected:
            problems.append(f"slot_capacity_gate.{name} changed")

    minimum_intersections = int(particle_count) if count_valid else 1
    for name, minimum in (
        ("remaining_free_box_count", 0),
        ("maximum_free_box_count", 1),
        ("maximum_boxes_intersected_by_one_slot", 1),
        ("cumulative_free_box_intersections", minimum_intersections),
    ):
        value = gate.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or int(value) < minimum
        ):
            problems.append(f"slot_capacity_gate.{name} is invalid")
    return tuple(problems)


def global_layers_maxrect_certificate_problems(
    initialization: object,
    *,
    particle_count: object,
    seed: object,
    box_lower: object,
    box_upper: object,
    separation: object,
    tolerance: object,
) -> tuple[str, ...]:
    """Devuelve divergencias del certificado exitoso de capas/MaxRects.

    El llamador proporciona los campos homólogos del reporte superior. La
    función no confía en literales aislados: liga identidad, dominio, región
    útil, tolerancias y las propiedades geométricas afirmadas por la
    construcción. Cualquier entrada mal formada produce problemas, no una
    excepción, para que CLI y autorización compartan el mismo cierre seguro.
    """

    problems: list[str] = []
    if not isinstance(initialization, Mapping):
        return ("initialization is not a mapping",)
    gate = initialization.get("slot_capacity_gate")
    if not isinstance(gate, Mapping):
        return ("slot_capacity_gate is missing or is not a mapping",)

    expected_count_valid = (
        isinstance(particle_count, (int, np.integer))
        and not isinstance(particle_count, bool)
        and int(particle_count) > 0
    )
    expected_seed_valid = isinstance(seed, (int, np.integer)) and not isinstance(
        seed, bool
    )
    expected_lower = _reported_vector3(box_lower)
    expected_upper = _reported_vector3(box_upper)
    expected_bounds_valid = bool(
        expected_lower is not None
        and expected_upper is not None
        and np.all(expected_upper > expected_lower)
    )
    expected_separation_valid = (
        isinstance(separation, (int, float, np.number))
        and not isinstance(separation, bool)
        and math.isfinite(float(separation))
        and float(separation) >= 0.0
    )
    expected_tolerance_valid = (
        isinstance(tolerance, (int, float, np.number))
        and not isinstance(tolerance, bool)
        and math.isfinite(float(tolerance))
        and float(tolerance) >= 0.0
    )
    if not expected_count_valid:
        problems.append("top-level particle_count is invalid")
    if not expected_seed_valid:
        problems.append("top-level seed is invalid")
    if not expected_bounds_valid:
        problems.append("top-level box bounds are invalid")
    if not expected_separation_valid:
        problems.append("top-level separation is invalid")
    if not expected_tolerance_valid:
        problems.append("top-level tolerance is invalid")

    if gate.get("valid") is not True:
        problems.append("slot_capacity_gate.valid is not true")
    strategy = gate.get("strategy")
    if strategy != _GLOBAL_LAYERS_STRATEGY:
        problems.append("slot_capacity_gate.strategy changed")
    if gate.get("dimension") != 3:
        problems.append("slot_capacity_gate.dimension is not 3")
    if not expected_count_valid or gate.get("particle_count") != int(particle_count):
        problems.append("slot_capacity_gate.particle_count differs")
    if not expected_seed_valid or gate.get("seed") != int(seed):
        problems.append("slot_capacity_gate.seed differs")
    if initialization.get("placement_seed") != seed:
        problems.append("initialization placement_seed differs")
    if initialization.get("sat_separated_growth") is not None:
        problems.append("sat_separated_growth fallback is not null")

    gate_lower = _reported_vector3(gate.get("box_lower"))
    gate_upper = _reported_vector3(gate.get("box_upper"))
    gate_slot_lower = _reported_vector3(gate.get("slot_region_lower"))
    gate_slot_upper = _reported_vector3(gate.get("slot_region_upper"))
    if not expected_bounds_valid or gate_lower is None or not np.array_equal(
        gate_lower, expected_lower
    ):
        problems.append("slot_capacity_gate.box_lower differs")
    if not expected_bounds_valid or gate_upper is None or not np.array_equal(
        gate_upper, expected_upper
    ):
        problems.append("slot_capacity_gate.box_upper differs")
    if expected_bounds_valid and expected_separation_valid:
        half_separation = 0.5 * float(separation)
        expected_slot_lower = expected_lower + half_separation
        expected_slot_upper = expected_upper - half_separation
        if gate_slot_lower is None or not np.array_equal(
            gate_slot_lower, expected_slot_lower
        ):
            problems.append("slot_capacity_gate.slot_region_lower differs")
        if gate_slot_upper is None or not np.array_equal(
            gate_slot_upper, expected_slot_upper
        ):
            problems.append("slot_capacity_gate.slot_region_upper differs")
    else:
        problems.append("slot region cannot be certified")

    if not expected_separation_valid or gate.get("separation") != float(separation):
        problems.append("slot_capacity_gate.separation differs")
    if not expected_tolerance_valid or gate.get("tolerance") != float(tolerance):
        problems.append("slot_capacity_gate.tolerance differs")
    for name in (
        "aabb_inside_container",
        "aabb_pairwise_interior_disjoint",
        "deterministic_ordering_by_particle_id",
    ):
        if gate.get(name) is not True:
            problems.append(f"slot_capacity_gate.{name} is not true")
    for name in (
        "certified_pairwise_aabb_separation",
        "certified_wall_clearance",
    ):
        if not expected_separation_valid or gate.get(name) != float(separation):
            problems.append(f"slot_capacity_gate.{name} differs")
    if strategy == _GLOBAL_LAYERS_STRATEGY:
        if gate.get("maxrect_capacity_gate") is not True:
            problems.append("slot_capacity_gate.maxrect_capacity_gate is not true")
        layer_count = gate.get("layer_count")
        if (
            isinstance(layer_count, bool)
            or not isinstance(layer_count, (int, np.integer))
            or int(layer_count) < 1
        ):
            problems.append("slot_capacity_gate.layer_count is invalid")
        if gate.get("layer_axis") != 1:
            problems.append("slot_capacity_gate.layer_axis is not 1")
        if gate.get("corner_policy") != _GLOBAL_LAYER_CORNER_POLICY:
            problems.append("slot_capacity_gate.corner_policy changed")
        if gate.get("global_dimension_priority") != (
            "descending_minimum_side_then_volume"
        ):
            problems.append("slot_capacity_gate.global_dimension_priority changed")
    return tuple(problems)


def global_layers_maxrect_failure_problems(
    report: object,
    *,
    particle_count: object,
    seed: object,
    box_lower: object,
    box_upper: object,
    separation: object,
    tolerance: object,
) -> tuple[str, ...]:
    """Valida el agotamiento que habilita la única continuación terminal."""

    if not isinstance(report, Mapping):
        return ("preceding certified layer failure is missing",)

    problems: list[str] = []
    expected_count_valid = (
        isinstance(particle_count, (int, np.integer))
        and not isinstance(particle_count, bool)
        and int(particle_count) > 0
    )
    expected_seed_valid = isinstance(seed, (int, np.integer)) and not isinstance(
        seed, bool
    )
    expected_lower = _reported_vector3(box_lower)
    expected_upper = _reported_vector3(box_upper)
    expected_bounds_valid = bool(
        expected_lower is not None
        and expected_upper is not None
        and np.all(expected_upper > expected_lower)
    )
    separation_valid = (
        isinstance(separation, (int, float, np.number))
        and not isinstance(separation, bool)
        and math.isfinite(float(separation))
        and float(separation) >= 0.0
    )
    tolerance_valid = (
        isinstance(tolerance, (int, float, np.number))
        and not isinstance(tolerance, bool)
        and math.isfinite(float(tolerance))
        and float(tolerance) >= 0.0
    )
    if not expected_count_valid:
        problems.append("top-level particle_count is invalid")
    if not expected_seed_valid:
        problems.append("top-level seed is invalid")
    if not expected_bounds_valid:
        problems.append("top-level box bounds are invalid")
    if not separation_valid:
        problems.append("top-level separation is invalid")
    if not tolerance_valid:
        problems.append("top-level tolerance is invalid")

    separation_number = float(separation) if separation_valid else None
    tolerance_number = float(tolerance) if tolerance_valid else None
    expected_slot_lower = (
        None
        if not expected_bounds_valid or separation_number is None
        else expected_lower + 0.5 * separation_number
    )
    expected_slot_upper = (
        None
        if not expected_bounds_valid or separation_number is None
        else expected_upper - 0.5 * separation_number
    )
    report_lower = _reported_vector3(report.get("box_lower"))
    report_upper = _reported_vector3(report.get("box_upper"))
    report_slot_lower = _reported_vector3(report.get("slot_region_lower"))
    report_slot_upper = _reported_vector3(report.get("slot_region_upper"))
    report_count = report.get("particle_count")
    report_seed = report.get("seed")
    for condition, message in (
        (report.get("valid") is False, "preceding layer failure valid is not false"),
        (
            report.get("reason") == "global_layers_maxrect_exhausted",
            "preceding layer failure reason changed",
        ),
        (
            report.get("strategy") == _GLOBAL_LAYERS_STRATEGY,
            "preceding layer failure strategy changed",
        ),
        (report.get("dimension") == 3, "preceding layer failure dimension changed"),
        (
            expected_count_valid
            and isinstance(report_count, (int, np.integer))
            and not isinstance(report_count, bool)
            and int(report_count) == int(particle_count),
            "preceding layer failure particle_count differs",
        ),
        (
            expected_seed_valid
            and isinstance(report_seed, (int, np.integer))
            and not isinstance(report_seed, bool)
            and int(report_seed) == int(seed),
            "preceding layer failure seed differs",
        ),
        (
            expected_bounds_valid
            and report_lower is not None
            and np.array_equal(report_lower, expected_lower),
            "preceding layer failure box_lower differs",
        ),
        (
            expected_bounds_valid
            and report_upper is not None
            and np.array_equal(report_upper, expected_upper),
            "preceding layer failure box_upper differs",
        ),
        (
            expected_slot_lower is not None
            and report_slot_lower is not None
            and np.array_equal(report_slot_lower, expected_slot_lower),
            "preceding layer failure slot_region_lower differs",
        ),
        (
            expected_slot_upper is not None
            and report_slot_upper is not None
            and np.array_equal(report_slot_upper, expected_slot_upper),
            "preceding layer failure slot_region_upper differs",
        ),
        (
            separation_number is not None
            and report.get("separation") == separation_number,
            "preceding layer failure separation differs",
        ),
        (
            tolerance_number is not None
            and report.get("tolerance") == tolerance_number,
            "preceding layer failure tolerance differs",
        ),
        (report.get("layer_axis") == 1, "preceding layer failure axis changed"),
        (
            report.get("corner_policy") == _GLOBAL_LAYER_CORNER_POLICY,
            "preceding layer failure corner policy changed",
        ),
        (
            report.get("global_dimension_priority")
            == "descending_minimum_side_then_volume",
            "preceding layer failure global dimension priority changed",
        ),
        (
            isinstance(report.get("particle_id"), (int, str, np.integer))
            and not isinstance(report.get("particle_id"), bool),
            "preceding layer failure particle_id is invalid",
        ),
    ):
        if not condition:
            problems.append(message)

    integer_values: dict[str, int] = {}
    for name in (
        "rank",
        "placed_count",
        "layer_count",
        "remaining_free_rectangle_count",
    ):
        value = report.get(name)
        minimum = 1 if name in {"rank", "layer_count"} else 0
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or int(value) < minimum
        ):
            problems.append(f"preceding layer failure {name} is invalid")
        else:
            integer_values[name] = int(value)
    rank = integer_values.get("rank")
    placed_count = integer_values.get("placed_count")
    layer_count = integer_values.get("layer_count")
    if rank is not None and placed_count is not None and rank != placed_count + 1:
        problems.append("preceding layer failure rank/placed_count differ")
    if expected_count_valid and rank is not None and rank > int(particle_count):
        problems.append("preceding layer failure rank exceeds particle_count")
    if (
        expected_count_valid
        and placed_count is not None
        and placed_count >= int(particle_count)
    ):
        problems.append("preceding layer failure placed_count is not partial")
    if (
        layer_count is not None
        and placed_count is not None
        and layer_count > placed_count
    ):
        problems.append("preceding layer failure layer_count exceeds placed_count")

    used_height = report.get("used_layer_height")
    remaining_height = report.get("remaining_layer_height")
    expected_height = (
        None
        if expected_slot_lower is None or expected_slot_upper is None
        else float(expected_slot_upper[1] - expected_slot_lower[1])
    )
    height_tolerance = (
        max(tolerance_number, _EPS * max(1.0, expected_height))
        if tolerance_number is not None and expected_height is not None
        else _EPS
    )
    if (
        isinstance(used_height, bool)
        or not isinstance(used_height, (int, float, np.number))
        or not math.isfinite(float(used_height))
        or float(used_height) <= 0.0
        or isinstance(remaining_height, bool)
        or not isinstance(remaining_height, (int, float, np.number))
        or not math.isfinite(float(remaining_height))
        or float(remaining_height) < 0.0
        or expected_height is None
        or not math.isclose(
            float(used_height) + float(remaining_height),
            expected_height,
            rel_tol=0.0,
            abs_tol=height_tolerance,
        )
    ):
        problems.append("preceding layer failure height accounting is invalid")

    slot_region_volume = (
        None
        if expected_slot_lower is None or expected_slot_upper is None
        else math.prod(float(value) for value in expected_slot_upper - expected_slot_lower)
    )
    minimum_volume = report.get("minimum_requested_slot_volume")
    occupied_volume = report.get("occupied_slot_volume_before_failure")
    for name, value, strictly_positive in (
        ("minimum_requested_slot_volume", minimum_volume, True),
        ("occupied_slot_volume_before_failure", occupied_volume, True),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float, np.number))
            or not math.isfinite(float(value))
            or (float(value) <= 0.0 if strictly_positive else float(value) < 0.0)
            or slot_region_volume is None
            or float(value) > slot_region_volume + height_tolerance
        ):
            problems.append(f"preceding layer failure {name} is invalid")
    return tuple(problems)


def terminal_layer_exact_continuation_certificate_problems(
    initialization: object,
    *,
    particle_count: object,
    seed: object,
    box_lower: object,
    box_upper: object,
    separation: object,
    tolerance: object,
) -> tuple[str, ...]:
    """Valida geometría, contabilidad e identidad de la continuación terminal."""

    if not isinstance(initialization, Mapping):
        return ("initialization is not a mapping",)
    gate = initialization.get("slot_capacity_gate")
    if not isinstance(gate, Mapping):
        return ("slot_capacity_gate is missing or is not a mapping",)

    synthetic_gate = dict(gate)
    synthetic_gate["strategy"] = _MEB_STRATEGY
    synthetic_gate["maximal_empty_boxes_capacity_gate"] = True
    synthetic_initialization = dict(initialization)
    synthetic_initialization["slot_capacity_gate"] = synthetic_gate
    problems = list(
        maximal_empty_boxes_certificate_problems(
            synthetic_initialization,
            particle_count=particle_count,
            seed=seed,
            box_lower=box_lower,
            box_upper=box_upper,
            separation=separation,
            tolerance=tolerance,
        )
    )

    if gate.get("strategy") != _TERMINAL_LAYER_CONTINUATION_STRATEGY:
        problems.append("slot_capacity_gate.strategy changed")
    for name in (
        "terminal_layer_selected_by_maximum_lower",
        "frozen_placements_preserved",
        "exact_free_space_reconstruction",
        "residual_component_pruning",
        "terminal_layer_exact_continuation_capacity_gate",
    ):
        if gate.get(name) is not True:
            problems.append(f"slot_capacity_gate.{name} is not true")
    if gate.get("frozen_reconstruction_order") != _FROZEN_RECONSTRUCTION_ORDER:
        problems.append("slot_capacity_gate.frozen_reconstruction_order changed")

    counts: dict[str, int] = {}
    for name, minimum in (
        ("frozen_placement_count", 1),
        ("rolled_back_placement_count", 1),
        ("residual_particle_count", 1),
        ("continuation_free_box_count", 1),
    ):
        value = gate.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or int(value) < minimum
        ):
            problems.append(f"slot_capacity_gate.{name} is invalid")
        else:
            counts[name] = int(value)

    preceding = gate.get("preceding_certified_layer_failure")
    preceding_placed = preceding.get("placed_count") if isinstance(preceding, Mapping) else None
    frozen_count = counts.get("frozen_placement_count")
    rolled_count = counts.get("rolled_back_placement_count")
    residual_count = counts.get("residual_particle_count")
    count_valid = (
        isinstance(particle_count, (int, np.integer))
        and not isinstance(particle_count, bool)
        and int(particle_count) > 0
    )
    if (
        frozen_count is None
        or rolled_count is None
        or isinstance(preceding_placed, bool)
        or not isinstance(preceding_placed, (int, np.integer))
        or frozen_count + rolled_count != int(preceding_placed)
    ):
        problems.append("terminal layer frozen/rolled accounting differs")
    if (
        frozen_count is None
        or residual_count is None
        or not count_valid
        or residual_count != int(particle_count) - frozen_count
    ):
        problems.append("terminal layer residual accounting differs")
    if residual_count is not None and rolled_count is not None and residual_count <= rolled_count:
        problems.append("terminal layer residual does not include the unplaced tail")

    digest = gate.get("frozen_placements_sha256")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        problems.append("slot_capacity_gate.frozen_placements_sha256 is invalid")

    terminal_values: dict[str, float] = {}
    for name in (
        "terminal_layer_lower",
        "terminal_layer_upper",
        "terminal_layer_height",
    ):
        value = gate.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float, np.number))
            or not math.isfinite(float(value))
        ):
            problems.append(f"slot_capacity_gate.{name} is invalid")
        else:
            terminal_values[name] = float(value)

    lower = terminal_values.get("terminal_layer_lower")
    upper = terminal_values.get("terminal_layer_upper")
    height = terminal_values.get("terminal_layer_height")
    expected_lower = _reported_vector3(box_lower)
    expected_upper = _reported_vector3(box_upper)
    separation_valid = (
        isinstance(separation, (int, float, np.number))
        and not isinstance(separation, bool)
        and math.isfinite(float(separation))
        and float(separation) >= 0.0
    )
    tolerance_valid = (
        isinstance(tolerance, (int, float, np.number))
        and not isinstance(tolerance, bool)
        and math.isfinite(float(tolerance))
        and float(tolerance) >= 0.0
    )
    scale = 1.0
    if expected_lower is not None and expected_upper is not None:
        scale = max(
            scale,
            float(np.max(np.abs(expected_lower))),
            float(np.max(np.abs(expected_upper))),
        )
    bound_tolerance = max(
        float(tolerance) if tolerance_valid else 0.0,
        _EPS * scale,
    )
    slot_lower_y = (
        None
        if expected_lower is None or not separation_valid
        else float(expected_lower[1]) + 0.5 * float(separation)
    )
    slot_upper_y = (
        None
        if expected_upper is None or not separation_valid
        else float(expected_upper[1]) - 0.5 * float(separation)
    )
    preceding_used_height = (
        preceding.get("used_layer_height") if isinstance(preceding, Mapping) else None
    )
    bounds_coherent = bool(
        lower is not None
        and upper is not None
        and height is not None
        and height > 0.0
        and math.isclose(
            upper - lower,
            height,
            rel_tol=0.0,
            abs_tol=bound_tolerance,
        )
        and slot_lower_y is not None
        and slot_upper_y is not None
        and lower >= slot_lower_y - bound_tolerance
        and upper <= slot_upper_y + bound_tolerance
        and isinstance(preceding_used_height, (int, float, np.number))
        and not isinstance(preceding_used_height, bool)
        and math.isfinite(float(preceding_used_height))
        and math.isclose(
            upper,
            slot_lower_y + float(preceding_used_height),
            rel_tol=0.0,
            abs_tol=bound_tolerance,
        )
    )
    if not bounds_coherent:
        problems.append("terminal layer bounds are inconsistent")
    return tuple(problems)


def certified_slot_portfolio_problems(
    initialization: object,
    *,
    particle_count: object,
    seed: object,
    box_lower: object,
    box_upper: object,
    separation: object,
    tolerance: object,
) -> tuple[str, ...]:
    """Valida la ruta productiva acotada y el certificado de su ganador.

    El portafolio tiene exactamente dos miembros y nunca los repite. La
    continuación terminal es autorizable sólo si conserva el agotamiento
    estructural de la pasada precedente, ligado al mismo caso y dominio.
    """

    if not isinstance(initialization, Mapping):
        return ("initialization is not a mapping",)
    gate = initialization.get("slot_capacity_gate")
    if not isinstance(gate, Mapping):
        return ("slot_capacity_gate is missing or is not a mapping",)

    problems: list[str] = []
    strategy = gate.get("strategy")
    if initialization.get("strategy") != strategy:
        problems.append("initialization strategy differs from slot capacity gate")
    if gate.get("portfolio_order") != list(_CERTIFIED_PORTFOLIO_ORDER):
        problems.append("slot_capacity_gate.portfolio_order changed")
    if gate.get("portfolio_policy") != _CERTIFIED_PORTFOLIO_POLICY:
        problems.append("slot_capacity_gate.portfolio_policy changed")
    if gate.get("selected_strategy") != strategy:
        problems.append("slot_capacity_gate.selected_strategy differs")
    if gate.get("generated_orientation_candidate_count") != 24:
        problems.append(
            "slot_capacity_gate.generated_orientation_candidate_count is not 24"
        )

    attempt_count = gate.get("structural_attempt_count")
    if initialization.get("structural_attempt_count") != attempt_count:
        problems.append("initialization structural_attempt_count differs")
    executed_restarts = initialization.get("executed_restart_count")
    if (
        isinstance(executed_restarts, bool)
        or not isinstance(executed_restarts, (int, np.integer))
        or int(executed_restarts) != 0
    ):
        problems.append("initialization executed_restart_count is not zero")
    forbidden_gate_paths = _forbidden_slot_gate_rescue_paths(gate)
    if forbidden_gate_paths:
        problems.append(
            "slot_capacity_gate contains forbidden rescue keys: "
            + ", ".join(forbidden_gate_paths)
        )
    preceding = gate.get("preceding_certified_layer_failure")
    if strategy == _GLOBAL_LAYERS_STRATEGY:
        if (
            isinstance(attempt_count, bool)
            or not isinstance(attempt_count, (int, np.integer))
            or int(attempt_count) != 1
        ):
            problems.append("slot_capacity_gate.structural_attempt_count is not 1")
        if preceding is not None:
            problems.append("successful layer route has a preceding failure")
        problems.extend(
            global_layers_maxrect_certificate_problems(
                initialization,
                particle_count=particle_count,
                seed=seed,
                box_lower=box_lower,
                box_upper=box_upper,
                separation=separation,
                tolerance=tolerance,
            )
        )
        return tuple(problems)

    if strategy != _TERMINAL_LAYER_CONTINUATION_STRATEGY:
        problems.append("slot_capacity_gate.strategy is not approved")
        return tuple(problems)

    if (
        isinstance(attempt_count, bool)
        or not isinstance(attempt_count, (int, np.integer))
        or int(attempt_count) != 2
    ):
        problems.append("slot_capacity_gate.structural_attempt_count is not 2")
    problems.extend(
        terminal_layer_exact_continuation_certificate_problems(
            initialization,
            particle_count=particle_count,
            seed=seed,
            box_lower=box_lower,
            box_upper=box_upper,
            separation=separation,
            tolerance=tolerance,
        )
    )
    problems.extend(
        global_layers_maxrect_failure_problems(
            preceding,
            particle_count=particle_count,
            seed=seed,
            box_lower=box_lower,
            box_upper=box_upper,
            separation=separation,
            tolerance=tolerance,
        )
    )
    return tuple(problems)


def _subseed(seed: int, namespace: str, particle_id: int | str) -> int:
    encoded = json.dumps(
        [int(seed), namespace, _stable_id_key(particle_id)],
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("ascii")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big", signed=False)


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    quaternion = rng.normal(size=4)
    norm = float(np.linalg.norm(quaternion))
    if norm <= _EPS:
        quaternion = np.array([1.0, 0.0, 0.0, 0.0])
    else:
        quaternion /= norm
    w, x, y, z = quaternion
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _extent_for_orientation(vertices: np.ndarray, orientation: np.ndarray) -> OrientedExtent:
    rotated = vertices @ orientation.T
    lower = np.min(rotated, axis=0)
    upper = np.max(rotated, axis=0)
    return OrientedExtent(
        orientation=orientation,
        extents=upper - lower,
        center_offset=(lower + upper) / 2.0,
    )


def _proper_axis_permutations(base: np.ndarray) -> tuple[np.ndarray, ...]:
    result: list[np.ndarray] = []
    for order in permutations(range(3)):
        orientation = np.asarray(base[list(order)], dtype=float)
        if float(np.linalg.det(orientation)) < 0.0:
            orientation = np.array(orientation, copy=True)
            orientation[-1] *= -1.0
        result.append(orientation)
    return tuple(result)


def _pca_orientations(vertices: np.ndarray) -> tuple[np.ndarray, ...]:
    centered = vertices - np.mean(vertices, axis=0)
    covariance = centered.T @ centered / float(len(centered))
    _eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    axes = np.array(eigenvectors[:, ::-1].T, copy=True)
    # El signo de un autovector es arbitrario. Esta convención lo fija a partir
    # de su componente de mayor magnitud y evita depender de detalles de LAPACK.
    for axis in range(3):
        pivot = int(np.argmax(np.abs(axes[axis])))
        if axes[axis, pivot] < 0.0:
            axes[axis] *= -1.0
    if float(np.linalg.det(axes)) < 0.0:
        axes[-1] *= -1.0
    return _proper_axis_permutations(axes)


def _facet_edge_orientations(
    vertices: np.ndarray, facets: Sequence[Sequence[int]]
) -> tuple[np.ndarray, ...]:
    """Construye frames propios ``(arista, tangente, normal)`` sin SciPy."""

    result: list[np.ndarray] = []
    for face in facets:
        points = vertices[np.asarray(face, dtype=int)]
        # Newell es estable para caras convexas con más de tres vértices.
        normal = np.sum(np.cross(points, np.roll(points, -1, axis=0)), axis=0)
        normal_norm = float(np.linalg.norm(normal))
        if normal_norm <= _EPS:
            continue
        normal /= normal_norm
        for index in range(len(points)):
            edge = points[(index + 1) % len(points)] - points[index]
            edge = edge - float(np.dot(edge, normal)) * normal
            edge_norm = float(np.linalg.norm(edge))
            if edge_norm <= _EPS:
                continue
            first = edge / edge_norm
            second = np.cross(normal, first)
            second /= np.linalg.norm(second)
            orientation = np.asarray([first, second, normal], dtype=float)
            if float(np.linalg.det(orientation)) < 0.0:
                orientation[1] *= -1.0
            result.extend(_proper_axis_permutations(orientation))
    return tuple(result)


def _geometric_orientations(
    vertices: np.ndarray, facets: Sequence[Sequence[int]]
) -> tuple[np.ndarray, ...]:
    candidates = [*_pca_orientations(vertices), *_facet_edge_orientations(vertices, facets)]
    unique: list[np.ndarray] = []
    keys: set[tuple[float, ...]] = set()
    for orientation in candidates:
        # Redondear sólo sirve para eliminar frames geométricamente repetidos;
        # la matriz original, ortonormal, es la que se devuelve y aplica.
        key = tuple(float(value) for value in np.round(orientation, decimals=12).flat)
        if key in keys:
            continue
        keys.add(key)
        unique.append(orientation)
    return tuple(unique)


def oriented_extents_from_vertices(
    vertices: np.ndarray,
    *,
    seed: int,
    particle_id: int | str,
    candidate_count: int = 24,
    facets: Sequence[Sequence[int]] = (),
) -> tuple[OrientedExtent, ...]:
    """Calcula AABB de orientaciones reproducibles para una malla local.

    La identidad es siempre el primer candidato. Después se priorizan frames
    PCA y, si se proporciona topología, frames definidos por la normal de cada
    cara y sus aristas. El presupuesto restante usa rotaciones uniformes por
    cuaterniones derivadas exclusivamente de ``seed`` e ID.
    """

    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise IrregularSlotPackingError("seed must be an integer")
    if isinstance(candidate_count, bool) or not isinstance(candidate_count, int) or candidate_count < 1:
        raise IrregularSlotPackingError("candidate_count must be a positive integer")
    request = IrregularSlotRequest(
        particle_id,
        vertices=vertices,
        facets=tuple(tuple(int(index) for index in face) for face in facets),
    )
    assert request.vertices is not None
    rng = np.random.default_rng(_subseed(int(seed), "irregular_slot_orientation", particle_id))
    result = [_extent_for_orientation(request.vertices, np.eye(3))]
    if candidate_count == 1:
        return tuple(result)

    random_budget = max(1, candidate_count // 4)
    geometric_budget = max(0, candidate_count - 1 - random_budget)
    geometric = [
        _extent_for_orientation(request.vertices, orientation)
        for orientation in _geometric_orientations(request.vertices, request.facets)
        if not np.allclose(orientation, np.eye(3), rtol=0.0, atol=1.0e-12)
    ]
    geometric.sort(
        key=lambda item: (
            math.prod(float(value) for value in item.extents),
            float(np.max(item.extents)),
            tuple(float(value) for value in np.round(item.extents, decimals=12)),
            tuple(float(value) for value in np.round(item.orientation, decimals=12).flat),
        )
    )
    result.extend(geometric[:geometric_budget])
    while len(result) < candidate_count:
        result.append(_extent_for_orientation(request.vertices, _random_rotation(rng)))
    return tuple(result)


def _rectangle_key(rectangle: _FreeRectangle) -> tuple[float, float, float, float]:
    return (
        float(rectangle.lower[0]),
        float(rectangle.lower[1]),
        float(rectangle.upper[0]),
        float(rectangle.upper[1]),
    )


def _prune_free_rectangles(
    rectangles: Sequence[_FreeRectangle], tolerance: float
) -> list[_FreeRectangle]:
    """Elimina degenerados, duplicados exactos y rectángulos contenidos.

    No se redondean coordenadas. La tolerancia sólo puede eliminar una franja
    libre sub-tolerancia, de modo que la poda es conservadora y nunca crea
    espacio disponible que no existía.
    """

    unique: dict[tuple[float, float, float, float], _FreeRectangle] = {}
    for rectangle in rectangles:
        if np.all(rectangle.lengths > tolerance):
            unique.setdefault(_rectangle_key(rectangle), rectangle)
    ranked = sorted(
        unique.values(),
        key=lambda rectangle: (-rectangle.area, _rectangle_key(rectangle)),
    )
    kept: list[_FreeRectangle] = []
    for rectangle in ranked:
        if any(
            np.all(rectangle.lower >= container.lower - tolerance)
            and np.all(rectangle.upper <= container.upper + tolerance)
            for container in kept
        ):
            continue
        kept.append(rectangle)
    kept.sort(key=_rectangle_key)
    return kept


def _subtract_rectangle(
    free_rectangles: Sequence[_FreeRectangle],
    placed_lower: np.ndarray,
    placed_upper: np.ndarray,
    tolerance: float,
) -> list[_FreeRectangle]:
    """Resta un rectángulo ocupado de la unión MaxRects libre.

    Cada rectángulo libre intersectado produce hasta cuatro restos. Los restos
    pueden solaparse entre sí, pero cada uno está enteramente fuera del nuevo
    slot; esta es la propiedad que certifica las colocaciones posteriores.
    """

    pieces: list[_FreeRectangle] = []
    for rectangle in free_rectangles:
        intersects = bool(
            rectangle.upper[0] > placed_lower[0]
            and placed_upper[0] > rectangle.lower[0]
            and rectangle.upper[1] > placed_lower[1]
            and placed_upper[1] > rectangle.lower[1]
        )
        if not intersects:
            pieces.append(rectangle)
            continue
        if placed_lower[0] - rectangle.lower[0] > tolerance:
            pieces.append(
                _FreeRectangle(
                    np.array(rectangle.lower, copy=True),
                    np.asarray((placed_lower[0], rectangle.upper[1]), dtype=float),
                )
            )
        if rectangle.upper[0] - placed_upper[0] > tolerance:
            pieces.append(
                _FreeRectangle(
                    np.asarray((placed_upper[0], rectangle.lower[1]), dtype=float),
                    np.array(rectangle.upper, copy=True),
                )
            )
        if placed_lower[1] - rectangle.lower[1] > tolerance:
            pieces.append(
                _FreeRectangle(
                    np.array(rectangle.lower, copy=True),
                    np.asarray((rectangle.upper[0], placed_lower[1]), dtype=float),
                )
            )
        if rectangle.upper[1] - placed_upper[1] > tolerance:
            pieces.append(
                _FreeRectangle(
                    np.asarray((rectangle.lower[0], placed_upper[1]), dtype=float),
                    np.array(rectangle.upper, copy=True),
                )
            )
    return _prune_free_rectangles(pieces, tolerance)


def _layer_candidate_indices(
    request: IrregularSlotRequest,
    candidates: Sequence[OrientedExtent],
) -> tuple[int, ...]:
    """Devuelve la familia compacta usada por los empaquetadores certificados.

    Para vértices, los seis candidatos que siguen a la identidad son las
    permutaciones propias del frame geométrico compacto. Evitar los candidatos
    aleatorios de mayor AABB impide que una rotación con peor capacidad domine
    el orden por dimensión difícil. Las solicitudes con AABB precomputadas
    conservan exactamente el conjunto proporcionado por el llamador.
    """

    if request.vertices is not None and len(candidates) >= 7:
        return tuple(range(1, 7))
    return tuple(range(len(candidates)))


def _free_box_key(free_box: _FreeBox) -> tuple[float, ...]:
    return tuple(
        float(value)
        for value in np.concatenate((free_box.lower, free_box.upper))
    )


def _prune_maximal_free_boxes(
    free_boxes: Sequence[_FreeBox],
    *,
    tolerance: float,
    remaining_component_minimum: np.ndarray | None,
) -> list[_FreeBox]:
    """Poda segura de la representación solapante del espacio libre.

    La tolerancia es absoluta y sólo descarta cajas degeneradas, franjas que no
    pueden alojar ninguna dimensión restante y cajas contenidas. Nunca redondea
    coordenadas ni crea volumen libre.
    """

    unique: dict[tuple[float, ...], _FreeBox] = {}
    for free_box in free_boxes:
        lengths = free_box.lengths
        if np.any(lengths <= tolerance):
            continue
        if (
            remaining_component_minimum is not None
            and np.any(lengths + tolerance < remaining_component_minimum)
        ):
            continue
        unique.setdefault(_free_box_key(free_box), free_box)

    ordered = sorted(
        unique.values(),
        key=lambda item: (-item.volume, _free_box_key(item)),
    )
    retained_lower = np.empty((len(ordered), 3), dtype=float)
    retained_upper = np.empty((len(ordered), 3), dtype=float)
    retained: list[_FreeBox] = []
    count = 0
    for free_box in ordered:
        if count and np.any(
            np.all(retained_lower[:count] <= free_box.lower + tolerance, axis=1)
            & np.all(retained_upper[:count] >= free_box.upper - tolerance, axis=1)
        ):
            continue
        retained_lower[count] = free_box.lower
        retained_upper[count] = free_box.upper
        retained.append(free_box)
        count += 1
    retained.sort(key=_free_box_key)
    return retained


def _subtract_slot_from_all_free_boxes(
    free_boxes: Sequence[_FreeBox],
    slot_lower: np.ndarray,
    slot_upper: np.ndarray,
    *,
    tolerance: float,
    remaining_component_minimum: np.ndarray | None,
) -> tuple[list[_FreeBox], int]:
    """Resta un slot de todas las cajas libres que intersecta.

    Cada intersección produce como máximo seis slabs axiales. Los slabs pueden
    solaparse entre sí, pero su unión es exactamente la caja anterior menos el
    volumen ocupado, salvo franjas absolutas no mayores que ``tolerance``.
    """

    generated: list[_FreeBox] = []
    intersected = 0
    for free_box in free_boxes:
        intersection_lower = np.maximum(free_box.lower, slot_lower)
        intersection_upper = np.minimum(free_box.upper, slot_upper)
        # La intersección se decide exactamente. Usar ``tolerance`` aquí
        # conservaría una caja libre con un solape interior positivo pequeño y
        # rompería el certificado AABB. La tolerancia sólo puede descartar los
        # slabs resultantes, lo cual subaproxima el espacio libre.
        if np.any(intersection_upper <= intersection_lower):
            generated.append(free_box)
            continue
        intersected += 1
        for axis in range(3):
            if intersection_lower[axis] - free_box.lower[axis] > tolerance:
                child_upper = np.array(free_box.upper, copy=True)
                child_upper[axis] = intersection_lower[axis]
                generated.append(
                    _FreeBox(np.array(free_box.lower, copy=True), child_upper)
                )
            if free_box.upper[axis] - intersection_upper[axis] > tolerance:
                child_lower = np.array(free_box.lower, copy=True)
                child_lower[axis] = intersection_upper[axis]
                generated.append(
                    _FreeBox(child_lower, np.array(free_box.upper, copy=True))
                )
    return (
        _prune_maximal_free_boxes(
            generated,
            tolerance=tolerance,
            remaining_component_minimum=remaining_component_minimum,
        ),
        intersected,
    )


_MaximalEmptyBoxChoice = tuple[int, int, np.ndarray, tuple[float, ...]]


def _select_maximal_empty_box_candidate(
    free_boxes: Sequence[_FreeBox],
    candidates: Sequence[OrientedExtent],
    candidate_indices: Sequence[int],
    *,
    separation: float,
) -> _MaximalEmptyBoxChoice | None:
    """Selecciona exactamente por best-short-side/volumen del prototipo."""

    if not free_boxes:
        return None
    free_lengths = np.asarray([item.lengths for item in free_boxes], dtype=float)
    free_volumes = np.prod(free_lengths, axis=1)
    best: tuple[tuple[float, ...], int, int, np.ndarray] | None = None
    for orientation_index in candidate_indices:
        slot_lengths = candidates[orientation_index].extents + separation
        fitting = np.flatnonzero(np.all(free_lengths >= slot_lengths, axis=1))
        if not len(fitting):
            continue
        residual = free_lengths[fitting] - slot_lengths
        short_residual = np.min(residual, axis=1)
        long_residual = np.max(residual, axis=1)
        middle_residual = (
            np.sum(residual, axis=1) - short_residual - long_residual
        )
        slot_volume = math.prod(float(value) for value in slot_lengths)
        volume_waste = free_volumes[fitting] - slot_volume
        local_order = np.lexsort(
            (
                fitting,
                np.full(len(fitting), orientation_index),
                long_residual,
                middle_residual,
                volume_waste,
                short_residual,
            )
        )
        local = int(local_order[0])
        free_index = int(fitting[local])
        score = (
            float(short_residual[local]),
            float(volume_waste[local]),
            float(middle_residual[local]),
            float(long_residual[local]),
            float(orientation_index),
            float(free_index),
        )
        selected = (score, free_index, orientation_index, slot_lengths)
        if best is None or selected[0] < best[0]:
            best = selected
    if best is None:
        return None
    return best[1], best[2], best[3], best[0]


_LayerChoice = tuple[
    tuple[float, ...],
    int,
    int,
    int,
    np.ndarray,
    np.ndarray,
]


def _select_layer_candidate(
    layers: Sequence[_Layer],
    candidates: Sequence[OrientedExtent],
    candidate_indices: Sequence[int],
    *,
    separation: float,
    tolerance: float,
) -> _LayerChoice | None:
    """Selecciona primero ajuste vertical y conserva la esquina XZ inferior."""

    del tolerance

    best: tuple[
        tuple[float, ...], int, int, int, np.ndarray
    ] | None = None
    for layer_index, layer in enumerate(layers):
        for free_index, rectangle in enumerate(layer.free_rectangles):
            free_x, free_z = (float(value) for value in rectangle.lengths)
            for orientation_index in candidate_indices:
                slot_lengths = candidates[orientation_index].extents + separation
                slot_x = float(slot_lengths[0])
                slot_y = float(slot_lengths[1])
                slot_z = float(slot_lengths[2])
                if slot_x > free_x or slot_y > layer.height or slot_z > free_z:
                    continue
                residual_x = free_x - slot_x
                residual_z = free_z - slot_z
                score = (
                    layer.height - slot_y,
                    min(residual_x, residual_z),
                    max(residual_x, residual_z),
                    rectangle.area - slot_x * slot_z,
                    float(layer_index),
                    float(free_index),
                    float(orientation_index),
                )
                selected = (
                    score,
                    layer_index,
                    free_index,
                    orientation_index,
                    slot_lengths,
                )
                if best is None or selected[0] < best[0]:
                    best = selected
    if best is None:
        return None

    score, layer_index, free_index, orientation_index, slot_lengths = best
    placed_lower = np.array(
        layers[layer_index].free_rectangles[free_index].lower, copy=True
    )
    return (
        score,
        layer_index,
        free_index,
        orientation_index,
        slot_lengths,
        placed_lower,
    )


def _select_new_layer_candidate(
    candidates: Sequence[OrientedExtent],
    candidate_indices: Sequence[int],
    *,
    separation: float,
    available_xz: np.ndarray,
    remaining_height: float,
) -> tuple[int, np.ndarray] | None:
    """Escoge la menor altura factible para abrir una nueva capa."""

    best: tuple[tuple[float, ...], int, np.ndarray] | None = None
    for orientation_index in candidate_indices:
        slot_lengths = candidates[orientation_index].extents + separation
        if (
            slot_lengths[0] > available_xz[0]
            or slot_lengths[1] > remaining_height
            or slot_lengths[2] > available_xz[1]
        ):
            continue
        score = (
            float(slot_lengths[1]),
            max(float(slot_lengths[0]), float(slot_lengths[2])),
            float(orientation_index),
        )
        selected = (score, orientation_index, slot_lengths)
        if best is None or selected[0] < best[0]:
            best = selected
    if best is None:
        return None
    return best[1], best[2]


def _pack_global_layers_maxrect(
    particles: Sequence[object],
    box: object,
    seed: int,
    *,
    separation: float = 0.0,
    tolerance: float = 1.0e-10,
    orientation_candidates: int = 24,
) -> IrregularSlotPackingResult:
    """Empaqueta AABB orientadas mediante capas Y y MaxRects XZ.

    Las posiciones devueltas son traslaciones del origen local: para reconstruir
    una malla se usa ``vertices @ orientation.T + position``. El resultado es
    determinista e independiente del orden de entrada cuando cada partícula
    proporciona un ID explícito y único.

    Raises:
        IrregularSlotPackingError: si la entrada es inválida o la heurística no
            encuentra un empaque por capas con los candidatos disponibles.
    """

    box_lower, box_upper = _box_bounds(box)
    lengths = _box_lengths((box_lower, box_upper))
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise IrregularSlotPackingError("seed must be an integer")
    if not math.isfinite(separation) or separation < 0.0:
        raise IrregularSlotPackingError("separation must be finite and non-negative")
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise IrregularSlotPackingError("tolerance must be finite and non-negative")
    if (
        isinstance(orientation_candidates, bool)
        or not isinstance(orientation_candidates, int)
        or orientation_candidates < 1
    ):
        raise IrregularSlotPackingError("orientation_candidates must be a positive integer")
    if not particles:
        raise IrregularSlotPackingError("at least one particle is required")

    requests = tuple(_coerce_request(item, ordinal) for ordinal, item in enumerate(particles))
    id_keys = [_stable_id_key(item.particle_id) for item in requests]
    if len(set(id_keys)) != len(id_keys):
        raise IrregularSlotPackingError("particle identifiers must be unique")

    candidate_map: dict[str, tuple[OrientedExtent, ...]] = {}
    for request in requests:
        key = _stable_id_key(request.particle_id)
        if request.vertices is None:
            candidates = request.oriented_extents
        else:
            candidates = oriented_extents_from_vertices(
                request.vertices,
                seed=int(seed),
                particle_id=request.particle_id,
                candidate_count=orientation_candidates,
                facets=request.facets,
            )
        candidate_map[key] = candidates

    half_separation = 0.5 * float(separation)
    slot_region_lower = box_lower + half_separation
    slot_region_upper = box_upper - half_separation
    slot_region_lengths = slot_region_upper - slot_region_lower
    if np.any(slot_region_lengths <= 0.0):
        raise IrregularSlotPackingError(
            "separation leaves no positive slot region inside the container",
            report={
                "valid": False,
                "reason": "separation_exhausts_container",
                "box": lengths.tolist(),
                "separation": float(separation),
            },
        )
    packing_indices: dict[str, tuple[int, ...]] = {
        _stable_id_key(request.particle_id): _layer_candidate_indices(
            request, candidate_map[_stable_id_key(request.particle_id)]
        )
        for request in requests
    }
    minimum_slot_volumes: dict[str, float] = {}
    minimum_slot_shortest: dict[str, float] = {}
    for request in requests:
        key = _stable_id_key(request.particle_id)
        indices = packing_indices[key]
        slot_lengths = [
            candidate_map[key][index].extents + separation for index in indices
        ]
        if not any(np.all(item <= slot_region_lengths) for item in slot_lengths):
            report = {
                "valid": False,
                "reason": "particle_does_not_fit",
                "particle_id": request.particle_id,
                "box": lengths.tolist(),
                "slot_region": slot_region_lengths.tolist(),
                "separation": float(separation),
                "candidate_count": len(slot_lengths),
            }
            raise IrregularSlotPackingError(
                f"particle {request.particle_id!r} has no oriented AABB that fits the box",
                report=report,
            )
        volumes = [math.prod(float(value) for value in item) for item in slot_lengths]
        minimum_slot_volumes[key] = min(volumes)
        minimum_slot_shortest[key] = min(
            float(np.min(item)) for item in slot_lengths
        )

    minimum_requested_volume = math.fsum(minimum_slot_volumes.values())
    box_volume = math.prod(float(value) for value in lengths)
    slot_region_volume = math.prod(float(value) for value in slot_region_lengths)
    if minimum_requested_volume > slot_region_volume:
        raise IrregularSlotPackingError(
            "minimum oriented slot volume exceeds the container volume",
            report={
                "valid": False,
                "reason": "slot_volume_exceeds_container",
                "minimum_slot_volume": minimum_requested_volume,
                "box_volume": slot_region_volume,
            },
        )

    ranked = sorted(
        requests,
        key=lambda item: (
            -minimum_slot_shortest[_stable_id_key(item.particle_id)],
            -minimum_slot_volumes[_stable_id_key(item.particle_id)],
            _stable_id_key(item.particle_id),
        ),
    )
    available_xz = slot_region_lengths[[0, 2]]
    full_xz_lower = slot_region_lower[[0, 2]]
    full_xz_upper = slot_region_upper[[0, 2]]
    layers: list[_Layer] = []
    placements: list[IrregularSlotPlacement] = []
    occupied_aabb_volume = 0.0
    occupied_slot_volume = 0.0
    coordinate_scale = max(
        1.0,
        float(np.max(np.abs(box_lower))),
        float(np.max(np.abs(box_upper))),
    )
    coordinate_roundoff_tolerance = _EPS * coordinate_scale
    split_tolerance = max(float(tolerance), coordinate_roundoff_tolerance)
    used_layer_height = 0.0
    maximum_free_rectangle_count = 0

    for rank, request in enumerate(ranked, start=1):
        key = _stable_id_key(request.particle_id)
        candidates = candidate_map[key]
        indices = packing_indices[key]
        best = _select_layer_candidate(
            layers,
            candidates,
            indices,
            separation=separation,
            tolerance=split_tolerance,
        )
        if best is None:
            new_layer_choice = _select_new_layer_candidate(
                candidates,
                indices,
                separation=separation,
                available_xz=available_xz,
                remaining_height=float(slot_region_lengths[1]) - used_layer_height,
            )
            if new_layer_choice is not None:
                orientation_index, slot_lengths = new_layer_choice
                layer = _Layer(
                    lower=float(slot_region_lower[1]) + used_layer_height,
                    height=float(slot_lengths[1]),
                    free_rectangles=[
                        _FreeRectangle(
                            np.array(full_xz_lower, copy=True),
                            np.array(full_xz_upper, copy=True),
                        )
                    ],
                )
                layers.append(layer)
                used_layer_height += layer.height
                best = (
                    (float("inf"),),
                    len(layers) - 1,
                    0,
                    orientation_index,
                    slot_lengths,
                    np.array(full_xz_lower, copy=True),
                )
        if best is None:
            primary_failure = {
                "valid": False,
                "reason": "global_layers_maxrect_exhausted",
                "strategy": _GLOBAL_LAYERS_STRATEGY,
                "dimension": 3,
                "seed": int(seed),
                "box_lower": box_lower.tolist(),
                "box_upper": box_upper.tolist(),
                "slot_region_lower": slot_region_lower.tolist(),
                "slot_region_upper": slot_region_upper.tolist(),
                "separation": float(separation),
                "tolerance": float(tolerance),
                "layer_axis": 1,
                "corner_policy": _GLOBAL_LAYER_CORNER_POLICY,
                "global_dimension_priority": (
                    "descending_minimum_side_then_volume"
                ),
                "particle_id": request.particle_id,
                "rank": rank,
                "particle_count": len(ranked),
                "layer_count": len(layers),
                "used_layer_height": used_layer_height,
                "remaining_layer_height": (
                    float(slot_region_lengths[1]) - used_layer_height
                ),
                "remaining_free_rectangle_count": sum(
                    len(layer.free_rectangles) for layer in layers
                ),
                "placed_count": len(placements),
                "minimum_requested_slot_volume": minimum_requested_volume,
                "occupied_slot_volume_before_failure": occupied_slot_volume,
            }
            partial_state = _LayerPackingPartialState(
                authority=_PARTIAL_STATE_AUTHORITY,
                requests=requests,
                ranked=tuple(ranked),
                candidate_map=dict(candidate_map),
                packing_indices=dict(packing_indices),
                placements=tuple(placements),
                layer_bounds=tuple(
                    (float(layer.lower), float(layer.lower + layer.height))
                    for layer in layers
                ),
                box_lower=np.array(box_lower, copy=True),
                box_upper=np.array(box_upper, copy=True),
                slot_region_lower=np.array(slot_region_lower, copy=True),
                slot_region_upper=np.array(slot_region_upper, copy=True),
                separation=float(separation),
                tolerance=float(tolerance),
                coordinate_roundoff_tolerance=coordinate_roundoff_tolerance,
                split_tolerance=split_tolerance,
                orientation_candidates=int(orientation_candidates),
                minimum_requested_volume=minimum_requested_volume,
                failure_report=dict(primary_failure),
            )
            raise IrregularSlotPackingError(
                f"global layers/maxrect exhausted at rank {rank}",
                report=primary_failure,
                partial_state=partial_state,
            )
        (
            _,
            layer_index,
            _free_index,
            orientation_index,
            slot_lengths,
            placed_xz_lower,
        ) = best
        layer = layers[layer_index]
        slot_lower = np.asarray(
            (placed_xz_lower[0], layer.lower, placed_xz_lower[1]),
            dtype=float,
        )
        slot_upper = slot_lower + slot_lengths
        placed_xz_lower = slot_lower[[0, 2]]
        placed_xz_upper = slot_upper[[0, 2]]
        layer.free_rectangles = _subtract_rectangle(
            layer.free_rectangles,
            placed_xz_lower,
            placed_xz_upper,
            split_tolerance,
        )
        maximum_free_rectangle_count = max(
            maximum_free_rectangle_count,
            sum(len(item.free_rectangles) for item in layers),
        )

        candidate = candidates[orientation_index]
        slot_center = (slot_lower + slot_upper) / 2.0
        translation = slot_center - candidate.center_offset
        aabb_lower = slot_lower + half_separation
        aabb_upper = slot_upper - half_separation
        placements.append(
            IrregularSlotPlacement(
                particle_id=request.particle_id,
                translation=translation,
                orientation=candidate.orientation,
                aabb_lower=aabb_lower,
                aabb_upper=aabb_upper,
                slot_lower=slot_lower,
                slot_upper=slot_upper,
                orientation_index=orientation_index,
            )
        )
        occupied_aabb_volume += math.prod(float(value) for value in candidate.extents)
        occupied_slot_volume += math.prod(float(value) for value in slot_lengths)

    placements.sort(key=lambda item: _stable_id_key(item.particle_id))
    remaining_free_rectangle_count = sum(
        len(layer.free_rectangles) for layer in layers
    )
    report = {
        "valid": True,
        "strategy": _GLOBAL_LAYERS_STRATEGY,
        "dimension": 3,
        "particle_count": len(placements),
        "seed": int(seed),
        "box": lengths.tolist(),
        "box_lower": box_lower.tolist(),
        "box_upper": box_upper.tolist(),
        "box_volume": box_volume,
        "slot_region_lower": slot_region_lower.tolist(),
        "slot_region_upper": slot_region_upper.tolist(),
        "slot_region_volume": slot_region_volume,
        "separation": float(separation),
        "tolerance": float(tolerance),
        "coordinate_roundoff_tolerance": coordinate_roundoff_tolerance,
        "free_space_pruning_tolerance": split_tolerance,
        "generated_orientation_candidate_count": int(orientation_candidates),
        "occupied_aabb_volume": occupied_aabb_volume,
        "occupied_aabb_fraction": occupied_aabb_volume / box_volume,
        "occupied_slot_volume": occupied_slot_volume,
        "occupied_slot_fraction": occupied_slot_volume / box_volume,
        "minimum_requested_slot_volume": minimum_requested_volume,
        "minimum_requested_slot_fraction": minimum_requested_volume / box_volume,
        "layer_count": len(layers),
        "used_layer_height": used_layer_height,
        "remaining_layer_height": float(slot_region_lengths[1]) - used_layer_height,
        "remaining_free_rectangle_count": remaining_free_rectangle_count,
        "maximum_free_rectangle_count": maximum_free_rectangle_count,
        "aabb_inside_container": True,
        "aabb_pairwise_interior_disjoint": True,
        "certified_pairwise_aabb_separation": float(separation),
        "certified_wall_clearance": float(separation),
        "deterministic_ordering_by_particle_id": True,
        "global_dimension_priority": "descending_minimum_side_then_volume",
        "corner_policy": _GLOBAL_LAYER_CORNER_POLICY,
        "layer_axis": 1,
        "maxrect_capacity_gate": True,
    }
    return IrregularSlotPackingResult(tuple(placements), report)


def _placements_sha256(
    placements: Sequence[IrregularSlotPlacement],
) -> str:
    """Sella identidad y transformación de un conjunto de colocaciones."""

    payload = [
        {
            "particle_id": _stable_id_key(item.particle_id),
            "orientation_index": int(item.orientation_index),
            "translation": item.translation.tolist(),
            "orientation": item.orientation.tolist(),
            "aabb_lower": item.aabb_lower.tolist(),
            "aabb_upper": item.aabb_upper.tolist(),
            "slot_lower": item.slot_lower.tolist(),
            "slot_upper": item.slot_upper.tolist(),
        }
        for item in sorted(
            placements, key=lambda placed: _stable_id_key(placed.particle_id)
        )
    ]
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _pack_terminal_layer_exact_continuation(
    partial_state: _LayerPackingPartialState,
    preceding_failure: Mapping[str, Any],
) -> IrregularSlotPackingResult:
    """Revierte la capa superior completa y continúa sobre su espacio exacto.

    La función sólo acepta el estado privado emitido por la pasada de capas.
    Las colocaciones de todas las capas inferiores se congelan y se restan del
    dominio original. La capa con mayor ``lower`` y las partículas todavía no
    colocadas forman una única cola MEB determinista.
    """

    if (
        not isinstance(partial_state, _LayerPackingPartialState)
        or partial_state.authority is not _PARTIAL_STATE_AUTHORITY
        or dict(partial_state.failure_report) != dict(preceding_failure)
    ):
        raise IrregularSlotPackingError(
            "terminal layer continuation requires authentic partial layer state",
            report=dict(preceding_failure),
        )
    if not partial_state.layer_bounds or not partial_state.placements:
        raise IrregularSlotPackingError(
            "terminal layer continuation requires a nonempty completed layer",
            report=dict(preceding_failure),
        )

    terminal_lower, terminal_upper = max(
        partial_state.layer_bounds, key=lambda bounds: bounds[0]
    )
    terminal_height = terminal_upper - terminal_lower
    rolled_back = tuple(
        item
        for item in partial_state.placements
        if float(item.slot_lower[1]) == terminal_lower
    )
    frozen = tuple(
        item
        for item in partial_state.placements
        if float(item.slot_lower[1]) != terminal_lower
    )
    if terminal_height <= 0.0 or not rolled_back:
        raise IrregularSlotPackingError(
            "terminal layer continuation could not identify one completed layer",
            report=dict(preceding_failure),
        )
    if not frozen:
        failure = {
            "valid": False,
            "reason": "terminal_layer_exact_continuation_requires_frozen_placements",
            "strategy": _TERMINAL_LAYER_CONTINUATION_STRATEGY,
            "particle_count": len(partial_state.requests),
            "placed_count": len(partial_state.placements),
            "terminal_layer_lower": terminal_lower,
            "terminal_layer_upper": terminal_upper,
            "terminal_layer_height": terminal_height,
            "terminal_layer_selected_by_maximum_lower": True,
            "frozen_placement_count": 0,
            "rolled_back_placement_count": len(rolled_back),
            "residual_particle_count": len(partial_state.requests),
            "frozen_placements_preserved": True,
            "frozen_placements_sha256": _placements_sha256(()),
            "exact_free_space_reconstruction": False,
            "continuation_free_box_count": 0,
        }
        raise IrregularSlotPackingError(
            "terminal layer exact continuation requires frozen placements",
            report=failure,
        )

    frozen_keys = {_stable_id_key(item.particle_id) for item in frozen}
    residual_requests = tuple(
        request
        for request in partial_state.ranked
        if _stable_id_key(request.particle_id) not in frozen_keys
    )
    if len(residual_requests) != len(partial_state.requests) - len(frozen):
        raise IrregularSlotPackingError(
            "terminal layer continuation state has inconsistent identities",
            report=dict(preceding_failure),
        )

    minimum_slot_volumes: dict[str, float] = {}
    minimum_slot_shortest: dict[str, float] = {}
    minimum_slot_longest: dict[str, float] = {}
    component_minimum: dict[str, np.ndarray] = {}
    for request in residual_requests:
        key = _stable_id_key(request.particle_id)
        slot_lengths = np.asarray(
            [
                partial_state.candidate_map[key][index].extents
                + partial_state.separation
                for index in partial_state.packing_indices[key]
            ],
            dtype=float,
        )
        volumes = [math.prod(float(value) for value in item) for item in slot_lengths]
        minimum_slot_volumes[key] = min(volumes)
        minimum_slot_shortest[key] = float(np.min(slot_lengths))
        minimum_slot_longest[key] = min(float(np.max(item)) for item in slot_lengths)
        component_minimum[key] = np.min(slot_lengths, axis=0)

    ranked_residual = sorted(
        residual_requests,
        key=lambda item: (
            -minimum_slot_volumes[_stable_id_key(item.particle_id)],
            -minimum_slot_longest[_stable_id_key(item.particle_id)],
            -minimum_slot_shortest[_stable_id_key(item.particle_id)],
            _meb_particle_order_key(item.particle_id),
        ),
    )
    suffix_component_minimum: list[np.ndarray | None] = [None] * (
        len(ranked_residual) + 1
    )
    for index in range(len(ranked_residual) - 1, -1, -1):
        current = component_minimum[
            _stable_id_key(ranked_residual[index].particle_id)
        ]
        following = suffix_component_minimum[index + 1]
        suffix_component_minimum[index] = (
            np.array(current, copy=True)
            if following is None
            else np.minimum(current, following)
        )

    free_boxes = [
        _FreeBox(
            np.array(partial_state.slot_region_lower, copy=True),
            np.array(partial_state.slot_region_upper, copy=True),
        )
    ]
    maximum_free_box_count = 1
    maximum_intersections = 0
    cumulative_intersections = 0
    residual_component_minimum = suffix_component_minimum[0]
    for placed in frozen:
        free_boxes, intersected = _subtract_slot_from_all_free_boxes(
            free_boxes,
            placed.slot_lower,
            placed.slot_upper,
            tolerance=partial_state.split_tolerance,
            remaining_component_minimum=residual_component_minimum,
        )
        cumulative_intersections += intersected
        maximum_intersections = max(maximum_intersections, intersected)
        maximum_free_box_count = max(maximum_free_box_count, len(free_boxes))
    continuation_free_box_count = len(free_boxes)
    frozen_sha256 = _placements_sha256(frozen)

    continuation_placements: list[IrregularSlotPlacement] = []
    half_separation = 0.5 * partial_state.separation
    for continuation_rank, request in enumerate(ranked_residual, start=1):
        key = _stable_id_key(request.particle_id)
        candidates = partial_state.candidate_map[key]
        choice = _select_maximal_empty_box_candidate(
            free_boxes,
            candidates,
            partial_state.packing_indices[key],
            separation=partial_state.separation,
        )
        if choice is None:
            failure = {
                "valid": False,
                "reason": "terminal_layer_exact_continuation_exhausted",
                "strategy": _TERMINAL_LAYER_CONTINUATION_STRATEGY,
                "particle_id": request.particle_id,
                "rank": continuation_rank,
                "particle_count": len(partial_state.requests),
                "placed_count": len(frozen) + len(continuation_placements),
                "residual_placed_count": len(continuation_placements),
                "remaining_free_box_count": len(free_boxes),
                "terminal_layer_lower": terminal_lower,
                "terminal_layer_upper": terminal_upper,
                "terminal_layer_height": terminal_height,
                "terminal_layer_selected_by_maximum_lower": True,
                "frozen_placement_count": len(frozen),
                "rolled_back_placement_count": len(rolled_back),
                "residual_particle_count": len(residual_requests),
                "frozen_placements_preserved": True,
                "frozen_placements_sha256": frozen_sha256,
                "exact_free_space_reconstruction": True,
                "frozen_reconstruction_order": _FROZEN_RECONSTRUCTION_ORDER,
                "residual_component_pruning": True,
                "continuation_free_box_count": continuation_free_box_count,
                "free_space_rule": _MEB_FREE_SPACE_RULE,
                "particle_order": _MEB_PARTICLE_ORDER,
                "fit_score": _MEB_FIT_SCORE,
            }
            raise IrregularSlotPackingError(
                f"terminal layer exact continuation exhausted at rank {continuation_rank}",
                report=failure,
            )

        free_index, orientation_index, slot_lengths, _ = choice
        free_box = free_boxes[free_index]
        slot_lower = np.array(free_box.lower, copy=True)
        slot_upper = slot_lower + slot_lengths
        candidate = candidates[orientation_index]
        slot_center = (slot_lower + slot_upper) / 2.0
        continuation_placements.append(
            IrregularSlotPlacement(
                particle_id=request.particle_id,
                translation=slot_center - candidate.center_offset,
                orientation=candidate.orientation,
                aabb_lower=slot_lower + half_separation,
                aabb_upper=slot_upper - half_separation,
                slot_lower=slot_lower,
                slot_upper=slot_upper,
                orientation_index=orientation_index,
            )
        )
        free_boxes, intersected = _subtract_slot_from_all_free_boxes(
            free_boxes,
            slot_lower,
            slot_upper,
            tolerance=partial_state.split_tolerance,
            remaining_component_minimum=suffix_component_minimum[continuation_rank],
        )
        cumulative_intersections += intersected
        maximum_intersections = max(maximum_intersections, intersected)
        maximum_free_box_count = max(maximum_free_box_count, len(free_boxes))

    placements = [*frozen, *continuation_placements]
    placements.sort(key=lambda item: _stable_id_key(item.particle_id))
    preserved_frozen = tuple(
        item
        for item in placements
        if _stable_id_key(item.particle_id) in frozen_keys
    )
    frozen_preserved = _placements_sha256(preserved_frozen) == frozen_sha256
    if not frozen_preserved:
        raise IrregularSlotPackingError(
            "terminal layer continuation changed a frozen placement",
            report=dict(preceding_failure),
        )

    lengths = partial_state.box_upper - partial_state.box_lower
    box_volume = math.prod(float(value) for value in lengths)
    slot_region_lengths = (
        partial_state.slot_region_upper - partial_state.slot_region_lower
    )
    slot_region_volume = math.prod(float(value) for value in slot_region_lengths)
    occupied_aabb_volume = math.fsum(
        math.prod(float(value) for value in item.aabb_upper - item.aabb_lower)
        for item in placements
    )
    occupied_slot_volume = math.fsum(
        math.prod(float(value) for value in item.slot_upper - item.slot_lower)
        for item in placements
    )
    report = {
        "valid": True,
        "strategy": _TERMINAL_LAYER_CONTINUATION_STRATEGY,
        "dimension": 3,
        "particle_count": len(placements),
        "seed": int(preceding_failure["seed"]),
        "box": lengths.tolist(),
        "box_lower": partial_state.box_lower.tolist(),
        "box_upper": partial_state.box_upper.tolist(),
        "box_volume": box_volume,
        "slot_region_lower": partial_state.slot_region_lower.tolist(),
        "slot_region_upper": partial_state.slot_region_upper.tolist(),
        "slot_region_volume": slot_region_volume,
        "separation": partial_state.separation,
        "tolerance": partial_state.tolerance,
        "coordinate_roundoff_tolerance": (
            partial_state.coordinate_roundoff_tolerance
        ),
        "free_space_pruning_tolerance": partial_state.split_tolerance,
        "generated_orientation_candidate_count": partial_state.orientation_candidates,
        "occupied_aabb_volume": occupied_aabb_volume,
        "occupied_aabb_fraction": occupied_aabb_volume / box_volume,
        "occupied_slot_volume": occupied_slot_volume,
        "occupied_slot_fraction": occupied_slot_volume / box_volume,
        "minimum_requested_slot_volume": partial_state.minimum_requested_volume,
        "minimum_requested_slot_fraction": (
            partial_state.minimum_requested_volume / box_volume
        ),
        "remaining_free_box_count": len(free_boxes),
        "maximum_free_box_count": maximum_free_box_count,
        "maximum_boxes_intersected_by_one_slot": maximum_intersections,
        "cumulative_free_box_intersections": cumulative_intersections,
        "continuation_free_box_count": continuation_free_box_count,
        "terminal_layer_lower": terminal_lower,
        "terminal_layer_upper": terminal_upper,
        "terminal_layer_height": terminal_height,
        "terminal_layer_selected_by_maximum_lower": True,
        "frozen_placement_count": len(frozen),
        "rolled_back_placement_count": len(rolled_back),
        "residual_particle_count": len(residual_requests),
        "frozen_placements_preserved": True,
        "frozen_placements_sha256": frozen_sha256,
        "exact_free_space_reconstruction": True,
        "frozen_reconstruction_order": _FROZEN_RECONSTRUCTION_ORDER,
        "residual_component_pruning": True,
        "aabb_inside_container": True,
        "aabb_pairwise_interior_disjoint": True,
        "certified_pairwise_aabb_separation": partial_state.separation,
        "certified_wall_clearance": partial_state.separation,
        "deterministic_ordering_by_particle_id": True,
        "free_boxes_may_overlap": True,
        "free_space_rule": _MEB_FREE_SPACE_RULE,
        "particle_order": _MEB_PARTICLE_ORDER,
        "fit_score": _MEB_FIT_SCORE,
        "orientation_subset": _MEB_ORIENTATION_SUBSET,
        "terminal_layer_exact_continuation_capacity_gate": True,
    }
    return IrregularSlotPackingResult(tuple(placements), report)


def _pack_maximal_empty_boxes(
    particles: Sequence[object],
    box: object,
    seed: int,
    *,
    separation: float = 0.0,
    tolerance: float = 1.0e-10,
    orientation_candidates: int = 24,
) -> IrregularSlotPackingResult:
    """Empaqueta slots con cajas vacías máximas 3D solapantes.

    Las posiciones son traslaciones del origen local, de modo que la malla se
    reconstruye como ``vertices @ orientation.T + translation``. Con IDs
    explícitos y únicos, el resultado no depende del orden de entrada.

    Raises:
        IrregularSlotPackingError: si la entrada es inválida o MEB agota todas
            las cajas libres capaces de alojar el siguiente slot.
    """

    box_lower, box_upper = _box_bounds(box)
    lengths = _box_lengths((box_lower, box_upper))
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise IrregularSlotPackingError("seed must be an integer")
    if not math.isfinite(separation) or separation < 0.0:
        raise IrregularSlotPackingError(
            "separation must be finite and non-negative"
        )
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise IrregularSlotPackingError("tolerance must be finite and non-negative")
    if (
        isinstance(orientation_candidates, bool)
        or not isinstance(orientation_candidates, int)
        or orientation_candidates < 1
    ):
        raise IrregularSlotPackingError(
            "orientation_candidates must be a positive integer"
        )
    if not particles:
        raise IrregularSlotPackingError("at least one particle is required")

    requests = tuple(
        _coerce_request(item, ordinal) for ordinal, item in enumerate(particles)
    )
    id_keys = [_stable_id_key(item.particle_id) for item in requests]
    if len(set(id_keys)) != len(id_keys):
        raise IrregularSlotPackingError("particle identifiers must be unique")

    candidate_map: dict[str, tuple[OrientedExtent, ...]] = {}
    packing_indices: dict[str, tuple[int, ...]] = {}
    for request in requests:
        key = _stable_id_key(request.particle_id)
        if request.vertices is None:
            candidates = request.oriented_extents
        else:
            candidates = oriented_extents_from_vertices(
                request.vertices,
                seed=int(seed),
                particle_id=request.particle_id,
                candidate_count=orientation_candidates,
                facets=request.facets,
            )
        candidate_map[key] = candidates
        packing_indices[key] = _layer_candidate_indices(request, candidates)

    half_separation = 0.5 * float(separation)
    slot_region_lower = box_lower + half_separation
    slot_region_upper = box_upper - half_separation
    slot_region_lengths = slot_region_upper - slot_region_lower
    if np.any(slot_region_lengths <= 0.0):
        raise IrregularSlotPackingError(
            "separation leaves no positive slot region inside the container",
            report={
                "valid": False,
                "reason": "separation_exhausts_container",
                "box": lengths.tolist(),
                "separation": float(separation),
            },
        )

    minimum_slot_volumes: dict[str, float] = {}
    minimum_slot_shortest: dict[str, float] = {}
    minimum_slot_longest: dict[str, float] = {}
    component_minimum: dict[str, np.ndarray] = {}
    for request in requests:
        key = _stable_id_key(request.particle_id)
        indices = packing_indices[key]
        slot_lengths = np.asarray(
            [candidate_map[key][index].extents + separation for index in indices],
            dtype=float,
        )
        if not np.any(np.all(slot_lengths <= slot_region_lengths, axis=1)):
            report = {
                "valid": False,
                "reason": "particle_does_not_fit",
                "particle_id": request.particle_id,
                "box": lengths.tolist(),
                "slot_region": slot_region_lengths.tolist(),
                "separation": float(separation),
                "candidate_count": len(slot_lengths),
            }
            raise IrregularSlotPackingError(
                f"particle {request.particle_id!r} has no oriented AABB that fits the box",
                report=report,
            )
        volumes = [
            math.prod(float(value) for value in item) for item in slot_lengths
        ]
        minimum_slot_volumes[key] = min(volumes)
        minimum_slot_shortest[key] = float(np.min(slot_lengths))
        minimum_slot_longest[key] = min(
            float(np.max(item)) for item in slot_lengths
        )
        component_minimum[key] = np.min(slot_lengths, axis=0)

    minimum_requested_volume = math.fsum(minimum_slot_volumes.values())
    box_volume = math.prod(float(value) for value in lengths)
    slot_region_volume = math.prod(float(value) for value in slot_region_lengths)
    if minimum_requested_volume > slot_region_volume:
        raise IrregularSlotPackingError(
            "minimum oriented slot volume exceeds the container volume",
            report={
                "valid": False,
                "reason": "slot_volume_exceeds_container",
                "minimum_slot_volume": minimum_requested_volume,
                "box_volume": slot_region_volume,
            },
        )

    ranked = sorted(
        requests,
        key=lambda item: (
            -minimum_slot_volumes[_stable_id_key(item.particle_id)],
            -minimum_slot_longest[_stable_id_key(item.particle_id)],
            -minimum_slot_shortest[_stable_id_key(item.particle_id)],
            _meb_particle_order_key(item.particle_id),
        ),
    )
    suffix_component_minimum: list[np.ndarray | None] = [None] * (len(ranked) + 1)
    for index in range(len(ranked) - 1, -1, -1):
        current = component_minimum[_stable_id_key(ranked[index].particle_id)]
        following = suffix_component_minimum[index + 1]
        suffix_component_minimum[index] = (
            np.array(current, copy=True)
            if following is None
            else np.minimum(current, following)
        )

    coordinate_scale = max(
        1.0,
        float(np.max(np.abs(box_lower))),
        float(np.max(np.abs(box_upper))),
    )
    coordinate_roundoff_tolerance = _EPS * coordinate_scale
    split_tolerance = max(float(tolerance), coordinate_roundoff_tolerance)
    free_boxes = [
        _FreeBox(
            np.array(slot_region_lower, copy=True),
            np.array(slot_region_upper, copy=True),
        )
    ]
    placements: list[IrregularSlotPlacement] = []
    occupied_aabb_volume = 0.0
    occupied_slot_volume = 0.0
    maximum_free_box_count = 1
    maximum_intersections = 0
    cumulative_intersections = 0

    for rank, request in enumerate(ranked, start=1):
        key = _stable_id_key(request.particle_id)
        candidates = candidate_map[key]
        choice = _select_maximal_empty_box_candidate(
            free_boxes,
            candidates,
            packing_indices[key],
            separation=float(separation),
        )
        if choice is None:
            failure = {
                "valid": False,
                "reason": "maximal_empty_boxes_exhausted",
                "strategy": _MEB_STRATEGY,
                "particle_id": request.particle_id,
                "rank": rank,
                "particle_count": len(ranked),
                "placed_count": len(placements),
                "remaining_free_box_count": len(free_boxes),
                "minimum_requested_slot_volume": minimum_requested_volume,
                "occupied_slot_volume_before_failure": occupied_slot_volume,
                "free_space_rule": _MEB_FREE_SPACE_RULE,
                "particle_order": _MEB_PARTICLE_ORDER,
                "fit_score": _MEB_FIT_SCORE,
            }
            raise IrregularSlotPackingError(
                f"maximal empty boxes exhausted at rank {rank}", report=failure
            )

        free_index, orientation_index, slot_lengths, _ = choice
        free_box = free_boxes[free_index]
        slot_lower = np.array(free_box.lower, copy=True)
        slot_upper = slot_lower + slot_lengths
        candidate = candidates[orientation_index]
        slot_center = (slot_lower + slot_upper) / 2.0
        placements.append(
            IrregularSlotPlacement(
                particle_id=request.particle_id,
                translation=slot_center - candidate.center_offset,
                orientation=candidate.orientation,
                aabb_lower=slot_lower + half_separation,
                aabb_upper=slot_upper - half_separation,
                slot_lower=slot_lower,
                slot_upper=slot_upper,
                orientation_index=orientation_index,
            )
        )
        occupied_aabb_volume += math.prod(
            float(value) for value in candidate.extents
        )
        occupied_slot_volume += math.prod(float(value) for value in slot_lengths)
        free_boxes, intersected = _subtract_slot_from_all_free_boxes(
            free_boxes,
            slot_lower,
            slot_upper,
            tolerance=split_tolerance,
            remaining_component_minimum=suffix_component_minimum[rank],
        )
        cumulative_intersections += intersected
        maximum_intersections = max(maximum_intersections, intersected)
        maximum_free_box_count = max(maximum_free_box_count, len(free_boxes))

    placements.sort(key=lambda item: _meb_particle_order_key(item.particle_id))
    report = {
        "valid": True,
        "strategy": _MEB_STRATEGY,
        "dimension": 3,
        "particle_count": len(placements),
        "seed": int(seed),
        "box": lengths.tolist(),
        "box_lower": box_lower.tolist(),
        "box_upper": box_upper.tolist(),
        "box_volume": box_volume,
        "slot_region_lower": slot_region_lower.tolist(),
        "slot_region_upper": slot_region_upper.tolist(),
        "slot_region_volume": slot_region_volume,
        "separation": float(separation),
        "tolerance": float(tolerance),
        "coordinate_roundoff_tolerance": coordinate_roundoff_tolerance,
        "free_space_pruning_tolerance": split_tolerance,
        "generated_orientation_candidate_count": int(orientation_candidates),
        "occupied_aabb_volume": occupied_aabb_volume,
        "occupied_aabb_fraction": occupied_aabb_volume / box_volume,
        "occupied_slot_volume": occupied_slot_volume,
        "occupied_slot_fraction": occupied_slot_volume / box_volume,
        "minimum_requested_slot_volume": minimum_requested_volume,
        "minimum_requested_slot_fraction": minimum_requested_volume / box_volume,
        "remaining_free_box_count": len(free_boxes),
        "maximum_free_box_count": maximum_free_box_count,
        "maximum_boxes_intersected_by_one_slot": maximum_intersections,
        "cumulative_free_box_intersections": cumulative_intersections,
        "aabb_inside_container": True,
        "aabb_pairwise_interior_disjoint": True,
        "certified_pairwise_aabb_separation": float(separation),
        "certified_wall_clearance": float(separation),
        "deterministic_ordering_by_particle_id": True,
        "free_boxes_may_overlap": True,
        "free_space_rule": _MEB_FREE_SPACE_RULE,
        "particle_order": _MEB_PARTICLE_ORDER,
        "fit_score": _MEB_FIT_SCORE,
        "orientation_subset": _MEB_ORIENTATION_SUBSET,
        "maximal_empty_boxes_capacity_gate": True,
    }
    return IrregularSlotPackingResult(tuple(placements), report)


def pack_irregular_slots(
    particles: Sequence[object],
    box: object,
    seed: int,
    *,
    separation: float = 0.0,
    tolerance: float = 1.0e-10,
    orientation_candidates: int = 24,
) -> IrregularSlotPackingResult:
    """Ejecuta una vez cada miembro necesario del portafolio certificado.

    La pasada de capas/MaxRects es siempre la primera y puede resolver el caso
    directamente. Sólo su agotamiento estructural explícito, acompañado por el
    estado parcial privado auténtico, habilita una continuación exacta de la
    capa terminal. Ninguna otra excepción o estrategia abre otra ruta.
    """

    try:
        result = _pack_global_layers_maxrect(
            particles,
            box,
            seed,
            separation=separation,
            tolerance=tolerance,
            orientation_candidates=orientation_candidates,
        )
    except IrregularSlotPackingError as layer_error:
        layer_failure = dict(layer_error.report)
        expected_lower, expected_upper = _box_bounds(box)
        layer_failure_problems = global_layers_maxrect_failure_problems(
            layer_failure,
            particle_count=len(particles),
            seed=seed,
            box_lower=expected_lower,
            box_upper=expected_upper,
            separation=separation,
            tolerance=tolerance,
        )
        if layer_failure_problems:
            if layer_failure.get("reason") != "global_layers_maxrect_exhausted":
                raise
            detail = "; ".join(layer_failure_problems)
            raise IrregularSlotPackingError(
                f"uncertified global layers/maxrect failure: {detail}",
                report=layer_failure,
            ) from layer_error
        partial_state = layer_error._partial_state
        if (
            not isinstance(partial_state, _LayerPackingPartialState)
            or partial_state.authority is not _PARTIAL_STATE_AUTHORITY
            or dict(partial_state.failure_report) != layer_failure
        ):
            raise IrregularSlotPackingError(
                "certified layer exhaustion is missing authentic partial state",
                report=layer_failure,
            ) from layer_error
        try:
            result = _pack_terminal_layer_exact_continuation(
                partial_state,
                layer_failure,
            )
        except IrregularSlotPackingError as continuation_error:
            failure = dict(continuation_error.report)
            failure.update(
                {
                    "portfolio_order": list(_CERTIFIED_PORTFOLIO_ORDER),
                    "portfolio_policy": _CERTIFIED_PORTFOLIO_POLICY,
                    "selected_strategy": _TERMINAL_LAYER_CONTINUATION_STRATEGY,
                    "structural_attempt_count": 2,
                    "preceding_certified_layer_failure": layer_failure,
                }
            )
            raise IrregularSlotPackingError(
                str(continuation_error), report=failure
            ) from continuation_error
        report = dict(result.report)
        report.update(
            {
                "portfolio_order": list(_CERTIFIED_PORTFOLIO_ORDER),
                "portfolio_policy": _CERTIFIED_PORTFOLIO_POLICY,
                "selected_strategy": _TERMINAL_LAYER_CONTINUATION_STRATEGY,
                "structural_attempt_count": 2,
                "preceding_certified_layer_failure": layer_failure,
            }
        )
        return IrregularSlotPackingResult(result.placements, report)

    report = dict(result.report)
    report.update(
        {
            "portfolio_order": list(_CERTIFIED_PORTFOLIO_ORDER),
            "portfolio_policy": _CERTIFIED_PORTFOLIO_POLICY,
            "selected_strategy": _GLOBAL_LAYERS_STRATEGY,
            "structural_attempt_count": 1,
            "preceding_certified_layer_failure": None,
        }
    )
    return IrregularSlotPackingResult(result.placements, report)


__all__ = [
    "IrregularSlotPackingError",
    "IrregularSlotPackingResult",
    "IrregularSlotPlacement",
    "IrregularSlotRequest",
    "OrientedExtent",
    "certified_slot_portfolio_problems",
    "global_layers_maxrect_failure_problems",
    "maximal_empty_boxes_certificate_problems",
    "global_layers_maxrect_certificate_problems",
    "terminal_layer_exact_continuation_certificate_problems",
    "oriented_extents_from_vertices",
    "pack_irregular_slots",
]
