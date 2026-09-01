"""Inicialización 3D certificada mediante cajas vacías máximas solapantes.

Cada AABB orientada se centra en un ``slot`` ampliado por la separación pedida.
Al ocuparlo se resta de *todas* las cajas libres que intersecta, se generan
hasta seis restos axiales y se podan degenerados, duplicados y contenidos. Las
cajas libres pueden solaparse, pero ninguna contiene volumen ocupado; esta es
la generalización tridimensional de MaxRects y evita los planos de corte
irreversibles de una partición guillotina.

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
_MINIMUM_USEFUL_FREE_SPAN = 5.0
_GUILLOTINE_CHOICE_NAMESPACES = (
    "irregular_slot_choice",
    *(
        f"irregular_slot_choice_retry_{restart_index}"
        for restart_index in range(1, 7)
    ),
)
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
_GLOBAL_LAYER_CORNER_POLICY = (
    "lower_xz_corner_with_height_slack_first_layer_candidate"
)


class IrregularSlotPackingError(ValueError):
    """Indica entrada inválida o agotamiento estructural del empaque certificado."""

    def __init__(self, message: str, *, report: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.report = dict(report or {})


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
    """Devuelve divergencias de cualquiera de las dos rutas globales de slots.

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
    if strategy not in {
        "deterministic_global_layers_maxrect",
        "deterministic_concentrated_guillotine",
        "deterministic_concentrated_guillotine_restarts",
    }:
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
    if strategy == "deterministic_global_layers_maxrect":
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
    elif strategy in {
        "deterministic_concentrated_guillotine",
        "deterministic_concentrated_guillotine_restarts",
    }:
        if gate.get("guillotine_capacity_gate") is not True:
            problems.append("slot_capacity_gate.guillotine_capacity_gate is not true")
        if gate.get("minimum_useful_free_span") != _MINIMUM_USEFUL_FREE_SPAN:
            problems.append("slot_capacity_gate.minimum_useful_free_span differs")
        if gate.get("split_policy") != (
            "minimum_dead_volume_then_maximum_volume_concentration"
        ):
            problems.append("slot_capacity_gate.split_policy changed")
        primary = gate.get("global_layers_maxrect_attempt")
        if not (
            isinstance(primary, Mapping)
            and primary.get("valid") is False
            and primary.get("reason") == "global_layers_maxrect_exhausted"
        ):
            problems.append("global_layers_maxrect_attempt is not a certified failure")
        attempts = gate.get("concentrated_guillotine_attempts")
        expected_attempt_count = gate.get("guillotine_attempt_count")
        restarts_used = gate.get("restarts_used")
        if (
            not isinstance(attempts, list)
            or not attempts
            or isinstance(expected_attempt_count, bool)
            or not isinstance(expected_attempt_count, (int, np.integer))
            or int(expected_attempt_count) != len(attempts)
            or isinstance(restarts_used, bool)
            or not isinstance(restarts_used, (int, np.integer))
            or int(restarts_used) != len(attempts) - 1
        ):
            problems.append("concentrated guillotine attempt history is invalid")
        else:
            expected_namespaces = _GUILLOTINE_CHOICE_NAMESPACES[: len(attempts)]
            observed_namespaces = tuple(
                attempt.get("choice_namespace")
                if isinstance(attempt, Mapping)
                else None
                for attempt in attempts
            )
            if observed_namespaces != expected_namespaces:
                problems.append("concentrated guillotine namespaces changed")
            for index, attempt in enumerate(attempts[:-1]):
                if not (
                    isinstance(attempt, Mapping)
                    and attempt.get("valid") is False
                    and attempt.get("reason")
                    == "concentrated_guillotine_exhausted"
                    and attempt.get("restart_index") == index
                ):
                    problems.append(
                        "concentrated guillotine failure history is invalid"
                    )
                    break
            final_attempt = attempts[-1]
            if not (
                isinstance(final_attempt, Mapping)
                and final_attempt.get("valid") is True
                and final_attempt.get("restart_index") == len(attempts) - 1
                and final_attempt.get("placed_count") == particle_count
            ):
                problems.append("concentrated guillotine final attempt is invalid")
            expected_strategy = (
                "deterministic_concentrated_guillotine"
                if len(attempts) == 1
                else "deterministic_concentrated_guillotine_restarts"
            )
            if strategy != expected_strategy:
                problems.append("concentrated guillotine strategy/restarts differ")
            if gate.get("choice_namespace") != expected_namespaces[-1]:
                problems.append("concentrated guillotine winning namespace changed")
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


def _split_box(
    free_box: _FreeBox,
    slot_lengths: np.ndarray,
    order: tuple[int, int, int],
    corner: tuple[int, int, int],
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray, tuple[_FreeBox, ...]]:
    slot_lower = np.where(np.asarray(corner, dtype=bool), free_box.upper - slot_lengths, free_box.lower)
    slot_upper = slot_lower + slot_lengths
    children: list[_FreeBox] = []
    processed: set[int] = set()
    for axis in order:
        child_lower = np.array(free_box.lower, copy=True)
        child_upper = np.array(free_box.upper, copy=True)
        if corner[axis]:
            child_upper[axis] = slot_lower[axis]
        else:
            child_lower[axis] = slot_upper[axis]
        for previous in processed:
            child_lower[previous] = slot_lower[previous]
            child_upper[previous] = slot_upper[previous]
        processed.add(axis)
        if child_upper[axis] - child_lower[axis] > tolerance:
            children.append(_FreeBox(child_lower, child_upper))
    return slot_lower, slot_upper, tuple(children)


def _candidate_score(
    free_box: _FreeBox,
    slot_lengths: np.ndarray,
    order: tuple[int, int, int],
    corner: tuple[int, int, int],
    tolerance: float,
    orientation_priority: int,
    free_index: int,
) -> tuple[float, ...]:
    _, _, children = _split_box(free_box, slot_lengths, order, corner, tolerance)
    unusable_volume = math.fsum(
        child.volume
        for child in children
        if float(np.min(child.lengths)) < _MINIMUM_USEFUL_FREE_SPAN
    )
    concentration = math.fsum(child.volume * child.volume for child in children)
    largest_child = max((child.volume for child in children), default=0.0)
    return (
        free_box.volume,
        math.prod(float(value) for value in slot_lengths),
        unusable_volume,
        -concentration,
        -largest_child,
        float(orientation_priority),
        float(free_index),
        float(order[0]),
        float(order[1]),
        float(order[2]),
    )


_SlotChoice = tuple[
    tuple[float, ...],
    int,
    int,
    tuple[int, int, int],
    np.ndarray,
]


def _select_slot_candidate(
    free_boxes: Sequence[_FreeBox],
    candidates: Sequence[OrientedExtent],
    *,
    separation: float,
    corner: tuple[int, int, int],
    tolerance: float,
    priorities: np.ndarray,
) -> _SlotChoice | None:
    """Selecciona exactamente el mínimo del score sin evaluar sufijos perdedores.

    ``_candidate_score`` es lexicográfico: primero compara el volumen de la
    caja libre y después el volumen del slot. Por tanto, ningún criterio de
    partición ni desempate posterior puede hacer ganar una pareja cuyo prefijo sea mayor.
    Se conserva la expresión original del score para los finalistas y el orden
    original de caja, orientación y permutación dentro de cada grupo empatado.
    """

    if not free_boxes or not candidates:
        return None

    slot_lengths_by_orientation = tuple(
        candidate.extents + separation for candidate in candidates
    )
    slot_lengths_matrix = np.asarray(slot_lengths_by_orientation, dtype=float)
    slot_volumes = tuple(
        math.prod(float(value) for value in slot_lengths)
        for slot_lengths in slot_lengths_by_orientation
    )
    free_records = tuple(
        (free_box.lengths, free_box.volume) for free_box in free_boxes
    )
    ordered_free_indices = sorted(
        range(len(free_boxes)),
        key=lambda index: (free_records[index][1], index),
    )

    finalists: list[tuple[int, int]] = []
    cursor = 0
    while cursor < len(ordered_free_indices):
        group_start = cursor
        group_volume = free_records[ordered_free_indices[cursor]][1]
        while (
            cursor < len(ordered_free_indices)
            and free_records[ordered_free_indices[cursor]][1] == group_volume
        ):
            cursor += 1

        minimum_slot_volume: float | None = None
        group_finalists: list[tuple[int, int]] = []
        for free_index in ordered_free_indices[group_start:cursor]:
            free_lengths = free_records[free_index][0]
            fitting = np.flatnonzero(
                np.all(slot_lengths_matrix <= free_lengths, axis=1)
            )
            for raw_orientation_index in fitting:
                orientation_index = int(raw_orientation_index)
                slot_volume = slot_volumes[orientation_index]
                if minimum_slot_volume is None or slot_volume < minimum_slot_volume:
                    minimum_slot_volume = slot_volume
                    group_finalists = [(free_index, orientation_index)]
                elif slot_volume == minimum_slot_volume:
                    group_finalists.append((free_index, orientation_index))
        if group_finalists:
            finalists = group_finalists
            break

    best: _SlotChoice | None = None
    for free_index, orientation_index in finalists:
        free_box = free_boxes[free_index]
        slot_lengths = slot_lengths_by_orientation[orientation_index]
        for order in permutations(range(3)):
            score = _candidate_score(
                free_box,
                slot_lengths,
                order,
                corner,
                tolerance,
                int(priorities[orientation_index]),
                free_index,
            )
            selected = (
                score,
                free_index,
                orientation_index,
                order,
                slot_lengths,
            )
            if best is None or selected[0] < best[0]:
                best = selected
    return best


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


def _pack_concentrated_guillotine(
    *,
    requests: Sequence[IrregularSlotRequest],
    candidate_map: Mapping[str, tuple[OrientedExtent, ...]],
    box_lower: np.ndarray,
    box_upper: np.ndarray,
    lengths: np.ndarray,
    separation: float,
    tolerance: float,
    orientation_candidates: int,
    minimum_slot_volumes: Mapping[str, float],
    minimum_requested_volume: float,
    box_volume: float,
    slot_region_lower: np.ndarray,
    slot_region_upper: np.ndarray,
    primary_failure: Mapping[str, Any],
    seed: int,
    restart_index: int = 0,
    previous_attempts: tuple[Mapping[str, Any], ...] = (),
) -> IrregularSlotPackingResult:
    """Segunda partición all-slot para gradaciones muy polidispersas.

    La ruta de capas es especialmente eficaz para los casos G4 densos. En la
    gradación G1, sin embargo, una capa alta puede inmovilizar volumen XZ que
    los granos pequeños sí podrían usar. Este reintento sigue siendo una
    partición exacta de cajas libres 3D: penaliza restos demasiado delgados y,
    entre cortes igualmente utilizables, concentra el volumen en pocos hijos.
    No mueve ni escala geometrías y no acepta ningún solape AABB.
    """

    minimum_slot_longest = {
        _stable_id_key(request.particle_id): min(
            float(np.max(candidate.extents + separation))
            for candidate in candidate_map[_stable_id_key(request.particle_id)]
        )
        for request in requests
    }
    ranked = sorted(
        requests,
        key=lambda item: (
            -minimum_slot_volumes[_stable_id_key(item.particle_id)],
            -minimum_slot_longest[_stable_id_key(item.particle_id)],
            _stable_id_key(item.particle_id),
        ),
    )
    free_boxes = [
        _FreeBox(
            np.array(slot_region_lower, copy=True),
            np.array(slot_region_upper, copy=True),
        )
    ]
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
    half_separation = 0.5 * float(separation)

    choice_namespace = _GUILLOTINE_CHOICE_NAMESPACES[restart_index]
    for rank, request in enumerate(ranked, start=1):
        key = _stable_id_key(request.particle_id)
        candidates = candidate_map[key]
        choice_rng = np.random.default_rng(
            _subseed(int(seed), choice_namespace, request.particle_id)
        )
        priority_order = choice_rng.permutation(len(candidates))
        priorities = np.empty(len(candidates), dtype=int)
        priorities[priority_order] = np.arange(len(candidates))
        corner = tuple(int(value) for value in choice_rng.integers(0, 2, size=3))
        best = _select_slot_candidate(
            free_boxes,
            candidates,
            separation=separation,
            corner=corner,
            tolerance=split_tolerance,
            priorities=priorities,
        )
        if best is None:
            fallback_failure = {
                "valid": False,
                "reason": "concentrated_guillotine_exhausted",
                "choice_namespace": choice_namespace,
                "restart_index": restart_index,
                "particle_id": request.particle_id,
                "rank": rank,
                "particle_count": len(ranked),
                "remaining_free_box_count": len(free_boxes),
                "placed_count": len(placements),
                "minimum_requested_slot_volume": minimum_requested_volume,
                "occupied_slot_volume_before_failure": occupied_slot_volume,
            }
            failed_attempts = (*previous_attempts, fallback_failure)
            next_restart_index = restart_index + 1
            if next_restart_index < len(_GUILLOTINE_CHOICE_NAMESPACES):
                return _pack_concentrated_guillotine(
                    requests=requests,
                    candidate_map=candidate_map,
                    box_lower=box_lower,
                    box_upper=box_upper,
                    lengths=lengths,
                    separation=separation,
                    tolerance=tolerance,
                    orientation_candidates=orientation_candidates,
                    minimum_slot_volumes=minimum_slot_volumes,
                    minimum_requested_volume=minimum_requested_volume,
                    box_volume=box_volume,
                    slot_region_lower=slot_region_lower,
                    slot_region_upper=slot_region_upper,
                    primary_failure=primary_failure,
                    seed=seed,
                    restart_index=next_restart_index,
                    previous_attempts=failed_attempts,
                )
            combined = dict(primary_failure)
            combined["concentrated_guillotine_attempts"] = [
                dict(attempt) for attempt in failed_attempts
            ]
            raise IrregularSlotPackingError(
                "global layers/maxrect and all bounded concentrated guillotine "
                f"attempts exhausted at restart {restart_index}, rank {rank}",
                report=combined,
            )
        _, free_index, orientation_index, order, slot_lengths = best
        free_box = free_boxes.pop(free_index)
        slot_lower, slot_upper, children = _split_box(
            free_box,
            slot_lengths,
            order,
            corner,
            split_tolerance,
        )
        free_boxes.extend(children)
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

    placements.sort(key=lambda item: _stable_id_key(item.particle_id))
    successful_attempt = {
        "valid": True,
        "choice_namespace": choice_namespace,
        "restart_index": restart_index,
        "placed_count": len(placements),
    }
    attempt_history = (*previous_attempts, successful_attempt)
    return IrregularSlotPackingResult(
        tuple(placements),
        {
            "valid": True,
            "strategy": (
                "deterministic_concentrated_guillotine"
                if restart_index == 0
                else "deterministic_concentrated_guillotine_restarts"
            ),
            "dimension": 3,
            "particle_count": len(placements),
            "seed": int(seed),
            "box": lengths.tolist(),
            "box_lower": box_lower.tolist(),
            "box_upper": box_upper.tolist(),
            "box_volume": box_volume,
            "slot_region_lower": slot_region_lower.tolist(),
            "slot_region_upper": slot_region_upper.tolist(),
            "slot_region_volume": math.prod(
                float(value) for value in slot_region_upper - slot_region_lower
            ),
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
            "choice_namespace": choice_namespace,
            "guillotine_attempt_count": len(attempt_history),
            "restarts_used": restart_index,
            "concentrated_guillotine_attempts": [
                dict(attempt) for attempt in attempt_history
            ],
            "aabb_inside_container": True,
            "aabb_pairwise_interior_disjoint": True,
            "certified_pairwise_aabb_separation": float(separation),
            "certified_wall_clearance": float(separation),
            "deterministic_ordering_by_particle_id": True,
            "global_dimension_priority": "descending_minimum_volume_then_longest_side",
            "minimum_useful_free_span": _MINIMUM_USEFUL_FREE_SPAN,
            "split_policy": "minimum_dead_volume_then_maximum_volume_concentration",
            "guillotine_capacity_gate": True,
            "global_layers_maxrect_attempt": dict(primary_failure),
        },
    )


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
            return _pack_concentrated_guillotine(
                requests=requests,
                candidate_map=candidate_map,
                box_lower=box_lower,
                box_upper=box_upper,
                lengths=lengths,
                separation=float(separation),
                tolerance=float(tolerance),
                orientation_candidates=orientation_candidates,
                minimum_slot_volumes=minimum_slot_volumes,
                minimum_requested_volume=minimum_requested_volume,
                box_volume=box_volume,
                slot_region_lower=slot_region_lower,
                slot_region_upper=slot_region_upper,
                primary_failure=primary_failure,
                seed=int(seed),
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
        "strategy": "deterministic_global_layers_maxrect",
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
    """Construye directamente un certificado global MEB sin contactos.

    El punto de entrada productivo no ejecuta capas, particiones guillotina,
    reinicios ni un solver de rescate. Si la representación MEB se agota, el
    fallo estructural se propaga inmediatamente con su reporte certificado.
    """

    return _pack_maximal_empty_boxes(
        particles,
        box,
        seed,
        separation=separation,
        tolerance=tolerance,
        orientation_candidates=orientation_candidates,
    )


__all__ = [
    "IrregularSlotPackingError",
    "IrregularSlotPackingResult",
    "IrregularSlotPlacement",
    "IrregularSlotRequest",
    "OrientedExtent",
    "maximal_empty_boxes_certificate_problems",
    "global_layers_maxrect_certificate_problems",
    "oriented_extents_from_vertices",
    "pack_irregular_slots",
]
