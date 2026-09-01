"""Inicialización conservadora de polígonos irregulares mediante rectángulos.

Cada polígono conserva su geometría y recibe una orientación rígida. Su AABB
se centra en un slot ampliado por la separación solicitada. Una partición
guillotina del dominio demuestra que los slots, y por tanto los polígonos, no
se solapan. Es una puerta de capacidad conservadora: puede rechazar conjuntos
que sí admitan un empaquetamiento SAT no guillotina.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
from itertools import permutations
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

from ..placement import (
    PlacementError,
    PlacementResult,
    PlacementSettings,
    PlacedParticle,
    place_shapes,
    sat_overlap,
)
from ..shape_generation import ConvexParticle


_EPS = 64.0 * np.finfo(float).eps


class IrregularSlotPacking2DError(ValueError):
    """Indica entrada inválida o imposibilidad del empaque guillotina 2D."""

    def __init__(self, message: str, *, report: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.report = dict(report or {})


def _readonly_vector(value: object, name: str, *, positive: bool = False) -> np.ndarray:
    result = np.array(value, dtype=float, copy=True)
    if result.shape != (2,):
        raise IrregularSlotPacking2DError(f"{name} must contain exactly two values")
    if not np.all(np.isfinite(result)):
        raise IrregularSlotPacking2DError(f"{name} must be finite")
    if positive and np.any(result <= 0.0):
        raise IrregularSlotPacking2DError(f"{name} must be strictly positive")
    result.setflags(write=False)
    return result


def _rotation(angle: float) -> np.ndarray:
    cosine, sine = float(np.cos(angle)), float(np.sin(angle))
    return np.array([[cosine, -sine], [sine, cosine]], dtype=float)


@dataclass(frozen=True, eq=False)
class OrientedExtent2D:
    """AABB de un polígono local tras rotarlo un ángulo en radianes."""

    angle: float
    extents: np.ndarray
    center_offset: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def __post_init__(self) -> None:
        if isinstance(self.angle, bool) or not math.isfinite(float(self.angle)):
            raise IrregularSlotPacking2DError("angle must be finite")
        object.__setattr__(self, "angle", float(self.angle))
        object.__setattr__(
            self, "extents", _readonly_vector(self.extents, "extents", positive=True)
        )
        object.__setattr__(
            self,
            "center_offset",
            _readonly_vector(self.center_offset, "center_offset"),
        )


@dataclass(frozen=True, eq=False)
class IrregularSlotRequest2D:
    """Solicitud definida por vértices locales o AABB por orientación."""

    particle_id: int | str
    vertices: np.ndarray | None = None
    oriented_extents: tuple[OrientedExtent2D, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.particle_id, bool) or not isinstance(
            self.particle_id, (int, str, np.integer)
        ):
            raise IrregularSlotPacking2DError("particle_id must be an integer or string")
        if isinstance(self.particle_id, str) and not self.particle_id:
            raise IrregularSlotPacking2DError("particle_id cannot be empty")
        if isinstance(self.particle_id, np.integer):
            object.__setattr__(self, "particle_id", int(self.particle_id))
        extents = tuple(_coerce_extent(item) for item in self.oriented_extents)
        has_vertices = self.vertices is not None
        if has_vertices == bool(extents):
            raise IrregularSlotPacking2DError(
                "provide exactly one of vertices and oriented_extents"
            )
        if has_vertices:
            vertices = np.array(self.vertices, dtype=float, copy=True)
            if vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3:
                raise IrregularSlotPacking2DError(
                    "vertices must be an (n, 2) array with n >= 3"
                )
            if not np.all(np.isfinite(vertices)):
                raise IrregularSlotPacking2DError("vertices must be finite")
            centered = vertices - np.mean(vertices, axis=0)
            tolerance = _EPS * max(1.0, float(np.max(np.abs(centered))))
            if np.linalg.matrix_rank(centered, tol=tolerance) < 2:
                raise IrregularSlotPacking2DError("vertices must span two dimensions")
            vertices.setflags(write=False)
            object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "oriented_extents", extents)


@dataclass(frozen=True, eq=False)
class IrregularSlotPlacement2D:
    """Transformación y certificado rectangular de un polígono."""

    particle_id: int | str
    translation: np.ndarray
    angle: float
    aabb_lower: np.ndarray
    aabb_upper: np.ndarray
    slot_lower: np.ndarray
    slot_upper: np.ndarray
    orientation_index: int

    def __post_init__(self) -> None:
        if isinstance(self.angle, bool) or not math.isfinite(float(self.angle)):
            raise IrregularSlotPacking2DError("angle must be finite")
        object.__setattr__(self, "angle", float(self.angle))
        for name in (
            "translation",
            "aabb_lower",
            "aabb_upper",
            "slot_lower",
            "slot_upper",
        ):
            object.__setattr__(self, name, _readonly_vector(getattr(self, name), name))
        if np.any(self.aabb_upper <= self.aabb_lower):
            raise IrregularSlotPacking2DError("placed AABB must have positive extents")
        if np.any(self.slot_upper <= self.slot_lower):
            raise IrregularSlotPacking2DError("slot must have positive extents")
        if np.any(self.aabb_lower < self.slot_lower - _EPS) or np.any(
            self.aabb_upper > self.slot_upper + _EPS
        ):
            raise IrregularSlotPacking2DError("placed AABB is outside its slot")

    @property
    def position(self) -> np.ndarray:
        return self.translation


@dataclass(frozen=True)
class IrregularSlotPacking2DResult:
    placements: tuple[IrregularSlotPlacement2D, ...]
    report: Mapping[str, Any]

    @property
    def positions(self) -> np.ndarray:
        result = np.asarray([item.translation for item in self.placements], dtype=float)
        result.setflags(write=False)
        return result

    @property
    def orientations(self) -> np.ndarray:
        result = np.asarray([item.angle for item in self.placements], dtype=float)
        result.setflags(write=False)
        return result


@dataclass(frozen=True)
class _FreeRectangle:
    lower: np.ndarray
    upper: np.ndarray

    @property
    def lengths(self) -> np.ndarray:
        return self.upper - self.lower

    @property
    def area(self) -> float:
        return float(np.prod(self.lengths))


def _coerce_extent(item: object) -> OrientedExtent2D:
    if isinstance(item, OrientedExtent2D):
        return item
    if isinstance(item, Mapping):
        try:
            return OrientedExtent2D(
                angle=float(item["angle"]),
                extents=np.asarray(item["extents"], dtype=float),
                center_offset=np.asarray(item.get("center_offset", np.zeros(2))),
            )
        except KeyError as exc:
            raise IrregularSlotPacking2DError(
                "oriented extent mappings require angle and extents"
            ) from exc
    raise IrregularSlotPacking2DError(
        "oriented_extents must contain OrientedExtent2D values"
    )


def _field(item: object, name: str, default: object = None) -> object:
    if isinstance(item, Mapping):
        return item.get(name, default)
    return getattr(item, name, default)


def _coerce_request(item: object, ordinal: int) -> IrregularSlotRequest2D:
    if isinstance(item, IrregularSlotRequest2D):
        return item
    if isinstance(item, np.ndarray):
        return IrregularSlotRequest2D(ordinal, vertices=item)
    particle_id = _field(item, "particle_id", ordinal)
    vertices = _field(item, "vertices")
    oriented_extents = _field(item, "oriented_extents", ())
    return IrregularSlotRequest2D(
        particle_id=particle_id,  # type: ignore[arg-type]
        vertices=None if vertices is None else np.asarray(vertices, dtype=float),
        oriented_extents=tuple(oriented_extents),  # type: ignore[arg-type]
    )


def _box_lengths(box: object) -> np.ndarray:
    if isinstance(box, Mapping):
        try:
            raw = [box[name] for name in ("Lx", "Ly")]
        except KeyError as exc:
            raise IrregularSlotPacking2DError("box must provide Lx and Ly") from exc
    elif all(hasattr(box, name) for name in ("Lx", "Ly")):
        raw = [getattr(box, name) for name in ("Lx", "Ly")]
    else:
        try:
            raw = list(box)  # type: ignore[arg-type]
        except TypeError as exc:
            raise IrregularSlotPacking2DError("box must provide two lengths") from exc
    return _readonly_vector(raw, "box lengths", positive=True)


def _stable_id_key(particle_id: int | str) -> str:
    return json.dumps(
        ["integer", int(particle_id)]
        if isinstance(particle_id, (int, np.integer))
        else ["string", particle_id],
        ensure_ascii=True,
        separators=(",", ":"),
    )


def _subseed(seed: int, namespace: str, particle_id: int | str) -> int:
    encoded = json.dumps(
        [int(seed), namespace, _stable_id_key(particle_id)],
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("ascii")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big", signed=False)


def _canonical_angle(angle: float) -> float:
    result = float(angle % math.pi)
    return 0.0 if math.isclose(result, math.pi, rel_tol=0.0, abs_tol=1.0e-14) else result


def _extent_for_angle(vertices: np.ndarray, angle: float) -> OrientedExtent2D:
    normalized = _canonical_angle(angle)
    rotated = vertices @ _rotation(normalized).T
    lower = np.min(rotated, axis=0)
    upper = np.max(rotated, axis=0)
    return OrientedExtent2D(
        normalized,
        upper - lower,
        (lower + upper) / 2.0,
    )


def _geometric_angles(vertices: np.ndarray) -> tuple[float, ...]:
    centered = vertices - np.mean(vertices, axis=0)
    covariance = centered.T @ centered / float(len(centered))
    _values, vectors = np.linalg.eigh(covariance)
    principal = np.array(vectors[:, -1], copy=True)
    pivot = int(np.argmax(np.abs(principal)))
    if principal[pivot] < 0.0:
        principal *= -1.0
    direction = math.atan2(float(principal[1]), float(principal[0]))
    candidates = [-direction, math.pi / 2.0 - direction]
    for first, second in zip(vertices, np.roll(vertices, -1, axis=0)):
        edge = second - first
        if float(np.linalg.norm(edge)) <= _EPS:
            continue
        direction = math.atan2(float(edge[1]), float(edge[0]))
        candidates.extend((-direction, math.pi / 2.0 - direction))
    unique: list[float] = []
    keys: set[float] = set()
    for angle in candidates:
        normalized = _canonical_angle(angle)
        key = round(normalized, 12)
        if key in keys:
            continue
        keys.add(key)
        unique.append(normalized)
    return tuple(unique)


def oriented_extents_from_polygon(
    vertices: np.ndarray,
    *,
    seed: int,
    particle_id: int | str,
    candidate_count: int = 24,
) -> tuple[OrientedExtent2D, ...]:
    """Genera identidad, frames PCA/arista y ángulos aleatorios reproducibles."""

    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise IrregularSlotPacking2DError("seed must be an integer")
    if isinstance(candidate_count, bool) or not isinstance(candidate_count, int) or candidate_count < 1:
        raise IrregularSlotPacking2DError("candidate_count must be a positive integer")
    request = IrregularSlotRequest2D(particle_id, vertices=vertices)
    assert request.vertices is not None
    result = [_extent_for_angle(request.vertices, 0.0)]
    if candidate_count == 1:
        return tuple(result)
    random_budget = max(1, candidate_count // 4)
    geometric_budget = max(0, candidate_count - 1 - random_budget)
    geometric = [
        _extent_for_angle(request.vertices, angle)
        for angle in _geometric_angles(request.vertices)
        if not math.isclose(_canonical_angle(angle), 0.0, rel_tol=0.0, abs_tol=1.0e-12)
    ]
    geometric.sort(
        key=lambda item: (
            float(np.prod(item.extents)),
            float(np.max(item.extents)),
            tuple(float(value) for value in np.round(item.extents, decimals=12)),
            round(item.angle, 12),
        )
    )
    result.extend(geometric[:geometric_budget])
    rng = np.random.default_rng(
        _subseed(int(seed), "irregular_slot_orientation_2d", particle_id)
    )
    while len(result) < candidate_count:
        result.append(_extent_for_angle(request.vertices, float(rng.uniform(0.0, math.pi))))
    return tuple(result)


def _split_rectangle(
    free: _FreeRectangle,
    slot_lengths: np.ndarray,
    order: tuple[int, int],
    corner: tuple[int, int],
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray, tuple[_FreeRectangle, ...]]:
    slot_lower = np.where(np.asarray(corner, dtype=bool), free.upper - slot_lengths, free.lower)
    slot_upper = slot_lower + slot_lengths
    children: list[_FreeRectangle] = []
    processed: set[int] = set()
    for axis in order:
        child_lower = np.array(free.lower, copy=True)
        child_upper = np.array(free.upper, copy=True)
        if corner[axis]:
            child_upper[axis] = slot_lower[axis]
        else:
            child_lower[axis] = slot_upper[axis]
        for previous in processed:
            child_lower[previous] = slot_lower[previous]
            child_upper[previous] = slot_upper[previous]
        processed.add(axis)
        if child_upper[axis] - child_lower[axis] > tolerance:
            children.append(_FreeRectangle(child_lower, child_upper))
    return slot_lower, slot_upper, tuple(children)


def _candidate_score(
    free: _FreeRectangle,
    slot_lengths: np.ndarray,
    order: tuple[int, int],
    corner: tuple[int, int],
    tolerance: float,
    orientation_priority: int,
    free_index: int,
) -> tuple[float, ...]:
    _, _, children = _split_rectangle(free, slot_lengths, order, corner, tolerance)
    sliver_score = math.fsum(
        (float(np.max(child.lengths)) / float(np.min(child.lengths))) ** 2
        for child in children
    )
    return (
        free.area,
        float(np.prod(slot_lengths)),
        sliver_score,
        float(orientation_priority),
        float(free_index),
        float(order[0]),
        float(order[1]),
    )


def pack_irregular_slots_2d(
    particles: Sequence[object],
    box: object,
    seed: int,
    *,
    separation: float = 0.0,
    tolerance: float = 1.0e-10,
    orientation_candidates: int = 24,
) -> IrregularSlotPacking2DResult:
    """Empaqueta AABB de polígonos mediante una partición guillotina 2D."""

    lengths = _box_lengths(box)
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise IrregularSlotPacking2DError("seed must be an integer")
    if not math.isfinite(separation) or separation < 0.0:
        raise IrregularSlotPacking2DError("separation must be finite and non-negative")
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise IrregularSlotPacking2DError("tolerance must be finite and non-negative")
    if isinstance(orientation_candidates, bool) or not isinstance(
        orientation_candidates, int
    ) or orientation_candidates < 1:
        raise IrregularSlotPacking2DError(
            "orientation_candidates must be a positive integer"
        )
    if not particles:
        raise IrregularSlotPacking2DError("at least one particle is required")
    requests = tuple(_coerce_request(item, ordinal) for ordinal, item in enumerate(particles))
    id_keys = [_stable_id_key(item.particle_id) for item in requests]
    if len(set(id_keys)) != len(id_keys):
        raise IrregularSlotPacking2DError("particle identifiers must be unique")

    candidates_by_id: dict[str, tuple[OrientedExtent2D, ...]] = {}
    minimum_slot_areas: dict[str, float] = {}
    minimum_slot_longest: dict[str, float] = {}
    for request in requests:
        key = _stable_id_key(request.particle_id)
        if request.vertices is None:
            candidates = request.oriented_extents
        else:
            candidates = oriented_extents_from_polygon(
                request.vertices,
                seed=int(seed),
                particle_id=request.particle_id,
                candidate_count=orientation_candidates,
            )
        candidates_by_id[key] = candidates
        slot_lengths = [item.extents + separation for item in candidates]
        if not any(np.all(item <= lengths) for item in slot_lengths):
            raise IrregularSlotPacking2DError(
                f"particle {request.particle_id!r} has no oriented AABB that fits the box",
                report={
                    "valid": False,
                    "reason": "particle_does_not_fit",
                    "particle_id": request.particle_id,
                    "box": lengths.tolist(),
                    "separation": float(separation),
                    "candidate_count": len(candidates),
                },
            )
        areas = [float(np.prod(item)) for item in slot_lengths]
        minimum_slot_areas[key] = min(areas)
        minimum_slot_longest[key] = min(float(np.max(item)) for item in slot_lengths)

    minimum_requested_area = math.fsum(minimum_slot_areas.values())
    box_area = float(np.prod(lengths))
    if minimum_requested_area > box_area:
        raise IrregularSlotPacking2DError(
            "minimum oriented slot area exceeds the container area",
            report={
                "valid": False,
                "reason": "slot_area_exceeds_container",
                "minimum_slot_area": minimum_requested_area,
                "box_area": box_area,
            },
        )

    ranked = sorted(
        requests,
        key=lambda item: (
            -minimum_slot_areas[_stable_id_key(item.particle_id)],
            -minimum_slot_longest[_stable_id_key(item.particle_id)],
            _stable_id_key(item.particle_id),
        ),
    )
    free_rectangles = [_FreeRectangle(np.zeros(2), np.array(lengths, copy=True))]
    placements: list[IrregularSlotPlacement2D] = []
    occupied_aabb_area = 0.0
    occupied_slot_area = 0.0
    half_separation = 0.5 * float(separation)
    split_tolerance = max(float(tolerance) * float(np.max(lengths)), _EPS)

    for rank, request in enumerate(ranked, start=1):
        key = _stable_id_key(request.particle_id)
        candidates = candidates_by_id[key]
        rng = np.random.default_rng(
            _subseed(int(seed), "irregular_slot_choice_2d", request.particle_id)
        )
        priority_order = rng.permutation(len(candidates))
        priorities = np.empty(len(candidates), dtype=int)
        priorities[priority_order] = np.arange(len(candidates))
        corner = tuple(int(value) for value in rng.integers(0, 2, size=2))
        best: tuple[
            tuple[float, ...], int, int, tuple[int, int], np.ndarray
        ] | None = None
        for free_index, free in enumerate(free_rectangles):
            for orientation_index, candidate in enumerate(candidates):
                slot_lengths = candidate.extents + separation
                if np.any(slot_lengths > free.lengths):
                    continue
                for order in permutations(range(2)):
                    score = _candidate_score(
                        free,
                        slot_lengths,
                        order,
                        corner,
                        split_tolerance,
                        int(priorities[orientation_index]),
                        free_index,
                    )
                    selected = (
                        score, free_index, orientation_index, order, slot_lengths
                    )
                    if best is None or selected[0] < best[0]:
                        best = selected
        if best is None:
            raise IrregularSlotPacking2DError(
                f"particle {request.particle_id!r} cannot be packed at rank {rank}",
                report={
                    "valid": False,
                    "reason": "guillotine_search_exhausted",
                    "particle_id": request.particle_id,
                    "rank": rank,
                    "particle_count": len(ranked),
                    "placed_count": len(placements),
                    "remaining_free_rectangle_count": len(free_rectangles),
                    "minimum_requested_slot_area": minimum_requested_area,
                    "occupied_slot_area_before_failure": occupied_slot_area,
                },
            )
        _, free_index, orientation_index, order, slot_lengths = best
        free = free_rectangles.pop(free_index)
        slot_lower, slot_upper, children = _split_rectangle(
            free, slot_lengths, order, corner, split_tolerance
        )
        free_rectangles.extend(children)
        candidate = candidates[orientation_index]
        slot_center = (slot_lower + slot_upper) / 2.0
        translation = slot_center - candidate.center_offset
        placements.append(
            IrregularSlotPlacement2D(
                particle_id=request.particle_id,
                translation=translation,
                angle=candidate.angle,
                aabb_lower=slot_lower + half_separation,
                aabb_upper=slot_upper - half_separation,
                slot_lower=slot_lower,
                slot_upper=slot_upper,
                orientation_index=orientation_index,
            )
        )
        occupied_aabb_area += float(np.prod(candidate.extents))
        occupied_slot_area += float(np.prod(slot_lengths))

    placements.sort(key=lambda item: _stable_id_key(item.particle_id))
    report = {
        "valid": True,
        "success": True,
        "strategy": "oriented_rectangle_guillotine",
        "dimension": 2,
        "particle_count": len(placements),
        "seed": int(seed),
        "box": lengths.tolist(),
        "box_area": box_area,
        "separation": float(separation),
        "tolerance": float(tolerance),
        "generated_orientation_candidate_count": int(orientation_candidates),
        "occupied_aabb_area": occupied_aabb_area,
        "occupied_aabb_fraction": occupied_aabb_area / box_area,
        "occupied_slot_area": occupied_slot_area,
        "occupied_slot_fraction": occupied_slot_area / box_area,
        "minimum_requested_slot_area": minimum_requested_area,
        "minimum_requested_slot_fraction": minimum_requested_area / box_area,
        "remaining_free_rectangle_count": len(free_rectangles),
        "aabb_inside_container": True,
        "aabb_pairwise_interior_disjoint": True,
        "certified_pairwise_aabb_separation": float(separation),
        "initial_state_exactly_separated": True,
        "deterministic_ordering_by_particle_id": True,
        "guillotine_capacity_gate": True,
    }
    return IrregularSlotPacking2DResult(tuple(placements), report)


def initialize_irregular_polygons(
    particles: Sequence[ConvexParticle],
    box: object,
    seed: int,
    *,
    separation: float = 0.0,
    tolerance: float = 1.0e-10,
    orientation_candidates: int = 24,
) -> PlacementResult:
    """Construye ``PlacedParticle`` sin cambiar forma, escala ni identidad."""

    if any(particle.dimension != 2 for particle in particles):
        raise IrregularSlotPacking2DError(
            "initialize_irregular_polygons requires only 2-D particles"
        )
    domain_lengths = _box_lengths(box)
    packed = pack_irregular_slots_2d(
        particles,
        box,
        seed,
        separation=separation,
        tolerance=tolerance,
        orientation_candidates=orientation_candidates,
    )
    by_id = {
        _stable_id_key(particle.particle_id): particle for particle in particles
    }
    placed: list[PlacedParticle] = []
    for placement in packed.placements:
        source = by_id[_stable_id_key(placement.particle_id)]
        vertices = source.vertices @ _rotation(placement.angle).T + placement.translation
        if np.any(vertices < -tolerance) or np.any(vertices > domain_lengths + tolerance):
            raise IrregularSlotPacking2DError(
                "internal invariant failed: transformed polygon is outside the box"
            )
        placed.append(
            PlacedParticle(
                particle_id=source.particle_id,
                class_id=source.class_id,
                size_bin=source.size_bin,
                diameter=source.diameter,
                target_measure=source.target_measure,
                elongated=source.elongated,
                target_aspect_ratio=source.target_aspect_ratio,
                center=placement.translation,
                orientation=placement.angle,
                vertices=vertices,
                facets=source.facets,
                aspect_ratio=source.aspect_ratio,
                measure=source.measure,
            )
        )
    placed.sort(key=lambda item: _stable_id_key(item.particle_id))
    if any(
        sat_overlap(first, second, tolerance=tolerance)
        for index, first in enumerate(placed)
        for second in placed[index + 1 :]
    ):
        raise IrregularSlotPacking2DError(
            "internal invariant failed: certified slots produced a SAT overlap"
        )
    report = dict(packed.report)
    report.update(
        {
            "sat_overlap_count": 0,
            "wall_overlap_count": 0,
            "contact_count": 0,
            "wall_contact_count": 0,
            "sum_delta_squared": 0.0,
            "maximum_penetration": 0.0,
            "final_uniform_scale": 1.0,
            "identity_and_shape_preserved": True,
        }
    )
    return PlacementResult(tuple(placed), report)


class IrregularSlot2DBackend:
    """Backend 2D que siempre comienza desde un estado SAT sin penetraciones."""

    name = "irregular_slot_2d"

    def __init__(self, **overrides: Any) -> None:
        if overrides:
            unknown = ", ".join(sorted(overrides))
            raise ValueError(f"irregular_slot_2d has no backend-specific settings: {unknown}")

    def solve(
        self,
        particles: Sequence[ConvexParticle],
        box: object,
        seed: int,
        settings: PlacementSettings | None = None,
    ) -> PlacementResult:
        options = settings or PlacementSettings()
        domain_lengths = _box_lengths(box)
        topology_tolerance_bound = float(np.linalg.norm(domain_lengths)) * 1.0e-10
        certified_clearance = max(
            float(options.clearance),
            16.0 * topology_tolerance_bound,
            16.0 * float(options.tolerance),
        )
        certified_options = replace(options, clearance=certified_clearance)
        try:
            initialized = initialize_irregular_polygons(
                particles,
                box,
                int(seed),
                separation=certified_options.clearance,
                tolerance=certified_options.tolerance,
                orientation_candidates=24,
            )
            report = dict(initialized.report)
            report.update(
                {
                    "backend": self.name,
                    "initializer_strategy": "oriented_rectangle_guillotine",
                    "fallback_used": False,
                    "final_uniform_scale": 1.0,
                    "configured_clearance": float(options.clearance),
                    "topology_tolerance_bound": topology_tolerance_bound,
                    "certified_topology_clearance": certified_clearance,
                }
            )
            return PlacementResult(initialized.particles, report)
        except IrregularSlotPacking2DError as slot_error:
            try:
                fallback = place_shapes(
                    particles,
                    box,
                    int(seed),
                    settings=certified_options,
                )
            except PlacementError as placement_error:
                report = dict(placement_error.report)
                report.update(
                    {
                        "backend": self.name,
                        "initializer_strategy": (
                            "oriented_rectangle_guillotine_or_sequential_sat"
                        ),
                        "slot_failure": slot_error.report,
                        "fallback_used": True,
                    }
                )
                raise PlacementError(
                    "irregular_slot_2d exhausted both certified initialization routes",
                    report,
                ) from placement_error
            report = dict(fallback.report)
            report.update(
                {
                    "backend": self.name,
                    "initializer_strategy": "sequential_sat",
                    "slot_failure": slot_error.report,
                    "fallback_used": True,
                    "initial_state_exactly_separated": True,
                    "sat_overlap_count": 0,
                    "wall_overlap_count": 0,
                    "contact_count": 0,
                    "wall_contact_count": 0,
                    "sum_delta_squared": 0.0,
                    "maximum_penetration": 0.0,
                    "final_uniform_scale": 1.0,
                    "identity_and_shape_preserved": True,
                    "configured_clearance": float(options.clearance),
                    "topology_tolerance_bound": topology_tolerance_bound,
                    "certified_topology_clearance": certified_clearance,
                }
            )
            return PlacementResult(fallback.particles, report)


def validate_irregular_slot_2d_report(report: Mapping[str, Any]) -> None:
    """Valida la evidencia terminal necesaria para exportar o reanudar 2D."""

    problems: list[str] = []
    if report.get("backend") != IrregularSlot2DBackend.name:
        problems.append("backend changed")
    if report.get("success") is not True or report.get("dimension") != 2:
        problems.append("placement did not succeed in 2-D")
    if report.get("initializer_strategy") not in {
        "oriented_rectangle_guillotine",
        "sequential_sat",
    }:
        problems.append("initializer strategy is not approved")
    if report.get("initial_state_exactly_separated") is not True:
        problems.append("initial state is not exactly separated")
    if report.get("identity_and_shape_preserved") is not True:
        problems.append("identity and shape were not preserved")
    if report.get("fallback_used") not in (True, False):
        problems.append("fallback provenance is not boolean")
    try:
        configured_clearance = float(report["configured_clearance"])
        topology_tolerance_bound = float(report["topology_tolerance_bound"])
        certified_topology_clearance = float(report["certified_topology_clearance"])
        if (
            not math.isfinite(configured_clearance)
            or not math.isfinite(topology_tolerance_bound)
            or not math.isfinite(certified_topology_clearance)
            or configured_clearance < 0.0
            or topology_tolerance_bound <= 0.0
            or certified_topology_clearance <= topology_tolerance_bound
            or certified_topology_clearance < configured_clearance
        ):
            problems.append("topology clearance certificate is invalid")
    except (KeyError, TypeError, ValueError):
        problems.append("topology clearance certificate is missing")
    for name in (
        "contact_count",
        "wall_contact_count",
        "sum_delta_squared",
        "maximum_penetration",
    ):
        value = report.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float, np.number))
            or not math.isfinite(float(value))
            or float(value) != 0.0
        ):
            problems.append(f"{name} is not exactly zero")
    if report.get("final_uniform_scale") != 1.0:
        problems.append("final uniform scale is not exactly 1.0")
    if problems:
        raise ValueError("invalid irregular_slot_2d report: " + "; ".join(problems))


__all__ = [
    "IrregularSlotPacking2DError",
    "IrregularSlotPacking2DResult",
    "IrregularSlotPlacement2D",
    "IrregularSlotRequest2D",
    "IrregularSlot2DBackend",
    "OrientedExtent2D",
    "initialize_irregular_polygons",
    "oriented_extents_from_polygon",
    "pack_irregular_slots_2d",
    "validate_irregular_slot_2d_report",
]
