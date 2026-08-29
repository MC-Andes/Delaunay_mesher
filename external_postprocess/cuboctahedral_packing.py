"""Deterministic non-overlapping packing of equiaxial cuboctahedra.

This is the conservative fallback for Neper cells whose rounded interior
capacity is smaller than the requested inclusion.  A cuboctahedron is the
maximally corner-truncated cube: it has 14 faces, unit covariance aspect ratio,
and occupies exactly 5/6 of its axis-aligned bounding cube.  Disjoint bounding
cubes therefore prove that the particles cannot overlap.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .placement import PlacedParticle
from .shape_generation import (
    measure_aspect_ratio,
    polyhedron_signed_volume,
    polyhedron_volume,
)


class CuboctahedralPackingError(ValueError):
    """The requested cuboctahedral bounding boxes cannot be packed."""


@dataclass(frozen=True)
class CuboctahedralSlot:
    particle_id: int
    lower: tuple[float, float, float]
    upper: tuple[float, float, float]
    particle_bounding_side: float
    slot_side: float


@dataclass(frozen=True)
class CuboctahedralPackingResult:
    particles: tuple[PlacedParticle, ...]
    slots: tuple[CuboctahedralSlot, ...]
    report: Mapping[str, Any]


@dataclass(frozen=True)
class _FreeBox:
    lower: tuple[float, float, float]
    upper: tuple[float, float, float]

    @property
    def lengths(self) -> tuple[float, float, float]:
        return tuple(high - low for low, high in zip(self.lower, self.upper))

    @property
    def volume(self) -> float:
        return math.prod(self.lengths)


def _value(item: object, name: str) -> Any:
    if isinstance(item, Mapping):
        return item[name]
    return getattr(item, name)


def _box_lengths(box: object) -> tuple[float, float, float]:
    if isinstance(box, Mapping):
        raw = tuple(box[name] for name in ("Lx", "Ly", "Lz"))
    elif all(hasattr(box, name) for name in ("Lx", "Ly", "Lz")):
        raw = tuple(getattr(box, name) for name in ("Lx", "Ly", "Lz"))
    else:
        try:
            raw = tuple(box)  # type: ignore[arg-type]
        except TypeError as exc:
            raise CuboctahedralPackingError("box must provide Lx, Ly and Lz") from exc
    if len(raw) != 3:
        raise CuboctahedralPackingError("cuboctahedral packing requires three lengths")
    result = tuple(float(value) for value in raw)
    if any(not math.isfinite(value) or value <= 0.0 for value in result):
        raise CuboctahedralPackingError("box lengths must be finite and positive")
    return result  # type: ignore[return-value]


def _build_template() -> tuple[np.ndarray, tuple[tuple[int, ...], ...]]:
    vertices = np.asarray(
        sorted(
            {
                tuple(float(value) for value in point)
                for zero_axis in range(3)
                for signs in product((-1.0, 1.0), repeat=2)
                for point in (
                    tuple(
                        0.0
                        if axis == zero_axis
                        else signs[axis - (axis > zero_axis)]
                        for axis in range(3)
                    ),
                )
            }
        ),
        dtype=float,
    )
    normals = [
        np.asarray(normal, dtype=float)
        for axis in range(3)
        for sign in (-1.0, 1.0)
        for normal in (
            tuple(sign if index == axis else 0.0 for index in range(3)),
        )
    ]
    normals.extend(
        np.asarray(signs, dtype=float) / math.sqrt(3.0)
        for signs in product((-1.0, 1.0), repeat=3)
    )
    facets: list[tuple[int, ...]] = []
    for normal in normals:
        projections = vertices @ normal
        indices = np.flatnonzero(
            np.isclose(projections, float(np.max(projections)), atol=1.0e-12)
        )
        face_center = np.mean(vertices[indices], axis=0)
        first = vertices[int(indices[0])] - face_center
        first /= np.linalg.norm(first)
        second = np.cross(normal, first)
        angles = [
            math.atan2(
                float(np.dot(vertices[int(index)] - face_center, second)),
                float(np.dot(vertices[int(index)] - face_center, first)),
            )
            for index in indices
        ]
        facets.append(
            tuple(int(indices[index]) for index in np.argsort(angles, kind="stable"))
        )
    result = tuple(facets)
    if polyhedron_signed_volume(vertices, result) < 0.0:
        result = tuple(tuple(reversed(face)) for face in result)
    if not math.isclose(polyhedron_volume(vertices, result), 20.0 / 3.0):
        raise RuntimeError("invalid cuboctahedron template")
    return vertices, result


_TEMPLATE_VERTICES, _TEMPLATE_FACETS = _build_template()
_TEMPLATE_VOLUME = 20.0 / 3.0
_BOUNDING_FILL = 5.0 / 6.0


def _split_box(
    free_box: _FreeBox, side: float, order: tuple[int, int, int], tolerance: float
) -> tuple[_FreeBox, ...]:
    lower = free_box.lower
    upper = free_box.upper
    children: list[_FreeBox] = []
    processed: set[int] = set()
    for axis in order:
        child_lower = list(lower)
        child_upper = list(upper)
        child_lower[axis] = lower[axis] + side
        for previous in processed:
            child_upper[previous] = lower[previous] + side
        processed.add(axis)
        if child_upper[axis] - child_lower[axis] > tolerance:
            children.append(_FreeBox(tuple(child_lower), tuple(child_upper)))
    return tuple(children)


def _select_slot(
    free_boxes: Sequence[_FreeBox], side: float, tolerance: float
) -> tuple[int, tuple[int, int, int], tuple[_FreeBox, ...]] | None:
    best: tuple[tuple[float, ...], int, tuple[int, int, int], tuple[_FreeBox, ...]] | None = None
    for free_index, free_box in enumerate(free_boxes):
        lengths = free_box.lengths
        if min(lengths) + tolerance < side:
            continue
        waste = free_box.volume - side**3
        for order in permutations(range(3)):
            children = _split_box(free_box, side, order, tolerance)
            sliver_score = math.fsum(
                (max(child.lengths) / min(child.lengths)) ** 2
                for child in children
            )
            largest_future_cube = max(
                (min(child.lengths) for child in children), default=0.0
            )
            score = (
                waste,
                sliver_score,
                -largest_future_cube,
                float(free_index),
                float(order[0]),
                float(order[1]),
                float(order[2]),
            )
            candidate = (score, free_index, order, children)
            if best is None or candidate[0] < best[0]:
                best = candidate
    if best is None:
        return None
    return best[1], best[2], best[3]


def pack_cuboctahedral_particles(
    inclusions: Sequence[object],
    box: object,
    *,
    clearance: float | None = None,
    tolerance: float = 1.0e-9,
) -> CuboctahedralPackingResult:
    """Pack exact-volume cuboctahedra using disjoint guillotine slots."""

    lengths = _box_lengths(box)
    if not inclusions:
        raise CuboctahedralPackingError("at least one inclusion is required")
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise CuboctahedralPackingError("tolerance must be finite and non-negative")
    if clearance is None:
        clearance = max(lengths) * 1.0e-8
    if not math.isfinite(clearance) or clearance < 0.0:
        raise CuboctahedralPackingError("clearance must be finite and non-negative")
    elongated = [
        int(_value(item, "particle_id"))
        for item in inclusions
        if bool(_value(item, "elongated"))
    ]
    if elongated:
        raise CuboctahedralPackingError(
            f"cuboctahedral packing requires non-elongated inclusions; got {elongated[:8]}"
        )
    ranked: list[tuple[float, float, object]] = []
    for inclusion in inclusions:
        target = float(_value(inclusion, "target_measure"))
        particle_id = int(_value(inclusion, "particle_id"))
        if not math.isfinite(target) or target <= 0.0:
            raise CuboctahedralPackingError(
                f"particle {particle_id} has invalid target volume"
            )
        scale = (target / _TEMPLATE_VOLUME) ** (1.0 / 3.0)
        slot_side = 2.0 * scale + 2.0 * clearance
        ranked.append((slot_side, scale, inclusion))
    ranked.sort(
        key=lambda item: (-item[0], int(_value(item[2], "particle_id")))
    )
    requested_slot_volume = math.fsum(side**3 for side, _, _ in ranked)
    if requested_slot_volume > math.prod(lengths) * (1.0 + tolerance):
        raise CuboctahedralPackingError(
            "cuboctahedral bounding slots exceed the specimen volume"
        )

    free_boxes: list[_FreeBox] = [_FreeBox((0.0, 0.0, 0.0), lengths)]
    particles: list[PlacedParticle] = []
    slots: list[CuboctahedralSlot] = []
    split_tolerance = max(tolerance * max(lengths), 1.0e-13)
    for ordinal, (slot_side, scale, inclusion) in enumerate(ranked, start=1):
        selected = _select_slot(free_boxes, slot_side, split_tolerance)
        particle_id = int(_value(inclusion, "particle_id"))
        if selected is None:
            raise CuboctahedralPackingError(
                f"particle {particle_id} cannot be packed at rank {ordinal}; "
                f"slot side {slot_side:.17g}"
            )
        free_index, _order, children = selected
        container = free_boxes.pop(free_index)
        free_boxes.extend(children)
        center = np.asarray(container.lower) + slot_side / 2.0
        vertices = center + scale * _TEMPLATE_VERTICES
        measured = polyhedron_volume(vertices, _TEMPLATE_FACETS)
        target = float(_value(inclusion, "target_measure"))
        if not math.isclose(
            measured,
            target,
            rel_tol=2.0e-10,
            abs_tol=2.0e-12 * math.prod(lengths),
        ):
            raise CuboctahedralPackingError(
                f"particle {particle_id} volume {measured:.17g} != {target:.17g}"
            )
        particle = PlacedParticle(
            particle_id=particle_id,
            class_id=int(_value(inclusion, "class_id")),
            size_bin=str(_value(inclusion, "size_bin")),
            diameter=float(_value(inclusion, "diameter")),
            target_measure=target,
            elongated=False,
            target_aspect_ratio=_value(inclusion, "target_aspect_ratio"),
            center=center,
            orientation=np.eye(3),
            vertices=vertices,
            facets=_TEMPLATE_FACETS,
            aspect_ratio=measure_aspect_ratio(vertices),
            measure=measured,
        )
        particles.append(particle)
        slots.append(
            CuboctahedralSlot(
                particle_id=particle_id,
                lower=container.lower,
                upper=tuple(value + slot_side for value in container.lower),
                particle_bounding_side=2.0 * scale,
                slot_side=slot_side,
            )
        )
    particles.sort(key=lambda item: int(item.particle_id))
    slots.sort(key=lambda item: item.particle_id)
    aggregate_measure = math.fsum(item.target_measure for item in particles)
    report = {
        "valid": True,
        "strategy": "cuboctahedral_guillotine_fallback",
        "dimension": 3,
        "particle_count": len(particles),
        "box": list(lengths),
        "box_measure": math.prod(lengths),
        "aggregate_measure": aggregate_measure,
        "aggregate_fraction": aggregate_measure / math.prod(lengths),
        "matrix_measure": math.prod(lengths) - aggregate_measure,
        "particle_face_count": len(_TEMPLATE_FACETS),
        "maximum_aspect_ratio": max(item.aspect_ratio for item in particles),
        "bounding_cube_fill": _BOUNDING_FILL,
        "bounding_slot_fraction": requested_slot_volume / math.prod(lengths),
        "clearance": clearance,
        "remaining_free_box_count": len(free_boxes),
        "slots": [slot.__dict__ for slot in slots],
    }
    return CuboctahedralPackingResult(tuple(particles), tuple(slots), report)


__all__ = [
    "CuboctahedralPackingError",
    "CuboctahedralPackingResult",
    "CuboctahedralSlot",
    "pack_cuboctahedral_particles",
]
