"""Containment, exact convex SAT, and deterministic aggregate placement."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from math import pi
from typing import Any, Mapping, Sequence

import numpy as np

from .shape_generation import ConvexParticle, polygon_area, polyhedron_volume


_EPS = 64.0 * np.finfo(float).eps


def _unique_unit_directions(vectors: Sequence[np.ndarray]) -> np.ndarray:
    """Return one unit vector for each numerically distinct line direction.

    Parallel and anti-parallel polyhedron edges generate the same family of
    SAT edge-cross-edge axes.  Keeping one representative is therefore exact,
    while avoiding the repeated projections produced by topologically
    distinct parallel edges (especially in prismatic particles).
    """

    values = np.asarray(vectors, dtype=float)
    if values.ndim != 2:
        raise ValueError("edge directions must be a two-dimensional array")
    unique: list[np.ndarray] = []
    parallel_tolerance = 4.0 * _EPS
    for candidate in values:
        norm = float(np.linalg.norm(candidate))
        if norm <= _EPS:
            continue
        direction = candidate / norm
        if any(
            abs(float(np.dot(direction, previous)))
            >= 1.0 - parallel_tolerance
            for previous in unique
        ):
            continue
        unique.append(direction)
    if not unique:
        return np.empty((0, values.shape[1]), dtype=float)
    return np.asarray(unique, dtype=float)


class PlacementError(RuntimeError):
    """A deterministic placement search exhausted its configured budget."""

    def __init__(self, message: str, report: Mapping[str, Any]):
        super().__init__(message)
        self.report = dict(report)


@dataclass(frozen=True)
class PlacementSettings:
    max_attempts_per_particle: int = 2_000
    max_restarts: int = 8
    clearance: float = 0.0
    tolerance: float = 1.0e-10
    relaxation_steps: int = 600

    def __post_init__(self) -> None:
        if self.max_attempts_per_particle < 1:
            raise ValueError("max_attempts_per_particle must be positive")
        if self.max_restarts < 0:
            raise ValueError("max_restarts cannot be negative")
        if self.clearance < 0.0 or self.tolerance < 0.0:
            raise ValueError("clearance and tolerance cannot be negative")
        if self.relaxation_steps < 0:
            raise ValueError("relaxation_steps cannot be negative")


@dataclass(frozen=True, eq=False)
class PlacedParticle:
    particle_id: Any
    class_id: Any
    size_bin: Any
    diameter: float
    target_measure: float
    elongated: bool
    target_aspect_ratio: float | None
    center: np.ndarray
    orientation: float | np.ndarray
    vertices: np.ndarray
    facets: tuple[tuple[int, ...], ...]
    aspect_ratio: float
    measure: float
    _sat_center: np.ndarray | None = field(default=None, repr=False, compare=False)
    _sat_radius: float | None = field(default=None, repr=False, compare=False)
    _sat_face_axes: np.ndarray | None = field(default=None, repr=False, compare=False)
    _sat_edge_vectors: np.ndarray | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        center = np.array(self.center, dtype=float, copy=True)
        vertices = np.array(self.vertices, dtype=float, copy=True)
        center.setflags(write=False)
        vertices.setflags(write=False)
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(
            self, "facets", tuple(tuple(int(index) for index in face) for face in self.facets)
        )
        if isinstance(self.orientation, np.ndarray):
            orientation = np.array(self.orientation, dtype=float, copy=True)
            orientation.setflags(write=False)
            object.__setattr__(self, "orientation", orientation)
        if self._sat_center is None:
            sat_center = np.mean(vertices, axis=0)
        else:
            sat_center = np.array(self._sat_center, dtype=float, copy=True)
        sat_radius = (
            float(np.max(np.linalg.norm(vertices - sat_center, axis=1)))
            if self._sat_radius is None
            else float(self._sat_radius)
        )
        if self._sat_face_axes is None or self._sat_edge_vectors is None:
            if vertices.shape[1] == 2:
                face_axes = np.asarray(_polygon_axes(vertices), dtype=float)
                edge_vectors = np.empty((0, 2), dtype=float)
            else:
                face_axes = np.asarray(_face_axes(vertices, self.facets), dtype=float)
                edge_vectors = _unique_unit_directions(
                    _edge_vectors(vertices, self.facets)
                )
        else:
            face_axes = np.array(self._sat_face_axes, dtype=float, copy=True)
            edge_vectors = np.array(self._sat_edge_vectors, dtype=float, copy=True)
        for array in (sat_center, face_axes, edge_vectors):
            array.setflags(write=False)
        object.__setattr__(self, "_sat_center", sat_center)
        object.__setattr__(self, "_sat_radius", sat_radius)
        object.__setattr__(self, "_sat_face_axes", face_axes)
        object.__setattr__(self, "_sat_edge_vectors", edge_vectors)

    @property
    def dimension(self) -> int:
        return int(self.vertices.shape[1])

    @property
    def equivalent_diameter(self) -> float:
        return float(self.diameter)

    @property
    def diameter_mm(self) -> float:
        return float(self.diameter)


@dataclass(frozen=True)
class PlacementResult:
    particles: tuple[PlacedParticle, ...]
    report: dict[str, Any]

    @property
    def placed_particles(self) -> tuple[PlacedParticle, ...]:
        return self.particles


class _SpatialHash:
    """Deterministic AABB grid used as a conservative SAT broad phase."""

    def __init__(self, dimension: int, cell_size: float, padding: float) -> None:
        self.dimension = dimension
        self.cell_size = max(float(cell_size), _EPS)
        self.padding = max(float(padding), 0.0)
        self._buckets: dict[tuple[int, ...], list[tuple[int, PlacedParticle]]] = {}
        self._next_ordinal = 0

    def _keys(self, particle: PlacedParticle):
        minimum = np.floor(
            (np.min(particle.vertices, axis=0) - self.padding) / self.cell_size
        ).astype(int)
        maximum = np.floor(
            (np.max(particle.vertices, axis=0) + self.padding) / self.cell_size
        ).astype(int)
        ranges = [range(int(minimum[axis]), int(maximum[axis]) + 1) for axis in range(self.dimension)]
        return product(*ranges)

    def insert(self, particle: PlacedParticle) -> None:
        entry = (self._next_ordinal, particle)
        self._next_ordinal += 1
        for key in self._keys(particle):
            self._buckets.setdefault(key, []).append(entry)

    def query(self, particle: PlacedParticle) -> tuple[PlacedParticle, ...]:
        found: dict[int, PlacedParticle] = {}
        for key in self._keys(particle):
            for ordinal, existing in self._buckets.get(key, ()):
                found.setdefault(ordinal, existing)
        return tuple(found[index] for index in sorted(found))


def _geometry(shape: Any) -> tuple[np.ndarray, tuple[tuple[int, ...], ...]]:
    if hasattr(shape, "vertices"):
        vertices = np.asarray(shape.vertices, dtype=float)
        facets = getattr(shape, "facets", ())
    else:
        vertices = np.asarray(shape, dtype=float)
        facets = ()
    if vertices.ndim != 2 or vertices.shape[1] not in (2, 3):
        raise ValueError("geometry must contain (n, 2) or (n, 3) vertices")
    return vertices, tuple(tuple(int(i) for i in face) for face in facets)


def _box_bounds(box: Any, dimension: int) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(box, Mapping):
        names = ("Lx", "Ly", "Lz")[:dimension]
        if all(name in box for name in names):
            lower = np.zeros(dimension)
            upper = np.asarray([box[name] for name in names], dtype=float)
        elif "lower" in box and "upper" in box:
            lower = np.asarray(box["lower"], dtype=float)
            upper = np.asarray(box["upper"], dtype=float)
        else:
            raise ValueError("box mapping requires Lx/Ly[/Lz] or lower/upper")
    elif all(hasattr(box, name) for name in ("Lx", "Ly")[:dimension]):
        names = ("Lx", "Ly", "Lz")[:dimension]
        if not all(hasattr(box, name) for name in names):
            raise ValueError("3-D box requires Lz")
        lower = np.zeros(dimension)
        upper = np.asarray([getattr(box, name) for name in names], dtype=float)
    else:
        values = np.asarray(box, dtype=float)
        if values.shape == (dimension,):
            lower = np.zeros(dimension)
            upper = values
        elif values.shape == (2, dimension):
            lower, upper = values[0], values[1]
        else:
            raise ValueError("box must be lengths or a (lower, upper) pair")
    if lower.shape != (dimension,) or upper.shape != (dimension,):
        raise ValueError("box dimension does not match shape dimension")
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)) or np.any(upper <= lower):
        raise ValueError("box bounds must be finite and strictly increasing")
    return np.array(lower, copy=True), np.array(upper, copy=True)


def contains_shape(shape: Any, box: Any, tolerance: float = 1.0e-10) -> bool:
    """Return whether every vertex lies in the axis-aligned domain."""

    if tolerance < 0.0:
        raise ValueError("tolerance cannot be negative")
    vertices, _ = _geometry(shape)
    lower, upper = _box_bounds(box, vertices.shape[1])
    return bool(np.all(vertices >= lower - tolerance) and np.all(vertices <= upper + tolerance))


def _polygon_axes(vertices: np.ndarray) -> list[np.ndarray]:
    edges = np.roll(vertices, -1, axis=0) - vertices
    return [np.array([-edge[1], edge[0]], dtype=float) for edge in edges]


def _face_axes(vertices: np.ndarray, facets: Sequence[Sequence[int]]) -> list[np.ndarray]:
    axes: list[np.ndarray] = []
    for face in facets:
        if len(face) < 3:
            raise ValueError("3-D facets require at least three indices")
        points = vertices[np.asarray(face, dtype=int)]
        normal = np.zeros(3)
        # Newell's formula also handles convex polygon faces with a collinear
        # first triple more gracefully than choosing one fixed cross product.
        for index, point in enumerate(points):
            following = points[(index + 1) % len(points)]
            normal += np.cross(point, following)
        axes.append(normal)
    return axes


def _edge_vectors(vertices: np.ndarray, facets: Sequence[Sequence[int]]) -> list[np.ndarray]:
    edges: set[tuple[int, int]] = set()
    for face in facets:
        for index, first in enumerate(face):
            second = face[(index + 1) % len(face)]
            if first != second:
                edges.add(tuple(sorted((int(first), int(second)))))
    return [vertices[second] - vertices[first] for first, second in sorted(edges)]


def _unique_unit_axes(axes: Sequence[np.ndarray], tolerance: float) -> list[np.ndarray]:
    unique: list[np.ndarray] = []
    axis_epsilon = max(_EPS, tolerance * 1.0e-3)
    for candidate in axes:
        norm = float(np.linalg.norm(candidate))
        if norm <= axis_epsilon:
            continue
        axis = np.asarray(candidate, dtype=float) / norm
        first_nonzero = np.flatnonzero(np.abs(axis) > axis_epsilon)
        if len(first_nonzero) and axis[first_nonzero[0]] < 0.0:
            axis = -axis
        if not any(abs(float(np.dot(axis, previous))) >= 1.0 - 1.0e-12 for previous in unique):
            unique.append(axis)
    return unique


def sat_overlap(
    first: Any,
    second: Any,
    facets_first: Sequence[Sequence[int]] | None = None,
    facets_second: Sequence[Sequence[int]] | None = None,
    *,
    tolerance: float = 1.0e-10,
    clearance: float = 0.0,
    touching_is_overlap: bool = False,
) -> bool:
    """Exact separating-axis test for two convex polygons/polyhedra.

    3-D axes comprise all face normals and all pairwise edge cross-products,
    which is the complete SAT set for convex polyhedra.  By default touching is
    permitted and is not reported as overlap.
    """

    if tolerance < 0.0 or clearance < 0.0:
        raise ValueError("tolerance and clearance cannot be negative")
    vertices_a, stored_facets_a = _geometry(first)
    vertices_b, stored_facets_b = _geometry(second)
    if vertices_a.shape[1] != vertices_b.shape[1]:
        raise ValueError("both shapes must have the same dimension")
    cached_a = isinstance(first, PlacedParticle) and facets_first is None
    cached_b = isinstance(second, PlacedParticle) and facets_second is None
    center_a = first._sat_center if cached_a else np.mean(vertices_a, axis=0)
    center_b = second._sat_center if cached_b else np.mean(vertices_b, axis=0)
    radius_a = first._sat_radius if cached_a else float(
        np.max(np.linalg.norm(vertices_a - center_a, axis=1))
    )
    radius_b = second._sat_radius if cached_b else float(
        np.max(np.linalg.norm(vertices_b - center_b, axis=1))
    )
    center_distance = float(np.linalg.norm(center_b - center_a))
    broadphase_limit = radius_a + radius_b + clearance
    if touching_is_overlap:
        if center_distance > broadphase_limit + tolerance:
            return False
    elif center_distance >= broadphase_limit + tolerance:
        return False
    dimension = vertices_a.shape[1]
    if dimension == 2:
        axes = np.vstack(
            (
                first._sat_face_axes if cached_a else _polygon_axes(vertices_a),
                second._sat_face_axes if cached_b else _polygon_axes(vertices_b),
            )
        )
        edge_cross_axes = np.empty((0, 2), dtype=float)
    else:
        faces_a = tuple(tuple(face) for face in (facets_first if facets_first is not None else stored_facets_a))
        faces_b = tuple(tuple(face) for face in (facets_second if facets_second is not None else stored_facets_b))
        if not faces_a or not faces_b:
            raise ValueError("3-D SAT requires facets for both polyhedra")
        edges_a = first._sat_edge_vectors if cached_a else np.asarray(
            _edge_vectors(vertices_a, faces_a), dtype=float
        )
        edges_b = second._sat_edge_vectors if cached_b else np.asarray(
            _edge_vectors(vertices_b, faces_b), dtype=float
        )
        axes = np.vstack(
            (
                first._sat_face_axes if cached_a else _face_axes(vertices_a, faces_a),
                second._sat_face_axes if cached_b else _face_axes(vertices_b, faces_b),
            )
        )
        edge_cross_axes = np.cross(edges_a[:, None, :], edges_b[None, :, :]).reshape(-1, 3)

    axis_epsilon = max(_EPS, tolerance * 1.0e-3)
    valid_axis_count = 0

    def separated(candidate_axes: np.ndarray) -> bool:
        nonlocal valid_axis_count
        if candidate_axes.size == 0:
            return False
        norms = np.linalg.norm(candidate_axes, axis=1)
        usable = norms > axis_epsilon
        if not np.any(usable):
            return False
        unit_axes = candidate_axes[usable] / norms[usable, None]
        valid_axis_count += len(unit_axes)
        projection_a = np.einsum("ij,kj->ik", vertices_a, unit_axes, optimize=False)
        projection_b = np.einsum("ij,kj->ik", vertices_b, unit_axes, optimize=False)
        overlap_depths = np.minimum(
            np.max(projection_a, axis=0), np.max(projection_b, axis=0)
        ) - np.maximum(np.min(projection_a, axis=0), np.min(projection_b, axis=0))
        if touching_is_overlap:
            return bool(np.any(overlap_depths < -clearance - tolerance))
        return bool(np.any(overlap_depths <= -clearance + tolerance))

    if separated(np.asarray(axes, dtype=float)) or separated(edge_cross_axes):
        return False
    if valid_axis_count == 0:
        raise ValueError("could not construct separating axes from degenerate geometry")
    return True


def _sat_axes(
    vertices_a: np.ndarray,
    facets_a: Sequence[Sequence[int]],
    vertices_b: np.ndarray,
    facets_b: Sequence[Sequence[int]],
    tolerance: float,
) -> list[np.ndarray]:
    if vertices_a.shape[1] == 2:
        axes: list[np.ndarray] = _polygon_axes(vertices_a) + _polygon_axes(vertices_b)
    else:
        edges_a = _edge_vectors(vertices_a, facets_a)
        edges_b = _edge_vectors(vertices_b, facets_b)
        axes = _face_axes(vertices_a, facets_a) + _face_axes(vertices_b, facets_b)
        axes.extend(np.cross(edge_a, edge_b) for edge_a in edges_a for edge_b in edges_b)
    return _unique_unit_axes(axes, tolerance)


def _penetration_axis(
    first: PlacedParticle,
    second: PlacedParticle,
    tolerance: float,
    clearance: float,
) -> tuple[np.ndarray, float] | None:
    """Return the minimum translation axis/depth, or ``None`` if separated."""

    radius_first = first._sat_radius
    radius_second = second._sat_radius
    if (
        float(np.linalg.norm(second._sat_center - first._sat_center))
        >= radius_first + radius_second + clearance + tolerance
    ):
        return None
    def project_axes(candidate_axes: np.ndarray):
        norms = np.linalg.norm(candidate_axes, axis=1)
        usable = norms > max(_EPS, tolerance * 1.0e-3)
        axes = candidate_axes[usable] / norms[usable, None]
        if not len(axes):
            empty = np.empty(0, dtype=float)
            return axes, empty, empty, empty
        projection_a = np.einsum(
            "ij,kj->ik", first.vertices, axes, optimize=False
        )
        projection_b = np.einsum(
            "ij,kj->ik", second.vertices, axes, optimize=False
        )
        minimum_a = np.min(projection_a, axis=0)
        maximum_a = np.max(projection_a, axis=0)
        minimum_b = np.min(projection_b, axis=0)
        maximum_b = np.max(projection_b, axis=0)
        negative = maximum_a - minimum_b + clearance
        positive = maximum_b - minimum_a + clearance
        return axes, negative, positive, np.minimum(negative, positive)

    face_axes, face_negative, face_positive, face_depths = project_axes(
        np.vstack((first._sat_face_axes, second._sat_face_axes))
    )
    if np.any(face_depths <= tolerance):
        return None
    axes = face_axes
    negative_depths = face_negative
    positive_depths = face_positive
    depths = face_depths
    if first.dimension == 3:
        # Most conservative AABB neighbours are separated by a face normal.
        # Construct the much larger edge-cross set only after those cheaper
        # axes fail to separate.  Concatenating in the original face→edge order
        # preserves MTV tie-breaking for true contacts.
        edge_candidates = np.cross(
            first._sat_edge_vectors[:, None, :],
            second._sat_edge_vectors[None, :, :],
        ).reshape(-1, 3)
        edge_axes, edge_negative, edge_positive, edge_depths = project_axes(
            edge_candidates
        )
        if np.any(edge_depths <= tolerance):
            return None
        axes = np.vstack((face_axes, edge_axes))
        negative_depths = np.concatenate((face_negative, edge_negative))
        positive_depths = np.concatenate((face_positive, edge_positive))
        depths = np.concatenate((face_depths, edge_depths))
    if not len(axes):
        return None
    best_index = int(np.argmin(depths))
    best_axis = axes[best_index]
    best_depth = float(depths[best_index])
    # The returned axis is oriented so callers can move the first particle by
    # ``-axis`` and the second by ``+axis``.  Comparing the two interval escape
    # distances is exact even when one projection fully contains the other;
    # center-based orientation is not.
    if positive_depths[best_index] < negative_depths[best_index]:
        best_axis = -best_axis
    return best_axis, best_depth


def _rotation_2d(angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[cosine, -sine], [sine, cosine]], dtype=float)


def _rotation_3d(rng: np.random.Generator) -> np.ndarray:
    quaternion = rng.normal(size=4)
    quaternion /= np.linalg.norm(quaternion)
    w, x, y, z = quaternion
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _candidate(
    particle: ConvexParticle,
    lower: np.ndarray,
    upper: np.ndarray,
    rng: np.random.Generator,
    tolerance: float,
) -> PlacedParticle | None:
    dimension = particle.dimension
    if dimension == 2:
        orientation: float | np.ndarray = float(rng.uniform(0.0, 2.0 * pi))
        rotated = particle.vertices @ _rotation_2d(orientation).T
    else:
        orientation = _rotation_3d(rng)
        rotated = particle.vertices @ orientation.T
    local_min = np.min(rotated, axis=0)
    local_max = np.max(rotated, axis=0)
    center_min = lower - local_min
    center_max = upper - local_max
    if np.any(center_min > center_max + tolerance):
        return None
    center = rng.uniform(center_min, center_max)
    vertices = rotated + center
    actual_measure = polygon_area(vertices) if dimension == 2 else polyhedron_volume(vertices, particle.facets)
    return PlacedParticle(
        particle_id=particle.particle_id,
        class_id=particle.class_id,
        size_bin=particle.size_bin,
        diameter=particle.diameter,
        target_measure=particle.target_measure,
        elongated=particle.elongated,
        target_aspect_ratio=particle.target_aspect_ratio,
        center=center,
        orientation=orientation,
        vertices=vertices,
        facets=particle.facets,
        aspect_ratio=particle.aspect_ratio,
        measure=actual_measure,
    )


def _translate_within(
    particle: PlacedParticle,
    displacement: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> PlacedParticle:
    minimum = np.min(particle.vertices, axis=0)
    maximum = np.max(particle.vertices, axis=0)
    clipped = np.minimum(np.maximum(displacement, lower - minimum), upper - maximum)
    return PlacedParticle(
        particle_id=particle.particle_id,
        class_id=particle.class_id,
        size_bin=particle.size_bin,
        diameter=particle.diameter,
        target_measure=particle.target_measure,
        elongated=particle.elongated,
        target_aspect_ratio=particle.target_aspect_ratio,
        center=particle.center + clipped,
        orientation=particle.orientation,
        vertices=particle.vertices + clipped,
        facets=particle.facets,
        aspect_ratio=particle.aspect_ratio,
        measure=particle.measure,
        _sat_center=particle._sat_center + clipped,
        _sat_radius=particle._sat_radius,
        _sat_face_axes=particle._sat_face_axes,
        _sat_edge_vectors=particle._sat_edge_vectors,
    )


def _directional_capacity(
    particle: PlacedParticle,
    direction: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    """Return the largest non-negative translation strictly along ``direction``.

    Component-wise clipping changes the direction of an SAT correction when a
    particle touches a wall.  Computing the scalar capacity first keeps the
    applied displacement parallel to the separating axis.
    """

    unit = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(unit))
    if norm <= _EPS:
        return 0.0
    unit = unit / norm
    minimum = np.min(particle.vertices, axis=0)
    maximum = np.max(particle.vertices, axis=0)
    capacities: list[float] = []
    for component, lower_bound, upper_bound, shape_minimum, shape_maximum in zip(
        unit, lower, upper, minimum, maximum
    ):
        if component > _EPS:
            capacities.append(max(0.0, float((upper_bound - shape_maximum) / component)))
        elif component < -_EPS:
            capacities.append(max(0.0, float((lower_bound - shape_minimum) / component)))
    return min(capacities, default=float("inf"))


def _project_pair_apart(
    first: PlacedParticle,
    second: PlacedParticle,
    axis: np.ndarray,
    distance: float,
    lower: np.ndarray,
    upper: np.ndarray,
) -> tuple[PlacedParticle, PlacedParticle, float]:
    """Move a contacting pair apart along one SAT axis with wall-aware shares."""

    requested = max(0.0, float(distance))
    if requested == 0.0:
        return first, second, 0.0
    unit = np.asarray(axis, dtype=float)
    norm = float(np.linalg.norm(unit))
    if norm <= _EPS:
        return first, second, 0.0
    unit = unit / norm
    first_capacity = _directional_capacity(first, -unit, lower, upper)
    second_capacity = _directional_capacity(second, unit, lower, upper)

    # Approximate inverse-mass mobility (mass is proportional to diameter^3)
    # lets small grains absorb most of a correction without making the
    # large-grain framework perfectly rigid.
    first_mobility = 1.0 / max(float(first.diameter) ** 3, _EPS)
    second_mobility = 1.0 / max(float(second.diameter) ** 3, _EPS)
    first_target = requested * first_mobility / (first_mobility + second_mobility)
    first_distance = min(first_target, first_capacity)
    second_distance = min(requested - first_distance, second_capacity)
    remainder = requested - first_distance - second_distance
    if remainder > 0.0:
        additional_first = min(remainder, max(0.0, first_capacity - first_distance))
        first_distance += additional_first
        remainder -= additional_first
    if remainder > 0.0:
        additional_second = min(remainder, max(0.0, second_capacity - second_distance))
        second_distance += additional_second

    moved_first = _translate_within(first, -unit * first_distance, lower, upper)
    moved_second = _translate_within(second, unit * second_distance, lower, upper)
    return moved_first, moved_second, first_distance + second_distance


def _rotate_within(
    particle: PlacedParticle,
    rng: np.random.Generator,
    maximum_angle: float,
    lower: np.ndarray,
    upper: np.ndarray,
    tolerance: float,
) -> PlacedParticle | None:
    """Propose a bounded rigid rotation about the particle center."""

    angle = float(rng.uniform(-maximum_angle, maximum_angle))
    if particle.dimension == 2:
        rotation = _rotation_2d(angle)
        orientation: float | np.ndarray = float(particle.orientation) + angle
    else:
        axis = rng.normal(size=3)
        norm = float(np.linalg.norm(axis))
        if norm <= _EPS:
            return None
        axis /= norm
        x, y, z = axis
        cosine, sine = np.cos(angle), np.sin(angle)
        one_minus = 1.0 - cosine
        rotation = np.array(
            [
                [cosine + x * x * one_minus, x * y * one_minus - z * sine, x * z * one_minus + y * sine],
                [y * x * one_minus + z * sine, cosine + y * y * one_minus, y * z * one_minus - x * sine],
                [z * x * one_minus - y * sine, z * y * one_minus + x * sine, cosine + z * z * one_minus],
            ],
            dtype=float,
        )
        orientation = rotation @ np.asarray(particle.orientation, dtype=float)
    vertices = (particle.vertices - particle.center) @ rotation.T + particle.center
    if np.any(vertices < lower - tolerance) or np.any(vertices > upper + tolerance):
        return None
    return PlacedParticle(
        particle_id=particle.particle_id,
        class_id=particle.class_id,
        size_bin=particle.size_bin,
        diameter=particle.diameter,
        target_measure=particle.target_measure,
        elongated=particle.elongated,
        target_aspect_ratio=particle.target_aspect_ratio,
        center=particle.center,
        orientation=orientation,
        vertices=vertices,
        facets=particle.facets,
        aspect_ratio=particle.aspect_ratio,
        measure=particle.measure,
    )


def _local_penalty(
    index: int,
    candidate: PlacedParticle,
    particles: Sequence[PlacedParticle],
    tolerance: float,
    clearance: float,
) -> tuple[int, float]:
    count = 0
    depth = 0.0
    candidate_min = np.min(candidate.vertices, axis=0) - clearance - tolerance
    candidate_max = np.max(candidate.vertices, axis=0) + clearance + tolerance
    for other_index, other in enumerate(particles):
        if other_index == index:
            continue
        if np.any(np.max(other.vertices, axis=0) < candidate_min) or np.any(
            np.min(other.vertices, axis=0) > candidate_max
        ):
            continue
        penetration = _penetration_axis(candidate, other, tolerance, clearance)
        if penetration is not None:
            count += 1
            depth += penetration[1]
    return count, depth


def _aabb_candidate_pairs(
    particles: Sequence[PlacedParticle], tolerance: float, clearance: float
) -> list[tuple[int, int]]:
    """Return possible collision pairs using a deterministic spatial grid."""

    if len(particles) < 2:
        return []
    padding = clearance + tolerance
    minimums = np.asarray([np.min(particle.vertices, axis=0) for particle in particles])
    maximums = np.asarray([np.max(particle.vertices, axis=0) for particle in particles])
    spans = np.max(maximums - minimums, axis=1)
    spatial = _SpatialHash(
        particles[0].dimension,
        max(float(np.median(spans)), 4.0 * tolerance, 1.0e-9),
        padding,
    )
    indices: dict[int, int] = {}
    pairs: list[tuple[int, int]] = []
    for index, particle in enumerate(particles):
        for other_particle in spatial.query(particle):
            other = indices[id(other_particle)]
            if np.all(maximums[other] + padding >= minimums[index] - padding) and np.all(
                maximums[index] + padding >= minimums[other] - padding
            ):
                pairs.append((other, index))
        indices[id(particle)] = index
        spatial.insert(particle)
    return pairs


def _count_penetrations(
    particles: Sequence[PlacedParticle], tolerance: float, clearance: float
) -> tuple[int, list[tuple[int, int]]]:
    pairs: list[tuple[int, int]] = []
    for first, second in _aabb_candidate_pairs(particles, tolerance, clearance):
        if _penetration_axis(particles[first], particles[second], tolerance, clearance) is not None:
            pairs.append((first, second))
    return len(pairs), pairs


def _population_penalty(
    particles: Sequence[PlacedParticle], tolerance: float, clearance: float
) -> tuple[float, int]:
    total_depth = 0.0
    count = 0
    for first, second in _aabb_candidate_pairs(particles, tolerance, clearance):
        penetration = _penetration_axis(
            particles[first], particles[second], tolerance, clearance
        )
        if penetration is not None:
            total_depth += penetration[1]
            count += 1
    return total_depth, count


def _initial_population(
    particles: Sequence[ConvexParticle],
    lower: np.ndarray,
    upper: np.ndarray,
    rng: np.random.Generator,
    options: PlacementSettings,
) -> list[PlacedParticle] | None:
    """Choose the least-penetrating random or dense lattice initialization."""

    random_population: list[PlacedParticle] = []
    for particle in particles:
        candidate = None
        for _ in range(64):
            candidate = _candidate(particle, lower, upper, rng, options.tolerance)
            if candidate is not None:
                break
        if candidate is None:
            return None
        random_population.append(candidate)
    candidates: list[list[PlacedParticle]] = [random_population]

    count = len(particles)
    lengths = upper - lower
    ideal_columns = np.sqrt(count * lengths[0] / lengths[1])
    column_candidates = {
        max(1, int(np.floor(ideal_columns)) + offset) for offset in range(-1, 3)
    }
    for columns in sorted(column_candidates):
        rows = int(np.ceil(count / columns))
        if particles[0].dimension == 2:
            cell_centers = [
                lower
                + lengths
                * np.array(((column + 0.5) / columns, (row + 0.5) / rows))
                for row in range(rows)
                for column in range(columns)
            ]
        else:
            layers = max(1, int(round((count / max(columns, 1)) ** 0.5)))
            rows = int(np.ceil(count / (columns * layers)))
            cell_centers = [
                lower
                + lengths
                * np.array(
                    (
                        (column + 0.5) / columns,
                        (row + 0.5) / rows,
                        (layer + 0.5) / layers,
                    )
                )
                for layer in range(layers)
                for row in range(rows)
                for column in range(columns)
            ]
        # Give the largest particles the cells with the most boundary room.
        middle = 0.5 * (lower + upper)
        cell_centers.sort(key=lambda point: float(np.linalg.norm((point - middle) / lengths)))
        population: list[PlacedParticle] = []
        possible = True
        for particle, target_center in zip(particles, cell_centers):
            candidate = None
            for _ in range(32):
                trial = _candidate(particle, lower, upper, rng, options.tolerance)
                if trial is None:
                    continue
                trial = _translate_within(
                    trial, target_center - trial.center, lower, upper
                )
                candidate = trial
                break
            if candidate is None:
                possible = False
                break
            population.append(candidate)
        if possible:
            candidates.append(population)
    return min(
        candidates,
        key=lambda population: _population_penalty(
            population, options.tolerance, options.clearance
        ),
    )


def _resize_placed(
    particle: PlacedParticle,
    ratio: float,
    lower: np.ndarray,
    upper: np.ndarray,
) -> PlacedParticle:
    """Scale one placed particle about its placement center and keep it inside."""

    vertices = particle.center + (particle.vertices - particle.center) * ratio
    sat_center = particle.center + (particle._sat_center - particle.center) * ratio
    resized = PlacedParticle(
        particle_id=particle.particle_id,
        class_id=particle.class_id,
        size_bin=particle.size_bin,
        diameter=particle.diameter,
        target_measure=particle.target_measure,
        elongated=particle.elongated,
        target_aspect_ratio=particle.target_aspect_ratio,
        center=particle.center,
        orientation=particle.orientation,
        vertices=vertices,
        facets=particle.facets,
        aspect_ratio=particle.aspect_ratio,
        measure=particle.measure * ratio ** particle.dimension,
        _sat_center=sat_center,
        _sat_radius=particle._sat_radius * ratio,
        _sat_face_axes=particle._sat_face_axes,
        # Cached edge entries are unit line directions, not geometric edge
        # lengths, so uniform particle inflation leaves them unchanged.
        _sat_edge_vectors=particle._sat_edge_vectors,
    )
    minimum = np.min(resized.vertices, axis=0)
    maximum = np.max(resized.vertices, axis=0)
    shift = np.zeros(resized.dimension, dtype=float)
    for axis in range(resized.dimension):
        if minimum[axis] < lower[axis]:
            shift[axis] = lower[axis] - minimum[axis]
        if maximum[axis] + shift[axis] > upper[axis]:
            shift[axis] += upper[axis] - (maximum[axis] + shift[axis])
    return _translate_within(resized, shift, lower, upper)


def _reinsert_colliding(
    particles: Sequence[PlacedParticle],
    colliding_pairs: Sequence[tuple[int, int]],
    lower: np.ndarray,
    upper: np.ndarray,
    rng: np.random.Generator,
    options: PlacementSettings,
) -> list[PlacedParticle] | None:
    """Reinsert all members of a sparse unresolved contact network."""

    if particles[0].dimension == 3:
        moving = {index for pair in colliding_pairs for index in pair}
    else:
        moving = {max(first, second) for first, second in colliding_pairs}
    if not moving:
        return list(particles)
    spans = [
        float(np.max(np.max(particle.vertices, axis=0) - np.min(particle.vertices, axis=0)))
        for particle in particles
    ]
    spatial = _SpatialHash(
        particles[0].dimension,
        max(float(np.median(spans)), 4.0 * options.tolerance, 1.0e-9),
        options.clearance + options.tolerance,
    )
    result = list(particles)
    for index, particle in enumerate(result):
        if index not in moving:
            spatial.insert(particle)
    for index in sorted(moving):
        particle = result[index]
        local = particle.vertices - particle.center
        center_min = lower - np.min(local, axis=0)
        center_max = upper - np.max(local, axis=0)
        accepted = None
        attempt_limit = 2_048 if particle.dimension == 3 else 384
        local_attempt_limit = attempt_limit // 2
        for attempt in range(attempt_limit):
            if attempt == 0:
                target_center = particle.center
            elif attempt < local_attempt_limit:
                direction = rng.normal(size=particle.dimension)
                norm = float(np.linalg.norm(direction))
                if norm <= _EPS:
                    continue
                radius = particle.diameter * (
                    0.02 + 1.48 * attempt / max(1, local_attempt_limit - 1)
                )
                target_center = np.minimum(
                    np.maximum(
                        particle.center + direction * (radius / norm), center_min
                    ),
                    center_max,
                )
            else:
                target_center = rng.uniform(center_min, center_max)
            candidate = _translate_within(
                particle, target_center - particle.center, lower, upper
            )
            if attempt and attempt % 4 == 0:
                rotated = _rotate_within(
                    candidate,
                    rng,
                    maximum_angle=min(pi, 0.12 + attempt / attempt_limit),
                    lower=lower,
                    upper=upper,
                    tolerance=options.tolerance,
                )
                if rotated is not None:
                    candidate = rotated
            if any(
                sat_overlap(
                    candidate,
                    existing,
                    tolerance=options.tolerance,
                    clearance=options.clearance,
                )
                for existing in spatial.query(candidate)
            ):
                continue
            accepted = candidate
            break
        if accepted is None:
            return None
        result[index] = accepted
        spatial.insert(accepted)
    return result


def _inflation_population(
    particles: Sequence[ConvexParticle],
    lower: np.ndarray,
    upper: np.ndarray,
    rng: np.random.Generator,
    options: PlacementSettings,
) -> tuple[list[PlacedParticle] | None, dict[str, Any]]:
    """Pack a dilute population and grow it through separated states.

    The final state contains the original, unscaled particles.  Intermediate
    scaling is only a continuation strategy that avoids initializing thousands
    of full-size particles in one severely overlapping population.
    """

    dimension = particles[0].dimension
    if dimension == 3:
        full_fraction = float(
            sum(particle.target_measure for particle in particles)
            / np.prod(upper - lower)
        )
        # Try the densest reliable random-sequential seed first.  A very dilute
        # seed lets grains form a loose framework that later jams far below the
        # requested density.  Deterministic fallbacks retain robustness for a
        # gradation whose larger grains make the denser seed infeasible.
        seed_scales = tuple(
            dict.fromkeys(
                min(
                    0.92,
                    max(0.55, (fraction / max(full_fraction, _EPS)) ** (1.0 / 3.0)),
                )
                for fraction in (0.28, 0.24, 0.20)
            )
        )
    else:
        seed_scales = (0.35,)
    seed_attempts = 0
    tried_seed_scales: list[float] = []
    population: list[PlacedParticle] = []
    initial_scale = seed_scales[-1]
    for candidate_scale in seed_scales:
        initial_scale = candidate_scale
        tried_seed_scales.append(candidate_scale)
        scaled = tuple(
            particle.with_vertices(particle.vertices * initial_scale)
            for particle in particles
        )
        cell_size = max(
            float(np.median([particle.diameter for particle in scaled]))
            * initial_scale,
            4.0 * options.tolerance,
            1.0e-9,
        )
        population = []
        spatial = _SpatialHash(
            dimension, cell_size, options.clearance + options.tolerance
        )
        for particle in scaled:
            accepted = None
            for _ in range(max(256, options.max_attempts_per_particle)):
                seed_attempts += 1
                candidate = _candidate(
                    particle, lower, upper, rng, options.tolerance
                )
                if candidate is None:
                    continue
                if any(
                    sat_overlap(
                        candidate,
                        existing,
                        tolerance=options.tolerance,
                        clearance=options.clearance,
                    )
                    for existing in spatial.query(candidate)
                ):
                    continue
                accepted = candidate
                break
            if accepted is None:
                break
            population.append(accepted)
            spatial.insert(accepted)
        if len(population) == len(scaled):
            break
    else:
        return None, {
            "steps_used": 0,
            "initial_scale": initial_scale,
            "final_scale": initial_scale,
            "seed_scales_tried": tried_seed_scales,
            "seed_attempts": seed_attempts,
            "reason": "dilute_seed_failed",
        }

    scale = initial_scale
    maximum_sweeps = max(options.relaxation_steps, 1)
    growth_step = 0.01 if dimension == 3 else 0.04
    sweeps_used = 0
    rejected_growth_steps = 0
    orientation_updates = 0
    preserved_trial_states = 0
    last_collision_count: int | None = None
    best_collision_count: int | None = None

    while scale < 1.0 - 1.0e-12 and sweeps_used < maximum_sweeps:
        target_scale = min(1.0, scale + growth_step)
        ratio = target_scale / scale
        trial = [
            _resize_placed(particle, ratio, lower, upper)
            for particle in population
        ]
        resolved = False
        best_trial_count: int | None = None
        best_trial_penalty: tuple[int, float] | None = None
        best_trial_state: list[PlacedParticle] | None = None
        stagnant_sweeps = 0
        local_limit = 64 if dimension == 3 else 32
        local_budget = min(local_limit, maximum_sweeps - sweeps_used)
        for _ in range(local_budget):
            candidate_pairs = _aabb_candidate_pairs(
                trial, options.tolerance, options.clearance
            )
            collision_details: list[tuple[int, int, float]] = []
            for first_index, second_index in candidate_pairs:
                penetration = _penetration_axis(
                    trial[first_index],
                    trial[second_index],
                    options.tolerance,
                    options.clearance,
                )
                if penetration is not None:
                    collision_details.append(
                        (first_index, second_index, penetration[1])
                    )
            colliding = [
                (first_index, second_index)
                for first_index, second_index, _ in collision_details
            ]
            last_collision_count = len(colliding)
            if not colliding:
                resolved = True
                best_collision_count = 0
                break
            trial_penalty = (
                len(colliding),
                float(sum(depth for _, _, depth in collision_details)),
            )
            if best_trial_penalty is None or trial_penalty < best_trial_penalty:
                best_trial_penalty = trial_penalty
                best_trial_state = list(trial)
                stagnant_sweeps = 0
            else:
                stagnant_sweeps += 1
            if best_trial_count is None or len(colliding) < best_trial_count:
                best_trial_count = len(colliding)
                best_collision_count = (
                    len(colliding)
                    if best_collision_count is None
                    else min(best_collision_count, len(colliding))
                )
            sparse_limit = max(16, len(trial) // 50)
            if len(colliding) <= sparse_limit:
                reinserted = _reinsert_colliding(
                    trial, colliding, lower, upper, rng, options
                )
                if reinserted is not None:
                    trial = reinserted
                    sweeps_used += 1
                    continue

            sweeps_used += 1
            sweep = colliding if sweeps_used % 2 else reversed(colliding)
            for first_index, second_index in sweep:
                first = trial[first_index]
                second = trial[second_index]
                penetration = _penetration_axis(
                    first, second, options.tolerance, options.clearance
                )
                if penetration is None:
                    continue
                axis, depth = penetration
                if dimension == 3:
                    # Share the projection by inverse-volume mobility.  The
                    # smaller particle still moves farther, but the large-grain
                    # framework is no longer completely rigid.  Scalar wall
                    # capacities keep both displacements parallel to the SAT
                    # axis instead of introducing a clipped tangential shift.
                    moved_first, moved_second, _ = _project_pair_apart(
                        first,
                        second,
                        axis,
                        depth + options.tolerance,
                        lower,
                        upper,
                    )
                    trial[first_index] = moved_first
                    trial[second_index] = moved_second
                else:
                    correction = axis * (0.505 * depth + options.tolerance)
                    trial[first_index] = _translate_within(
                        first, -correction, lower, upper
                    )
                    trial[second_index] = _translate_within(
                        second, correction, lower, upper
                    )

            rotation_limit = max(64, len(trial) // 10)
            if (
                dimension == 3
                and sweeps_used % 8 == 0
                and len(colliding) <= rotation_limit
            ):
                # Translation-only projections can lock faceted particles in
                # locally interlocking orientations.  Limit exact local tests
                # to particles in the deepest contacts and rotate only after
                # several sweeps without an improvement.
                rotation_candidates: list[int] = []
                for first_index, second_index, _ in sorted(
                    collision_details, key=lambda item: item[2], reverse=True
                ):
                    for index in (second_index, first_index):
                        if index not in rotation_candidates:
                            rotation_candidates.append(index)
                        if len(rotation_candidates) >= 12:
                            break
                    if len(rotation_candidates) >= 12:
                        break
                maximum_angle = min(
                    0.08, max(0.005, 4.0 * growth_step / max(scale, _EPS))
                )
                for index in rotation_candidates:
                    current_penalty = _local_penalty(
                        index,
                        trial[index],
                        trial,
                        options.tolerance,
                        options.clearance,
                    )
                    rotated = _rotate_within(
                        trial[index],
                        rng,
                        maximum_angle=maximum_angle,
                        lower=lower,
                        upper=upper,
                        tolerance=options.tolerance,
                    )
                    if rotated is not None and _local_penalty(
                        index,
                        rotated,
                        trial,
                        options.tolerance,
                        options.clearance,
                    ) < current_penalty:
                        trial[index] = rotated
                        orientation_updates += 1

        if resolved:
            population = trial
            scale = target_scale
            maximum_growth_step = 0.02 if dimension == 3 else 0.06
            growth_step = min(maximum_growth_step, growth_step * 1.08)
        else:
            # Preserve useful translations/orientations from the closest
            # target-scale trial.  Contract it back to the last accepted scale
            # and adopt it only after an exact no-overlap check.
            if best_trial_state is not None:
                contracted = [
                    _resize_placed(particle, scale / target_scale, lower, upper)
                    for particle in best_trial_state
                ]
                contracted_overlaps, _ = _count_penetrations(
                    contracted, options.tolerance, options.clearance
                )
                if contracted_overlaps == 0:
                    population = contracted
                    preserved_trial_states += 1
            last_collision_count = best_trial_count
            rejected_growth_steps += 1
            growth_step *= 0.5
            if dimension == 3:
                growth_step = max(1.0e-4, growth_step)
            elif growth_step < 2.5e-4:
                break

    final_overlaps, _ = _count_penetrations(
        population, options.tolerance, options.clearance
    )
    if scale < 1.0 - 1.0e-12 or final_overlaps:
        return None, {
            "steps_used": sweeps_used,
            "initial_scale": initial_scale,
            "final_scale": scale,
            "seed_attempts": seed_attempts,
            "seed_scales_tried": tried_seed_scales,
            "rejected_growth_steps": rejected_growth_steps,
            "last_collision_count": last_collision_count,
            "best_collision_count": best_collision_count,
            "best_overlaps": final_overlaps,
            "orientation_updates": orientation_updates,
            "preserved_trial_states": preserved_trial_states,
            "reason": "inflation_budget_exhausted",
        }
    return population, {
        "steps_used": sweeps_used,
        "initial_scale": initial_scale,
        "final_scale": 1.0,
        "seed_attempts": seed_attempts,
        "seed_scales_tried": tried_seed_scales,
        "rejected_growth_steps": rejected_growth_steps,
        "last_collision_count": 0,
        "best_overlaps": 0,
        "orientation_updates": orientation_updates,
        "preserved_trial_states": preserved_trial_states,
        "reason": "inflation_resolved",
    }


def _relax_population(
    particles: Sequence[ConvexParticle],
    lower: np.ndarray,
    upper: np.ndarray,
    rng: np.random.Generator,
    options: PlacementSettings,
) -> tuple[list[PlacedParticle] | None, dict[str, Any]]:
    """Resolve a randomly initialized overlapping population by MTV sweeps.

    Each pair is translated along its exact minimum SAT penetration vector.
    Boundary clipping is applied after every move, and small deterministic
    perturbations break symmetric local locks.  No scaling or deletion of a
    requested particle is ever performed.
    """

    inflated, inflation_diagnostics = _inflation_population(
        particles, lower, upper, rng, options
    )
    if inflated is not None:
        return inflated, inflation_diagnostics
    if len(particles) > 256:
        # The all-at-once fallback below is useful for small regression and
        # legacy populations, but its dense initial state is deliberately not
        # used for campaign-scale systems.  Preserve the actionable inflation
        # diagnostics so the caller can restart or resume deterministically.
        return None, inflation_diagnostics

    population = _initial_population(particles, lower, upper, rng, options)
    if population is None:
        return None, {
            "steps_used": 0,
            "initial_overlaps": None,
            "best_overlaps": None,
            "reason": "particle_too_large_for_domain",
        }

    orientation_updates = 0
    initial_overlaps, colliding_pairs = _count_penetrations(
        population, options.tolerance, options.clearance
    )
    if initial_overlaps == 0:
        return population, {
            "steps_used": 0,
            "initial_overlaps": 0,
            "best_overlaps": 0,
            "orientation_updates": 0,
            "reason": "already_separated",
        }
    best = list(population)
    best_count = initial_overlaps
    no_improvement = 0
    specimen_scale = float(np.min(upper - lower))
    for step in range(1, options.relaxation_steps + 1):
        # Alternating traversal avoids a permanent bias toward either end of
        # the size-sorted population while remaining completely deterministic.
        pair_order = _aabb_candidate_pairs(
            population, options.tolerance, options.clearance
        )
        sweep = pair_order if step % 2 else reversed(pair_order)
        moved_indices: set[int] = set()
        for first_index, second_index in sweep:
            first = population[first_index]
            second = population[second_index]
            penetration = _penetration_axis(first, second, options.tolerance, options.clearance)
            if penetration is None:
                continue
            axis, depth = penetration
            correction = axis * (0.515 * depth + options.tolerance)
            population[first_index] = _translate_within(first, -correction, lower, upper)
            population[second_index] = _translate_within(second, correction, lower, upper)
            moved_indices.update((first_index, second_index))

        overlap_count, colliding_pairs = _count_penetrations(
            population, options.tolerance, options.clearance
        )
        if overlap_count == 0:
            return population, {
                "steps_used": step,
                "initial_overlaps": initial_overlaps,
                "best_overlaps": 0,
                "orientation_updates": orientation_updates,
                "reason": "resolved",
            }
        if overlap_count < best_count:
            best_count = overlap_count
            best = list(population)
            no_improvement = 0
        else:
            no_improvement += 1

        # Restore the best-known state after prolonged deterioration, then
        # perturb only particles still participating in a collision.
        if no_improvement >= 24:
            population = list(best)
            _, colliding_pairs = _count_penetrations(
                population, options.tolerance, options.clearance
            )
            colliding = sorted({index for pair in colliding_pairs for index in pair})
            jitter_scale = specimen_scale * min(0.025, 0.12 / np.sqrt(step + 1.0))
            for index in colliding:
                displacement = rng.normal(size=len(lower))
                norm = float(np.linalg.norm(displacement))
                if norm > _EPS:
                    displacement *= jitter_scale / norm
                    population[index] = _translate_within(
                        population[index], displacement, lower, upper
                    )
                current_penalty = _local_penalty(
                    index,
                    population[index],
                    population,
                    options.tolerance,
                    options.clearance,
                )
                rotated = _rotate_within(
                    population[index],
                    rng,
                    maximum_angle=max(0.02, min(0.22, 2.0 / np.sqrt(step + 1.0))),
                    lower=lower,
                    upper=upper,
                    tolerance=options.tolerance,
                )
                if rotated is not None and _local_penalty(
                    index,
                    rotated,
                    population,
                    options.tolerance,
                    options.clearance,
                ) < current_penalty:
                    population[index] = rotated
                    orientation_updates += 1
            no_improvement = 0

    return None, {
        "steps_used": options.relaxation_steps,
        "initial_overlaps": initial_overlaps,
        "best_overlaps": best_count,
        "orientation_updates": orientation_updates,
        "reason": "relaxation_budget_exhausted",
    }


def _resolve_settings(
    settings: PlacementSettings | None,
    max_attempts_per_particle: int | None,
    max_restarts: int | None,
    clearance: float | None,
    tolerance: float | None,
    relaxation_steps: int | None,
) -> PlacementSettings:
    base = settings or PlacementSettings()
    return PlacementSettings(
        max_attempts_per_particle=(
            base.max_attempts_per_particle if max_attempts_per_particle is None else max_attempts_per_particle
        ),
        max_restarts=base.max_restarts if max_restarts is None else max_restarts,
        clearance=base.clearance if clearance is None else clearance,
        tolerance=base.tolerance if tolerance is None else tolerance,
        relaxation_steps=base.relaxation_steps if relaxation_steps is None else relaxation_steps,
    )


def place_shapes(
    particles: Sequence[ConvexParticle],
    box: Any,
    rng: np.random.Generator | int | None = None,
    *,
    settings: PlacementSettings | None = None,
    max_attempts_per_particle: int | None = None,
    max_restarts: int | None = None,
    clearance: float | None = None,
    tolerance: float | None = None,
    relaxation_steps: int | None = None,
) -> PlacementResult:
    """Place particles largest-first with deterministic, reported restarts."""

    options = _resolve_settings(
        settings,
        max_attempts_per_particle,
        max_restarts,
        clearance,
        tolerance,
        relaxation_steps,
    )
    items = tuple(particles)
    if not items:
        report = {
            "success": True,
            "dimension": None,
            "placement_order": [],
            "restarts_used": 0,
            "total_attempts": 0,
            "rejection_counts": {"outside": 0, "overlap": 0, "too_large": 0},
            "restart_summaries": [],
        }
        return PlacementResult((), report)
    dimension = items[0].dimension
    if any(particle.dimension != dimension for particle in items):
        raise ValueError("all particles must have the same dimension")
    lower, upper = _box_bounds(box, dimension)
    # Python's stable sort makes equal-diameter ordering deterministic and keeps
    # input order, which is useful for reproducible audit trails.
    ordered = tuple(sorted(items, key=lambda particle: particle.diameter, reverse=True))
    spatial_cell_size = max(
        float(np.median([particle.diameter for particle in ordered])),
        4.0 * options.tolerance,
        1.0e-9,
    )
    source_rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    restart_entropy = int(source_rng.integers(0, np.iinfo(np.uint64).max, dtype=np.uint64))
    total_attempts = 0
    total_rejections = {"outside": 0, "overlap": 0, "too_large": 0}
    restart_summaries: list[dict[str, Any]] = []
    last_placed: list[PlacedParticle] = []

    for restart in range(options.max_restarts + 1):
        restart_seed = np.random.SeedSequence([restart_entropy, restart])
        restart_rng = np.random.default_rng(restart_seed)
        placed: list[PlacedParticle] = []
        spatial = _SpatialHash(
            dimension,
            spatial_cell_size,
            options.clearance + options.tolerance,
        )
        attempts_by_particle: dict[str, int] = {}
        rejections = {"outside": 0, "overlap": 0, "too_large": 0}
        failed_particle: Any = None
        for particle in ordered:
            accepted = False
            particle_attempts = 0
            for _ in range(options.max_attempts_per_particle):
                particle_attempts += 1
                total_attempts += 1
                candidate = _candidate(particle, lower, upper, restart_rng, options.tolerance)
                if candidate is None:
                    rejections["too_large"] += 1
                    total_rejections["too_large"] += 1
                    continue
                if not contains_shape(candidate, (lower, upper), options.tolerance):
                    rejections["outside"] += 1
                    total_rejections["outside"] += 1
                    continue
                neighbors = spatial.query(candidate)
                if any(
                    sat_overlap(
                        candidate,
                        existing,
                        tolerance=options.tolerance,
                        clearance=options.clearance,
                    )
                    for existing in neighbors
                ):
                    rejections["overlap"] += 1
                    total_rejections["overlap"] += 1
                    continue
                placed.append(candidate)
                spatial.insert(candidate)
                accepted = True
                break
            attempts_by_particle[str(particle.particle_id)] = particle_attempts
            if not accepted:
                failed_particle = particle.particle_id
                break
        relaxation_diagnostics: dict[str, Any] = {
            "steps_used": 0,
            "initial_overlaps": None,
            "best_overlaps": None,
            "reason": "not_needed",
        }
        if failed_particle is not None and options.relaxation_steps > 0:
            relaxed, relaxation_diagnostics = _relax_population(
                ordered, lower, upper, restart_rng, options
            )
            if relaxed is not None:
                placed = relaxed
                failed_particle = None
        summary = {
            "restart_index": restart,
            "restart_seed_words": [int(value) for value in restart_seed.generate_state(4)],
            "placed_count": len(placed),
            "attempts_by_particle": attempts_by_particle,
            "rejection_counts": rejections,
            "failed_particle": failed_particle,
            "relaxation": relaxation_diagnostics,
        }
        restart_summaries.append(summary)
        if len(placed) == len(ordered):
            report = {
                "success": True,
                "dimension": dimension,
                "box_lower": lower.tolist(),
                "box_upper": upper.tolist(),
                "placement_order": [particle.particle_id for particle in ordered],
                "accepted_order": [particle.particle_id for particle in placed],
                "restarts_used": restart,
                "max_restarts": options.max_restarts,
                "total_attempts": total_attempts,
                "rejection_counts": total_rejections,
                "clearance": options.clearance,
                "tolerance": options.tolerance,
                "spatial_cell_size": spatial_cell_size,
                "restart_summaries": restart_summaries,
            }
            return PlacementResult(tuple(placed), report)
        last_placed = placed

    report = {
        "success": False,
        "dimension": dimension,
        "box_lower": lower.tolist(),
        "box_upper": upper.tolist(),
        "placement_order": [particle.particle_id for particle in ordered],
        "accepted_order": [particle.particle_id for particle in last_placed],
        "placed_count": len(last_placed),
        "requested_count": len(ordered),
        "restarts_used": options.max_restarts,
        "max_restarts": options.max_restarts,
        "total_attempts": total_attempts,
        "rejection_counts": total_rejections,
        "clearance": options.clearance,
        "tolerance": options.tolerance,
        "restart_summaries": restart_summaries,
        "reason": "search_budget_exhausted",
    }
    raise PlacementError(
        f"could not place all particles after {options.max_restarts + 1} deterministic searches",
        report,
    )


# Friendly aliases for callers that use the noun from the design document.
place_particles = place_shapes
sat_intersects = sat_overlap


__all__ = [
    "PlacedParticle",
    "PlacementError",
    "PlacementResult",
    "PlacementSettings",
    "contains_shape",
    "place_particles",
    "place_shapes",
    "sat_intersects",
    "sat_overlap",
]
