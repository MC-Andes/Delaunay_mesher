"""Containment, exact convex SAT, and deterministic aggregate placement."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi
from typing import Any, Mapping, Sequence

import numpy as np

from .shape_generation import ConvexParticle, polygon_area, polyhedron_volume


_EPS = 64.0 * np.finfo(float).eps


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
    center_a = np.mean(vertices_a, axis=0)
    center_b = np.mean(vertices_b, axis=0)
    radius_a = float(np.max(np.linalg.norm(vertices_a - center_a, axis=1)))
    radius_b = float(np.max(np.linalg.norm(vertices_b - center_b, axis=1)))
    center_distance = float(np.linalg.norm(center_b - center_a))
    broadphase_limit = radius_a + radius_b + clearance
    if touching_is_overlap:
        if center_distance > broadphase_limit + tolerance:
            return False
    elif center_distance >= broadphase_limit + tolerance:
        return False
    dimension = vertices_a.shape[1]
    if dimension == 2:
        axes = _polygon_axes(vertices_a) + _polygon_axes(vertices_b)
    else:
        faces_a = tuple(tuple(face) for face in (facets_first if facets_first is not None else stored_facets_a))
        faces_b = tuple(tuple(face) for face in (facets_second if facets_second is not None else stored_facets_b))
        if not faces_a or not faces_b:
            raise ValueError("3-D SAT requires facets for both polyhedra")
        edges_a = _edge_vectors(vertices_a, faces_a)
        edges_b = _edge_vectors(vertices_b, faces_b)
        axes = _face_axes(vertices_a, faces_a) + _face_axes(vertices_b, faces_b)
        axes.extend(np.cross(edge_a, edge_b) for edge_a in edges_a for edge_b in edges_b)
    unit_axes = _unique_unit_axes(axes, tolerance)
    if not unit_axes:
        raise ValueError("could not construct separating axes from degenerate geometry")
    required_gap = clearance
    for axis in unit_axes:
        projection_a = vertices_a @ axis
        projection_b = vertices_b @ axis
        overlap_depth = min(float(np.max(projection_a)), float(np.max(projection_b))) - max(
            float(np.min(projection_a)), float(np.min(projection_b))
        )
        if touching_is_overlap:
            if overlap_depth < -required_gap - tolerance:
                return False
        elif overlap_depth <= -required_gap + tolerance:
            return False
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

    radius_first = float(np.max(np.linalg.norm(first.vertices - first.center, axis=1)))
    radius_second = float(np.max(np.linalg.norm(second.vertices - second.center, axis=1)))
    if (
        float(np.linalg.norm(second.center - first.center))
        >= radius_first + radius_second + clearance + tolerance
    ):
        return None
    axes = _sat_axes(first.vertices, first.facets, second.vertices, second.facets, tolerance)
    best_axis: np.ndarray | None = None
    best_depth = float("inf")
    for axis in axes:
        projection_a = first.vertices @ axis
        projection_b = second.vertices @ axis
        raw_overlap = min(float(np.max(projection_a)), float(np.max(projection_b))) - max(
            float(np.min(projection_a)), float(np.min(projection_b))
        )
        depth = raw_overlap + clearance
        if depth <= tolerance:
            return None
        if depth < best_depth:
            best_axis = axis
            best_depth = depth
    if best_axis is None:
        return None
    direction = second.center - first.center
    if float(np.dot(direction, best_axis)) < 0.0:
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
    )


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
    for other_index, other in enumerate(particles):
        if other_index == index:
            continue
        penetration = _penetration_axis(candidate, other, tolerance, clearance)
        if penetration is not None:
            count += 1
            depth += penetration[1]
    return count, depth


def _count_penetrations(
    particles: Sequence[PlacedParticle], tolerance: float, clearance: float
) -> tuple[int, list[tuple[int, int]]]:
    pairs: list[tuple[int, int]] = []
    for first in range(len(particles)):
        for second in range(first + 1, len(particles)):
            if _penetration_axis(particles[first], particles[second], tolerance, clearance) is not None:
                pairs.append((first, second))
    return len(pairs), pairs


def _population_penalty(
    particles: Sequence[PlacedParticle], tolerance: float, clearance: float
) -> tuple[float, int]:
    total_depth = 0.0
    count = 0
    for first in range(len(particles)):
        for second in range(first + 1, len(particles)):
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
    pair_order = [(i, j) for i in range(len(population)) for j in range(i + 1, len(population))]

    for step in range(1, options.relaxation_steps + 1):
        # Alternating traversal avoids a permanent bias toward either end of
        # the size-sorted population while remaining completely deterministic.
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
                if any(
                    sat_overlap(
                        candidate,
                        existing,
                        tolerance=options.tolerance,
                        clearance=options.clearance,
                    )
                    for existing in placed
                ):
                    rejections["overlap"] += 1
                    total_rejections["overlap"] += 1
                    continue
                placed.append(candidate)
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
