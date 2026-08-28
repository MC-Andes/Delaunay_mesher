"""Deterministic generation and measurement of convex aggregate particles.

The module deliberately depends only on NumPy.  Shapes are stored as local,
centred coordinates; :mod:`external_postprocess.placement` is responsible for
the final rigid transform into the specimen.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import pi
from typing import Any, Mapping, Sequence

import numpy as np


_EPS = 64.0 * np.finfo(float).eps


class ShapeGenerationError(RuntimeError):
    """Raised when the requested geometric constraints cannot be satisfied."""


@dataclass(frozen=True, eq=False)
class ConvexParticle:
    """A convex polygon or polyhedron in local coordinates.

    ``facets`` is empty for a 2-D polygon.  In 3-D each tuple contains the
    outward-oriented vertex indices of one planar face.
    """

    particle_id: Any
    class_id: Any
    size_bin: Any
    diameter: float
    target_measure: float
    elongated: bool
    target_aspect_ratio: float | None
    vertices: np.ndarray
    facets: tuple[tuple[int, ...], ...]
    aspect_ratio: float
    measure: float

    def __post_init__(self) -> None:
        vertices = np.array(self.vertices, dtype=float, copy=True)
        if vertices.ndim != 2 or vertices.shape[1] not in (2, 3):
            raise ValueError("vertices must be an (n, 2) or (n, 3) array")
        if vertices.shape[0] < vertices.shape[1] + 1:
            raise ValueError("not enough vertices for a full-dimensional shape")
        if not np.all(np.isfinite(vertices)):
            raise ValueError("vertices must be finite")
        vertices.setflags(write=False)
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(
            self, "facets", tuple(tuple(int(index) for index in face) for face in self.facets)
        )

    @property
    def dimension(self) -> int:
        return int(self.vertices.shape[1])

    @property
    def equivalent_diameter(self) -> float:
        return float(self.diameter)

    @property
    def diameter_mm(self) -> float:
        return float(self.diameter)

    def with_vertices(self, vertices: np.ndarray) -> "ConvexParticle":
        """Return a copy with geometric diagnostics recomputed."""

        vertices = np.asarray(vertices, dtype=float)
        measure = polygon_area(vertices) if self.dimension == 2 else polyhedron_volume(vertices, self.facets)
        return replace(
            self,
            vertices=vertices,
            aspect_ratio=measure_aspect_ratio(vertices),
            measure=measure,
        )


def polygon_signed_area(vertices: np.ndarray) -> float:
    """Return the signed shoelace area of a polygon."""

    points = np.asarray(vertices, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("a polygon requires at least three 2-D vertices")
    return 0.5 * float(
        np.dot(points[:, 0], np.roll(points[:, 1], -1))
        - np.dot(points[:, 1], np.roll(points[:, 0], -1))
    )


def polygon_area(vertices: np.ndarray) -> float:
    """Return the unsigned polygon area."""

    return abs(polygon_signed_area(vertices))


def polygon_centroid(vertices: np.ndarray) -> np.ndarray:
    """Return the area centroid of a non-degenerate polygon."""

    points = np.asarray(vertices, dtype=float)
    cross = points[:, 0] * np.roll(points[:, 1], -1) - np.roll(points[:, 0], -1) * points[:, 1]
    signed_area = 0.5 * float(np.sum(cross))
    if abs(signed_area) <= _EPS:
        raise ValueError("degenerate polygon")
    centroid = np.sum((points + np.roll(points, -1, axis=0)) * cross[:, None], axis=0)
    return centroid / (6.0 * signed_area)


def polyhedron_signed_volume(
    vertices: np.ndarray, facets: Sequence[Sequence[int]]
) -> float:
    """Return signed volume from an outward-oriented closed surface.

    Faces may be triangles or planar convex polygons.  A fan triangulation is
    used for the latter.
    """

    points = np.asarray(vertices, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4:
        raise ValueError("a polyhedron requires at least four 3-D vertices")
    volume6 = 0.0
    for face in facets:
        if len(face) < 3:
            raise ValueError("each facet requires at least three vertices")
        indices = np.asarray(face, dtype=int)
        if np.any(indices < 0) or np.any(indices >= len(points)):
            raise ValueError("facet index out of range")
        origin = points[indices[0]]
        for cursor in range(1, len(indices) - 1):
            volume6 += float(
                np.dot(origin, np.cross(points[indices[cursor]], points[indices[cursor + 1]]))
            )
    return volume6 / 6.0


def polyhedron_volume(vertices: np.ndarray, facets: Sequence[Sequence[int]]) -> float:
    """Return unsigned volume of a closed convex polyhedron."""

    return abs(polyhedron_signed_volume(vertices, facets))


def measure_aspect_ratio(vertices: np.ndarray) -> float:
    """Measure ``L/D`` from the principal extents of the vertex cloud.

    This definition is deterministic and rotation invariant.  Generation
    whitens its base template before applying the requested aspect ratio, so a
    requested elongated ratio is reproduced to floating-point precision.
    """

    points = np.asarray(vertices, dtype=float)
    if points.ndim != 2 or points.shape[1] not in (2, 3):
        raise ValueError("vertices must be an (n, 2) or (n, 3) array")
    centered = points - np.mean(points, axis=0)
    covariance = centered.T @ centered / float(len(points))
    eigenvalues = np.linalg.eigvalsh(covariance)
    scale = max(float(eigenvalues[-1]), 1.0)
    if float(eigenvalues[0]) <= _EPS * scale:
        raise ValueError("aspect ratio is undefined for a degenerate shape")
    return float(np.sqrt(eigenvalues[-1] / eigenvalues[0]))


# Public name requested by the design document.
aspect_ratio = measure_aspect_ratio


def equivalent_diameter(measure: float, dimension: int) -> float:
    """Return circle/sphere equivalent diameter for an area or volume."""

    if not np.isfinite(measure) or measure <= 0.0:
        raise ValueError("measure must be finite and positive")
    if dimension == 2:
        return float(np.sqrt(4.0 * measure / pi))
    if dimension == 3:
        return float(np.cbrt(6.0 * measure / pi))
    raise ValueError("dimension must be 2 or 3")


def _field(sample: Any, names: Sequence[str], default: Any = None) -> Any:
    if isinstance(sample, Mapping):
        for name in names:
            if name in sample:
                return sample[name]
    else:
        for name in names:
            if hasattr(sample, name):
                return getattr(sample, name)
    return default


def _convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Andrew monotone chain hull with CCW output and no collinear vertices."""

    unique = np.unique(np.asarray(points, dtype=float), axis=0)
    if len(unique) < 3:
        raise ShapeGenerationError("fewer than three unique template points")
    ordered = unique[np.lexsort((unique[:, 1], unique[:, 0]))]

    def cross(origin: np.ndarray, first: np.ndarray, second: np.ndarray) -> float:
        left = first - origin
        right = second - origin
        return float(left[0] * right[1] - left[1] * right[0])

    lower: list[np.ndarray] = []
    for point in ordered:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= _EPS:
            lower.pop()
        lower.append(point)
    upper: list[np.ndarray] = []
    for point in ordered[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= _EPS:
            upper.pop()
        upper.append(point)
    hull = np.asarray(lower[:-1] + upper[:-1], dtype=float)
    if len(hull) < 3 or polygon_signed_area(hull) <= 0.0:
        raise ShapeGenerationError("degenerate convex template")
    return hull


def _rotation_2d(angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[cosine, -sine], [sine, cosine]], dtype=float)


def _rotation_3d(rng: np.random.Generator) -> np.ndarray:
    """Return a proper random orthogonal matrix."""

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


def _whiten(points: np.ndarray) -> np.ndarray:
    centered = points - np.mean(points, axis=0)
    covariance = centered.T @ centered / float(len(centered))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if eigenvalues[0] <= _EPS * max(float(eigenvalues[-1]), 1.0):
        raise ShapeGenerationError("degenerate convex template")
    return centered @ eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues))


def _scale_to_measure(
    vertices: np.ndarray,
    facets: Sequence[Sequence[int]],
    target_measure: float,
) -> tuple[np.ndarray, float]:
    dimension = vertices.shape[1]
    current = polygon_area(vertices) if dimension == 2 else polyhedron_volume(vertices, facets)
    if not np.isfinite(current) or current <= _EPS:
        raise ShapeGenerationError("generated a degenerate shape")
    factor = (target_measure / current) ** (1.0 / dimension)
    scaled = vertices * factor
    # One correction removes practically all accumulated power/root error.
    actual = polygon_area(scaled) if dimension == 2 else polyhedron_volume(scaled, facets)
    scaled *= (target_measure / actual) ** (1.0 / dimension)
    actual = polygon_area(scaled) if dimension == 2 else polyhedron_volume(scaled, facets)
    return scaled, actual


def _feature_metrics(
    vertices: np.ndarray, facets: Sequence[Sequence[int]]
) -> tuple[float, float | None]:
    if vertices.shape[1] == 2:
        lengths = np.linalg.norm(np.roll(vertices, -1, axis=0) - vertices, axis=1)
        return float(np.min(lengths)), None
    edges: set[tuple[int, int]] = set()
    minimum_face_area = float("inf")
    for face in facets:
        for index, first in enumerate(face):
            second = face[(index + 1) % len(face)]
            edges.add(tuple(sorted((int(first), int(second)))))
        face_points = vertices[np.asarray(face, dtype=int)]
        face_area = 0.0
        for cursor in range(1, len(face_points) - 1):
            face_area += 0.5 * float(
                np.linalg.norm(
                    np.cross(face_points[cursor] - face_points[0], face_points[cursor + 1] - face_points[0])
                )
            )
        minimum_face_area = min(minimum_face_area, face_area)
    minimum_edge = min(float(np.linalg.norm(vertices[a] - vertices[b])) for a, b in edges)
    return minimum_edge, minimum_face_area


def _target_ratio(
    sample: Any,
    elongated: bool,
    rng: np.random.Generator,
    elongated_aspect_range: tuple[float, float],
    regular_aspect_range: tuple[float, float],
    elongated_threshold: float,
) -> float:
    explicit = _field(sample, ("target_aspect_ratio", "aspect_ratio_target"))
    if explicit is not None:
        ratio = float(explicit)
    else:
        bounds = elongated_aspect_range if elongated else regular_aspect_range
        ratio = float(rng.uniform(*bounds))
    if not np.isfinite(ratio) or ratio < 1.0:
        raise ValueError("target aspect ratio must be finite and at least one")
    if elongated and ratio <= elongated_threshold:
        raise ValueError("an elongated particle must have L/D above the threshold")
    if not elongated and ratio > elongated_threshold:
        raise ValueError("a regular particle must have L/D at or below the threshold")
    return ratio


def _generate_polygon(
    rng: np.random.Generator,
    ratio: float,
    vertex_count: int,
    radial_jitter: float,
) -> tuple[np.ndarray, tuple[tuple[int, ...], ...]]:
    base_angles = 2.0 * pi * np.arange(vertex_count, dtype=float) / vertex_count
    angle_jitter = rng.uniform(-0.28, 0.28, size=vertex_count) * (2.0 * pi / vertex_count)
    angles = np.sort(base_angles + angle_jitter + rng.uniform(0.0, 2.0 * pi))
    radii = rng.uniform(1.0 - radial_jitter, 1.0 + radial_jitter, size=vertex_count)
    template = np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))
    hull = _convex_hull_2d(template)
    whitened = _whiten(hull)
    deformation = np.diag((np.sqrt(ratio), 1.0 / np.sqrt(ratio)))
    vertices = whitened @ deformation
    vertices = vertices @ _rotation_2d(float(rng.uniform(0.0, 2.0 * pi))).T
    if polygon_signed_area(vertices) < 0.0:
        vertices = vertices[::-1]
    return vertices, ()


def _convex_hull_3d(
    points: np.ndarray,
) -> tuple[np.ndarray, tuple[tuple[int, int, int], ...]]:
    """Brute-force triangular hull for a small generic 3-D point cloud.

    A triple is a hull face exactly when every other point lies in one closed
    half-space of its plane.  Generated clouds contain only 10--14 points, so
    this dependency-free O(n^4) method is both simple and inexpensive.
    """

    cloud = np.asarray(points, dtype=float)
    if cloud.ndim != 2 or cloud.shape[1] != 3 or len(cloud) < 4:
        raise ShapeGenerationError("a 3-D hull requires at least four points")
    centroid = np.mean(cloud, axis=0)
    scale = max(float(np.max(np.linalg.norm(cloud - centroid, axis=1))), 1.0)
    plane_tolerance = 2.0e-11 * scale
    faces: list[tuple[int, int, int]] = []
    for first in range(len(cloud) - 2):
        for second in range(first + 1, len(cloud) - 1):
            for third in range(second + 1, len(cloud)):
                normal = np.cross(cloud[second] - cloud[first], cloud[third] - cloud[first])
                normal_length = float(np.linalg.norm(normal))
                if normal_length <= plane_tolerance:
                    continue
                normal /= normal_length
                distances = (cloud - cloud[first]) @ normal
                if not (np.all(distances <= plane_tolerance) or np.all(distances >= -plane_tolerance)):
                    continue
                # Point away from an interior point so signed volume is positive.
                if float(np.dot(normal, centroid - cloud[first])) > 0.0:
                    faces.append((first, third, second))
                else:
                    faces.append((first, second, third))
    if len(faces) < 4:
        raise ShapeGenerationError("random point cloud produced a degenerate 3-D hull")
    used = sorted({index for face in faces for index in face})
    remap = {old: new for new, old in enumerate(used)}
    vertices = cloud[np.asarray(used, dtype=int)]
    remapped = tuple(tuple(remap[index] for index in face) for face in faces)
    edge_incidence: dict[tuple[int, int], int] = {}
    for face in remapped:
        for index, vertex in enumerate(face):
            edge = tuple(sorted((vertex, face[(index + 1) % 3])))
            edge_incidence[edge] = edge_incidence.get(edge, 0) + 1
    if any(count != 2 for count in edge_incidence.values()):
        raise ShapeGenerationError("3-D hull is not a closed two-manifold")
    return vertices, remapped


def _generate_polyhedron(
    rng: np.random.Generator, ratio: float, point_count: int, radial_jitter: float
) -> tuple[np.ndarray, tuple[tuple[int, ...], ...]]:
    # Random spherical directions/radii make a genuinely irregular convex
    # polyhedron.  Whitening removes its accidental base
    # anisotropy; the following determinant-one affine transform then imposes
    # the requested L/D without compromising convexity or face planarity.
    directions = rng.normal(size=(point_count, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    radii = rng.uniform(1.0 - radial_jitter, 1.0 + radial_jitter, size=point_count)
    template, facets = _convex_hull_3d(directions * radii[:, None])
    whitened = _whiten(template)
    middle = float(rng.uniform(1.0, ratio))
    singular_values = np.array([ratio, middle, 1.0], dtype=float)
    singular_values /= np.cbrt(np.prod(singular_values))  # determinant one
    deformation = np.diag(singular_values)
    vertices = whitened @ deformation @ _rotation_3d(rng).T
    signed_volume = polyhedron_signed_volume(vertices, facets)
    if signed_volume < 0.0:
        facets = tuple(tuple(reversed(face)) for face in facets)
    return vertices, facets


def _generate_prismatic_polyhedron(
    rng: np.random.Generator,
    ratio: float,
    face_count: int,
    radial_jitter: float,
) -> tuple[np.ndarray, tuple[tuple[int, ...], ...]]:
    """Generate a convex irregular prism with an exact face count.

    An ``n``-gonal prism has exactly ``n + 2`` faces.  Using prisms therefore
    permits every requested count from five upward, including odd counts,
    while retaining planar polygonal faces and a closed convex surface.
    """

    if face_count < 5:
        raise ShapeGenerationError("a controlled-face prism requires at least five faces")
    side_count = face_count - 2
    spacing = 2.0 * pi / side_count
    angle_jitter = rng.uniform(-0.22, 0.22, size=side_count) * spacing
    angles = np.sort(
        spacing * np.arange(side_count, dtype=float)
        + angle_jitter
        + rng.uniform(0.0, 2.0 * pi)
    )
    base = np.column_stack((np.cos(angles), np.sin(angles)))
    half_height = float(rng.uniform(1.0 - radial_jitter, 1.0 + radial_jitter))
    shear = rng.uniform(-radial_jitter, radial_jitter, size=2)
    bottom = np.column_stack((base - 0.5 * shear, np.full(side_count, -half_height)))
    top = np.column_stack((base + 0.5 * shear, np.full(side_count, half_height)))
    template = np.vstack((bottom, top))
    facets: tuple[tuple[int, ...], ...] = (
        tuple(reversed(range(side_count))),
        tuple(range(side_count, 2 * side_count)),
        *(
            (
                index,
                (index + 1) % side_count,
                (index + 1) % side_count + side_count,
                index + side_count,
            )
            for index in range(side_count)
        ),
    )
    whitened = _whiten(template)
    middle = float(rng.uniform(1.0, ratio))
    singular_values = np.array([ratio, middle, 1.0], dtype=float)
    singular_values /= np.cbrt(np.prod(singular_values))
    vertices = whitened @ np.diag(singular_values) @ _rotation_3d(rng).T
    if polyhedron_signed_volume(vertices, facets) < 0.0:
        facets = tuple(tuple(reversed(face)) for face in facets)
    return vertices, facets


def generate_shape(
    sample: Any,
    dimension: int,
    rng: np.random.Generator | int | None = None,
    *,
    vertex_count_range: tuple[int, int] = (8, 14),
    vertex_count: int | None = None,
    face_count_range: tuple[int, int] | None = None,
    radial_jitter: float = 0.08,
    elongated_aspect_range: tuple[float, float] = (3.05, 4.0),
    regular_aspect_range: tuple[float, float] = (1.0, 1.35),
    elongated_threshold: float = 3.0,
    min_feature_size: float = 0.0,
    minimum_feature_size: float | None = None,
    min_face_area: float = 0.0,
    max_regeneration_attempts: int = 64,
) -> ConvexParticle:
    """Generate one convex particle from a mapping or sample dataclass.

    Accepted sample aliases include ``diameter_mm`` for ``diameter`` and
    ``measure`` for ``target_measure``.  Supplying an integer as ``rng`` is
    equivalent to ``numpy.random.default_rng(seed)``.
    """

    if dimension not in (2, 3):
        raise ValueError("dimension must be 2 or 3")
    if isinstance(rng, np.random.Generator):
        generator = rng
    else:
        generator = np.random.default_rng(rng)
    diameter_value = _field(sample, ("diameter", "diameter_mm", "equivalent_diameter"))
    target_value = _field(sample, ("target_measure", "measure", "target_area", "target_volume"))
    if target_value is None and diameter_value is None:
        raise ValueError("sample must define diameter or target_measure")
    if target_value is None:
        diameter_value = float(diameter_value)
        target_value = pi * diameter_value**2 / 4.0 if dimension == 2 else pi * diameter_value**3 / 6.0
    target_measure = float(target_value)
    if not np.isfinite(target_measure) or target_measure <= 0.0:
        raise ValueError("target_measure must be finite and positive")
    if diameter_value is None:
        diameter_value = equivalent_diameter(target_measure, dimension)
    diameter = float(diameter_value)
    if not np.isfinite(diameter) or diameter <= 0.0:
        raise ValueError("diameter must be finite and positive")
    elongated = bool(_field(sample, ("elongated", "is_elongated"), False))
    ratio = _target_ratio(
        sample,
        elongated,
        generator,
        elongated_aspect_range,
        regular_aspect_range,
        elongated_threshold,
    )
    if vertex_count is not None:
        if face_count_range is not None:
            raise ValueError("define vertex_count or face_count_range, not both")
        if isinstance(vertex_count, bool) or not isinstance(vertex_count, int):
            raise ValueError("vertex_count must be an integer")
        vertex_count_range = (vertex_count, vertex_count)
    face_bounds: tuple[int, int] | None = None
    if face_count_range is not None:
        if (
            len(face_count_range) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) for value in face_count_range)
        ):
            raise ValueError("face_count_range must contain two integers")
        face_bounds = tuple(face_count_range)
        if face_bounds[0] < 5 or face_bounds[1] < face_bounds[0]:
            raise ValueError("face_count_range must be ordered with a minimum of five")
        if dimension == 2:
            vertex_count_range = face_bounds
    if minimum_feature_size is not None:
        min_feature_size = float(minimum_feature_size)
    if min_feature_size < 0.0 or min_face_area < 0.0:
        raise ValueError("minimum feature limits cannot be negative")
    lower_vertices, upper_vertices = vertex_count_range
    if lower_vertices < 3 or upper_vertices < lower_vertices:
        raise ValueError("invalid vertex_count_range")
    if dimension == 3 and lower_vertices < 4:
        raise ValueError("3-D shape generation requires at least four template vertices")
    if not 0.0 <= radial_jitter < 1.0:
        raise ValueError("radial_jitter must be in [0, 1)")
    if max_regeneration_attempts < 1:
        raise ValueError("max_regeneration_attempts must be positive")

    last_feature: tuple[float, float | None] | None = None
    for _ in range(max_regeneration_attempts):
        try:
            if dimension == 2:
                count = int(generator.integers(lower_vertices, upper_vertices + 1))
                vertices, facets = _generate_polygon(generator, ratio, count, radial_jitter)
            else:
                if face_bounds is None:
                    count = int(generator.integers(lower_vertices, upper_vertices + 1))
                    vertices, facets = _generate_polyhedron(generator, ratio, count, radial_jitter)
                else:
                    count = int(generator.integers(face_bounds[0], face_bounds[1] + 1))
                    vertices, facets = _generate_prismatic_polyhedron(
                        generator, ratio, count, radial_jitter
                    )
        except ShapeGenerationError:
            continue
        actual_face_count = len(vertices) if dimension == 2 else len(facets)
        if face_bounds is not None and not face_bounds[0] <= actual_face_count <= face_bounds[1]:
            continue
        vertices, actual_measure = _scale_to_measure(vertices, facets, target_measure)
        minimum_edge, minimum_area = _feature_metrics(vertices, facets)
        last_feature = (minimum_edge, minimum_area)
        if minimum_edge + _EPS < min_feature_size:
            continue
        if dimension == 3 and minimum_area is not None and minimum_area + _EPS < min_face_area:
            continue
        measured_ratio = measure_aspect_ratio(vertices)
        ratio_tolerance = 2.0e-12 * max(1.0, ratio)
        if abs(measured_ratio - ratio) > ratio_tolerance:
            continue
        if elongated and measured_ratio <= elongated_threshold:
            continue
        if not elongated and measured_ratio > elongated_threshold:
            continue
        return ConvexParticle(
            particle_id=_field(sample, ("particle_id", "id"), 0),
            class_id=_field(sample, ("class_id", "gradation_id", "class_name"), ""),
            size_bin=_field(sample, ("size_bin", "bin_id", "bin"), ""),
            diameter=diameter,
            target_measure=target_measure,
            elongated=elongated,
            target_aspect_ratio=ratio,
            vertices=vertices,
            facets=facets,
            aspect_ratio=measured_ratio,
            measure=actual_measure,
        )
    raise ShapeGenerationError(
        "could not satisfy minimum feature/aspect constraints after "
        f"{max_regeneration_attempts} attempts; last minimum features={last_feature}"
    )


def generate_shapes(
    samples: Sequence[Any],
    dimension: int,
    rng: np.random.Generator | int | None = None,
    **settings: Any,
) -> tuple[ConvexParticle, ...]:
    """Generate particles in input order using one deterministic RNG stream."""

    generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    return tuple(generate_shape(sample, dimension, generator, **settings) for sample in samples)


def section_particle(
    particle: Any,
    z: float,
    *,
    tolerance: float = 1.0e-9,
) -> ConvexParticle | None:
    """Intersect one convex polyhedron with the horizontal plane ``Z=z``.

    The intersection of a convex polyhedron and a plane is a convex polygon.
    Edge/plane intersections are deduplicated before a deterministic 2-D hull
    is built.  A non-intersecting or merely tangent particle returns ``None``.
    """

    vertices = np.asarray(getattr(particle, "vertices"), dtype=float)
    facets = tuple(tuple(int(index) for index in face) for face in getattr(particle, "facets"))
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not facets:
        raise ValueError("section_particle requires a faceted 3-D particle")
    if not np.isfinite(z) or tolerance <= 0.0:
        raise ValueError("section plane and tolerance must be finite and positive")
    edges = {
        tuple(sorted((first, face[(index + 1) % len(face)])))
        for face in facets
        for index, first in enumerate(face)
    }
    intersections: list[np.ndarray] = []
    for first, second in sorted(edges):
        a, b = vertices[first], vertices[second]
        da, db = a[2] - z, b[2] - z
        if abs(da) <= tolerance and abs(db) <= tolerance:
            intersections.extend((a[:2], b[:2]))
        elif abs(da) <= tolerance:
            intersections.append(a[:2])
        elif abs(db) <= tolerance:
            intersections.append(b[:2])
        elif da * db < 0.0:
            parameter = da / (da - db)
            intersections.append(a[:2] + parameter * (b[:2] - a[:2]))
    unique: list[np.ndarray] = []
    for point in intersections:
        if not any(float(np.linalg.norm(point - stored)) <= tolerance for stored in unique):
            unique.append(np.asarray(point, dtype=float))
    if len(unique) < 3:
        return None
    try:
        polygon = _convex_hull_2d(np.asarray(unique, dtype=float))
    except ShapeGenerationError:
        return None
    area = polygon_area(polygon)
    if area <= tolerance * tolerance:
        return None
    ratio = measure_aspect_ratio(polygon)
    elongated = ratio > 3.0
    return ConvexParticle(
        particle_id=_field(particle, ("particle_id", "id"), 0),
        class_id=_field(particle, ("class_id",), ""),
        size_bin=_field(particle, ("size_bin",), ""),
        diameter=equivalent_diameter(area, 2),
        target_measure=area,
        elongated=elongated,
        target_aspect_ratio=ratio if elongated else None,
        vertices=polygon,
        facets=(),
        aspect_ratio=ratio,
        measure=area,
    )


def section_particles(
    particles: Sequence[Any],
    z: float,
    *,
    tolerance: float = 1.0e-9,
) -> tuple[ConvexParticle, ...]:
    """Return all non-degenerate particle sections in particle-ID order."""

    result = [section_particle(particle, z, tolerance=tolerance) for particle in particles]
    return tuple(item for item in result if item is not None)


__all__ = [
    "ConvexParticle",
    "ShapeGenerationError",
    "aspect_ratio",
    "equivalent_diameter",
    "generate_shape",
    "generate_shapes",
    "measure_aspect_ratio",
    "polygon_area",
    "polygon_centroid",
    "polygon_signed_area",
    "polyhedron_signed_volume",
    "polyhedron_volume",
    "section_particle",
    "section_particles",
]
