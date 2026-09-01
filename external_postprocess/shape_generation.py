"""Generación y medición deterministas de partículas convexas de agregado.

El módulo depende únicamente de NumPy. Las formas se almacenan como coordenadas
locales centradas; :mod:`external_postprocess.placement` aplica la transformación
rígida final para ubicarlas dentro de la probeta.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import pi
from typing import Any, Mapping, Sequence

import numpy as np


_EPS = 64.0 * np.finfo(float).eps

# Marco de seis semiespacios obtenido una sola vez mediante una búsqueda
# determinista fuera de línea. Es deliberadamente cercano a un cubo, pero sus
# normales opuestas y sus doce familias de aristas no son paralelas. Las
# perturbaciones por partícula y los chaflanes se aplican sobre este marco.
_COMPACT_CUBE_NORMALS = np.asarray(
    (
        (0.9878042040518936, -0.11645450609266707, -0.10334990308712332),
        (-0.9991782016322904, 0.0052378527242402445, -0.04019311236643684),
        (0.10624208650282582, 0.9937090616879248, -0.03542484685683446),
        (0.019824261877783887, -0.994162878161904, -0.10605267712717277),
        (-0.1274419774317798, 0.029433897835905554, 0.9914091930411293),
        (-0.012941991759091977, 0.09393279680960469, -0.9954944171279081),
    ),
    dtype=float,
)

POLYHEDRON_STRATEGIES = frozenset(("random_halfspaces", "compact_chamfered_cube"))


class ShapeGenerationError(RuntimeError):
    """Indica que no se pueden satisfacer las restricciones geométricas."""


@dataclass(frozen=True, eq=False)
class ConvexParticle:
    """Polígono o poliedro convexo expresado en coordenadas locales.

    ``facets`` está vacío para polígonos 2D. En 3D, cada tupla contiene los
    índices de vértices de una cara plana orientada hacia el exterior.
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
        """Devuelve una copia con los diagnósticos geométricos recalculados."""

        vertices = np.asarray(vertices, dtype=float)
        measure = polygon_area(vertices) if self.dimension == 2 else polyhedron_volume(vertices, self.facets)
        return replace(
            self,
            vertices=vertices,
            aspect_ratio=measure_aspect_ratio(vertices),
            measure=measure,
        )


def polygon_signed_area(vertices: np.ndarray) -> float:
    """Devuelve el área con signo de un polígono mediante la fórmula del cordón."""

    points = np.asarray(vertices, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("a polygon requires at least three 2-D vertices")
    return 0.5 * float(
        np.dot(points[:, 0], np.roll(points[:, 1], -1))
        - np.dot(points[:, 1], np.roll(points[:, 0], -1))
    )


def polygon_area(vertices: np.ndarray) -> float:
    """Devuelve el área sin signo de un polígono."""

    return abs(polygon_signed_area(vertices))


def polygon_centroid(vertices: np.ndarray) -> np.ndarray:
    """Devuelve el centroide de área de un polígono no degenerado."""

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
    """Devuelve el volumen con signo de una superficie cerrada orientada.

    Las caras pueden ser triángulos o polígonos convexos planos; para estos
    últimos se usa una triangulación en abanico.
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
    """Devuelve el volumen sin signo de un poliedro convexo cerrado."""

    return abs(polyhedron_signed_volume(vertices, facets))


def measure_aspect_ratio(vertices: np.ndarray) -> float:
    """Mide ``L/D`` a partir de las extensiones principales de los vértices.

    La definición es determinista e invariante ante rotaciones. La generación
    blanquea la plantilla base antes de aplicar la relación de aspecto solicitada,
    de modo que reproduce la elongación con precisión de punto flotante.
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


# Nombre público conservado por compatibilidad con el contrato de diseño.
aspect_ratio = measure_aspect_ratio


def equivalent_diameter(measure: float, dimension: int) -> float:
    """Devuelve el diámetro equivalente circular o esférico de un área o volumen."""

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
    """Calcula la envolvente de Andrew en sentido antihorario y sin colineales."""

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
    """Devuelve una matriz ortogonal aleatoria propia."""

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
    # Una corrección elimina prácticamente todo el error acumulado de potencia y raíz.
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


def _coefficient_of_variation(values: np.ndarray) -> float:
    samples = np.asarray(values, dtype=float)
    mean = float(np.mean(samples))
    if len(samples) < 2 or mean <= _EPS:
        return 0.0
    return float(np.std(samples) / mean)


def shape_irregularity_index(
    vertices: np.ndarray,
    facets: Sequence[Sequence[int]] = (),
) -> float:
    """Mide variación local de aristas, ángulos y áreas de cara.

    El índice vale cero para polígonos o poliedros localmente regulares. En 2D
    combina la dispersión relativa de longitudes y giros; en 3D combina la de
    longitudes de arista y áreas de cara. Es invariante ante escala y rotación.
    """

    points = np.asarray(vertices, dtype=float)
    if points.ndim != 2 or points.shape[1] not in (2, 3):
        raise ValueError("vertices must be an (n, 2) or (n, 3) array")
    if points.shape[1] == 2:
        edges = np.roll(points, -1, axis=0) - points
        lengths = np.linalg.norm(edges, axis=1)
        if np.any(lengths <= _EPS):
            raise ValueError("irregularity is undefined for zero-length edges")
        unit = edges / lengths[:, None]
        turns = np.arccos(
            np.clip(np.sum(unit * np.roll(unit, -1, axis=0), axis=1), -1.0, 1.0)
        )
        return float(
            np.hypot(
                _coefficient_of_variation(lengths),
                _coefficient_of_variation(turns),
            )
            / np.sqrt(2.0)
        )

    if not facets:
        raise ValueError("3-D irregularity requires facets")
    edge_indices = {
        tuple(sorted((int(first), int(face[(index + 1) % len(face)]))))
        for face in facets
        for index, first in enumerate(face)
    }
    edge_lengths = np.asarray(
        [np.linalg.norm(points[first] - points[second]) for first, second in edge_indices]
    )
    face_areas: list[float] = []
    for face in facets:
        face_points = points[np.asarray(face, dtype=int)]
        area = 0.0
        for index in range(1, len(face_points) - 1):
            area += 0.5 * float(
                np.linalg.norm(
                    np.cross(
                        face_points[index] - face_points[0],
                        face_points[index + 1] - face_points[0],
                    )
                )
            )
        face_areas.append(area)
    if np.any(edge_lengths <= _EPS) or any(area <= _EPS for area in face_areas):
        raise ValueError("irregularity is undefined for degenerate features")
    return float(
        np.hypot(
            _coefficient_of_variation(edge_lengths),
            _coefficient_of_variation(np.asarray(face_areas)),
        )
        / np.sqrt(2.0)
    )


def minimum_parallel_separation_degrees(
    vertices: np.ndarray,
    facets: Sequence[Sequence[int]] = (),
) -> float:
    """Devuelve la menor separación angular entre lados/caras no coincidentes.

    Cero indica paralelismo. En polígonos se comparan únicamente lados no
    adyacentes. En poliedros se toma el mínimo entre la separación de las
    normales de cara y la separación de todas las direcciones de arista; no se
    comparan entre sí normales y aristas porque son familias geométricas
    distintas.
    """

    points = np.asarray(vertices, dtype=float)
    if points.ndim != 2 or points.shape[1] not in (2, 3):
        raise ValueError("vertices must be an (n, 2) or (n, 3) array")
    direction_families: list[list[np.ndarray]] = []
    pair_families: list[list[tuple[int, int]]] = []
    if points.shape[1] == 2:
        edges = np.roll(points, -1, axis=0) - points
        lengths = np.linalg.norm(edges, axis=1)
        if np.any(lengths <= _EPS):
            raise ValueError("parallel angle is undefined for zero-length edges")
        directions = [edge / length for edge, length in zip(edges, lengths)]
        count = len(directions)
        pairs = [
            (first, second)
            for first in range(count)
            for second in range(first + 1, count)
            if second != first + 1 and not (first == 0 and second == count - 1)
        ]
        direction_families.append(directions)
        pair_families.append(pairs)
    else:
        if not facets:
            raise ValueError("3-D parallel angle requires facets")
        normals: list[np.ndarray] = []
        for face in facets:
            face_points = points[np.asarray(face, dtype=int)]
            normal = np.cross(
                face_points[1] - face_points[0],
                face_points[2] - face_points[0],
            )
            length = float(np.linalg.norm(normal))
            if length <= _EPS:
                raise ValueError("parallel angle is undefined for degenerate faces")
            normals.append(normal / length)
        normal_pairs = [
            (first, second)
            for first in range(len(normals))
            for second in range(first + 1, len(normals))
        ]
        edge_indices = sorted(
            {
                tuple(sorted((int(first), int(face[(index + 1) % len(face)]))))
                for face in facets
                for index, first in enumerate(face)
            }
        )
        edges = [points[second] - points[first] for first, second in edge_indices]
        edge_lengths = [float(np.linalg.norm(edge)) for edge in edges]
        if any(length <= _EPS for length in edge_lengths):
            raise ValueError("parallel angle is undefined for zero-length edges")
        edge_directions = [
            edge / length for edge, length in zip(edges, edge_lengths)
        ]
        edge_pairs = [
            (first, second)
            for first in range(len(edge_directions))
            for second in range(first + 1, len(edge_directions))
        ]
        direction_families.extend((normals, edge_directions))
        pair_families.extend((normal_pairs, edge_pairs))
    if not any(pair_families):
        return 90.0
    maximum_alignment = max(
        abs(float(np.dot(directions[first], directions[second])))
        for directions, pairs in zip(direction_families, pair_families)
        for first, second in pairs
    )
    return float(np.degrees(np.arccos(np.clip(maximum_alignment, 0.0, 1.0))))


def radial_symmetry_break_index(vertices: np.ndarray) -> float:
    """Mide cuánto se separa el par más parecido de radios de vértice.

    Las distancias se calculan respecto al centroide de los vértices y se
    normalizan por el radio medio, por lo que la métrica es adimensional e
    invariante ante traslación, rotación y escala. Una simetría exacta que
    empareja vértices produce cero; exigir un valor positivo evita prismas,
    pirámides regulares y simetrías de reflexión/rotación visualmente fuertes.
    """

    points = np.asarray(vertices, dtype=float)
    if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] not in (2, 3):
        raise ValueError("vertices must be an (n, 2) or (n, 3) array")
    centered = points - np.mean(points, axis=0)
    radii = np.linalg.norm(centered, axis=1)
    mean_radius = float(np.mean(radii))
    if not np.isfinite(mean_radius) or mean_radius <= _EPS:
        raise ValueError("radial separation is undefined for collapsed vertices")
    differences = np.abs(radii[:, None] - radii[None, :])
    upper = differences[np.triu_indices(len(radii), 1)]
    return float(np.min(upper) / mean_radius)


def oriented_bounding_box_ratio(
    vertices: np.ndarray,
    facets: Sequence[Sequence[int]] = (),
) -> float:
    """Mide el cociente entre la menor caja orientada candidata y la forma.

    En 2D se evalúa el rectángulo asociado con cada arista, que es exacto para
    un polígono convexo. En 3D se enumeran marcos cara--arista: cada normal de
    cara fija un eje y cada arista del poliedro, proyectada sobre esa cara, fija
    otro. Esta familia es determinista, invariante ante transformaciones rígidas
    y más amplia que usar solo las aristas incidentes a la cara.
    """

    points = np.asarray(vertices, dtype=float)
    if points.ndim != 2 or points.shape[1] not in (2, 3):
        raise ValueError("vertices must be an (n, 2) or (n, 3) array")
    if not np.all(np.isfinite(points)):
        raise ValueError("vertices must be finite")
    best = float("inf")
    if points.shape[1] == 2:
        measure = polygon_area(points)
        edges = np.roll(points, -1, axis=0) - points
        for edge in edges:
            length = float(np.linalg.norm(edge))
            if length <= _EPS:
                raise ValueError("oriented box is undefined for zero-length edges")
            axis_x = edge / length
            axis_y = np.asarray((-axis_x[1], axis_x[0]))
            extents = np.ptp(points @ np.column_stack((axis_x, axis_y)), axis=0)
            best = min(best, float(np.prod(extents)))
    else:
        if not facets:
            raise ValueError("3-D oriented box requires facets")
        measure = polyhedron_volume(points, facets)
        edge_indices = sorted(
            {
                tuple(sorted((int(first), int(face[(index + 1) % len(face)]))))
                for face in facets
                for index, first in enumerate(face)
            }
        )
        edge_vectors = [points[second] - points[first] for first, second in edge_indices]
        for face in facets:
            face_points = points[np.asarray(face, dtype=int)]
            normal = np.cross(
                face_points[1] - face_points[0],
                face_points[2] - face_points[0],
            )
            normal_length = float(np.linalg.norm(normal))
            if normal_length <= _EPS:
                raise ValueError("oriented box is undefined for degenerate faces")
            axis_z = normal / normal_length
            for edge in edge_vectors:
                projected = edge - axis_z * float(np.dot(edge, axis_z))
                projected_length = float(np.linalg.norm(projected))
                if projected_length <= _EPS:
                    continue
                axis_x = projected / projected_length
                axis_y = np.cross(axis_z, axis_x)
                frame = np.column_stack((axis_x, axis_y, axis_z))
                extents = np.ptp(points @ frame, axis=0)
                best = min(best, float(np.prod(extents)))
    if not np.isfinite(best) or not np.isfinite(measure) or measure <= _EPS:
        raise ValueError("oriented box ratio is undefined for a degenerate shape")
    return best / measure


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
    average_spacing = 2.0 * pi / vertex_count
    # Una partición lognormal del círculo evita la periodicidad angular de los
    # polígonos casi regulares sin crear ángulos degenerados.
    spacings = rng.lognormal(mean=0.0, sigma=0.38, size=vertex_count)
    spacings *= 2.0 * pi / float(np.sum(spacings))
    if (
        float(np.min(spacings)) < 0.32 * average_spacing
        or float(np.max(spacings)) > 2.05 * average_spacing
    ):
        raise ShapeGenerationError("random angular partition is too concentrated")
    angles = (
        rng.uniform(0.0, 2.0 * pi)
        + np.concatenate(([0.0], np.cumsum(spacings[:-1])))
    )
    radii = rng.uniform(1.0 - radial_jitter, 1.0 + radial_jitter, size=vertex_count)
    template = np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))
    hull = _convex_hull_2d(template)
    if len(hull) != vertex_count:
        raise ShapeGenerationError("an irregular polygon template lost a requested side")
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
    """Obtiene por fuerza bruta la envolvente triangular de pocos puntos 3D.

    Una terna forma una cara exactamente cuando los demás puntos están en un
    mismo semiespacio cerrado de su plano. Las nubes generadas tienen solo entre
    10 y 14 puntos, por lo que el método O(n^4) es sencillo y económico.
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
                # Orienta en sentido opuesto al interior para obtener volumen positivo.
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
    # Direcciones y radios esféricos aleatorios crean un poliedro convexo
    # irregular. El blanqueo elimina su anisotropía base accidental; después,
    # una transformación afín de determinante unitario impone la relación L/D
    # sin comprometer la convexidad ni la planitud de las caras.
    directions = rng.normal(size=(point_count, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    radii = rng.uniform(1.0 - radial_jitter, 1.0 + radial_jitter, size=point_count)
    template, facets = _convex_hull_3d(directions * radii[:, None])
    whitened = _whiten(template)
    middle = float(rng.uniform(1.0, ratio))
    singular_values = np.array([ratio, middle, 1.0], dtype=float)
    singular_values /= np.cbrt(np.prod(singular_values))  # Determinante unitario.
    deformation = np.diag(singular_values)
    vertices = whitened @ deformation @ _rotation_3d(rng).T
    signed_volume = polyhedron_signed_volume(vertices, facets)
    if signed_volume < 0.0:
        facets = tuple(tuple(reversed(face)) for face in facets)
    return vertices, facets


def _generate_controlled_face_polyhedron(
    rng: np.random.Generator,
    ratio: float,
    face_count: int,
    radial_jitter: float,
) -> tuple[np.ndarray, tuple[tuple[int, ...], ...]]:
    """Genera el polar de una nube aleatoria con un número exacto de caras.

    Cada punto extremo de la nube dual define un semiespacio del poliedro
    primario. Se rechazan nubes que no contengan estrictamente el origen o que
    pierdan algún extremo; por ello todas las caras solicitadas son activas y
    ninguna pareja se introduce paralela por construcción.
    """

    if face_count < 5:
        raise ShapeGenerationError("a controlled-face polyhedron requires at least five faces")
    directions = rng.normal(size=(face_count, 3))
    lengths = np.linalg.norm(directions, axis=1)
    if np.any(lengths <= _EPS):
        raise ShapeGenerationError("random face direction is degenerate")
    directions /= lengths[:, None]
    dual_radii = rng.uniform(
        max(0.5, 1.0 - radial_jitter),
        1.0 + radial_jitter,
        size=face_count,
    )
    dual = directions * dual_radii[:, None]
    dual_vertices, dual_facets = _convex_hull_3d(dual)
    if len(dual_vertices) != face_count:
        raise ShapeGenerationError("dual hull lost a requested face")
    dual_center = np.mean(dual_vertices, axis=0)
    scale = max(float(np.max(np.linalg.norm(dual_vertices - dual_center, axis=1))), 1.0)
    interior_margin = 1.0e-8 * scale
    for face in dual_facets:
        face_points = dual_vertices[np.asarray(face, dtype=int)]
        normal = np.cross(
            face_points[1] - face_points[0],
            face_points[2] - face_points[0],
        )
        length = float(np.linalg.norm(normal))
        if length <= _EPS:
            raise ShapeGenerationError("dual hull contains a degenerate face")
        normal /= length
        if float(np.dot(normal, -face_points[0])) > -interior_margin:
            raise ShapeGenerationError("dual hull does not strictly contain the origin")

    candidates: list[np.ndarray] = []
    plane_tolerance = 2.0e-9
    for first in range(face_count - 2):
        for second in range(first + 1, face_count - 1):
            for third in range(second + 1, face_count):
                matrix = dual[np.asarray((first, second, third), dtype=int)]
                if abs(float(np.linalg.det(matrix))) <= 2.0e-11:
                    continue
                vertex = np.linalg.solve(matrix, np.ones(3, dtype=float))
                if np.all(dual @ vertex <= 1.0 + plane_tolerance):
                    if not any(
                        float(np.linalg.norm(vertex - stored)) <= 5.0e-8
                        for stored in candidates
                    ):
                        candidates.append(vertex)
    if len(candidates) < 4:
        raise ShapeGenerationError("half-space intersection is degenerate")
    template = np.asarray(candidates, dtype=float)
    facets_list: list[tuple[int, ...]] = []
    for plane_index, normal in enumerate(dual):
        indices = np.flatnonzero(
            np.abs(template @ normal - 1.0) <= 8.0 * plane_tolerance
        )
        if len(indices) < 3:
            raise ShapeGenerationError("a requested face is inactive")
        face_center = np.mean(template[indices], axis=0)
        unit_normal = normal / np.linalg.norm(normal)
        reference = (
            np.array([1.0, 0.0, 0.0])
            if abs(float(unit_normal[0])) < 0.8
            else np.array([0.0, 1.0, 0.0])
        )
        axis_u = np.cross(reference, unit_normal)
        axis_u /= np.linalg.norm(axis_u)
        axis_v = np.cross(unit_normal, axis_u)
        relative = template[indices] - face_center
        angles = np.arctan2(relative @ axis_v, relative @ axis_u)
        facets_list.append(tuple(int(indices[index]) for index in np.argsort(angles)))
    facets = tuple(facets_list)
    incidence: dict[tuple[int, int], int] = {}
    for face in facets:
        for index, first in enumerate(face):
            edge = tuple(sorted((first, face[(index + 1) % len(face)])))
            incidence[edge] = incidence.get(edge, 0) + 1
    if not incidence or any(count != 2 for count in incidence.values()):
        raise ShapeGenerationError("controlled-face polyhedron is not a closed two-manifold")
    whitened = _whiten(template)
    middle = float(rng.uniform(1.0, ratio))
    singular_values = np.array([ratio, middle, 1.0], dtype=float)
    singular_values /= np.cbrt(np.prod(singular_values))
    vertices = whitened @ np.diag(singular_values) @ _rotation_3d(rng).T
    if polyhedron_signed_volume(vertices, facets) < 0.0:
        facets = tuple(tuple(reversed(face)) for face in facets)
    return vertices, facets


def _polyhedron_from_halfspaces(
    normals: np.ndarray,
    distances: np.ndarray,
) -> tuple[np.ndarray, tuple[tuple[int, ...], ...]]:
    """Interseca pocos semiespacios ``normal·x <= distance`` sin SciPy."""

    planes = np.asarray(normals, dtype=float)
    offsets = np.asarray(distances, dtype=float)
    if (
        planes.ndim != 2
        or planes.shape[1] != 3
        or offsets.shape != (len(planes),)
        or len(planes) < 4
        or not np.all(np.isfinite(planes))
        or not np.all(np.isfinite(offsets))
        or np.any(offsets <= 0.0)
    ):
        raise ShapeGenerationError("invalid compact half-space system")
    dual = planes / offsets[:, None]
    plane_tolerance = 2.0e-9
    candidates: list[np.ndarray] = []
    for first in range(len(dual) - 2):
        for second in range(first + 1, len(dual) - 1):
            for third in range(second + 1, len(dual)):
                matrix = dual[np.asarray((first, second, third), dtype=int)]
                if abs(float(np.linalg.det(matrix))) <= 2.0e-11:
                    continue
                vertex = np.linalg.solve(matrix, np.ones(3, dtype=float))
                if np.all(dual @ vertex <= 1.0 + plane_tolerance) and not any(
                    float(np.linalg.norm(vertex - stored)) <= 5.0e-8
                    for stored in candidates
                ):
                    candidates.append(vertex)
    if len(candidates) < 4:
        raise ShapeGenerationError("compact half-space intersection is degenerate")
    template = np.asarray(candidates, dtype=float)
    facets_list: list[tuple[int, ...]] = []
    for normal in dual:
        indices = np.flatnonzero(
            np.abs(template @ normal - 1.0) <= 8.0 * plane_tolerance
        )
        if len(indices) < 3:
            raise ShapeGenerationError("a compact half-space is inactive")
        unit_normal = normal / np.linalg.norm(normal)
        reference = (
            np.array([1.0, 0.0, 0.0])
            if abs(float(unit_normal[0])) < 0.8
            else np.array([0.0, 1.0, 0.0])
        )
        axis_u = np.cross(reference, unit_normal)
        axis_u /= np.linalg.norm(axis_u)
        axis_v = np.cross(unit_normal, axis_u)
        face_center = np.mean(template[indices], axis=0)
        relative = template[indices] - face_center
        angles = np.arctan2(relative @ axis_v, relative @ axis_u)
        facets_list.append(tuple(int(indices[index]) for index in np.argsort(angles)))
    facets = tuple(facets_list)
    incidence: dict[tuple[int, int], int] = {}
    for face in facets:
        for index, first in enumerate(face):
            edge = tuple(sorted((first, face[(index + 1) % len(face)])))
            incidence[edge] = incidence.get(edge, 0) + 1
    if not incidence or any(count != 2 for count in incidence.values()):
        raise ShapeGenerationError("compact polyhedron is not a closed two-manifold")
    return template, facets


def _generate_compact_chamfered_cube(
    rng: np.random.Generator,
    ratio: float,
    face_count: int,
    radial_jitter: float,
) -> tuple[np.ndarray, tuple[tuple[int, ...], ...]]:
    """Genera un hexaedro inclinado compacto con cero a cuatro chaflanes.

    Las seis normales base evitan las familias paralelas de una caja. Los
    chaflanes se toman de una de las dos clases de paridad de sus vértices, por
    lo que nunca se cortan dos extremos unidos por una arista. El resultado usa
    entre seis y diez caras y conserva una caja orientada mucho más eficiente
    que una nube de semiespacios uniformes sobre la esfera.
    """

    if not 6 <= face_count <= 10:
        raise ShapeGenerationError("compact polyhedra require between six and ten faces")
    normal_jitter = 0.012 * radial_jitter
    normals: list[np.ndarray] = []
    for base in _COMPACT_CUBE_NORMALS:
        perturbation = rng.normal(size=3)
        perturbation -= base * float(np.dot(perturbation, base))
        normal = base + normal_jitter * perturbation
        normal /= np.linalg.norm(normal)
        normals.append(normal)
    plane_normals = np.asarray(normals, dtype=float)
    plane_distances = rng.uniform(
        1.0 - radial_jitter,
        1.0 + radial_jitter,
        size=6,
    )

    base_vertices: list[np.ndarray] = []
    tags: list[tuple[int, int, int]] = []
    for x_side in (0, 1):
        for y_side in (0, 1):
            for z_side in (0, 1):
                tag = (x_side, y_side, z_side)
                indices = (x_side, 2 + y_side, 4 + z_side)
                matrix = plane_normals[np.asarray(indices, dtype=int)]
                if abs(float(np.linalg.det(matrix))) <= 2.0e-11:
                    raise ShapeGenerationError("compact cube frame is degenerate")
                vertex = np.linalg.solve(
                    matrix,
                    plane_distances[np.asarray(indices, dtype=int)],
                )
                if np.any(plane_normals @ vertex > plane_distances + 1.0e-8):
                    raise ShapeGenerationError("compact cube frame changed combinatorics")
                base_vertices.append(vertex)
                tags.append(tag)

    chamfer_count = face_count - 6
    if chamfer_count:
        parity = int(rng.integers(0, 2))
        candidates = [
            index for index, tag in enumerate(tags) if sum(tag) % 2 == parity
        ]
        rng.shuffle(candidates)
        chamfer_normals: list[np.ndarray] = []
        chamfer_distances: list[float] = []
        chamfer_normal_jitter = 0.18 if chamfer_count == 4 else 0.06
        base_array = np.asarray(base_vertices, dtype=float)
        for vertex_index in candidates[:chamfer_count]:
            tag = tags[vertex_index]
            incident = (tag[0], 2 + tag[1], 4 + tag[2])
            normal = np.sum(
                plane_normals[np.asarray(incident, dtype=int)], axis=0
            )
            normal /= np.linalg.norm(normal)
            perturbation = rng.normal(size=3)
            perturbation -= normal * float(np.dot(perturbation, normal))
            normal += chamfer_normal_jitter * perturbation
            normal /= np.linalg.norm(normal)
            projections = base_array @ normal
            ordered = np.sort(projections)
            gap = float(ordered[-1] - ordered[-2])
            if gap <= _EPS:
                raise ShapeGenerationError("compact chamfer has no supporting gap")
            depth = float(rng.uniform(0.4, 0.65))
            chamfer_normals.append(normal)
            chamfer_distances.append(
                float(projections[vertex_index]) - depth * gap
            )
        plane_normals = np.vstack((plane_normals, np.asarray(chamfer_normals)))
        plane_distances = np.concatenate(
            (plane_distances, np.asarray(chamfer_distances))
        )

    template, facets = _polyhedron_from_halfspaces(
        plane_normals,
        plane_distances,
    )
    if len(facets) != face_count:
        raise ShapeGenerationError("compact polyhedron lost a requested face")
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
    minimum_irregularity: float = 0.06,
    minimum_parallel_angle_degrees: float = 2.0,
    minimum_radial_separation_ratio: float = 0.0,
    max_regeneration_attempts: int = 256,
    polyhedron_strategy: str = "random_halfspaces",
) -> ConvexParticle:
    """Genera una partícula convexa desde un mapeo o una muestra estructurada.

    Se aceptan ``diameter_mm`` como alias de ``diameter`` y ``measure`` como
    alias de ``target_measure``. Proporcionar un entero en ``rng`` equivale a
    ``numpy.random.default_rng(seed)``.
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
    if not np.isfinite(minimum_irregularity) or minimum_irregularity < 0.0:
        raise ValueError("minimum_irregularity must be finite and non-negative")
    if (
        not np.isfinite(minimum_parallel_angle_degrees)
        or not 0.0 <= minimum_parallel_angle_degrees < 90.0
    ):
        raise ValueError(
            "minimum_parallel_angle_degrees must be finite and in [0, 90)"
        )
    if (
        not np.isfinite(minimum_radial_separation_ratio)
        or minimum_radial_separation_ratio < 0.0
    ):
        raise ValueError(
            "minimum_radial_separation_ratio must be finite and non-negative"
        )
    lower_vertices, upper_vertices = vertex_count_range
    if lower_vertices < 3 or upper_vertices < lower_vertices:
        raise ValueError("invalid vertex_count_range")
    if dimension == 3 and lower_vertices < 4:
        raise ValueError("3-D shape generation requires at least four template vertices")
    if not 0.0 <= radial_jitter < 1.0:
        raise ValueError("radial_jitter must be in [0, 1)")
    if max_regeneration_attempts < 1:
        raise ValueError("max_regeneration_attempts must be positive")
    if polyhedron_strategy not in POLYHEDRON_STRATEGIES:
        choices = ", ".join(sorted(POLYHEDRON_STRATEGIES))
        raise ValueError(f"polyhedron_strategy must be one of: {choices}")
    if dimension == 2 and polyhedron_strategy != "random_halfspaces":
        raise ValueError("polyhedron_strategy applies only to 3-D generation")
    if polyhedron_strategy == "compact_chamfered_cube":
        if face_bounds is None:
            raise ValueError(
                "compact_chamfered_cube requires an explicit face_count_range"
            )
        if face_bounds[1] < 6:
            raise ValueError(
                "compact_chamfered_cube requires at least six allowed faces"
            )

    last_feature: tuple[float, float | None] | None = None
    last_quality: tuple[float, float, float] | None = None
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
                    lower_faces = (
                        max(6, face_bounds[0])
                        if polyhedron_strategy == "compact_chamfered_cube"
                        else face_bounds[0]
                    )
                    count = int(generator.integers(lower_faces, face_bounds[1] + 1))
                    if polyhedron_strategy == "compact_chamfered_cube":
                        vertices, facets = _generate_compact_chamfered_cube(
                            generator, ratio, count, radial_jitter
                        )
                    else:
                        vertices, facets = _generate_controlled_face_polyhedron(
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
        irregularity = shape_irregularity_index(vertices, facets)
        parallel_angle = minimum_parallel_separation_degrees(vertices, facets)
        radial_separation = radial_symmetry_break_index(vertices)
        last_quality = (irregularity, parallel_angle, radial_separation)
        if irregularity + _EPS < minimum_irregularity:
            continue
        if parallel_angle + _EPS < minimum_parallel_angle_degrees:
            continue
        if radial_separation + _EPS < minimum_radial_separation_ratio:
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
        "could not satisfy feature/aspect/irregularity constraints after "
        f"{max_regeneration_attempts} attempts; last minimum features={last_feature}; "
        f"last irregularity/parallel-angle/radial-separation={last_quality}"
    )


def generate_shapes(
    samples: Sequence[Any],
    dimension: int,
    rng: np.random.Generator | int | None = None,
    **settings: Any,
) -> tuple[ConvexParticle, ...]:
    """Genera partículas en el orden de entrada con un único flujo determinista."""

    generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    return tuple(generate_shape(sample, dimension, generator, **settings) for sample in samples)


def section_particle(
    particle: Any,
    z: float,
    *,
    tolerance: float = 1.0e-9,
) -> ConvexParticle | None:
    """Interseca un poliedro convexo con el plano horizontal ``Z=z``.

    La intersección es un polígono convexo. Los cruces arista-plano se deduplican
    antes de construir una envolvente 2D determinista. Si la partícula no corta
    el plano o solo es tangente, se devuelve ``None``.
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
    """Devuelve las secciones no degeneradas ordenadas por identificador."""

    result = [section_particle(particle, z, tolerance=tolerance) for particle in particles]
    return tuple(item for item in result if item is not None)


__all__ = [
    "ConvexParticle",
    "POLYHEDRON_STRATEGIES",
    "ShapeGenerationError",
    "aspect_ratio",
    "equivalent_diameter",
    "generate_shape",
    "generate_shapes",
    "measure_aspect_ratio",
    "minimum_parallel_separation_degrees",
    "oriented_bounding_box_ratio",
    "polygon_area",
    "polygon_centroid",
    "polygon_signed_area",
    "polyhedron_signed_volume",
    "polyhedron_volume",
    "shape_irregularity_index",
    "section_particle",
    "section_particles",
]
