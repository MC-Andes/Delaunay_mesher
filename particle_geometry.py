"""Geometria conformante para el modelo particula--matriz.

El modulo no conoce el formato ``.tess`` de Neper.  Su frontera de entrada es
``ConvexCell``: en 2D los vertices estan ordenados sobre el contorno y en 3D
``facets`` contiene caras poligonales mediante indices locales de vertices.
Esta separacion permite que :mod:`neper_topology` actue como adaptador sin que
el escritor de Gmsh tenga un segundo parser de TESS.

La matriz se representa como una sola superficie/volumen con cavidades.  Las
curvas (2D) o superficies (3D) de cada particula se reutilizan con orientacion
opuesta en la cavidad de la matriz, produciendo una BRep conformante.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple


Point = Tuple[float, ...]
Facet = Tuple[int, ...]


class ParticleGeometryError(ValueError):
    """Indica que una celda o una geometria de fases no es valida."""


class TopologyCellLike(Protocol):
    """Contrato minimo que un adaptador de ``neper_topology`` debe exponer."""

    @property
    def cell_id(self) -> int:
        ...

    @property
    def vertices(self) -> Sequence[Sequence[float]]:
        ...

    @property
    def facets(self) -> Sequence[Sequence[int]]:
        ...


@dataclass(frozen=True)
class ConvexCell:
    """Celda convexa independiente del origen de la topologia.

    ``vertices`` usa coordenadas cartesianas 2D o 3D. En 2D deben aparecer en
    orden ciclico (horario o antihorario) y ``facets`` se deja vacio. En 3D
    cada cara de ``facets`` es un poligono simple con indices locales, basado
    en cero; la orientacion de entrada puede ser cualquiera y se normaliza.
    """

    cell_id: int
    vertices: Tuple[Point, ...]
    facets: Tuple[Facet, ...] = ()

    def __post_init__(self) -> None:
        vertices = tuple(tuple(float(value) for value in point) for point in self.vertices)
        facets = tuple(tuple(int(index) for index in facet) for facet in self.facets)
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "facets", facets)
        if self.cell_id < 1:
            raise ParticleGeometryError("cell_id debe ser un entero positivo")
        if not vertices:
            raise ParticleGeometryError(f"La celda {self.cell_id} no tiene vertices")
        dimension = len(vertices[0])
        if dimension not in (2, 3):
            raise ParticleGeometryError(
                f"La celda {self.cell_id} debe ser 2D o 3D; se recibio {dimension}D"
            )
        if any(len(point) != dimension for point in vertices):
            raise ParticleGeometryError(
                f"La celda {self.cell_id} mezcla coordenadas de distinta dimension"
            )
        if any(not math.isfinite(value) for point in vertices for value in point):
            raise ParticleGeometryError(
                f"La celda {self.cell_id} contiene coordenadas no finitas"
            )
        if len(set(vertices)) != len(vertices):
            raise ParticleGeometryError(
                f"La celda {self.cell_id} contiene vertices duplicados"
            )
        if dimension == 2:
            if len(vertices) < 3:
                raise ParticleGeometryError(
                    f"La celda 2D {self.cell_id} necesita al menos tres vertices"
                )
            if facets:
                raise ParticleGeometryError(
                    f"La celda 2D {self.cell_id} debe usar vertices ciclicos y facets=()"
                )
        else:
            if len(vertices) < 4 or len(facets) < 4:
                raise ParticleGeometryError(
                    f"La celda 3D {self.cell_id} necesita al menos cuatro vertices y caras"
                )
            for face_number, facet in enumerate(facets, start=1):
                if len(facet) < 3 or len(set(facet)) != len(facet):
                    raise ParticleGeometryError(
                        f"Cara {face_number} invalida en la celda {self.cell_id}"
                    )
                if any(index < 0 or index >= len(vertices) for index in facet):
                    raise ParticleGeometryError(
                        f"Cara {face_number} de la celda {self.cell_id} referencia un vertice inexistente"
                    )

    @property
    def dimension(self) -> int:
        return len(self.vertices[0])


@dataclass(frozen=True)
class ParticleTarget:
    """Datos que enlazan una instancia del planificador con una celda."""

    particle_id: int
    class_id: int
    target_measure: float
    container_id: Optional[int] = None
    target_diameter: Optional[float] = None


@dataclass(frozen=True)
class HomotheticParticle:
    """Resultado auditable de reducir una celda convexa."""

    particle_id: int
    class_id: int
    container_id: int
    target_measure: float
    target_diameter: Optional[float]
    container_measure: float
    center: Point
    scale_factor: float
    vertices: Tuple[Point, ...]
    facets: Tuple[Facet, ...]
    final_measure: float
    equivalent_diameter: float
    final_centroid: Point
    feature_regularized: bool
    minimum_feature_size: float
    regularization_operation_count: int
    original_vertex_count: int
    original_facet_count: int
    original_minimum_edge_length: float
    original_minimum_face_equivalent_diameter: Optional[float]
    minimum_edge_length: float
    minimum_face_equivalent_diameter: Optional[float]

    @property
    def dimension(self) -> int:
        return len(self.center)

    def as_cell(self) -> ConvexCell:
        return ConvexCell(self.particle_id, self.vertices, self.facets)


@dataclass(frozen=True)
class CellFeatureMetrics:
    """Tamanos de rasgos que pueden forzar elementos FEM irrelevantes."""

    minimum_edge_length: float
    minimum_face_area: Optional[float]
    minimum_face_equivalent_diameter: Optional[float]
    edge_count: int
    face_count: int


@dataclass(frozen=True)
class ParticleMatrixGeometry:
    """Geometria validada antes de escribir la BRep."""

    dimension: int
    domain_side: float
    particles: Tuple[HomotheticParticle, ...]
    matrix_measure: float
    origin: Point

    @property
    def domain_measure(self) -> float:
        return self.domain_side ** self.dimension

    @property
    def particle_measure(self) -> float:
        return math.fsum(particle.final_measure for particle in self.particles)

    @property
    def particle_fraction(self) -> float:
        return self.particle_measure / self.domain_measure


@dataclass(frozen=True)
class GmshBRepResult:
    """IDs deterministas emitidos en un archivo ``.geo``."""

    path: Path
    dimension: int
    matrix_entity_id: int
    particle_entity_ids: Mapping[int, int]
    interface_entity_ids: Mapping[int, Tuple[int, ...]]
    physical_groups: Mapping[str, Tuple[int, Tuple[int, ...]]]


def convex_cell_from_topology(cell: TopologyCellLike) -> ConvexCell:
    """Adapta un objeto topologico que cumpla :class:`TopologyCellLike`."""

    return ConvexCell(
        cell_id=int(cell.cell_id),
        vertices=tuple(tuple(point) for point in cell.vertices),
        facets=tuple(tuple(face) for face in cell.facets),
    )


def _sub(a: Point, b: Point) -> Point:
    return tuple(left - right for left, right in zip(a, b))


def _dot(a: Point, b: Point) -> float:
    return math.fsum(left * right for left, right in zip(a, b))


def _cross(a: Point, b: Point) -> Point:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _face_area_vector(vertices: Sequence[Point], facet: Facet) -> Point:
    """Vector area de Newell, robusto ante tres vertices iniciales alineados."""

    reference = vertices[facet[0]]
    relative = tuple(_sub(vertices[index], reference) for index in facet)
    vectors = tuple(
        _cross(relative[index], relative[(index + 1) % len(relative)])
        for index in range(len(relative))
    )
    return tuple(
        0.5 * math.fsum(vector[axis] for vector in vectors) for axis in range(3)
    )


def _norm(vector: Point) -> float:
    return math.sqrt(_dot(vector, vector))


def _mean(points: Sequence[Point]) -> Point:
    return tuple(
        math.fsum(point[axis] for point in points) / len(points)
        for axis in range(len(points[0]))
    )


def _characteristic_length(vertices: Sequence[Point]) -> float:
    """Longitud intrinseca, independiente de unidades y traslacion."""

    dimension = len(vertices[0])
    spans = tuple(
        max(point[axis] for point in vertices)
        - min(point[axis] for point in vertices)
        for axis in range(dimension)
    )
    return _norm(spans)


def _signed_polygon_area(vertices: Sequence[Point]) -> float:
    origin_x, origin_y = vertices[0]
    return 0.5 * math.fsum(
        (vertices[index][0] - origin_x)
        * (vertices[(index + 1) % len(vertices)][1] - origin_y)
        - (vertices[(index + 1) % len(vertices)][0] - origin_x)
        * (vertices[index][1] - origin_y)
        for index in range(len(vertices))
    )


def _ordered_polygon(vertices: Sequence[Point], tolerance: float) -> Tuple[Point, ...]:
    area = _signed_polygon_area(vertices)
    scale = _characteristic_length(vertices)
    if abs(area) <= tolerance * scale * scale:
        raise ParticleGeometryError("El poligono tiene area nula o degenerada")
    ordered = tuple(vertices if area > 0.0 else reversed(vertices))
    signs: List[float] = []
    for index in range(len(ordered)):
        a = ordered[index]
        b = ordered[(index + 1) % len(ordered)]
        c = ordered[(index + 2) % len(ordered)]
        turn = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if abs(turn) > tolerance * scale * scale:
            signs.append(turn)
    if not signs or any(turn < 0.0 for turn in signs):
        raise ParticleGeometryError("El poligono debe ser convexo y tener un contorno simple")
    return ordered


def _polygon_measure_centroid(
    vertices: Sequence[Point], tolerance: float
) -> Tuple[float, Point]:
    ordered = _ordered_polygon(vertices, tolerance)
    origin_x, origin_y = ordered[0]
    shifted = tuple((x - origin_x, y - origin_y) for x, y in ordered)
    twice_area = math.fsum(
        shifted[index][0] * shifted[(index + 1) % len(shifted)][1]
        - shifted[(index + 1) % len(shifted)][0] * shifted[index][1]
        for index in range(len(shifted))
    )
    centroid_x = origin_x + math.fsum(
        (shifted[index][0] + shifted[(index + 1) % len(shifted)][0])
        * (
            shifted[index][0] * shifted[(index + 1) % len(shifted)][1]
            - shifted[(index + 1) % len(shifted)][0] * shifted[index][1]
        )
        for index in range(len(shifted))
    ) / (3.0 * twice_area)
    centroid_y = origin_y + math.fsum(
        (shifted[index][1] + shifted[(index + 1) % len(shifted)][1])
        * (
            shifted[index][0] * shifted[(index + 1) % len(shifted)][1]
            - shifted[(index + 1) % len(shifted)][0] * shifted[index][1]
        )
        for index in range(len(shifted))
    ) / (3.0 * twice_area)
    return 0.5 * twice_area, (centroid_x, centroid_y)


def _normalised_polyhedron_facets(
    cell: ConvexCell, tolerance: float
) -> Tuple[Facet, ...]:
    reference = _mean(cell.vertices)
    scale = _characteristic_length(cell.vertices)
    normalised: List[Facet] = []
    edge_counts: Dict[Tuple[int, int], int] = {}
    for face_number, original in enumerate(cell.facets, start=1):
        face = tuple(original)
        a = cell.vertices[face[0]]
        normal = _face_area_vector(cell.vertices, face)
        if _norm(normal) <= tolerance * scale * scale:
            raise ParticleGeometryError(
                f"Cara {face_number} degenerada en la celda {cell.cell_id}"
            )
        for index in face[3:]:
            distance = abs(_dot(normal, _sub(cell.vertices[index], a))) / _norm(normal)
            if distance > tolerance * scale:
                raise ParticleGeometryError(
                    f"Cara {face_number} no plana en la celda {cell.cell_id}"
                )
        face_center = _mean(tuple(cell.vertices[index] for index in face))
        if _dot(normal, _sub(face_center, reference)) < 0.0:
            face = tuple(reversed(face))
            a = cell.vertices[face[0]]
            normal = _face_area_vector(cell.vertices, face)
        normal_length = _norm(normal)
        for vertex in cell.vertices:
            signed_distance = _dot(normal, _sub(vertex, a)) / normal_length
            if signed_distance > tolerance * scale:
                raise ParticleGeometryError(
                    f"La celda {cell.cell_id} no es convexa o tiene una cara mal definida"
                )
        normalised.append(face)
        for index, start in enumerate(face):
            end = face[(index + 1) % len(face)]
            key = (min(start, end), max(start, end))
            edge_counts[key] = edge_counts.get(key, 0) + 1
    invalid_edges = [edge for edge, count in edge_counts.items() if count != 2]
    if invalid_edges:
        raise ParticleGeometryError(
            f"La celda {cell.cell_id} no es cerrada; {len(invalid_edges)} aristas no pertenecen a dos caras"
        )
    return tuple(normalised)


def _polyhedron_measure_centroid(
    cell: ConvexCell, tolerance: float
) -> Tuple[float, Point, Tuple[Facet, ...]]:
    facets = _normalised_polyhedron_facets(cell, tolerance)
    reference = _mean(cell.vertices)
    volume_tolerance = tolerance * _characteristic_length(cell.vertices) ** 3
    volumes: List[float] = []
    centroids: List[Point] = []
    for facet in facets:
        first = cell.vertices[facet[0]]
        for index in range(1, len(facet) - 1):
            second = cell.vertices[facet[index]]
            third = cell.vertices[facet[index + 1]]
            volume = _dot(
                _sub(first, reference),
                _cross(_sub(second, reference), _sub(third, reference)),
            ) / 6.0
            if volume < -volume_tolerance:
                raise ParticleGeometryError(
                    f"La celda {cell.cell_id} tiene una triangulacion degenerada o no convexa"
                )
            if abs(volume) <= volume_tolerance:
                continue
            volumes.append(volume)
            centroids.append(
                tuple(
                    (reference[axis] + first[axis] + second[axis] + third[axis]) / 4.0
                    for axis in range(3)
                )
            )
    total = math.fsum(volumes)
    if not math.isfinite(total) or total <= volume_tolerance:
        raise ParticleGeometryError(f"La celda {cell.cell_id} tiene volumen nulo")
    centroid = tuple(
        math.fsum(volume * center[axis] for volume, center in zip(volumes, centroids))
        / total
        for axis in range(3)
    )
    return total, centroid, facets


def cell_measure_and_centroid(
    cell: ConvexCell, *, tolerance: float = 1.0e-10
) -> Tuple[float, Point]:
    """Calcula medida y centroide geometrico, validando convexidad y cierre."""

    if tolerance <= 0.0 or not math.isfinite(tolerance):
        raise ParticleGeometryError("tolerance debe ser finita y positiva")
    if cell.dimension == 2:
        return _polygon_measure_centroid(cell.vertices, tolerance)
    measure, centroid, _ = _polyhedron_measure_centroid(cell, tolerance)
    return measure, centroid


def equivalent_diameter(measure: float, dimension: int) -> float:
    """Devuelve el diametro del circulo/esfera con la medida indicada."""

    if not math.isfinite(measure) or measure <= 0.0:
        raise ParticleGeometryError("La medida debe ser finita y positiva")
    if dimension == 2:
        return math.sqrt(4.0 * measure / math.pi)
    if dimension == 3:
        return (6.0 * measure / math.pi) ** (1.0 / 3.0)
    raise ParticleGeometryError("La dimension debe ser 2 o 3")


def homothety_factor(
    target_measure: float, container_measure: float, dimension: int
) -> float:
    """Calcula ``s`` y exige estrictamente ``0 < s < 1``."""

    if dimension not in (2, 3):
        raise ParticleGeometryError("La dimension debe ser 2 o 3")
    if not math.isfinite(target_measure) or target_measure <= 0.0:
        raise ParticleGeometryError("La medida objetivo debe ser finita y positiva")
    if not math.isfinite(container_measure) or container_measure <= 0.0:
        raise ParticleGeometryError("La medida del contenedor debe ser finita y positiva")
    if target_measure >= container_measure:
        raise ParticleGeometryError(
            "La particula debe ser estrictamente menor que su contenedor (se requiere 0 < s < 1)"
        )
    factor = (target_measure / container_measure) ** (1.0 / dimension)
    if not 0.0 < factor < 1.0:
        raise ParticleGeometryError(f"Factor homotetico invalido: {factor!r}")
    return factor


def point_in_convex_cell(
    point: Sequence[float], cell: ConvexCell, *, tolerance: float = 1.0e-9
) -> bool:
    """Comprueba pertenencia (incluida la frontera) a una celda convexa."""

    candidate = tuple(float(value) for value in point)
    if len(candidate) != cell.dimension:
        return False
    if cell.dimension == 2:
        ordered = _ordered_polygon(cell.vertices, tolerance)
        area_tolerance = tolerance * _characteristic_length(cell.vertices) ** 2
        for index, start in enumerate(ordered):
            end = ordered[(index + 1) % len(ordered)]
            cross = (end[0] - start[0]) * (candidate[1] - start[1]) - (
                end[1] - start[1]
            ) * (candidate[0] - start[0])
            if cross < -area_tolerance:
                return False
        return True
    facets = _normalised_polyhedron_facets(cell, tolerance)
    length_tolerance = tolerance * _characteristic_length(cell.vertices)
    for facet in facets:
        a = cell.vertices[facet[0]]
        normal = _face_area_vector(cell.vertices, facet)
        if _dot(normal, _sub(candidate, a)) > length_tolerance * _norm(normal):
            return False
    return True


def _cell_feature_details(
    cell: ConvexCell, tolerance: float
) -> Tuple[CellFeatureMetrics, Tuple[Tuple[float, Tuple[int, ...]], ...], Tuple[float, ...]]:
    """Devuelve metricas y la incidencia necesaria para simplificar rasgos."""

    if cell.dimension == 2:
        vertices = _ordered_polygon(cell.vertices, tolerance)
        edge_lengths = tuple(
            math.dist(vertices[index], vertices[(index + 1) % len(vertices)])
            for index in range(len(vertices))
        )
        metrics = CellFeatureMetrics(
            minimum_edge_length=min(edge_lengths),
            minimum_face_area=None,
            minimum_face_equivalent_diameter=None,
            edge_count=len(edge_lengths),
            face_count=1,
        )
        return (
            metrics,
            tuple((length, (index,)) for index, length in enumerate(edge_lengths)),
            (),
        )

    facets = _normalised_polyhedron_facets(cell, tolerance)
    edge_faces: Dict[Tuple[int, int], List[int]] = {}
    for face_index, facet in enumerate(facets):
        for index, start in enumerate(facet):
            end = facet[(index + 1) % len(facet)]
            edge_faces.setdefault((min(start, end), max(start, end)), []).append(
                face_index
            )
    edge_details = tuple(
        (
            math.dist(cell.vertices[start], cell.vertices[end]),
            tuple(face_ids),
        )
        for (start, end), face_ids in edge_faces.items()
    )
    face_areas = tuple(_norm(_face_area_vector(cell.vertices, facet)) for facet in facets)
    minimum_face_area = min(face_areas)
    metrics = CellFeatureMetrics(
        minimum_edge_length=min(length for length, _ in edge_details),
        minimum_face_area=minimum_face_area,
        minimum_face_equivalent_diameter=math.sqrt(
            4.0 * minimum_face_area / math.pi
        ),
        edge_count=len(edge_details),
        face_count=len(facets),
    )
    return metrics, edge_details, face_areas


def convex_cell_feature_metrics(
    cell: ConvexCell, *, tolerance: float = 1.0e-9
) -> CellFeatureMetrics:
    """Mide la menor arista y, en 3D, la menor cara del poliedro."""

    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ParticleGeometryError("tolerance debe ser finita y positiva")
    return _cell_feature_details(cell, tolerance)[0]


def _cell_halfspaces(
    cell: ConvexCell, tolerance: float
) -> Tuple[Tuple[Point, float], ...]:
    """Convierte un poligono/poliedro convexo en semiespacios ``n.x <= b``."""

    if cell.dimension == 2:
        vertices = _ordered_polygon(cell.vertices, tolerance)
        result: List[Tuple[Point, float]] = []
        for index, start in enumerate(vertices):
            end = vertices[(index + 1) % len(vertices)]
            direction = _sub(end, start)
            normal_length = math.hypot(direction[0], direction[1])
            normal = (direction[1] / normal_length, -direction[0] / normal_length)
            result.append((normal, _dot(normal, start)))
        return tuple(result)

    result = []
    for facet in _normalised_polyhedron_facets(cell, tolerance):
        normal = _face_area_vector(cell.vertices, facet)
        normal_length = _norm(normal)
        unit = tuple(value / normal_length for value in normal)
        result.append((unit, _dot(unit, cell.vertices[facet[0]])))
    return tuple(result)


def _deduplicate_point(
    points: List[Point], candidate: Point, distance_tolerance: float
) -> None:
    if not any(math.dist(point, candidate) <= distance_tolerance for point in points):
        points.append(candidate)


def _cell_from_halfspaces(
    planes: Sequence[Tuple[Point, float]],
    *,
    cell_id: int,
    dimension: int,
    scale: float,
    tolerance: float,
) -> ConvexCell:
    """Reconstruye la interseccion acotada de semiespacios en 2D/3D."""

    feasibility_tolerance = max(50.0 * tolerance * scale, 1.0e-12 * scale)
    duplicate_tolerance = max(10.0 * tolerance * scale, 1.0e-13 * scale)
    points: List[Point] = []
    if dimension == 2:
        for (first_normal, first_b), (second_normal, second_b) in combinations(
            planes, 2
        ):
            determinant = (
                first_normal[0] * second_normal[1]
                - first_normal[1] * second_normal[0]
            )
            if abs(determinant) <= 1.0e-12:
                continue
            candidate = (
                (first_b * second_normal[1] - first_normal[1] * second_b)
                / determinant,
                (first_normal[0] * second_b - first_b * second_normal[0])
                / determinant,
            )
            if all(
                _dot(normal, candidate) <= bound + feasibility_tolerance
                for normal, bound in planes
            ):
                _deduplicate_point(points, candidate, duplicate_tolerance)
        if len(points) < 3:
            raise ParticleGeometryError("La simplificacion 2D dejo una region no acotada")
        center = _mean(points)
        ordered = tuple(
            sorted(
                points,
                key=lambda point: math.atan2(
                    point[1] - center[1], point[0] - center[0]
                ),
            )
        )
        return ConvexCell(cell_id, ordered)

    for first, second, third in combinations(planes, 3):
        n1, b1 = first
        n2, b2 = second
        n3, b3 = third
        cross23 = _cross(n2, n3)
        determinant = _dot(n1, cross23)
        if abs(determinant) <= 1.0e-12:
            continue
        cross31 = _cross(n3, n1)
        cross12 = _cross(n1, n2)
        candidate = tuple(
            (
                b1 * cross23[axis]
                + b2 * cross31[axis]
                + b3 * cross12[axis]
            )
            / determinant
            for axis in range(3)
        )
        if all(
            _dot(normal, candidate) <= bound + feasibility_tolerance
            for normal, bound in planes
        ):
            _deduplicate_point(points, candidate, duplicate_tolerance)
    if len(points) < 4:
        raise ParticleGeometryError("La simplificacion 3D dejo una region no acotada")

    facets: List[Facet] = []
    for normal, bound in planes:
        indices = [
            index
            for index, point in enumerate(points)
            if abs(_dot(normal, point) - bound) <= feasibility_tolerance
        ]
        if len(indices) < 3:
            continue
        face_center = _mean(tuple(points[index] for index in indices))
        reference_axis: Point = (
            (1.0, 0.0, 0.0)
            if abs(normal[0]) <= abs(normal[1])
            and abs(normal[0]) <= abs(normal[2])
            else (
                (0.0, 1.0, 0.0)
                if abs(normal[1]) <= abs(normal[2])
                else (0.0, 0.0, 1.0)
            )
        )
        first_axis = _cross(reference_axis, normal)
        first_length = _norm(first_axis)
        first_axis = tuple(value / first_length for value in first_axis)
        second_axis = _cross(normal, first_axis)
        ordered = tuple(
            sorted(
                indices,
                key=lambda index: math.atan2(
                    _dot(_sub(points[index], face_center), second_axis),
                    _dot(_sub(points[index], face_center), first_axis),
                ),
            )
        )
        facets.append(ordered)
    if len(facets) < 4:
        raise ParticleGeometryError("La simplificacion 3D no produjo cuatro caras")
    used = sorted({index for facet in facets for index in facet})
    remap = {old: new for new, old in enumerate(used)}
    result = ConvexCell(
        cell_id,
        tuple(points[index] for index in used),
        tuple(tuple(remap[index] for index in facet) for facet in facets),
    )
    cell_measure_and_centroid(result, tolerance=tolerance)
    return result


def _rescale_cell_to_measure(
    cell: ConvexCell,
    target_measure: float,
    tolerance: float,
    *,
    center: Optional[Point] = None,
) -> Tuple[ConvexCell, float]:
    measure, measured_center = cell_measure_and_centroid(cell, tolerance=tolerance)
    scaling_center = measured_center if center is None else center
    factor = (target_measure / measure) ** (1.0 / cell.dimension)
    vertices = tuple(
        tuple(
            scaling_center[axis]
            + factor * (point[axis] - scaling_center[axis])
            for axis in range(cell.dimension)
        )
        for point in cell.vertices
    )
    result = ConvexCell(cell.cell_id, vertices, cell.facets)
    final_measure, _ = cell_measure_and_centroid(result, tolerance=tolerance)
    if abs(final_measure - target_measure) > tolerance * target_measure:
        raise ParticleGeometryError("La regularizacion no conservo la medida objetivo")
    return result, factor


def _convex_hull_without_vertex(
    cell: ConvexCell,
    vertex_index: int,
    *,
    tolerance: float,
) -> ConvexCell:
    """Reconstruye la envolvente convexa tras retirar un vertice problematico."""

    points = tuple(
        point for index, point in enumerate(cell.vertices) if index != vertex_index
    )
    if cell.dimension == 2:
        if len(points) < 3:
            raise ParticleGeometryError("La simplificacion 2D necesita tres vertices")
        center = _mean(points)
        ordered = tuple(
            sorted(
                points,
                key=lambda point: math.atan2(
                    point[1] - center[1], point[0] - center[0]
                ),
            )
        )
        return ConvexCell(cell.cell_id, ordered)

    if len(points) < 4:
        raise ParticleGeometryError("La simplificacion 3D necesita cuatro vertices")
    scale = _characteristic_length(points)
    plane_tolerance = max(50.0 * tolerance * scale, 1.0e-12 * scale)
    planes: List[Tuple[Point, float]] = []
    for first_index, second_index, third_index in combinations(range(len(points)), 3):
        first = points[first_index]
        normal = _cross(
            _sub(points[second_index], first),
            _sub(points[third_index], first),
        )
        normal_length = _norm(normal)
        if normal_length <= tolerance * scale * scale:
            continue
        signed = tuple(_dot(normal, _sub(point, first)) for point in points)
        if max(signed) <= plane_tolerance * normal_length:
            outward = tuple(value / normal_length for value in normal)
        elif min(signed) >= -plane_tolerance * normal_length:
            outward = tuple(-value / normal_length for value in normal)
        else:
            continue
        bound = _dot(outward, first)
        if any(
            _dot(outward, existing_normal) >= 1.0 - 1.0e-9
            and abs(bound - existing_bound) <= plane_tolerance
            for existing_normal, existing_bound in planes
        ):
            continue
        planes.append((outward, bound))
    if len(planes) < 4:
        raise ParticleGeometryError("No se pudo reconstruir la envolvente convexa 3D")
    return _cell_from_halfspaces(
        planes,
        cell_id=cell.cell_id,
        dimension=3,
        scale=scale,
        tolerance=tolerance,
    )


def _feature_quality(
    cell: ConvexCell, threshold: float, tolerance: float
) -> Tuple[Tuple[int, float], CellFeatureMetrics]:
    metrics, edges, face_areas = _cell_feature_details(cell, tolerance)
    ratios = [metrics.minimum_edge_length / threshold]
    violations = sum(length < threshold for length, _ in edges)
    if cell.dimension == 3:
        face_diameters = tuple(
            math.sqrt(4.0 * area / math.pi) for area in face_areas
        )
        ratios.append(min(face_diameters) / threshold)
        violations += sum(value < threshold for value in face_diameters)
    return (-violations, min(ratios)), metrics


def _regularize_particle_features(
    particle: ConvexCell,
    container: ConvexCell,
    *,
    target_measure: float,
    threshold: float,
    tolerance: float,
) -> Tuple[ConvexCell, int, CellFeatureMetrics]:
    """Elimina restricciones causantes de microaristas/microcaras.

    Quitar un semiespacio expande primero el poliedro. Luego se recupera la
    medida exacta mediante una homotecia respecto de su nuevo centroide y se
    exige que todos los vertices sigan dentro del contenedor original.
    """

    current = particle
    removed = 0
    _, container_center = cell_measure_and_centroid(
        container, tolerance=tolerance
    )
    while True:
        current_score, current_metrics = _feature_quality(
            current, threshold, tolerance
        )
        if current_score[0] == 0:
            return current, removed, current_metrics
        planes = _cell_halfspaces(current, tolerance)
        _, edges, face_areas = _cell_feature_details(current, tolerance)
        candidate_faces: List[int] = []
        if current.dimension == 2:
            candidate_faces.extend(
                face_ids[0]
                for length, face_ids in sorted(edges, key=lambda item: item[0])
                if length < threshold
            )
        else:
            candidate_faces.extend(
                index
                for index, area in sorted(
                    enumerate(face_areas), key=lambda item: item[1]
                )
                if math.sqrt(4.0 * area / math.pi) < threshold
            )
            for length, face_ids in sorted(edges, key=lambda item: item[0]):
                if length >= threshold:
                    continue
                candidate_faces.extend(
                    sorted(face_ids, key=lambda index: face_areas[index])
                )
        unique_candidates = tuple(dict.fromkeys(candidate_faces))
        best: Optional[Tuple[Tuple[int, float, float], ConvexCell, CellFeatureMetrics]] = None
        minimum_plane_count = current.dimension + 1
        for face_index in unique_candidates[:24]:
            remaining = tuple(
                plane for index, plane in enumerate(planes) if index != face_index
            )
            if len(remaining) < minimum_plane_count:
                continue
            try:
                expanded = _cell_from_halfspaces(
                    remaining,
                    cell_id=current.cell_id,
                    dimension=current.dimension,
                    scale=_characteristic_length(current.vertices),
                    tolerance=tolerance,
                )
                regularized, resize_factor = _rescale_cell_to_measure(
                    expanded,
                    target_measure,
                    tolerance,
                    center=container_center,
                )
                if not all(
                    point_in_convex_cell(
                        vertex, container, tolerance=10.0 * tolerance
                    )
                    for vertex in regularized.vertices
                ):
                    continue
                score, metrics = _feature_quality(
                    regularized, threshold, tolerance
                )
            except ParticleGeometryError:
                continue
            ranked = (score[0], score[1], -abs(math.log(resize_factor)))
            if best is None or ranked > best[0]:
                best = (ranked, regularized, metrics)
        if best is not None and best[0][:2] > current_score:
            current = best[1]
            removed += 1
            continue
        violating_vertices: List[int] = []
        if current.dimension == 2:
            ordered = _ordered_polygon(current.vertices, tolerance)
            for index in range(len(ordered)):
                if (
                    math.dist(ordered[index], ordered[(index + 1) % len(ordered)])
                    < threshold
                ):
                    violating_vertices.extend((index, (index + 1) % len(ordered)))
        else:
            facets = _normalised_polyhedron_facets(current, tolerance)
            edge_vertices: Dict[Tuple[int, int], None] = {}
            for face_index, facet in enumerate(facets):
                if math.sqrt(
                    4.0 * _norm(_face_area_vector(current.vertices, facet)) / math.pi
                ) < threshold:
                    violating_vertices.extend(facet)
                for index, start in enumerate(facet):
                    end = facet[(index + 1) % len(facet)]
                    edge_vertices[(min(start, end), max(start, end))] = None
            for start, end in edge_vertices:
                if math.dist(current.vertices[start], current.vertices[end]) < threshold:
                    violating_vertices.extend((start, end))
        for vertex_index in tuple(dict.fromkeys(violating_vertices))[:24]:
            try:
                reduced = _convex_hull_without_vertex(
                    current, vertex_index, tolerance=tolerance
                )
                regularized, resize_factor = _rescale_cell_to_measure(
                    reduced,
                    target_measure,
                    tolerance,
                    center=container_center,
                )
                if not all(
                    point_in_convex_cell(
                        vertex, container, tolerance=10.0 * tolerance
                    )
                    for vertex in regularized.vertices
                ):
                    continue
                score, metrics = _feature_quality(
                    regularized, threshold, tolerance
                )
            except ParticleGeometryError:
                continue
            ranked = (score[0], score[1], -abs(math.log(resize_factor)))
            if best is None or ranked > best[0]:
                best = (ranked, regularized, metrics)
        if best is None or best[0][:2] <= current_score:
            raise ParticleGeometryError(
                f"La particula {particle.cell_id} no pudo alcanzar un rasgo minimo "
                f"de {threshold:.9g} sin salir de su contenedor"
            )
        current = best[1]
        removed += 1


def build_homothetic_particle(
    container: ConvexCell,
    target: ParticleTarget,
    *,
    minimum_feature_ratio: float = 0.0,
    tolerance: float = 1.0e-9,
) -> HomotheticParticle:
    """Reduce una celda y, opcionalmente, elimina sus rasgos subresolvidos."""

    expected_container_id = target.container_id or target.particle_id
    if container.cell_id != expected_container_id:
        raise ParticleGeometryError(
            f"La particula {target.particle_id} esperaba la celda {expected_container_id}, "
            f"no la celda {container.cell_id}"
        )
    if target.particle_id < 1 or target.class_id < 1:
        raise ParticleGeometryError("particle_id y class_id deben ser positivos")
    if not math.isfinite(minimum_feature_ratio) or minimum_feature_ratio < 0.0:
        raise ParticleGeometryError(
            "minimum_feature_ratio debe ser finito y no negativo"
        )
    measure, center = cell_measure_and_centroid(container, tolerance=tolerance)
    factor = homothety_factor(target.target_measure, measure, container.dimension)
    vertices = tuple(
        tuple(center[axis] + factor * (vertex[axis] - center[axis]) for axis in range(container.dimension))
        for vertex in container.vertices
    )
    facets = (
        ()
        if container.dimension == 2
        else _normalised_polyhedron_facets(container, tolerance)
    )
    particle_cell = ConvexCell(target.particle_id, vertices, facets)
    original_feature_metrics = convex_cell_feature_metrics(
        particle_cell, tolerance=tolerance
    )
    original_vertex_count = len(particle_cell.vertices)
    original_facet_count = (
        len(particle_cell.vertices)
        if particle_cell.dimension == 2
        else len(particle_cell.facets)
    )
    requested_diameter = (
        float(target.target_diameter)
        if target.target_diameter is not None
        else equivalent_diameter(target.target_measure, container.dimension)
    )
    minimum_feature_size = minimum_feature_ratio * requested_diameter
    regularization_operation_count = 0
    if minimum_feature_size > 0.0:
        particle_cell, regularization_operation_count, feature_metrics = (
            _regularize_particle_features(
                particle_cell,
                container,
                target_measure=target.target_measure,
                threshold=minimum_feature_size,
                tolerance=tolerance,
            )
        )
    else:
        feature_metrics = convex_cell_feature_metrics(
            particle_cell, tolerance=tolerance
        )
    final_measure, _ = cell_measure_and_centroid(particle_cell, tolerance=tolerance)
    allowed_error = tolerance * target.target_measure
    if abs(final_measure - target.target_measure) > allowed_error:
        raise ParticleGeometryError(
            f"La particula {target.particle_id} no conserva la medida objetivo: "
            f"{final_measure:.17g} != {target.target_measure:.17g}"
        )
    if not all(
        point_in_convex_cell(vertex, container, tolerance=tolerance)
        for vertex in particle_cell.vertices
    ):
        raise ParticleGeometryError(
            f"La particula {target.particle_id} no esta contenida en la celda {container.cell_id}"
        )
    diameter = equivalent_diameter(final_measure, container.dimension)
    if target.target_diameter is not None:
        if not math.isfinite(target.target_diameter) or target.target_diameter <= 0.0:
            raise ParticleGeometryError("El diametro objetivo debe ser finito y positivo")
        diameter_tolerance = tolerance * target.target_diameter
        if abs(diameter - target.target_diameter) > diameter_tolerance:
            raise ParticleGeometryError(
                f"El diametro equivalente de la particula {target.particle_id} "
                f"({diameter:.17g}) no coincide con el objetivo ({target.target_diameter:.17g})"
            )
    _, final_centroid = cell_measure_and_centroid(
        particle_cell, tolerance=tolerance
    )
    return HomotheticParticle(
        particle_id=target.particle_id,
        class_id=target.class_id,
        container_id=container.cell_id,
        target_measure=target.target_measure,
        target_diameter=target.target_diameter,
        container_measure=measure,
        center=center,
        scale_factor=factor,
        vertices=particle_cell.vertices,
        facets=particle_cell.facets,
        final_measure=final_measure,
        equivalent_diameter=diameter,
        final_centroid=final_centroid,
        feature_regularized=regularization_operation_count > 0,
        minimum_feature_size=minimum_feature_size,
        regularization_operation_count=regularization_operation_count,
        original_vertex_count=original_vertex_count,
        original_facet_count=original_facet_count,
        original_minimum_edge_length=(
            original_feature_metrics.minimum_edge_length
        ),
        original_minimum_face_equivalent_diameter=(
            original_feature_metrics.minimum_face_equivalent_diameter
        ),
        minimum_edge_length=feature_metrics.minimum_edge_length,
        minimum_face_equivalent_diameter=(
            feature_metrics.minimum_face_equivalent_diameter
        ),
    )


def _projection(vertices: Sequence[Point], axis: Point) -> Tuple[float, float]:
    projected = tuple(_dot(vertex, axis) for vertex in vertices)
    return min(projected), max(projected)


def _unique_edges(cell: ConvexCell) -> Tuple[Point, ...]:
    edges: Dict[Tuple[int, int], Point] = {}
    for facet in cell.facets:
        for index, start in enumerate(facet):
            end = facet[(index + 1) % len(facet)]
            key = (min(start, end), max(start, end))
            edges[key] = _sub(cell.vertices[end], cell.vertices[start])
    return tuple(edges.values())


def convex_cells_overlap(
    first: ConvexCell, second: ConvexCell, *, tolerance: float = 1.0e-9
) -> bool:
    """Detecta solapamiento interior mediante el teorema del eje separador.

    El contacto de fronteras no cuenta como solapamiento. En 3D se prueban las
    normales de las caras y los productos cruzados entre aristas, por lo que
    tambien se cubren intersecciones sin vertices contenidos.
    """

    if first.dimension != second.dimension:
        raise ParticleGeometryError("No se pueden comparar celdas de distinta dimension")
    axes: List[Point] = []
    if first.dimension == 2:
        first_vertices = _ordered_polygon(first.vertices, tolerance)
        second_vertices = _ordered_polygon(second.vertices, tolerance)
        for vertices in (first_vertices, second_vertices):
            for index, start in enumerate(vertices):
                edge = _sub(vertices[(index + 1) % len(vertices)], start)
                axes.append((-edge[1], edge[0]))
    else:
        first_facets = _normalised_polyhedron_facets(first, tolerance)
        second_facets = _normalised_polyhedron_facets(second, tolerance)
        for cell, facets in ((first, first_facets), (second, second_facets)):
            for facet in facets:
                axes.append(_face_area_vector(cell.vertices, facet))
        for first_edge in _unique_edges(first):
            for second_edge in _unique_edges(second):
                axes.append(_cross(first_edge, second_edge))
    for axis in axes:
        length = _norm(axis)
        if not math.isfinite(length) or length == 0.0:
            continue
        unit = tuple(value / length for value in axis)
        first_min, first_max = _projection(first.vertices, unit)
        second_min, second_max = _projection(second.vertices, unit)
        separation_tolerance = tolerance * max(
            _characteristic_length(first.vertices),
            _characteristic_length(second.vertices),
        )
        if (
            first_max <= second_min + separation_tolerance
            or second_max <= first_min + separation_tolerance
        ):
            return False
    return True


def _bounds(vertices: Sequence[Point]) -> Tuple[Point, Point]:
    dimension = len(vertices[0])
    return (
        tuple(min(vertex[axis] for vertex in vertices) for axis in range(dimension)),
        tuple(max(vertex[axis] for vertex in vertices) for axis in range(dimension)),
    )


def _bounds_have_interior_overlap(
    first: Tuple[Point, Point], second: Tuple[Point, Point], tolerance: float
) -> bool:
    scale = max(
        _norm(_sub(first[1], first[0])),
        _norm(_sub(second[1], second[0])),
    )
    absolute_tolerance = tolerance * scale
    return all(
        first[1][axis] > second[0][axis] + absolute_tolerance
        and second[1][axis] > first[0][axis] + absolute_tolerance
        for axis in range(len(first[0]))
    )


def validate_non_overlapping_particles(
    particles: Sequence[HomotheticParticle], *, tolerance: float = 1.0e-9
) -> None:
    """Valida no solapamiento usando barrido AABB y SAT solo en candidatos."""

    indexed = sorted(
        ((particle, _bounds(particle.vertices)) for particle in particles),
        key=lambda item: item[1][0][0],
    )
    active: List[Tuple[HomotheticParticle, Tuple[Point, Point]]] = []
    for particle, bounds in indexed:
        # Los contactos cercanos se conservan; el SAT aplica despues una
        # tolerancia relativa a la escala de cada pareja.
        active = [item for item in active if item[1][1][0] >= bounds[0][0]]
        particle_cell = particle.as_cell()
        for other, other_bounds in active:
            if not _bounds_have_interior_overlap(bounds, other_bounds, tolerance):
                continue
            if convex_cells_overlap(particle_cell, other.as_cell(), tolerance=tolerance):
                raise ParticleGeometryError(
                    f"Las particulas {other.particle_id} y {particle.particle_id} se solapan"
                )
        active.append((particle, bounds))


def build_particle_matrix_geometry(
    containers: Sequence[ConvexCell],
    targets: Sequence[ParticleTarget],
    domain_side: float,
    *,
    origin: Optional[Sequence[float]] = None,
    minimum_feature_ratio: float = 0.0,
    tolerance: float = 1.0e-9,
) -> ParticleMatrixGeometry:
    """Construye y valida todas las particulas y el complemento de matriz."""

    if not containers or not targets:
        raise ParticleGeometryError("Se requiere al menos un contenedor y una particula")
    if len(containers) != len(targets):
        raise ParticleGeometryError(
            "Debe existir exactamente un contenedor por particula"
        )
    dimension = containers[0].dimension
    if any(container.dimension != dimension for container in containers):
        raise ParticleGeometryError("Todos los contenedores deben tener la misma dimension")
    if not math.isfinite(domain_side) or domain_side <= 0.0:
        raise ParticleGeometryError("domain_side debe ser finito y positivo")
    if not math.isfinite(minimum_feature_ratio) or minimum_feature_ratio < 0.0:
        raise ParticleGeometryError(
            "minimum_feature_ratio debe ser finito y no negativo"
        )
    domain_origin = tuple(float(value) for value in (origin or (0.0,) * dimension))
    if len(domain_origin) != dimension or any(
        not math.isfinite(value) for value in domain_origin
    ):
        raise ParticleGeometryError("El origen del dominio es invalido")
    containers_by_id = {container.cell_id: container for container in containers}
    if len(containers_by_id) != len(containers):
        raise ParticleGeometryError("Los IDs de contenedor deben ser unicos")
    particle_ids = {target.particle_id for target in targets}
    if len(particle_ids) != len(targets):
        raise ParticleGeometryError("Los IDs de particula deben ser unicos")
    reference_diameter = min(
        (
            float(target.target_diameter)
            if target.target_diameter is not None
            else equivalent_diameter(target.target_measure, dimension)
        )
        for target in targets
    )
    common_minimum_feature_size = minimum_feature_ratio * reference_diameter
    particles: List[HomotheticParticle] = []
    for target in sorted(targets, key=lambda item: item.particle_id):
        container_id = target.container_id or target.particle_id
        if container_id not in containers_by_id:
            raise ParticleGeometryError(
                f"No existe el contenedor {container_id} para la particula {target.particle_id}"
            )
        particles.append(
            build_homothetic_particle(
                containers_by_id[container_id],
                target,
                minimum_feature_ratio=(
                    common_minimum_feature_size
                    / (
                        float(target.target_diameter)
                        if target.target_diameter is not None
                        else equivalent_diameter(target.target_measure, dimension)
                    )
                ),
                tolerance=tolerance,
            )
        )
    domain_max = tuple(value + domain_side for value in domain_origin)
    length_tolerance = tolerance * domain_side
    for particle in particles:
        for vertex in particle.vertices:
            if any(
                vertex[axis] < domain_origin[axis] - length_tolerance
                or vertex[axis] > domain_max[axis] + length_tolerance
                for axis in range(dimension)
            ):
                raise ParticleGeometryError(
                    f"La particula {particle.particle_id} sale del dominio fisico"
                )
    validate_non_overlapping_particles(particles, tolerance=tolerance)
    domain_measure = domain_side**dimension
    particle_measure = math.fsum(particle.final_measure for particle in particles)
    matrix_measure = domain_measure - particle_measure
    if matrix_measure <= tolerance * domain_measure:
        raise ParticleGeometryError("La matriz debe tener medida estrictamente positiva")
    return ParticleMatrixGeometry(
        dimension=dimension,
        domain_side=domain_side,
        particles=tuple(particles),
        matrix_measure=matrix_measure,
        origin=domain_origin,
    )


class _GeoBuilder:
    def __init__(self) -> None:
        self.lines: List[str] = []
        self.next_ids: Dict[str, int] = {
            "point": 1,
            "curve": 1,
            "curve_loop": 1,
            "surface": 1,
            "surface_loop": 1,
            "volume": 1,
        }

    def new(self, kind: str) -> int:
        identifier = self.next_ids[kind]
        self.next_ids[kind] += 1
        return identifier

    def add(self, statement: str) -> None:
        self.lines.append(statement)


def _number(value: float) -> str:
    return format(value, ".17g")


def _physical_statement(
    dimension_name: str, name: str, entities: Iterable[int]
) -> str:
    values = ", ".join(str(entity) for entity in entities)
    return f'Physical {dimension_name}("{name}") = {{{values}}};'


def _write_2d_brep(
    builder: _GeoBuilder, geometry: ParticleMatrixGeometry, mesh_size: float
) -> GmshBRepResult:
    ox, oy = geometry.origin
    side = geometry.domain_side
    outer_vertices: Tuple[Point, ...] = (
        (ox, oy),
        (ox + side, oy),
        (ox + side, oy + side),
        (ox, oy + side),
    )
    outer_points: List[int] = []
    for x, y in outer_vertices:
        tag = builder.new("point")
        outer_points.append(tag)
        builder.add(f"Point({tag}) = {{{_number(x)}, {_number(y)}, 0, {_number(mesh_size)}}};")
    outer_lines: List[int] = []
    for index, start in enumerate(outer_points):
        tag = builder.new("curve")
        outer_lines.append(tag)
        builder.add(f"Line({tag}) = {{{start}, {outer_points[(index + 1) % 4]}}};")
    outer_loop = builder.new("curve_loop")
    builder.add(f"Curve Loop({outer_loop}) = {{{', '.join(map(str, outer_lines))}}};")

    hole_loops: List[int] = []
    particle_entities: Dict[int, int] = {}
    interfaces: Dict[int, Tuple[int, ...]] = {}
    classes: Dict[int, List[int]] = {}
    for particle in geometry.particles:
        vertices = _ordered_polygon(particle.vertices, 1.0e-12)
        points: List[int] = []
        for x, y in vertices:
            tag = builder.new("point")
            points.append(tag)
            builder.add(
                f"Point({tag}) = {{{_number(x)}, {_number(y)}, 0, {_number(mesh_size)}}};"
            )
        curves: List[int] = []
        for index, start in enumerate(points):
            tag = builder.new("curve")
            curves.append(tag)
            builder.add(f"Line({tag}) = {{{start}, {points[(index + 1) % len(points)]}}};")
        particle_loop = builder.new("curve_loop")
        builder.add(f"Curve Loop({particle_loop}) = {{{', '.join(map(str, curves))}}};")
        hole_loop = builder.new("curve_loop")
        builder.add(
            f"Curve Loop({hole_loop}) = {{{', '.join(str(-curve) for curve in reversed(curves))}}};"
        )
        hole_loops.append(hole_loop)
        surface = builder.new("surface")
        builder.add(f"Plane Surface({surface}) = {{{particle_loop}}};")
        particle_entities[particle.particle_id] = surface
        interfaces[particle.particle_id] = tuple(curves)
        classes.setdefault(particle.class_id, []).append(surface)
    matrix_surface = builder.new("surface")
    loops = [outer_loop] + hole_loops
    builder.add(f"Plane Surface({matrix_surface}) = {{{', '.join(map(str, loops))}}};")

    physical_groups: Dict[str, Tuple[int, Tuple[int, ...]]] = {
        "MATRIX": (2, (matrix_surface,)),
        "PARTICLE_MATRIX_INTERFACE": (
            1,
            tuple(entity for ids in interfaces.values() for entity in ids),
        ),
        "X0": (1, (outer_lines[3],)),
        "X1": (1, (outer_lines[1],)),
        "Y0": (1, (outer_lines[0],)),
        "Y1": (1, (outer_lines[2],)),
    }
    builder.add(_physical_statement("Surface", "MATRIX", (matrix_surface,)))
    for class_id in sorted(classes):
        name = f"PARTICLE_CLASS_{class_id}"
        entities = tuple(classes[class_id])
        physical_groups[name] = (2, entities)
        builder.add(_physical_statement("Surface", name, entities))
    all_interfaces = physical_groups["PARTICLE_MATRIX_INTERFACE"][1]
    builder.add(_physical_statement("Curve", "PARTICLE_MATRIX_INTERFACE", all_interfaces))
    for name, line in (
        ("X0", outer_lines[3]),
        ("X1", outer_lines[1]),
        ("Y0", outer_lines[0]),
        ("Y1", outer_lines[2]),
    ):
        builder.add(_physical_statement("Curve", name, (line,)))
    return GmshBRepResult(
        path=Path(),
        dimension=2,
        matrix_entity_id=matrix_surface,
        particle_entity_ids=particle_entities,
        interface_entity_ids=interfaces,
        physical_groups=physical_groups,
    )


def _add_polyhedron_shell(
    builder: _GeoBuilder,
    cell: ConvexCell,
    mesh_size: float,
) -> Tuple[int, Tuple[int, ...]]:
    # Neper escribe coordenadas decimales en TESS; tras la homotecia una cara
    # matematicamente plana puede acumular ruido del orden de 1e-12. La
    # geometria ya fue validada con 1e-9 al construirse, por lo que repetir la
    # comprobacion aqui con una tolerancia mas estricta produciria falsos
    # negativos en celdas pequenas y con gran disparidad de tamanos.
    facets = _normalised_polyhedron_facets(cell, 1.0e-9)
    point_tags: List[int] = []
    for x, y, z in cell.vertices:
        tag = builder.new("point")
        point_tags.append(tag)
        builder.add(
            f"Point({tag}) = {{{_number(x)}, {_number(y)}, {_number(z)}, {_number(mesh_size)}}};"
        )
    edges: Dict[Tuple[int, int], Tuple[int, int, int]] = {}
    surfaces: List[int] = []
    for facet in facets:
        oriented_curves: List[int] = []
        for index, start in enumerate(facet):
            end = facet[(index + 1) % len(facet)]
            key = (min(start, end), max(start, end))
            if key not in edges:
                curve = builder.new("curve")
                edges[key] = (curve, start, end)
                builder.add(f"Line({curve}) = {{{point_tags[start]}, {point_tags[end]}}};")
            curve, stored_start, stored_end = edges[key]
            oriented_curves.append(curve if (start, end) == (stored_start, stored_end) else -curve)
        curve_loop = builder.new("curve_loop")
        builder.add(
            f"Curve Loop({curve_loop}) = {{{', '.join(map(str, oriented_curves))}}};"
        )
        surface = builder.new("surface")
        builder.add(f"Plane Surface({surface}) = {{{curve_loop}}};")
        surfaces.append(surface)
    surface_loop = builder.new("surface_loop")
    builder.add(f"Surface Loop({surface_loop}) = {{{', '.join(map(str, surfaces))}}};")
    return surface_loop, tuple(surfaces)


def _cube_cell(origin: Point, side: float) -> ConvexCell:
    x, y, z = origin
    vertices: Tuple[Point, ...] = (
        (x, y, z),
        (x + side, y, z),
        (x + side, y + side, z),
        (x, y + side, z),
        (x, y, z + side),
        (x + side, y, z + side),
        (x + side, y + side, z + side),
        (x, y + side, z + side),
    )
    facets: Tuple[Facet, ...] = (
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 4, 7, 3),
        (1, 2, 6, 5),
        (0, 1, 5, 4),
        (3, 7, 6, 2),
    )
    return ConvexCell(1, vertices, facets)


def _write_3d_brep(
    builder: _GeoBuilder, geometry: ParticleMatrixGeometry, mesh_size: float
) -> GmshBRepResult:
    outer_loop, outer_surfaces = _add_polyhedron_shell(
        builder, _cube_cell(geometry.origin, geometry.domain_side), mesh_size
    )
    cavity_loops: List[int] = []
    particle_entities: Dict[int, int] = {}
    interfaces: Dict[int, Tuple[int, ...]] = {}
    classes: Dict[int, List[int]] = {}
    for particle in geometry.particles:
        particle_loop, surfaces = _add_polyhedron_shell(
            builder, particle.as_cell(), mesh_size
        )
        volume = builder.new("volume")
        builder.add(f"Volume({volume}) = {{{particle_loop}}};")
        cavity_loop = builder.new("surface_loop")
        builder.add(
            f"Surface Loop({cavity_loop}) = {{{', '.join(str(-surface) for surface in surfaces)}}};"
        )
        cavity_loops.append(cavity_loop)
        particle_entities[particle.particle_id] = volume
        interfaces[particle.particle_id] = surfaces
        classes.setdefault(particle.class_id, []).append(volume)
    matrix_volume = builder.new("volume")
    loops = [outer_loop] + cavity_loops
    builder.add(f"Volume({matrix_volume}) = {{{', '.join(map(str, loops))}}};")

    ox, oy, oz = geometry.origin
    maximum = (ox + geometry.domain_side, oy + geometry.domain_side, oz + geometry.domain_side)
    boundary: Dict[str, List[int]] = {name: [] for name in ("X0", "X1", "Y0", "Y1", "Z0", "Z1")}
    cube = _cube_cell(geometry.origin, geometry.domain_side)
    facets = _normalised_polyhedron_facets(cube, 1.0e-12)
    for surface, facet in zip(outer_surfaces, facets):
        vertices = tuple(cube.vertices[index] for index in facet)
        if all(abs(vertex[0] - ox) <= 1.0e-12 for vertex in vertices):
            boundary["X0"].append(surface)
        elif all(abs(vertex[0] - maximum[0]) <= 1.0e-12 for vertex in vertices):
            boundary["X1"].append(surface)
        elif all(abs(vertex[1] - oy) <= 1.0e-12 for vertex in vertices):
            boundary["Y0"].append(surface)
        elif all(abs(vertex[1] - maximum[1]) <= 1.0e-12 for vertex in vertices):
            boundary["Y1"].append(surface)
        elif all(abs(vertex[2] - oz) <= 1.0e-12 for vertex in vertices):
            boundary["Z0"].append(surface)
        elif all(abs(vertex[2] - maximum[2]) <= 1.0e-12 for vertex in vertices):
            boundary["Z1"].append(surface)
    physical_groups: Dict[str, Tuple[int, Tuple[int, ...]]] = {
        "MATRIX": (3, (matrix_volume,)),
        "PARTICLE_MATRIX_INTERFACE": (
            2,
            tuple(entity for ids in interfaces.values() for entity in ids),
        ),
    }
    builder.add(_physical_statement("Volume", "MATRIX", (matrix_volume,)))
    for class_id in sorted(classes):
        name = f"PARTICLE_CLASS_{class_id}"
        entities = tuple(classes[class_id])
        physical_groups[name] = (3, entities)
        builder.add(_physical_statement("Volume", name, entities))
    all_interfaces = physical_groups["PARTICLE_MATRIX_INTERFACE"][1]
    builder.add(_physical_statement("Surface", "PARTICLE_MATRIX_INTERFACE", all_interfaces))
    for name in ("X0", "X1", "Y0", "Y1", "Z0", "Z1"):
        entities = tuple(boundary[name])
        if len(entities) != 1:
            raise ParticleGeometryError(f"No se identifico exactamente una cara {name}")
        physical_groups[name] = (2, entities)
        builder.add(_physical_statement("Surface", name, entities))
    return GmshBRepResult(
        path=Path(),
        dimension=3,
        matrix_entity_id=matrix_volume,
        particle_entity_ids=particle_entities,
        interface_entity_ids=interfaces,
        physical_groups=physical_groups,
    )


def write_gmsh_brep(
    path: Path,
    geometry: ParticleMatrixGeometry,
    *,
    mesh_size: Optional[float] = None,
) -> GmshBRepResult:
    """Escribe una BRep Gmsh Built-in conformante de una matriz con huecos.

    La funcion solo escribe geometria: no inicializa ni importa Gmsh, por lo
    que tambien sirve para ``--mesher none``. ``mesh_size`` usa por defecto el
    menor diametro equivalente dividido por cuatro.
    """

    output = Path(path)
    if output.suffix.lower() != ".geo":
        raise ParticleGeometryError("La geometria Gmsh debe escribirse en un archivo .geo")
    if not geometry.particles:
        raise ParticleGeometryError("No hay particulas para escribir")
    characteristic_length = (
        min(particle.equivalent_diameter for particle in geometry.particles) / 4.0
        if mesh_size is None
        else float(mesh_size)
    )
    if not math.isfinite(characteristic_length) or characteristic_length <= 0.0:
        raise ParticleGeometryError("mesh_size debe ser finito y positivo")
    builder = _GeoBuilder()
    builder.add('// BRep conformante particula--matriz; generado por particle_geometry.py')
    builder.add('SetFactory("Built-in");')
    builder.add("Geometry.AutoCoherence = 0;")
    builder.add(f"Mesh.CharacteristicLengthMin = {_number(characteristic_length)};")
    builder.add(f"Mesh.CharacteristicLengthMax = {_number(characteristic_length)};")
    if geometry.dimension == 2:
        result = _write_2d_brep(builder, geometry, characteristic_length)
    elif geometry.dimension == 3:
        result = _write_3d_brep(builder, geometry, characteristic_length)
    else:
        raise ParticleGeometryError("La dimension debe ser 2 o 3")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(builder.lines) + "\n", encoding="utf-8")
    return GmshBRepResult(
        path=output,
        dimension=result.dimension,
        matrix_entity_id=result.matrix_entity_id,
        particle_entity_ids=result.particle_entity_ids,
        interface_entity_ids=result.interface_entity_ids,
        physical_groups=result.physical_groups,
    )


__all__ = [
    "ConvexCell",
    "CellFeatureMetrics",
    "GmshBRepResult",
    "HomotheticParticle",
    "ParticleGeometryError",
    "ParticleMatrixGeometry",
    "ParticleTarget",
    "TopologyCellLike",
    "build_homothetic_particle",
    "build_particle_matrix_geometry",
    "cell_measure_and_centroid",
    "convex_cell_from_topology",
    "convex_cell_feature_metrics",
    "convex_cells_overlap",
    "equivalent_diameter",
    "homothety_factor",
    "point_in_convex_cell",
    "validate_non_overlapping_particles",
    "write_gmsh_brep",
]
