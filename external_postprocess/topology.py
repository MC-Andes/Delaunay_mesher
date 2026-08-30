"""Topología global determinista para exportar partículas y matriz.

El módulo usa deliberadamente tipado estructural para partículas ubicadas. Una
partícula 2D solo necesita ``particle_id`` y ``vertices`` cíclicos; en 3D también
requiere ``facets`` con índices locales de vértices. No necesita paquetes de
geometría externos.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
import math
from typing import Iterable, Mapping, Sequence


class TopologyError(ValueError):
    """Indica que el contrato topológico no puede representar la geometría."""


@dataclass(frozen=True)
class Material:
    name: str
    E: float
    nu: float


@dataclass(frozen=True)
class Node:
    node_id: int
    coordinates: tuple[float, ...]

    @property
    def id(self) -> int:
        return self.node_id


@dataclass(frozen=True)
class Edge:
    edge_id: int
    nodes: tuple[int, int]
    adjacent_element_ids: tuple[int, ...] = ()
    kind: str = "internal"

    @property
    def id(self) -> int:
        return self.edge_id

    @property
    def node_ids(self) -> tuple[int, int]:
        return self.nodes


@dataclass(frozen=True)
class Face:
    face_id: int
    nodes: tuple[int, ...]
    edges: tuple[int, ...]
    normal: tuple[float, float, float]
    area: float
    adjacent_element_ids: tuple[int, ...] = ()
    kind: str = "internal"
    particle_id: int | None = None

    @property
    def id(self) -> int:
        return self.face_id

    @property
    def node_ids(self) -> tuple[int, ...]:
        return self.nodes

    @property
    def edge_ids(self) -> tuple[int, ...]:
        return self.edges


@dataclass(frozen=True)
class Element:
    element_id: int
    phase: str
    E: float
    nu: float
    node_loops: tuple[tuple[int, ...], ...] = ()
    faces: tuple[int, ...] = ()
    particle_id: int | None = None

    @property
    def id(self) -> int:
        return self.element_id

    @property
    def loops(self) -> tuple[tuple[int, ...], ...]:
        return self.node_loops

    @property
    def face_ids(self) -> tuple[int, ...]:
        return self.faces

    @property
    def nodes(self) -> tuple[int, ...]:
        """Devuelve el único lazo nodal de un elemento 2D simple."""

        if len(self.node_loops) != 1:
            raise TopologyError(
                f"element {self.element_id} has {len(self.node_loops)} loops"
            )
        return self.node_loops[0]


@dataclass(frozen=True)
class Topology:
    dimension: int
    box: tuple[float, ...]
    profile: str
    tolerance: float
    nodes: tuple[Node, ...]
    edges: tuple[Edge, ...]
    faces: tuple[Face, ...]
    elements: tuple[Element, ...]
    materials: tuple[Material, Material]

    @property
    def matrix_material(self) -> Material:
        return self.materials[0]

    @property
    def aggregate_material(self) -> Material:
        return self.materials[1]

    def node(self, node_id: int) -> Node:
        if node_id < 1 or node_id > len(self.nodes):
            raise TopologyError(f"unknown node id {node_id}")
        return self.nodes[node_id - 1]


Topology2D = Topology
Topology3D = Topology


def _finite(value: object, label: str) -> float:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise TopologyError(f"{label} must be a finite number") from exc
    if not math.isfinite(result):
        raise TopologyError(f"{label} must be a finite number")
    return result


def _coerce_box(dimension: int, box: object) -> tuple[float, ...]:
    names = ("Lx", "Ly", "Lz")[:dimension]
    if isinstance(box, Mapping):
        try:
            values = tuple(box[name] for name in names)
        except KeyError as exc:
            raise TopologyError(f"box is missing {exc.args[0]}") from exc
    elif all(hasattr(box, name) for name in names):
        values = tuple(getattr(box, name) for name in names)
    else:
        try:
            values = tuple(box)  # type: ignore[arg-type]
        except TypeError as exc:
            raise TopologyError("box must be a mapping, object, or length sequence") from exc
        if len(values) != dimension:
            raise TopologyError(f"box must contain exactly {dimension} lengths")
    lengths = tuple(_finite(value, f"box.{name}") for name, value in zip(names, values))
    if any(value <= 0.0 for value in lengths):
        raise TopologyError("all box lengths must be strictly positive")
    return lengths


def _material_value(source: object, name: str) -> object:
    if isinstance(source, Mapping):
        return source[name]
    return getattr(source, name)


def coerce_materials(materials: object | None) -> tuple[Material, Material]:
    """Devuelve materiales validados de matriz y agregado.

    ``materials`` puede ser un mapeo o un objeto con miembros ``matrix`` y
    ``aggregate``; cada material también puede ser un mapeo o un objeto.
    """

    if materials is None:
        return (
            Material("matrix", 35000.0, 0.16),
            Material("aggregate", 162000.0, 0.17),
        )
    if isinstance(materials, Sequence) and not isinstance(materials, (str, bytes)):
        sequence = tuple(materials)
        if len(sequence) == 2 and all(isinstance(item, Material) for item in sequence):
            materials = {"matrix": sequence[0], "aggregate": sequence[1]}
    result: list[Material] = []
    for name in ("matrix", "aggregate"):
        try:
            item = _material_value(materials, name)
            E = _finite(_material_value(item, "E"), f"materials.{name}.E")
            nu = _finite(_material_value(item, "nu"), f"materials.{name}.nu")
        except (KeyError, AttributeError) as exc:
            raise TopologyError(f"materials must define {name}.E and {name}.nu") from exc
        if E <= 0.0 or not (-1.0 < nu < 0.5):
            raise TopologyError(
                f"material {name} is inadmissible: require E>0 and -1<nu<0.5"
            )
        result.append(Material(name, E, nu))
    return result[0], result[1]


def _point(value: object, dimension: int, label: str) -> tuple[float, ...]:
    try:
        coordinates = tuple(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise TopologyError(f"{label} must be a coordinate sequence") from exc
    if len(coordinates) != dimension:
        raise TopologyError(f"{label} must have dimension {dimension}")
    return tuple(_finite(item, label) for item in coordinates)


def signed_polygon_area(points: Sequence[Sequence[float]]) -> float:
    """Calcula el área con signo 2D, positiva en sentido antihorario."""

    if len(points) < 3:
        return 0.0
    return 0.5 * sum(
        float(points[index][0]) * float(points[(index + 1) % len(points)][1])
        - float(points[(index + 1) % len(points)][0]) * float(points[index][1])
        for index in range(len(points))
    )


def _cross2(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: Sequence[float], b: Sequence[float], p: Sequence[float], tol: float) -> bool:
    return (
        abs(_cross2(a, b, p)) <= tol
        and min(a[0], b[0]) - tol <= p[0] <= max(a[0], b[0]) + tol
        and min(a[1], b[1]) - tol <= p[1] <= max(a[1], b[1]) + tol
    )


def _segments_intersect(
    a: Sequence[float], b: Sequence[float], c: Sequence[float], d: Sequence[float], tol: float
) -> bool:
    ab_c, ab_d = _cross2(a, b, c), _cross2(a, b, d)
    cd_a, cd_b = _cross2(c, d, a), _cross2(c, d, b)
    if ((ab_c > tol and ab_d < -tol) or (ab_c < -tol and ab_d > tol)) and (
        (cd_a > tol and cd_b < -tol) or (cd_a < -tol and cd_b > tol)
    ):
        return True
    return any(
        (
            abs(value) <= tol and _on_segment(x, y, p, tol)
            for value, x, y, p in (
                (ab_c, a, b, c),
                (ab_d, a, b, d),
                (cd_a, c, d, a),
                (cd_b, c, d, b),
            )
        )
    )


def _validate_simple_polygon(points: Sequence[tuple[float, float]], tol: float, label: str) -> None:
    count = len(points)
    if count < 3:
        raise TopologyError(f"{label} needs at least three vertices")
    if abs(signed_polygon_area(points)) <= tol * tol:
        raise TopologyError(f"{label} has zero or negligible area")
    for index in range(count):
        a, b = points[index], points[(index + 1) % count]
        if math.dist(a, b) <= tol:
            raise TopologyError(f"{label} contains a degenerate edge")
        for other in range(index + 1, count):
            if other in (index, (index + 1) % count) or index in (
                other,
                (other + 1) % count,
            ):
                continue
            c, d = points[other], points[(other + 1) % count]
            if _segments_intersect(a, b, c, d, tol):
                raise TopologyError(f"{label} is self-intersecting")


def _point_in_polygon(point: Sequence[float], polygon: Sequence[Sequence[float]], tol: float) -> bool:
    inside = False
    x, y = point
    for index, a in enumerate(polygon):
        b = polygon[(index + 1) % len(polygon)]
        if _on_segment(a, b, point, tol):
            return True
        if (a[1] > y) != (b[1] > y):
            crossing_x = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if crossing_x > x:
                inside = not inside
    return inside


class _NodeRegistry:
    def __init__(self, dimension: int, tolerance: float):
        self.dimension = dimension
        self.tolerance = tolerance
        self.points: list[tuple[float, ...]] = []
        self.buckets: dict[tuple[int, ...], list[int]] = {}

    def _key(self, point: Sequence[float]) -> tuple[int, ...]:
        return tuple(math.floor(value / self.tolerance) for value in point)

    def add(self, point: Sequence[float]) -> int:
        value = tuple(float(item) for item in point)
        key = self._key(value)
        for delta in product((-1, 0, 1), repeat=self.dimension):
            near_key = tuple(key[axis] + delta[axis] for axis in range(self.dimension))
            for node_id in self.buckets.get(near_key, ()):
                existing = self.points[node_id - 1]
                if max(abs(a - b) for a, b in zip(existing, value)) <= self.tolerance:
                    return node_id
        node_id = len(self.points) + 1
        self.points.append(value)
        self.buckets.setdefault(key, []).append(node_id)
        return node_id

    def freeze(self) -> tuple[Node, ...]:
        return tuple(Node(index + 1, point) for index, point in enumerate(self.points))


class _EdgeRegistry:
    def __init__(self):
        self.keys: list[tuple[int, int]] = []
        self.ids: dict[tuple[int, int], int] = {}

    def add(self, first: int, second: int) -> int:
        if first == second:
            raise TopologyError("an edge cannot reference the same node twice")
        key = (min(first, second), max(first, second))
        edge_id = self.ids.get(key)
        if edge_id is None:
            edge_id = len(self.keys) + 1
            self.ids[key] = edge_id
            self.keys.append(key)
        return edge_id if (first, second) == key else -edge_id


def _rotations(values: tuple[int, ...]) -> Iterable[tuple[int, ...]]:
    for offset in range(len(values)):
        yield values[offset:] + values[:offset]


def _cycle_key(values: Sequence[int]) -> tuple[int, ...]:
    cycle = tuple(values)
    if len(cycle) < 3 or len(set(cycle)) != len(cycle):
        raise TopologyError("a face needs at least three distinct cyclic nodes")
    return min((*_rotations(cycle), *_rotations(tuple(reversed(cycle)))))


def _same_oriented_cycle(first: Sequence[int], second: Sequence[int]) -> bool:
    return tuple(second) in set(_rotations(tuple(first)))


def _newell(points: Sequence[Sequence[float]]) -> tuple[tuple[float, float, float], float]:
    vector = [0.0, 0.0, 0.0]
    for index, point in enumerate(points):
        following = points[(index + 1) % len(points)]
        vector[0] += (point[1] - following[1]) * (point[2] + following[2])
        vector[1] += (point[2] - following[2]) * (point[0] + following[0])
        vector[2] += (point[0] - following[0]) * (point[1] + following[1])
    magnitude = math.sqrt(sum(value * value for value in vector))
    if magnitude == 0.0:
        return (0.0, 0.0, 0.0), 0.0
    return tuple(value / magnitude for value in vector), 0.5 * magnitude  # type: ignore[return-value]


class _FaceRegistry:
    def __init__(self, nodes: _NodeRegistry, edges: _EdgeRegistry, tolerance: float):
        self.node_registry = nodes
        self.edge_registry = edges
        self.tolerance = tolerance
        self.keys: list[tuple[int, ...]] = []
        self.ids: dict[tuple[int, ...], int] = {}
        self.faces: list[Face] = []

    def add(self, cycle: Sequence[int]) -> int:
        values = tuple(cycle)
        key = _cycle_key(values)
        face_id = self.ids.get(key)
        if face_id is not None:
            stored = self.faces[face_id - 1].nodes
            return face_id if _same_oriented_cycle(stored, values) else -face_id
        points = [self.node_registry.points[node_id - 1] for node_id in values]
        normal, area = _newell(points)
        if area <= self.tolerance * self.tolerance:
            raise TopologyError("a face has zero or negligible area")
        anchor = points[0]
        for point in points[1:]:
            distance = abs(sum(normal[axis] * (point[axis] - anchor[axis]) for axis in range(3)))
            if distance > self.tolerance:
                raise TopologyError("a face is not planar within topology tolerance")
        oriented_edges = tuple(
            self.edge_registry.add(values[index], values[(index + 1) % len(values)])
            for index in range(len(values))
        )
        face_id = len(self.faces) + 1
        self.ids[key] = face_id
        self.keys.append(key)
        self.faces.append(Face(face_id, values, oriented_edges, normal, area))
        return face_id


def _normalise_2d_particles(
    particles: Iterable[object], box: tuple[float, float], tol: float
) -> list[tuple[int, tuple[tuple[float, float], ...]]]:
    parsed: list[tuple[int, tuple[tuple[float, float], ...]]] = []
    seen: set[int] = set()
    for ordinal, particle in enumerate(particles, start=1):
        try:
            particle_id = int(getattr(particle, "particle_id"))
            points = tuple(_point(point, 2, f"particle {particle_id} vertex") for point in getattr(particle, "vertices"))
        except AttributeError as exc:
            raise TopologyError("particles need particle_id and vertices attributes") from exc
        if particle_id <= 0 or particle_id in seen:
            raise TopologyError(f"particle_id must be unique and positive; got {particle_id}")
        seen.add(particle_id)
        _validate_simple_polygon(points, tol, f"particle {particle_id}")
        if signed_polygon_area(points) < 0.0:
            points = tuple(reversed(points))
        for point in points:
            if any(point[axis] < -tol or point[axis] > box[axis] + tol for axis in range(2)):
                raise TopologyError(f"particle {particle_id} is outside the box")
        parsed.append((particle_id, points))
    parsed.sort(key=lambda item: item[0])
    for index, (particle_id, polygon) in enumerate(parsed):
        for other_id, other in parsed[index + 1 :]:
            if any(
                _segments_intersect(
                    polygon[a], polygon[(a + 1) % len(polygon)],
                    other[b], other[(b + 1) % len(other)], tol,
                )
                for a in range(len(polygon))
                for b in range(len(other))
            ) or _point_in_polygon(polygon[0], other, tol) or _point_in_polygon(other[0], polygon, tol):
                raise TopologyError(f"particles {particle_id} and {other_id} overlap or touch")
    if sum(abs(signed_polygon_area(item[1])) for item in parsed) >= box[0] * box[1] - tol * tol:
        raise TopologyError("matrix area is not positive")
    return parsed


def _loop_edges(loop: Sequence[int], registry: _EdgeRegistry) -> tuple[int, ...]:
    return tuple(registry.add(loop[index], loop[(index + 1) % len(loop)]) for index in range(len(loop)))


def _classify_edges(edges: _EdgeRegistry, elements: Sequence[Element]) -> tuple[Edge, ...]:
    incidence: dict[int, list[int]] = {index + 1: [] for index in range(len(edges.keys))}
    phases: dict[int, list[str]] = {index + 1: [] for index in range(len(edges.keys))}
    for element in elements:
        for loop in element.node_loops:
            for index in range(len(loop)):
                edge_id = abs(edges.ids[(min(loop[index], loop[(index + 1) % len(loop)]), max(loop[index], loop[(index + 1) % len(loop)]))])
                if element.element_id not in incidence[edge_id]:
                    incidence[edge_id].append(element.element_id)
                    phases[edge_id].append(element.phase)
    result = []
    for index, nodes in enumerate(edges.keys, start=1):
        adjacent = tuple(sorted(incidence[index]))
        phase_set = set(phases[index])
        if len(adjacent) == 1:
            kind = "outer"
        elif phase_set == {"matrix", "aggregate"}:
            kind = "interface"
        else:
            kind = "internal"
        result.append(Edge(index, nodes, adjacent, kind))
    return tuple(result)


def _build_2d_single(
    box: tuple[float, float], particles: list[tuple[int, tuple[tuple[float, float], ...]]],
    materials: tuple[Material, Material], tolerance: float,
) -> Topology:
    nodes = _NodeRegistry(2, tolerance)
    edges = _EdgeRegistry()
    outer_points = ((0.0, 0.0), (box[0], 0.0), (box[0], box[1]), (0.0, box[1]))
    outer = tuple(nodes.add(point) for point in outer_points)
    particle_loops: list[tuple[int, tuple[int, ...]]] = []
    for particle_id, polygon in particles:
        particle_loops.append((particle_id, tuple(nodes.add(point) for point in polygon)))
    _loop_edges(outer, edges)
    for _, loop in particle_loops:
        _loop_edges(loop, edges)
    matrix, aggregate = materials
    holes = tuple(tuple(reversed(loop)) for _, loop in particle_loops)
    elements: list[Element] = [
        Element(1, "matrix", matrix.E, matrix.nu, (outer, *holes))
    ]
    for particle_id, loop in particle_loops:
        elements.append(
            Element(len(elements) + 1, "aggregate", aggregate.E, aggregate.nu, (loop,), particle_id=particle_id)
        )
    return Topology(
        2, box, "single_matrix", tolerance, nodes.freeze(),
        _classify_edges(edges, elements), (), tuple(elements), materials,
    )


def _axis_aligned_rectangle(
    polygon: Sequence[tuple[float, float]], tol: float
) -> tuple[float, float, float, float] | None:
    xs, ys = [p[0] for p in polygon], [p[1] for p in polygon]
    bounds = (min(xs), max(xs), min(ys), max(ys))
    expected = {
        (bounds[0], bounds[2]), (bounds[1], bounds[2]),
        (bounds[1], bounds[3]), (bounds[0], bounds[3]),
    }
    if len(polygon) != 4:
        return None
    if all(any(math.dist(point, corner) <= tol for corner in expected) for point in polygon):
        return bounds
    return None


def _build_2d_partition(
    box: tuple[float, float], particles: list[tuple[int, tuple[tuple[float, float], ...]]],
    materials: tuple[Material, Material], tolerance: float,
) -> Topology:
    rectangles: list[tuple[int, tuple[float, float, float, float]]] = []
    for particle_id, polygon in particles:
        rectangle = _axis_aligned_rectangle(polygon, tolerance)
        if rectangle is None:
            raise TopologyError(
                "conforming_partition without a geometry library is supported only "
                "for axis-aligned rectangular 2-D particles"
            )
        rectangles.append((particle_id, rectangle))
    xs = sorted({0.0, box[0], *(value for _, rect in rectangles for value in rect[:2])})
    ys = sorted({0.0, box[1], *(value for _, rect in rectangles for value in rect[2:])})
    nodes = _NodeRegistry(2, tolerance)
    edges = _EdgeRegistry()
    matrix, aggregate = materials
    elements: list[Element] = []
    # Las celdas de matriz se numeran primero para conservar la inferencia de fase
    # en el formato externo deliberadamente mínimo.
    cells: list[tuple[str, int | None, tuple[tuple[float, float], ...]]] = []
    for ix in range(len(xs) - 1):
        for iy in range(len(ys) - 1):
            x0, x1, y0, y1 = xs[ix], xs[ix + 1], ys[iy], ys[iy + 1]
            center = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
            owner = next(
                (particle_id for particle_id, rect in rectangles if rect[0] < center[0] < rect[1] and rect[2] < center[1] < rect[3]),
                None,
            )
            polygon = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
            cells.append(("aggregate" if owner is not None else "matrix", owner, polygon))
    cells.sort(key=lambda item: (item[0] != "matrix", item[1] or 0, item[2][0]))
    for phase, particle_id, polygon in cells:
        loop = tuple(nodes.add(point) for point in polygon)
        _loop_edges(loop, edges)
        material = matrix if phase == "matrix" else aggregate
        elements.append(Element(len(elements) + 1, phase, material.E, material.nu, (loop,), particle_id=particle_id))
    return Topology(
        2, box, "conforming_partition", tolerance, nodes.freeze(),
        _classify_edges(edges, elements), (), tuple(elements), materials,
    )


def _box_vertices(box: tuple[float, float, float]) -> tuple[tuple[float, float, float], ...]:
    x, y, z = box
    return (
        (0.0, 0.0, 0.0), (x, 0.0, 0.0), (x, y, 0.0), (0.0, y, 0.0),
        (0.0, 0.0, z), (x, 0.0, z), (x, y, z), (0.0, y, z),
    )


    # Ciclos de caras exteriores para el orden devuelto por _box_vertices.
_BOX_FACETS = (
    (0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
    (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
)


def _centroid(points: Sequence[Sequence[float]]) -> tuple[float, float, float]:
    return tuple(sum(point[axis] for point in points) / len(points) for axis in range(3))  # type: ignore[return-value]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _normalise_3d_particles(
    particles: Iterable[object], box: tuple[float, float, float], tol: float
) -> list[tuple[int, tuple[tuple[float, float, float], ...], tuple[tuple[int, ...], ...]]]:
    parsed = []
    volumes: list[float] = []
    seen: set[int] = set()
    for particle in particles:
        try:
            particle_id = int(getattr(particle, "particle_id"))
            vertices = tuple(_point(point, 3, f"particle {particle_id} vertex") for point in getattr(particle, "vertices"))
            facets = tuple(tuple(int(index) for index in facet) for facet in getattr(particle, "facets"))
        except AttributeError as exc:
            raise TopologyError("3-D particles need particle_id, vertices, and facets") from exc
        if particle_id <= 0 or particle_id in seen:
            raise TopologyError(f"particle_id must be unique and positive; got {particle_id}")
        seen.add(particle_id)
        if len(vertices) < 4 or len(facets) < 4:
            raise TopologyError(f"particle {particle_id} is not a polyhedron")
        for point in vertices:
            if any(point[axis] < -tol or point[axis] > box[axis] + tol for axis in range(3)):
                raise TopologyError(f"particle {particle_id} is outside the box")
        center = _centroid(vertices)
        oriented: list[tuple[int, ...]] = []
        incidence: dict[tuple[int, int], list[int]] = {}
        for number, facet in enumerate(facets, start=1):
            if len(facet) < 3 or len(set(facet)) != len(facet) or any(index < 0 or index >= len(vertices) for index in facet):
                raise TopologyError(f"particle {particle_id} facet {number} is invalid")
            points = [vertices[index] for index in facet]
            normal, area = _newell(points)
            if area <= tol * tol:
                raise TopologyError(f"particle {particle_id} facet {number} is degenerate")
            anchor = points[0]
            if any(abs(_dot(normal, tuple(point[axis] - anchor[axis] for axis in range(3)))) > tol for point in points[1:]):
                raise TopologyError(f"particle {particle_id} facet {number} is not planar")
            face_center = _centroid(points)
            cycle = facet if _dot(normal, tuple(face_center[axis] - center[axis] for axis in range(3))) > 0.0 else tuple(reversed(facet))
            oriented.append(tuple(cycle))
            for index, first in enumerate(cycle):
                edge = tuple(sorted((first, cycle[(index + 1) % len(cycle)])))
                direction = 1 if (first, cycle[(index + 1) % len(cycle)]) == edge else -1
                incidence.setdefault(edge, []).append(direction)
        if any(len(directions) != 2 or sum(directions) != 0 for directions in incidence.values()):
            raise TopologyError(f"particle {particle_id} does not form a closed 2-manifold")
        signed_volume = 0.0
        for facet in oriented:
            points = [vertices[index] for index in facet]
            for index in range(1, len(points) - 1):
                a, b, c = points[0], points[index], points[index + 1]
                cross = (
                    b[1] * c[2] - b[2] * c[1],
                    b[2] * c[0] - b[0] * c[2],
                    b[0] * c[1] - b[1] * c[0],
                )
                signed_volume += _dot(a, cross) / 6.0
        if signed_volume <= tol**3:
            raise TopologyError(f"particle {particle_id} has non-positive signed volume")
        parsed.append((particle_id, vertices, tuple(oriented)))
        volumes.append(signed_volume)
    parsed.sort(key=lambda item: item[0])
    if math.prod(box) - sum(volumes) <= tol**3:
        raise TopologyError("matrix volume is not positive")
    # La colocación suele realizar esta prueba. Repetir aquí el SAT convexo exacto
    # impide topologías solapadas de llamadores malformados y, a diferencia de una
    # prueba AABB, no rechaza partículas densas o rotadas que sí son válidas.
    if len(parsed) > 1:
        from .placement import sat_overlap

        records = []
        for item in parsed:
            minimum = tuple(min(point[axis] for point in item[1]) for axis in range(3))
            maximum = tuple(max(point[axis] for point in item[1]) for axis in range(3))
            records.append((item, minimum, maximum))
        records.sort(key=lambda record: (record[1][0], record[0][0]))
        active = []
        for second, second_minimum, second_maximum in records:
            active = [
                record
                for record in active
                if record[2][0] >= second_minimum[0] - tol
            ]
            for first, first_minimum, first_maximum in active:
                if not all(
                    first_maximum[axis] + tol >= second_minimum[axis]
                    and second_maximum[axis] + tol >= first_minimum[axis]
                    for axis in range(3)
                ):
                    continue
                if sat_overlap(
                    first[1], second[1], first[2], second[2],
                    tolerance=tol, touching_is_overlap=False,
                ):
                    raise TopologyError(f"particles {first[0]} and {second[0]} overlap")
            active.append((second, second_minimum, second_maximum))
    return parsed


def _classify_faces(faces: Sequence[Face], elements: Sequence[Element]) -> tuple[Face, ...]:
    incidence: dict[int, list[int]] = {face.face_id: [] for face in faces}
    phases: dict[int, list[str]] = {face.face_id: [] for face in faces}
    particle_ids: dict[int, list[int]] = {face.face_id: [] for face in faces}
    for element in elements:
        for reference in element.faces:
            face_id = abs(reference)
            incidence[face_id].append(element.element_id)
            phases[face_id].append(element.phase)
            if element.particle_id is not None:
                particle_ids[face_id].append(element.particle_id)
    result = []
    for face in faces:
        adjacent = tuple(sorted(set(incidence[face.face_id])))
        phase_set = set(phases[face.face_id])
        if len(adjacent) == 1:
            kind = "outer"
        elif phase_set == {"matrix", "aggregate"}:
            kind = "interface"
        else:
            kind = "internal"
        owners = set(particle_ids[face.face_id])
        result.append(
            replace(
                face,
                adjacent_element_ids=adjacent,
                kind=kind,
                particle_id=next(iter(owners)) if len(owners) == 1 else None,
            )
        )
    return tuple(result)


def _build_3d_single(
    box: tuple[float, float, float],
    particles: list[tuple[int, tuple[tuple[float, float, float], ...], tuple[tuple[int, ...], ...]]],
    materials: tuple[Material, Material], tolerance: float,
) -> Topology:
    nodes = _NodeRegistry(3, tolerance)
    edges = _EdgeRegistry()
    faces = _FaceRegistry(nodes, edges, tolerance)
    domain_nodes = tuple(nodes.add(point) for point in _box_vertices(box))
    outer_faces = tuple(faces.add(tuple(domain_nodes[index] for index in facet)) for facet in _BOX_FACETS)
    particle_faces: list[tuple[int, tuple[int, ...]]] = []
    for particle_id, vertices, facets in particles:
        local_nodes = tuple(nodes.add(point) for point in vertices)
        refs = tuple(faces.add(tuple(local_nodes[index] for index in facet)) for facet in facets)
        particle_faces.append((particle_id, refs))
    matrix, aggregate = materials
    matrix_faces = outer_faces + tuple(-reference for _, refs in particle_faces for reference in refs)
    elements: list[Element] = [Element(1, "matrix", matrix.E, matrix.nu, faces=matrix_faces)]
    for particle_id, refs in particle_faces:
        elements.append(Element(len(elements) + 1, "aggregate", aggregate.E, aggregate.nu, faces=refs, particle_id=particle_id))
    frozen_faces = _classify_faces(faces.faces, elements)
    frozen_edges = tuple(Edge(index + 1, key) for index, key in enumerate(edges.keys))
    return Topology(3, box, "single_matrix", tolerance, nodes.freeze(), frozen_edges, frozen_faces, tuple(elements), materials)


def _axis_aligned_box(
    vertices: Sequence[tuple[float, float, float]], tol: float
) -> tuple[float, float, float, float, float, float] | None:
    bounds = tuple((min(p[a] for p in vertices), max(p[a] for p in vertices)) for a in range(3))
    expected = tuple(product(*((bounds[a][0], bounds[a][1]) for a in range(3))))
    if len(vertices) != 8 or not all(any(math.dist(point, corner) <= tol for corner in expected) for point in vertices):
        return None
    return (bounds[0][0], bounds[0][1], bounds[1][0], bounds[1][1], bounds[2][0], bounds[2][1])


def _cuboid_points(bounds: tuple[float, float, float, float, float, float]) -> tuple[tuple[float, float, float], ...]:
    x0, x1, y0, y1, z0, z1 = bounds
    return (
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    )


def _build_3d_partition(
    box: tuple[float, float, float],
    particles: list[tuple[int, tuple[tuple[float, float, float], ...], tuple[tuple[int, ...], ...]]],
    materials: tuple[Material, Material], tolerance: float,
) -> Topology:
    boxes: list[tuple[int, tuple[float, float, float, float, float, float]]] = []
    for particle_id, vertices, _ in particles:
        bounds = _axis_aligned_box(vertices, tolerance)
        if bounds is None:
            raise TopologyError(
                "conforming_partition without a geometry library is supported only "
                "for axis-aligned box particles in 3-D"
            )
        boxes.append((particle_id, bounds))
    xs = sorted({0.0, box[0], *(v for _, b in boxes for v in b[:2])})
    ys = sorted({0.0, box[1], *(v for _, b in boxes for v in b[2:4])})
    zs = sorted({0.0, box[2], *(v for _, b in boxes for v in b[4:])})
    cells: list[tuple[str, int | None, tuple[float, float, float, float, float, float]]] = []
    for ix in range(len(xs) - 1):
        for iy in range(len(ys) - 1):
            for iz in range(len(zs) - 1):
                bounds = (xs[ix], xs[ix + 1], ys[iy], ys[iy + 1], zs[iz], zs[iz + 1])
                center = tuple((bounds[2 * a] + bounds[2 * a + 1]) / 2.0 for a in range(3))
                owner = next(
                    (pid for pid, b in boxes if b[0] < center[0] < b[1] and b[2] < center[1] < b[3] and b[4] < center[2] < b[5]),
                    None,
                )
                cells.append(("aggregate" if owner is not None else "matrix", owner, bounds))
    cells.sort(key=lambda item: (item[0] != "matrix", item[1] or 0, item[2]))
    nodes = _NodeRegistry(3, tolerance)
    edges = _EdgeRegistry()
    faces = _FaceRegistry(nodes, edges, tolerance)
    matrix, aggregate = materials
    elements: list[Element] = []
    for phase, particle_id, bounds in cells:
        local = tuple(nodes.add(point) for point in _cuboid_points(bounds))
        refs = tuple(faces.add(tuple(local[index] for index in facet)) for facet in _BOX_FACETS)
        material = matrix if phase == "matrix" else aggregate
        elements.append(Element(len(elements) + 1, phase, material.E, material.nu, faces=refs, particle_id=particle_id))
    frozen_faces = _classify_faces(faces.faces, elements)
    frozen_edges = tuple(Edge(index + 1, key) for index, key in enumerate(edges.keys))
    return Topology(3, box, "conforming_partition", tolerance, nodes.freeze(), frozen_edges, frozen_faces, tuple(elements), materials)


def build_topology(
    dimension: int,
    box: object,
    particles: Iterable[object] = (),
    materials: object | None = None,
    matrix_profile: str = "single_matrix",
    tolerance: float | None = None,
) -> Topology:
    """Construye una topología determinista y deduplicada globalmente.

    ``single_matrix`` admite polígonos simples y poliedros cerrados arbitrarios.
    ``conforming_partition`` es exacto, sin dependencias, para rectángulos 2D y
    cajas 3D alineados con los ejes; las formas no admitidas fallan explícitamente
    en lugar de cambiar silenciosamente de perfil.
    """

    if dimension not in (2, 3):
        raise TopologyError("dimension must be 2 or 3")
    lengths = _coerce_box(dimension, box)
    profile = str(getattr(matrix_profile, "value", matrix_profile))
    if profile not in ("single_matrix", "conforming_partition"):
        raise TopologyError("matrix_profile must be 'single_matrix' or 'conforming_partition'")
    diagonal = math.sqrt(sum(value * value for value in lengths))
    absolute_tolerance = diagonal * 1.0e-10 if tolerance is None else _finite(tolerance, "tolerance")
    if absolute_tolerance <= 0.0 or absolute_tolerance >= min(lengths) / 10.0:
        raise TopologyError("tolerance must be positive and small relative to the box")
    material_pair = coerce_materials(materials)
    particle_tuple = tuple(particles)
    if dimension == 2:
        parsed = _normalise_2d_particles(particle_tuple, lengths, absolute_tolerance)  # type: ignore[arg-type]
        if profile == "single_matrix":
            return _build_2d_single(lengths, parsed, material_pair, absolute_tolerance)  # type: ignore[arg-type]
        return _build_2d_partition(lengths, parsed, material_pair, absolute_tolerance)  # type: ignore[arg-type]
    parsed_3d = _normalise_3d_particles(particle_tuple, lengths, absolute_tolerance)  # type: ignore[arg-type]
    if profile == "single_matrix":
        return _build_3d_single(lengths, parsed_3d, material_pair, absolute_tolerance)  # type: ignore[arg-type]
    return _build_3d_partition(lengths, parsed_3d, material_pair, absolute_tolerance)  # type: ignore[arg-type]


def build_topology_2d(
    box: object, particles: Iterable[object] = (), materials: object | None = None,
    matrix_profile: str = "single_matrix", tolerance: float | None = None,
) -> Topology:
    return build_topology(2, box, particles, materials, matrix_profile, tolerance)


def build_topology_3d(
    box: object, particles: Iterable[object] = (), materials: object | None = None,
    matrix_profile: str = "single_matrix", tolerance: float | None = None,
) -> Topology:
    return build_topology(3, box, particles, materials, matrix_profile, tolerance)


__all__ = [
    "Edge", "Element", "Face", "Material", "Node", "Topology", "Topology2D",
    "Topology3D", "TopologyError", "build_topology", "build_topology_2d",
    "build_topology_3d", "coerce_materials", "signed_polygon_area",
]
