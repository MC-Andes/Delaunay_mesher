"""Lectores estrictos y equivalencia topológica para archivos de texto exportados."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import Iterable, Sequence

from .boundary_conditions import BoundaryConditionSet, NodeBoundaryCondition
from .topology import (
    Edge,
    Element,
    Face,
    Material,
    Node,
    Topology,
    TopologyError,
    _EdgeRegistry,
    _classify_edges,
    _classify_faces,
    _cycle_key,
    _newell,
    _validate_simple_polygon,
    coerce_materials,
    signed_polygon_area,
)


class RoundtripError(ValueError):
    """Indica archivos malformados o una reconstrucción no equivalente."""


@dataclass(frozen=True)
class RoundtripReport:
    valid: bool
    dimension: int
    node_count: int
    edge_count: int
    face_count: int
    element_count: int
    max_coordinate_error: float
    max_boundary_value_error: float = 0.0


@dataclass(frozen=True)
class RoundtripResult:
    topology: Topology
    boundary_conditions: BoundaryConditionSet
    report: RoundtripReport | None = None

    @property
    def nodes(self) -> tuple[Node, ...]:
        return self.topology.nodes

    @property
    def edges(self) -> tuple[Edge, ...]:
        return self.topology.edges

    @property
    def faces(self) -> tuple[Face, ...]:
        return self.topology.faces

    @property
    def elements(self) -> tuple[Element, ...]:
        return self.topology.elements


def _rows(path: Path) -> list[list[str]]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RoundtripError(f"cannot read {path}: {exc}") from exc
    if not text:
        raise RoundtripError(f"{path.name} is empty")
    result: list[list[str]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line:
            raise RoundtripError(f"{path.name}:{line_number}: blank rows are forbidden")
        values = line.split(",")
        if any(value == "" for value in values):
            raise RoundtripError(f"{path.name}:{line_number}: empty fields are forbidden")
        result.append(values)
    return result


def _integer(value: str, path: Path, row: int, field: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise RoundtripError(f"{path.name}:{row}: {field} must be an integer") from exc
    return result


def _real(value: str, path: Path, row: int, field: str) -> float:
    try:
        result = float(value)
    except ValueError as exc:
        raise RoundtripError(f"{path.name}:{row}: {field} must be numeric") from exc
    if not math.isfinite(result):
        raise RoundtripError(f"{path.name}:{row}: {field} must be finite")
    return result


def _paths(source: Path | str, dimension: int) -> tuple[Path, ...]:
    directory = Path(source)
    if not directory.is_dir():
        raise RoundtripError(f"round-trip source must be an output directory: {directory}")
    base = (directory / "Input_nodos.txt", directory / "input_elements.txt")
    return base if dimension == 2 else (*base, directory / "Input_caras.txt", directory / "Input_aristas.txt")


def _infer_materials(
    signatures: Sequence[tuple[float, float]], materials: object | None
) -> tuple[tuple[Material, Material], list[str]]:
    if not signatures:
        raise RoundtripError("at least one element is required")
    if materials is not None:
        pair = coerce_materials(materials)
    else:
        matrix_signature = signatures[0]
        different = next((item for item in signatures if item != matrix_signature), None)
        if different is None:
            defaults = coerce_materials(None)
            aggregate_signature = (
                (defaults[1].E, defaults[1].nu)
                if matrix_signature == (defaults[0].E, defaults[0].nu)
                else matrix_signature
            )
        else:
            aggregate_signature = different
        pair = (
            Material("matrix", matrix_signature[0], matrix_signature[1]),
            Material("aggregate", aggregate_signature[0], aggregate_signature[1]),
        )
        pair = coerce_materials({
            "matrix": {"E": pair[0].E, "nu": pair[0].nu},
            "aggregate": {"E": pair[1].E, "nu": pair[1].nu},
        })
    expected = {"matrix": (pair[0].E, pair[0].nu), "aggregate": (pair[1].E, pair[1].nu)}
    phases: list[str] = []
    for signature in signatures:
        matches = [phase for phase, target in expected.items() if signature == target]
        if not matches:
            raise RoundtripError(
                f"element material E={signature[0]}, nu={signature[1]} does not match configured materials"
            )
        if len(matches) > 1:
    # El formato no puede codificar la fase si ambos materiales son idénticos.
    # Conserva la convención: la primera firma es la matriz mientras no aparezca
    # una firma de agregado diferente.
            phases.append("matrix")
        else:
            phases.append(matches[0])
    if phases[0] != "matrix":
        raise RoundtripError("the first exported element must be matrix")
    return pair, phases


def _parse_nodes_2d(path: Path) -> tuple[tuple[Node, ...], BoundaryConditionSet]:
    nodes, conditions = [], []
    for row_number, row in enumerate(_rows(path), start=1):
        if len(row) != 8:
            raise RoundtripError(f"{path.name}:{row_number}: expected exactly 8 columns")
        dof_x, dof_y = _integer(row[0], path, row_number, "dof_x"), _integer(row[1], path, row_number, "dof_y")
        if (dof_x, dof_y) != (2 * row_number - 1, 2 * row_number):
            raise RoundtripError(f"{path.name}:{row_number}: invalid global DOF IDs")
        coordinates = (_real(row[2], path, row_number, "x"), _real(row[3], path, row_number, "y"))
        values = (_real(row[4], path, row_number, "value_x"), _real(row[6], path, row_number, "value_y"))
        types = (_integer(row[5], path, row_number, "type_x"), _integer(row[7], path, row_number, "type_y"))
        if any(value not in (1, 2) for value in types):
            raise RoundtripError(f"{path.name}:{row_number}: condition types must be 1 or 2")
        nodes.append(Node(row_number, coordinates))
        conditions.append(NodeBoundaryCondition(row_number, values, types))
    return tuple(nodes), BoundaryConditionSet(2, tuple(conditions))


def _parse_nodes_3d(path: Path) -> tuple[tuple[Node, ...], BoundaryConditionSet]:
    nodes, conditions = [], []
    for row_number, row in enumerate(_rows(path), start=1):
        if len(row) != 12:
            raise RoundtripError(f"{path.name}:{row_number}: expected exactly 12 columns")
        dofs = tuple(_integer(row[index], path, row_number, f"dof_{index}") for index in range(3))
        if dofs != (3 * row_number - 2, 3 * row_number - 1, 3 * row_number):
            raise RoundtripError(f"{path.name}:{row_number}: invalid global DOF IDs")
        coordinates = tuple(_real(row[3 + index], path, row_number, "xyz"[index]) for index in range(3))
        values = tuple(_real(row[6 + 2 * index], path, row_number, f"value_{'xyz'[index]}") for index in range(3))
        types = tuple(_integer(row[7 + 2 * index], path, row_number, f"type_{'xyz'[index]}") for index in range(3))
        if any(value not in (1, 2) for value in types):
            raise RoundtripError(f"{path.name}:{row_number}: condition types must be 1 or 2")
        nodes.append(Node(row_number, coordinates))
        conditions.append(NodeBoundaryCondition(row_number, values, types))
    return tuple(nodes), BoundaryConditionSet(3, tuple(conditions))


def _box_and_tolerance(nodes: Sequence[Node], dimension: int) -> tuple[tuple[float, ...], float]:
    if not nodes:
        raise RoundtripError("node file is empty")
    minimums = tuple(min(node.coordinates[axis] for node in nodes) for axis in range(dimension))
    maximums = tuple(max(node.coordinates[axis] for node in nodes) for axis in range(dimension))
    diagonal = math.sqrt(sum(value * value for value in maximums))
    tolerance = max(diagonal * 1.0e-10, 1.0e-15)
    if any(abs(value) > tolerance for value in minimums) or any(value <= tolerance for value in maximums):
        raise RoundtripError("exported domain must have origin zero and positive extents")
    return maximums, tolerance


def read_2d(source: Path | str, materials: object | None = None) -> RoundtripResult:
    """Lee y valida un directorio de exportación 2D."""

    node_path, element_path = _paths(source, 2)
    nodes, conditions = _parse_nodes_2d(node_path)
    box, tolerance = _box_and_tolerance(nodes, 2)
    raw_elements: list[tuple[int, tuple[float, float], tuple[tuple[int, ...], ...]]] = []
    signatures: list[tuple[float, float]] = []
    known_nodes = set(range(1, len(nodes) + 1))
    for row_number, row in enumerate(_rows(element_path), start=1):
        if len(row) < 6:
            raise RoundtripError(f"{element_path.name}:{row_number}: expected at least 6 columns")
        element_id = _integer(row[0], element_path, row_number, "element_id")
        if element_id != row_number:
            raise RoundtripError(f"{element_path.name}:{row_number}: element IDs must be consecutive")
        signature = (
            _real(row[1], element_path, row_number, "E"),
            _real(row[2], element_path, row_number, "nu"),
        )
        loop_values: list[list[int]] = [[]]
        for value in row[3:]:
            node_id = _integer(value, element_path, row_number, "node reference")
            if node_id == 0:
                if not loop_values[-1]:
                    raise RoundtripError(f"{element_path.name}:{row_number}: empty node loop")
                loop_values.append([])
            else:
                loop_values[-1].append(node_id)
        if not loop_values[-1]:
            raise RoundtripError(f"{element_path.name}:{row_number}: trailing loop separator")
        loops = tuple(tuple(loop) for loop in loop_values)
        for loop_index, loop in enumerate(loops):
            if len(loop) < 3 or len(set(loop)) != len(loop) or not set(loop) <= known_nodes:
                raise RoundtripError(f"{element_path.name}:{row_number}: invalid node references")
            area = signed_polygon_area([nodes[node_id - 1].coordinates for node_id in loop])
            try:
                _validate_simple_polygon(
                    tuple(nodes[node_id - 1].coordinates for node_id in loop),
                    tolerance,
                    f"element {element_id} loop {loop_index + 1}",
                )
            except TopologyError as exc:
                raise RoundtripError(f"{element_path.name}:{row_number}: {exc}") from exc
            if (loop_index == 0 and area <= tolerance * tolerance) or (
                loop_index > 0 and area >= -tolerance * tolerance
            ):
                raise RoundtripError(f"{element_path.name}:{row_number}: invalid loop orientation or area")
        signatures.append(signature)
        raw_elements.append((element_id, signature, loops))
    pair, phases = _infer_materials(signatures, materials)
    elements = tuple(
        Element(element_id, phase, signature[0], signature[1], loops)
        for (element_id, signature, loops), phase in zip(raw_elements, phases)
    )
    element_areas = [
        sum(signed_polygon_area([nodes[node_id - 1].coordinates for node_id in loop]) for loop in element.node_loops)
        for element in elements
    ]
    if any(area <= tolerance * tolerance for area in element_areas):
        raise RoundtripError("an element has non-positive reconstructed area")
    if not math.isclose(sum(element_areas), math.prod(box), rel_tol=0.0, abs_tol=max(tolerance * max(box), tolerance**2)):
        raise RoundtripError("element areas do not reconstruct the domain area")
    edge_registry = _EdgeRegistry()
    if len(elements[0].node_loops) > 1:
    # El archivo 2D no contiene tabla de aristas. Reconstruye el orden determinista:
    # primero el contorno del dominio y luego las interfaces según los elementos
    # de agregado. Los huecos de la matriz son las mismas aristas invertidas.
        ordered_loops = [elements[0].node_loops[0]]
        ordered_loops.extend(
            loop for element in elements if element.phase == "aggregate" for loop in element.node_loops
        )
        ordered_loops.extend(elements[0].node_loops[1:])
    else:
        ordered_loops = [loop for element in elements for loop in element.node_loops]
    for loop in ordered_loops:
        for index, first in enumerate(loop):
            edge_registry.add(first, loop[(index + 1) % len(loop)])
    edges = _classify_edges(edge_registry, elements)
    profile = "single_matrix" if len(elements[0].node_loops) > 1 else "conforming_partition" if sum(e.phase == "matrix" for e in elements) > 1 else "single_matrix"
    topology = Topology(2, box, profile, tolerance, nodes, edges, (), elements, pair)
    return RoundtripResult(topology, conditions)


def _parse_edges(path: Path, node_count: int) -> tuple[Edge, ...]:
    edges = []
    seen: set[tuple[int, int]] = set()
    for row_number, row in enumerate(_rows(path), start=1):
        if len(row) != 3:
            raise RoundtripError(f"{path.name}:{row_number}: expected exactly 3 columns")
        edge_id = _integer(row[0], path, row_number, "edge_id")
        first = _integer(row[1], path, row_number, "node_1")
        second = _integer(row[2], path, row_number, "node_2")
        if edge_id != row_number:
            raise RoundtripError(f"{path.name}:{row_number}: edge IDs must be consecutive")
        if first < 1 or second > node_count or first >= second:
            raise RoundtripError(f"{path.name}:{row_number}: edge nodes must be existing canonical IDs")
        if (first, second) in seen:
            raise RoundtripError(f"{path.name}:{row_number}: duplicate global edge")
        seen.add((first, second))
        edges.append(Edge(edge_id, (first, second)))
    return tuple(edges)


def _parse_faces(path: Path, nodes: Sequence[Node], edges: Sequence[Edge], tolerance: float) -> tuple[Face, ...]:
    faces = []
    seen: set[tuple[int, ...]] = set()
    for row_number, row in enumerate(_rows(path), start=1):
        if len(row) < 4:
            raise RoundtripError(f"{path.name}:{row_number}: expected face_id and at least 3 edges")
        face_id = _integer(row[0], path, row_number, "face_id")
        if face_id != row_number:
            raise RoundtripError(f"{path.name}:{row_number}: face IDs must be consecutive")
        references = tuple(_integer(value, path, row_number, "edge reference") for value in row[1:])
        if any(reference == 0 or abs(reference) > len(edges) for reference in references):
            raise RoundtripError(f"{path.name}:{row_number}: unknown edge reference")
        directed = []
        for reference in references:
            edge_nodes = edges[abs(reference) - 1].nodes
            directed.append(edge_nodes if reference > 0 else tuple(reversed(edge_nodes)))
        if any(directed[index][1] != directed[(index + 1) % len(directed)][0] for index in range(len(directed))):
            raise RoundtripError(f"{path.name}:{row_number}: oriented edges do not form a closed cycle")
        cycle = tuple(item[0] for item in directed)
        if len(set(cycle)) != len(cycle):
            raise RoundtripError(f"{path.name}:{row_number}: repeated nodes in face")
        key = _cycle_key(cycle)
        if key in seen:
            raise RoundtripError(f"{path.name}:{row_number}: duplicate global face")
        seen.add(key)
        points = [nodes[node_id - 1].coordinates for node_id in cycle]
        normal, area = _newell(points)
        if area <= tolerance * tolerance:
            raise RoundtripError(f"{path.name}:{row_number}: degenerate face")
        anchor = points[0]
        if any(abs(sum(normal[axis] * (point[axis] - anchor[axis]) for axis in range(3))) > tolerance for point in points[1:]):
            raise RoundtripError(f"{path.name}:{row_number}: non-planar face")
        dominant = max(range(3), key=lambda axis: abs(normal[axis]))
        projected = tuple(
            tuple(point[axis] for axis in range(3) if axis != dominant)
            for point in points
        )
        try:
            _validate_simple_polygon(projected, tolerance, f"face {face_id}")
        except TopologyError as exc:
            raise RoundtripError(f"{path.name}:{row_number}: {exc}") from exc
        faces.append(Face(face_id, cycle, references, normal, area))
    return tuple(faces)


def _element_volume(element: Element, faces: Sequence[Face], nodes: Sequence[Node]) -> float:
    volume = 0.0
    for face_reference in element.faces:
        cycle = faces[abs(face_reference) - 1].nodes
        if face_reference < 0:
            cycle = tuple(reversed(cycle))
        points = [nodes[node_id - 1].coordinates for node_id in cycle]
        anchor = points[0]
        for index in range(1, len(points) - 1):
            a, b, c = anchor, points[index], points[index + 1]
            cross = (
                b[1] * c[2] - b[2] * c[1],
                b[2] * c[0] - b[0] * c[2],
                b[0] * c[1] - b[1] * c[0],
            )
            volume += sum(a[axis] * cross[axis] for axis in range(3)) / 6.0
    return volume


def read_3d(source: Path | str, materials: object | None = None) -> RoundtripResult:
    """Lee y valida un directorio de exportación 3D."""

    node_path, element_path, face_path, edge_path = _paths(source, 3)
    nodes, conditions = _parse_nodes_3d(node_path)
    box, tolerance = _box_and_tolerance(nodes, 3)
    edges = _parse_edges(edge_path, len(nodes))
    faces = _parse_faces(face_path, nodes, edges, tolerance)
    raw_elements: list[tuple[int, tuple[float, float], tuple[int, ...]]] = []
    signatures: list[tuple[float, float]] = []
    for row_number, row in enumerate(_rows(element_path), start=1):
        if len(row) < 7:
            raise RoundtripError(f"{element_path.name}:{row_number}: expected element_id, material, and at least 4 faces")
        element_id = _integer(row[0], element_path, row_number, "element_id")
        if element_id != row_number:
            raise RoundtripError(f"{element_path.name}:{row_number}: element IDs must be consecutive")
        signature = (
            _real(row[1], element_path, row_number, "E"),
            _real(row[2], element_path, row_number, "nu"),
        )
        references = tuple(_integer(value, element_path, row_number, "face reference") for value in row[3:])
        if any(reference == 0 or abs(reference) > len(faces) for reference in references):
            raise RoundtripError(f"{element_path.name}:{row_number}: unknown face reference")
        # Cada elemento cerrado, incluso con varias envolventes, tiene dos
        # incidencias cara-arista de sentido opuesto por cada arista de contorno.
        edge_balance: dict[int, list[int]] = {}
        for face_reference in references:
            face = faces[abs(face_reference) - 1]
            for edge_reference in face.edges:
                oriented = edge_reference if face_reference > 0 else -edge_reference
                item = edge_balance.setdefault(abs(oriented), [0, 0])
                item[0] += 1
                item[1] += 1 if oriented > 0 else -1
        if any(count != 2 or balance != 0 for count, balance in edge_balance.values()):
            raise RoundtripError(f"{element_path.name}:{row_number}: faces do not form closed oriented shells")
        signatures.append(signature)
        raw_elements.append((element_id, signature, references))
    pair, phases = _infer_materials(signatures, materials)
    elements = tuple(
        Element(element_id, phase, signature[0], signature[1], faces=references)
        for (element_id, signature, references), phase in zip(raw_elements, phases)
    )
    volumes = []
    for element in elements:
        volume = _element_volume(element, faces, nodes)
        if volume <= tolerance**3:
            raise RoundtripError(f"element {element.element_id} has non-positive signed volume {volume}")
        volumes.append(volume)
    if not math.isclose(
        sum(volumes), math.prod(box), rel_tol=0.0,
        abs_tol=max(tolerance * max(box) * max(box), tolerance**3),
    ):
        raise RoundtripError("element volumes do not reconstruct the domain volume")
    faces = _classify_faces(faces, elements)
    profile = "conforming_partition" if sum(element.phase == "matrix" for element in elements) > 1 else "single_matrix"
    topology = Topology(3, box, profile, tolerance, nodes, edges, faces, elements, pair)
    return RoundtripResult(topology, conditions)


def _close(first: float, second: float, tolerance: float) -> bool:
    return math.isclose(first, second, rel_tol=0.0, abs_tol=tolerance)


def validate_roundtrip(
    original: Topology,
    reconstructed: Topology | RoundtripResult,
    tolerance: float | None = None,
    *,
    boundary_conditions: BoundaryConditionSet | None = None,
) -> RoundtripReport:
    """Comprueba conectividad exacta y equivalencia de coordenadas con tolerancia."""

    loaded = reconstructed.topology if isinstance(reconstructed, RoundtripResult) else reconstructed
    tol = max(original.tolerance, loaded.tolerance) if tolerance is None else float(tolerance)
    if not math.isfinite(tol) or tol < 0.0:
        raise RoundtripError("round-trip tolerance must be finite and non-negative")
    if original.dimension != loaded.dimension:
        raise RoundtripError("round-trip dimension changed")
    if tuple(len(items) for items in (original.nodes, original.edges, original.faces, original.elements)) != tuple(
        len(items) for items in (loaded.nodes, loaded.edges, loaded.faces, loaded.elements)
    ):
        raise RoundtripError("round-trip entity counts changed")
    maximum = 0.0
    for first, second in zip(original.nodes, loaded.nodes):
        if first.node_id != second.node_id:
            raise RoundtripError("round-trip node IDs changed")
        for a, b in zip(first.coordinates, second.coordinates):
            maximum = max(maximum, abs(a - b))
            if not _close(a, b, tol):
                raise RoundtripError("round-trip node coordinates changed")
    for first, second in zip(original.edges, loaded.edges):
        if first.edge_id != second.edge_id or first.nodes != second.nodes:
            raise RoundtripError("round-trip edge topology changed")
    for first, second in zip(original.faces, loaded.faces):
        if first.face_id != second.face_id or first.nodes != second.nodes or first.edges != second.edges:
            raise RoundtripError("round-trip face topology or orientation changed")
    for first, second in zip(original.elements, loaded.elements):
        if (
            first.element_id != second.element_id
            or first.phase != second.phase
            or first.node_loops != second.node_loops
            or first.faces != second.faces
            or not _close(first.E, second.E, tol)
            or not _close(first.nu, second.nu, tol)
        ):
            raise RoundtripError("round-trip element connectivity or material changed")
    maximum_boundary_error = 0.0
    if boundary_conditions is not None:
        if not isinstance(reconstructed, RoundtripResult):
            raise RoundtripError(
                "boundary-condition comparison requires a RoundtripResult"
            )
        loaded_conditions = reconstructed.boundary_conditions
        if (
            boundary_conditions.dimension != loaded_conditions.dimension
            or len(boundary_conditions.nodes) != len(loaded_conditions.nodes)
        ):
            raise RoundtripError("round-trip boundary-condition counts changed")
        for expected, actual in zip(
            boundary_conditions.nodes, loaded_conditions.nodes
        ):
            if expected.node_id != actual.node_id or expected.types != actual.types:
                raise RoundtripError("round-trip boundary-condition IDs or types changed")
            for first, second in zip(expected.values, actual.values):
                maximum_boundary_error = max(
                    maximum_boundary_error, abs(first - second)
                )
                if not _close(first, second, tol):
                    raise RoundtripError("round-trip boundary-condition values changed")
    return RoundtripReport(
        True, original.dimension, len(original.nodes), len(original.edges),
        len(original.faces), len(original.elements), maximum,
        maximum_boundary_error,
    )


def roundtrip_2d(
    topology: Topology, outdir: Path | str, boundary_conditions: object | None = None,
    materials: object | None = None,
) -> RoundtripResult:
    from .export_2d import write_2d

    from .boundary_conditions import apply_boundary_conditions

    expected_conditions = (
        boundary_conditions
        if isinstance(boundary_conditions, BoundaryConditionSet)
        else apply_boundary_conditions(topology, boundary_conditions)
    )
    write_2d(topology, outdir, expected_conditions, materials)
    result = read_2d(outdir, topology.materials if materials is None else materials)
    return replace(
        result,
        report=validate_roundtrip(
            topology, result, boundary_conditions=expected_conditions
        ),
    )


def roundtrip_3d(
    topology: Topology, outdir: Path | str, boundary_conditions: object | None = None,
    materials: object | None = None,
) -> RoundtripResult:
    from .export_3d import write_3d

    from .boundary_conditions import apply_boundary_conditions

    expected_conditions = (
        boundary_conditions
        if isinstance(boundary_conditions, BoundaryConditionSet)
        else apply_boundary_conditions(topology, boundary_conditions)
    )
    write_3d(topology, outdir, expected_conditions, materials)
    result = read_3d(outdir, topology.materials if materials is None else materials)
    return replace(
        result,
        report=validate_roundtrip(
            topology, result, boundary_conditions=expected_conditions
        ),
    )


read_export_2d = read_2d
read_export_3d = read_3d


__all__ = [
    "RoundtripError", "RoundtripReport", "RoundtripResult", "read_2d", "read_3d",
    "read_export_2d", "read_export_3d", "roundtrip_2d", "roundtrip_3d",
    "validate_roundtrip",
]
