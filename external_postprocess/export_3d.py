"""Escritor determinista exacto del contrato externo de texto 3D."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .boundary_conditions import BoundaryConditionSet, apply_boundary_conditions
from .export_2d import format_real
from .topology import Topology, coerce_materials


class Export3DError(ValueError):
    """Indica que una topología no puede escribirse sin perder el contrato."""


@dataclass(frozen=True)
class Exported3DFiles:
    nodes: Path
    elements: Path
    faces: Path
    edges: Path

    def as_dict(self) -> dict[str, Path]:
        return {
            "Input_nodos.txt": self.nodes,
            "input_elements.txt": self.elements,
            "Input_caras.txt": self.faces,
            "Input_aristas.txt": self.edges,
        }


def _write(path: Path, rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("".join(",".join(row) + "\n" for row in rows))


def _resolve_conditions(topology: Topology, value: object | None) -> BoundaryConditionSet:
    result = value if isinstance(value, BoundaryConditionSet) else apply_boundary_conditions(topology, value)
    if result.dimension != 3 or len(result.nodes) != len(topology.nodes):
        raise Export3DError("boundary conditions do not match the 3-D topology")
    return result


def write_3d(
    topology: Topology,
    outdir: Path | str,
    boundary_conditions: object | None = None,
    materials: object | None = None,
) -> Exported3DFiles:
    """Escribe los cuatro archivos UTF-8 sin encabezado del contrato 3D.

    Los identificadores con signo de caras y aristas conservan la orientación.
    Los archivos de entidades guardan una sola vez la entidad canónica positiva.
    """

    if topology.dimension != 3:
        raise Export3DError("write_3d requires a 3-D topology")
    if not any(element.phase == "matrix" for element in topology.elements):
        raise Export3DError(
            "input_elements.txt must contain at least one explicit matrix element"
        )
    for label, ids in (
        ("node", tuple(node.node_id for node in topology.nodes)),
        ("edge", tuple(edge.edge_id for edge in topology.edges)),
        ("face", tuple(face.face_id for face in topology.faces)),
        ("element", tuple(element.element_id for element in topology.elements)),
    ):
        if ids != tuple(range(1, len(ids) + 1)):
            raise Export3DError(f"{label} IDs must be consecutive")
    conditions = _resolve_conditions(topology, boundary_conditions)
    pair = topology.materials if materials is None else coerce_materials(materials)
    material_values = {material.name: (material.E, material.nu) for material in pair}
    directory = Path(outdir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = Exported3DFiles(
        directory / "Input_nodos.txt", directory / "input_elements.txt",
        directory / "Input_caras.txt", directory / "Input_aristas.txt",
    )
    node_rows: list[list[str]] = []
    for node, condition in zip(topology.nodes, conditions.nodes):
        if condition.node_id != node.node_id or len(condition.values) != 3 or len(condition.types) != 3:
            raise Export3DError(f"incomplete boundary condition for node {node.node_id}")
        if any(value not in (1, 2) for value in condition.types):
            raise Export3DError(f"invalid boundary-condition type for node {node.node_id}")
        node_rows.append(
            [
                str(3 * node.node_id - 2), str(3 * node.node_id - 1), str(3 * node.node_id),
                *(format_real(value) for value in node.coordinates),
                format_real(condition.values[0]), str(condition.types[0]),
                format_real(condition.values[1]), str(condition.types[1]),
                format_real(condition.values[2]), str(condition.types[2]),
            ]
        )
    edge_rows: list[list[str]] = []
    for edge in topology.edges:
        if edge.nodes[0] >= edge.nodes[1] or edge.nodes[0] < 1 or edge.nodes[1] > len(topology.nodes):
            raise Export3DError(f"edge {edge.edge_id} is not canonical")
        edge_rows.append([str(edge.edge_id), str(edge.nodes[0]), str(edge.nodes[1])])
    face_rows: list[list[str]] = []
    for face in topology.faces:
        if len(face.edges) < 3 or any(reference == 0 or abs(reference) > len(topology.edges) for reference in face.edges):
            raise Export3DError(f"face {face.face_id} has invalid oriented edges")
        # Comprueba que las aristas orientadas formen realmente el ciclo nodal.
        directed = []
        for reference in face.edges:
            edge = topology.edges[abs(reference) - 1]
            directed.append(edge.nodes if reference > 0 else tuple(reversed(edge.nodes)))
        if any(directed[index][1] != directed[(index + 1) % len(directed)][0] for index in range(len(directed))):
            raise Export3DError(f"face {face.face_id} edges do not close in order")
        face_rows.append([str(face.face_id), *(str(reference) for reference in face.edges)])
    element_rows: list[list[str]] = []
    for element in topology.elements:
        if len(element.faces) < 4 or any(reference == 0 or abs(reference) > len(topology.faces) for reference in element.faces):
            raise Export3DError(f"element {element.element_id} has invalid oriented faces")
        try:
            E, nu = material_values[element.phase]
        except KeyError as exc:
            raise Export3DError(f"unknown element phase {element.phase!r}") from exc
        element_rows.append(
            [str(element.element_id), format_real(E), format_real(nu), *(str(reference) for reference in element.faces)]
        )
    _write(paths.nodes, node_rows)
    _write(paths.edges, edge_rows)
    _write(paths.faces, face_rows)
    _write(paths.elements, element_rows)
    return paths


export_3d = write_3d


__all__ = ["Export3DError", "Exported3DFiles", "export_3d", "write_3d"]
