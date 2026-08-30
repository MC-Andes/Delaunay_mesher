"""Escritor determinista exacto del contrato externo de texto 2D."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Mapping

from .boundary_conditions import (
    BoundaryConditionSet,
    apply_boundary_conditions,
)
from .topology import Topology, coerce_materials, signed_polygon_area


class Export2DError(ValueError):
    """Indica que una topología no puede escribirse sin perder el contrato."""


@dataclass(frozen=True)
class Exported2DFiles:
    nodes: Path
    elements: Path

    def as_dict(self) -> dict[str, Path]:
        return {"Input_nodos.txt": self.nodes, "input_elements.txt": self.elements}


def format_real(value: object) -> str:
    """Formatea reales finitos sin depender de la región y permite reconstruirlos."""

    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise Export2DError(f"real value is not numeric: {value!r}") from exc
    if not math.isfinite(parsed):
        raise Export2DError(f"real value must be finite: {value!r}")
    if parsed == 0.0:
        return "0"
    return format(parsed, ".17g")


def _write(path: Path, rows: list[list[str]]) -> None:
    text = "".join(",".join(row) + "\n" for row in rows)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def _resolve_conditions(topology: Topology, value: object | None) -> BoundaryConditionSet:
    if isinstance(value, BoundaryConditionSet):
        result = value
    else:
        result = apply_boundary_conditions(topology, value)
    if result.dimension != 2 or len(result.nodes) != len(topology.nodes):
        raise Export2DError("boundary conditions do not match the 2-D topology")
    return result


def _material_values(topology: Topology, materials: object | None) -> dict[str, tuple[float, float]]:
    pair = topology.materials if materials is None else coerce_materials(materials)
    return {material.name: (material.E, material.nu) for material in pair}


def write_2d(
    topology: Topology,
    outdir: Path | str,
    boundary_conditions: object | None = None,
    materials: object | None = None,
) -> Exported2DFiles:
    """Escribe ``Input_nodos.txt`` e ``input_elements.txt``.

    Un elemento ``single_matrix`` multiconectado usa el nodo ``0`` únicamente
    como separador de lazos. Los lazos exteriores o simples deben ser
    antihorarios y los huecos horarios; esto se valida antes de escribir.
    """

    if topology.dimension != 2:
        raise Export2DError("write_2d requires a 2-D topology")
    if not any(element.phase == "matrix" for element in topology.elements):
        raise Export2DError(
            "input_elements.txt must contain at least one explicit matrix element"
        )
    if tuple(node.node_id for node in topology.nodes) != tuple(range(1, len(topology.nodes) + 1)):
        raise Export2DError("node IDs must be consecutive")
    if tuple(element.element_id for element in topology.elements) != tuple(range(1, len(topology.elements) + 1)):
        raise Export2DError("element IDs must be consecutive")
    conditions = _resolve_conditions(topology, boundary_conditions)
    material_values = _material_values(topology, materials)
    directory = Path(outdir)
    directory.mkdir(parents=True, exist_ok=True)
    node_path = directory / "Input_nodos.txt"
    element_path = directory / "input_elements.txt"
    node_rows: list[list[str]] = []
    for node, condition in zip(topology.nodes, conditions.nodes):
        if condition.node_id != node.node_id or len(condition.values) != 2 or len(condition.types) != 2:
            raise Export2DError(f"incomplete boundary condition for node {node.node_id}")
        if any(value not in (1, 2) for value in condition.types):
            raise Export2DError(f"invalid boundary-condition type for node {node.node_id}")
        node_rows.append(
            [
                str(2 * node.node_id - 1), str(2 * node.node_id),
                format_real(node.coordinates[0]), format_real(node.coordinates[1]),
                format_real(condition.values[0]), str(condition.types[0]),
                format_real(condition.values[1]), str(condition.types[1]),
            ]
        )
    element_rows: list[list[str]] = []
    known_nodes = set(range(1, len(topology.nodes) + 1))
    for element in topology.elements:
        if not element.node_loops:
            raise Export2DError(f"element {element.element_id} has no 2-D node loops")
        connectivity: list[str] = []
        for loop_index, loop in enumerate(element.node_loops):
            if len(loop) < 3 or not set(loop) <= known_nodes or len(set(loop)) != len(loop):
                raise Export2DError(f"element {element.element_id} contains an invalid node loop")
            area = signed_polygon_area([topology.node(node_id).coordinates for node_id in loop])
            should_be_positive = loop_index == 0
            if (should_be_positive and area <= topology.tolerance**2) or (
                not should_be_positive and area >= -topology.tolerance**2
            ):
                orientation = "counter-clockwise" if should_be_positive else "clockwise"
                raise Export2DError(
                    f"element {element.element_id} loop {loop_index + 1} must be {orientation}"
                )
            if connectivity:
                connectivity.append("0")
            connectivity.extend(str(node_id) for node_id in loop)
        try:
            E, nu = material_values[element.phase]
        except KeyError as exc:
            raise Export2DError(f"unknown element phase {element.phase!r}") from exc
        element_rows.append([str(element.element_id), format_real(E), format_real(nu), *connectivity])
    _write(node_path, node_rows)
    _write(element_path, element_rows)
    return Exported2DFiles(node_path, element_path)


export_2d = write_2d


__all__ = ["Export2DError", "Exported2DFiles", "export_2d", "format_real", "write_2d"]
