"""Asignación de condiciones de contorno y auditoría de conflictos."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

from .topology import Topology


class BoundaryConditionError(ValueError):
    """Indica regiones, valores o asignaciones de grados de libertad inválidos."""


COMPONENTS = ("x", "y", "z")


@dataclass(frozen=True)
class NodeBoundaryCondition:
    node_id: int
    values: tuple[float, ...]
    types: tuple[int, ...]


@dataclass(frozen=True)
class BoundaryConditionSet:
    dimension: int
    nodes: tuple[NodeBoundaryCondition, ...]
    natural_mode: str = "nodal"

    def for_node(self, node_id: int) -> NodeBoundaryCondition:
        if node_id < 1 or node_id > len(self.nodes):
            raise BoundaryConditionError(f"unknown node id {node_id}")
        condition = self.nodes[node_id - 1]
        if condition.node_id != node_id:
            raise BoundaryConditionError("boundary-condition IDs are not consecutive")
        return condition


def _get(source: object, key: str, default: object = None) -> object:
    if isinstance(source, Mapping):
        return source.get(key, default)
    return getattr(source, key, default)


def _finite(value: object, label: str) -> float:
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise BoundaryConditionError(f"{label} must be finite") from exc
    if not math.isfinite(parsed):
        raise BoundaryConditionError(f"{label} must be finite")
    return parsed


def _condition(value: object, label: str) -> tuple[float, int]:
    if isinstance(value, Mapping):
        raw_value = value.get("value")
        raw_type = value.get("type")
    else:
        raw_value = getattr(value, "value", None)
        raw_type = getattr(value, "type", None)
    parsed_value = _finite(raw_value, f"{label}.value")
    try:
        parsed_type = int(raw_type)
    except (TypeError, ValueError) as exc:
        raise BoundaryConditionError(f"{label}.type must be 1 or 2") from exc
    if parsed_type not in (1, 2) or parsed_type != raw_type:
        raise BoundaryConditionError(f"{label}.type must be integer 1 or 2")
    return parsed_value, parsed_type


def _components(source: object, dimension: int, label: str) -> dict[int, tuple[float, int]]:
    nested = _get(source, "components", None)
    if nested is None:
        nested = _get(source, "conditions", None)
    if nested is None:
        nested = source
    result: dict[int, tuple[float, int]] = {}
    for axis, component in enumerate(COMPONENTS[:dimension]):
        item = _get(nested, component, None)
        if item is not None:
            result[axis] = _condition(item, f"{label}.{component}")
    # Forma abreviada para una regla de un solo componente.
    component = _get(source, "component", None)
    if component is not None:
        if str(component) not in COMPONENTS[:dimension]:
            raise BoundaryConditionError(f"{label}.component is invalid for {dimension}-D")
        axis = COMPONENTS.index(str(component))
        result[axis] = _condition(source, label)
    return result


def _region_entries(config: object) -> list[tuple[str, object]]:
    regions = _get(config, "regions", ())
    if regions is None:
        return []
    if isinstance(regions, Mapping):
        return [(str(name), value) for name, value in regions.items()]
    try:
        entries = list(regions)  # type: ignore[arg-type]
    except TypeError as exc:
        raise BoundaryConditionError("boundary_conditions.regions must be a list or mapping") from exc
    result = []
    for index, entry in enumerate(entries, start=1):
        name = _get(entry, "region", _get(entry, "name", None))
        if name is None:
            raise BoundaryConditionError(f"boundary region rule {index} has no region/name")
        result.append((str(name), entry))
    return result


def _nodes_on_region(topology: Topology, region: str, tolerance: float) -> tuple[int, ...]:
    valid = tuple(f"{axis.upper()}{side}" for axis in COMPONENTS[: topology.dimension] for side in (0, 1))
    if region not in valid:
        raise BoundaryConditionError(f"unknown region {region!r}; expected one of {valid}")
    axis = COMPONENTS.index(region[0].lower())
    target = 0.0 if region[1] == "0" else topology.box[axis]
    selected = tuple(
        node.node_id
        for node in topology.nodes
        if abs(node.coordinates[axis] - target) <= tolerance
    )
    if not selected:
        raise BoundaryConditionError(f"region {region} selects no nodes")
    return selected


def _tributary_weights(
    topology: Topology, region: str, selected: Sequence[int], tolerance: float
) -> dict[int, float]:
    """Calcula la longitud o el área de contorno asignada a cada nodo seleccionado."""

    selected_set = set(selected)
    weights = {node_id: 0.0 for node_id in selected}
    if topology.dimension == 2:
        for edge in topology.edges:
            if edge.kind != "outer" or not set(edge.nodes) <= selected_set:
                continue
            first = topology.node(edge.nodes[0]).coordinates
            second = topology.node(edge.nodes[1]).coordinates
            measure = math.dist(first, second)
            weights[edge.nodes[0]] += measure / 2.0
            weights[edge.nodes[1]] += measure / 2.0
    else:
        for face in topology.faces:
            if face.kind != "outer" or not set(face.nodes) <= selected_set:
                continue
            share = face.area / len(face.nodes)
            for node_id in face.nodes:
                weights[node_id] += share
    if sum(weights.values()) <= tolerance:
        raise BoundaryConditionError(f"cannot compute tributary measure on region {region}")
    return weights


def apply_boundary_conditions(
    topology: Topology,
    config: object | None = None,
    box: object | None = None,
    tolerance: float | None = None,
) -> BoundaryConditionSet:
    """Aplica valores predeterminados y reglas geométricas sin restricciones ocultas.

    Se emiten todos los grados de libertad. Si falta un valor predeterminado, se
    usa explícitamente el provisional ``value=0, type=2``. Las reglas de región
    prevalecen sobre esos valores y se rechazan dos reglas distintas dirigidas
    al mismo grado de libertad nodal. ``natural_mode='traction'`` convierte una
    tracción uniforme de contorno en resultantes nodales mediante la longitud
    tributaria en 2D o el área tributaria en 3D.
    """

    if not isinstance(topology, Topology):
        raise BoundaryConditionError("topology must be a Topology instance")
    tol = topology.tolerance if tolerance is None else _finite(tolerance, "tolerance")
    if tol <= 0.0:
        raise BoundaryConditionError("tolerance must be positive")
    if box is not None:
        if isinstance(box, Mapping):
            values = tuple(float(box[f"L{axis}"]) for axis in COMPONENTS[: topology.dimension])
        else:
            try:
                values = tuple(float(item) for item in box)  # type: ignore[arg-type]
            except TypeError:
                values = tuple(float(getattr(box, f"L{axis}")) for axis in COMPONENTS[: topology.dimension])
        if len(values) != topology.dimension or any(abs(a - b) > tol for a, b in zip(values, topology.box)):
            raise BoundaryConditionError("boundary-condition box does not match topology")
    config = {} if config is None else config
    mode = str(_get(config, "natural_mode", _get(config, "natural_kind", "nodal")))
    if mode in ("nodal_force", "force"):
        mode = "nodal"
    if mode not in ("nodal", "traction"):
        raise BoundaryConditionError("natural_mode must explicitly be 'nodal' or 'traction'")
    default_source = _get(config, "default", {})
    defaults = {axis: (0.0, 2) for axis in range(topology.dimension)}
    defaults.update(_components(default_source, topology.dimension, "default"))
    values = [list(defaults[axis][0] for axis in range(topology.dimension)) for _ in topology.nodes]
    types = [list(defaults[axis][1] for axis in range(topology.dimension)) for _ in topology.nodes]
    assignments: dict[tuple[int, int], tuple[float, int, str]] = {}
    for region, rule in _region_entries(config):
        conditions = _components(rule, topology.dimension, f"region {region}")
        if not conditions:
            raise BoundaryConditionError(f"region {region} defines no component conditions")
        selected = _nodes_on_region(topology, region, tol)
        weights = _tributary_weights(topology, region, selected, tol) if mode == "traction" else {}
        for axis, (raw_value, condition_type) in conditions.items():
            for node_id in selected:
                value = raw_value * weights[node_id] if mode == "traction" and condition_type == 2 else raw_value
                key = (node_id, axis)
                previous = assignments.get(key)
                if previous is not None and (
                    previous[1] != condition_type
                    or not math.isclose(previous[0], value, rel_tol=0.0, abs_tol=tol)
                ):
                    raise BoundaryConditionError(
                        f"conflicting rules {previous[2]} and {region} for node {node_id} "
                        f"component {COMPONENTS[axis]}"
                    )
                assignments[key] = (value, condition_type, region)
                values[node_id - 1][axis] = value
                types[node_id - 1][axis] = condition_type
    nodes = tuple(
        NodeBoundaryCondition(node.node_id, tuple(values[node.node_id - 1]), tuple(types[node.node_id - 1]))
        for node in topology.nodes
    )
    return BoundaryConditionSet(topology.dimension, nodes, mode)


def default_boundary_conditions(topology: Topology) -> BoundaryConditionSet:
    return apply_boundary_conditions(topology)


__all__ = [
    "BoundaryConditionError", "BoundaryConditionSet", "NodeBoundaryCondition",
    "apply_boundary_conditions", "default_boundary_conditions",
]
