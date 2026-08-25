"""Validaciones comunes para geometria y mallas del modelo particula-matriz."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import meshio
import numpy as np


class ParticleValidationError(RuntimeError):
    """Indica que un artefacto de fases no puede interpretarse."""


def _top_blocks(mesh: meshio.Mesh, dimension: int):
    cell_type = "triangle" if dimension == 2 else "tetra"
    result = []
    physical = mesh.cell_data.get("gmsh:physical", [])
    for index, block in enumerate(mesh.cells):
        if block.type == cell_type:
            tags = (
                np.asarray(physical[index], dtype=int)
                if index < len(physical)
                else np.zeros(len(block.data), dtype=int)
            )
            result.append((np.asarray(block.data, dtype=int), tags))
    if not result:
        raise ParticleValidationError(
            f"La malla no contiene elementos {cell_type} lineales"
        )
    return result


def _lower_blocks(mesh: meshio.Mesh, dimension: int):
    cell_type = "line" if dimension == 2 else "triangle"
    result = []
    physical = mesh.cell_data.get("gmsh:physical", [])
    for index, block in enumerate(mesh.cells):
        if block.type == cell_type:
            tags = (
                np.asarray(physical[index], dtype=int)
                if index < len(physical)
                else np.zeros(len(block.data), dtype=int)
            )
            result.append((np.asarray(block.data, dtype=int), tags))
    return result


def _physical_names(mesh: meshio.Mesh, dimension: int) -> Dict[str, int]:
    return {
        str(name): int(values[0])
        for name, values in mesh.field_data.items()
        if len(values) >= 2 and int(values[1]) == dimension
    }


def _element_measures(
    points: np.ndarray, connectivity: np.ndarray, dimension: int
) -> Tuple[np.ndarray, np.ndarray]:
    xyz = points[connectivity]
    if dimension == 2:
        cross = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
        signed = cross[:, 2] / 2.0
        return signed, np.abs(signed)
    matrices = np.stack(
        (xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0], xyz[:, 3] - xyz[:, 0]),
        axis=1,
    )
    signed = np.linalg.det(matrices) / 6.0
    return signed, np.abs(signed)


def _quality(points: np.ndarray, connectivity: np.ndarray, dimension: int) -> np.ndarray:
    xyz = points[connectivity]
    if dimension == 2:
        areas = np.abs(
            np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])[:, 2]
        ) / 2.0
        squared = (
            np.sum((xyz[:, 1] - xyz[:, 0]) ** 2, axis=1)
            + np.sum((xyz[:, 2] - xyz[:, 1]) ** 2, axis=1)
            + np.sum((xyz[:, 0] - xyz[:, 2]) ** 2, axis=1)
        )
        return np.divide(
            4.0 * math.sqrt(3.0) * areas,
            squared,
            out=np.zeros_like(areas),
            where=squared > 0.0,
        )

    signed, volumes = _element_measures(points, connectivity, dimension)
    del signed
    edge_pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    squared = sum(
        np.sum((xyz[:, first] - xyz[:, second]) ** 2, axis=1)
        for first, second in edge_pairs
    )
    return np.divide(
        12.0 * (3.0 * volumes) ** (2.0 / 3.0),
        squared,
        out=np.zeros_like(volumes),
        where=squared > 0.0,
    )


def _facets(element: Sequence[int], dimension: int) -> Tuple[Tuple[int, ...], ...]:
    if dimension == 2:
        local = ((0, 1), (1, 2), (2, 0))
    else:
        local = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    return tuple(tuple(sorted(int(element[index]) for index in face)) for face in local)


def _component_count(
    connectivity: np.ndarray,
    tags: np.ndarray,
    selected_tags: Iterable[int],
    dimension: int,
) -> int:
    selected = set(int(value) for value in selected_tags)
    indices = [index for index, tag in enumerate(tags) if int(tag) in selected]
    if not indices:
        return 0
    owners: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
    for index in indices:
        for facet in _facets(connectivity[index], dimension):
            owners[facet].append(index)
    adjacency: Dict[int, set[int]] = {index: set() for index in indices}
    for facet_owners in owners.values():
        if len(facet_owners) == 2:
            first, second = facet_owners
            adjacency[first].add(second)
            adjacency[second].add(first)
    remaining = set(indices)
    components = 0
    while remaining:
        components += 1
        queue = deque([remaining.pop()])
        while queue:
            current = queue.popleft()
            for neighbor in adjacency[current]:
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    queue.append(neighbor)
    return components


def validate_particle_mesh(
    mesh_file: Path,
    *,
    spatial_dimension: int,
    plan,
    quality_threshold: float = 0.05,
    relative_measure_tolerance: float = 1e-7,
) -> Dict[str, object]:
    """Valida fases, conectividad e interfaces de una malla Gmsh lineal."""

    mesh = meshio.read(mesh_file)
    points = np.asarray(mesh.points, dtype=float)
    blocks = _top_blocks(mesh, spatial_dimension)
    connectivity = np.concatenate([block for block, _ in blocks], axis=0)
    tags = np.concatenate([block_tags for _, block_tags in blocks], axis=0)
    signed, measures = _element_measures(points, connectivity, spatial_dimension)
    quality = _quality(points, connectivity, spatial_dimension)
    top_names = _physical_names(mesh, spatial_dimension)
    lower_names = _physical_names(mesh, spatial_dimension - 1)

    matrix_id = top_names.get("MATRIX")
    class_names = {
        name: tag
        for name, tag in top_names.items()
        if name.startswith("PARTICLE_CLASS_")
    }
    particle_tags = set(class_names.values())
    expected_classes = len(plan.classes)
    expected_boundaries = {"X0", "X1", "Y0", "Y1"}
    if spatial_dimension == 3:
        expected_boundaries.update({"Z0", "Z1"})

    facet_owners: Dict[Tuple[int, ...], List[Tuple[int, int]]] = defaultdict(list)
    for element_index, element in enumerate(connectivity):
        for facet in _facets(element, spatial_dimension):
            facet_owners[facet].append((element_index, int(tags[element_index])))
    non_manifold = [facet for facet, owners in facet_owners.items() if len(owners) > 2]
    open_facets = {facet for facet, owners in facet_owners.items() if len(owners) == 1}
    phase_interfaces = {
        facet
        for facet, owners in facet_owners.items()
        if len(owners) == 2
        and owners[0][1] != owners[1][1]
        and matrix_id in {owners[0][1], owners[1][1]}
        and bool({owners[0][1], owners[1][1]} & particle_tags)
    }

    lower_by_tag: Dict[int, set[Tuple[int, ...]]] = defaultdict(set)
    for lower_connectivity, lower_tags in _lower_blocks(mesh, spatial_dimension):
        for element, tag in zip(lower_connectivity, lower_tags):
            lower_by_tag[int(tag)].add(tuple(sorted(int(value) for value in element)))
    interface_id = lower_names.get("PARTICLE_MATRIX_INTERFACE")
    interface_facets = lower_by_tag.get(interface_id, set()) if interface_id else set()
    boundary_facets = set().union(
        *(lower_by_tag.get(lower_names.get(name, -1), set()) for name in expected_boundaries)
    )

    total_measure = float(math.fsum(float(value) for value in measures))
    expected_domain = float(plan.domain_measure)
    measure_error = abs(total_measure - expected_domain) / expected_domain
    phase_measures = {
        name: float(np.sum(measures[tags == tag])) for name, tag in top_names.items()
    }
    realized_particle = float(
        math.fsum(phase_measures.get(name, 0.0) for name in class_names)
    )
    particle_fraction = realized_particle / total_measure
    matrix_components = (
        _component_count(connectivity, tags, {matrix_id}, spatial_dimension)
        if matrix_id is not None
        else 0
    )
    particle_components = _component_count(
        connectivity, tags, particle_tags, spatial_dimension
    )
    duplicates = len(connectivity) - len(
        {tuple(sorted(int(node) for node in element)) for element in connectivity}
    )

    checks = {
        "finite_coordinates": bool(np.all(np.isfinite(points))),
        "positive_jacobians": bool(np.all(signed > 0.0)),
        "no_degenerate_elements": bool(np.all(measures > 0.0)),
        "no_duplicate_elements": duplicates == 0,
        "domain_measure": measure_error <= relative_measure_tolerance,
        "matrix_group": matrix_id is not None and bool(np.any(tags == matrix_id)),
        "particle_class_groups": len(class_names) == expected_classes,
        "particle_fraction": abs(particle_fraction - plan.particle_fraction)
        <= relative_measure_tolerance,
        "matrix_connected": matrix_components == 1,
        "one_component_per_particle": particle_components == plan.particle_count,
        "manifold_topology": not non_manifold,
        "interfaces_conforming": phase_interfaces == interface_facets,
        "outer_boundary_complete": open_facets == boundary_facets,
        "boundary_groups": expected_boundaries.issubset(lower_names),
        "quality": bool(len(quality) and float(np.min(quality)) >= quality_threshold),
    }
    return {
        "valid": all(checks.values()),
        "spatial_dimension": spatial_dimension,
        "nodes": int(len(points)),
        "elements": int(len(connectivity)),
        "checks": checks,
        "domain_measure": {
            "expected": expected_domain,
            "actual": total_measure,
            "relative_error": measure_error,
        },
        "particle_fraction": {
            "expected": float(plan.particle_fraction),
            "actual": particle_fraction,
            "absolute_error": abs(particle_fraction - plan.particle_fraction),
        },
        "phase_measures": phase_measures,
        "physical_groups": {
            "top_dimension": top_names,
            "interfaces_and_boundaries": lower_names,
        },
        "components": {
            "matrix": matrix_components,
            "particles": particle_components,
            "expected_particles": int(plan.particle_count),
        },
        "topology": {
            "open_facets": len(open_facets),
            "particle_matrix_interface_facets": len(phase_interfaces),
            "non_manifold_facets": len(non_manifold),
            "duplicate_elements": duplicates,
        },
        "quality": {
            "minimum": float(np.min(quality)),
            "p05": float(np.percentile(quality, 5)),
            "mean": float(np.mean(quality)),
            "threshold": quality_threshold,
        },
    }


def export_particle_mesh(mesh_file: Path, output_stem: Path) -> Mapping[str, Path]:
    """Exporta VTU y un INP con ELSET/NSET de fases y fronteras."""

    mesh = meshio.read(mesh_file)
    vtu = output_stem.with_suffix(".vtu")
    inp = output_stem.with_suffix(".inp")
    meshio.write(vtu, mesh)
    dimension = 3 if any(block.type == "tetra" for block in mesh.cells) else 2
    blocks = _top_blocks(mesh, dimension)
    connectivity = np.concatenate([block for block, _ in blocks], axis=0)
    tags = np.concatenate([block_tags for _, block_tags in blocks], axis=0)
    top_names = _physical_names(mesh, dimension)
    lower_names = _physical_names(mesh, dimension - 1)
    lower_nodes: Dict[int, set[int]] = defaultdict(set)
    for lower_connectivity, lower_tags in _lower_blocks(mesh, dimension):
        for element, tag in zip(lower_connectivity, lower_tags):
            lower_nodes[int(tag)].update(int(node) + 1 for node in element)

    def wrapped(values: Iterable[int], width: int = 16) -> List[str]:
        sequence = list(values)
        return [
            ", ".join(str(value) for value in sequence[index : index + width])
            for index in range(0, len(sequence), width)
        ]

    lines = [
        "*HEADING",
        "Particle-matrix conforming mesh",
        "*NODE",
    ]
    for node_id, point in enumerate(np.asarray(mesh.points, dtype=float), start=1):
        lines.append(
            f"{node_id}, {point[0]:.17g}, {point[1]:.17g}, {point[2]:.17g}"
        )
    element_type = "CPS3" if dimension == 2 else "C3D4"
    lines.append(f"*ELEMENT, TYPE={element_type}")
    for element_id, element in enumerate(connectivity, start=1):
        nodes = ", ".join(str(int(node) + 1) for node in element)
        lines.append(f"{element_id}, {nodes}")
    for name, tag in sorted(top_names.items(), key=lambda item: item[1]):
        element_ids = np.flatnonzero(tags == tag) + 1
        if not len(element_ids):
            continue
        lines.append(f"*ELSET, ELSET={name}")
        lines.extend(wrapped(int(value) for value in element_ids))
    for name, tag in sorted(lower_names.items(), key=lambda item: item[1]):
        nodes = sorted(lower_nodes.get(tag, set()))
        if not nodes:
            continue
        lines.append(f"*NSET, NSET={name}")
        lines.extend(wrapped(nodes))
    inp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"vtu": vtu, "inp": inp}
