#!/usr/bin/env python3
"""Exporta superficies partícula–matriz a ParaView y escenas POV-Ray."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import meshio
import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from neper_topology import load_tessellation  # noqa: E402


CLASS_COLORS = (
    (0.22, 0.55, 0.90),
    (0.10, 0.68, 0.58),
    (0.96, 0.62, 0.18),
    (0.88, 0.28, 0.24),
    (0.58, 0.36, 0.82),
)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Exporta la superficie exacta de las partículas homotéticas desde "
            "un resultado particle-matrix."
        )
    )
    parser.add_argument("--result-dir", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--render-png", action="store_true")
    parser.add_argument("--image-width", type=int, default=1400)
    parser.add_argument("--image-height", type=int, default=1000)
    return parser.parse_args()


def _finite_float(value: object, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} no es finito")
    return result


def _particle_surface_arrays(
    result_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray], Dict[int, Tuple[float, ...]], float]:
    plan = json.loads((result_dir / "particle_plan.json").read_text(encoding="utf-8"))
    topology = load_tessellation(
        result_dir / "container_tessellation.tess", tolerance=1.0e-9
    )
    instances = {
        int(item["particle_id"]): item for item in plan["instances"]
    }
    shapes_path = result_dir / "particle_shapes.json"
    shapes = None
    if shapes_path.is_file():
        shape_document = json.loads(shapes_path.read_text(encoding="utf-8"))
        if int(shape_document["dimension"]) != 3:
            raise ValueError("particle_shapes.json no contiene una geometría 3D")
        shapes = {
            int(item["particle_id"]): item
            for item in shape_document["particles"]
        }
    expected_ids = set(range(1, int(plan["particle_count"]) + 1))
    if (
        set(topology.cells) != expected_ids
        or set(instances) != expected_ids
        or (shapes is not None and set(shapes) != expected_ids)
    ):
        raise ValueError("los IDs de partículas del plan y del TESS no coinciden")

    points: List[Tuple[float, float, float]] = []
    triangles: List[Tuple[int, int, int]] = []
    values: Dict[str, List[float]] = {
        "phase_id": [],
        "particle_id": [],
        "class_id": [],
        "diameter_in": [],
        "homothety_factor": [],
        "container_relative_error": [],
        "container_measure": [],
        "particle_measure": [],
        "feature_regularized": [],
        "regularization_operation_count": [],
        "minimum_feature_size_in": [],
        "original_minimum_edge_length_in": [],
        "original_minimum_face_equivalent_diameter_in": [],
        "minimum_edge_length_in": [],
        "minimum_face_equivalent_diameter_in": [],
    }
    centers: Dict[int, Tuple[float, ...]] = {}
    for particle_id in range(1, len(instances) + 1):
        instance = instances[particle_id]
        cell = topology.cells[particle_id]
        target_particle_measure = _finite_float(
            instance["target_particle_measure"], "target_particle_measure"
        )
        target_container_measure = _finite_float(
            instance["target_container_measure"], "target_container_measure"
        )
        scale = (target_particle_measure / cell.measure) ** (1.0 / 3.0)
        if not 0.0 < scale < 1.0:
            raise ValueError(f"factor homotético inválido para partícula {particle_id}")
        data = topology.to_convex_cell_data(particle_id)
        center = tuple(float(value) for value in cell.centroid)
        if shapes is not None:
            shape = shapes[particle_id]
            particle_vertices = tuple(
                tuple(float(value) for value in vertex)
                for vertex in shape["vertices"]
            )
            particle_facets = tuple(
                tuple(int(value) for value in facet)
                for facet in shape["facets"]
            )
            center = tuple(float(value) for value in shape["final_centroid"])
        else:
            particle_vertices = tuple(
                tuple(
                    center[axis]
                    + scale * (float(vertex[axis]) - center[axis])
                    for axis in range(3)
                )
                for vertex in data.vertices
            )
            particle_facets = data.facets
        centers[particle_id] = center
        offset = len(points)
        points.extend(particle_vertices)
        particle_triangle_count = 0
        for facet in particle_facets:
            for index in range(1, len(facet) - 1):
                triangles.append(
                    (
                        offset + int(facet[0]),
                        offset + int(facet[index]),
                        offset + int(facet[index + 1]),
                    )
                )
                particle_triangle_count += 1
        relative_error = abs(cell.measure - target_container_measure) / target_container_measure
        per_triangle = {
            "phase_id": 2.0,
            "particle_id": float(particle_id),
            "class_id": float(instance["class_id"]),
            "diameter_in": _finite_float(instance["diameter_in"], "diameter_in"),
            "homothety_factor": scale,
            "container_relative_error": relative_error,
            "container_measure": cell.measure,
            "particle_measure": target_particle_measure,
            "feature_regularized": float(
                bool(shape["feature_regularized"]) if shapes is not None else False
            ),
            "regularization_operation_count": float(
                int(shape["regularization_operation_count"])
                if shapes is not None
                else 0
            ),
            "minimum_feature_size_in": (
                _finite_float(shape["minimum_feature_size_in"], "minimum_feature_size_in")
                if shapes is not None
                else 0.0
            ),
            "original_minimum_edge_length_in": (
                _finite_float(
                    shape.get(
                        "original_minimum_edge_length_in",
                        cell.min_edge_length * scale,
                    ),
                    "original_minimum_edge_length_in",
                )
                if shapes is not None
                else 0.0
            ),
            "original_minimum_face_equivalent_diameter_in": (
                _finite_float(
                    shape.get(
                        "original_minimum_face_equivalent_diameter_in",
                        math.sqrt(4.0 * float(cell.min_face_area) / math.pi)
                        * scale,
                    ),
                    "original_minimum_face_equivalent_diameter_in",
                )
                if shapes is not None
                else 0.0
            ),
            "minimum_edge_length_in": (
                _finite_float(shape["minimum_edge_length_in"], "minimum_edge_length_in")
                if shapes is not None
                else 0.0
            ),
            "minimum_face_equivalent_diameter_in": (
                _finite_float(
                    shape["minimum_face_equivalent_diameter_in"],
                    "minimum_face_equivalent_diameter_in",
                )
                if shapes is not None
                else 0.0
            ),
        }
        for name, value in per_triangle.items():
            values[name].extend([value] * particle_triangle_count)

    arrays = {
        "phase_id": np.asarray(values["phase_id"], dtype=np.int32),
        "particle_id": np.asarray(values["particle_id"], dtype=np.int32),
        "class_id": np.asarray(values["class_id"], dtype=np.int32),
        "diameter_in": np.asarray(values["diameter_in"], dtype=np.float64),
        "homothety_factor": np.asarray(
            values["homothety_factor"], dtype=np.float64
        ),
        "container_relative_error": np.asarray(
            values["container_relative_error"], dtype=np.float64
        ),
        "container_measure": np.asarray(
            values["container_measure"], dtype=np.float64
        ),
        "particle_measure": np.asarray(
            values["particle_measure"], dtype=np.float64
        ),
        "feature_regularized": np.asarray(
            values["feature_regularized"], dtype=np.int32
        ),
        "regularization_operation_count": np.asarray(
            values["regularization_operation_count"], dtype=np.int32
        ),
        "minimum_feature_size_in": np.asarray(
            values["minimum_feature_size_in"], dtype=np.float64
        ),
        "original_minimum_edge_length_in": np.asarray(
            values["original_minimum_edge_length_in"], dtype=np.float64
        ),
        "original_minimum_face_equivalent_diameter_in": np.asarray(
            values["original_minimum_face_equivalent_diameter_in"],
            dtype=np.float64,
        ),
        "minimum_edge_length_in": np.asarray(
            values["minimum_edge_length_in"], dtype=np.float64
        ),
        "minimum_face_equivalent_diameter_in": np.asarray(
            values["minimum_face_equivalent_diameter_in"], dtype=np.float64
        ),
    }
    return (
        np.asarray(points, dtype=np.float64),
        np.asarray(triangles, dtype=np.int32),
        arrays,
        centers,
        _finite_float(plan["domain_side_length"], "domain_side_length"),
    )


def _container_surface_arrays(
    result_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    plan = json.loads((result_dir / "particle_plan.json").read_text(encoding="utf-8"))
    topology = load_tessellation(
        result_dir / "container_tessellation.tess", tolerance=1.0e-9
    )
    instances = {
        int(item["particle_id"]): item for item in plan["instances"]
    }
    points: List[Tuple[float, float, float]] = []
    triangles: List[Tuple[int, int, int]] = []
    values: Dict[str, List[float]] = {
        "particle_id": [],
        "class_id": [],
        "diameter_in": [],
        "container_relative_error": [],
        "container_measure": [],
        "target_container_measure": [],
    }
    for particle_id in range(1, len(instances) + 1):
        instance = instances[particle_id]
        cell = topology.cells[particle_id]
        data = topology.to_convex_cell_data(particle_id)
        offset = len(points)
        points.extend(tuple(float(value) for value in vertex) for vertex in data.vertices)
        triangle_count = 0
        for facet in data.facets:
            for index in range(1, len(facet) - 1):
                triangles.append(
                    (
                        offset + int(facet[0]),
                        offset + int(facet[index]),
                        offset + int(facet[index + 1]),
                    )
                )
                triangle_count += 1
        target = _finite_float(
            instance["target_container_measure"], "target_container_measure"
        )
        per_triangle = {
            "particle_id": float(particle_id),
            "class_id": float(instance["class_id"]),
            "diameter_in": _finite_float(instance["diameter_in"], "diameter_in"),
            "container_relative_error": abs(cell.measure - target) / target,
            "container_measure": cell.measure,
            "target_container_measure": target,
        }
        for name, value in per_triangle.items():
            values[name].extend([value] * triangle_count)
    arrays = {
        name: np.asarray(
            data,
            dtype=np.int32 if name in {"particle_id", "class_id"} else np.float64,
        )
        for name, data in values.items()
    }
    return (
        np.asarray(points, dtype=np.float64),
        np.asarray(triangles, dtype=np.int32),
        arrays,
    )


def _write_surface_pair(
    outdir: Path,
    stem: str,
    points: np.ndarray,
    triangles: np.ndarray,
    cell_values: Dict[str, np.ndarray],
    *,
    field_data: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[Path, Path]:
    mesh = meshio.Mesh(
        points=points,
        cells=[("triangle", triangles)],
        cell_data={name: [values] for name, values in cell_values.items()},
        field_data=field_data or {},
    )
    vtu = outdir / f"{stem}.vtu"
    vtk = outdir / f"{stem}.vtk"
    meshio.write(vtu, mesh, binary=True)
    meshio.write(vtk, mesh, binary=True)
    return vtu, vtk


def _write_face_preserving_particles(
    result_dir: Path, outdir: Path
) -> Tuple[Path, Path, int]:
    """Exporta caras poligonales reales, sin diagonales de triangulacion."""

    plan = json.loads((result_dir / "particle_plan.json").read_text(encoding="utf-8"))
    report = json.loads(
        (result_dir / "particle_geometry_report.json").read_text(encoding="utf-8")
    )
    topology = load_tessellation(
        result_dir / "container_tessellation.tess", tolerance=1.0e-9
    )
    instances = {int(item["particle_id"]): item for item in plan["instances"]}
    reports = {int(item["particle_id"]): item for item in report["particles"]}
    shape_document = json.loads(
        (result_dir / "particle_shapes.json").read_text(encoding="utf-8")
    )
    shapes = {
        int(item["particle_id"]): item for item in shape_document["particles"]
    }
    points: List[Tuple[float, float, float]] = []
    polygons: Dict[int, List[Tuple[int, ...]]] = {}
    names = (
        "phase_id",
        "particle_id",
        "class_id",
        "diameter_in",
        "homothety_factor",
        "container_relative_error",
        "container_measure",
        "particle_measure",
        "feature_regularized",
        "regularization_operation_count",
        "minimum_feature_size_in",
        "original_minimum_edge_length_in",
        "original_minimum_face_equivalent_diameter_in",
        "minimum_edge_length_in",
        "minimum_face_equivalent_diameter_in",
    )
    values: Dict[int, Dict[str, List[float]]] = {}
    for particle_id in range(1, len(instances) + 1):
        instance = instances[particle_id]
        particle_report = reports[particle_id]
        shape = shapes[particle_id]
        cell = topology.cells[particle_id]
        target_container = _finite_float(
            instance["target_container_measure"], "target_container_measure"
        )
        offset = len(points)
        vertices = tuple(
            tuple(float(value) for value in vertex) for vertex in shape["vertices"]
        )
        points.extend(vertices)
        per_face = {
            "phase_id": 2.0,
            "particle_id": float(particle_id),
            "class_id": float(instance["class_id"]),
            "diameter_in": _finite_float(instance["diameter_in"], "diameter_in"),
            "homothety_factor": _finite_float(
                particle_report["homothety_factor"], "homothety_factor"
            ),
            "container_relative_error": abs(cell.measure - target_container)
            / target_container,
            "container_measure": cell.measure,
            "particle_measure": _finite_float(
                instance["target_particle_measure"], "target_particle_measure"
            ),
            "feature_regularized": float(bool(shape["feature_regularized"])),
            "regularization_operation_count": float(
                shape["regularization_operation_count"]
            ),
            "minimum_feature_size_in": _finite_float(
                shape["minimum_feature_size_in"], "minimum_feature_size_in"
            ),
            "original_minimum_edge_length_in": _finite_float(
                shape["original_minimum_edge_length_in"],
                "original_minimum_edge_length_in",
            ),
            "original_minimum_face_equivalent_diameter_in": _finite_float(
                shape["original_minimum_face_equivalent_diameter_in"],
                "original_minimum_face_equivalent_diameter_in",
            ),
            "minimum_edge_length_in": _finite_float(
                shape["minimum_edge_length_in"], "minimum_edge_length_in"
            ),
            "minimum_face_equivalent_diameter_in": _finite_float(
                shape["minimum_face_equivalent_diameter_in"],
                "minimum_face_equivalent_diameter_in",
            ),
        }
        for facet in shape["facets"]:
            polygon = tuple(offset + int(index) for index in facet)
            count = len(polygon)
            polygons.setdefault(count, []).append(polygon)
            group = values.setdefault(count, {name: [] for name in names})
            for name in names:
                group[name].append(per_face[name])
    counts = sorted(polygons)
    cells = [
        ("polygon", np.asarray(polygons[count], dtype=np.int32)) for count in counts
    ]
    integer_names = {
        "phase_id",
        "particle_id",
        "class_id",
        "feature_regularized",
        "regularization_operation_count",
    }
    cell_data = {
        name: [
            np.asarray(
                values[count][name],
                dtype=np.int32 if name in integer_names else np.float64,
            )
            for count in counts
        ]
        for name in names
    }
    mesh = meshio.Mesh(
        points=np.asarray(points, dtype=np.float64),
        cells=cells,
        cell_data=cell_data,
    )
    vtu = outdir / "n1000_particles_faces.vtu"
    vtk = outdir / "n1000_particles_faces.vtk"
    meshio.write(vtu, mesh, binary=True)
    meshio.write(vtk, mesh, binary=True)
    return vtu, vtk, sum(len(items) for items in polygons.values())


def _write_face_preserving_containers(
    result_dir: Path, outdir: Path
) -> Tuple[Path, Path, int]:
    plan = json.loads((result_dir / "particle_plan.json").read_text(encoding="utf-8"))
    topology = load_tessellation(
        result_dir / "container_tessellation.tess", tolerance=1.0e-9
    )
    instances = {int(item["particle_id"]): item for item in plan["instances"]}
    points: List[Tuple[float, float, float]] = []
    polygons: Dict[int, List[Tuple[int, ...]]] = {}
    names = (
        "particle_id",
        "class_id",
        "diameter_in",
        "container_relative_error",
        "container_measure",
        "target_container_measure",
    )
    values: Dict[int, Dict[str, List[float]]] = {}
    for particle_id in range(1, len(instances) + 1):
        instance = instances[particle_id]
        cell = topology.cells[particle_id]
        data = topology.to_convex_cell_data(particle_id)
        target = _finite_float(
            instance["target_container_measure"], "target_container_measure"
        )
        offset = len(points)
        points.extend(tuple(float(value) for value in vertex) for vertex in data.vertices)
        per_face = {
            "particle_id": float(particle_id),
            "class_id": float(instance["class_id"]),
            "diameter_in": _finite_float(instance["diameter_in"], "diameter_in"),
            "container_relative_error": abs(cell.measure - target) / target,
            "container_measure": cell.measure,
            "target_container_measure": target,
        }
        for facet in data.facets:
            polygon = tuple(offset + int(index) for index in facet)
            count = len(polygon)
            polygons.setdefault(count, []).append(polygon)
            group = values.setdefault(count, {name: [] for name in names})
            for name in names:
                group[name].append(per_face[name])
    counts = sorted(polygons)
    mesh = meshio.Mesh(
        points=np.asarray(points, dtype=np.float64),
        cells=[
            ("polygon", np.asarray(polygons[count], dtype=np.int32))
            for count in counts
        ],
        cell_data={
            name: [
                np.asarray(
                    values[count][name],
                    dtype=(
                        np.int32
                        if name in {"particle_id", "class_id"}
                        else np.float64
                    ),
                )
                for count in counts
            ]
            for name in names
        },
    )
    vtu = outdir / "n1000_tessellation_before_reduction_faces.vtu"
    vtk = outdir / "n1000_tessellation_before_reduction_faces.vtk"
    meshio.write(vtu, mesh, binary=True)
    meshio.write(vtk, mesh, binary=True)
    return vtu, vtk, sum(len(items) for items in polygons.values())


def _write_paraview_files(
    outdir: Path,
    points: np.ndarray,
    triangles: np.ndarray,
    cell_values: Dict[str, np.ndarray],
) -> Tuple[Path, Path]:
    field_data = {
        "MATRIX": np.asarray([1, 2], dtype=np.int32),
        "PARTICLES": np.asarray([2, 2], dtype=np.int32),
        **{
            f"PARTICLE_CLASS_{index}": np.asarray([index, 2], dtype=np.int32)
            for index in range(1, len(CLASS_COLORS) + 1)
        },
    }
    return _write_surface_pair(
        outdir,
        "n1000_particles_surface",
        points,
        triangles,
        cell_values,
        field_data=field_data,
    )


def _write_matrix_outer_surface(outdir: Path, side: float) -> Path:
    points = np.asarray(
        [
            (x * side, y * side, z * side)
            for z in (0.0, 1.0)
            for y in (0.0, 1.0)
            for x in (0.0, 1.0)
        ],
        dtype=np.float64,
    )
    triangles = np.asarray(
        [
            (0, 2, 3), (0, 3, 1),
            (4, 5, 7), (4, 7, 6),
            (0, 1, 5), (0, 5, 4),
            (2, 6, 7), (2, 7, 3),
            (0, 4, 6), (0, 6, 2),
            (1, 3, 7), (1, 7, 5),
        ],
        dtype=np.int32,
    )
    path, _ = _write_surface_pair(
        outdir,
        "n1000_matrix_outer_surface",
        points,
        triangles,
        {"phase_id": np.ones(len(triangles), dtype=np.int32)},
        field_data={"MATRIX": np.asarray([1, 2], dtype=np.int32)},
    )
    return path


def _write_multiblock(outdir: Path, matrix: Path, particles: Path) -> Path:
    path = outdir / "n1000_matrix_and_particles.vtm"
    path.write_text(
        "<?xml version=\"1.0\"?>\n"
        "<VTKFile type=\"vtkMultiBlockDataSet\" version=\"1.0\" "
        "byte_order=\"LittleEndian\">\n"
        "  <vtkMultiBlockDataSet>\n"
        f"    <DataSet index=\"0\" name=\"MATRIX_outer_boundary\" file=\"{matrix.name}\"/>\n"
        f"    <DataSet index=\"1\" name=\"PARTICLES\" file=\"{particles.name}\"/>\n"
        "  </vtkMultiBlockDataSet>\n"
        "</VTKFile>\n",
        encoding="utf-8",
    )
    return path


def _pov_vector(values: Iterable[float]) -> str:
    return "<" + ",".join(format(float(value), ".9g") for value in values) + ">"


def _cube_edges(side: float) -> Sequence[Tuple[Tuple[float, ...], Tuple[float, ...]]]:
    vertices = [
        (x * side, y * side, z * side)
        for z in (0.0, 1.0)
        for y in (0.0, 1.0)
        for x in (0.0, 1.0)
    ]
    edges = []
    for first in range(8):
        for axis_bit in (1, 2, 4):
            second = first ^ axis_bit
            if first < second:
                edges.append((vertices[first], vertices[second]))
    return tuple(edges)


def _plane_intersection_polygon(
    vertices: np.ndarray,
    facets: Sequence[Sequence[int]],
    plane_z: float,
    tolerance: float,
) -> Tuple[Tuple[float, float], ...]:
    edges = {
        tuple(sorted((int(first), int(second))))
        for facet in facets
        for first, second in zip(facet, tuple(facet[1:]) + (facet[0],))
    }
    intersections: List[Tuple[float, float]] = []
    for first, second in edges:
        start = vertices[first]
        end = vertices[second]
        start_delta = float(start[2] - plane_z)
        end_delta = float(end[2] - plane_z)
        if abs(start_delta) <= tolerance:
            intersections.append((float(start[0]), float(start[1])))
        if abs(end_delta) <= tolerance:
            intersections.append((float(end[0]), float(end[1])))
        if start_delta * end_delta < -(tolerance * tolerance):
            fraction = (plane_z - float(start[2])) / float(end[2] - start[2])
            point = start + fraction * (end - start)
            intersections.append((float(point[0]), float(point[1])))
    unique: List[Tuple[float, float]] = []
    for point in intersections:
        if not any(math.dist(point, other) <= tolerance for other in unique):
            unique.append(point)
    if len(unique) < 3:
        return ()
    center_x = math.fsum(point[0] for point in unique) / len(unique)
    center_y = math.fsum(point[1] for point in unique) / len(unique)
    return tuple(
        sorted(
            unique,
            key=lambda point: math.atan2(point[1] - center_y, point[0] - center_x),
        )
    )


def _section_polygons(
    result_dir: Path, *, reduced: bool
) -> Tuple[List[Tuple[int, Tuple[Tuple[float, float], ...]]], float]:
    plan = json.loads((result_dir / "particle_plan.json").read_text(encoding="utf-8"))
    topology = load_tessellation(
        result_dir / "container_tessellation.tess", tolerance=1.0e-9
    )
    instances = {
        int(item["particle_id"]): item for item in plan["instances"]
    }
    shapes = None
    shapes_path = result_dir / "particle_shapes.json"
    if reduced and shapes_path.is_file():
        shape_document = json.loads(shapes_path.read_text(encoding="utf-8"))
        shapes = {
            int(item["particle_id"]): item
            for item in shape_document["particles"]
        }
    side = _finite_float(plan["domain_side_length"], "domain_side_length")
    plane_z = side / 2.0
    polygons: List[Tuple[int, Tuple[Tuple[float, float], ...]]] = []
    for particle_id in range(1, len(instances) + 1):
        cell = topology.cells[particle_id]
        data = topology.to_convex_cell_data(particle_id)
        vertices = np.asarray(data.vertices, dtype=np.float64)
        facets = data.facets
        if shapes is not None:
            vertices = np.asarray(shapes[particle_id]["vertices"], dtype=np.float64)
            facets = tuple(
                tuple(int(value) for value in facet)
                for facet in shapes[particle_id]["facets"]
            )
        elif reduced:
            target = _finite_float(
                instances[particle_id]["target_particle_measure"],
                "target_particle_measure",
            )
            scale = (target / cell.measure) ** (1.0 / 3.0)
            center = np.asarray(cell.centroid, dtype=np.float64)
            vertices = center + scale * (vertices - center)
        polygon = _plane_intersection_polygon(
            vertices, facets, plane_z, side * 1.0e-10
        )
        if polygon:
            polygons.append((int(instances[particle_id]["class_id"]), polygon))
    return polygons, side


def _section_equivalent_diameter(
    polygon: Sequence[Tuple[float, float]],
) -> float:
    area = 0.5 * abs(
        math.fsum(
            polygon[index][0] * polygon[(index + 1) % len(polygon)][1]
            - polygon[(index + 1) % len(polygon)][0] * polygon[index][1]
            for index in range(len(polygon))
        )
    )
    return math.sqrt(4.0 * area / math.pi)


def _section_minimum_width(
    polygon: Sequence[Tuple[float, float]],
) -> float:
    widths: List[float] = []
    for index, start in enumerate(polygon):
        end = polygon[(index + 1) % len(polygon)]
        direction = (end[0] - start[0], end[1] - start[1])
        length = math.hypot(*direction)
        normal = (-direction[1] / length, direction[0] / length)
        projections = tuple(_dot_2d(point, normal) for point in polygon)
        widths.append(max(projections) - min(projections))
    return min(widths)


def _dot_2d(first: Tuple[float, float], second: Tuple[float, float]) -> float:
    return first[0] * second[0] + first[1] * second[1]


def _write_section_scene(
    path: Path,
    *,
    polygons: Sequence[Tuple[int, Tuple[Tuple[float, float], ...]]],
    side: float,
    matrix_visible: bool,
) -> None:
    matrix_color = (
        "<0.70,0.75,0.79>" if matrix_visible else "<0.94,0.95,0.96>"
    )
    lines = [
        "#version 3.7;",
        "global_settings { assumed_gamma 1.0 ambient_light rgb <1,1,1> }",
        "background { color srgb <0.975,0.98,0.985> }",
        "camera {",
        "  orthographic",
        f"  location {_pov_vector((0.5 * side, 0.5 * side, 3.0 * side))}",
        f"  look_at {_pov_vector((0.5 * side, 0.5 * side, 0.0))}",
        "  sky <0,1,0>",
        "  right x*image_width/image_height",
        "  angle 23",
        "}",
        "box { <0,0,-0.01>, "
        + _pov_vector((side, side, 0.0))
        + f" pigment {{ color srgb {matrix_color} }} finish {{ ambient 1 diffuse 0 }} }}",
    ]
    polygon_z = side * 0.003
    edge_z = side * 0.006
    edge_radius = side / 900.0
    for class_id, polygon in polygons:
        color = CLASS_COLORS[class_id - 1]
        vectors = [
            _pov_vector((point[0], point[1], polygon_z))
            for point in (*polygon, polygon[0])
        ]
        lines.append(
            f"polygon {{ {len(vectors)}, "
            + ", ".join(vectors)
            + " pigment { color srgb "
            + _pov_vector(color)
            + " } finish { ambient 1 diffuse 0 } }"
        )
        polygon_edges = tuple(zip(polygon, (*polygon[1:], polygon[0])))
        local_edge_radius = min(
            edge_radius,
            min(math.dist(first, second) for first, second in polygon_edges) / 10.0,
        )
        for first, second in polygon_edges:
            lines.append(
                "cylinder { "
                + _pov_vector((first[0], first[1], edge_z))
                + ", "
                + _pov_vector((second[0], second[1], edge_z))
                + f", {local_edge_radius:.9g} pigment {{ color srgb <0.10,0.12,0.15> }} "
                + "finish { ambient 1 diffuse 0 } }"
            )
    border_radius = side / 500.0
    corners = ((0.0, 0.0), (side, 0.0), (side, side), (0.0, side))
    for first, second in zip(corners, (*corners[1:], corners[0])):
        lines.append(
            "cylinder { "
            + _pov_vector((first[0], first[1], edge_z * 1.5))
            + ", "
            + _pov_vector((second[0], second[1], edge_z * 1.5))
            + f", {border_radius:.9g} pigment {{ color srgb <0.05,0.06,0.08> }} "
            + "finish { ambient 1 diffuse 0 } }"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_pov_scene(
    path: Path,
    *,
    points: np.ndarray,
    triangles: np.ndarray,
    class_ids: np.ndarray,
    particle_ids: np.ndarray,
    centers: Dict[int, Tuple[float, ...]],
    side: float,
    cutaway: bool,
    matrix_shell: bool = False,
) -> None:
    included = np.ones(len(triangles), dtype=bool)
    if cutaway:
        included = np.asarray(
            [
                not (
                    centers[int(particle_id)][0] > side * 0.50
                    and centers[int(particle_id)][1] < side * 0.50
                )
                for particle_id in particle_ids
            ],
            dtype=bool,
        )
    selected_triangles = triangles[included]
    selected_classes = class_ids[included]
    lines = [
        "#version 3.7;",
        "global_settings { assumed_gamma 1.0 ambient_light rgb <0.22,0.22,0.22> }",
        "background { color srgb <0.975,0.98,0.985> }",
        "camera {",
        "  orthographic",
        f"  location {_pov_vector((2.15 * side, -2.20 * side, 1.75 * side))}",
        f"  look_at {_pov_vector((0.50 * side, 0.50 * side, 0.48 * side))}",
        "  sky <0,0,1>",
        "  right x*image_width/image_height",
        "  angle 38",
        "}",
        f"light_source {{ {_pov_vector((2.8 * side, -2.5 * side, 3.5 * side))} color rgb <1,1,1> }}",
        f"light_source {{ {_pov_vector((-1.5 * side, 1.8 * side, 2.0 * side))} color rgb <0.45,0.48,0.55> }}",
    ]
    if matrix_shell:
        lines.append(
            "box { <0,0,0>, "
            + _pov_vector((side, side, side))
            + " hollow texture { pigment { color srgbt <0.48,0.61,0.70,0.82> } "
            + "finish { diffuse 0.55 specular 0.08 } } }"
        )
    lines.extend(["mesh2 {", f"  vertex_vectors {{ {len(points)},"])
    lines.extend(
        "    " + _pov_vector(point) + ("," if index + 1 < len(points) else "")
        for index, point in enumerate(points)
    )
    lines.extend(
        [
            "  }",
            f"  texture_list {{ {len(CLASS_COLORS)},",
        ]
    )
    for index, color in enumerate(CLASS_COLORS):
        suffix = "," if index + 1 < len(CLASS_COLORS) else ""
        lines.append(
            "    texture { pigment { color srgb "
            + _pov_vector(color)
            + " } finish { diffuse 0.78 specular 0.18 roughness 0.045 } }"
            + suffix
        )
    lines.extend(["  }", f"  face_indices {{ {len(selected_triangles)},"])
    for index, (triangle, class_id) in enumerate(
        zip(selected_triangles, selected_classes)
    ):
        suffix = "," if index + 1 < len(selected_triangles) else ""
        lines.append(
            f"    <{triangle[0]},{triangle[1]},{triangle[2]}>,{int(class_id) - 1}{suffix}"
        )
    lines.extend(["  }", "}"])
    radius = side / 550.0
    for first, second in _cube_edges(side):
        lines.append(
            "cylinder { "
            + _pov_vector(first)
            + ", "
            + _pov_vector(second)
            + f", {radius:.9g} pigment {{ color srgb <0.12,0.14,0.18> }} "
            + "finish { diffuse 0.7 } }"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _render(scene: Path, output: Path, width: int, height: int) -> None:
    povray = shutil.which("povray")
    if povray is None:
        raise RuntimeError("no se encontró POV-Ray para generar PNG")
    completed = subprocess.run(
        [
            povray,
            f"+I{scene}",
            f"+O{output}",
            f"+W{width}",
            f"+H{height}",
            "+FN",
            "+Q9",
            "+A0.2",
            "+R3",
            "-D",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    (output.with_suffix(".log")).write_text(completed.stdout, encoding="utf-8")
    if completed.returncode != 0 or not output.is_file():
        tail = "\n".join(completed.stdout.splitlines()[-30:])
        raise RuntimeError(f"POV-Ray no generó {output.name}:\n{tail}")


def _render_neper_tessellation(
    result_dir: Path, outdir: Path, width: int, height: int
) -> Path:
    neper = shutil.which("neper")
    if neper is None:
        local_neper = REPOSITORY_ROOT / ".venv" / "bin" / "neper"
        neper = str(local_neper) if local_neper.is_file() else None
    if neper is None:
        raise RuntimeError("no se encontró Neper para visualizar la teselación")
    stem = "n1000_tessellation_before_reduction"
    completed = subprocess.run(
        [
            neper,
            "--rcfile",
            "none",
            "-V",
            str((result_dir / "container_tessellation.tess").resolve()),
            "-datacellcol",
            "id",
            "-imagesize",
            f"{width}:{height}",
            "-print",
            stem,
        ],
        cwd=str(outdir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    output = outdir / f"{stem}.png"
    (outdir / f"{stem}.log").write_text(completed.stdout, encoding="utf-8")
    if completed.returncode != 0 or not output.is_file():
        tail = "\n".join(completed.stdout.splitlines()[-30:])
        raise RuntimeError(f"Neper no generó {output.name}:\n{tail}")
    return output


def main() -> int:
    args = _arguments()
    result_dir = args.result_dir.expanduser().resolve()
    outdir = args.outdir.expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    geometry_report = json.loads(
        (result_dir / "particle_geometry_report.json").read_text(encoding="utf-8")
    )
    points, triangles, values, centers, side = _particle_surface_arrays(result_dir)
    vtu, vtk = _write_paraview_files(outdir, points, triangles, values)
    face_vtu, face_vtk, face_count = _write_face_preserving_particles(
        result_dir, outdir
    )
    container_points, container_triangles, container_values = (
        _container_surface_arrays(result_dir)
    )
    container_vtu, container_vtk = _write_surface_pair(
        outdir,
        "n1000_tessellation_before_reduction",
        container_points,
        container_triangles,
        container_values,
    )
    container_face_vtu, container_face_vtk, container_face_count = (
        _write_face_preserving_containers(result_dir, outdir)
    )
    matrix_vtu = _write_matrix_outer_surface(outdir, side)
    multiblock = _write_multiblock(outdir, matrix_vtu, face_vtu)
    scenes = []
    for stem, cutaway, matrix_shell in (
        ("n1000_particles_full", False, False),
        ("n1000_particles_cutaway", True, False),
        ("n1000_matrix_and_particles_3d", False, True),
    ):
        scene = outdir / f"{stem}.pov"
        _write_pov_scene(
            scene,
            points=points,
            triangles=triangles,
            class_ids=values["class_id"],
            particle_ids=values["particle_id"],
            centers=centers,
            side=side,
            cutaway=cutaway,
            matrix_shell=matrix_shell,
        )
        scenes.append(scene)
        if args.render_png:
            _render(
                scene,
                outdir / f"{stem}.png",
                args.image_width,
                args.image_height,
            )
    reduced_section, section_side = _section_polygons(result_dir, reduced=True)
    container_section, _ = _section_polygons(result_dir, reduced=False)
    plan = json.loads((result_dir / "particle_plan.json").read_text(encoding="utf-8"))
    minimum_diameter = min(
        _finite_float(item["diameter_in"], "diameter_in")
        for item in plan["gradation_classes"]
    )
    representative_section_threshold = 0.5 * minimum_diameter
    representative_section_width = 0.25 * minimum_diameter
    representative_section = tuple(
        item
        for item in reduced_section
        if _section_equivalent_diameter(item[1])
        >= representative_section_threshold
        and _section_minimum_width(item[1]) >= representative_section_width
    )
    section_scenes = []
    for name, polygons, matrix_visible in (
        ("matrix_and_particles_section", reduced_section, True),
        (
            "matrix_and_particles_section_representative",
            representative_section,
            True,
        ),
        ("tessellation_before_reduction_section", container_section, False),
    ):
        scene = outdir / f"n1000_{name}.pov"
        _write_section_scene(
            scene,
            polygons=polygons,
            side=section_side,
            matrix_visible=matrix_visible,
        )
        section_scenes.append(scene)
        if args.render_png:
            _render(scene, outdir / f"n1000_{name}.png", 1200, 1200)
    neper_png = None
    if args.render_png:
        neper_png = _render_neper_tessellation(
            result_dir, outdir, args.image_width, args.image_height
        )
    manifest = {
        "source_result": str(result_dir),
        "particle_geometry_source": (
            "particle_shapes.json"
            if (result_dir / "particle_shapes.json").is_file()
            else "homothety reconstructed from container_tessellation.tess"
        ),
        "feature_regularization": geometry_report.get("feature_regularization"),
        "representative_section_minimum_equivalent_diameter_in": (
            representative_section_threshold
        ),
        "representative_section_particle_count": len(representative_section),
        "representative_section_minimum_width_in": representative_section_width,
        "particle_count": len(centers),
        "point_count": len(points),
        "triangle_count": len(triangles),
        "polygonal_face_count": face_count,
        "container_polygonal_face_count": container_face_count,
        "domain_side_length_in": side,
        "paraview_files": [
            multiblock.name,
            matrix_vtu.name,
            vtu.name,
            vtk.name,
            face_vtu.name,
            face_vtk.name,
            container_vtu.name,
            container_vtk.name,
            container_face_vtu.name,
            container_face_vtk.name,
        ],
        "pov_scenes": [path.name for path in (*scenes, *section_scenes)],
        "png_files": [
            f"{stem}.png"
            for stem in (
                "n1000_particles_full",
                "n1000_particles_cutaway",
                "n1000_matrix_and_particles_3d",
            )
        ]
        + [
            "n1000_matrix_and_particles_section.png",
            "n1000_matrix_and_particles_section_representative.png",
            "n1000_tessellation_before_reduction_section.png",
            neper_png.name,
        ]
        if args.render_png
        else [],
        "cell_data": sorted(values),
    }
    (outdir / "visualization_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
