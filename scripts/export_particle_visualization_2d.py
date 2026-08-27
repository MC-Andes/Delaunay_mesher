#!/usr/bin/env python3
"""Exporta un resultado partícula-matriz 2D a PNG y ParaView."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Dict, List, Sequence, Tuple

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
        description="Exporta partículas, matriz y teselación previa de un resultado 2D."
    )
    parser.add_argument("--result-dir", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--render-png", action="store_true")
    parser.add_argument("--image-size", type=int, default=1200)
    return parser.parse_args()


def _finite_float(value: object, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} no es finito")
    return result


def _polygon_mesh(
    polygons: Sequence[Sequence[Sequence[float]]],
    cell_values: Dict[str, Sequence[float]],
) -> meshio.Mesh:
    if any(len(values) != len(polygons) for values in cell_values.values()):
        raise ValueError("los datos de celda no coinciden con los polígonos")
    points: List[Tuple[float, float, float]] = []
    groups: Dict[int, List[Tuple[int, ...]]] = {}
    grouped_values: Dict[int, Dict[str, List[float]]] = {}
    for index, polygon in enumerate(polygons):
        offset = len(points)
        vertices = [tuple(float(value) for value in point) for point in polygon]
        points.extend((point[0], point[1], 0.0) for point in vertices)
        count = len(vertices)
        groups.setdefault(count, []).append(
            tuple(offset + local_index for local_index in range(count))
        )
        values = grouped_values.setdefault(
            count, {name: [] for name in cell_values}
        )
        for name, data in cell_values.items():
            values[name].append(data[index])
    counts = sorted(groups)
    integer_names = {
        "phase_id",
        "particle_id",
        "class_id",
        "feature_regularized",
        "regularization_operation_count",
    }
    return meshio.Mesh(
        points=np.asarray(points, dtype=np.float64),
        cells=[
            ("polygon", np.asarray(groups[count], dtype=np.int32))
            for count in counts
        ],
        cell_data={
            name: [
                np.asarray(
                    grouped_values[count][name],
                    dtype=np.int32 if name in integer_names else np.float64,
                )
                for count in counts
            ]
            for name in cell_values
        },
    )


def _write_pair(path: Path, mesh: meshio.Mesh) -> Tuple[Path, Path]:
    vtu = path.with_suffix(".vtu")
    vtk = path.with_suffix(".vtk")
    meshio.write(vtu, mesh, binary=True)
    meshio.write(vtk, mesh, binary=True)
    return vtu, vtk


def _pov_vector(point: Sequence[float], z: float) -> str:
    return f"<{point[0]:.12g},{point[1]:.12g},{z:.12g}>"


def _write_scene(
    path: Path,
    polygons: Sequence[Sequence[Sequence[float]]],
    class_ids: Sequence[int],
    side: float,
    *,
    matrix_visible: bool,
) -> None:
    if len(polygons) != len(class_ids):
        raise ValueError("los colores no coinciden con los polígonos")
    margin = side * 0.035
    radius = side / 850.0
    lines = [
        "#version 3.7;",
        "global_settings { assumed_gamma 1.0 ambient_light rgb <1,1,1> }",
        "background { color srgb <0.965,0.97,0.975> }",
        "camera {",
        f"  orthographic location <{side / 2:.12g},{side / 2:.12g},{-3 * side:.12g}>",
        f"  look_at <{side / 2:.12g},{side / 2:.12g},0>",
        f"  right <{side + 2 * margin:.12g},0,0>",
        f"  up <0,{side + 2 * margin:.12g},0>",
        "}",
        "light_source { <0,0,-10> color rgb <1,1,1> parallel point_at <0,0,0> }",
    ]
    if matrix_visible:
        square = ((0.0, 0.0), (side, 0.0), (side, side), (0.0, side))
        points = ", ".join(_pov_vector(point, 0.01) for point in (*square, square[0]))
        lines.append(
            f"polygon {{ 5, {points} pigment {{ color srgb <0.70,0.75,0.79> }} "
            "finish { ambient 0.75 diffuse 0.25 } }"
        )
    for polygon, class_id in zip(polygons, class_ids):
        color = CLASS_COLORS[int(class_id) - 1]
        points = ", ".join(
            _pov_vector(point, 0.0) for point in (*polygon, polygon[0])
        )
        lines.append(
            f"polygon {{ {len(polygon) + 1}, {points} pigment {{ color srgb "
            f"<{color[0]},{color[1]},{color[2]}> }} "
            "finish { ambient 0.78 diffuse 0.22 } }"
        )
        for first, second in zip(polygon, (*polygon[1:], polygon[0])):
            lines.append(
                f"cylinder {{ {_pov_vector(first, -0.002)}, "
                f"{_pov_vector(second, -0.002)}, {radius:.12g} "
                "pigment { color srgb <0.06,0.07,0.08> } finish { ambient 1 } }"
            )
    boundary = ((0.0, 0.0), (side, 0.0), (side, side), (0.0, side))
    for first, second in zip(boundary, (*boundary[1:], boundary[0])):
        lines.append(
            f"cylinder {{ {_pov_vector(first, -0.004)}, "
            f"{_pov_vector(second, -0.004)}, {2 * radius:.12g} "
            "pigment { color srgb <0.03,0.04,0.05> } finish { ambient 1 } }"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _render(scene: Path, output: Path, size: int) -> None:
    povray = shutil.which("povray")
    if povray is None:
        raise RuntimeError("no se encontró POV-Ray para generar PNG")
    completed = subprocess.run(
        [
            povray,
            f"+I{scene}",
            f"+O{output}",
            f"+W{size}",
            f"+H{size}",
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
    output.with_suffix(".log").write_text(completed.stdout, encoding="utf-8")
    if completed.returncode != 0 or not output.is_file():
        tail = "\n".join(completed.stdout.splitlines()[-30:])
        raise RuntimeError(f"POV-Ray no generó {output.name}:\n{tail}")


def main() -> int:
    args = _arguments()
    result_dir = args.result_dir.expanduser().resolve()
    outdir = args.outdir.expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    plan = json.loads((result_dir / "particle_plan.json").read_text(encoding="utf-8"))
    shapes_document = json.loads(
        (result_dir / "particle_shapes.json").read_text(encoding="utf-8")
    )
    geometry_report = json.loads(
        (result_dir / "particle_geometry_report.json").read_text(encoding="utf-8")
    )
    if int(plan["spatial_dimension"]) != 2 or int(shapes_document["dimension"]) != 2:
        raise ValueError("el resultado no es bidimensional")
    topology = load_tessellation(
        result_dir / "container_tessellation.tess", tolerance=1.0e-9
    )
    instances = {int(item["particle_id"]): item for item in plan["instances"]}
    shapes = {int(item["particle_id"]): item for item in shapes_document["particles"]}
    reports = {
        int(item["particle_id"]): item for item in geometry_report["particles"]
    }
    particle_ids = list(range(1, int(plan["particle_count"]) + 1))
    expected_ids = set(particle_ids)
    if any(
        identifiers != expected_ids
        for identifiers in (set(topology.cells), set(instances), set(shapes), set(reports))
    ):
        raise ValueError("los IDs de las partículas no coinciden")

    particle_polygons = [shapes[index]["vertices"] for index in particle_ids]
    class_ids = [int(instances[index]["class_id"]) for index in particle_ids]
    particle_values = {
        "phase_id": [2] * len(particle_ids),
        "particle_id": particle_ids,
        "class_id": class_ids,
        "diameter_in": [instances[index]["diameter_in"] for index in particle_ids],
        "homothety_factor": [
            reports[index]["homothety_factor"] for index in particle_ids
        ],
        "feature_regularized": [
            int(shapes[index]["feature_regularized"]) for index in particle_ids
        ],
        "regularization_operation_count": [
            shapes[index]["regularization_operation_count"] for index in particle_ids
        ],
        "minimum_feature_size_in": [
            shapes[index]["minimum_feature_size_in"] for index in particle_ids
        ],
        "original_minimum_edge_length_in": [
            shapes[index]["original_minimum_edge_length_in"] for index in particle_ids
        ],
        "minimum_edge_length_in": [
            shapes[index]["minimum_edge_length_in"] for index in particle_ids
        ],
    }
    particle_vtu, particle_vtk = _write_pair(
        outdir / "n50_particles_faces",
        _polygon_mesh(particle_polygons, particle_values),
    )

    container_polygons = [
        topology.to_convex_cell_data(index).vertices for index in particle_ids
    ]
    container_values = {
        "particle_id": particle_ids,
        "class_id": class_ids,
        "diameter_in": [instances[index]["diameter_in"] for index in particle_ids],
        "container_measure": [topology.cells[index].measure for index in particle_ids],
        "target_container_measure": [
            instances[index]["target_container_measure"] for index in particle_ids
        ],
    }
    container_vtu, container_vtk = _write_pair(
        outdir / "n50_tessellation_before_reduction_faces",
        _polygon_mesh(container_polygons, container_values),
    )
    side = _finite_float(plan["domain_side_length"], "domain_side_length")
    matrix_vtu, _ = _write_pair(
        outdir / "n50_matrix_background",
        _polygon_mesh(
            [[(0.0, 0.0), (side, 0.0), (side, side), (0.0, side)]],
            {"phase_id": [1]},
        ),
    )
    multiblock = outdir / "n50_matrix_and_particles.vtm"
    multiblock.write_text(
        "<?xml version=\"1.0\"?>\n"
        '<VTKFile type="vtkMultiBlockDataSet" version="1.0" byte_order="LittleEndian">\n'
        "  <vtkMultiBlockDataSet>\n"
        f'    <DataSet index="0" name="MATRIX" file="{matrix_vtu.name}"/>\n'
        f'    <DataSet index="1" name="PARTICLES" file="{particle_vtu.name}"/>\n'
        "  </vtkMultiBlockDataSet>\n"
        "</VTKFile>\n",
        encoding="utf-8",
    )

    scenes = []
    for stem, polygons, ids, matrix_visible in (
        ("n50_matrix_and_particles_2d", particle_polygons, class_ids, True),
        ("n50_particles_2d", particle_polygons, class_ids, False),
        (
            "n50_tessellation_before_reduction_2d",
            container_polygons,
            class_ids,
            False,
        ),
    ):
        scene = outdir / f"{stem}.pov"
        _write_scene(
            scene,
            polygons,
            ids,
            side,
            matrix_visible=matrix_visible,
        )
        scenes.append(scene)
        if args.render_png:
            _render(scene, outdir / f"{stem}.png", args.image_size)

    manifest = {
        "source_result": str(result_dir),
        "particle_count": len(particle_ids),
        "domain_side_length_in": side,
        "feature_regularization": geometry_report["feature_regularization"],
        "paraview_files": [
            multiblock.name,
            matrix_vtu.name,
            particle_vtu.name,
            particle_vtk.name,
            container_vtu.name,
            container_vtk.name,
        ],
        "png_files": [f"{scene.stem}.png" for scene in scenes]
        if args.render_png
        else [],
        "cell_data": sorted(particle_values),
    }
    (outdir / "visualization_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
