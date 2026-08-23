#!/usr/bin/env python3
"""Generacion y validacion de una teselacion poliedrica 3D para FEM.

El flujo usa Neper para construir y regularizar la teselacion dentro de un
cuboide. A partir de una misma geometria genera dos mallas alternativas:

1. Neper ``-M`` (reglas de mallado y multimeshing de Neper).
2. Gmsh sobre cada volumen del ``.geo``, conservando una unica triangulacion
   superficial conformante para todas las interfaces.

No se asignan fases ni propiedades de material. Cada celda conserva un grupo
fisico independiente para permitir el posprocesamiento posterior.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import DefaultDict, Dict, List, Sequence, Set, Tuple

import gmsh as gmsh_api
import meshio
import numpy as np


TETRA_NODE_COUNT = {4: 4, 11: 10}  # Tipos Gmsh: tetra lineal/cuadratico.


# -----------------------------------------------------------------------------
# Estructuras de datos y utilidades generales
# -----------------------------------------------------------------------------


class PipelineError(RuntimeError):
    """Error controlado del flujo geometrico o de mallado."""


@dataclass
class MeshData:
    """Parte tetraedrica de un archivo MSH 2.2 ASCII."""

    node_ids: np.ndarray
    points: np.ndarray
    element_ids: np.ndarray
    gmsh_element_type: int
    connectivity_ids: np.ndarray
    connectivity: np.ndarray
    physical_ids: np.ndarray
    total_element_count: int

    @property
    def corner_connectivity(self) -> np.ndarray:
        return self.connectivity[:, :4]


@dataclass(frozen=True)
class BoundaryElement:
    """Elemento 0D/1D/2D de la malla superficial compartida."""

    element_id: int
    element_type: int
    geometrical_id: int
    nodes: Tuple[int, ...]


@dataclass
class GeoTopology:
    """Cierre topologico necesario para aislar un volumen del GEO de Neper."""

    source_lines: List[str]
    surfaces_by_cell: Dict[int, List[int]]
    curves_by_surface: Dict[int, List[int]]
    points_by_curve: Dict[int, List[int]]


def runtime_environment() -> Dict[str, str]:
    """Entorno de ejecucion que prioriza los binarios del Python activo."""

    env = os.environ.copy()
    env_bin = str(Path(sys.prefix) / "bin")
    env["PATH"] = env_bin + os.pathsep + env.get("PATH", "")
    return env


def find_executable(name: str) -> Path:
    """Localiza un binario, priorizando el entorno virtual activo."""

    local = Path(sys.prefix) / "bin" / name
    if local.is_file() and os.access(local, os.X_OK):
        return local

    found = shutil.which(name, path=runtime_environment()["PATH"])
    if found:
        return Path(found).resolve()

    raise PipelineError(
        f"No se encontro '{name}'. Ejecute primero: scripts/setup_environment.sh"
    )


def tool_version(executable: Path) -> str:
    completed = subprocess.run(
        [str(executable), "--version"],
        env=runtime_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    return lines[-1] if lines else "desconocida"


def run_command(command: Sequence[str], cwd: Path, log_file: Path) -> None:
    """Ejecuta un comando, guarda su salida completa y propaga errores utiles."""

    print(f"Ejecutando: {shlex.join([str(item) for item in command])}")
    completed = subprocess.run(
        [str(item) for item in command],
        cwd=str(cwd),
        env=runtime_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    header = f"$ {shlex.join([str(item) for item in command])}\n\n"
    log_file.write_text(header + completed.stdout, encoding="utf-8")

    if completed.returncode != 0:
        tail = "\n".join(completed.stdout.splitlines()[-35:])
        raise PipelineError(
            f"El comando fallo con codigo {completed.returncode}. "
            f"Registro: {log_file}\n{tail}"
        )
    print(f"  OK. Registro: {log_file.name}")


def automatic_mesh_size(dimensions: Tuple[float, float, float], cells: int) -> float:
    """Longitud objetivo comparable a ``rcl=1`` de Neper.

    Se usa 40 % del diametro de la esfera de volumen medio por celda. Esto
    suele producir del orden de 100 tetraedros por celda, suficiente para una
    prueba de integridad sin generar una malla excesivamente grande.
    """

    domain_volume = math.prod(dimensions)
    equivalent_diameter = (6.0 * domain_volume / (math.pi * cells)) ** (1.0 / 3.0)
    return 0.4 * equivalent_diameter


def regular_grid_shape(
    dimensions: Tuple[float, float, float], cells: int
) -> Tuple[int, int, int]:
    """Factoriza las celdas buscando poliedros con la menor anisotropia.

    Neper acepta ``cube(nx,ny,nz)`` para construir una particion regular. Se
    prueban todas las ternas enteras cuyo producto es ``cells`` y se elige la
    que deja las longitudes LX/nx, LY/ny y LZ/nz lo mas parecidas posible.
    Incluso para un numero primo existe la solucion 1 x 1 x cells, aunque en
    ese caso conviene revisar la relacion de aspecto de la malla.
    """

    if cells < 1:
        raise ValueError("El numero de celdas debe ser positivo")

    best_shape: Tuple[int, int, int] | None = None
    best_score: Tuple[float, float] | None = None
    for nx in range(1, cells + 1):
        if cells % nx:
            continue
        remaining = cells // nx
        for ny in range(1, remaining + 1):
            if remaining % ny:
                continue
            nz = remaining // ny
            sizes = (
                dimensions[0] / nx,
                dimensions[1] / ny,
                dimensions[2] / nz,
            )
            logarithms = tuple(math.log(value) for value in sizes)
            logarithmic_mean = sum(logarithms) / 3.0
            score = (
                max(sizes) / min(sizes),
                sum((value - logarithmic_mean) ** 2 for value in logarithms),
            )
            if best_score is None or score < best_score:
                best_shape = (nx, ny, nz)
                best_score = score

    if best_shape is None:  # Solo es posible si ``cells`` no es positivo.
        raise ValueError("No se pudo factorizar el numero de celdas")
    return best_shape


def morphology_arguments(
    morphology: str,
    dimensions: Tuple[float, float, float],
    cells: int,
) -> List[str]:
    # ``constrained`` crea cuboides congruentes y se conserva solo como caso de
    # referencia. ``irregular`` se construye en dos etapas dentro de
    # ``generate_tessellation`` porque necesita semillas propias y una busqueda
    # corta de regularizacion.
    if morphology == "constrained":
        nx, ny, nz = regular_grid_shape(dimensions, cells)
        return ["-morpho", f"cube({nx},{ny},{nz})"]
    if morphology == "voronoi":
        return ["-morpho", "voronoi"]
    if morphology == "uniform":
        return [
            "-morpho",
            "diameq:dirac(1)",
            "-morphooptidof",
            "x,y,z,w",
            "-morphooptistop",
            "val<1e-4||iter>=5000",
        ]
    raise PipelineError(f"Morfologia no soportada: {morphology}")


def tessellation_3d_irregularity_report(
    tessellation_file: Path,
    minimum_non_axis_faces: int = 3,
    minimum_non_axis_fraction: float = 0.35,
    minimum_edge_length_coefficient_of_variation: float = 0.15,
) -> Dict[str, object]:
    """Verifica que cada celda tenga una geometria arbitraria en 3D.

    Una cara se considera inclinada si su normal no coincide, dentro de cinco
    grados, con ninguno de los ejes cartesianos. Esto rechaza cubos, capas y
    prismas extruidos aunque sus bases sean irregulares.
    """

    lines = tessellation_file.read_text(encoding="utf-8").splitlines()

    def section(name: str) -> int:
        try:
            return next(
                index for index, line in enumerate(lines) if line.strip() == name
            )
        except StopIteration as exc:
            raise PipelineError(
                f"Falta la seccion {name} en {tessellation_file}"
            ) from exc

    vertex_start = section("**vertex")
    vertex_count = int(lines[vertex_start + 1].strip())
    vertices: Dict[int, np.ndarray] = {}
    for line in lines[vertex_start + 2 : vertex_start + 2 + vertex_count]:
        fields = line.split()
        vertices[int(fields[0])] = np.asarray(
            [float(value) for value in fields[1:4]], dtype=float
        )

    edge_start = section("**edge")
    edge_count = int(lines[edge_start + 1].strip())
    edges: Dict[int, Tuple[int, int]] = {}
    for line in lines[edge_start + 2 : edge_start + 2 + edge_count]:
        fields = line.split()
        edges[int(fields[0])] = (int(fields[1]), int(fields[2]))

    face_start = section("**face")
    face_count = int(lines[face_start + 1].strip())
    face_is_inclined: Dict[int, bool] = {}
    face_edges: Dict[int, List[int]] = {}
    cursor = face_start + 2
    axis_alignment_limit = math.cos(math.radians(5.0))
    for _ in range(face_count):
        face_id = int(lines[cursor].split()[0])
        edge_fields = lines[cursor + 1].split()
        edge_quantity = int(edge_fields[0])
        face_edges[face_id] = [
            abs(int(value)) for value in edge_fields[1 : 1 + edge_quantity]
        ]
        equation = [float(value) for value in lines[cursor + 2].split()]
        normal = np.abs(np.asarray(equation[1:4], dtype=float))
        face_is_inclined[face_id] = float(np.max(normal)) < axis_alignment_limit
        cursor += 4

    polyhedron_start = section("**polyhedron")
    polyhedron_count = int(lines[polyhedron_start + 1].strip())
    cell_metrics: List[Dict[str, object]] = []
    failed: List[int] = []
    for line in lines[
        polyhedron_start + 2 : polyhedron_start + 2 + polyhedron_count
    ]:
        fields = line.split()
        cell_id = int(fields[0])
        face_quantity = int(fields[1])
        face_ids = [abs(int(value)) for value in fields[2 : 2 + face_quantity]]
        inclined = sum(face_is_inclined[face_id] for face_id in face_ids)
        fraction = inclined / face_quantity
        cell_edge_ids = {
            edge_id for face_id in face_ids for edge_id in face_edges[face_id]
        }
        edge_lengths = np.asarray(
            [
                np.linalg.norm(
                    vertices[edges[edge_id][0]] - vertices[edges[edge_id][1]]
                )
                for edge_id in cell_edge_ids
            ]
        )
        edge_length_variation = float(
            np.std(edge_lengths) / np.mean(edge_lengths)
        )
        valid = (
            inclined >= minimum_non_axis_faces
            and fraction >= minimum_non_axis_fraction
            and edge_length_variation
            >= minimum_edge_length_coefficient_of_variation
        )
        if not valid:
            failed.append(cell_id)
        cell_metrics.append(
            {
                "cell_id": cell_id,
                "face_count": face_quantity,
                "non_axis_aligned_face_count": inclined,
                "non_axis_aligned_face_fraction": fraction,
                "edge_length_coefficient_of_variation": edge_length_variation,
                "valid": valid,
            }
        )

    inclined_counts = [
        int(item["non_axis_aligned_face_count"]) for item in cell_metrics
    ]
    inclined_fractions = [
        float(item["non_axis_aligned_face_fraction"]) for item in cell_metrics
    ]
    edge_length_variations = [
        float(item["edge_length_coefficient_of_variation"])
        for item in cell_metrics
    ]
    return {
        "valid": not failed,
        "definition": (
            "caras inclinadas en 3D y variacion de longitudes de arista por celda"
        ),
        "minimum_non_axis_aligned_faces": minimum_non_axis_faces,
        "minimum_non_axis_aligned_fraction": minimum_non_axis_fraction,
        "minimum_edge_length_coefficient_of_variation": (
            minimum_edge_length_coefficient_of_variation
        ),
        "minimum_observed_non_axis_aligned_faces": min(inclined_counts),
        "minimum_observed_non_axis_aligned_fraction": min(inclined_fractions),
        "minimum_observed_edge_length_coefficient_of_variation": min(
            edge_length_variations
        ),
        "failed_cell_ids": failed,
        "cells": cell_metrics,
    }


# Generacion de la teselacion y primera ruta de mallado: Neper
# -----------------------------------------------------------------------------


def generate_tessellation(
    neper: Path,
    outdir: Path,
    dimensions: Tuple[float, float, float],
    cells: int,
    seed: int,
    morphology: str,
    regularize: bool,
    face_mode: str = "minimize",
    min_faces: int = 5,
    max_faces: int = 10,
    max_volume_difference: float = 0.05,
) -> Tuple[Path, Path, Path]:
    """Genera archivos TESS, GEO y estadisticas de celdas."""

    base = "tessellation"
    domain = "cube(" + ",".join(f"{value:.12g}" for value in dimensions) + ")"

    if morphology == "irregular":
        return generate_irregular_tessellation(
            neper=neper,
            outdir=outdir,
            dimensions=dimensions,
            cells=cells,
            seed=seed,
            regularize=regularize,
            face_mode=face_mode,
            min_faces=min_faces,
            max_faces=max_faces,
            max_volume_difference=max_volume_difference,
        )

    # Se desactiva el archivo de configuracion del usuario para que una misma
    # semilla produzca el mismo comando y los mismos parametros en otra maquina.
    command = [
        str(neper),
        "--rcfile",
        "none",
        "-T",
        "-n",
        str(cells),
        "-id",
        str(seed),
        "-domain",
        domain,
        *morphology_arguments(morphology, dimensions, cells),
        "-reg",
        "1" if regularize else "0",
        "-statcell",
        "id,vol,facenb,x,y,z,sphericity",
        "-format",
        "tess,geo",
        "-o",
        base,
    ]
    run_command(command, outdir, outdir / "tessellation.log")

    tess = outdir / f"{base}.tess"
    geo = outdir / f"{base}.geo"
    stats = outdir / f"{base}.stcell"
    missing = [path.name for path in (tess, geo, stats) if not path.is_file()]
    if missing:
        raise PipelineError(f"Neper no genero los archivos esperados: {missing}")
    return tess, geo, stats


def generate_irregular_tessellation(
    neper: Path,
    outdir: Path,
    dimensions: Tuple[float, float, float],
    cells: int,
    seed: int,
    regularize: bool,
    face_mode: str,
    min_faces: int,
    max_faces: int,
    max_volume_difference: float,
) -> Tuple[Path, Path, Path]:
    """Busca una teselacion Laguerre genuinamente tridimensional.

    ``face_mode=minimize`` minimiza lexicograficamente la mayor cantidad de
    caras y luego el promedio, siempre manteniendo el limite volumetrico y la
    irregularidad 3D. ``face_mode=range`` acepta exclusivamente candidatos que
    cumplan el intervalo solicitado. No existe relajacion automatica entre los
    dos modos.
    """

    if face_mode not in {"minimize", "range"}:
        raise PipelineError(f"Modo de caras no soportado: {face_mode}")

    domain = "cube(" + ",".join(f"{value:.12g}" for value in dimensions) + ")"
    half_interval = max_volume_difference / 2.0
    attempts: List[Dict[str, object]] = []
    admissible: List[Dict[str, object]] = []

    def inspect_candidate(
        base: str,
        candidate_seed: int,
        kind: str,
        parameters: Dict[str, object],
    ) -> Dict[str, object]:
        paths = tuple(
            outdir / f"{base}.{suffix}" for suffix in ("tess", "geo", "stcell")
        )
        missing = [path.name for path in paths if not path.is_file()]
        if missing:
            raise PipelineError(
                f"Neper no genero los archivos del candidato {base}: {missing}"
            )
        irregularity = tessellation_3d_irregularity_report(paths[0])
        (outdir / "irregularity_report.json").write_text(
            json.dumps(irregularity, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        report = analyze_tessellation(
            paths[2],
            cells,
            dimensions,
            min_faces=min_faces,
            max_faces=max_faces,
            max_volume_difference=max_volume_difference,
            require_irregular=True,
            enforce_face_limits=face_mode == "range",
            write_report=False,
            raise_on_invalid=False,
        )
        attempt = {
            "base": base,
            "seed": candidate_seed,
            "kind": kind,
            "parameters": parameters,
            "admissible": report["valid"],
            "faces_within_requested_range": report["observations"][
                "faces_within_requested_limits"
            ],
            "every_cell_is_3d_irregular": irregularity["valid"],
            "faces_min": report["faces_per_cell"]["min"],
            "faces_max": report["faces_per_cell"]["max"],
            "faces_mean": report["faces_per_cell"]["mean"],
            "volume_relative_difference": report["cell_volume"][
                "relative_difference"
            ],
            "sphericity_standard_deviation": report["sphericity"][
                "standard_deviation"
            ],
        }
        attempts.append(attempt)
        candidate = {
            "paths": paths,
            "log": outdir / f"{base}.log",
            "report": report,
            "irregularity": irregularity,
            "attempt": attempt,
        }
        if report["valid"]:
            admissible.append(candidate)
        return candidate

    raw_candidates: List[Dict[str, object]] = []
    for index in range(4):
        candidate_seed = seed + index
        base = f"candidate_3d_seed_{candidate_seed:04d}_raw"
        command = [
            str(neper),
            "--rcfile",
            "none",
            "-T",
            "-n",
            str(cells),
            "-id",
            str(candidate_seed),
            "-domain",
            domain,
            "-morpho",
            f"size:interval({1.0 - half_interval:.12g},{1.0 + half_interval:.12g})",
            "-morphooptidof",
            "x,y,z,w",
            "-morphooptiobjective",
            "general:Linf",
            "-morphooptialgomaxiter",
            "10000",
            "-morphooptistop",
            "val<1e-4||iter>=10000",
            "-reg",
            "0",
            "-statcell",
            "id,vol,facenb,x,y,z,sphericity",
            "-format",
            "tess,geo",
            "-o",
            base,
        ]
        run_command(command, outdir, outdir / f"{base}.log")
        raw_candidates.append(
            inspect_candidate(base, candidate_seed, "laguerre_3d", {})
        )

    # Estas variantes eliminan caras pequenas con diferentes intensidades. La
    # busqueda no acepta ninguna que rompa el volumen o vuelva regular una celda.
    regularization_settings = (
        (0.2, 5),
        (0.2, 10),
        (0.2, 20),
        (0.4, 5),
        (0.4, 20),
        (0.8, 20),
        (1.2, 30),
        (1.6, 40),
        (2.0, 40),
    )
    if regularize:
        for raw_index, raw in enumerate(raw_candidates, start=1):
            for setting_index, (selection_ratio, maximum_iterations) in enumerate(
                regularization_settings, start=1
            ):
                base = f"candidate_3d_reg_{raw_index:02d}_{setting_index:02d}"
                command = [
                    str(neper),
                    "--rcfile",
                    "none",
                    "-T",
                    "-loadtess",
                    str(raw["paths"][0]),
                    "-reg",
                    "1",
                    "-rsel",
                    str(selection_ratio),
                    "-fmax",
                    str(maximum_iterations),
                    "-statcell",
                    "id,vol,facenb,x,y,z,sphericity",
                    "-format",
                    "tess,geo",
                    "-o",
                    base,
                ]
                run_command(command, outdir, outdir / f"{base}.log")
                inspect_candidate(
                    base,
                    int(raw["attempt"]["seed"]),
                    "laguerre_3d_regularized",
                    {"rsel": selection_ratio, "fmax": maximum_iterations},
                )

    search_report = {
        "face_mode": face_mode,
        "automatic_fallback": False,
        "requested_face_interval": (
            [min_faces, max_faces] if face_mode == "range" else None
        ),
        "volume_constraint_enforced": True,
        "requested_max_volume_difference": max_volume_difference,
        "attempt_count": len(attempts),
        "admissible_candidate_count": len(admissible),
        "attempts": attempts,
    }
    if not admissible:
        search_report.update(
            {"selection_objective": None, "selected_candidate": None}
        )
        (outdir / "constraint_search_report.json").write_text(
            json.dumps(search_report, indent=2, sort_keys=True), encoding="utf-8"
        )
        if face_mode == "range":
            detail = f"el intervalo estricto de {min_faces}..{max_faces} caras"
        else:
            detail = "el limite de volumen y la irregularidad 3D"
        raise PipelineError(
            f"Ninguno de los {len(attempts)} candidatos cumplio {detail}. "
            "Consulte constraint_search_report.json."
        )

    if face_mode == "minimize":
        selected = min(
            admissible,
            key=lambda item: (
                int(item["report"]["faces_per_cell"]["max"]),
                float(item["report"]["faces_per_cell"]["mean"]),
                -float(item["report"]["sphericity"]["standard_deviation"]),
            ),
        )
        selection_objective = (
            "min(faces_max), luego min(faces_mean), luego max(std(sphericity))"
        )
    else:
        selected = max(
            admissible,
            key=lambda item: float(
                item["report"]["sphericity"]["standard_deviation"]
            ),
        )
        selection_objective = "max(std(sphericity)) dentro del intervalo estricto"

    final_paths = tuple(
        outdir / f"tessellation.{suffix}" for suffix in ("tess", "geo", "stcell")
    )
    for source, target in zip(selected["paths"], final_paths):
        shutil.copy2(source, target)
    shutil.copy2(selected["log"], outdir / "tessellation.log")
    (outdir / "irregularity_report.json").write_text(
        json.dumps(selected["irregularity"], indent=2, sort_keys=True),
        encoding="utf-8",
    )
    search_report.update({
        "selection_objective": selection_objective,
        "selected_candidate": selected["attempt"],
    })
    (outdir / "constraint_search_report.json").write_text(
        json.dumps(search_report, indent=2, sort_keys=True), encoding="utf-8"
    )

    construction_dir = outdir / "construction"
    construction_dir.mkdir(exist_ok=True)
    for path in outdir.glob("candidate_3d_*"):
        target = construction_dir / path.name
        if target.exists():
            target.unlink()
        path.replace(target)
    return final_paths  # type: ignore[return-value]


def analyze_tessellation(
    stats_file: Path,
    expected_cells: int,
    dimensions: Tuple[float, float, float],
    min_faces: int = 5,
    max_faces: int = 10,
    max_volume_difference: float = 0.05,
    require_irregular: bool = False,
    enforce_face_limits: bool = True,
    min_sphericity_standard_deviation: float = 0.01,
    write_report: bool = True,
    raise_on_invalid: bool = True,
) -> Dict[str, object]:
    """Comprueba cobertura, topologia y uniformidad de la teselacion.

    La diferencia volumetrica se define de manera global como
    ``(Vmax - Vmin) / Vobjetivo``. De esta forma no basta con que la desviacion
    promedio sea pequena: todas las celdas deben caber dentro del intervalo.
    """

    data = np.atleast_2d(np.loadtxt(stats_file, dtype=float))
    if data.shape[1] != 7:
        raise PipelineError(
            f"Formato inesperado en {stats_file}: {data.shape[1]} columnas"
        )

    cell_ids = data[:, 0].astype(int)
    volumes = data[:, 1]
    faces = data[:, 2].astype(int)
    sphericity = data[:, 6]
    expected_volume = math.prod(dimensions)
    volume_sum = float(np.sum(volumes))
    target_cell_volume = expected_volume / expected_cells
    relative_deviations = np.abs(volumes - target_cell_volume) / target_cell_volume
    relative_volume_difference = (
        float(np.max(volumes) - np.min(volumes)) / target_cell_volume
    )
    face_violations = cell_ids[(faces < min_faces) | (faces > max_faces)]
    face_histogram = Counter(int(value) for value in faces)
    irregularity_file = stats_file.parent / "irregularity_report.json"
    per_cell_irregularity: Dict[str, object] | None = None
    if irregularity_file.is_file():
        per_cell_irregularity = json.loads(
            irregularity_file.read_text(encoding="utf-8")
        )
    volume_violation_ids = set(
        cell_ids[relative_deviations > max_volume_difference + 1e-12].tolist()
    )
    if relative_volume_difference > max_volume_difference + 1e-12:
        # La condicion es una diferencia entre extremos. Se marcan las dos
        # celdas responsables incluso si cada una esta a menos de 5 % de la
        # media, por ejemplo 0.96 y 1.04 veces el volumen objetivo.
        volume_violation_ids.add(int(cell_ids[int(np.argmin(volumes))]))
        volume_violation_ids.add(int(cell_ids[int(np.argmax(volumes))]))

    # Estas dos comprobaciones son condiciones de aceptacion. Si fallan, el
    # proceso se detiene aqui y no se crea una malla FEM de una geometria que no
    # cumple la especificacion solicitada.
    checks = {
        "cell_count": len(volumes) == expected_cells,
        "positive_cell_volumes": bool(np.all(volumes > 0.0)),
        "domain_volume": abs(volume_sum - expected_volume) / expected_volume <= 1e-6,
        "valid_polyhedra": bool(np.all(faces >= 4)),
        "faces_within_limits": len(face_violations) == 0,
        "face_count_variation": len(face_histogram) > 1 if require_irregular else True,
        "geometric_irregularity": (
            float(np.std(sphericity)) >= min_sphericity_standard_deviation
            if require_irregular
            else True
        ),
        "every_cell_geometrically_irregular": (
            bool(per_cell_irregularity and per_cell_irregularity.get("valid"))
            if require_irregular
            else True
        ),
        "volume_difference_within_limit": (
            relative_volume_difference <= max_volume_difference + 1e-12
        ),
    }
    required_checks = set(checks)
    if not enforce_face_limits:
        required_checks.remove("faces_within_limits")
    report: Dict[str, object] = {
        "valid": all(checks[name] for name in required_checks),
        "checks": checks,
        "required_checks": sorted(required_checks),
        "constraints": {
            "min_faces": min_faces,
            "max_faces": max_faces,
            "max_volume_difference": max_volume_difference,
            "face_limits_enforced": enforce_face_limits,
            "volume_difference_definition": "(Vmax - Vmin) / Vtarget",
            "require_irregular": require_irregular,
            "min_sphericity_standard_deviation": (
                min_sphericity_standard_deviation
            ),
        },
        "cell_count": int(len(volumes)),
        "observations": {
            "faces_within_requested_limits": len(face_violations) == 0,
        },
        "volume_sum": volume_sum,
        "expected_volume": expected_volume,
        "relative_volume_error": abs(volume_sum - expected_volume) / expected_volume,
        "cell_volume": {
            "target": target_cell_volume,
            "min": float(np.min(volumes)),
            "max": float(np.max(volumes)),
            "mean": float(np.mean(volumes)),
            "coefficient_of_variation": float(np.std(volumes) / np.mean(volumes)),
            "max_relative_deviation": float(np.max(relative_deviations)),
            "relative_difference": relative_volume_difference,
        },
        "faces_per_cell": {
            "min": int(np.min(faces)),
            "max": int(np.max(faces)),
            "mean": float(np.mean(faces)),
            "unique_counts": sorted(face_histogram),
            "histogram": {str(key): face_histogram[key] for key in sorted(face_histogram)},
        },
        "violations": {
            "face_cell_ids": face_violations.tolist(),
            "volume_cell_ids": sorted(volume_violation_ids),
        },
        "sphericity": {
            "min": float(np.min(sphericity)),
            "max": float(np.max(sphericity)),
            "mean": float(np.mean(sphericity)),
            "standard_deviation": float(np.std(sphericity)),
        },
        "polyhedron_irregularity": per_cell_irregularity,
    }
    if write_report:
        (stats_file.parent / "tessellation_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
        )
    if raise_on_invalid and not report["valid"]:
        failed = [name for name in required_checks if not checks[name]]
        raise PipelineError(
            "Teselacion invalida. Comprobaciones fallidas: "
            f"{failed}. Caras observadas: {int(np.min(faces))}..{int(np.max(faces))}; "
            "diferencia relativa de volumen: "
            f"{relative_volume_difference:.3%}. Consulte tessellation_report.json."
        )
    return report


def mesh_with_neper(
    neper: Path,
    gmsh: Path,
    tessellation: Path,
    outdir: Path,
    mesh_size: float,
) -> Path:
    """Malla mediante el modulo -M y conserva exportaciones nativas FEM."""

    # Esta es la ruta de referencia de Neper: genera una malla continua, grupos
    # de nodos/caras y exportaciones que se pueden abrir directamente en FEM.
    command = [
        str(neper),
        "--rcfile",
        "none",
        "-M",
        tessellation.name,
        "-gmsh",
        str(gmsh),
        "-cl",
        f"{mesh_size:.12g}",
        "-elttype",
        "tet",
        "-order",
        "1",
        "-interface",
        "continuous",
        "-nset",
        "all",
        "-faset",
        "faces",
        "-format",
        "msh,inp,vtk",
        "-statelt3d",
        "vol,rr",
        "-o",
        "mesh_neper",
    ]
    run_command(command, outdir, outdir / "mesh_neper.log")
    mesh = outdir / "mesh_neper.msh"
    if not mesh.is_file():
        raise PipelineError("Neper no genero mesh_neper.msh")
    return mesh


# -----------------------------------------------------------------------------
# Segunda ruta de mallado: volumenes generados con la API de Gmsh
# -----------------------------------------------------------------------------


def mesh_surface_with_neper(
    neper: Path,
    gmsh: Path,
    tessellation: Path,
    outdir: Path,
    mesh_size: float,
) -> Path:
    """Genera solo la malla 0D/1D/2D usada como frontera por Gmsh.

    Neper resuelve aqui la triangulacion comun de las interfaces. No se crea
    ningun tetraedro: el volumen se discretiza despues con la API de Gmsh.
    """

    command = [
        str(neper),
        "--rcfile",
        "none",
        "-M",
        tessellation.name,
        "-gmsh",
        str(gmsh),
        "-cl",
        f"{mesh_size:.12g}",
        "-elttype",
        "tet",
        "-order",
        "1",
        "-dim",
        "0,1,2:msh",
        "-interface",
        "continuous",
        "-format",
        "msh",
        "-o",
        "mesh_boundary",
    ]
    run_command(command, outdir, outdir / "mesh_boundary.log")
    mesh = outdir / "mesh_boundary.msh"
    if not mesh.is_file():
        raise PipelineError("Neper no genero mesh_boundary.msh")
    return mesh


def _parse_geo_topology(geometry: Path) -> GeoTopology:
    # El GEO escrito por Neper usa etiquetas coincidentes para Line Loop/Surface
    # y Surface Loop/Volume. Estos mapas permiten extraer una celda cerrada.
    text = geometry.read_text(encoding="utf-8")
    source_lines = text.splitlines()

    surfaces_by_cell = {
        int(tag): [int(value) for value in body.split(",")]
        for tag, body in re.findall(
            r"^Surface Loop \((\d+)\) = \{([^}]+)\};", text, re.MULTILINE
        )
    }
    curves_by_surface = {
        int(tag): [int(value) for value in body.split(",")]
        for tag, body in re.findall(
            r"^Line Loop \((\d+)\) = \{([^}]+)\};", text, re.MULTILINE
        )
    }
    points_by_curve = {
        int(tag): [int(value) for value in body.split(",")]
        for tag, body in re.findall(
            r"^Line \((\d+)\) = \{([^}]+)\};", text, re.MULTILINE
        )
    }
    if not surfaces_by_cell or not curves_by_surface or not points_by_curve:
        raise PipelineError(f"No se pudo interpretar la topologia de {geometry}")
    return GeoTopology(
        source_lines=source_lines,
        surfaces_by_cell=surfaces_by_cell,
        curves_by_surface=curves_by_surface,
        points_by_curve=points_by_curve,
    )


def _read_boundary_elements(
    mesh_file: Path,
) -> Tuple[Dict[int, Tuple[float, float, float]], List[BoundaryElement]]:
    """Lee nodos y elementos inferiores a 3D de un MSH 2.2 de Neper."""

    lines = mesh_file.read_text(encoding="utf-8").splitlines()
    try:
        node_start = lines.index("$Nodes")
        element_start = lines.index("$Elements")
    except ValueError as exc:
        raise PipelineError(f"{mesh_file} no es un MSH 2.2 reconocible") from exc

    node_count = int(lines[node_start + 1])
    coordinates: Dict[int, Tuple[float, float, float]] = {}
    for line in lines[node_start + 2 : node_start + 2 + node_count]:
        fields = line.split()
        coordinates[int(fields[0])] = tuple(float(value) for value in fields[1:4])

    element_count = int(lines[element_start + 1])
    records: List[BoundaryElement] = []
    node_count_by_type = {15: 1, 1: 2, 2: 3}
    for line in lines[element_start + 2 : element_start + 2 + element_count]:
        fields = [int(value) for value in line.split()]
        element_id, element_type, tag_count = fields[:3]
        if element_type not in node_count_by_type:
            continue
        if tag_count < 2:
            raise PipelineError("La malla de frontera no contiene etiquetas geometricas")
        first_node = 3 + tag_count
        count = node_count_by_type[element_type]
        records.append(
            BoundaryElement(
                element_id=element_id,
                element_type=element_type,
                geometrical_id=fields[4],
                nodes=tuple(fields[first_node : first_node + count]),
            )
        )
    if not records or not any(record.element_type == 2 for record in records):
        raise PipelineError(f"{mesh_file} no contiene una malla superficial")
    return coordinates, records


def _cell_entity_closure(
    topology: GeoTopology, cell: int
) -> Tuple[Set[int], Set[int], Set[int]]:
    try:
        surfaces = {abs(value) for value in topology.surfaces_by_cell[cell]}
        curves = {
            abs(curve)
            for surface in surfaces
            for curve in topology.curves_by_surface[surface]
        }
        points = {
            abs(point)
            for curve in curves
            for point in topology.points_by_curve[curve]
        }
    except KeyError as exc:
        raise PipelineError(f"Cierre topologico incompleto para la celda {cell}") from exc
    return points, curves, surfaces


def _write_cell_geo(
    topology: GeoTopology,
    cell: int,
    points: Set[int],
    curves: Set[int],
    surfaces: Set[int],
    output: Path,
) -> None:
    entity_pattern = re.compile(
        r"^(Point|Line Loop|Line|Plane Surface|Surface Loop|Volume|Physical Volume) "
        r"\((\d+)\)"
    )
    selected: List[str] = []
    for line in topology.source_lines:
        match = entity_pattern.match(line)
        if not match:
            continue
        kind, tag_text = match.groups()
        tag = int(tag_text)
        keep = (
            (kind == "Point" and tag in points)
            or (kind == "Line" and tag in curves)
            or (kind == "Line Loop" and tag in surfaces)
            or (kind == "Plane Surface" and tag in surfaces)
            or (kind in {"Surface Loop", "Volume", "Physical Volume"} and tag == cell)
        )
        if keep:
            selected.append(line)
    output.write_text("\n".join(selected) + "\n", encoding="utf-8")


def _boundary_faces(tetrahedra: Sequence[Sequence[int]]) -> Set[Tuple[int, int, int]]:
    counter: Counter[Tuple[int, int, int]] = Counter()
    for tetrahedron in tetrahedra:
        for local_face in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            counter[
                tuple(sorted(int(tetrahedron[index]) for index in local_face))
            ] += 1
    return {face for face, owners in counter.items() if owners == 1}


def mesh_with_gmsh(
    geometry: Path,
    boundary_mesh: Path,
    outdir: Path,
    expected_cells: int,
) -> Path:
    """Tetraedriza con Gmsh cada celda sobre una frontera comun fija.

    Gmsh presenta errores PLC al tetraedrizar simultaneamente muchas regiones
    coplanares del GEO. Se evita esa limitacion aislando cada volumen, pero se
    inyecta la misma malla 0D/1D/2D en ambos lados de cada interfaz. Solo el
    volumen permanece visible durante ``generate(3)``, de modo que Gmsh no
    remalla la frontera y el ensamblaje final es estrictamente conformante.
    """

    topology = _parse_geo_topology(geometry)
    if set(topology.surfaces_by_cell) != set(range(1, expected_cells + 1)):
        raise PipelineError("Los volumenes del GEO no coinciden con las celdas esperadas")
    coordinates, boundary_elements = _read_boundary_elements(boundary_mesh)
    boundary_node_ids = sorted(
        {node for record in boundary_elements for node in record.nodes}
    )
    output_node_by_source = {
        source_id: index + 1 for index, source_id in enumerate(boundary_node_ids)
    }
    output_points: List[Tuple[float, float, float]] = [
        coordinates[source_id] for source_id in boundary_node_ids
    ]
    coordinate_scale = max(
        1.0,
        max(abs(value) for xyz in output_points for value in xyz),
    )
    coordinate_tolerance = coordinate_scale * 1e-9

    def coordinate_key(xyz: Sequence[float]) -> Tuple[int, int, int]:
        return tuple(
            int(value)
            for value in np.rint(np.asarray(xyz) / coordinate_tolerance)
        )

    boundary_output_by_coordinate: Dict[Tuple[int, int, int], int] = {}
    for source_id in boundary_node_ids:
        key = coordinate_key(coordinates[source_id])
        if key in boundary_output_by_coordinate:
            raise PipelineError("La frontera contiene nodos geometricamente duplicados")
        boundary_output_by_coordinate[key] = output_node_by_source[source_id]
    output_tetrahedra: List[Tuple[int, int, int, int]] = []
    physical_ids: List[int] = []
    log_lines = [
        f"Geometria: {geometry}",
        f"Frontera conformante: {boundary_mesh}",
        "Mallado volumetrico: Gmsh Delaunay 3D por celda",
        "",
    ]

    gmsh_api.initialize()
    try:
        # Gmsh no debe volver a triangular las interfaces: solo se deja visible
        # el volumen vacio y se conservan los elementos 0D/1D/2D ya inyectados.
        gmsh_api.option.setNumber("General.Terminal", 0)
        gmsh_api.option.setNumber("Mesh.MeshOnlyEmpty", 1)
        gmsh_api.option.setNumber("Mesh.MeshOnlyVisible", 1)
        gmsh_api.option.setNumber("Mesh.Algorithm3D", 1)

        with tempfile.TemporaryDirectory(prefix="gmsh_cells_", dir=outdir) as temp:
            cell_geo = Path(temp) / "cell.geo"
            for cell in range(1, expected_cells + 1):
                points, curves, surfaces = _cell_entity_closure(topology, cell)
                selected = [
                    record
                    for record in boundary_elements
                    if (
                        (record.element_type == 15 and record.geometrical_id in points)
                        or (record.element_type == 1 and record.geometrical_id in curves)
                        or (record.element_type == 2 and record.geometrical_id in surfaces)
                    )
                ]
                if not selected:
                    raise PipelineError(f"La celda {cell} no tiene elementos de frontera")

                # Clasifica cada nodo en la entidad de menor dimension que lo contiene.
                classified: Dict[int, Tuple[int, int]] = {}
                dimension_by_type = {15: 0, 1: 1, 2: 2}
                elements_by_entity: DefaultDict[
                    Tuple[int, int], List[BoundaryElement]
                ] = defaultdict(list)
                for record in selected:
                    dimension = dimension_by_type[record.element_type]
                    elements_by_entity[(record.element_type, record.geometrical_id)].append(
                        record
                    )
                    for node in record.nodes:
                        current = classified.get(node)
                        if current is None or dimension < current[0]:
                            classified[node] = (dimension, record.geometrical_id)

                nodes_by_entity: DefaultDict[Tuple[int, int], List[int]] = defaultdict(list)
                for node, entity in classified.items():
                    nodes_by_entity[entity].append(node)

                _write_cell_geo(
                    topology, cell, points, curves, surfaces, cell_geo
                )
                gmsh_api.clear()
                gmsh_api.open(str(cell_geo))

                for (dimension, entity), nodes in sorted(nodes_by_entity.items()):
                    nodes.sort()
                    flat_coordinates = [
                        value for node in nodes for value in coordinates[node]
                    ]
                    parametric = (
                        []
                        if dimension == 0
                        else list(
                            gmsh_api.model.getParametrization(
                                dimension, entity, flat_coordinates
                            )
                        )
                    )
                    gmsh_api.model.mesh.addNodes(
                        dimension,
                        entity,
                        nodes,
                        flat_coordinates,
                        parametric,
                    )

                for (element_type, entity), records in elements_by_entity.items():
                    gmsh_api.model.mesh.addElementsByType(
                        entity,
                        element_type,
                        [record.element_id for record in records],
                        [node for record in records for node in record.nodes],
                    )

                # Las fronteras quedan ocultas para impedir su remallado. El volumen
                # visible usa los triangulos ya inyectados como PLC cerrado.
                gmsh_api.model.setVisibility(gmsh_api.model.getEntities(), 0, False)
                gmsh_api.model.setVisibility([(3, cell)], 1, False)
                try:
                    gmsh_api.model.mesh.generate(3)
                except Exception as exc:
                    raise PipelineError(
                        f"Gmsh no pudo tetraedrizar la celda {cell}: {exc}"
                    ) from exc

                node_tags, node_coordinates, _ = gmsh_api.model.mesh.getNodes()
                node_coordinates_array = np.asarray(node_coordinates).reshape((-1, 3))
                local_to_output: Dict[int, int] = {}
                interior_count = 0
                for node_tag, xyz in zip(node_tags, node_coordinates_array):
                    local_id = int(node_tag)
                    key = coordinate_key(xyz)
                    boundary_output_id = boundary_output_by_coordinate.get(key)
                    if boundary_output_id is not None:
                        reference = np.asarray(output_points[boundary_output_id - 1])
                        if np.linalg.norm(reference - xyz) > 2.0 * coordinate_tolerance:
                            raise PipelineError(
                                f"Colision de coordenadas al ensamblar la celda {cell}"
                            )
                        output_id = boundary_output_id
                    else:
                        output_points.append(tuple(float(value) for value in xyz))
                        output_id = len(output_points)
                        interior_count += 1
                    local_to_output[local_id] = output_id

                cell_tetrahedra: List[Tuple[int, int, int, int]] = []
                element_types, _, element_nodes = gmsh_api.model.mesh.getElements(3, cell)
                for element_type, nodes in zip(element_types, element_nodes):
                    if int(element_type) != 4:
                        continue
                    for local_nodes in np.asarray(nodes).reshape((-1, 4)):
                        tetrahedron = [
                            local_to_output[int(node)] for node in local_nodes
                        ]
                        xyz = np.asarray(
                            [output_points[node - 1] for node in tetrahedron]
                        )
                        jacobian = np.stack(
                            (xyz[1] - xyz[0], xyz[2] - xyz[0], xyz[3] - xyz[0]),
                            axis=1,
                        )
                        if np.linalg.det(jacobian) < 0.0:
                            tetrahedron[2], tetrahedron[3] = (
                                tetrahedron[3],
                                tetrahedron[2],
                            )
                        cell_tetrahedra.append(tuple(tetrahedron))
                if not cell_tetrahedra:
                    raise PipelineError(f"Gmsh no genero tetraedros para la celda {cell}")

                expected_faces = {
                    tuple(sorted(output_node_by_source[node] for node in record.nodes))
                    for record in selected
                    if record.element_type == 2
                }
                actual_faces = _boundary_faces(cell_tetrahedra)

                # Esta igualdad es mas fuerte que comparar volumenes: comprueba
                # que cada triangulo de interfaz sea realmente cara de un tet.
                if actual_faces != expected_faces:
                    raise PipelineError(
                        f"Gmsh altero la frontera de la celda {cell}: "
                        f"faltan {len(expected_faces - actual_faces)} caras y "
                        f"sobran {len(actual_faces - expected_faces)}"
                    )

                output_tetrahedra.extend(cell_tetrahedra)
                physical_ids.extend([cell] * len(cell_tetrahedra))
                log_lines.append(
                    f"celda {cell:04d}: frontera={len(expected_faces)} triangulos, "
                    f"interiores={interior_count} nodos, tetraedros={len(cell_tetrahedra)}"
                )
    finally:
        gmsh_api.finalize()

    mesh = outdir / "mesh_gmsh.msh"
    with mesh.open("w", encoding="utf-8") as stream:
        stream.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
        stream.write(f"$PhysicalNames\n{expected_cells}\n")
        for cell in range(1, expected_cells + 1):
            stream.write(f'3 {cell} "CELL_{cell:04d}"\n')
        stream.write("$EndPhysicalNames\n")
        stream.write(f"$Nodes\n{len(output_points)}\n")
        for node, xyz in enumerate(output_points, start=1):
            stream.write(
                f"{node} {xyz[0]:.17g} {xyz[1]:.17g} {xyz[2]:.17g}\n"
            )
        stream.write("$EndNodes\n")
        stream.write(f"$Elements\n{len(output_tetrahedra)}\n")
        for element, (tetrahedron, physical_id) in enumerate(
            zip(output_tetrahedra, physical_ids), start=1
        ):
            nodes = " ".join(str(node) for node in tetrahedron)
            stream.write(
                f"{element} 4 2 {physical_id} {physical_id} {nodes}\n"
            )
        stream.write("$EndElements\n")
    log_lines.extend(
        [
            "",
            f"Nodos finales: {len(output_points)}",
            f"Tetraedros finales: {len(output_tetrahedra)}",
            "Todas las fronteras por celda coinciden con la triangulacion compartida.",
        ]
    )
    (outdir / "mesh_gmsh.log").write_text(
        "\n".join(log_lines) + "\n", encoding="utf-8"
    )
    print(f"  OK. Registro: mesh_gmsh.log")
    return mesh


# -----------------------------------------------------------------------------
# Lectura, validacion y exportacion de las mallas resultantes
# -----------------------------------------------------------------------------


def read_msh22(mesh_file: Path) -> MeshData:
    """Lee nodos y tetraedros de un MSH 2.2 ASCII, incluido el MSH de Neper."""

    lines = mesh_file.read_text(encoding="utf-8", errors="strict").splitlines()
    try:
        node_start = lines.index("$Nodes")
        element_start = lines.index("$Elements")
    except ValueError as exc:
        raise PipelineError(f"{mesh_file} no contiene secciones MSH esperadas") from exc

    node_count = int(lines[node_start + 1])
    node_lines = lines[node_start + 2 : node_start + 2 + node_count]
    node_ids = np.empty(node_count, dtype=np.int64)
    points = np.empty((node_count, 3), dtype=float)
    for index, line in enumerate(node_lines):
        fields = line.split()
        node_ids[index] = int(fields[0])
        points[index] = [float(value) for value in fields[1:4]]

    element_count = int(lines[element_start + 1])
    element_lines = lines[element_start + 2 : element_start + 2 + element_count]
    tetra_records: List[Tuple[int, int, List[int], int]] = []
    for line in element_lines:
        fields = line.split()
        element_id = int(fields[0])
        element_type = int(fields[1])
        tag_count = int(fields[2])
        if element_type not in TETRA_NODE_COUNT:
            continue
        physical_id = int(fields[3]) if tag_count else 0
        first_node = 3 + tag_count
        node_total = TETRA_NODE_COUNT[element_type]
        nodes = [int(value) for value in fields[first_node : first_node + node_total]]
        tetra_records.append((element_id, element_type, nodes, physical_id))

    if not tetra_records:
        raise PipelineError(f"{mesh_file} no contiene tetraedros")
    element_types = {record[1] for record in tetra_records}
    if len(element_types) != 1:
        raise PipelineError(f"La malla mezcla tipos tetraedricos: {element_types}")

    gmsh_element_type = element_types.pop()
    element_ids = np.asarray([record[0] for record in tetra_records], dtype=np.int64)
    connectivity_ids = np.asarray([record[2] for record in tetra_records], dtype=np.int64)
    physical_ids = np.asarray([record[3] for record in tetra_records], dtype=np.int64)

    max_node_id = int(max(np.max(node_ids), np.max(connectivity_ids)))
    lookup = np.full(max_node_id + 1, -1, dtype=np.int64)
    lookup[node_ids] = np.arange(node_count, dtype=np.int64)
    connectivity = lookup[connectivity_ids]
    if np.any(connectivity < 0):
        raise PipelineError(f"{mesh_file} referencia nodos inexistentes")

    return MeshData(
        node_ids=node_ids,
        points=points,
        element_ids=element_ids,
        gmsh_element_type=gmsh_element_type,
        connectivity_ids=connectivity_ids,
        connectivity=connectivity,
        physical_ids=physical_ids,
        total_element_count=element_count,
    )


def _union_find_components(
    tetrahedra: np.ndarray,
) -> Tuple[int, List[Tuple[int, int, int]], int]:
    """Cuenta componentes y caras de frontera/no-manifold."""

    count = len(tetrahedra)
    parent = np.arange(count, dtype=np.int64)
    rank = np.zeros(count, dtype=np.int8)

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = int(parent[item])
        return item

    def union(first: int, second: int) -> None:
        root_first = find(first)
        root_second = find(second)
        if root_first == root_second:
            return
        if rank[root_first] < rank[root_second]:
            root_first, root_second = root_second, root_first
        parent[root_second] = root_first
        if rank[root_first] == rank[root_second]:
            rank[root_first] += 1

    face_owners: Dict[Tuple[int, int, int], List[int]] = {}
    local_faces = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    for element_index, tetrahedron in enumerate(tetrahedra):
        for local_face in local_faces:
            face = tuple(sorted(int(tetrahedron[index]) for index in local_face))
            owners = face_owners.get(face)
            if owners is None:
                face_owners[face] = [element_index]
            else:
                union(element_index, owners[0])
                owners.append(element_index)

    boundary_faces = [face for face, owners in face_owners.items() if len(owners) == 1]
    nonmanifold_faces = sum(len(owners) > 2 for owners in face_owners.values())
    components = len({find(index) for index in range(count)})
    return components, boundary_faces, nonmanifold_faces


def validate_mesh(
    mesh: MeshData,
    dimensions: Tuple[float, float, float],
    expected_physical_volumes: int,
    quality_threshold: float,
) -> Dict[str, object]:
    """Valida topologia, cobertura, orientacion y calidad tetraedrica."""

    corner = mesh.corner_connectivity
    xyz = mesh.points[corner]
    jacobians = np.stack(
        (xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0], xyz[:, 3] - xyz[:, 0]),
        axis=1,
    )
    signed_volumes = np.linalg.det(jacobians) / 6.0
    volumes = np.abs(signed_volumes)
    expected_volume = math.prod(dimensions)
    volume_epsilon = expected_volume * 1e-14

    edge_pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))

    # Mean ratio vale 1 para un tetraedro regular y se acerca a 0 cuando el
    # elemento se aplana. Es una metrica simple y comparable entre malladores.
    squared_edge_sum = sum(
        np.sum((xyz[:, first] - xyz[:, second]) ** 2, axis=1)
        for first, second in edge_pairs
    )
    quality = 12.0 * np.power(3.0 * volumes, 2.0 / 3.0) / squared_edge_sum

    sorted_tetrahedra = np.sort(corner, axis=1)
    duplicate_elements = len(corner) - len(np.unique(sorted_tetrahedra, axis=0))
    used_nodes = np.unique(mesh.connectivity)
    orphan_nodes = len(mesh.points) - len(used_nodes)

    coordinate_tolerance = max(dimensions) * 1e-10
    quantized = np.rint(mesh.points / coordinate_tolerance).astype(np.int64)
    duplicate_nodes = len(mesh.points) - len(np.unique(quantized, axis=0))

    components, boundary_face_nodes, nonmanifold_faces = _union_find_components(corner)
    boundary_faces = len(boundary_face_nodes)
    physical_ids = np.unique(mesh.physical_ids[mesh.physical_ids > 0])
    mesh_volume = float(np.sum(volumes))
    relative_volume_error = abs(mesh_volume - expected_volume) / expected_volume
    bounds_min = np.min(mesh.points, axis=0)
    bounds_max = np.max(mesh.points, axis=0)
    bounds_error = float(
        max(np.max(np.abs(bounds_min)), np.max(np.abs(bounds_max - dimensions)))
    )

    # Toda cara con un solo tetraedro propietario debe pertenecer al contorno
    # exterior del cuboide. Una cara interior de este tipo delata una grieta o
    # una triangulacion no coincidente entre dos celdas.
    internal_boundary_faces = 0
    if boundary_face_nodes:
        boundary_xyz = mesh.points[np.asarray(boundary_face_nodes, dtype=np.int64)]
        on_external_plane = np.zeros(len(boundary_xyz), dtype=bool)
        for axis, dimension in enumerate(dimensions):
            on_external_plane |= np.all(
                np.isclose(boundary_xyz[:, :, axis], 0.0, atol=coordinate_tolerance),
                axis=1,
            )
            on_external_plane |= np.all(
                np.isclose(
                    boundary_xyz[:, :, axis],
                    dimension,
                    atol=coordinate_tolerance,
                ),
                axis=1,
            )
        internal_boundary_faces = int(np.count_nonzero(~on_external_plane))

    inverted = int(np.count_nonzero(signed_volumes < -volume_epsilon))
    degenerate = int(np.count_nonzero(volumes <= volume_epsilon))
    checks = {
        "has_tetrahedra": len(corner) > 0,
        "positive_jacobians": inverted == 0 and degenerate == 0,
        "domain_volume": relative_volume_error <= 1e-6,
        "domain_bounds": bounds_error <= max(dimensions) * 1e-8,
        "no_duplicate_elements": duplicate_elements == 0,
        "no_duplicate_nodes": duplicate_nodes == 0,
        "no_orphan_nodes": orphan_nodes == 0,
        "single_connected_component": components == 1,
        "manifold_tetra_mesh": nonmanifold_faces == 0,
        "closed_internal_interfaces": internal_boundary_faces == 0,
        "cell_groups_preserved": len(physical_ids) == expected_physical_volumes,
        "minimum_quality": float(np.min(quality)) >= quality_threshold,
    }

    return {
        "valid": all(checks.values()),
        "checks": checks,
        "nodes": int(len(mesh.points)),
        "elements_total": int(mesh.total_element_count),
        "tetrahedra": int(len(corner)),
        "tetrahedron_order": 1 if mesh.gmsh_element_type == 4 else 2,
        "inverted_tetrahedra": inverted,
        "degenerate_tetrahedra": degenerate,
        "duplicate_elements": int(duplicate_elements),
        "duplicate_nodes": int(duplicate_nodes),
        "orphan_nodes": int(orphan_nodes),
        "connected_components": int(components),
        "boundary_faces": int(boundary_faces),
        "internal_boundary_faces": internal_boundary_faces,
        "nonmanifold_faces": int(nonmanifold_faces),
        "physical_volume_count": int(len(physical_ids)),
        "mesh_volume": mesh_volume,
        "expected_volume": expected_volume,
        "relative_volume_error": relative_volume_error,
        "bounding_box": {"min": bounds_min.tolist(), "max": bounds_max.tolist()},
        "bounding_box_max_error": bounds_error,
        "mean_ratio_quality": {
            "min": float(np.min(quality)),
            "p05": float(np.quantile(quality, 0.05)),
            "median": float(np.median(quality)),
            "mean": float(np.mean(quality)),
        },
    }


def export_common_formats(
    mesh: MeshData,
    output_stem: Path,
    dimensions: Tuple[float, float, float],
    write_abaqus: bool,
) -> None:
    """Exporta VTU y, para Gmsh directo, un INP con ELSET/NSET."""

    cell_type = "tetra" if mesh.gmsh_element_type == 4 else "tetra10"
    cells = [(cell_type, mesh.connectivity)]
    visualization = meshio.Mesh(
        points=mesh.points,
        cells=cells,
        cell_data={"cell_id": [mesh.physical_ids]},
    )
    visualization.write(output_stem.with_suffix(".vtu"))

    if not write_abaqus:
        return

    # Los seis conjuntos exteriores dejan preparadas las caras del cubo para
    # imponer apoyos, desplazamientos o cargas en el modelo posterior.
    tolerance = max(dimensions) * 1e-9
    point_sets = {
        "X0": np.flatnonzero(np.isclose(mesh.points[:, 0], 0.0, atol=tolerance)),
        "X1": np.flatnonzero(
            np.isclose(mesh.points[:, 0], dimensions[0], atol=tolerance)
        ),
        "Y0": np.flatnonzero(np.isclose(mesh.points[:, 1], 0.0, atol=tolerance)),
        "Y1": np.flatnonzero(
            np.isclose(mesh.points[:, 1], dimensions[1], atol=tolerance)
        ),
        "Z0": np.flatnonzero(np.isclose(mesh.points[:, 2], 0.0, atol=tolerance)),
        "Z1": np.flatnonzero(
            np.isclose(mesh.points[:, 2], dimensions[2], atol=tolerance)
        ),
    }
    cell_sets = {
        f"CELL_{physical_id:04d}": [
            np.flatnonzero(mesh.physical_ids == physical_id)
        ]
        for physical_id in np.unique(mesh.physical_ids)
        if physical_id > 0
    }
    abaqus = meshio.Mesh(
        points=mesh.points,
        cells=cells,
        point_sets=point_sets,
        cell_sets=cell_sets,
    )
    abaqus.write(output_stem.with_suffix(".inp"), file_format="abaqus")


def print_comparison(reports: Dict[str, Dict[str, object]]) -> None:
    print("\nComparacion de mallas")
    print("mallador   nodos    tets   q_min   q_p05   error_vol    grupos  estado")
    for name, report in reports.items():
        quality = report["mean_ratio_quality"]
        status = "VALIDA" if report["valid"] else "FALLA"
        print(
            f"{name:<9} {report['nodes']:>7} {report['tetrahedra']:>7} "
            f"{quality['min']:>7.3f} {quality['p05']:>7.3f} "
            f"{report['relative_volume_error']:>11.3e} "
            f"{report['physical_volume_count']:>7}  {status}"
        )


# -----------------------------------------------------------------------------
# Orquestacion del flujo y argumentos de linea de comandos
# -----------------------------------------------------------------------------


def run_pipeline(args: argparse.Namespace) -> Dict[str, object]:
    dimensions = tuple(float(value) for value in args.dimensions)
    if len(dimensions) != 3 or any(value <= 0.0 for value in dimensions):
        raise PipelineError("Las tres dimensiones deben ser positivas")
    if args.cells < 1:
        raise PipelineError("El numero de celdas debe ser positivo")
    if not 0.0 < args.quality_threshold <= 1.0:
        raise PipelineError("El umbral de calidad debe pertenecer a (0, 1]")
    if args.min_faces < 4:
        raise PipelineError("Un poliedro 3D cerrado necesita al menos 4 caras")
    if args.max_faces < args.min_faces:
        raise PipelineError("--max-faces debe ser mayor o igual que --min-faces")
    if not 0.0 < args.max_volume_difference < 1.0:
        raise PipelineError(
            "--max-volume-difference debe expresarse como una fraccion en (0, 1)"
        )
    if args.face_mode == "range" and args.morphology == "constrained" and not (
        args.min_faces <= 6 <= args.max_faces
    ):
        raise PipelineError(
            "La morfologia constrained produce 6 caras por celda; "
            "los limites configurados deben incluir ese valor"
        )

    outdir = args.outdir.expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    neper = find_executable("neper")
    gmsh = find_executable("gmsh")
    mesh_size = (
        float(args.mesh_size)
        if args.mesh_size is not None
        else automatic_mesh_size(dimensions, args.cells)
    )
    if mesh_size <= 0.0:
        raise PipelineError("El tamano de malla debe ser positivo")

    print(f"Directorio de salida: {outdir}")
    print(f"Tamano objetivo de elemento: {mesh_size:.6g}")
    print(
        "Restricciones: "
        + (
            f"{args.min_faces}..{args.max_faces} caras; "
            if args.face_mode == "range"
            else "minimizar cantidad de caras; "
        )
        + "diferencia maxima de volumen "
        f"{args.max_volume_difference:.2%}"
    )
    grid_shape: Tuple[int, int, int] | None = None
    if args.morphology == "constrained":
        grid_shape = regular_grid_shape(dimensions, args.cells)
        print(
            "Division regular seleccionada: "
            f"{grid_shape[0]} x {grid_shape[1]} x {grid_shape[2]}"
        )
    elif args.morphology == "irregular":
        print(
            "Laguerre 3D: optimizacion volumetrica y validacion individual "
            "de poliedros arbitrarios"
        )
    tess, geo, stats = generate_tessellation(
        neper=neper,
        outdir=outdir,
        dimensions=dimensions,
        cells=args.cells,
        seed=args.seed,
        morphology=args.morphology,
        regularize=not args.no_regularization,
        face_mode=args.face_mode,
        min_faces=args.min_faces,
        max_faces=args.max_faces,
        max_volume_difference=args.max_volume_difference,
    )
    tessellation_report = analyze_tessellation(
        stats,
        args.cells,
        dimensions,
        min_faces=args.min_faces,
        max_faces=args.max_faces,
        max_volume_difference=args.max_volume_difference,
        require_irregular=args.morphology == "irregular",
        enforce_face_limits=args.face_mode == "range",
    )

    mesh_paths: Dict[str, Path] = {}
    neper_volume_mesh: Path | None = None
    if args.mesher in ("neper", "both"):
        neper_volume_mesh = mesh_with_neper(
            neper, gmsh, tess, outdir, mesh_size
        )
        mesh_paths["neper"] = neper_volume_mesh
    if args.mesher in ("gmsh", "both"):
        # Al ejecutar ambas rutas se reutiliza exactamente la superficie de la
        # malla Neper. En modo solo-Gmsh, Neper prepara unicamente esa frontera.
        boundary_mesh = (
            neper_volume_mesh
            if neper_volume_mesh is not None
            else mesh_surface_with_neper(neper, gmsh, tess, outdir, mesh_size)
        )
        mesh_paths["gmsh"] = mesh_with_gmsh(
            geo, boundary_mesh, outdir, args.cells
        )

    mesh_reports: Dict[str, Dict[str, object]] = {}
    for name, path in mesh_paths.items():
        # Los dos resultados pasan por el mismo lector y por los mismos criterios;
        # asi la comparacion no favorece a ninguno de los dos malladores.
        mesh = read_msh22(path)
        report = validate_mesh(
            mesh,
            dimensions=dimensions,
            expected_physical_volumes=args.cells,
            quality_threshold=args.quality_threshold,
        )
        mesh_reports[name] = report
        (outdir / f"mesh_{name}_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
        )
        export_common_formats(
            mesh,
            output_stem=outdir / f"mesh_{name}",
            dimensions=dimensions,
            write_abaqus=name == "gmsh",
        )

    summary = {
        "valid": bool(tessellation_report["valid"])
        and all(report["valid"] for report in mesh_reports.values()),
        "configuration": {
            "dimensions": dimensions,
            "cells": args.cells,
            "seed": args.seed,
            "morphology": args.morphology,
            "face_mode": args.face_mode,
            "grid_shape": grid_shape,
            "regularization": (
                not args.no_regularization
            ),
            "construction": (
                "optimized_laguerre_3d"
                if args.morphology == "irregular"
                else "native_neper_3d"
            ),
            "mesh_size": mesh_size,
            "mesher": args.mesher,
            "quality_threshold": args.quality_threshold,
            "min_faces": args.min_faces,
            "max_faces": args.max_faces,
            "max_volume_difference": args.max_volume_difference,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "neper": tool_version(neper),
            "gmsh": tool_version(gmsh),
        },
        "tessellation": tessellation_report,
        "constraint_search": (
            json.loads(
                (outdir / "constraint_search_report.json").read_text(
                    encoding="utf-8"
                )
            )
            if args.morphology == "irregular"
            else None
        ),
        "meshes": mesh_reports,
    }
    (outdir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print_comparison(mesh_reports)
    print(f"\nResumen completo: {outdir / 'summary.json'}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Genera una teselacion poliedrica 3D y compara mallas tetraedricas "
            "producidas por Neper y Gmsh."
        )
    )
    parser.add_argument(
        "--dimensions",
        nargs=3,
        type=float,
        metavar=("LX", "LY", "LZ"),
        default=(1.0, 1.0, 1.0),
        help="Dimensiones del cuboide (por defecto: 1 1 1).",
    )
    parser.add_argument("--cells", type=int, default=100, help="Numero de celdas.")
    parser.add_argument("--seed", type=int, default=1, help="Semilla reproducible.")
    parser.add_argument(
        "--morphology",
        choices=("irregular", "constrained", "voronoi", "uniform"),
        default="irregular",
        help=(
            "Irregular busca poliedros Laguerre 3D arbitrarios; constrained se "
            "conserva como referencia regular."
        ),
    )
    parser.add_argument(
        "--face-mode",
        choices=("minimize", "range"),
        default="minimize",
        help=(
            "minimize busca la menor complejidad de caras compatible con el "
            "volumen; range exige --min-faces y --max-faces sin fallback."
        ),
    )
    parser.add_argument(
        "--min-faces",
        type=int,
        default=5,
        help="Numero minimo de caras permitido por poliedro (por defecto: 5).",
    )
    parser.add_argument(
        "--max-faces",
        type=int,
        default=10,
        help="Numero maximo de caras permitido por poliedro (por defecto: 10).",
    )
    parser.add_argument(
        "--max-volume-difference",
        type=float,
        default=0.05,
        help=(
            "Limite para (Vmax-Vmin)/Vobjetivo, expresado como fraccion "
            "(por defecto: 0.05)."
        ),
    )
    parser.add_argument(
        "--mesh-size",
        type=float,
        default=None,
        help="Longitud absoluta objetivo; si se omite se calcula automaticamente.",
    )
    parser.add_argument(
        "--mesher",
        choices=("neper", "gmsh", "both"),
        default="both",
        help="Ruta de mallado que se ejecutara (por defecto: ambas).",
    )
    parser.add_argument(
        "--quality-threshold",
        type=float,
        default=0.05,
        help="Calidad mean-ratio minima aceptada (por defecto: 0.05).",
    )
    parser.add_argument(
        "--no-regularization",
        action="store_true",
        help=(
            "Desactiva la busqueda por regularizacion en el modo irregular y "
            "la regularizacion de los demas modos 3D."
        ),
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("neper_output"),
        help="Directorio de resultados (por defecto: neper_output).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        summary = run_pipeline(args)
    except (PipelineError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0 if summary["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
