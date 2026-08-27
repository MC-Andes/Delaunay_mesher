#!/usr/bin/env python3
"""Generacion y validacion de una teselacion poliedrica 3D para FEM.

El flujo usa Neper para construir y regularizar la teselacion dentro de un
cuboide. Puede validar solo esa geometria o generar dos mallas alternativas:

1. Neper ``-M`` (reglas de mallado y multimeshing de Neper).
2. Gmsh sobre cada volumen del ``.geo``, conservando una unica triangulacion
   superficial conformante para todas las interfaces.

No se asignan fases ni propiedades de material. Es posible reservar celdas con
volumenes especiales para futuras inclusiones y cada celda conserva un grupo
fisico independiente para permitir el posprocesamiento posterior.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
import platform
import random
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import DefaultDict, Dict, List, Sequence, Set, Tuple

import meshio
import numpy as np


# Cuando se ejecuta como script, los modulos especializados deben reutilizar
# esta misma instancia y, en particular, la misma clase ``PipelineError``.
# Sin el alias Python volveria a cargar el archivo bajo el nombre del modulo.
if __name__ == "__main__":
    sys.modules.setdefault("neper_delaunay", sys.modules[__name__])


TETRA_NODE_COUNT = {4: 4, 11: 10}  # Tipos Gmsh: tetra lineal/cuadratico.


# -----------------------------------------------------------------------------
# Estructuras de datos y utilidades generales
# -----------------------------------------------------------------------------


class PipelineError(RuntimeError):
    """Error controlado del flujo geometrico o de mallado."""


@dataclass(frozen=True)
class InclusionPlan:
    """Objetivos reproducibles para una poblacion especial de celdas."""

    requested: Dict[str, object]
    input_categories: Tuple[str, str]
    count: int
    cell_fraction: float
    volume_fraction: float
    volume_fraction_reference: float
    total_volume: float
    cell_volume: float
    equivalent_diameter: float
    matrix_cell_volume: float
    inclusion_cell_ids: Tuple[int, ...]
    matrix_cell_ids: Tuple[int, ...]
    target_volumes: Tuple[float, ...]
    volume_fraction_tolerance: float
    rounding: Dict[str, object] | None


def equivalent_diameter_to_volume(diameter: float) -> float:
    """Convierte un diametro esferico equivalente en volumen."""

    if diameter <= 0.0:
        raise ValueError("El diametro equivalente debe ser positivo")
    return math.pi * diameter**3 / 6.0


def volume_to_equivalent_diameter(volume: float) -> float:
    """Convierte un volumen en el diametro de una esfera equivalente."""

    if volume <= 0.0:
        raise ValueError("El volumen debe ser positivo")
    return (6.0 * volume / math.pi) ** (1.0 / 3.0)


def _nearest_integer(value: float) -> int:
    """Redondea mitades hacia arriba; los conteos siempre son positivos."""

    return int(math.floor(value + 0.5))


def select_inclusion_cell_ids(
    cells: int, count: int, seed: int
) -> Tuple[int, ...]:
    """Selecciona IDs de forma determinista sin depender del orden de Neper."""

    if not 1 <= count < cells:
        raise ValueError("Debe quedar al menos una celda de cada poblacion")
    return tuple(sorted(random.Random(seed).sample(range(1, cells + 1), count)))


def resolve_inclusion_plan(
    *,
    cells: int,
    dimensions: Tuple[float, float, float],
    seed: int,
    inclusion_count: int | None = None,
    inclusion_cell_fraction: float | None = None,
    inclusion_volume_fraction: float | None = None,
    inclusion_cell_volume: float | None = None,
    inclusion_equivalent_diameter: float | None = None,
    volume_fraction_tolerance: float = 0.01,
) -> InclusionPlan | None:
    """Resuelve dos categorias independientes de datos de inclusion.

    Las categorias son cantidad, fraccion volumetrica y tamano individual. Si
    se proporciona cualquier opcion deben aparecer exactamente dos categorias.
    """

    requested_values: Dict[str, object] = {
        "inclusion_count": inclusion_count,
        "inclusion_cell_fraction": inclusion_cell_fraction,
        "inclusion_volume_fraction": inclusion_volume_fraction,
        "inclusion_cell_volume": inclusion_cell_volume,
        "inclusion_equivalent_diameter": inclusion_equivalent_diameter,
    }
    if all(value is None for value in requested_values.values()):
        return None

    if cells < 2:
        raise PipelineError(
            "Las inclusiones requieren al menos una celda de inclusion y una de matriz"
        )
    if not 0.0 < volume_fraction_tolerance < 1.0:
        raise PipelineError(
            "--inclusion-volume-fraction-tolerance debe pertenecer a (0, 1)"
        )
    if inclusion_count is not None and inclusion_cell_fraction is not None:
        raise PipelineError(
            "Use solo una forma de cantidad: --inclusion-count o "
            "--inclusion-cell-fraction"
        )
    if (
        inclusion_cell_volume is not None
        and inclusion_equivalent_diameter is not None
    ):
        raise PipelineError(
            "Use solo una forma de tamano: --inclusion-cell-volume o "
            "--inclusion-equivalent-diameter"
        )
    if inclusion_count is not None and not 1 <= inclusion_count < cells:
        raise PipelineError(
            "--inclusion-count debe dejar al menos una inclusion y una celda de matriz"
        )
    for option, value in (
        ("--inclusion-cell-fraction", inclusion_cell_fraction),
        ("--inclusion-volume-fraction", inclusion_volume_fraction),
    ):
        if value is not None and not 0.0 < value < 1.0:
            raise PipelineError(f"{option} debe pertenecer estrictamente a (0, 1)")
    for option, value in (
        ("--inclusion-cell-volume", inclusion_cell_volume),
        ("--inclusion-equivalent-diameter", inclusion_equivalent_diameter),
    ):
        if value is not None and value <= 0.0:
            raise PipelineError(f"{option} debe ser positivo")

    category_values = {
        "count": inclusion_count is not None or inclusion_cell_fraction is not None,
        "volume_fraction": inclusion_volume_fraction is not None,
        "individual_size": (
            inclusion_cell_volume is not None
            or inclusion_equivalent_diameter is not None
        ),
    }
    input_categories = tuple(
        name for name, supplied in category_values.items() if supplied
    )
    if len(input_categories) != 2:
        raise PipelineError(
            "La configuracion de inclusiones necesita exactamente dos categorias: "
            "cantidad, fraccion volumetrica total o tamano individual"
        )

    domain_volume = math.prod(dimensions)
    if domain_volume <= 0.0:
        raise PipelineError("El volumen del dominio debe ser positivo")

    rounding: Dict[str, object] | None = None
    count: int | None = inclusion_count
    if inclusion_cell_fraction is not None:
        raw_count = inclusion_cell_fraction * cells
        count = _nearest_integer(raw_count)
        rounding = {
            "reason": "inclusion_cell_fraction",
            "unrounded_count": raw_count,
            "lower_count": math.floor(raw_count),
            "upper_count": math.ceil(raw_count),
            "selected_count": count,
            "requested_cell_fraction": inclusion_cell_fraction,
            "selected_cell_fraction": count / cells,
            "cell_fraction_absolute_error": abs(
                count / cells - inclusion_cell_fraction
            ),
        }
        if not 1 <= count < cells:
            raise PipelineError(
                "--inclusion-cell-fraction redondea a una cantidad que no deja "
                "al menos una celda en cada poblacion"
            )

    cell_volume: float | None = inclusion_cell_volume
    if inclusion_equivalent_diameter is not None:
        cell_volume = equivalent_diameter_to_volume(inclusion_equivalent_diameter)

    volume_fraction: float | None = inclusion_volume_fraction
    if count is not None and volume_fraction is not None:
        total_volume = volume_fraction * domain_volume
        cell_volume = total_volume / count
    elif count is not None and cell_volume is not None:
        total_volume = count * cell_volume
        volume_fraction = total_volume / domain_volume
    elif volume_fraction is not None and cell_volume is not None:
        requested_total_volume = volume_fraction * domain_volume
        raw_count = requested_total_volume / cell_volume
        lower_count = math.floor(raw_count)
        upper_count = math.ceil(raw_count)
        count = _nearest_integer(raw_count)

        def rounding_candidate(candidate_count: int) -> Dict[str, object]:
            candidate_fraction = candidate_count * cell_volume / domain_volume
            return {
                "count": candidate_count,
                "volume_fraction": candidate_fraction,
                "absolute_error": abs(candidate_fraction - volume_fraction),
                "feasible": 1 <= candidate_count < cells,
            }

        lower = rounding_candidate(lower_count)
        upper = rounding_candidate(upper_count)
        selected = rounding_candidate(count)
        rounding = {
            "reason": "volume_fraction_and_individual_size",
            "unrounded_count": raw_count,
            "lower": lower,
            "upper": upper,
            "selected": selected,
            "tolerance": volume_fraction_tolerance,
        }
        if (
            not bool(selected["feasible"])
            or float(selected["absolute_error"]) > volume_fraction_tolerance + 1e-12
        ):
            raise PipelineError(
                "El numero entero de inclusiones mas cercano no cumple la tolerancia "
                f"{volume_fraction_tolerance:.6g}. Inferior: n={lower_count}, "
                f"fraccion={float(lower['volume_fraction']):.12g}, "
                f"desviacion={float(lower['absolute_error']):.12g}; superior: "
                f"n={upper_count}, fraccion={float(upper['volume_fraction']):.12g}, "
                f"desviacion={float(upper['absolute_error']):.12g}."
            )
        total_volume = count * cell_volume
        volume_fraction = total_volume / domain_volume
    else:  # Proteccion adicional ante cambios futuros en las categorias.
        raise PipelineError("No se pudo resolver la configuracion de inclusiones")

    assert (
        count is not None
        and cell_volume is not None
        and volume_fraction is not None
    )
    total_volume = count * cell_volume
    if not 0.0 < total_volume < domain_volume:
        raise PipelineError(
            "El volumen total de inclusiones debe ser positivo y menor al dominio"
        )
    matrix_count = cells - count
    matrix_cell_volume = (domain_volume - total_volume) / matrix_count
    if matrix_cell_volume <= 0.0:
        raise PipelineError(
            "El volumen restante no puede repartirse entre las celdas de matriz"
        )

    inclusion_ids = select_inclusion_cell_ids(cells, count, seed)
    inclusion_id_set = set(inclusion_ids)
    matrix_ids = tuple(
        cell_id for cell_id in range(1, cells + 1) if cell_id not in inclusion_id_set
    )
    target_volumes = tuple(
        cell_volume if cell_id in inclusion_id_set else matrix_cell_volume
        for cell_id in range(1, cells + 1)
    )
    if abs(math.fsum(target_volumes) - domain_volume) > domain_volume * 1e-12:
        raise PipelineError("Los objetivos por celda no suman el volumen del dominio")

    return InclusionPlan(
        requested={
            key: value for key, value in requested_values.items() if value is not None
        },
        input_categories=(input_categories[0], input_categories[1]),
        count=count,
        cell_fraction=count / cells,
        volume_fraction=volume_fraction,
        volume_fraction_reference=(
            inclusion_volume_fraction
            if inclusion_volume_fraction is not None
            else volume_fraction
        ),
        total_volume=total_volume,
        cell_volume=cell_volume,
        equivalent_diameter=volume_to_equivalent_diameter(cell_volume),
        matrix_cell_volume=matrix_cell_volume,
        inclusion_cell_ids=inclusion_ids,
        matrix_cell_ids=matrix_ids,
        target_volumes=target_volumes,
        volume_fraction_tolerance=volume_fraction_tolerance,
        rounding=rounding,
    )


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


def run_command(
    command: Sequence[str], cwd: Path, log_file: Path, *, verbose: bool = True
) -> None:
    """Ejecuta un comando, guarda su salida completa y propaga errores utiles."""

    if verbose:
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
    if verbose:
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

    # El modo historico conserva sus umbrales, pero consume el mismo modelo
    # topologico estructurado usado por particle-matrix. Asi solo existe un
    # interprete del formato TESS en el repositorio.
    from neper_topology import load_tessellation

    try:
        topology = load_tessellation(tessellation_file, tolerance=1.0e-9)
    except (OSError, ValueError) as exc:
        raise PipelineError(str(exc)) from exc
    if topology.dimension != 3:
        raise PipelineError(
            f"La irregularidad 3D requiere un TESS tridimensional: {tessellation_file}"
        )

    axis_alignment_limit = math.cos(math.radians(5.0))
    cell_metrics: List[Dict[str, object]] = []
    failed: List[int] = []
    for cell_id, cell in sorted(topology.cells.items()):
        face_ids = [abs(value) for value in cell.face_ids]
        face_quantity = len(face_ids)
        inclined = sum(
            max(abs(value) for value in topology.faces[face_id].normal)
            < axis_alignment_limit
            for face_id in face_ids
        )
        fraction = inclined / face_quantity
        edge_lengths = np.asarray(
            [
                np.linalg.norm(
                    np.asarray(
                        topology.vertices[
                            topology.edges[edge_id].vertex_ids[0]
                        ].coordinates
                    )
                    - np.asarray(
                        topology.vertices[
                            topology.edges[edge_id].vertex_ids[1]
                        ].coordinates
                    )
                )
                for edge_id in cell.edge_ids
            ]
        )
        mean_edge_length = float(np.mean(edge_lengths))
        edge_length_variation = (
            float(np.std(edge_lengths) / mean_edge_length)
            if mean_edge_length > 0.0
            else 0.0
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
    if not cell_metrics:
        raise PipelineError(f"El TESS no contiene poliedros: {tessellation_file}")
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


def write_inclusion_targets(plan: InclusionPlan, outdir: Path) -> Path:
    """Escribe un volumen objetivo por linea; la linea coincide con el ID."""

    target_file = outdir / "inclusion_cell_targets.txt"
    target_file.write_text(
        "".join(f"{volume:.17g}\n" for volume in plan.target_volumes),
        encoding="utf-8",
    )
    return target_file


def inclusion_plan_configuration(plan: InclusionPlan) -> Dict[str, object]:
    """Representacion JSON de los datos solicitados y derivados."""

    return {
        "requested": plan.requested,
        "input_categories": list(plan.input_categories),
        "derived": {
            "inclusion_count": plan.count,
            "matrix_count": len(plan.matrix_cell_ids),
            "inclusion_cell_fraction": plan.cell_fraction,
            "inclusion_volume_fraction_target": plan.volume_fraction,
            "inclusion_volume_fraction_reference": (
                plan.volume_fraction_reference
            ),
            "inclusion_total_volume_target": plan.total_volume,
            "inclusion_cell_volume_target": plan.cell_volume,
            "inclusion_equivalent_diameter_target": plan.equivalent_diameter,
            "matrix_cell_volume_target": plan.matrix_cell_volume,
        },
        "inclusion_cell_ids": list(plan.inclusion_cell_ids),
        "matrix_cell_ids": list(plan.matrix_cell_ids),
        "rounding": plan.rounding,
        "target_file": "inclusion_cell_targets.txt",
    }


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
    inclusion_plan: InclusionPlan | None = None,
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
            inclusion_plan=inclusion_plan,
        )

    if inclusion_plan is not None:
        raise PipelineError(
            "Las inclusiones requieren --morphology irregular para optimizar "
            "objetivos Laguerre por celda"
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
    inclusion_plan: InclusionPlan | None = None,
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
    inclusion_targets = (
        write_inclusion_targets(inclusion_plan, outdir)
        if inclusion_plan is not None
        else None
    )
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
            inclusion_plan=inclusion_plan,
        )
        population_volumes = report.get("volume_populations")
        if population_volumes:
            inclusion_relative_difference = population_volumes["inclusions"][
                "relative_difference"
            ]
            matrix_relative_difference = population_volumes["matrix"][
                "relative_difference"
            ]
            volume_relative_difference = max(
                inclusion_relative_difference, matrix_relative_difference
            )
        else:
            inclusion_relative_difference = None
            matrix_relative_difference = None
            volume_relative_difference = report["cell_volume"][
                "relative_difference"
            ]
        attempt = {
            "base": base,
            "seed": candidate_seed,
            "kind": kind,
            "parameters": parameters,
            "admissible": report["valid"],
            "generation_succeeded": True,
            "faces_within_requested_range": report["observations"][
                "faces_within_requested_limits"
            ],
            "every_cell_is_3d_irregular": irregularity["valid"],
            "faces_min": report["faces_per_cell"]["min"],
            "faces_max": report["faces_per_cell"]["max"],
            "faces_mean": report["faces_per_cell"]["mean"],
            "volume_relative_difference": volume_relative_difference,
            "inclusion_volume_relative_difference": (
                inclusion_relative_difference
            ),
            "matrix_volume_relative_difference": matrix_relative_difference,
            "inclusion_volume_fraction": report.get(
                "inclusion_volume_fraction"
            ),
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

    def record_generation_failure(
        base: str,
        candidate_seed: int,
        kind: str,
        parameters: Dict[str, object],
        error: PipelineError,
    ) -> None:
        """Conserva el fallo de una semilla sin cancelar toda la busqueda."""

        attempts.append({
            "base": base,
            "seed": candidate_seed,
            "kind": kind,
            "parameters": parameters,
            "admissible": False,
            "generation_succeeded": False,
            "error": str(error),
            "faces_within_requested_range": None,
            "every_cell_is_3d_irregular": None,
            "faces_min": None,
            "faces_max": None,
            "faces_mean": None,
            "volume_relative_difference": None,
            "inclusion_volume_relative_difference": None,
            "matrix_volume_relative_difference": None,
            "inclusion_volume_fraction": None,
            "sphericity_standard_deviation": None,
        })
        print(
            f"  Candidato {base} descartado porque Neper no pudo generarlo; "
            "la busqueda continua."
        )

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
            (
                f"size:file({inclusion_targets.name})"
                if inclusion_targets is not None
                else (
                    "size:interval("
                    f"{1.0 - half_interval:.12g},{1.0 + half_interval:.12g})"
                )
            ),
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
        try:
            run_command(command, outdir, outdir / f"{base}.log")
            raw_candidates.append(
                inspect_candidate(base, candidate_seed, "laguerre_3d", {})
            )
        except PipelineError as exc:
            record_generation_failure(
                base, candidate_seed, "laguerre_3d", {}, exc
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
                parameters = {
                    "rsel": selection_ratio,
                    "fmax": maximum_iterations,
                }
                candidate_seed = int(raw["attempt"]["seed"])
                try:
                    run_command(command, outdir, outdir / f"{base}.log")
                    inspect_candidate(
                        base,
                        candidate_seed,
                        "laguerre_3d_regularized",
                        parameters,
                    )
                except PipelineError as exc:
                    record_generation_failure(
                        base,
                        candidate_seed,
                        "laguerre_3d_regularized",
                        parameters,
                        exc,
                    )

    search_report = {
        "face_mode": face_mode,
        "automatic_fallback": False,
        "requested_face_interval": (
            [min_faces, max_faces] if face_mode == "range" else None
        ),
        "volume_constraint_enforced": True,
        "requested_max_volume_difference": max_volume_difference,
        "inclusion_constraints": (
            inclusion_plan_configuration(inclusion_plan)
            if inclusion_plan is not None
            else None
        ),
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


def _population_volume_metrics(
    cell_ids: np.ndarray,
    volumes: np.ndarray,
    target: float,
    max_volume_difference: float,
) -> Tuple[Dict[str, object], Set[int]]:
    """Resume y comprueba una poblacion sin compararla con la otra."""

    if not len(volumes):
        return {
            "cell_count": 0,
            "target": target,
            "total": 0.0,
            "min": None,
            "max": None,
            "mean": None,
            "coefficient_of_variation": None,
            "max_relative_deviation": None,
            "relative_difference": None,
            "equivalent_diameter": {"min": None, "max": None, "mean": None},
        }, set()

    relative_deviations = np.abs(volumes - target) / target
    relative_difference = float(np.max(volumes) - np.min(volumes)) / target
    violation_ids = set(
        cell_ids[relative_deviations > max_volume_difference + 1e-12].tolist()
    )
    if relative_difference > max_volume_difference + 1e-12:
        violation_ids.add(int(cell_ids[int(np.argmin(volumes))]))
        violation_ids.add(int(cell_ids[int(np.argmax(volumes))]))
    diameters = np.asarray(
        [volume_to_equivalent_diameter(float(volume)) for volume in volumes]
    )
    return {
        "cell_count": int(len(volumes)),
        "target": target,
        "total": float(np.sum(volumes)),
        "min": float(np.min(volumes)),
        "max": float(np.max(volumes)),
        "mean": float(np.mean(volumes)),
        "coefficient_of_variation": float(np.std(volumes) / np.mean(volumes)),
        "max_relative_deviation": float(np.max(relative_deviations)),
        "relative_difference": relative_difference,
        "equivalent_diameter": {
            "min": float(np.min(diameters)),
            "max": float(np.max(diameters)),
            "mean": float(np.mean(diameters)),
        },
    }, violation_ids


def build_inclusion_report(
    plan: InclusionPlan, tessellation_report: Dict[str, object]
) -> Dict[str, object]:
    """Extrae un reporte autocontenido de la validacion de inclusiones."""

    checks = tessellation_report["checks"]
    inclusion_check_names = (
        "inclusion_and_matrix_ids_match",
        "inclusion_volume_difference_within_limit",
        "matrix_volume_difference_within_limit",
        "inclusion_volumes_match_target",
        "matrix_volumes_match_target",
        "inclusion_volume_fraction_within_tolerance",
    )
    inclusion_checks = {name: bool(checks[name]) for name in inclusion_check_names}
    inclusion_checks["overall_tessellation_valid"] = bool(
        tessellation_report["valid"]
    )
    volume_fraction = tessellation_report["inclusion_volume_fraction"]
    populations = tessellation_report["volume_populations"]
    configuration = inclusion_plan_configuration(plan)
    return {
        "valid": all(inclusion_checks.values()),
        "requested_configuration": configuration["requested"],
        "input_categories": configuration["input_categories"],
        "derived_parameters": configuration["derived"],
        "inclusion_cell_ids": configuration["inclusion_cell_ids"],
        "matrix_cell_ids": configuration["matrix_cell_ids"],
        "inclusion_cell_count": plan.count,
        "matrix_cell_count": len(plan.matrix_cell_ids),
        "inclusion_cell_fraction": plan.cell_fraction,
        "target_file": configuration["target_file"],
        "rounding": plan.rounding,
        "targets": {
            "inclusion_total_volume": plan.total_volume,
            "inclusion_cell_volume": plan.cell_volume,
            "inclusion_equivalent_diameter": plan.equivalent_diameter,
            "matrix_cell_volume": plan.matrix_cell_volume,
            "inclusion_volume_fraction_after_rounding": plan.volume_fraction,
        },
        "actual": {
            "inclusions": populations["inclusions"],
            "matrix": populations["matrix"],
            "inclusion_volume_fraction": volume_fraction["actual"],
            "inclusion_volume_fraction_absolute_error": volume_fraction[
                "absolute_error"
            ],
        },
        "volume_fraction": volume_fraction,
        "tolerances": {
            "within_population_relative_volume_difference": (
                tessellation_report["constraints"]["max_volume_difference"]
            ),
            "inclusion_volume_fraction_absolute_error": (
                plan.volume_fraction_tolerance
            ),
        },
        "deviations": {
            "inclusion_relative_difference": populations["inclusions"][
                "relative_difference"
            ],
            "matrix_relative_difference": populations["matrix"][
                "relative_difference"
            ],
            "inclusion_max_relative_deviation_from_target": populations[
                "inclusions"
            ]["max_relative_deviation"],
            "matrix_max_relative_deviation_from_target": populations["matrix"][
                "max_relative_deviation"
            ],
            "volume_fraction_absolute_error": volume_fraction["absolute_error"],
        },
        "checks": inclusion_checks,
        "violations": {
            "inclusion_cell_ids": tessellation_report["violations"][
                "inclusion_volume_cell_ids"
            ],
            "matrix_cell_ids": tessellation_report["violations"][
                "matrix_volume_cell_ids"
            ],
        },
        "materials_or_fem_phases_assigned": False,
    }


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
    inclusion_plan: InclusionPlan | None = None,
) -> Dict[str, object]:
    """Comprueba cobertura, topologia y uniformidad de la teselacion.

    Sin inclusiones conserva la diferencia global historica. Con inclusiones,
    los extremos y el objetivo se comprueban por separado en cada poblacion.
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
    face_violations = cell_ids[(faces < min_faces) | (faces > max_faces)]
    face_histogram = Counter(int(value) for value in faces)
    irregularity_file = stats_file.parent / "irregularity_report.json"
    per_cell_irregularity: Dict[str, object] | None = None
    if irregularity_file.is_file():
        per_cell_irregularity = json.loads(
            irregularity_file.read_text(encoding="utf-8")
        )

    volume_populations: Dict[str, object] | None = None
    inclusion_volume_fraction: Dict[str, object] | None = None
    inclusion_violation_ids: Set[int] = set()
    matrix_violation_ids: Set[int] = set()
    population_checks: Dict[str, bool] = {}
    if inclusion_plan is None:
        relative_deviations = (
            np.abs(volumes - target_cell_volume) / target_cell_volume
        )
        relative_volume_difference = (
            float(np.max(volumes) - np.min(volumes)) / target_cell_volume
        )
        volume_violation_ids = set(
            cell_ids[
                relative_deviations > max_volume_difference + 1e-12
            ].tolist()
        )
        if relative_volume_difference > max_volume_difference + 1e-12:
            volume_violation_ids.add(int(cell_ids[int(np.argmin(volumes))]))
            volume_violation_ids.add(int(cell_ids[int(np.argmax(volumes))]))
        cell_volume_report: Dict[str, object] = {
            "target": target_cell_volume,
            "min": float(np.min(volumes)),
            "max": float(np.max(volumes)),
            "mean": float(np.mean(volumes)),
            "coefficient_of_variation": float(np.std(volumes) / np.mean(volumes)),
            "max_relative_deviation": float(np.max(relative_deviations)),
            "relative_difference": relative_volume_difference,
        }
        volume_difference_within_limit = (
            relative_volume_difference <= max_volume_difference + 1e-12
        )
        volume_difference_definition = "(Vmax - Vmin) / Vtarget"
    else:
        inclusion_ids = set(inclusion_plan.inclusion_cell_ids)
        matrix_ids = set(inclusion_plan.matrix_cell_ids)
        observed_ids = [int(cell_id) for cell_id in cell_ids]
        ids_match = (
            len(observed_ids) == expected_cells
            and len(set(observed_ids)) == expected_cells
            and set(observed_ids) == inclusion_ids | matrix_ids
            and not inclusion_ids & matrix_ids
        )
        inclusion_mask = np.asarray(
            [int(cell_id) in inclusion_ids for cell_id in cell_ids]
        )
        matrix_mask = np.asarray(
            [int(cell_id) in matrix_ids for cell_id in cell_ids]
        )
        inclusion_metrics, inclusion_violation_ids = _population_volume_metrics(
            cell_ids[inclusion_mask],
            volumes[inclusion_mask],
            inclusion_plan.cell_volume,
            max_volume_difference,
        )
        matrix_metrics, matrix_violation_ids = _population_volume_metrics(
            cell_ids[matrix_mask],
            volumes[matrix_mask],
            inclusion_plan.matrix_cell_volume,
            max_volume_difference,
        )
        volume_populations = {
            "comparison_across_populations_enforced": False,
            "inclusions": inclusion_metrics,
            "matrix": matrix_metrics,
        }
        actual_fraction = float(np.sum(volumes[inclusion_mask])) / expected_volume
        fraction_error = abs(
            actual_fraction - inclusion_plan.volume_fraction_reference
        )
        inclusion_volume_fraction = {
            "requested": inclusion_plan.requested.get(
                "inclusion_volume_fraction"
            ),
            "target_after_integer_rounding": inclusion_plan.volume_fraction,
            "validation_reference": inclusion_plan.volume_fraction_reference,
            "actual": actual_fraction,
            "absolute_error": fraction_error,
            "tolerance": inclusion_plan.volume_fraction_tolerance,
        }
        population_checks = {
            "inclusion_and_matrix_ids_match": ids_match,
            "inclusion_volume_difference_within_limit": bool(
                inclusion_metrics["relative_difference"] is not None
                and inclusion_metrics["relative_difference"]
                <= max_volume_difference + 1e-12
            ),
            "matrix_volume_difference_within_limit": bool(
                matrix_metrics["relative_difference"] is not None
                and matrix_metrics["relative_difference"]
                <= max_volume_difference + 1e-12
            ),
            "inclusion_volumes_match_target": bool(
                inclusion_metrics["max_relative_deviation"] is not None
                and inclusion_metrics["max_relative_deviation"]
                <= max_volume_difference + 1e-12
            ),
            "matrix_volumes_match_target": bool(
                matrix_metrics["max_relative_deviation"] is not None
                and matrix_metrics["max_relative_deviation"]
                <= max_volume_difference + 1e-12
            ),
            "inclusion_volume_fraction_within_tolerance": (
                fraction_error
                <= inclusion_plan.volume_fraction_tolerance + 1e-12
            ),
        }
        volume_difference_within_limit = all(
            population_checks[name]
            for name in (
                "inclusion_volume_difference_within_limit",
                "matrix_volume_difference_within_limit",
                "inclusion_volumes_match_target",
                "matrix_volumes_match_target",
            )
        )
        volume_violation_ids = inclusion_violation_ids | matrix_violation_ids
        relative_volume_difference = max(
            float(inclusion_metrics["relative_difference"] or 0.0),
            float(matrix_metrics["relative_difference"] or 0.0),
        )
        cell_volume_report = {
            "target": None,
            "min": float(np.min(volumes)),
            "max": float(np.max(volumes)),
            "mean": float(np.mean(volumes)),
            "coefficient_of_variation": float(np.std(volumes) / np.mean(volumes)),
            "max_relative_deviation": None,
            "relative_difference": None,
            "global_extremes_compared_for_acceptance": False,
        }
        volume_difference_definition = (
            "(Vmax - Vmin) / Vtarget dentro de cada poblacion"
        )

    checks = {
        "cell_count": len(volumes) == expected_cells,
        "positive_cell_volumes": bool(np.all(volumes > 0.0)),
        "domain_volume": abs(volume_sum - expected_volume) / expected_volume <= 1e-6,
        "valid_polyhedra": bool(np.all(faces >= 4)),
        "faces_within_limits": len(face_violations) == 0,
        "face_count_variation": (
            len(face_histogram) > 1 if require_irregular else True
        ),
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
        "volume_difference_within_limit": volume_difference_within_limit,
        **population_checks,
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
            "volume_difference_definition": volume_difference_definition,
            "volume_uniformity_evaluated_by_population": (
                inclusion_plan is not None
            ),
            "inclusion_volume_fraction_tolerance": (
                inclusion_plan.volume_fraction_tolerance
                if inclusion_plan is not None
                else None
            ),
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
        "cell_volume": cell_volume_report,
        "volume_populations": volume_populations,
        "inclusion_volume_fraction": inclusion_volume_fraction,
        "faces_per_cell": {
            "min": int(np.min(faces)),
            "max": int(np.max(faces)),
            "mean": float(np.mean(faces)),
            "unique_counts": sorted(face_histogram),
            "histogram": {
                str(key): face_histogram[key] for key in sorted(face_histogram)
            },
        },
        "violations": {
            "face_cell_ids": face_violations.tolist(),
            "volume_cell_ids": sorted(volume_violation_ids),
            "inclusion_volume_cell_ids": sorted(inclusion_violation_ids),
            "matrix_volume_cell_ids": sorted(matrix_violation_ids),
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
        if inclusion_plan is not None:
            inclusion_report = build_inclusion_report(inclusion_plan, report)
            (stats_file.parent / "inclusion_report.json").write_text(
                json.dumps(inclusion_report, indent=2, sort_keys=True),
                encoding="utf-8",
            )
    if raise_on_invalid and not report["valid"]:
        failed = [name for name in required_checks if not checks[name]]
        raise PipelineError(
            "Teselacion invalida. Comprobaciones fallidas: "
            f"{failed}. Caras observadas: {int(np.min(faces))}..{int(np.max(faces))}; "
            "diferencia relativa maxima de volumen aplicada: "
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

    try:
        import gmsh as gmsh_api
    except ImportError as exc:
        raise PipelineError(
            "La API de Python de Gmsh solo es necesaria al generar esa malla"
        ) from exc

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
    # El modelo de fases tiene su propia orquestacion y se bifurca antes de
    # validar o resolver cualquier opcion historica. Esto evita que conceptos
    # como ``--cells`` o los limites de caras cambien su semantica original.
    if getattr(args, "model", "tessellation") == "particle-matrix":
        from particle_pipeline import run_particle_matrix_pipeline

        return run_particle_matrix_pipeline(args)

    dimensions = tuple(float(value) for value in args.dimensions)
    if len(dimensions) != 3 or any(value <= 0.0 for value in dimensions):
        raise PipelineError("Las tres dimensiones deben ser positivas")
    if args.cells < 1:
        raise PipelineError("El numero de celdas debe ser positivo")
    if args.mesher != "none" and not 0.0 < args.quality_threshold <= 1.0:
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

    inclusion_plan = resolve_inclusion_plan(
        cells=args.cells,
        dimensions=dimensions,
        seed=args.seed,
        inclusion_count=getattr(args, "inclusion_count", None),
        inclusion_cell_fraction=getattr(
            args, "inclusion_cell_fraction", None
        ),
        inclusion_volume_fraction=getattr(
            args, "inclusion_volume_fraction", None
        ),
        inclusion_cell_volume=getattr(args, "inclusion_cell_volume", None),
        inclusion_equivalent_diameter=getattr(
            args, "inclusion_equivalent_diameter", None
        ),
        volume_fraction_tolerance=getattr(
            args, "inclusion_volume_fraction_tolerance", 0.01
        ),
    )
    if inclusion_plan is not None and args.morphology != "irregular":
        raise PipelineError(
            "Las inclusiones solo se admiten con --morphology irregular para "
            "que sus tamanos formen parte de la optimizacion Laguerre"
        )

    outdir = args.outdir.expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    neper = find_executable("neper")
    gmsh = find_executable("gmsh") if args.mesher != "none" else None
    mesh_size: float | None = None
    if args.mesher != "none":
        mesh_size = (
            float(args.mesh_size)
            if args.mesh_size is not None
            else automatic_mesh_size(dimensions, args.cells)
        )
        if mesh_size <= 0.0:
            raise PipelineError("El tamano de malla debe ser positivo")

    print(f"Directorio de salida: {outdir}")
    if mesh_size is None:
        print("Modo solo teselacion: no se calculara ni generara ninguna malla")
    else:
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
    if inclusion_plan is not None:
        print(
            f"Inclusiones: {inclusion_plan.count} celdas, "
            f"fraccion volumetrica objetivo {inclusion_plan.volume_fraction:.3%}"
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
        inclusion_plan=inclusion_plan,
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
        inclusion_plan=inclusion_plan,
    )

    mesh_paths: Dict[str, Path] = {}
    neper_volume_mesh: Path | None = None
    if args.mesher in ("neper", "both"):
        assert gmsh is not None and mesh_size is not None
        neper_volume_mesh = mesh_with_neper(
            neper, gmsh, tess, outdir, mesh_size
        )
        mesh_paths["neper"] = neper_volume_mesh
    if args.mesher in ("gmsh", "both"):
        assert gmsh is not None and mesh_size is not None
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
            "inclusions": (
                inclusion_plan_configuration(inclusion_plan)
                if inclusion_plan is not None
                else None
            ),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "neper": tool_version(neper),
            "gmsh": tool_version(gmsh) if gmsh is not None else None,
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
        "inclusions": (
            json.loads(
                (outdir / "inclusion_report.json").read_text(encoding="utf-8")
            )
            if inclusion_plan is not None
            else None
        ),
        "meshes": mesh_reports,
    }
    (outdir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    if mesh_reports:
        print_comparison(mesh_reports)
    else:
        print("\nTeselacion validada; no se solicitaron mallas.")
    print(f"\nResumen completo: {outdir / 'summary.json'}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Genera una teselacion poliedrica 3D historica o un modelo "
            "particula-matriz independiente en 2D/3D, con mallado opcional."
        )
    )
    parser.add_argument(
        "--model",
        choices=("tessellation", "particle-matrix"),
        default="tessellation",
        help=(
            "tessellation conserva el flujo historico; particle-matrix crea "
            "particulas homoteticas dentro de una unica matriz."
        ),
    )
    parser.add_argument(
        "--spatial-dimension",
        choices=(2, 3),
        type=int,
        default=3,
        help="Dimension independiente del modelo particle-matrix (2 o 3).",
    )
    parser.add_argument(
        "--particle-count",
        type=int,
        default=None,
        help="Numero total de particulas; obligatorio en particle-matrix.",
    )
    parser.add_argument(
        "--particle-fraction",
        type=float,
        default=0.50,
        help="Fraccion de area o volumen de particulas (por defecto: 0.50).",
    )
    parser.add_argument(
        "--gradation-file",
        type=Path,
        default=None,
        help="CSV granulometrico; obligatorio en particle-matrix.",
    )
    parser.add_argument(
        "--gradation-tolerance",
        type=float,
        default=0.01,
        help="Error absoluto maximo por clase (por defecto: 0.01).",
    )
    parser.add_argument(
        "--minimum-feature-ratio",
        type=float,
        default=0.05,
        help=(
            "Tamano minimo de arista y cara respecto del menor diametro de "
            "la granulometria; 0 desactiva la regularizacion (por defecto: 0.05)."
        ),
    )
    parser.add_argument(
        "--container-attempts",
        type=int,
        default=4,
        help="Candidatos Laguerre del modelo particle-matrix (por defecto: 4).",
    )
    parser.add_argument(
        "--container-strategy",
        choices=("direct", "continuation"),
        default="direct",
        help=(
            "Estrategia Laguerre: direct conserva la regresion; continuation "
            "usa objetivos balanceados y warm starts (por defecto: direct)."
        ),
    )
    parser.add_argument(
        "--continuation-initial-step",
        type=float,
        default=0.10,
        help="Incremento inicial de lambda (por defecto: 0.10).",
    )
    parser.add_argument(
        "--continuation-min-step",
        type=float,
        default=0.00625,
        help="Incremento minimo antes de declarar bloqueo (por defecto: 0.00625).",
    )
    parser.add_argument(
        "--balanced-maximum-scale",
        type=float,
        default=0.95,
        help="Factor homotetico nominal maximo en la etapa balanceada.",
    )
    parser.add_argument(
        "--container-stage-maxiter",
        type=int,
        default=10000,
        help="Iteraciones maximas de Neper por correccion de continuacion.",
    )
    parser.add_argument(
        "--resume-container-search",
        type=Path,
        default=None,
        help=(
            "Directorio o reporte container_continuation_report.json desde "
            "el cual reanudar una busqueda compatible."
        ),
    )
    parser.add_argument(
        "--boundary-policy",
        choices=("contained",),
        default="contained",
        help="Politica exterior de particulas (primera version: contained).",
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
            "Limite volumetrico historico; en particle-matrix limita el error "
            "relativo individual de area (2D) o volumen (3D) de los "
            "contenedores (por defecto: 0.05)."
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
        choices=("none", "neper", "gmsh", "both"),
        default="both",
        help=(
            "Ruta de mallado; none genera y valida solo la teselacion "
            "(por defecto: ambas)."
        ),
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
    inclusion = parser.add_argument_group("celdas de inclusion")
    inclusion.add_argument(
        "--inclusion-count",
        type=int,
        default=None,
        help="Numero entero de celdas de inclusion.",
    )
    inclusion.add_argument(
        "--inclusion-cell-fraction",
        type=float,
        default=None,
        help="Fraccion del numero total de celdas; se redondea al entero cercano.",
    )
    inclusion.add_argument(
        "--inclusion-volume-fraction",
        type=float,
        default=None,
        help="Fraccion del volumen del dominio ocupada por inclusiones.",
    )
    inclusion.add_argument(
        "--inclusion-cell-volume",
        type=float,
        default=None,
        help="Volumen objetivo de cada celda de inclusion.",
    )
    inclusion.add_argument(
        "--inclusion-equivalent-diameter",
        type=float,
        default=None,
        help=(
            "Diametro esferico equivalente objetivo, en las unidades de "
            "--dimensions."
        ),
    )
    inclusion.add_argument(
        "--inclusion-volume-fraction-tolerance",
        type=float,
        default=0.01,
        help=(
            "Error absoluto permitido para la fraccion volumetrica, incluida "
            "la discretizacion del conteo (por defecto: 0.01)."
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
