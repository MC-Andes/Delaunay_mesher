"""Orquestacion independiente del modelo de particulas en una matriz uniforme."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
from pathlib import Path
import random
import re
import resource
import shutil
import time
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from neper_delaunay import PipelineError, find_executable, run_command, tool_version
from particle_geometry import (
    ConvexCell,
    GmshBRepResult,
    ParticleMatrixGeometry,
    ParticleTarget,
    build_particle_matrix_geometry,
    convex_cell_from_topology,
    write_gmsh_brep,
)
from particle_container_solver import (
    ContainerSolverError,
    ContinuationProgress,
    build_container_target_plan,
    interpolate_container_targets,
    targets_in_neper_entity_order,
    write_target_file,
)
from particle_model import (
    ParticleModelPlan,
    build_particle_model_plan,
    write_particle_model_outputs,
)
from particle_validation import export_particle_mesh, validate_particle_mesh


def _json_write(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _json_number(value: float):
    return value if math.isfinite(value) else None


def _validate_arguments(args: argparse.Namespace) -> None:
    if args.particle_count is None:
        raise PipelineError("--particle-count es obligatorio en particle-matrix")
    if args.gradation_file is None:
        raise PipelineError("--gradation-file es obligatorio en particle-matrix")
    if args.mesher not in {"none", "gmsh"}:
        raise PipelineError(
            "particle-matrix admite inicialmente --mesher none o --mesher gmsh; "
            "Neper solo malla los contenedores originales"
        )
    if args.container_attempts < 1:
        raise PipelineError("--container-attempts debe ser un entero positivo")
    if args.container_strategy not in {"direct", "continuation"}:
        raise PipelineError("--container-strategy debe ser direct o continuation")
    for name in ("continuation_initial_step", "continuation_min_step"):
        value = float(getattr(args, name))
        if not math.isfinite(value) or not 0.0 < value <= 1.0:
            option = "--" + name.replace("_", "-")
            raise PipelineError(f"{option} debe pertenecer a (0, 1]")
    if args.continuation_min_step > args.continuation_initial_step:
        raise PipelineError(
            "--continuation-min-step no puede exceder --continuation-initial-step"
        )
    if not math.isfinite(args.balanced_maximum_scale) or not (
        0.0 < args.balanced_maximum_scale < 1.0
    ):
        raise PipelineError("--balanced-maximum-scale debe pertenecer a (0, 1)")
    if args.container_stage_maxiter < 1:
        raise PipelineError("--container-stage-maxiter debe ser positivo")
    if not math.isfinite(args.minimum_feature_ratio) or not (
        0.0 <= args.minimum_feature_ratio < 1.0
    ):
        raise PipelineError("--minimum-feature-ratio debe pertenecer a [0, 1)")
    if args.resume_container_search is not None and args.container_strategy != "continuation":
        raise PipelineError(
            "--resume-container-search solo se admite con --container-strategy continuation"
        )
    if not math.isfinite(args.max_volume_difference) or not (
        0.0 < args.max_volume_difference < 1.0
    ):
        raise PipelineError(
            "--max-volume-difference debe ser una fraccion finita en (0, 1); "
            "en 2D limita area y en 3D limita volumen por contenedor"
        )
    if args.mesher == "gmsh" and not 0.0 < args.quality_threshold <= 1.0:
        raise PipelineError("--quality-threshold debe pertenecer a (0, 1]")
    if args.mesher == "gmsh" and args.mesh_size is not None and args.mesh_size <= 0.0:
        raise PipelineError("--mesh-size debe ser positivo")
    if tuple(float(value) for value in args.dimensions) != (1.0, 1.0, 1.0):
        raise PipelineError(
            "--dimensions no se usa en particle-matrix; el lado del dominio "
            "se calcula a partir de N, la granulometria y --particle-fraction"
        )
    incompatible = {
        "--inclusion-count": getattr(args, "inclusion_count", None),
        "--inclusion-cell-fraction": getattr(args, "inclusion_cell_fraction", None),
        "--inclusion-volume-fraction": getattr(args, "inclusion_volume_fraction", None),
        "--inclusion-cell-volume": getattr(args, "inclusion_cell_volume", None),
        "--inclusion-equivalent-diameter": getattr(
            args, "inclusion_equivalent_diameter", None
        ),
    }
    supplied = [name for name, value in incompatible.items() if value is not None]
    if supplied:
        raise PipelineError(
            "Las opciones historicas de inclusion no se pueden combinar con "
            f"particle-matrix: {', '.join(supplied)}"
        )


def _candidate_seeds(plan: ParticleModelPlan, count: int) -> Tuple[int, ...]:
    generator = random.Random(plan.neper_seed)
    seeds: List[int] = []
    while len(seeds) < count:
        value = generator.randrange(1, 2_000_000_000)
        if value not in seeds:
            seeds.append(value)
    return tuple(seeds)


def _average_container_equivalent_diameter(plan: ParticleModelPlan) -> float:
    average = plan.domain_measure / plan.particle_count
    if plan.spatial_dimension == 2:
        return math.sqrt(4.0 * average / math.pi)
    return (6.0 * average / math.pi) ** (1.0 / 3.0)


def _write_perturbed_seed_positions(
    source_tessellation: Path,
    path: Path,
    *,
    plan: ParticleModelPlan,
    particle_ids: Sequence[int],
    seed: int,
) -> None:
    from neper_topology import load_tessellation

    topology = load_tessellation(source_tessellation, tolerance=1.0e-9)
    if set(topology.seeds) != set(range(1, plan.particle_count + 1)):
        raise PipelineError("el TESS no contiene semillas reanudables 1..N")
    selected = set(int(value) for value in particle_ids)
    if not selected or not selected.issubset(topology.seeds):
        raise PipelineError("la perturbacion local no recibio IDs de semilla validos")
    generator = random.Random(seed)
    magnitude = _average_container_equivalent_diameter(plan) / 100.0
    boundary_margin = max(plan.domain_side_length * 1.0e-10, magnitude * 1.0e-3)
    lines = []
    for particle_id in range(1, plan.particle_count + 1):
        coordinates = list(topology.seeds[particle_id].coordinates[: plan.spatial_dimension])
        if particle_id in selected:
            direction = [
                generator.uniform(-1.0, 1.0)
                for _ in range(plan.spatial_dimension)
            ]
            norm = math.sqrt(math.fsum(value * value for value in direction))
            if norm == 0.0:
                direction[0] = 1.0
                norm = 1.0
            for axis in range(plan.spatial_dimension):
                coordinates[axis] = min(
                    plan.domain_side_length - boundary_margin,
                    max(
                        boundary_margin,
                        coordinates[axis] + magnitude * direction[axis] / norm,
                    ),
                )
        lines.append(" ".join(format(value, ".17g") for value in coordinates))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _neper_container_command(
    neper: Path,
    *,
    plan: ParticleModelPlan,
    seed: int,
    base: str,
    target_file: Path,
    id_file: Optional[Path] = None,
    source_tessellation: Optional[Path] = None,
    coordinate_file: Optional[Path] = None,
    weight_file: Optional[Path] = None,
    degrees: Optional[str] = None,
    maximum_iterations: int = 10000,
    maximum_delta: Optional[str] = None,
    objective_tolerance: float = 1.0e-4,
) -> List[str]:
    dimension = plan.spatial_dimension
    side = plan.domain_side_length
    domain = (
        f"square({side:.17g},{side:.17g})"
        if dimension == 2
        else f"cube({side:.17g},{side:.17g},{side:.17g})"
    )
    degrees = degrees or ("x,y,w" if dimension == 2 else "x,y,z,w")
    statistics = (
        "id,area,edgenb,x,y"
        if dimension == 2
        else "id,vol,facenb,x,y,z,sphericity"
    )
    if source_tessellation is not None:
        if id_file is None:
            initialization = f"file({source_tessellation.resolve()})"
        else:
            coordinate_source = (
                coordinate_file.resolve()
                if coordinate_file is not None
                else source_tessellation.resolve()
            )
            initialization = (
                f"coo:file({coordinate_source}),"
                f"weight:file({(weight_file or source_tessellation).resolve()}),"
                f"id:file({id_file.name})"
            )
    else:
        if id_file is None:
            raise PipelineError("la inicializacion packing requiere un archivo de IDs")
        initialization = f"coo:packing,weight:radeq,id:file({id_file.name})"
    command = [
        str(neper),
        "--rcfile",
        "none",
        "-T",
        "-dim",
        str(dimension),
        "-n",
        str(plan.particle_count),
        "-id",
        str(seed),
        "-domain",
        domain,
        "-morpho",
        f"size:file({target_file.name})",
        "-morphooptiini",
        initialization,
        "-morphooptidof",
        degrees,
        "-morphooptialgo",
        "subplex",
        "-morphooptialgomaxiter",
        str(maximum_iterations),
        "-morphooptistop",
        f"val<{objective_tolerance:.17g}||iter>={maximum_iterations}",
        "-reg",
        "0",
        "-statcell",
        statistics,
        "-format",
        "tess,geo",
        "-o",
        base,
    ]
    if maximum_delta is not None:
        command[command.index("-morphooptialgomaxiter") : command.index("-morphooptialgomaxiter")] = [
            "-morphooptideltamax",
            maximum_delta,
        ]
    return command


def _topology_convex_cells(topology) -> Tuple[ConvexCell, ...]:
    """Adapta la representacion TESS unica a la API geometrica sin reparsing."""

    return tuple(
        convex_cell_from_topology(topology.to_convex_cell_data(cell_id))
        for cell_id in sorted(topology.cells)
    )


def _read_stcell(path: Path, dimension: int) -> Dict[int, Dict[str, object]]:
    """Lee las estadisticas emitidas por nuestro ``-statcell`` de Neper."""

    expected_columns = 5 if dimension == 2 else 7
    rows: Dict[int, Dict[str, object]] = {}
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw_line.strip():
            continue
        fields = raw_line.split()
        if len(fields) != expected_columns:
            raise PipelineError(
                f"{path}:{line_number}: se esperaban {expected_columns} columnas "
                f"en .stcell y se recibieron {len(fields)}"
            )
        try:
            cell_id = int(fields[0])
            measure = float(fields[1])
            entity_count = int(fields[2])
            centroid = tuple(float(value) for value in fields[3 : 3 + dimension])
            trailing = tuple(float(value) for value in fields[3 + dimension :])
        except ValueError as exc:
            raise PipelineError(
                f"{path}:{line_number}: registro numerico .stcell invalido"
            ) from exc
        numeric = (measure, *centroid, *trailing)
        if cell_id < 1 or entity_count < 0 or measure < 0.0 or not all(
            math.isfinite(value) for value in numeric
        ):
            raise PipelineError(
                f"{path}:{line_number}: ID, medida, conteo o coordenadas .stcell invalidos"
            )
        if cell_id in rows:
            raise PipelineError(f"{path}:{line_number}: ID .stcell duplicado {cell_id}")
        rows[cell_id] = {
            "measure": measure,
            "entity_count": entity_count,
            "centroid": centroid,
        }
    if not rows:
        raise PipelineError(f"{path}: archivo .stcell vacio")
    return rows


def _coefficient_of_variation(values: Tuple[float, ...]) -> float:
    mean = math.fsum(values) / len(values) if values else 0.0
    if mean <= 0.0:
        return 0.0
    variance = math.fsum((value - mean) ** 2 for value in values) / len(values)
    return math.sqrt(variance) / mean


def _candidate_shape_report(topology, domain_side: float) -> Dict[str, object]:
    """Comprueba dimension intrinseca e irregularidad sin volver a leer TESS."""

    cells: List[Dict[str, object]] = []
    invalid_dimension: List[int] = []
    regular: List[int] = []
    length_floor = 1.0e-9 * domain_side
    for cell_id, cell in sorted(topology.cells.items()):
        spans = tuple(
            cell.bbox[1][axis] - cell.bbox[0][axis]
            for axis in range(topology.dimension)
        )
        genuine_dimension = all(span > length_floor for span in spans)
        if not genuine_dimension:
            invalid_dimension.append(cell_id)
        edge_lengths = tuple(
            math.dist(
                topology.vertices[topology.edges[edge_id].vertex_ids[0]].coordinates,
                topology.vertices[topology.edges[edge_id].vertex_ids[1]].coordinates,
            )
            for edge_id in cell.edge_ids
        )
        center = cell.centroid
        radii = tuple(
            math.dist(topology.vertices[vertex_id].coordinates, center)
            for vertex_id in cell.vertex_ids
        )
        face_areas = (
            tuple(topology.faces[abs(face_id)].area for face_id in cell.face_ids)
            if topology.dimension == 3
            else ()
        )
        spreads = {
            "edge_length_coefficient_of_variation": _coefficient_of_variation(
                edge_lengths
            ),
            "vertex_radius_coefficient_of_variation": _coefficient_of_variation(
                radii
            ),
            "face_area_coefficient_of_variation": _coefficient_of_variation(
                face_areas
            ),
        }
        geometrically_irregular = max(spreads.values()) > 1.0e-6
        if not geometrically_irregular:
            regular.append(cell_id)
        cells.append(
            {
                "cell_id": cell_id,
                "genuine_dimension": genuine_dimension,
                "geometrically_irregular": geometrically_irregular,
                **spreads,
            }
        )
    return {
        "valid": not invalid_dimension and not regular,
        "all_cells_have_genuine_dimension": not invalid_dimension,
        "all_cells_are_geometrically_irregular": not regular,
        "invalid_dimension_cell_ids": invalid_dimension,
        "geometrically_regular_cell_ids": regular,
        "relative_irregularity_threshold": 1.0e-6,
        "cells": cells,
    }


def _stcell_cross_check(
    topology, statistics: Dict[int, Dict[str, object]], domain_side: float
) -> Dict[str, object]:
    """Contrasta medidas, centroides y conteos TESS contra ``.stcell``."""

    tess_ids = set(topology.cells)
    statistics_ids = set(statistics)
    common_ids = sorted(tess_ids & statistics_ids)
    rows: List[Dict[str, object]] = []
    for cell_id in common_ids:
        cell = topology.cells[cell_id]
        statistic = statistics[cell_id]
        stat_measure = float(statistic["measure"])
        measure_relative_error = (
            abs(cell.measure - stat_measure) / stat_measure
            if stat_measure > 0.0
            else (0.0 if cell.measure == 0.0 else math.inf)
        )
        measure_error_relative_to_domain = (
            abs(cell.measure - stat_measure) / domain_side**topology.dimension
        )
        stat_centroid = tuple(float(value) for value in statistic["centroid"])
        tess_centroid = cell.centroid[: topology.dimension]
        centroid_relative_error = math.dist(tess_centroid, stat_centroid) / domain_side
        topology_count = (
            len(cell.edge_ids) if topology.dimension == 2 else len(cell.face_ids)
        )
        count_matches = topology_count == int(statistic["entity_count"])
        rows.append(
            {
                "cell_id": cell_id,
                "tess_measure": cell.measure,
                "stcell_measure": stat_measure,
                "measure_relative_error": _json_number(measure_relative_error),
                "measure_error_relative_to_domain": (
                    measure_error_relative_to_domain
                ),
                "measure_matches": measure_relative_error <= 1.0e-7
                or measure_error_relative_to_domain <= 1.0e-10,
                "centroid_relative_error": centroid_relative_error,
                "topology_entity_count": topology_count,
                "stcell_entity_count": int(statistic["entity_count"]),
                "entity_count_matches": count_matches,
            }
        )
    raw_measure_errors = [
        abs(topology.cells[cell_id].measure - float(statistics[cell_id]["measure"]))
        / float(statistics[cell_id]["measure"])
        if float(statistics[cell_id]["measure"]) > 0.0
        else math.inf
        for cell_id in common_ids
    ]
    maximum_measure_error = max(raw_measure_errors, default=math.inf)
    maximum_centroid_error = max(
        (float(row["centroid_relative_error"]) for row in rows), default=math.inf
    )
    maximum_domain_measure_error = max(
        (float(row["measure_error_relative_to_domain"]) for row in rows),
        default=math.inf,
    )
    counts_match = all(bool(row["entity_count_matches"]) for row in rows)
    measures_match = all(bool(row["measure_matches"]) for row in rows)
    valid = (
        tess_ids == statistics_ids
        and counts_match
        and measures_match
        and maximum_centroid_error <= 1.0e-6
    )
    return {
        "valid": valid,
        "missing_stcell_ids": sorted(tess_ids - statistics_ids),
        "extra_stcell_ids": sorted(statistics_ids - tess_ids),
        "entity_counts_match": counts_match,
        "measures_match": measures_match,
        "maximum_measure_relative_error": _json_number(maximum_measure_error),
        "maximum_measure_error_relative_to_domain": _json_number(
            maximum_domain_measure_error
        ),
        "maximum_centroid_error_relative_to_domain_side": _json_number(
            maximum_centroid_error
        ),
        "cell_measure_relative_tolerance": 1.0e-7,
        "measure_error_relative_to_domain_tolerance": 1.0e-10,
        "centroid_error_relative_to_domain_side_tolerance": 1.0e-6,
        "cells": rows,
    }


def _pearson_log_correlation(
    targets: Sequence[float], actual: Sequence[float]
) -> Optional[float]:
    pairs = [
        (math.log(target), math.log(measure))
        for target, measure in zip(targets, actual)
        if target > 0.0 and math.isfinite(measure) and measure > 0.0
    ]
    if len(pairs) < 2:
        return None
    first = tuple(value[0] for value in pairs)
    second = tuple(value[1] for value in pairs)
    mean_first = math.fsum(first) / len(first)
    mean_second = math.fsum(second) / len(second)
    covariance = math.fsum(
        (x - mean_first) * (y - mean_second) for x, y in zip(first, second)
    )
    spread_first = math.fsum((x - mean_first) ** 2 for x in first)
    spread_second = math.fsum((y - mean_second) ** 2 for y in second)
    denominator = math.sqrt(spread_first * spread_second)
    return covariance / denominator if denominator > 0.0 else None


def _candidate_failure_reason(report: Mapping[str, object]) -> Optional[str]:
    if bool(report.get("admissible")):
        return None
    if report.get("invalid_cell_ids"):
        return "invalid_cells"
    if report.get("impossible_particle_ids"):
        return "impossible_particles"
    shape = report.get("shape_validation")
    if isinstance(shape, Mapping) and not bool(shape.get("valid")):
        return "invalid_shape"
    cross_check = report.get("stcell_cross_check")
    if isinstance(cross_check, Mapping) and not bool(cross_check.get("valid")):
        return "tess_stcell_mismatch"
    error = report.get("maximum_container_relative_difference")
    requested = report.get("requested_maximum_container_relative_difference")
    if isinstance(error, (int, float)) and isinstance(requested, (int, float)):
        if float(error) > float(requested):
            return "container_error"
    if float(report.get("domain_relative_error", math.inf)) > 1.0e-8:
        return "domain_error"
    return "not_admissible"


def _inspect_candidate(
    tessellation: Path,
    statistics_file: Path,
    *,
    plan: ParticleModelPlan,
    max_relative_difference: float,
    container_targets: Optional[Sequence[float]] = None,
) -> Tuple[object, Tuple[ConvexCell, ...], Dict[str, object]]:
    from neper_topology import load_tessellation

    # TESS limita las coordenadas escritas; 1e-9 distingue ese redondeo de una
    # cara realmente no plana y coincide con la tolerancia de homotecia.
    topology = load_tessellation(tessellation, tolerance=1.0e-9)
    cells = _topology_convex_cells(topology)
    expected_ids = set(range(1, plan.particle_count + 1))
    actual_ids = set(topology.cells)
    cell_ids_match = actual_ids == expected_ids
    targets = tuple(
        float(value)
        for value in (
            plan.container_targets if container_targets is None else container_targets
        )
    )
    if len(targets) != plan.particle_count or not all(
        math.isfinite(value) and value > 0.0 for value in targets
    ):
        raise PipelineError("los objetivos de inspeccion no son validos")
    actual = tuple(
        float(topology.cells[cell_id].measure) if cell_id in topology.cells else math.nan
        for cell_id in range(1, plan.particle_count + 1)
    )
    relative = tuple(
        abs(measure - target) / target if math.isfinite(measure) else math.inf
        for measure, target in zip(actual, targets)
    )
    impossible = tuple(
        index
        for index, (measure, instance) in enumerate(zip(actual, plan.instances), start=1)
        if not math.isfinite(measure) or measure <= instance.target_particle_measure
    )
    factors = tuple(
        (instance.target_particle_measure / measure)
        ** (1.0 / plan.spatial_dimension)
        if math.isfinite(measure) and measure > 0.0
        else math.inf
        for measure, instance in zip(actual, plan.instances)
    )
    invalid_cells = tuple(
        int(cell_id)
        for cell_id, cell in topology.cells.items()
        if not bool(cell.valid)
    )
    shape_report = _candidate_shape_report(topology, plan.domain_side_length)
    statistics = _read_stcell(statistics_file, plan.spatial_dimension)
    stcell_report = _stcell_cross_check(
        topology, statistics, plan.domain_side_length
    )
    max_difference = max(relative) if relative else math.inf
    rms = math.sqrt(math.fsum(value * value for value in relative) / len(relative))
    minimum_margin = min((1.0 - factor for factor in factors), default=-math.inf)
    total_measure = math.fsum(value for value in actual if math.isfinite(value))
    domain_error = abs(total_measure - plan.domain_measure) / plan.domain_measure
    finite_distribution = all(math.isfinite(value) and value > 0.0 for value in actual)
    sorted_rms = None
    if finite_distribution:
        ordered_targets = sorted(targets)
        ordered_actual = sorted(actual)
        sorted_relative = tuple(
            abs(measure - target) / target
            for target, measure in zip(ordered_targets, ordered_actual)
        )
        sorted_rms = math.sqrt(
            math.fsum(value * value for value in sorted_relative)
            / len(sorted_relative)
        )
    class_metrics: List[Dict[str, object]] = []
    for size_class in plan.classes:
        particle_ids = [
            instance.particle_id
            for instance in plan.instances
            if instance.class_id == size_class.class_id
        ]
        target_total = math.fsum(targets[value - 1] for value in particle_ids)
        actual_total = math.fsum(
            actual[value - 1]
            for value in particle_ids
            if math.isfinite(actual[value - 1])
        )
        class_metrics.append(
            {
                "class_id": size_class.class_id,
                "diameter_in": size_class.diameter_in,
                "particle_count": len(particle_ids),
                "target_container_measure": target_total,
                "actual_container_measure": actual_total,
                "aggregate_relative_bias": (actual_total - target_total) / target_total,
                "impossible_particle_count": sum(
                    value in impossible for value in particle_ids
                ),
            }
        )
    admissible = (
        topology.dimension == plan.spatial_dimension
        and len(cells) == plan.particle_count
        and cell_ids_match
        and not invalid_cells
        and bool(shape_report["valid"])
        and bool(stcell_report["valid"])
        and not impossible
        and all(0.0 < value < 1.0 for value in factors)
        and max_difference <= max_relative_difference
        and domain_error <= 1.0e-8
    )
    report: Dict[str, object] = {
        "admissible": admissible,
        "dimension": topology.dimension,
        "cell_count": len(cells),
        "expected_cell_count": plan.particle_count,
        "cell_ids_match_expected_range": cell_ids_match,
        "missing_cell_ids": sorted(expected_ids - actual_ids),
        "extra_cell_ids": sorted(actual_ids - expected_ids),
        "invalid_cell_ids": list(invalid_cells),
        "impossible_particle_ids": list(impossible),
        "maximum_container_relative_difference": _json_number(max_difference),
        "rms_container_relative_difference": _json_number(rms),
        "minimum_homothety_margin": _json_number(minimum_margin),
        "minimum_scale_factor": _json_number(min(factors, default=math.inf)),
        "maximum_scale_factor": _json_number(max(factors, default=math.inf)),
        "domain_measure": total_measure,
        "domain_relative_error": domain_error,
        "target_actual_log_pearson_correlation": _json_number(
            _pearson_log_correlation(targets, actual)
        ) if _pearson_log_correlation(targets, actual) is not None else None,
        "sorted_distribution_rms_relative_difference": _json_number(sorted_rms)
        if sorted_rms is not None
        else None,
        "class_metrics": class_metrics,
        "requested_maximum_container_relative_difference": max_relative_difference,
        "shape_validation": shape_report,
        "stcell_cross_check": stcell_report,
        "cells": [
            {
                "cell_id": cell_id,
                "target_measure": targets[cell_id - 1]
                if 1 <= cell_id <= len(targets)
                else None,
                "actual_measure": cell.measure,
                "relative_error": abs(cell.measure - targets[cell_id - 1])
                / targets[cell_id - 1]
                if 1 <= cell_id <= len(targets)
                else None,
                "particle_measure": plan.instances[cell_id - 1].target_particle_measure
                if 1 <= cell_id <= len(plan.instances)
                else None,
                "homothety_factor": _json_number(factors[cell_id - 1])
                if 1 <= cell_id <= len(factors)
                else None,
                "valid_topology": bool(cell.valid),
                "centroid": list(cell.centroid),
                "bounding_box": [list(cell.bbox[0]), list(cell.bbox[1])],
                "minimum_edge_length": cell.min_edge_length,
                "minimum_face_area": cell.min_face_area,
                "closed": cell.closed,
                "degenerate": cell.degenerate,
                "centroid_inside": cell.centroid_inside,
                "topology_problems": list(cell.problems),
            }
            for cell_id, cell in sorted(topology.cells.items())
        ],
    }
    report["failure_reason"] = _candidate_failure_reason(report)
    return topology, cells, report


def _generate_containers_direct(
    *,
    neper: Path,
    outdir: Path,
    plan: ParticleModelPlan,
    attempts: int,
    max_relative_difference: float,
) -> Tuple[object, Tuple[ConvexCell, ...], Dict[str, object]]:
    candidates: List[Tuple[object, Tuple[ConvexCell, ...], Dict[str, object], str]] = []
    attempt_reports: List[Dict[str, object]] = []
    target_file = outdir / "particle_container_targets.txt"
    # ``coo:packing`` procesa los radios de mayor a menor. Cargar los IDs en
    # ese mismo orden hace que el TESS final vuelva a usar el particle_id
    # original aunque las clases del plan esten mezcladas aleatoriamente.
    ranked_instances = sorted(
        plan.instances,
        key=lambda item: (-item.target_container_measure, item.particle_id),
    )
    id_file = outdir / "particle_container_ids.txt"
    id_file.write_text(
        "".join(f"{item.particle_id}\n" for item in ranked_instances),
        encoding="utf-8",
    )
    for index, seed in enumerate(_candidate_seeds(plan, attempts), start=1):
        base = f"container_candidate_{index:02d}_seed_{seed}"
        log = outdir / f"{base}.log"
        record: Dict[str, object] = {
            "candidate": base,
            "seed": seed,
            "generation_succeeded": False,
            "admissible": False,
        }
        started = time.perf_counter()
        try:
            run_command(
                _neper_container_command(
                    neper,
                    plan=plan,
                    seed=seed,
                    base=base,
                    target_file=target_file,
                    id_file=id_file,
                ),
                outdir,
                log,
            )
            topology, cells, report = _inspect_candidate(
                outdir / f"{base}.tess",
                outdir / f"{base}.stcell",
                plan=plan,
                max_relative_difference=max_relative_difference,
            )
            record.update(report)
            record["generation_succeeded"] = True
            if bool(report["admissible"]):
                candidates.append((topology, cells, report, base))
        except (OSError, ValueError, PipelineError) as exc:
            record["error"] = str(exc)
        record["elapsed_seconds"] = time.perf_counter() - started
        attempt_reports.append(record)

    search_report: Dict[str, object] = {
        "dimension": plan.spatial_dimension,
        "selection_objective": (
            "min(impossible), min(max_target_error), min(rms_target_error), "
            "max(minimum_1_minus_scale), min(pathologies)"
        ),
        "attempt_count": attempts,
        "admissible_candidate_count": len(candidates),
        "attempts": attempt_reports,
    }
    if not candidates:
        search_report["selected_candidate"] = None
        _json_write(outdir / "constraint_search_report.json", search_report)
        raise PipelineError(
            f"Ninguno de los {attempts} candidatos Laguerre genero contenedores "
            "validos. Consulte constraint_search_report.json; no se alteraron "
            "los diametros ni la granulometria."
        )

    selected = min(
        candidates,
        key=lambda item: (
            float(item[2]["maximum_container_relative_difference"]),
            float(item[2]["rms_container_relative_difference"]),
            -float(item[2]["minimum_homothety_margin"]),
            len(item[2]["invalid_cell_ids"]),
            item[3],
        ),
    )
    topology, cells, report, base = selected
    search_report["selected_candidate"] = {
        "candidate": base,
        **report,
    }
    _json_write(outdir / "constraint_search_report.json", search_report)
    for suffix in ("tess", "geo", "stcell"):
        shutil.copy2(
            outdir / f"{base}.{suffix}",
            outdir / f"container_tessellation.{suffix}",
        )
    shutil.copy2(outdir / f"{base}.log", outdir / "container_tessellation.log")
    _json_write(outdir / "container_report.json", report)
    construction = outdir / "construction"
    construction.mkdir(exist_ok=True)
    for path in outdir.glob("container_candidate_*"):
        destination = construction / path.name
        if destination.exists():
            destination.unlink()
        path.replace(destination)
    return topology, cells, report


def _relative_artifact(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def _plan_signature(plan: ParticleModelPlan) -> str:
    payload = {
        "dimension": plan.spatial_dimension,
        "particle_count": plan.particle_count,
        "particle_fraction": plan.particle_fraction,
        "domain_measure": plan.domain_measure,
        "strict_targets": list(plan.container_targets),
        "particle_measures": [
            item.target_particle_measure for item in plan.instances
        ],
    }
    encoded = json.dumps(
        payload, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _target_plan_report(target_plan) -> Dict[str, object]:
    strict_ratio = max(target_plan.strict_targets) / min(target_plan.strict_targets)
    balanced_ratio = max(target_plan.balanced_targets) / min(
        target_plan.balanced_targets
    )
    return {
        "strict_targets": list(target_plan.strict_targets),
        "balanced_targets": list(target_plan.balanced_targets),
        "gamma": target_plan.gamma,
        "tau": target_plan.tau,
        "maximum_nominal_scale": target_plan.maximum_nominal_scale,
        "strict_maximum_to_minimum_ratio": strict_ratio,
        "balanced_maximum_to_minimum_ratio": balanced_ratio,
    }


def _neper_log_metrics(path: Path) -> Dict[str, object]:
    result: Dict[str, object] = {
        "iterations": None,
        "final_objective_value": None,
        "stop_reason": None,
        "reported_elapsed_seconds": None,
    }
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return result
    matches = re.findall(
        r"Final solution\s*:\s*f\s*=\s*([+\-0-9.eE]+)\s*\((\d+) iterations\)",
        text,
    )
    if matches:
        value, iterations = matches[-1]
        try:
            result["final_objective_value"] = float(value)
            result["iterations"] = int(iterations)
        except ValueError:
            pass
    stop = re.findall(r"Reached `([^']+)' criterion", text)
    if stop:
        result["stop_reason"] = stop[-1]
    elapsed = re.findall(r"Elapsed time:\s*([+\-0-9.eE]+) secs", text)
    if elapsed:
        try:
            result["reported_elapsed_seconds"] = float(elapsed[-1])
        except ValueError:
            pass
    return result


def _child_peak_memory_megabytes() -> float:
    value = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    # macOS informa bytes; Linux y la mayoria de BSD informan KiB.
    divisor = 1024.0**2 if platform.system() == "Darwin" else 1024.0
    return value / divisor


def _write_continuation_reports(
    outdir: Path, report: Dict[str, object]
) -> None:
    _json_write(outdir / "container_continuation_report.json", report)
    _json_write(
        outdir / "constraint_search_report.json",
        {
            "dimension": report["dimension"],
            "strategy": "continuation",
            "status": report["status"],
            "lambda_final": report["lambda_final"],
            "stage_count": len(report["stages"]),
            "stages": report["stages"],
        },
    )


def _copy_selected_container_outputs(
    outdir: Path, *, base_path: Path, log_path: Path
) -> None:
    for suffix in ("tess", "geo", "stcell"):
        source = base_path.with_suffix(f".{suffix}")
        if not source.is_file():
            raise PipelineError(f"falta el artefacto aceptado {source}")
        destination = outdir / f"container_tessellation.{suffix}"
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
    destination_log = outdir / "container_tessellation.log"
    if log_path.resolve() != destination_log.resolve():
        shutil.copy2(log_path, destination_log)


def _run_continuation_attempt(
    *,
    neper: Path,
    stage_dir: Path,
    plan: ParticleModelPlan,
    seed: int,
    base: str,
    target_file: Path,
    max_relative_difference: float,
    container_targets: Sequence[float],
    maximum_iterations: int,
    id_file: Optional[Path] = None,
    source_tessellation: Optional[Path] = None,
    coordinate_file: Optional[Path] = None,
    degrees: Optional[str] = None,
    maximum_delta: Optional[str] = None,
) -> Tuple[Optional[object], Optional[Tuple[ConvexCell, ...]], Dict[str, object]]:
    log = stage_dir / f"{base}.log"
    record: Dict[str, object] = {
        "base": base,
        "seed": seed,
        "degrees_of_freedom": degrees
        or ("x,y,w" if plan.spatial_dimension == 2 else "x,y,z,w"),
        "algorithm": "subplex",
        "maximum_iterations": maximum_iterations,
        "maximum_delta": maximum_delta,
        "source_tessellation": str(source_tessellation.resolve())
        if source_tessellation is not None
        else None,
        "coordinate_file": str(coordinate_file.resolve())
        if coordinate_file is not None
        else None,
        "generation_succeeded": False,
        "admissible": False,
    }
    started = time.perf_counter()
    peak_before = _child_peak_memory_megabytes()
    try:
        run_command(
            _neper_container_command(
                neper,
                plan=plan,
                seed=seed,
                base=base,
                target_file=target_file,
                id_file=id_file,
                source_tessellation=source_tessellation,
                coordinate_file=coordinate_file,
                degrees=degrees,
                maximum_iterations=maximum_iterations,
                maximum_delta=maximum_delta,
            ),
            stage_dir,
            log,
        )
        topology, cells, inspection = _inspect_candidate(
            stage_dir / f"{base}.tess",
            stage_dir / f"{base}.stcell",
            plan=plan,
            max_relative_difference=max_relative_difference,
            container_targets=container_targets,
        )
        record.update(inspection)
        record["generation_succeeded"] = True
        record["failure_reason"] = _candidate_failure_reason(record)
        return topology, cells, record
    except (OSError, ValueError, PipelineError, ContainerSolverError) as exc:
        record["error"] = str(exc)
        record["failure_reason"] = "generation_or_inspection_error"
        statistics_path = stage_dir / f"{base}.stcell"
        if statistics_path.is_file():
            try:
                diagnostic_statistics = _read_stcell(
                    statistics_path, plan.spatial_dimension
                )
                record["null_cell_ids"] = sorted(
                    cell_id
                    for cell_id, values in diagnostic_statistics.items()
                    if float(values["measure"]) == 0.0
                    or int(values["entity_count"]) == 0
                )
                record["stcell_row_count"] = len(diagnostic_statistics)
            except (OSError, PipelineError):
                pass
        return None, None, record
    finally:
        record["elapsed_seconds"] = time.perf_counter() - started
        record["cumulative_child_peak_megabytes_before"] = peak_before
        record["cumulative_child_peak_megabytes_after"] = (
            _child_peak_memory_megabytes()
        )
        record["log_metrics"] = _neper_log_metrics(log)


def _run_capacity_feedback_attempt(
    *,
    neper: Path,
    stage_dir: Path,
    plan: ParticleModelPlan,
    seed: int,
    source_tessellation: Path,
    target_file: Path,
    id_file: Path,
    container_targets: Sequence[float],
    max_relative_difference: float,
    maximum_evaluations: int,
    base: str = "capacity_feedback",
) -> Tuple[Optional[object], Optional[Tuple[ConvexCell, ...]], Dict[str, object]]:
    """Ajusta capacidades por realimentacion del peso de potencia.

    Neper sigue siendo quien evalua cada teselacion Laguerre.  El controlador
    exterior corrige el cuadrado de los pesos con el error fisico por celda;
    esto evita que el objetivo distribucional intercambie capacidades entre
    particulas de la misma etapa.
    """

    from neper_topology import load_tessellation

    started = time.perf_counter()
    peak_before = _child_peak_memory_megabytes()
    log = stage_dir / f"{base}.log"
    history_path = stage_dir / f"{base}_history.csv"
    record: Dict[str, object] = {
        "base": base,
        "seed": seed,
        "degrees_of_freedom": "w",
        "algorithm": "capacity_feedback_on_neper_power_weights",
        "maximum_evaluations": maximum_evaluations,
        "source_tessellation": str(source_tessellation.resolve()),
        "generation_succeeded": False,
        "admissible": False,
    }
    try:
        source = load_tessellation(source_tessellation, tolerance=1.0e-9)
        expected_ids = set(range(1, plan.particle_count + 1))
        if set(source.seeds) != expected_ids:
            raise PipelineError("el warm start no contiene semillas 1..N")
        targets = tuple(float(value) for value in container_targets)
        if len(targets) != plan.particle_count:
            raise PipelineError("numero invalido de capacidades para feedback")
        coordinate_file = stage_dir / f"{base}_seed_positions.txt"
        coordinates = [
            list(
                source.seeds[particle_id].coordinates[
                    : plan.spatial_dimension
                ]
            )
            for particle_id in range(1, plan.particle_count + 1)
        ]

        def write_coordinates() -> None:
            coordinate_file.write_text(
                "".join(
                    " ".join(format(value, ".17g") for value in point) + "\n"
                    for point in coordinates
                ),
                encoding="utf-8",
            )

        write_coordinates()
        squared_weights = [
            source.seeds[particle_id].weight**2
            for particle_id in range(1, plan.particle_count + 1)
        ]
        weight_file = stage_dir / f"{base}_seed_weights.txt"
        average_measure = plan.domain_measure / plan.particle_count
        characteristic_length = _average_container_equivalent_diameter(plan)
        gain = 0.05
        maximum_squared_weight_step = 0.15 * characteristic_length**2
        history: List[Dict[str, object]] = []
        final_topology = None
        final_cells = None
        final_inspection: Optional[Dict[str, object]] = None
        coordinate_perturbations: List[Dict[str, object]] = []
        for evaluation in range(maximum_evaluations + 1):
            weight_file.write_text(
                "".join(
                    format(math.sqrt(max(0.0, value)), ".17g") + "\n"
                    for value in squared_weights
                ),
                encoding="utf-8",
            )
            run_command(
                _neper_container_command(
                    neper,
                    plan=plan,
                    seed=seed,
                    base=base,
                    target_file=target_file,
                    id_file=id_file,
                    source_tessellation=source_tessellation,
                    coordinate_file=coordinate_file,
                    weight_file=weight_file,
                    degrees="w",
                    maximum_iterations=1,
                    objective_tolerance=1.0e9,
                ),
                stage_dir,
                log,
                verbose=False,
            )
            statistics = _read_stcell(
                stage_dir / f"{base}.stcell", plan.spatial_dimension
            )
            actual = tuple(
                float(statistics.get(particle_id, {}).get("measure", 0.0))
                for particle_id in range(1, plan.particle_count + 1)
            )
            relative = tuple(
                abs(measure - target) / target
                for measure, target in zip(actual, targets)
            )
            maximum_error = max(relative)
            rms_error = math.sqrt(
                math.fsum(value * value for value in relative) / len(relative)
            )
            null_count = sum(value <= 0.0 for value in actual)
            history.append(
                {
                    "evaluation": evaluation,
                    "gain": gain,
                    "maximum_container_relative_difference": maximum_error,
                    "rms_container_relative_difference": rms_error,
                    "null_cell_count": null_count,
                    "coordinate_perturbation_count": len(coordinate_perturbations),
                }
            )
            if maximum_error <= max_relative_difference and null_count == 0:
                final_topology, final_cells, final_inspection = _inspect_candidate(
                    stage_dir / f"{base}.tess",
                    stage_dir / f"{base}.stcell",
                    plan=plan,
                    max_relative_difference=max_relative_difference,
                    container_targets=targets,
                )
                if bool(final_inspection["admissible"]):
                    break
                problem_ids = sorted(
                    {
                        int(value)
                        for key in ("invalid_cell_ids", "impossible_particle_ids")
                        for value in final_inspection.get(key, [])
                    }
                )
                if not problem_ids or len(coordinate_perturbations) >= 32:
                    break
                perturbation_seed = seed + 1_000_003 * (
                    len(coordinate_perturbations) + 1
                )
                generator = random.Random(perturbation_seed)
                magnitude = characteristic_length / 100.0
                boundary_margin = max(
                    plan.domain_side_length * 1.0e-10, magnitude * 1.0e-3
                )
                for particle_id in problem_ids:
                    direction = [
                        generator.uniform(-1.0, 1.0)
                        for _ in range(plan.spatial_dimension)
                    ]
                    norm = math.sqrt(math.fsum(value * value for value in direction))
                    if norm == 0.0:
                        direction[0] = 1.0
                        norm = 1.0
                    point = coordinates[particle_id - 1]
                    for axis in range(plan.spatial_dimension):
                        point[axis] = min(
                            plan.domain_side_length - boundary_margin,
                            max(
                                boundary_margin,
                                point[axis]
                                + magnitude * direction[axis] / norm,
                            ),
                        )
                write_coordinates()
                coordinate_perturbations.append(
                    {
                        "evaluation": evaluation,
                        "particle_ids": problem_ids,
                        "seed": perturbation_seed,
                        "magnitude": magnitude,
                    }
                )
                final_topology = None
                final_cells = None
                final_inspection = None
            if evaluation == maximum_evaluations:
                break
            squared_weight_delta = [
                gain
                * characteristic_length**2
                * (target - measure)
                / average_measure
                for target, measure in zip(targets, actual)
            ]
            squared_weight_delta = [
                max(
                    -maximum_squared_weight_step,
                    min(maximum_squared_weight_step, value),
                )
                for value in squared_weight_delta
            ]
            common_mode = math.fsum(squared_weight_delta) / len(
                squared_weight_delta
            )
            squared_weights = [
                weight + delta - common_mode
                for weight, delta in zip(squared_weights, squared_weight_delta)
            ]
            minimum_weight = min(squared_weights)
            squared_weights = [
                value - minimum_weight + 1.0e-12 for value in squared_weights
            ]

        with history_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=tuple(history[0]))
            writer.writeheader()
            writer.writerows(history)
        record.update(
            {
                "generation_succeeded": True,
                "evaluation_count": len(history),
                "gain": gain,
                "history_file": history_path.name,
                "initial_maximum_container_relative_difference": history[0][
                    "maximum_container_relative_difference"
                ],
                "final_maximum_container_relative_difference": history[-1][
                    "maximum_container_relative_difference"
                ],
                "final_rms_container_relative_difference": history[-1][
                    "rms_container_relative_difference"
                ],
                "final_null_cell_count": history[-1]["null_cell_count"],
                "coordinate_perturbations": coordinate_perturbations,
            }
        )
        if final_inspection is not None and bool(final_inspection["admissible"]):
            record.update(final_inspection)
            record["failure_reason"] = None
            return final_topology, final_cells, record
        record["failure_reason"] = "capacity_feedback_not_converged"
        return None, None, record
    except (OSError, ValueError, PipelineError) as exc:
        record["error"] = str(exc)
        record["failure_reason"] = "capacity_feedback_error"
        return None, None, record
    finally:
        record["elapsed_seconds"] = time.perf_counter() - started
        record["cumulative_child_peak_megabytes_before"] = peak_before
        record["cumulative_child_peak_megabytes_after"] = (
            _child_peak_memory_megabytes()
        )
        record["log_metrics"] = _neper_log_metrics(log)


def _initial_balanced_stage(
    *,
    neper: Path,
    outdir: Path,
    plan: ParticleModelPlan,
    targets: Sequence[float],
    attempts: int,
    max_relative_difference: float,
    maximum_iterations: int,
) -> Tuple[object, Tuple[ConvexCell, ...], Dict[str, object], Path, Path]:
    stage_dir = outdir / "construction" / "stage_000_balanced"
    if stage_dir.exists():
        suffix = 2
        while (outdir / "construction" / f"stage_000_balanced_run_{suffix:02d}").exists():
            suffix += 1
        stage_dir = outdir / "construction" / f"stage_000_balanced_run_{suffix:02d}"
    stage_dir.mkdir(parents=True)
    target_file = stage_dir / "container_targets_entity_order.txt"
    write_target_file(target_file, targets)
    ranked_particle_ids = sorted(
        range(1, plan.particle_count + 1),
        key=lambda particle_id: (-targets[particle_id - 1], particle_id),
    )
    id_file = stage_dir / "particle_container_ids.txt"
    id_file.write_text(
        "".join(f"{particle_id}\n" for particle_id in ranked_particle_ids),
        encoding="utf-8",
    )
    shutil.copy2(id_file, outdir / "particle_container_ids.txt")
    feedback_id_file = stage_dir / "capacity_feedback_particle_ids.txt"
    feedback_id_file.write_text(
        "".join(
            f"{particle_id}\n"
            for particle_id in range(1, plan.particle_count + 1)
        ),
        encoding="utf-8",
    )
    candidates = []
    attempt_reports: List[Dict[str, object]] = []
    for index, seed in enumerate(_candidate_seeds(plan, attempts), start=1):
        base = f"balanced_candidate_{index:02d}_seed_{seed}"
        topology, cells, record = _run_continuation_attempt(
            neper=neper,
            stage_dir=stage_dir,
            plan=plan,
            seed=seed,
            base=base,
            target_file=target_file,
            id_file=id_file,
            max_relative_difference=max_relative_difference,
            container_targets=targets,
            maximum_iterations=maximum_iterations,
        )
        attempt_reports.append(record)
        if topology is not None and cells is not None and bool(record["admissible"]):
            candidates.append((topology, cells, record, base))
        elif (
            topology is not None
            and cells is not None
            and bool(record.get("stcell_cross_check", {}).get("valid"))
        ):
            feedback_base = f"balanced_capacity_feedback_{index:02d}"
            feedback_topology, feedback_cells, feedback_report = (
                _run_capacity_feedback_attempt(
                    neper=neper,
                    stage_dir=stage_dir,
                    plan=plan,
                    seed=seed,
                    source_tessellation=stage_dir / f"{base}.tess",
                    target_file=target_file,
                    id_file=feedback_id_file,
                    container_targets=targets,
                    max_relative_difference=max_relative_difference,
                    maximum_evaluations=min(1000, maximum_iterations),
                    base=feedback_base,
                )
            )
            attempt_reports.append(feedback_report)
            if (
                feedback_topology is not None
                and feedback_cells is not None
                and bool(feedback_report["admissible"])
            ):
                candidates.append(
                    (
                        feedback_topology,
                        feedback_cells,
                        feedback_report,
                        feedback_base,
                    )
                )
    stage_report: Dict[str, object] = {
        "stage_id": 0,
        "kind": "balanced_initialization",
        "lambda": 0.0,
        "attempted_delta_lambda": 0.0,
        "target_file": _relative_artifact(target_file, outdir),
        "source_tessellation": None,
        "attempts": attempt_reports,
        "admissible": bool(candidates),
        "decision": "accept" if candidates else "blocked",
    }
    if not candidates:
        stage_report["failure_reason"] = "no_admissible_balanced_candidate"
        raise PipelineError(json.dumps(stage_report, allow_nan=False, sort_keys=True))
    selected = min(
        candidates,
        key=lambda item: (
            float(item[2]["maximum_container_relative_difference"]),
            float(item[2]["rms_container_relative_difference"]),
            -float(item[2]["minimum_homothety_margin"]),
            item[3],
        ),
    )
    topology, cells, selected_report, base = selected
    base_path = stage_dir / base
    log_path = stage_dir / f"{base}.log"
    stage_report.update(
        {
            "selected_attempt": base,
            "selected_tessellation": _relative_artifact(
                base_path.with_suffix(".tess"), outdir
            ),
            "selected_stcell": _relative_artifact(
                base_path.with_suffix(".stcell"), outdir
            ),
            "selected_log": _relative_artifact(log_path, outdir),
            "metrics": selected_report,
        }
    )
    return topology, cells, stage_report, base_path, log_path


def _resolve_resume_report(path: Path) -> Tuple[Path, Dict[str, object]]:
    candidate = path.expanduser().resolve()
    report_path = (
        candidate / "container_continuation_report.json"
        if candidate.is_dir()
        else candidate
    )
    if not report_path.is_file():
        raise PipelineError(f"no existe el reporte de reanudacion {report_path}")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PipelineError(f"reporte de reanudacion invalido: {exc}") from exc
    if not isinstance(report, dict):
        raise PipelineError("el reporte de reanudacion debe ser un objeto JSON")
    return report_path.parent, report


def _resume_continuation_state(
    *,
    resume_path: Path,
    outdir: Path,
    plan: ParticleModelPlan,
    target_plan,
    max_relative_difference: float,
) -> Tuple[object, Tuple[ConvexCell, ...], Dict[str, object], Path, Path, ContinuationProgress, int]:
    resume_root, previous = _resolve_resume_report(resume_path)
    if previous.get("plan_signature") != _plan_signature(plan):
        raise PipelineError(
            "el reporte de reanudacion no corresponde al plan fisico solicitado"
        )
    stages = previous.get("stages")
    if not isinstance(stages, list):
        raise PipelineError("el reporte de reanudacion no contiene etapas")
    accepted = [
        stage
        for stage in stages
        if isinstance(stage, dict) and stage.get("decision") == "accept"
    ]
    if not accepted:
        raise PipelineError("el reporte no contiene una etapa aceptada")
    latest = accepted[-1]
    selected_tess = latest.get("selected_tessellation")
    selected_stcell = latest.get("selected_stcell")
    selected_log = latest.get("selected_log")
    if (
        not isinstance(selected_tess, str)
        or not isinstance(selected_stcell, str)
        or not isinstance(selected_log, str)
    ):
        raise PipelineError("la ultima etapa aceptada no es reanudable")
    tess_path = Path(selected_tess)
    stcell_path = Path(selected_stcell)
    log_path = Path(selected_log)
    if not tess_path.is_absolute():
        tess_path = resume_root / tess_path
    if not stcell_path.is_absolute():
        stcell_path = resume_root / stcell_path
    if not log_path.is_absolute():
        log_path = resume_root / log_path
    lambda_value = float(latest.get("lambda", 0.0))
    resume_targets = interpolate_container_targets(target_plan, lambda_value)
    topology, cells, resume_inspection = _inspect_candidate(
        tess_path,
        stcell_path,
        plan=plan,
        max_relative_difference=max_relative_difference,
        container_targets=resume_targets,
    )
    if not bool(resume_inspection["admissible"]):
        raise PipelineError(
            "la ultima etapa aceptada ya no supera la validacion fisica"
        )
    delta = float(previous.get("next_delta_lambda", 0.10))
    copied_stages = json.loads(json.dumps(stages, allow_nan=False))
    for stage in copied_stages:
        if not isinstance(stage, dict):
            continue
        for key in (
            "target_file",
            "source_tessellation",
            "selected_tessellation",
            "selected_stcell",
            "selected_log",
        ):
            value = stage.get(key)
            if isinstance(value, str) and value:
                artifact = Path(value)
                if not artifact.is_absolute():
                    stage[key] = str((resume_root / artifact).resolve())
    report = dict(previous)
    report["stages"] = copied_stages
    report["status"] = "running"
    report["resume_source"] = str(resume_path.expanduser().resolve())
    report["resume_count"] = int(previous.get("resume_count", 0)) + 1
    return (
        topology,
        cells,
        report,
        tess_path.with_suffix(""),
        log_path,
        ContinuationProgress(lambda_value, delta),
        max(
            (
                int(stage.get("stage_id", 0))
                for stage in stages
                if isinstance(stage, dict)
            ),
            default=0,
        )
        + 1,
    )


def _generate_containers_continuation(
    *,
    neper: Path,
    outdir: Path,
    plan: ParticleModelPlan,
    attempts: int,
    max_relative_difference: float,
    initial_step: float,
    minimum_step: float,
    balanced_maximum_scale: float,
    maximum_iterations: int,
    resume_path: Optional[Path],
) -> Tuple[object, Tuple[ConvexCell, ...], Dict[str, object]]:
    particle_measures = tuple(
        item.target_particle_measure for item in plan.instances
    )
    try:
        target_plan = build_container_target_plan(
            particle_measures,
            plan.container_targets,
            domain_measure=plan.domain_measure,
            spatial_dimension=plan.spatial_dimension,
            maximum_nominal_scale=balanced_maximum_scale,
        )
    except ContainerSolverError as exc:
        raise PipelineError(str(exc)) from exc
    target_report = _target_plan_report(target_plan)
    _json_write(outdir / "container_target_plan.json", target_report)
    (outdir / "construction").mkdir(exist_ok=True)

    if resume_path is not None:
        (
            topology,
            cells,
            continuation_report,
            accepted_base,
            accepted_log,
            progress,
            stage_id,
        ) = _resume_continuation_state(
            resume_path=resume_path,
            outdir=outdir,
            plan=plan,
            target_plan=target_plan,
            max_relative_difference=max_relative_difference,
        )
        if not math.isclose(
            float(continuation_report["configuration"]["balanced_maximum_scale"]),
            balanced_maximum_scale,
        ):
            raise PipelineError(
                "--balanced-maximum-scale no coincide con la busqueda reanudada"
            )
        current_configuration = {
            "initial_step": initial_step,
            "minimum_step": minimum_step,
            "maximum_iterations_per_attempt": maximum_iterations,
            "container_attempts": attempts,
            "maximum_container_relative_difference": max_relative_difference,
        }
        previous_configuration = continuation_report.get("configuration", {})
        overrides = {
            key: {
                "previous": previous_configuration.get(key),
                "current": value,
            }
            for key, value in current_configuration.items()
            if previous_configuration.get(key) != value
        }
        if overrides:
            continuation_report.setdefault("resume_overrides", []).append(overrides)
        continuation_report["configuration"].update(current_configuration)
    else:
        continuation_report = {
            "schema_version": 1,
            "strategy": "continuation",
            "status": "running",
            "dimension": plan.spatial_dimension,
            "particle_count": plan.particle_count,
            "plan_signature": _plan_signature(plan),
            "configuration": {
                "initial_step": initial_step,
                "minimum_step": minimum_step,
                "maximum_step": 0.20,
                "balanced_maximum_scale": balanced_maximum_scale,
                "maximum_iterations_per_attempt": maximum_iterations,
                "container_attempts": attempts,
                "maximum_container_relative_difference": max_relative_difference,
            },
            "target_plan": target_report,
            "lambda_final": 0.0,
            "next_delta_lambda": initial_step,
            "stages": [],
            "resume_count": 0,
        }
        try:
            (
                topology,
                cells,
                initial_report,
                accepted_base,
                accepted_log,
            ) = _initial_balanced_stage(
                neper=neper,
                outdir=outdir,
                plan=plan,
                targets=target_plan.balanced_targets,
                attempts=attempts,
                max_relative_difference=max_relative_difference,
                maximum_iterations=maximum_iterations,
            )
        except PipelineError as exc:
            try:
                failed_stage = json.loads(str(exc))
            except json.JSONDecodeError:
                failed_stage = {
                    "stage_id": 0,
                    "kind": "balanced_initialization",
                    "decision": "blocked",
                    "failure_reason": str(exc),
                }
            continuation_report["stages"].append(failed_stage)
            continuation_report["status"] = "blocked"
            continuation_report["failure_reason"] = failed_stage.get(
                "failure_reason", "balanced_initialization_failed"
            )
            _write_continuation_reports(outdir, continuation_report)
            raise PipelineError(
                "La etapa balanceada no produjo una candidata admisible; "
                "consulte container_continuation_report.json"
            ) from exc
        continuation_report["stages"].append(initial_report)
        progress = ContinuationProgress(0.0, initial_step)
        stage_id = 1
        _write_continuation_reports(outdir, continuation_report)

    while progress.lambda_value < 1.0:
        trial_lambda = progress.next_lambda()
        logical_targets = interpolate_container_targets(target_plan, trial_lambda)
        stage_dir = (
            outdir
            / "construction"
            / f"stage_{stage_id:03d}_lambda_{trial_lambda:.8f}"
        )
        stage_dir.mkdir(parents=True, exist_ok=False)
        target_file = stage_dir / "container_targets_entity_order.txt"
        # Neper escribe las semillas del TESS por su ID logico, aunque las
        # entidades topologicas del packing inicial esten ordenadas por tamano.
        # Al cargar coordenadas/pesos por separado y reasignar IDs identidad,
        # el orden interno del warm start queda explicitamente particle_id.
        identity_id_file = stage_dir / "warm_start_particle_ids.txt"
        identity_id_file.write_text(
            "".join(f"{particle_id}\n" for particle_id in range(1, plan.particle_count + 1)),
            encoding="utf-8",
        )
        identity_entity_map = {
            particle_id: particle_id
            for particle_id in range(1, plan.particle_count + 1)
        }
        write_target_file(
            target_file,
            targets_in_neper_entity_order(logical_targets, identity_entity_map),
        )
        seed = _candidate_seeds(plan, max(attempts, stage_id + 1))[
            min(stage_id, max(attempts, stage_id + 1) - 1)
        ]
        stage_report: Dict[str, object] = {
            "stage_id": stage_id,
            "kind": "continuation_trial",
            "lambda": trial_lambda,
            "accepted_lambda_before_trial": progress.lambda_value,
            "attempted_delta_lambda": progress.delta_lambda,
            "target_file": _relative_artifact(target_file, outdir),
            "source_tessellation": _relative_artifact(
                accepted_base.with_suffix(".tess"), outdir
            ),
            "seed": seed,
            "attempts": [],
        }
        weight_topology, weight_cells, weight_report = _run_capacity_feedback_attempt(
            neper=neper,
            stage_dir=stage_dir,
            plan=plan,
            seed=seed,
            source_tessellation=accepted_base.with_suffix(".tess"),
            target_file=target_file,
            id_file=identity_id_file,
            container_targets=logical_targets,
            max_relative_difference=max_relative_difference,
            maximum_evaluations=min(1000, maximum_iterations),
        )
        stage_report["attempts"].append(weight_report)
        selected_weight_base = stage_dir / "capacity_feedback"
        selected_weight_log = stage_dir / "capacity_feedback.log"
        if not bool(weight_report.get("admissible")):
            weight_topology, weight_cells, weight_report = _run_continuation_attempt(
                neper=neper,
                stage_dir=stage_dir,
                plan=plan,
                seed=seed,
                base="weight_correction",
                target_file=target_file,
                id_file=identity_id_file,
                source_tessellation=accepted_base.with_suffix(".tess"),
                degrees="w",
                max_relative_difference=max_relative_difference,
                container_targets=logical_targets,
                maximum_iterations=maximum_iterations,
            )
            stage_report["attempts"].append(weight_report)
            selected_weight_base = stage_dir / "weight_correction"
            selected_weight_log = stage_dir / "weight_correction.log"
        selected = None
        if (
            weight_topology is not None
            and weight_cells is not None
            and bool(weight_report["admissible"])
        ):
            selected = (
                weight_topology,
                weight_cells,
                weight_report,
                selected_weight_base,
                selected_weight_log,
            )
        else:
            invalid_or_impossible = bool(weight_report.get("invalid_cell_ids")) or bool(
                weight_report.get("impossible_particle_ids")
            )
            can_relax = (
                weight_topology is not None
                and weight_cells is not None
                and not invalid_or_impossible
                and bool(weight_report.get("stcell_cross_check", {}).get("valid"))
            )
            if can_relax:
                relax_topology, relax_cells, relax_report = _run_continuation_attempt(
                    neper=neper,
                    stage_dir=stage_dir,
                    plan=plan,
                    seed=seed,
                    base="bounded_relaxation",
                    target_file=target_file,
                    id_file=identity_id_file,
                    source_tessellation=stage_dir / "weight_correction.tess",
                    degrees=(
                        "x,y,w" if plan.spatial_dimension == 2 else "x,y,z,w"
                    ),
                    maximum_delta=format(
                        _average_container_equivalent_diameter(plan) / 10.0,
                        ".17g",
                    ),
                    max_relative_difference=max_relative_difference,
                    container_targets=logical_targets,
                    maximum_iterations=min(1000, maximum_iterations),
                )
                stage_report["attempts"].append(relax_report)
                relax_selected = None
                if (
                    relax_topology is not None
                    and relax_cells is not None
                    and bool(relax_report["admissible"])
                ):
                    relax_selected = (
                        relax_topology,
                        relax_cells,
                        relax_report,
                        stage_dir / "bounded_relaxation",
                        stage_dir / "bounded_relaxation.log",
                    )
                if relax_topology is not None and relax_cells is not None:
                    correction_topology, correction_cells, correction_report = (
                        _run_continuation_attempt(
                            neper=neper,
                            stage_dir=stage_dir,
                            plan=plan,
                            seed=seed,
                            base="final_weight_correction",
                            target_file=target_file,
                            id_file=identity_id_file,
                            source_tessellation=stage_dir / "bounded_relaxation.tess",
                            degrees="w",
                            max_relative_difference=max_relative_difference,
                            container_targets=logical_targets,
                            maximum_iterations=maximum_iterations,
                        )
                    )
                    stage_report["attempts"].append(correction_report)
                    if (
                        correction_topology is not None
                        and correction_cells is not None
                        and bool(correction_report["admissible"])
                    ):
                        selected = (
                            correction_topology,
                            correction_cells,
                            correction_report,
                            stage_dir / "final_weight_correction",
                            stage_dir / "final_weight_correction.log",
                        )
                if selected is None and relax_selected is not None:
                    selected = relax_selected
            elif invalid_or_impossible or weight_report.get("null_cell_ids"):
                problem_ids = sorted(
                    {
                        int(value)
                        for key in (
                            "invalid_cell_ids",
                            "impossible_particle_ids",
                            "null_cell_ids",
                        )
                        for value in weight_report.get(key, [])
                    }
                )
                if problem_ids:
                    perturbed_positions = stage_dir / "perturbed_seed_positions.txt"
                    try:
                        _write_perturbed_seed_positions(
                            accepted_base.with_suffix(".tess"),
                            perturbed_positions,
                            plan=plan,
                            particle_ids=problem_ids,
                            seed=seed,
                        )
                        perturb_topology, perturb_cells, perturb_report = (
                            _run_continuation_attempt(
                                neper=neper,
                                stage_dir=stage_dir,
                                plan=plan,
                                seed=seed,
                                base="targeted_seed_perturbation",
                                target_file=target_file,
                                id_file=identity_id_file,
                                source_tessellation=accepted_base.with_suffix(".tess"),
                                coordinate_file=perturbed_positions,
                                degrees=(
                                    "x,y,w"
                                    if plan.spatial_dimension == 2
                                    else "x,y,z,w"
                                ),
                                maximum_delta=format(
                                    _average_container_equivalent_diameter(plan)
                                    / 20.0,
                                    ".17g",
                                ),
                                max_relative_difference=max_relative_difference,
                                container_targets=logical_targets,
                                maximum_iterations=min(1000, maximum_iterations),
                            )
                        )
                        perturb_report["perturbed_particle_ids"] = problem_ids
                        stage_report["attempts"].append(perturb_report)
                        perturb_selected = None
                        if (
                            perturb_topology is not None
                            and perturb_cells is not None
                            and bool(perturb_report["admissible"])
                        ):
                            perturb_selected = (
                                perturb_topology,
                                perturb_cells,
                                perturb_report,
                                stage_dir / "targeted_seed_perturbation",
                                stage_dir / "targeted_seed_perturbation.log",
                            )
                        if perturb_topology is not None and perturb_cells is not None:
                            final_topology, final_cells, final_report = (
                                _run_continuation_attempt(
                                    neper=neper,
                                    stage_dir=stage_dir,
                                    plan=plan,
                                    seed=seed,
                                    base="perturbation_weight_correction",
                                    target_file=target_file,
                                    id_file=identity_id_file,
                                    source_tessellation=(
                                        stage_dir / "targeted_seed_perturbation.tess"
                                    ),
                                    degrees="w",
                                    max_relative_difference=max_relative_difference,
                                    container_targets=logical_targets,
                                    maximum_iterations=maximum_iterations,
                                )
                            )
                            stage_report["attempts"].append(final_report)
                            if (
                                final_topology is not None
                                and final_cells is not None
                                and bool(final_report["admissible"])
                            ):
                                selected = (
                                    final_topology,
                                    final_cells,
                                    final_report,
                                    stage_dir / "perturbation_weight_correction",
                                    stage_dir / "perturbation_weight_correction.log",
                                )
                        if selected is None and perturb_selected is not None:
                            selected = perturb_selected
                    except (OSError, ValueError, PipelineError) as exc:
                        stage_report["attempts"].append(
                            {
                                "base": "targeted_seed_perturbation",
                                "admissible": False,
                                "failure_reason": "perturbation_setup_error",
                                "error": str(exc),
                                "perturbed_particle_ids": problem_ids,
                            }
                        )

        if selected is not None:
            topology, cells, selected_report, accepted_base, accepted_log = selected
            stage_report.update(
                {
                    "admissible": True,
                    "decision": "accept",
                    "failure_reason": None,
                    "selected_tessellation": _relative_artifact(
                        accepted_base.with_suffix(".tess"), outdir
                    ),
                    "selected_stcell": _relative_artifact(
                        accepted_base.with_suffix(".stcell"), outdir
                    ),
                    "selected_log": _relative_artifact(accepted_log, outdir),
                    "metrics": selected_report,
                }
            )
            progress = progress.accepted(maximum_step=0.20)
        else:
            stage_report.update(
                {
                    "admissible": False,
                    "decision": "revert",
                    "failure_reason": stage_report["attempts"][-1].get(
                        "failure_reason", "stage_not_admissible"
                    ),
                }
            )
            progress = progress.rejected()
        continuation_report["stages"].append(stage_report)
        continuation_report["lambda_final"] = progress.lambda_value
        continuation_report["next_delta_lambda"] = progress.delta_lambda
        _write_continuation_reports(outdir, continuation_report)
        stage_id += 1
        if (
            selected is None
            and progress.delta_lambda < minimum_step
            and progress.lambda_value < 1.0
        ):
            continuation_report["status"] = "blocked"
            continuation_report["failure_reason"] = "minimum_step_reached"
            continuation_report["last_admissible_lambda"] = progress.lambda_value
            _write_continuation_reports(outdir, continuation_report)
            raise PipelineError(
                "La continuacion se bloqueo antes de lambda=1; consulte "
                "container_continuation_report.json para el ultimo lambda admisible"
            )

    final_stage = continuation_report["stages"][-1]
    final_report = dict(final_stage["metrics"])
    final_report.update(
        {
            "strategy": "continuation",
            "lambda_final": 1.0,
            "continuation_stage_count": len(continuation_report["stages"]),
        }
    )
    continuation_report["status"] = "complete"
    continuation_report["lambda_final"] = 1.0
    continuation_report["failure_reason"] = None
    _copy_selected_container_outputs(
        outdir, base_path=accepted_base, log_path=accepted_log
    )
    _json_write(outdir / "container_report.json", final_report)
    _write_continuation_reports(outdir, continuation_report)
    return topology, cells, final_report


def _generate_containers(
    *,
    neper: Path,
    outdir: Path,
    plan: ParticleModelPlan,
    attempts: int,
    max_relative_difference: float,
    strategy: str = "direct",
    continuation_initial_step: float = 0.10,
    continuation_min_step: float = 0.00625,
    balanced_maximum_scale: float = 0.95,
    container_stage_maxiter: int = 10000,
    resume_container_search: Optional[Path] = None,
) -> Tuple[object, Tuple[ConvexCell, ...], Dict[str, object]]:
    if strategy == "direct":
        return _generate_containers_direct(
            neper=neper,
            outdir=outdir,
            plan=plan,
            attempts=attempts,
            max_relative_difference=max_relative_difference,
        )
    return _generate_containers_continuation(
        neper=neper,
        outdir=outdir,
        plan=plan,
        attempts=attempts,
        max_relative_difference=max_relative_difference,
        initial_step=continuation_initial_step,
        minimum_step=continuation_min_step,
        balanced_maximum_scale=balanced_maximum_scale,
        maximum_iterations=container_stage_maxiter,
        resume_path=resume_container_search,
    )


def _geometry_targets(plan: ParticleModelPlan) -> Tuple[ParticleTarget, ...]:
    return tuple(
        ParticleTarget(
            particle_id=instance.particle_id,
            class_id=instance.class_id,
            target_measure=instance.target_particle_measure,
            container_id=instance.particle_id,
            target_diameter=instance.diameter_in,
        )
        for instance in plan.instances
    )


def _geometry_report(
    plan: ParticleModelPlan,
    geometry: ParticleMatrixGeometry,
    brep: GmshBRepResult,
) -> Dict[str, object]:
    particle_measure = geometry.particle_measure
    expected_interfaces = math.fsum(
        len(particle.facets) if geometry.dimension == 3 else len(particle.vertices)
        for particle in geometry.particles
    )
    actual_interfaces = math.fsum(len(ids) for ids in brep.interface_entity_ids.values())
    diameter_errors = [
        abs(particle.equivalent_diameter - float(particle.target_diameter))
        for particle in geometry.particles
        if particle.target_diameter is not None
    ]
    measure_errors = [
        abs(particle.final_measure - particle.target_measure)
        for particle in geometry.particles
    ]
    diameter_relative_errors = [
        abs(particle.equivalent_diameter - float(particle.target_diameter))
        / float(particle.target_diameter)
        for particle in geometry.particles
        if particle.target_diameter is not None
    ]
    measure_relative_errors = [
        error / particle.target_measure
        for error, particle in zip(measure_errors, geometry.particles)
    ]
    fraction_error = abs(geometry.particle_fraction - plan.particle_fraction)
    feature_tolerance = 1.0e-9
    minimum_features_valid = all(
        particle.minimum_edge_length
        >= particle.minimum_feature_size * (1.0 - feature_tolerance)
        and (
            geometry.dimension == 2
            or (
                particle.minimum_face_equivalent_diameter is not None
                and particle.minimum_face_equivalent_diameter
                >= particle.minimum_feature_size * (1.0 - feature_tolerance)
            )
        )
        for particle in geometry.particles
    )
    checks = {
        "particle_count": len(geometry.particles) == plan.particle_count,
        "one_particle_per_container": len(
            {particle.container_id for particle in geometry.particles}
        )
        == plan.particle_count,
        "integer_counts": sum(item.integer_count for item in plan.classes)
        == plan.particle_count,
        "gradation": plan.gradation_acceptable,
        "container_targets_sum_to_domain": math.isclose(
            math.fsum(plan.container_targets), plan.domain_measure, rel_tol=1e-12
        ),
        "strict_homothety": all(
            0.0 < particle.scale_factor < 1.0 for particle in geometry.particles
        ),
        "equivalent_diameters": max(diameter_relative_errors, default=0.0)
        <= 1e-9,
        "particle_measures": max(measure_relative_errors, default=0.0) <= 1e-9,
        "single_matrix": brep.matrix_entity_id > 0,
        "positive_matrix_measure": geometry.matrix_measure > 0.0,
        "particle_fraction": fraction_error <= 1e-9,
        "minimum_features": minimum_features_valid,
        "all_interfaces_identified": actual_interfaces == expected_interfaces,
        "physical_groups": {
            "MATRIX",
            "PARTICLE_MATRIX_INTERFACE",
            "X0",
            "X1",
            "Y0",
            "Y1",
        }.issubset(brep.physical_groups),
    }
    if geometry.dimension == 3:
        checks["physical_groups"] = bool(checks["physical_groups"]) and {
            "Z0",
            "Z1",
        }.issubset(brep.physical_groups)
    return {
        "valid": all(bool(value) for value in checks.values()),
        "checks": checks,
        "dimension": geometry.dimension,
        "particle_count": len(geometry.particles),
        "matrix_region_count": 1,
        "domain_measure": geometry.domain_measure,
        "particle_measure": particle_measure,
        "matrix_measure": geometry.matrix_measure,
        "particle_fraction": geometry.particle_fraction,
        "particle_fraction_target": plan.particle_fraction,
        "particle_fraction_absolute_error": fraction_error,
        "minimum_homothety_factor": min(
            particle.scale_factor for particle in geometry.particles
        ),
        "maximum_homothety_factor": max(
            particle.scale_factor for particle in geometry.particles
        ),
        "maximum_measure_absolute_error": max(measure_errors, default=0.0),
        "maximum_measure_relative_error": max(
            measure_relative_errors, default=0.0
        ),
        "maximum_diameter_absolute_error": max(diameter_errors, default=0.0),
        "maximum_diameter_relative_error": max(
            diameter_relative_errors, default=0.0
        ),
        "feature_regularization": {
            "enabled": any(
                particle.minimum_feature_size > 0.0
                for particle in geometry.particles
            ),
            "valid": minimum_features_valid,
            "regularized_particle_count": sum(
                particle.feature_regularized for particle in geometry.particles
            ),
            "regularization_operation_count": sum(
                particle.regularization_operation_count for particle in geometry.particles
            ),
            "minimum_requested_feature_size_in": min(
                (particle.minimum_feature_size for particle in geometry.particles),
                default=0.0,
            ),
            "minimum_original_edge_length_in": min(
                (
                    particle.original_minimum_edge_length
                    for particle in geometry.particles
                ),
                default=0.0,
            ),
            "minimum_final_edge_length_in": min(
                (particle.minimum_edge_length for particle in geometry.particles),
                default=0.0,
            ),
            "minimum_final_face_equivalent_diameter_in": (
                min(
                    particle.minimum_face_equivalent_diameter
                    for particle in geometry.particles
                    if particle.minimum_face_equivalent_diameter is not None
                )
                if geometry.dimension == 3
                else None
            ),
            "minimum_original_face_equivalent_diameter_in": (
                min(
                    particle.original_minimum_face_equivalent_diameter
                    for particle in geometry.particles
                    if particle.original_minimum_face_equivalent_diameter
                    is not None
                )
                if geometry.dimension == 3
                else None
            ),
        },
        "interface_entity_count": int(actual_interfaces),
        "particles": [
            {
                "particle_id": particle.particle_id,
                "class_id": particle.class_id,
                "container_id": particle.container_id,
                "container_measure": particle.container_measure,
                "centroid": list(particle.center),
                "final_centroid": list(particle.final_centroid),
                "homothety_factor": particle.scale_factor,
                "target_measure": particle.target_measure,
                "final_measure": particle.final_measure,
                "target_equivalent_diameter_in": particle.target_diameter,
                "final_equivalent_diameter_in": particle.equivalent_diameter,
                "feature_regularized": particle.feature_regularized,
                "minimum_feature_size_in": particle.minimum_feature_size,
                "regularization_operation_count": particle.regularization_operation_count,
                "original_vertex_count": particle.original_vertex_count,
                "final_vertex_count": len(particle.vertices),
                "original_facet_count": particle.original_facet_count,
                "final_facet_count": (
                    len(particle.vertices)
                    if geometry.dimension == 2
                    else len(particle.facets)
                ),
                "original_minimum_edge_length_in": (
                    particle.original_minimum_edge_length
                ),
                "original_minimum_face_equivalent_diameter_in": (
                    particle.original_minimum_face_equivalent_diameter
                ),
                "minimum_edge_length_in": particle.minimum_edge_length,
                "minimum_face_equivalent_diameter_in": (
                    particle.minimum_face_equivalent_diameter
                ),
                "geometry_entity_id": brep.particle_entity_ids[particle.particle_id],
                "interface_entity_ids": list(
                    brep.interface_entity_ids[particle.particle_id]
                ),
            }
            for particle in geometry.particles
        ],
    }


def _write_particle_shapes(
    path: Path, geometry: ParticleMatrixGeometry
) -> None:
    """Serializa la geometria final para visualizadores sin reinterpretar TESS."""

    _json_write(
        path,
        {
            "format_version": 1,
            "dimension": geometry.dimension,
            "domain_side": geometry.domain_side,
            "origin": list(geometry.origin),
            "particles": [
                {
                    "particle_id": particle.particle_id,
                    "class_id": particle.class_id,
                    "final_centroid": list(particle.final_centroid),
                    "vertices": [list(vertex) for vertex in particle.vertices],
                    "facets": [list(facet) for facet in particle.facets],
                    "feature_regularized": particle.feature_regularized,
                    "regularization_operation_count": particle.regularization_operation_count,
                    "minimum_feature_size_in": particle.minimum_feature_size,
                    "original_minimum_edge_length_in": (
                        particle.original_minimum_edge_length
                    ),
                    "original_minimum_face_equivalent_diameter_in": (
                        particle.original_minimum_face_equivalent_diameter
                    ),
                    "minimum_edge_length_in": particle.minimum_edge_length,
                    "minimum_face_equivalent_diameter_in": (
                        particle.minimum_face_equivalent_diameter
                    ),
                }
                for particle in geometry.particles
            ],
        },
    )


def _write_physical_groups(
    path: Path, brep: GmshBRepResult, geometry: ParticleMatrixGeometry
) -> None:
    _json_write(
        path,
        {
            "groups": {
                name: {"dimension": value[0], "geometry_entity_ids": list(value[1])}
                for name, value in brep.physical_groups.items()
            },
            "matrix_entity_id": brep.matrix_entity_id,
            "particles": [
                {
                    "particle_id": particle.particle_id,
                    "class_id": particle.class_id,
                    "geometry_entity_id": brep.particle_entity_ids[particle.particle_id],
                    "interface_entity_ids": list(
                        brep.interface_entity_ids[particle.particle_id]
                    ),
                }
                for particle in geometry.particles
            ],
        },
    )


def _write_enriched_instances(
    path: Path,
    plan: ParticleModelPlan,
    geometry: ParticleMatrixGeometry,
    brep: GmshBRepResult,
) -> None:
    by_id = {particle.particle_id: particle for particle in geometry.particles}
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            (
                "particle_id",
                "cell_id",
                "class_id",
                "diameter_in",
                "target_particle_measure",
                "target_container_measure",
                "real_container_measure",
                "centroid",
                "homothetic_factor",
                "final_particle_measure",
                "final_equivalent_diameter_in",
                "absolute_error",
                "relative_error",
                "geometry_entity_id",
            )
        )
        for instance in plan.instances:
            particle = by_id[instance.particle_id]
            error = abs(particle.final_measure - instance.target_particle_measure)
            writer.writerow(
                (
                    instance.particle_id,
                    particle.container_id,
                    instance.class_id,
                    format(instance.diameter_in, ".17g"),
                    format(instance.target_particle_measure, ".17g"),
                    format(instance.target_container_measure, ".17g"),
                    format(particle.container_measure, ".17g"),
                    json.dumps(particle.center, separators=(",", ":")),
                    format(particle.scale_factor, ".17g"),
                    format(particle.final_measure, ".17g"),
                    format(particle.equivalent_diameter, ".17g"),
                    format(error, ".17g"),
                    format(error / instance.target_particle_measure, ".17g"),
                    brep.particle_entity_ids[instance.particle_id],
                )
            )


def _mesh_with_gmsh(
    gmsh: Path,
    *,
    outdir: Path,
    geometry_file: Path,
    spatial_dimension: int,
) -> Path:
    output = outdir / "mesh_gmsh.msh"
    command = [
        str(gmsh),
        f"-{spatial_dimension}",
        geometry_file.name,
        "-order",
        "1",
    ]
    if spatial_dimension == 3:
        command.append("-optimize_netgen")
    command.extend(
        [
            "-format",
            "msh2",
            "-o",
            output.name,
        ]
    )
    run_command(command, outdir, outdir / "mesh_gmsh.log")
    if not output.is_file():
        raise PipelineError("Gmsh no genero mesh_gmsh.msh")
    return output


def run_particle_matrix_pipeline(args: argparse.Namespace) -> Dict[str, object]:
    """Ejecuta plan, contenedores, homotecia, matriz y mallado opcional."""

    _validate_arguments(args)
    outdir = args.outdir.expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    pipeline_started = time.perf_counter()
    timings: Dict[str, float] = {}
    plan: Optional[ParticleModelPlan] = None
    try:
        started = time.perf_counter()
        plan = build_particle_model_plan(
            args.gradation_file,
            spatial_dimension=args.spatial_dimension,
            particle_count=args.particle_count,
            particle_fraction=args.particle_fraction,
            gradation_tolerance=args.gradation_tolerance,
            seed=args.seed,
        )
        write_particle_model_outputs(plan, outdir)
        timings["planning_seconds"] = time.perf_counter() - started
        neper = find_executable("neper")
        gmsh = find_executable("gmsh") if args.mesher == "gmsh" else None
        started = time.perf_counter()
        _, containers, container_report = _generate_containers(
            neper=neper,
            outdir=outdir,
            plan=plan,
            attempts=args.container_attempts,
            max_relative_difference=args.max_volume_difference,
            strategy=args.container_strategy,
            continuation_initial_step=args.continuation_initial_step,
            continuation_min_step=args.continuation_min_step,
            balanced_maximum_scale=args.balanced_maximum_scale,
            container_stage_maxiter=args.container_stage_maxiter,
            resume_container_search=args.resume_container_search,
        )
        timings["container_generation_seconds"] = time.perf_counter() - started
        started = time.perf_counter()
        geometry = build_particle_matrix_geometry(
            containers,
            _geometry_targets(plan),
            plan.domain_side_length,
            minimum_feature_ratio=args.minimum_feature_ratio,
        )
        geometry_mesh_size = (
            float(args.mesh_size)
            if args.mesher == "gmsh" and args.mesh_size is not None
            else min(item.diameter_in for item in plan.classes) / 4.0
        )
        brep = write_gmsh_brep(
            outdir / "particle_matrix.geo", geometry, mesh_size=geometry_mesh_size
        )
        geometry_report = _geometry_report(plan, geometry, brep)
        _json_write(outdir / "particle_geometry_report.json", geometry_report)
        _write_particle_shapes(outdir / "particle_shapes.json", geometry)
        _write_physical_groups(outdir / "physical_groups.json", brep, geometry)
        _write_enriched_instances(
            outdir / "particle_instances.csv", plan, geometry, brep
        )
        timings["phase_geometry_seconds"] = time.perf_counter() - started

        mesh_report = None
        if gmsh is not None:
            started = time.perf_counter()
            mesh_path = _mesh_with_gmsh(
                gmsh,
                outdir=outdir,
                geometry_file=brep.path,
                spatial_dimension=plan.spatial_dimension,
            )
            mesh_report = validate_particle_mesh(
                mesh_path,
                spatial_dimension=plan.spatial_dimension,
                plan=plan,
                quality_threshold=args.quality_threshold,
            )
            _json_write(outdir / "mesh_gmsh_report.json", mesh_report)
            export_particle_mesh(mesh_path, outdir / "mesh_gmsh")
            timings["meshing_and_validation_seconds"] = (
                time.perf_counter() - started
            )

        valid = bool(container_report["admissible"]) and bool(
            geometry_report["valid"]
        )
        if mesh_report is not None:
            valid = valid and bool(mesh_report["valid"])
        summary: Dict[str, object] = {
            "valid": valid,
            "model": "particle-matrix",
            "requested_configuration": {
                "spatial_dimension": plan.spatial_dimension,
                "particle_count": plan.particle_count,
                "particle_fraction": plan.particle_fraction,
                "gradation_file": str(Path(args.gradation_file).resolve()),
                "gradation_tolerance": plan.gradation_tolerance,
                "seed": plan.seed,
                "boundary_policy": plan.boundary_policy,
                "itz_enabled": plan.itz_enabled,
                "mesher": args.mesher,
                "container_strategy": args.container_strategy,
                "container_attempts": args.container_attempts,
                "maximum_container_relative_difference": args.max_volume_difference,
                "continuation_initial_step": args.continuation_initial_step,
                "continuation_min_step": args.continuation_min_step,
                "balanced_maximum_scale": args.balanced_maximum_scale,
                "container_stage_maxiter": args.container_stage_maxiter,
                "minimum_feature_ratio": args.minimum_feature_ratio,
                "resume_container_search": str(args.resume_container_search)
                if args.resume_container_search is not None
                else None,
            },
            "derived_configuration": {
                "length_unit": plan.length_unit,
                "domain_side_length": plan.domain_side_length,
                "domain_measure": plan.domain_measure,
                "particle_measure": plan.total_particle_measure,
                "integer_counts": [item.integer_count for item in plan.classes],
                "continuous_counts": [item.continuous_count for item in plan.classes],
                "maximum_gradation_absolute_error": plan.max_absolute_error,
                "mesh_size": geometry_mesh_size if args.mesher == "gmsh" else None,
                "derived_seeds": {
                    "class_mixture": plan.mixture_seed,
                    "neper_candidates": plan.neper_seed,
                    "particle_shapes": plan.shape_seed,
                },
            },
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "neper": tool_version(neper),
                "gmsh": tool_version(gmsh) if gmsh is not None else None,
            },
            "container_tessellation": container_report,
            "phase_geometry": geometry_report,
            "mesh": mesh_report,
            "timings": {
                **timings,
                "total_seconds": time.perf_counter() - pipeline_started,
            },
            "outputs": {
                "particle_plan": "particle_plan.json",
                "container_tessellation": "container_tessellation.tess",
                "particle_matrix_geometry": "particle_matrix.geo",
                "particle_shapes": "particle_shapes.json",
                "mesh": "mesh_gmsh.msh" if mesh_report is not None else None,
            },
        }
        _json_write(outdir / "summary.json", summary)
        return summary
    except (PipelineError, OSError, ValueError, RuntimeError) as exc:
        pipeline_error = exc if isinstance(exc, PipelineError) else PipelineError(str(exc))
        continuation = None
        continuation_path = outdir / "container_continuation_report.json"
        if continuation_path.is_file():
            try:
                continuation = json.loads(
                    continuation_path.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError):
                continuation = None
        partial_summary: Dict[str, object] = {
            "valid": False,
            "partial": True,
            "model": "particle-matrix",
            "status": "failed",
            "error": str(pipeline_error),
            "requested_configuration": {
                "spatial_dimension": args.spatial_dimension,
                "particle_count": args.particle_count,
                "particle_fraction": args.particle_fraction,
                "gradation_file": str(Path(args.gradation_file).resolve())
                if args.gradation_file is not None
                else None,
                "gradation_tolerance": args.gradation_tolerance,
                "seed": args.seed,
                "mesher": args.mesher,
                "container_strategy": args.container_strategy,
                "maximum_container_relative_difference": args.max_volume_difference,
                "minimum_feature_ratio": args.minimum_feature_ratio,
            },
            "derived_configuration": {
                "domain_side_length": plan.domain_side_length,
                "domain_measure": plan.domain_measure,
                "integer_counts": list(plan.integer_counts),
            }
            if plan is not None
            else None,
            "container_continuation": continuation,
            "timings": {
                **timings,
                "total_seconds": time.perf_counter() - pipeline_started,
            },
        }
        _json_write(outdir / "summary.json", partial_summary)
        if pipeline_error is exc:
            raise
        raise pipeline_error from exc


__all__ = ["run_particle_matrix_pipeline"]
