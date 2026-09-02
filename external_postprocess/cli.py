"""Punto de entrada de línea de comandos del posprocesador externo."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from dataclasses import asdict, is_dataclass
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import fcntl
except ImportError:  # pragma: no cover - los servidores de campaña usan POSIX
    fcntl = None

from .boundary_conditions import apply_boundary_conditions
from .campaign import CaseSpec, campaign_manifest, derive_subseed, expand_campaign
from .config import (
    CampaignConfig,
    ConfigError,
    SamplingPolicy,
    convert_elastic_modulus,
    load_config,
)
from .export_2d import write_2d
from .export_3d import write_3d
from .placement import PlacementError, PlacementSettings, place_shapes
from .packing.irregular_slot_packing import certified_slot_portfolio_problems
from .packing.pybullet_sqp_exact import BACKEND_ALGORITHM_VERSION
from .packing.sqp_exact_finish import (
    relaxation_attempt_history_valid,
    sqp_worker_provenance_valid,
)
from .preview import write_previews
from .roundtrip import read_2d, read_3d, validate_roundtrip
from .shape_generation import (
    ConvexParticle,
    ShapeGenerationError,
    equivalent_diameter,
    generate_shape,
    measure_aspect_ratio,
    polygon_signed_area,
    polyhedron_volume,
    section_particles,
)
from .size_sampling import SampleResult, SizeSamplingError, sample_case
from .topology import Topology, build_topology
from .validation import (
    ValidationError,
    validate_geometry,
    validate_output_files,
    validate_topology,
    write_json,
)


class ExternalPostprocessError(RuntimeError):
    """Representa un fallo controlado con un diagnóstico breve para el usuario."""


def _lengths(config: CampaignConfig) -> tuple[float, ...]:
    if config.dimension == 2:
        return config.box.Lx, config.box.Ly
    assert config.box.Lz is not None
    return config.box.Lx, config.box.Ly, config.box.Lz


def _generation_dimension(config: CampaignConfig) -> int:
    return (
        3
        if config.sampling_policy is SamplingPolicy.STEREOLOGICAL_SECTION
        else config.dimension
    )


def _generation_lengths(config: CampaignConfig) -> tuple[float, ...]:
    if _generation_dimension(config) == 2:
        return config.box.Lx, config.box.Ly
    assert config.box.Lz is not None
    return config.box.Lx, config.box.Ly, config.box.Lz


def _jsonable(value: object) -> object:
    if is_dataclass(value):
        return {key: _jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _ensure_output_directory(path: Path, overwrite: bool) -> None:
    if path.exists() and not path.is_dir():
        raise ExternalPostprocessError(f"La salida existe y no es un directorio: {path}")
    if path.is_dir() and any(path.iterdir()) and not overwrite:
        raise ExternalPostprocessError(
            f"El directorio de salida no está vacío: {path}. Use --overwrite para actualizarlo."
        )
    path.mkdir(parents=True, exist_ok=True)


def _clean_known_outputs(directory: Path, *, campaign_case: bool) -> None:
    """Elimina solo archivos propios de la herramienta en un destino sobrescrito."""

    if campaign_case:
        _assert_owned_case_tree_safe(directory)

    names = {
        "Input_nodos.txt", "input_elements.txt", "Input_caras.txt", "Input_aristas.txt",
        "preview.png", "preview.vtm", "preview_particles.vtp", "preview_domain.vtp",
    }
    if campaign_case:
        names.update(
            {
                "audit/resolved_config.json", "audit/sampled_inclusions.csv",
                "audit/placement_report.json", "audit/section_report.json",
                "audit/topology_report.json", "audit/validation_report.json",
                "audit/roundtrip_report.json", "audit/failure_report.json",
                "audit/completion_record.json",
            }
        )
    else:
        names.update(
            {
                "export_manifest.json", "audit/resolved_config.json",
                "audit/topology_report.json", "audit/validation_report.json",
                "audit/roundtrip_report.json",
            }
        )
    for name in names:
        path = directory / name
        if path.is_file() or path.is_symlink():
            path.unlink()


def _assert_owned_case_tree_safe(case_dir: Path) -> None:
    """Rechaza enlaces y entradas desconocidas antes de cualquier eliminación."""

    if case_dir.is_symlink():
        raise ExternalPostprocessError(
            f"Se rechaza el directorio de caso simbólico: {case_dir}"
        )
    if not case_dir.exists():
        return
    if not case_dir.is_dir():
        raise ExternalPostprocessError(
            f"La ruta de caso existente no es un directorio: {case_dir}"
        )
    root_files = {
        "Input_nodos.txt",
        "input_elements.txt",
        "Input_caras.txt",
        "Input_aristas.txt",
        "preview.png",
        "preview.vtm",
        "preview_particles.vtp",
        "preview_domain.vtp",
    }
    audit_files = {
        "resolved_config.json",
        "sampled_inclusions.csv",
        "placement_report.json",
        "section_report.json",
        "topology_report.json",
        "validation_report.json",
        "roundtrip_report.json",
        "failure_report.json",
        "completion_record.json",
    }
    for entry in case_dir.iterdir():
        if entry.is_symlink():
            raise ExternalPostprocessError(
                f"Se rechaza el enlace simbólico dentro del caso: {entry}"
            )
        if entry.name == "audit":
            if not entry.is_dir():
                raise ExternalPostprocessError(
                    f"El audit del caso no es un directorio regular: {entry}"
                )
            for audit_entry in entry.iterdir():
                if (
                    audit_entry.is_symlink()
                    or not audit_entry.is_file()
                    or audit_entry.name not in audit_files
                ):
                    raise ExternalPostprocessError(
                        f"El caso contiene un artefacto audit no administrado: {audit_entry}"
                    )
        elif not entry.is_file() or entry.name not in root_files:
            raise ExternalPostprocessError(
                f"El caso contiene un artefacto no administrado: {entry}"
            )


def _prepare_owned_case_for_regeneration(case_dir: Path) -> None:
    """Limpia solo artefactos propios y rechaza cualquier residuo desconocido."""

    _assert_owned_case_tree_safe(case_dir)
    if not case_dir.exists():
        return
    _clean_known_outputs(case_dir, campaign_case=True)
    audit = case_dir / "audit"
    if audit.is_dir() and not audit.is_symlink():
        try:
            audit.rmdir()
        except OSError:
            pass
    residue = sorted(path.relative_to(case_dir).as_posix() for path in case_dir.rglob("*"))
    if residue:
        raise ExternalPostprocessError(
            f"El caso {case_dir.name} contiene residuos no administrados; "
            f"se rechaza regenerarlo: {residue[:8]}"
        )


def _write_inclusions(path: Path, sample: SampleResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            (
                "particle_id",
                "class_id",
                "size_bin",
                "diameter_mm",
                "target_measure",
                "elongated",
                "target_aspect_ratio",
                "placement_order",
            )
        )
        for item in sample.inclusions:
            writer.writerow(
                (
                    item.particle_id,
                    item.class_id,
                    item.size_bin,
                    format(item.diameter, ".17g"),
                    format(item.target_measure, ".17g"),
                    1 if item.elongated else 0,
                    "" if item.target_aspect_ratio is None else format(item.target_aspect_ratio, ".17g"),
                    item.placement_order,
                )
            )


def _make_shapes(config: CampaignConfig, case: CaseSpec, sample: SampleResult) -> tuple[ConvexParticle, ...]:
    shape = config.shape_generation
    minimum_feature = float(shape["minimum_feature_size"])
    minimum_face_area = math.pi * minimum_feature * minimum_feature / 4.0
    generation_dimension = _generation_dimension(config)
    count_settings: dict[str, object]
    if "face_count_range" in shape:
        count_settings = {
            "face_count_range": tuple(shape["face_count_range"]),
        }
    else:
        vertex_count = int(shape["vertex_count"])
        count_settings = {"vertex_count_range": (vertex_count, vertex_count)}
    return tuple(
        generate_shape(
            inclusion,
            generation_dimension,
            derive_subseed(case.seed, "irregular_shape", int(inclusion.particle_id)),
            **count_settings,
            radial_jitter=float(shape["radial_jitter"]),
            elongated_aspect_range=config.elongated_particles.aspect_ratio_range,
            regular_aspect_range=tuple(shape["regular_aspect_ratio_range"]),
            elongated_threshold=config.elongated_particles.threshold,
            min_feature_size=minimum_feature,
            min_face_area=minimum_face_area if generation_dimension == 3 else 0.0,
            minimum_irregularity=float(shape.get("minimum_irregularity", 0.06)),
            minimum_parallel_angle_degrees=float(
                shape.get("minimum_parallel_angle_degrees", 2.0)
            ),
            minimum_radial_separation_ratio=float(
                shape.get("minimum_radial_separation_ratio", 0.0)
            ),
            polyhedron_strategy=str(
                shape.get("polyhedron_strategy", "random_halfspaces")
            ),
        )
        for inclusion in sample.inclusions
    )


def _place(config: CampaignConfig, case: CaseSpec, shapes: Sequence[ConvexParticle]):
    options = PlacementSettings(
        max_attempts_per_particle=int(config.placement["max_attempts_per_particle"]),
        max_restarts=int(config.placement["max_restarts"]),
        clearance=float(config.placement["clearance"]),
        tolerance=float(config.placement["tolerance"]),
        relaxation_steps=int(config.placement["relaxation_steps"]),
    )
    backend = str(config.placement.get("backend", "legacy_growth"))
    if backend == "legacy_growth":
        return place_shapes(
            shapes,
            _generation_lengths(config),
            derive_subseed(case.seed, "placement"),
            settings=options,
        )

        # Importa la capa opcional solo al seleccionarla para conservar intacta
        # la ruta de importación y ejecución heredada de los llamadores existentes.
    from .packing import solve_packing

    if backend == "pybullet_sqp_exact":
        # El backend productivo posee un espacio de configuración estricto. No
        # mezcla valores comunes ni opciones pertenecientes a blue_noise_fire.
        backend_settings = dict(config.placement["pybullet_sqp_exact"])
    else:
        backend_settings = {
            name: dict(config.placement[name])
            for name in ("blue_noise", "fire", "rotations", "exact_finish")
            if name in config.placement
        }
    return solve_packing(
        shapes,
        _generation_lengths(config),
        derive_subseed(case.seed, "placement"),
        options,
        backend=backend,
        backend_settings=backend_settings,
    )


def _validate_pybullet_sqp_exact_report(report: Mapping[str, Any]) -> None:
    """Rechaza por defecto si falla el contrato de evidencia final del backend."""

    if not isinstance(report, Mapping):
        raise ValidationError(
            "pybullet_sqp_exact rechazado antes de exportar: el reporte terminal "
            "no es un mapping"
        )
    failures: list[str] = []
    if report.get("backend") != "pybullet_sqp_exact":
        failures.append("backend no es pybullet_sqp_exact")
    if report.get("algorithm_version") != BACKEND_ALGORITHM_VERSION:
        failures.append(f"algorithm_version no es {BACKEND_ALGORITHM_VERSION}")
    if report.get("success") is not True:
        failures.append("success no es true")
    if type(report.get("restart_index")) is not int or report.get(
        "restart_index"
    ) != 0:
        failures.append("restart_index no es el entero cero")
    if type(report.get("restarts_used")) is not int or report.get(
        "restarts_used"
    ) != 0:
        failures.append("restarts_used no es el entero cero")

    initialization = report.get("initialization")
    initial_metrics = (
        initialization.get("initial_metrics")
        if isinstance(initialization, Mapping)
        else None
    )
    initializer_by_strategy = {
        "deterministic_global_layers_maxrect": (
            "certified_zero_contact_global_layers_maxrect"
        ),
        "deterministic_terminal_layer_exact_continuation": (
            "certified_zero_contact_terminal_layer_exact_continuation"
        ),
    }
    initialization_strategy = (
        initialization.get("strategy")
        if isinstance(initialization, Mapping)
        else None
    )
    if (
        not isinstance(initialization, Mapping)
        or initialization_strategy not in initializer_by_strategy
        or initialization.get("initial_state_exactly_separated") is not True
        or not isinstance(initial_metrics, Mapping)
        or set(initial_metrics)
        != {
            "contact_count",
            "wall_contact_count",
            "sum_delta_squared",
            "maximum_penetration",
        }
        or any(
            isinstance(initial_metrics[name], bool)
            or not isinstance(initial_metrics[name], (int, float, np.number))
            or not math.isfinite(float(initial_metrics[name]))
            or float(initial_metrics[name]) != 0.0
            for name in initial_metrics
        )
    ):
        failures.append("el estado inicial no demuestra separación exacta")
    pipeline = report.get("pipeline")
    if (
        not isinstance(pipeline, Mapping)
        or pipeline.get("initializer")
        != initializer_by_strategy.get(initialization_strategy)
    ):
        failures.append("el inicializador certificado cambió")
    certificate_problems = certified_slot_portfolio_problems(
        initialization,
        particle_count=report.get("particle_count"),
        seed=report.get("seed"),
        box_lower=report.get("box_lower"),
        box_upper=report.get("box_upper"),
        separation=report.get("clearance"),
        tolerance=report.get("tolerance"),
    )
    failures.extend(
        f"certificado del portafolio estructural 3D inválido: {problem}"
        for problem in certificate_problems
    )

    scale = report.get("final_uniform_scale")
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float, np.number))
        or not math.isfinite(float(scale))
        or float(scale) not in (1.0, 0.999)
    ):
        failures.append("final_uniform_scale no es 1.0 ni 0.999")

    for name in (
        "contact_count",
        "wall_contact_count",
        "sum_delta_squared",
        "maximum_penetration",
    ):
        value = report.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float, np.number))
            or not math.isfinite(float(value))
            or float(value) != 0.0
        ):
            failures.append(f"{name} no es exactamente cero")

    independent = report.get("independent_validation")
    if not isinstance(independent, Mapping) or independent.get("valid") is not True:
        failures.append("independent_validation.valid no es true")
    preservation = report.get("identity_and_shape")
    if not isinstance(preservation, Mapping) or preservation.get("valid") is not True:
        failures.append("identity_and_shape.valid no es true")
    elif isinstance(scale, (int, float, np.number)) and not isinstance(scale, bool):
        if preservation.get("uniform_scale") != float(scale):
            failures.append("identity_and_shape.uniform_scale no coincide")

    full_scale_succeeded = report.get("full_scale_solver_succeeded")
    full_scale_attempted = report.get("full_scale_solver_attempted")
    sqp_worker_executed = report.get("sqp_worker_executed")
    pybullet_worker_executed = report.get("pybullet_worker_executed")
    terminal_scale_policy = report.get("terminal_scale_policy")
    relaxation = report.get("uniform_scale_relaxation")
    if terminal_scale_policy not in (
        "full_scale_first",
        "prefer_relaxed_0.999",
    ):
        failures.append("terminal_scale_policy no es una política aprobada")
    if full_scale_attempted not in (True, False):
        failures.append("full_scale_solver_attempted no es booleano")
    if sqp_worker_executed not in (True, False):
        failures.append("sqp_worker_executed no es booleano")
    if pybullet_worker_executed not in (True, False):
        failures.append("pybullet_worker_executed no es booleano")
    pybullet_report = report.get("pybullet")
    if not isinstance(pybullet_report, Mapping):
        failures.append("pybullet no contiene procedencia")
    elif pybullet_report.get("worker_executed") is not pybullet_worker_executed:
        failures.append("pybullet difiere sobre la ejecución real del worker")
    elif pybullet_worker_executed is False and not (
        pybullet_report.get("skipped") is True
        and pybullet_report.get("reason")
        == "skipped_certified_zero_contact_initialization"
    ):
        failures.append("la omisión de PyBullet no tiene certificado inicial")
    if terminal_scale_policy == "full_scale_first" and full_scale_attempted is not True:
        failures.append("full_scale_first debe ejecutar el solucionador a escala 1")
    if full_scale_attempted is False and (
        terminal_scale_policy != "prefer_relaxed_0.999" or scale != 0.999
    ):
        failures.append("solo la ruta temprana 0.999 puede omitir el SQP")
    if scale == 1.0:
        if full_scale_succeeded is not True:
            failures.append("full_scale_solver_succeeded no es true a escala 1")
        if full_scale_attempted is not True:
            failures.append("escala 1 no demuestra ejecución del solucionador")
        if relaxation is not None:
            failures.append("escala 1 no debe declarar relajación uniforme")
    elif scale == 0.999:
        relaxed_metrics = (
            relaxation.get("final_metrics")
            if isinstance(relaxation, Mapping)
            else None
        )
        relaxed_independent = (
            relaxation.get("independent_validation")
            if isinstance(relaxation, Mapping)
            else None
        )
        relaxed_audit = (
            relaxation.get("uniform_scale_audit")
            if isinstance(relaxation, Mapping)
            else None
        )
        relaxed_zero = bool(
            isinstance(relaxed_metrics, Mapping)
            and set(relaxed_metrics)
            == {
                "contact_count",
                "wall_contact_count",
                "sum_delta_squared",
                "maximum_penetration",
            }
            and all(
                isinstance(relaxed_metrics[name], (int, float, np.number))
                and not isinstance(relaxed_metrics[name], bool)
                and math.isfinite(float(relaxed_metrics[name]))
                and float(relaxed_metrics[name]) == 0.0
                for name in relaxed_metrics
            )
        )
        if full_scale_succeeded is not False:
            failures.append("full_scale_solver_succeeded no es false a escala 0.999")
        if not (
            isinstance(relaxation, Mapping)
            and relaxation.get("attempted") is True
            and relaxation.get("success") is True
            and relaxation.get("uniform_scale") == 0.999
            and relaxed_zero
            and isinstance(relaxed_independent, Mapping)
            and relaxed_independent.get("valid") is True
            and isinstance(relaxed_audit, Mapping)
            and relaxed_audit.get("valid") is True
        ):
            failures.append("evidencia de relajación uniforme 0.999 inválida")

    finish_report = report.get("sqp_exact")
    versions = report.get("versions")
    if not isinstance(finish_report, Mapping):
        failures.append("sqp_exact no contiene el reporte de terminación")
    else:
        if finish_report.get("final_uniform_scale") != scale:
            failures.append("sqp_exact difiere sobre la escala final")
        if finish_report.get("full_scale_solver_succeeded") is not full_scale_succeeded:
            failures.append("sqp_exact difiere sobre el éxito a escala completa")
        if finish_report.get("uniform_scale_relaxation") != relaxation:
            failures.append("sqp_exact difiere sobre la relajación uniforme")
        if finish_report.get("full_scale_solver_attempted") is not full_scale_attempted:
            failures.append("sqp_exact difiere sobre la ejecución del solucionador")
        if finish_report.get("sqp_worker_executed") is not sqp_worker_executed:
            failures.append("sqp_exact difiere sobre la ejecución real del worker SQP")
        if finish_report.get("terminal_scale_policy") != terminal_scale_policy:
            failures.append("sqp_exact difiere sobre la política de escala")
        if not sqp_worker_provenance_valid(finish_report):
            failures.append("procedencia de ejecución del worker SQP inválida")
        if full_scale_attempted is False:
            if any(
                finish_report.get(name) is not None
                for name in ("sqp", "exact_handoff", "post_exact_sqp", "final_exact")
            ):
                failures.append("la ruta temprana declara etapas SQP no ejecutadas")
            if finish_report.get("continuation_stages") != []:
                failures.append("la ruta temprana declara continuaciones SQP")
        elif not isinstance(finish_report.get("sqp"), Mapping):
            failures.append("la ruta completa no contiene evidencia SQP")

        if not relaxation_attempt_history_valid(finish_report):
            failures.append("historial de intentos 0.999 incompleto o incoherente")

    if not isinstance(versions, Mapping):
        failures.append("versions no contiene procedencia de workers")
    elif sqp_worker_executed is False:
        if versions.get("osqp") != [] or any(
            versions.get(name) is not None
            for name in (
                "sqp_worker_python",
                "sqp_worker_executable",
                "sqp_numpy",
            )
        ):
            failures.append("el reporte finge versiones de un worker SQP no ejecutado")
    elif (
        not isinstance(versions.get("osqp"), list)
        or not versions["osqp"]
        or any(
            not isinstance(versions.get(name), str) or not versions[name].strip()
            for name in (
                "sqp_worker_python",
                "sqp_worker_executable",
                "sqp_numpy",
            )
        )
    ):
        failures.append("la ruta completa no demuestra procedencia del worker SQP")
    if isinstance(versions, Mapping):
        pybullet_versions = (
            versions.get("pybullet_distribution"),
            versions.get("pybullet_api_version"),
        )
        if pybullet_worker_executed is False and pybullet_versions != (None, None):
            failures.append("el reporte finge versiones de un worker PyBullet no ejecutado")
        elif pybullet_worker_executed is True and any(
            value is None for value in pybullet_versions
        ):
            failures.append("la ruta PyBullet ejecutada no demuestra sus versiones")
    if failures:
        raise ValidationError(
            "pybullet_sqp_exact rechazado antes de exportar: " + "; ".join(failures)
        )


def _export_and_roundtrip(
    topology: Topology,
    particles: Sequence[object],
    outdir: Path,
    materials: object,
    boundary_config: object,
    *,
    previews: bool,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    conditions = apply_boundary_conditions(topology, boundary_config)
    if topology.dimension == 2:
        exported = write_2d(
            topology,
            outdir,
            boundary_conditions=conditions,
            materials=materials,
        )
        loaded = read_2d(outdir, materials)
    else:
        exported = write_3d(
            topology,
            outdir,
            boundary_conditions=conditions,
            materials=materials,
        )
        loaded = read_3d(outdir, materials)
    roundtrip_report = validate_roundtrip(
        topology,
        loaded,
        boundary_conditions=conditions,
    )
    file_report = validate_output_files(
        outdir,
        topology.dimension,
        materials=materials,
    )
    if previews:
        write_previews(outdir, particles, topology.box)
    return (
        {name: str(path.name) for name, path in exported.as_dict().items()},
        _jsonable(roundtrip_report),
        file_report,
    )


def generate_case(
    config: CampaignConfig,
    case: CaseSpec,
    sample: SampleResult,
    case_dir: Path,
    *,
    previews: bool = True,
    write_completion: bool = True,
) -> dict[str, Any]:
    """Genera, valida, exporta y vuelve a leer un caso determinista."""

    audit = case_dir / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    _write_inclusions(audit / "sampled_inclusions.csv", sample)
    write_json(
        audit / "resolved_config.json",
        {
            **config.to_dict(),
            "case": case.to_dict(),
            "sample_report": sample.report,
        },
    )
    shapes = _make_shapes(config, case, sample)
    try:
        placement = _place(config, case, shapes)
    except PlacementError as exc:
        write_json(audit / "placement_report.json", exc.report)
        raise
    write_json(audit / "placement_report.json", placement.report)
    placement_backend = str(config.placement.get("backend", "legacy_growth"))
    if placement_backend == "pybullet_sqp_exact":
        _validate_pybullet_sqp_exact_report(placement.report)
    elif placement_backend == "irregular_slot_2d":
        from .packing.irregular_slot_packing_2d import (
            validate_irregular_slot_2d_report,
        )

        validate_irregular_slot_2d_report(placement.report)
    domain = _lengths(config)
    particles: Sequence[object] = placement.particles
    expected_elongated_fraction: float | None = sample.report.target_elongated_fraction
    if config.sampling_policy is SamplingPolicy.STEREOLOGICAL_SECTION:
        assert config.box.Lz is not None
        section_z = config.box.Lz / 2.0
        particles = section_particles(
            placement.particles,
            section_z,
            tolerance=float(config.placement["tolerance"]),
        )
        if not particles:
            raise ValidationError(
                f"La sección estereológica Z={section_z:.17g} no intersecta partículas"
            )
        expected_elongated_fraction = None
        write_json(
            audit / "section_report.json",
            {
                "valid": True,
                "plane": "Z",
                "coordinate_mm": section_z,
                "source_particle_count": len(placement.particles),
                "section_particle_count": len(particles),
                "observed_measure": math.fsum(item.target_measure for item in particles),
                "observed_fraction": math.fsum(item.target_measure for item in particles)
                / math.prod(domain),
                "note": "La distribución observada en el plano no se fuerza a igualar la volumétrica.",
            },
        )
    realized_target_fraction = (
        math.fsum(float(getattr(item, "target_measure")) for item in particles)
        / math.prod(domain)
    )
    expected_fraction = (
        realized_target_fraction
        if config.sampling_policy is SamplingPolicy.STEREOLOGICAL_SECTION
        else float(config.coarse_aggregate[case.coarse_aggregate_code])
    )
    geometry_report = validate_geometry(
        particles,
        domain,
        expected_fraction=expected_fraction,
        expected_elongated_fraction=expected_elongated_fraction,
        maximum_aspect_ratio=(
            None
            if config.sampling_policy is SamplingPolicy.STEREOLOGICAL_SECTION
            else float(config.shape_generation["regular_aspect_ratio_range"][1])
        ),
        face_count_range=(
            None
            if config.sampling_policy is SamplingPolicy.STEREOLOGICAL_SECTION
            or "face_count_range" not in config.shape_generation
            else tuple(config.shape_generation["face_count_range"])
        ),
        minimum_feature_size=float(config.shape_generation["minimum_feature_size"]),
        minimum_irregularity=float(
            config.shape_generation.get("minimum_irregularity", 0.06)
        ),
        minimum_parallel_angle_degrees=float(
            config.shape_generation.get("minimum_parallel_angle_degrees", 2.0)
        ),
        minimum_radial_separation_ratio=float(
            config.shape_generation.get("minimum_radial_separation_ratio", 0.0)
        ),
        minimum_unique_shape_fraction=0.99,
        maximum_shape_fingerprint_multiplicity=2,
        require_face_count_diversity=True,
        require_irregularity_diversity=True,
        measure_tolerance=(
            1.0e-8
            if config.sampling_policy is SamplingPolicy.STEREOLOGICAL_SECTION
            else float(config.sampling_tolerance)
        ),
        overlap_tolerance=float(config.placement["tolerance"]),
    )
    topology = build_topology(
        config.dimension,
        config.box,
        particles,
        config.materials,
        config.topology_profile.value,
    )
    topology_report = validate_topology(topology, domain)
    topology_report.update(
        {
            "profile": topology.profile,
            "matrix_element_count": sum(item.phase == "matrix" for item in topology.elements),
            "aggregate_element_count": sum(item.phase == "aggregate" for item in topology.elements),
            "interface_edge_count": sum(item.kind == "interface" for item in topology.edges),
            "interface_face_count": sum(item.kind == "interface" for item in topology.faces),
        }
    )
    write_json(audit / "topology_report.json", topology_report)
    files, roundtrip_report, file_report = _export_and_roundtrip(
        topology,
        particles,
        case_dir,
        config.materials,
        config.boundary_conditions,
        previews=previews,
    )
    validation_report = {
        "valid": True,
        "geometry": geometry_report,
        "topology": topology_report,
        "files": file_report,
    }
    write_json(audit / "validation_report.json", validation_report)
    write_json(audit / "roundtrip_report.json", roundtrip_report)
    row = {
        "case_id": case.case_id,
        "status": "ok",
        "seed": case.seed,
        "particle_count": len(particles),
        "requested_aggregate_fraction": config.coarse_aggregate[case.coarse_aggregate_code],
        "realized_aggregate_fraction": geometry_report["aggregate_fraction"],
        "gradation_error": sample.report.gradation_normalized_absolute_error,
        "requested_elongated_fraction": sample.report.target_elongated_fraction,
        "realized_elongated_fraction": geometry_report["elongated_fraction"],
        "node_count": len(topology.nodes),
        "element_count": len(topology.elements),
        "files": files,
    }
    if placement_backend in ("pybullet_sqp_exact", "irregular_slot_2d"):
        row.update(
            {
                "placement_backend": placement_backend,
                "final_uniform_scale": placement.report["final_uniform_scale"],
                "contact_count": placement.report["contact_count"],
                "wall_contact_count": placement.report["wall_contact_count"],
                "sum_delta_squared": placement.report["sum_delta_squared"],
                "maximum_penetration": placement.report["maximum_penetration"],
            }
        )
    if write_completion:
        _write_completion_record(case_dir, row, placement_backend, config, case)
    return row


_SUMMARY_FIELDS = (
    "case_id",
    "status",
    "seed",
    "particle_count",
    "requested_aggregate_fraction",
    "realized_aggregate_fraction",
    "gradation_error",
    "requested_elongated_fraction",
    "realized_elongated_fraction",
    "node_count",
    "element_count",
    "placement_backend",
    "final_uniform_scale",
    "contact_count",
    "wall_contact_count",
    "sum_delta_squared",
    "maximum_penetration",
    "error",
)

_COMPLETION_COMMON_FILES = (
    "audit/resolved_config.json",
    "audit/sampled_inclusions.csv",
    "audit/placement_report.json",
    "audit/topology_report.json",
    "audit/validation_report.json",
    "audit/roundtrip_report.json",
)


def _completion_files(dimension: int) -> tuple[str, ...]:
    exported = (
        ("Input_nodos.txt", "input_elements.txt")
        if dimension == 2
        else (
            "Input_nodos.txt",
            "input_elements.txt",
            "Input_caras.txt",
            "Input_aristas.txt",
        )
    )
    return exported + _COMPLETION_COMMON_FILES


def _json_digest(value: object) -> str:
    encoded = json.dumps(
        _jsonable(value), ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _regular_file_sha256(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"completion artifact is not a regular file: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _summary_row_payload(row: Mapping[str, object]) -> dict[str, str]:
    return {
        field: "" if row.get(field, "") is None else str(row.get(field, ""))
        for field in _SUMMARY_FIELDS
    }


def _write_completion_record(
    case_dir: Path,
    row: Mapping[str, object],
    backend: str,
    config: CampaignConfig,
    case: CaseSpec,
) -> None:
    files, directories = _case_completion_tree(case_dir)
    required = set(_completion_files(config.dimension))
    if not required.issubset(files):
        raise ValueError("completion tree is missing required generated artifacts")
    write_json(
        case_dir / "audit" / "completion_record.json",
        {
            "format_version": 1,
            "case_id": case.case_id,
            "backend": backend,
            "resolved_config_sha256": _json_digest(config.to_dict()),
            "row": _summary_row_payload(row),
            "row_sha256": _json_digest(_summary_row_payload(row)),
            "files": files,
            "directories": directories,
        },
    )


def _case_completion_tree(case_dir: Path) -> tuple[dict[str, str], list[str]]:
    files: dict[str, str] = {}
    directories: list[str] = []
    for path in sorted(case_dir.rglob("*")):
        relative = path.relative_to(case_dir).as_posix()
        if relative == "audit/completion_record.json":
            continue
        if path.is_symlink():
            raise ValueError(f"symlink is forbidden in completion tree: {path}")
        if path.is_dir():
            directories.append(relative)
        elif path.is_file():
            files[relative] = _regular_file_sha256(path)
        else:
            raise ValueError(f"unsupported entry in completion tree: {path}")
    return files, directories


def _write_summary(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            writer = csv.DictWriter(
                handle,
                fieldnames=_SUMMARY_FIELDS,
                extrasaction="ignore",
                lineterminator="\n",
            )
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {field: row.get(field, "") for field in _SUMMARY_FIELDS}
                )
            handle.flush()
            os.fsync(handle.fileno())
        Path(temporary_name).replace(path)
    finally:
        if temporary_name is not None:
            temporary = Path(temporary_name)
            if temporary.exists():
                temporary.unlink()


def _write_manifest(path: Path, value: Mapping[str, object]) -> None:
    """Reemplaza atómicamente un manifiesto regular sin seguir enlaces simbólicos."""

    if path.is_symlink():
        raise ExternalPostprocessError(
            f"Se rechaza el manifiesto de campaña simbólico: {path}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            json.dump(_jsonable(value), handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        Path(temporary_name).replace(path)
    finally:
        if temporary_name is not None:
            temporary = Path(temporary_name)
            if temporary.exists():
                temporary.unlink()


def _preflight_campaign_control_files(outdir: Path) -> None:
    for name, label in (
        ("campaign_manifest.json", "manifiesto"),
        ("campaign_summary.csv", "resumen"),
    ):
        path = outdir / name
        if path.is_symlink():
            raise ExternalPostprocessError(
                f"Se rechaza el {label} de campaña simbólico: {path}"
            )


def _read_regular_json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"resume artifact is not a regular file: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"resume artifact is not a JSON object: {path}")
    return value


def _valid_resumable_case(
    *,
    outdir: Path,
    row: Mapping[str, str],
    config: CampaignConfig,
    case: CaseSpec,
) -> bool:
    try:
        case_dir = outdir / "cases" / case.case_id
        audit = case_dir / "audit"
        if case_dir.is_symlink() or audit.is_symlink():
            return False
        completion_files = _completion_files(config.dimension)
        allowed_files = set(completion_files) | {
            "audit/completion_record.json",
            "audit/section_report.json",
            "preview.png",
            "preview.vtm",
            "preview_particles.vtp",
            "preview_domain.vtp",
        }
        completion = _read_regular_json(audit / "completion_record.json")
        if (
            completion.get("format_version") != 1
            or completion.get("case_id") != case.case_id
            or completion.get("backend")
            != str(config.placement.get("backend", "legacy_growth"))
            or completion.get("resolved_config_sha256")
            != _json_digest(config.to_dict())
        ):
            return False
        row_payload = _summary_row_payload(row)
        if completion.get("row") != row_payload:
            return False
        if completion.get("row_sha256") != _json_digest(row_payload):
            return False
        expected_files = completion.get("files")
        expected_directories = completion.get("directories")
        if (
            not isinstance(expected_files, dict)
            or not isinstance(expected_directories, list)
            or not set(completion_files).issubset(expected_files)
            or not set(expected_files).issubset(allowed_files)
            or expected_directories != ["audit"]
        ):
            return False
        actual_files, actual_directories = _case_completion_tree(case_dir)
        if actual_directories != expected_directories or actual_files != expected_files:
            return False

        resolved = _read_regular_json(audit / "resolved_config.json")
        if resolved.get("case") != case.to_dict():
            return False
        for key, value in config.to_dict().items():
            if resolved.get(key) != _jsonable(value):
                return False
        placement = _read_regular_json(audit / "placement_report.json")
        validation = _read_regular_json(audit / "validation_report.json")
        topology = _read_regular_json(audit / "topology_report.json")
        roundtrip = _read_regular_json(audit / "roundtrip_report.json")
        if validation.get("valid") is not True or roundtrip.get("valid") is not True:
            return False
        if topology.get("valid") is not True:
            return False
        for section in ("geometry", "topology", "files"):
            value = validation.get(section)
            if not isinstance(value, Mapping) or value.get("valid") is not True:
                return False
        if row.get("case_id") != case.case_id or row.get("status") != "ok":
            return False
        if row.get("seed") != str(case.seed):
            return False
        backend = str(config.placement.get("backend", "legacy_growth"))
        if backend in ("pybullet_sqp_exact", "irregular_slot_2d"):
            if backend == "pybullet_sqp_exact":
                _validate_pybullet_sqp_exact_report(placement)
            else:
                from .packing.irregular_slot_packing_2d import (
                    validate_irregular_slot_2d_report,
                )

                validate_irregular_slot_2d_report(placement)
            if row.get("placement_backend") != backend:
                return False
            for field in (
                "final_uniform_scale",
                "contact_count",
                "wall_contact_count",
                "sum_delta_squared",
                "maximum_penetration",
            ):
                if float(row.get(field, "nan")) != float(placement[field]):
                    return False
        return True
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def _load_resumable_rows(
    outdir: Path,
    *,
    config: CampaignConfig,
    cases: Mapping[str, CaseSpec],
) -> dict[str, dict[str, object]]:
    """Carga solo filas de casos completas en sentido criptográfico y semántico."""

    summary = outdir / "campaign_summary.csv"
    if summary.is_symlink():
        raise ExternalPostprocessError(
            f"Se rechaza el resumen de campaña simbólico: {summary}"
        )
    if not summary.is_file():
        return {}
    completed: dict[str, dict[str, object]] = {}
    seen: set[str] = set()
    with summary.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            case_id = row.get("case_id", "")
            if case_id in seen:
                raise ExternalPostprocessError(
                    f"campaign_summary.csv contiene un case_id duplicado: {case_id}"
                )
            seen.add(case_id)
            case = cases.get(case_id)
            if row.get("status") != "ok" or case is None:
                continue
            if _valid_resumable_case(
                outdir=outdir, row=row, config=config, case=case
            ):
                completed[case_id] = dict(row)
    return completed


def _isolated_canary_path_allowed(
    *,
    repository: Path,
    requested_outdir: Path,
    resolved_outdir: Path,
    case_id: str,
    approved_root_relative: Path = Path(
        "output/packing_research/gate_e/cli_canaries"
    ),
    protected_campaign_relative: Path = Path(
        "output/external_campaign_3d_w100"
    ),
) -> bool:
    approved_root = repository / approved_root_relative
    lexical = Path(
        os.path.abspath(os.path.expanduser(os.fspath(requested_outdir)))
    )
    if lexical.is_symlink():
        return False
    if lexical.parent != approved_root:
        return False
    if re.fullmatch(rf"{re.escape(case_id)}_run[0-9]{{2}}", lexical.name) is None:
        return False
    current = approved_root
    while current != repository:
        if current.is_symlink():
            return False
        current = current.parent
    if current != repository or repository.is_symlink():
        return False
    resolved_approved = approved_root.resolve(strict=False)
    if resolved_outdir.parent != resolved_approved:
        return False
    official = (repository / protected_campaign_relative).resolve(strict=False)
    if (
        resolved_outdir == official
        or official in resolved_outdir.parents
        or resolved_outdir in official.parents
    ):
        return False
    return not resolved_outdir.exists()


def _inside_official_campaign_tree(path: str | Path) -> bool:
    repository = Path(__file__).resolve().parents[1]
    officials = (
        (repository / "output" / "external_campaign_3d_w100").resolve(
            strict=False
        ),
        (
            repository / "output" / "external_campaign_irregular_3d_w100"
        ).resolve(strict=False),
        (
            repository / "output" / "external_campaign_3d_w100_randomized_v2"
        ).resolve(strict=False),
        (
            repository
            / "output"
            / "external_campaign_3d_w100_randomized_v3_irregular"
        ).resolve(strict=False),
        (
            repository
            / "output"
            / "external_campaign_2d_randomized_v3_irregular"
        ).resolve(strict=False),
    )
    candidate = Path(path).expanduser().resolve(strict=False)
    return any(candidate == official or official in candidate.parents for official in officials)


def _production_campaign_access(
    *,
    args: argparse.Namespace,
    config: CampaignConfig,
    outdir: Path,
    selected: Sequence[CaseSpec],
) -> dict[str, Any] | None:
    """Impone la Puerta E antes de que una campaña productiva toque su salida.

    Solo un caso nombrado explícitamente puede ejecutarse sin autorización y
    únicamente en una ruta todavía inexistente. Esta excepción corresponde al
    canario aislado: no puede reanudar, sobrescribir, usar ``--limit`` ni
    alcanzar el directorio de la campaña oficial.
    """

    backend = str(config.placement.get("backend", "legacy_growth"))
    authorization = getattr(args, "authorization", None)
    repository = Path(__file__).resolve().parents[1]
    from .gate_e_authorization import (
        OFFICIAL_CAMPAIGN_RELATIVE as LEGACY_OFFICIAL_CAMPAIGN_RELATIVE,
        PRODUCTION_CONFIG_RELATIVE as LEGACY_PRODUCTION_CONFIG_RELATIVE,
        PRODUCTION_CONFIG_SHA256 as LEGACY_PRODUCTION_CONFIG_SHA256,
    )
    from .irregular_campaign import (
        CANARY_ROOT_RELATIVE as IRREGULAR_CANARY_ROOT_RELATIVE,
        OFFICIAL_CAMPAIGN_RELATIVE as IRREGULAR_OFFICIAL_CAMPAIGN_RELATIVE,
        PRODUCTION_CONFIG_RELATIVE as IRREGULAR_PRODUCTION_CONFIG_RELATIVE,
        PRODUCTION_CONFIG_SHA256 as IRREGULAR_PRODUCTION_CONFIG_SHA256,
    )
    from .irregular_campaign_2d import (
        CANARY_ROOT_RELATIVE as IRREGULAR_2D_CANARY_ROOT_RELATIVE,
        OFFICIAL_CAMPAIGN_RELATIVE as IRREGULAR_2D_OFFICIAL_CAMPAIGN_RELATIVE,
        PRODUCTION_CONFIG_RELATIVE as IRREGULAR_2D_PRODUCTION_CONFIG_RELATIVE,
        PRODUCTION_CONFIG_SHA256 as IRREGULAR_2D_PRODUCTION_CONFIG_SHA256,
    )

    protected_roots = tuple(
        repository.joinpath(*relative.parts).resolve(strict=False)
        for relative in (
            LEGACY_OFFICIAL_CAMPAIGN_RELATIVE,
            IRREGULAR_OFFICIAL_CAMPAIGN_RELATIVE,
            IRREGULAR_2D_OFFICIAL_CAMPAIGN_RELATIVE,
        )
    )
    overlaps_official = any(
        outdir == root or root in outdir.parents or outdir in root.parents
        for root in protected_roots
    )
    raw_config = Path(
        os.path.abspath(os.path.expanduser(os.fspath(args.config)))
    )
    supplied_config = raw_config.resolve(strict=False)
    supplied_sha256 = (
        hashlib.sha256(supplied_config.read_bytes()).hexdigest()
        if supplied_config.is_file() and not raw_config.is_symlink()
        else None
    )
    profiles = (
        {
            "name": "legacy",
            "config": repository.joinpath(*LEGACY_PRODUCTION_CONFIG_RELATIVE.parts),
            "sha256": LEGACY_PRODUCTION_CONFIG_SHA256,
            "official": LEGACY_OFFICIAL_CAMPAIGN_RELATIVE,
            "canary": Path("output/packing_research/gate_e/cli_canaries"),
            "authorization": "legacy",
            "backend": "pybullet_sqp_exact",
        },
        {
            "name": "irregular",
            "config": repository.joinpath(*IRREGULAR_PRODUCTION_CONFIG_RELATIVE.parts),
            "sha256": IRREGULAR_PRODUCTION_CONFIG_SHA256,
            "official": IRREGULAR_OFFICIAL_CAMPAIGN_RELATIVE,
            "canary": Path(*IRREGULAR_CANARY_ROOT_RELATIVE.parts),
            "authorization": "irregular",
            "backend": "pybullet_sqp_exact",
        },
        {
            "name": "irregular_2d",
            "config": repository.joinpath(
                *IRREGULAR_2D_PRODUCTION_CONFIG_RELATIVE.parts
            ),
            "sha256": IRREGULAR_2D_PRODUCTION_CONFIG_SHA256,
            "official": IRREGULAR_2D_OFFICIAL_CAMPAIGN_RELATIVE,
            "canary": Path(*IRREGULAR_2D_CANARY_ROOT_RELATIVE.parts),
            "authorization": "irregular_2d",
            "backend": "irregular_slot_2d",
        },
    )
    profile = next(
        (
            item
            for item in profiles
            if supplied_config == item["config"]
            and supplied_sha256 == item["sha256"]
            and backend == item["backend"]
        ),
        None,
    )
    if overlaps_official and (profile is None or authorization is None):
        raise ExternalPostprocessError(
            "El output oficial y todos sus descendientes están protegidos: "
            "se requiere la configuración, el backend y la autorización productiva exactos"
        )
    if profile is None and authorization is not None:
        raise ExternalPostprocessError(
            "--authorization requiere una configuración y un backend productivos registrados"
        )
    if profile is None and backend == "pybullet_sqp_exact":
        raise ExternalPostprocessError(
            "pybullet_sqp_exact requiere una configuración productiva registrada "
            "y su SHA-256 aprobado"
        )
    if profile is None:
        return None
    official_relative = profile["official"]
    assert isinstance(official_relative, PurePosixPath)
    official_root = repository.joinpath(*official_relative.parts).resolve(strict=False)

    if args.overwrite:
        raise ExternalPostprocessError(
            "los perfiles productivos rechazan --overwrite: sus casos "
            "protegidos nunca pueden limpiarse ni regenerarse"
        )

    explicit_cases = tuple(args.case or ())
    case_id = explicit_cases[0] if len(explicit_cases) == 1 else ""
    isolated_canary = (
        len(explicit_cases) == 1
        and len(selected) == 1
        and args.limit is None
        and not args.resume
        and _isolated_canary_path_allowed(
            repository=repository,
            requested_outdir=args.outdir,
            resolved_outdir=outdir,
            case_id=case_id,
            approved_root_relative=profile["canary"],
            protected_campaign_relative=Path(*official_relative.parts),
        )
    )
    if authorization is None:
        if not isolated_canary:
            raise ExternalPostprocessError(
                "Puerta E cerrada: el perfil productivo requiere --authorization "
                "para selección múltiple/completa, --limit, salidas existentes "
                "o --resume. Solo se permite un --case aislado en un outdir nuevo "
                f"{profile['canary']}/<case_id>_runNN."
            )
        return {
            "mode": "isolated_canary",
            "campaign_execution_allowed": False,
            "protected_case_ids": [],
            "protected_case_rows": [],
        }

    expected_cases = tuple(expand_campaign(config))
    if (
        outdir != official_root
        or not args.resume
        or bool(explicit_cases)
        or args.limit is not None
        or len(selected) != 72
        or tuple(case.case_id for case in selected)
        != tuple(case.case_id for case in expected_cases)
    ):
        raise ExternalPostprocessError(
            "La autorización de Puerta E solo permite reanudar la selección "
            "productiva completa e implícita de 72 casos en el outdir oficial: "
            "use --resume sin --case, --limit ni --overwrite"
        )
    _preflight_campaign_control_files(outdir)

    authorization_profile = profile["authorization"]
    if authorization_profile == "legacy":
        from .gate_e_authorization import (
            GateEAuthorizationError,
            validate_gate_e_authorization,
        )

        try:
            validated = validate_gate_e_authorization(
                authorization_path=authorization,
                repository_root=Path(__file__).resolve().parents[1],
                production_config=args.config,
                campaign_outdir=outdir,
                backend=backend,
            )
        except GateEAuthorizationError as exc:
            raise ExternalPostprocessError(
                f"Autorización de Puerta E rechazada: {exc}"
            ) from exc
    elif authorization_profile == "irregular":
        from .irregular_gate_e_authorization import (
            IrregularGateEAuthorizationError,
            validate_irregular_gate_e_authorization,
        )

        try:
            validated = validate_irregular_gate_e_authorization(
                authorization_path=authorization,
                repository_root=Path(__file__).resolve().parents[1],
                production_config=args.config,
                campaign_outdir=outdir,
                backend=backend,
            )
        except IrregularGateEAuthorizationError as exc:
            raise ExternalPostprocessError(
                f"Autorización irregular de Puerta E rechazada: {exc}"
            ) from exc
    else:
        from .irregular_gate_2d_authorization import (
            IrregularGate2DAuthorizationError,
            validate_irregular_gate_2d_authorization,
        )

        try:
            validated = validate_irregular_gate_2d_authorization(
                authorization_path=authorization,
                repository_root=Path(__file__).resolve().parents[1],
                production_config=args.config,
                campaign_outdir=outdir,
                backend=backend,
            )
        except IrregularGate2DAuthorizationError as exc:
            raise ExternalPostprocessError(
                f"Autorización irregular 2D rechazada: {exc}"
            ) from exc
    validated["authorization_profile"] = authorization_profile
    validated["mode"] = "authorized_campaign"
    return validated


@contextmanager
def _campaign_execution_lock(outdir: Path, *, enabled: bool):
    if not enabled:
        yield
        return
    if fcntl is None:
        raise ExternalPostprocessError(
            "No está disponible el lock POSIX obligatorio de la campaña productiva"
        )
    if outdir.is_symlink():
        raise ExternalPostprocessError(
            f"Se rechaza el directorio productivo simbólico: {outdir}"
        )
    outdir.mkdir(parents=True, exist_ok=True)
    if not outdir.is_dir():
        raise ExternalPostprocessError(
            f"La salida productiva no es un directorio: {outdir}"
        )
    lock_path = outdir / ".gate_e_campaign.lock"
    if lock_path.is_symlink():
        raise ExternalPostprocessError(f"Se rechaza el lock simbólico: {lock_path}")
    flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(lock_path, flags, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ExternalPostprocessError(
                "Otra ejecución de la campaña productiva mantiene el lock exclusivo"
            ) from exc
        yield
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


def generate_campaign_command(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if config.topology_profile.value == "conforming_partition":
        raise ExternalPostprocessError(
            "generate-campaign crea partículas poligonales/poliédricas generales; "
            "conforming_partition se admite en export-existing únicamente para rectángulos/cajas alineados. "
            "Use single_matrix para la campaña generada."
        )
    all_cases = expand_campaign(config)
    requested = set(args.case or ())
    unknown = requested - {case.case_id for case in all_cases}
    if unknown:
        raise ExternalPostprocessError(f"Casos desconocidos: {', '.join(sorted(unknown))}")
    selected = tuple(case for case in all_cases if not requested or case.case_id in requested)
    if args.limit is not None:
        selected = selected[: args.limit]
    if not selected:
        raise ExternalPostprocessError("La selección no contiene casos")

    outdir = Path(args.outdir).resolve()
    production_access = _production_campaign_access(
        args=args,
        config=config,
        outdir=outdir,
        selected=selected,
    )

    with _campaign_execution_lock(
        outdir,
        enabled=(
            production_access is not None
            and production_access.get("mode") == "authorized_campaign"
        ),
    ):
        return _generate_campaign_prevalidated(
            args=args,
            config=config,
            all_cases=all_cases,
            selected=selected,
            outdir=outdir,
            production_access=production_access,
        )


def _generate_campaign_prevalidated(
    *,
    args: argparse.Namespace,
    config: CampaignConfig,
    all_cases: Sequence[CaseSpec],
    selected: Sequence[CaseSpec],
    outdir: Path,
    production_access: Mapping[str, Any] | None,
) -> int:

    _preflight_campaign_control_files(outdir)

    # Puerta de factibilidad obligatoria: no se crea ningún directorio de caso
    # hasta que todas las distribuciones seleccionadas aprueben la política.
    sampled: dict[str, SampleResult] = {}
    for case in selected:
        sampled[case.case_id] = sample_case(config, case)

    _ensure_output_directory(outdir, args.overwrite or args.resume)
    if args.overwrite:
        for name in ("campaign_manifest.json", "campaign_summary.csv"):
            path = outdir / name
            if path.is_file() or path.is_symlink():
                path.unlink()
        cases_root = outdir / "cases"
        if cases_root.is_dir():
            for previous_case in cases_root.iterdir():
                if previous_case.is_symlink() or not previous_case.is_dir():
                    raise ExternalPostprocessError(
                        f"Se rechaza la entrada de caso insegura: {previous_case}"
                    )
                _prepare_owned_case_for_regeneration(previous_case)
                try:
                    previous_case.rmdir()
                except OSError:
                    pass
    resumable = (
        _load_resumable_rows(
            outdir,
            config=config,
            cases={case.case_id: case for case in all_cases},
        )
        if args.resume
        else {}
    )
    protected_rows: dict[str, dict[str, Any]] = {}
    if production_access is not None:
        protected_rows = {
            str(row["case_id"]): dict(row)
            for row in production_access.get("protected_case_rows", ())
        }
    rows: list[dict[str, Any]] = []
    authorized_campaign = (
        production_access is not None
        and production_access.get("mode") == "authorized_campaign"
    )

    def validate_runtime_binding() -> None:
        if not authorized_campaign:
            return
        authorization_profile = production_access.get("authorization_profile")
        if authorization_profile == "irregular":
            from .irregular_gate_e_authorization import (
                IrregularGateEAuthorizationError,
                validate_irregular_authorized_runtime_binding,
            )

            try:
                validate_irregular_authorized_runtime_binding(
                    authorization=production_access,
                    repository_root=Path(__file__).resolve().parents[1],
                    production_config=args.config,
                )
            except IrregularGateEAuthorizationError as exc:
                raise ExternalPostprocessError(
                    f"Binding irregular autorizado cambió: {exc}"
                ) from exc
        elif authorization_profile == "irregular_2d":
            from .irregular_gate_2d_authorization import (
                IrregularGate2DAuthorizationError,
                validate_irregular_gate_2d_runtime_binding,
            )

            try:
                validate_irregular_gate_2d_runtime_binding(
                    authorization=production_access,
                    repository_root=Path(__file__).resolve().parents[1],
                    production_config=args.config,
                )
            except IrregularGate2DAuthorizationError as exc:
                raise ExternalPostprocessError(
                    f"Binding irregular 2D autorizado cambió: {exc}"
                ) from exc
        else:
            from .gate_e_authorization import (
                GateEAuthorizationError,
                validate_authorized_runtime_binding,
            )

            try:
                validate_authorized_runtime_binding(
                    authorization=production_access,
                    repository_root=Path(__file__).resolve().parents[1],
                    production_config=args.config,
                )
            except GateEAuthorizationError as exc:
                raise ExternalPostprocessError(
                    f"Binding de ejecución autorizado cambió: {exc}"
                ) from exc

    for case in selected:
        case_dir = outdir / "cases" / case.case_id
        if case_dir.is_symlink():
            raise ExternalPostprocessError(
                f"Se rechaza el directorio de caso simbólico: {case_dir}"
            )
        if case.case_id in protected_rows:
            # La prevalidación de Puerta E ya verificó cada byte del directorio.
            # Reutiliza la fila histórica autorizada aunque un resumen nuevo e
            # interrumpido ya no la contenga.
            rows.append(protected_rows[case.case_id])
            _write_summary(outdir / "campaign_summary.csv", rows)
            continue
        if case.case_id in resumable:
            rows.append(resumable[case.case_id])
            _write_summary(outdir / "campaign_summary.csv", rows)
            continue
        if args.overwrite or args.resume:
            _prepare_owned_case_for_regeneration(case_dir)
        # Vuelve a comprobar el vínculo mutable entre código y entorno después
        # de decidir los saltos y justo antes de invocar un cálculo prolongado.
        validate_runtime_binding()
        try:
            row = generate_case(
                config,
                case,
                sampled[case.case_id],
                case_dir,
                previews=not args.no_previews,
                write_completion=not authorized_campaign,
            )
        except Exception as exc:
            failure = {
                "case_id": case.case_id,
                "status": "failed",
                "seed": case.seed,
                "error": f"{type(exc).__name__}: {exc}",
            }
            rows.append(failure)
            write_json(case_dir / "audit" / "failure_report.json", failure)
            _write_summary(outdir / "campaign_summary.csv", rows)
            if not args.continue_on_error:
                raise
            continue
        if authorized_campaign:
            try:
                # El caso solo se acepta si, después del cálculo, la fuente
                # exacta y los trabajadores activos aún coinciden con el permiso.
                validate_runtime_binding()
            except ExternalPostprocessError as exc:
                failure = {
                    "case_id": case.case_id,
                    "status": "failed",
                    "seed": case.seed,
                    "error": f"{type(exc).__name__}: {exc}",
                    "reason": "authorized_runtime_binding_changed",
                }
                rows.append(failure)
                write_json(case_dir / "audit" / "failure_report.json", failure)
                _write_summary(outdir / "campaign_summary.csv", rows)
                # Una variación del vínculo es un fallo de interbloqueo, nunca un
                # fallo aislado recuperable, ni siquiera con --continue-on-error.
                raise
            _write_completion_record(
                case_dir,
                row,
                str(config.placement.get("backend", "legacy_growth")),
                config,
                case,
            )
        rows.append(row)
        _write_summary(outdir / "campaign_summary.csv", rows)
    authorization_profile = (
        production_access.get("authorization_profile")
        if authorized_campaign
        else None
    )
    if authorized_campaign and authorization_profile not in (
        "irregular",
        "irregular_2d",
    ):
        from .gate_e_authorization import (
            GateEAuthorizationError,
            verify_authorized_historical_inventory,
        )

        try:
            verify_authorized_historical_inventory(
                authorization=production_access,
                repository_root=Path(__file__).resolve().parents[1],
                campaign_outdir=outdir,
            )
        except GateEAuthorizationError as exc:
            raise ExternalPostprocessError(
                f"Inventario histórico cambió durante la campaña: {exc}"
            ) from exc
    manifest = campaign_manifest(config)
    manifest.update(
        {
            "format_version": 1,
            "generator": "external_postprocess",
            "selected_case_count": len(selected),
            "selected_case_ids": [case.case_id for case in selected],
            "successful_case_count": sum(row["status"] == "ok" for row in rows),
            "failed_case_count": sum(row["status"] != "ok" for row in rows),
            "resolved_config": config.to_dict(),
        }
    )
    if production_access is not None:
        mode = production_access["mode"]
        manifest["gate_e_execution"] = {
            "mode": mode,
            "campaign_execution_allowed": production_access.get(
                "campaign_execution_allowed"
            ),
            "authorization_file_sha256": production_access.get(
                "authorization_file_sha256"
            ),
            "protected_case_ids": list(
                production_access.get("protected_case_ids", ())
            ),
            "provenance": (
                "irregular_gate_a_authorized_production"
                if mode == "authorized_campaign"
                and production_access.get("authorization_profile") == "irregular"
                else "irregular_2d_gate_authorized_production"
                if mode == "authorized_campaign"
                and production_access.get("authorization_profile") == "irregular_2d"
                else "mixed_preserved_historical_and_pybullet_sqp_exact"
                if mode == "authorized_campaign"
                else "isolated_irregular_2d_canary"
                if production_access.get("authorization_profile") == "irregular_2d"
                else "isolated_pybullet_sqp_exact_canary"
            ),
        }
    _write_manifest(outdir / "campaign_manifest.json", manifest)
    _write_summary(outdir / "campaign_summary.csv", rows)
    if authorized_campaign and authorization_profile == "irregular":
        from .irregular_gate_e_authorization import (
            IrregularGateEAuthorizationError,
            verify_irregular_authorized_campaign_results,
        )

        try:
            verify_irregular_authorized_campaign_results(
                authorization=production_access,
                repository_root=Path(__file__).resolve().parents[1],
                campaign_outdir=outdir,
            )
        except IrregularGateEAuthorizationError as exc:
            raise ExternalPostprocessError(
                f"Campaña irregular incompleta o inválida: {exc}"
            ) from exc
    elif authorized_campaign and authorization_profile == "irregular_2d":
        from .irregular_gate_2d_authorization import (
            IrregularGate2DAuthorizationError,
            verify_irregular_authorized_campaign_results_2d,
        )

        try:
            verify_irregular_authorized_campaign_results_2d(
                authorization=production_access,
                repository_root=Path(__file__).resolve().parents[1],
                campaign_outdir=outdir,
            )
        except IrregularGate2DAuthorizationError as exc:
            raise ExternalPostprocessError(
                f"Campaña irregular 2D incompleta o inválida: {exc}"
            ) from exc
    if any(row["status"] != "ok" for row in rows):
        raise ExternalPostprocessError("Uno o más casos fallaron; revise campaign_summary.csv")
    return 0


_LENGTH_TO_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4}


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ExternalPostprocessError(f"No se puede leer {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ExternalPostprocessError(f"JSON inválido en {path}:{exc.lineno}:{exc.colno}") from exc
    if not isinstance(value, dict):
        raise ExternalPostprocessError(f"{path} debe contener un objeto JSON")
    return value


def _existing_source(result_dir: Path) -> tuple[Path, dict[str, Any]]:
    candidates = (result_dir / "particle_shapes.json", result_dir / "geometry.json")
    for path in candidates:
        if path.is_file():
            return path, _read_json_object(path)
    raise ExternalPostprocessError(
        f"{result_dir} no contiene particle_shapes.json ni geometry.json compatible"
    )


def _existing_domain(raw: Mapping[str, Any], dimension: int, scale: float) -> tuple[float, ...]:
    if "box" in raw:
        box = raw["box"]
        if isinstance(box, Mapping):
            names = ("Lx", "Ly", "Lz")[:dimension]
            missing = [name for name in names if name not in box]
            if missing:
                raise ExternalPostprocessError(
                    f"La geometría existente no declara box.{missing[0]}"
                )
            values = tuple(box[name] for name in names)
        else:
            if isinstance(box, (str, bytes)):
                raise ExternalPostprocessError("geometry.box debe ser un objeto o una lista de longitudes")
            try:
                values = tuple(box)
            except TypeError as exc:
                raise ExternalPostprocessError(
                    "geometry.box debe ser un objeto o una lista de longitudes"
                ) from exc
    elif "domain" in raw:
        domain = raw["domain"]
        if isinstance(domain, (str, bytes)):
            raise ExternalPostprocessError("geometry.domain debe ser una lista de longitudes")
        try:
            values = tuple(domain)
        except TypeError as exc:
            raise ExternalPostprocessError("geometry.domain debe ser una lista de longitudes") from exc
    elif "domain_side" in raw:
        values = (raw["domain_side"],) * dimension
    else:
        raise ExternalPostprocessError("La geometría existente no declara box/domain/domain_side")
    if len(values) != dimension:
        raise ExternalPostprocessError("La dimensión del dominio existente no coincide")
    try:
        result = tuple(float(value) * scale for value in values)
    except (TypeError, ValueError) as exc:
        raise ExternalPostprocessError("El dominio existente contiene una longitud no numérica") from exc
    if any(not math.isfinite(value) or value <= 0.0 for value in result):
        raise ExternalPostprocessError("El dominio existente debe ser finito y positivo")
    return result


def _existing_materials(raw: Mapping[str, Any]) -> SimpleNamespace:
    materials = raw.get("materials")
    if not isinstance(materials, Mapping):
        raise ExternalPostprocessError("La configuración de exportación debe declarar materials")
    resolved: dict[str, SimpleNamespace] = {}
    for phase in ("matrix", "aggregate"):
        item = materials.get(phase)
        if not isinstance(item, Mapping) or "E" not in item or "nu" not in item:
            raise ExternalPostprocessError(f"materials.{phase} debe declarar E y nu")
        unit = str(item.get("E_unit", item.get("source_unit", "MPa")))
        material = SimpleNamespace(
            E=convert_elastic_modulus(float(item["E"]), unit, "MPa"),
            nu=float(item["nu"]),
        )
        if material.E <= 0.0 or not (-1.0 < material.nu < 0.5):
            raise ExternalPostprocessError(
                f"materials.{phase} debe cumplir E>0 y -1<nu<0.5"
            )
        resolved[phase] = material
    if (
        resolved["matrix"].E == resolved["aggregate"].E
        and resolved["matrix"].nu == resolved["aggregate"].nu
    ):
        raise ExternalPostprocessError(
            "Los materiales matrix y aggregate deben tener firmas (E, nu) diferentes"
        )
    return SimpleNamespace(**resolved)


def _existing_particles(raw: Mapping[str, Any], dimension: int, scale: float) -> tuple[ConvexParticle, ...]:
    rows = raw.get("particles")
    if not isinstance(rows, list) or not rows:
        raise ExternalPostprocessError("La geometría existente debe contener una lista particles no vacía")
    particles: list[ConvexParticle] = []
    for ordinal, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping) or "vertices" not in row:
            raise ExternalPostprocessError(f"particles[{ordinal - 1}] no contiene vertices")
        vertices = np.asarray(row["vertices"], dtype=float) * scale
        if vertices.ndim != 2 or vertices.shape[1] != dimension or not np.all(np.isfinite(vertices)):
            raise ExternalPostprocessError(f"particles[{ordinal - 1}] tiene vértices inválidos")
        raw_facets = row.get("facets", ())
        if not isinstance(raw_facets, list):
            raise ExternalPostprocessError(f"particles[{ordinal - 1}].facets debe ser una lista")
        facets_list: list[tuple[int, ...]] = []
        for face_number, face in enumerate(raw_facets):
            if not isinstance(face, list):
                raise ExternalPostprocessError(
                    f"particles[{ordinal - 1}].facets[{face_number}] debe ser una lista"
                )
            if any(isinstance(index, bool) or not isinstance(index, int) for index in face):
                raise ExternalPostprocessError(
                    f"particles[{ordinal - 1}].facets[{face_number}] contiene un índice no entero"
                )
            facets_list.append(tuple(face))
        facets = tuple(facets_list)
        if dimension == 2:
            if facets:
                raise ExternalPostprocessError(
                    f"particles[{ordinal - 1}] 2D debe usar facets=[]"
                )
            if polygon_signed_area(vertices) < 0.0:
                vertices = vertices[::-1]
            measure = abs(polygon_signed_area(vertices))
        else:
            if not facets:
                raise ExternalPostprocessError(f"particles[{ordinal - 1}] no contiene facets 3D")
            for face_number, face in enumerate(facets):
                if (
                    len(face) < 3
                    or len(set(face)) != len(face)
                    or any(index < 0 or index >= len(vertices) for index in face)
                ):
                    raise ExternalPostprocessError(
                        f"particles[{ordinal - 1}].facets[{face_number}] es inválida"
                    )
            measure = polyhedron_volume(vertices, facets)
        ratio = measure_aspect_ratio(vertices)
        particle_id = row.get("particle_id", ordinal)
        if isinstance(particle_id, bool) or not isinstance(particle_id, int) or particle_id < 1:
            raise ExternalPostprocessError(
                f"particles[{ordinal - 1}].particle_id debe ser un entero positivo"
            )
        particles.append(
            ConvexParticle(
                particle_id=particle_id,
                class_id=row.get("class_id", 0),
                size_bin=row.get("size_bin", "existing"),
                diameter=equivalent_diameter(measure, dimension),
                target_measure=measure,
                elongated=ratio > 3.0,
                target_aspect_ratio=ratio if ratio > 3.0 else None,
                vertices=vertices,
                facets=facets,
                aspect_ratio=ratio,
                measure=measure,
            )
        )
    return tuple(particles)


def export_existing_command(args: argparse.Namespace) -> int:
    if _inside_official_campaign_tree(args.outdir):
        raise ExternalPostprocessError(
            "export-existing no puede escribir en el árbol oficial protegido; "
            "Puerta E solo autoriza generate-campaign con pybullet_sqp_exact"
        )
    result_dir = Path(args.result_dir).resolve()
    source_path, geometry = _existing_source(result_dir)
    export_config = _read_json_object(Path(args.config).resolve())
    dimension = geometry.get("dimension", export_config.get("dimension", 0))
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension not in (2, 3):
        raise ExternalPostprocessError("La geometría existente debe declarar dimension 2 o 3")
    source_unit = export_config.get(
        "source_length_unit",
        geometry.get("length_unit", geometry.get("units", {}).get("length") if isinstance(geometry.get("units"), Mapping) else None),
    )
    if source_unit not in _LENGTH_TO_MM:
        raise ExternalPostprocessError(
            "Declare source_length_unit como mm, cm, m o in en la configuración de exportación"
        )
    scale = _LENGTH_TO_MM[str(source_unit)]
    domain = _existing_domain(geometry, dimension, scale)
    particles = _existing_particles(geometry, dimension, scale)
    materials = _existing_materials(export_config)
    boundary = export_config.get(
        "boundary_conditions",
        {"default": {axis: {"value": 0.0, "type": 2} for axis in ("x", "y", "z")[:dimension]}, "regions": []},
    )
    profile = str(export_config.get("topology_profile", "single_matrix"))
    outdir = Path(args.outdir).resolve()
    _ensure_output_directory(outdir, args.overwrite)
    if args.overwrite:
        _clean_known_outputs(outdir, campaign_case=False)
    geometry_report = validate_geometry(particles, domain)
    topology = build_topology(dimension, domain, particles, materials, profile)
    topology_report = validate_topology(topology, domain)
    files, roundtrip_report, file_report = _export_and_roundtrip(
        topology,
        particles,
        outdir,
        materials,
        boundary,
        previews=not args.no_previews,
    )
    audit = outdir / "audit"
    write_json(
        audit / "resolved_config.json",
        {
            "dimension": dimension,
            "source": str(source_path),
            "source_length_unit": source_unit,
            "output_units": {"length": "mm", "force": "N", "stress": "MPa"},
            "length_scale_to_mm": scale,
            "topology_profile": profile,
            "materials": export_config["materials"],
            "boundary_conditions": boundary,
        },
    )
    write_json(audit / "topology_report.json", topology_report)
    write_json(
        audit / "validation_report.json",
        {"valid": True, "geometry": geometry_report, "topology": topology_report, "files": file_report},
    )
    write_json(audit / "roundtrip_report.json", roundtrip_report)
    write_json(
        outdir / "export_manifest.json",
        {
            "format_version": 1,
            "generator": "external_postprocess",
            "mode": "export_existing",
            "dimension": dimension,
            "particle_count": len(particles),
            "source": str(source_path),
            "files": files,
        },
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m external_postprocess.cli",
        description="Generador externo auditable de geometrías partícula-matriz.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate = subparsers.add_parser("generate-campaign", help="Generar la campaña canónica de 72 casos")
    generate.add_argument("--config", type=Path, required=True)
    generate.add_argument("--outdir", type=Path, required=True)
    generate.add_argument(
        "--authorization",
        type=Path,
        help=(
            "Autorización atómica obligatoria para campañas productivas "
            "pybullet_sqp_exact o irregular_slot_2d"
        ),
    )
    generate.add_argument("--case", action="append", help="Limitar a un case_id; se puede repetir")
    generate.add_argument("--limit", type=int, help="Generar solo los primeros N casos seleccionados")
    output_mode = generate.add_mutually_exclusive_group()
    output_mode.add_argument("--overwrite", action="store_true", help="Permitir actualizar una salida no vacía")
    output_mode.add_argument(
        "--resume",
        action="store_true",
        help="Conservar casos válidos y reanudar casos faltantes o fallidos",
    )
    generate.add_argument("--continue-on-error", action="store_true")
    generate.add_argument("--no-previews", action="store_true")
    generate.set_defaults(handler=generate_campaign_command)

    existing = subparsers.add_parser("export-existing", help="Exportar una geometría compatible existente")
    existing.add_argument("--result-dir", type=Path, required=True)
    existing.add_argument("--config", type=Path, required=True)
    existing.add_argument("--outdir", type=Path, required=True)
    existing.add_argument("--overwrite", action="store_true")
    existing.add_argument("--no-previews", action="store_true")
    existing.set_defaults(handler=export_existing_command)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "limit", None) is not None and args.limit < 1:
        parser.error("--limit debe ser un entero positivo")
    try:
        return int(args.handler(args))
    except (
        ConfigError,
        SizeSamplingError,
        ShapeGenerationError,
        PlacementError,
        ValidationError,
        ExternalPostprocessError,
        ValueError,
        OSError,
    ) as exc:
        print(f"external_postprocess: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
