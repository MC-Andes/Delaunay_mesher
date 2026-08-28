"""Command-line entry point for the independent external post-processor."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, is_dataclass
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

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
from .preview import write_previews
from .roundtrip import read_2d, read_3d, validate_roundtrip
from .shape_generation import (
    ConvexParticle,
    ShapeGenerationError,
    equivalent_diameter,
    generate_shapes,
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
    """Controlled command failure with a concise user-facing diagnostic."""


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
    """Remove only files owned by this tool from an explicitly overwritten target."""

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
    return generate_shapes(
        sample.inclusions,
        generation_dimension,
        derive_subseed(case.seed, "shape_generation"),
        **count_settings,
        radial_jitter=float(shape["radial_jitter"]),
        elongated_aspect_range=config.elongated_particles.aspect_ratio_range,
        regular_aspect_range=tuple(shape["regular_aspect_ratio_range"]),
        elongated_threshold=config.elongated_particles.threshold,
        min_feature_size=minimum_feature,
        min_face_area=minimum_face_area if generation_dimension == 3 else 0.0,
    )


def _place(config: CampaignConfig, case: CaseSpec, shapes: Sequence[ConvexParticle]):
    options = PlacementSettings(
        max_attempts_per_particle=int(config.placement["max_attempts_per_particle"]),
        max_restarts=int(config.placement["max_restarts"]),
        clearance=float(config.placement["clearance"]),
        tolerance=float(config.placement["tolerance"]),
        relaxation_steps=int(config.placement["relaxation_steps"]),
    )
    return place_shapes(
        shapes,
        _generation_lengths(config),
        derive_subseed(case.seed, "placement"),
        settings=options,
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
) -> dict[str, Any]:
    """Generate, validate, export, and read back one deterministic case."""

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
    expected_fraction = math.fsum(float(getattr(item, "target_measure")) for item in particles) / math.prod(domain)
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
    return {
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
    "error",
)


def _write_summary(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_SUMMARY_FIELDS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in _SUMMARY_FIELDS})


def _load_resumable_rows(outdir: Path) -> dict[str, dict[str, object]]:
    """Load only rows whose case still has a valid completion marker."""

    summary = outdir / "campaign_summary.csv"
    if not summary.is_file():
        return {}
    completed: dict[str, dict[str, object]] = {}
    with summary.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            case_id = row.get("case_id", "")
            marker = outdir / "cases" / case_id / "audit" / "validation_report.json"
            if row.get("status") != "ok" or not case_id or not marker.is_file():
                continue
            try:
                report = json.loads(marker.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(report, dict) and report.get("valid") is True:
                completed[case_id] = dict(row)
    return completed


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

    # Mandatory feasibility gate: no case directory is created until all
    # selected size distributions have passed the configured policy.
    sampled: dict[str, SampleResult] = {}
    for case in selected:
        sampled[case.case_id] = sample_case(config, case)

    outdir = Path(args.outdir).resolve()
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
                    continue
                _clean_known_outputs(previous_case, campaign_case=True)
                try:
                    (previous_case / "audit").rmdir()
                except OSError:
                    pass
                try:
                    previous_case.rmdir()
                except OSError:
                    pass
    resumable = _load_resumable_rows(outdir) if args.resume else {}
    rows: list[dict[str, Any]] = []
    for case in selected:
        case_dir = outdir / "cases" / case.case_id
        if case_dir.is_symlink():
            raise ExternalPostprocessError(
                f"Se rechaza el directorio de caso simbólico: {case_dir}"
            )
        if case.case_id in resumable:
            rows.append(resumable[case.case_id])
            _write_summary(outdir / "campaign_summary.csv", rows)
            continue
        if args.overwrite or args.resume:
            _clean_known_outputs(case_dir, campaign_case=True)
        try:
            row = generate_case(
                config,
                case,
                sampled[case.case_id],
                case_dir,
                previews=not args.no_previews,
            )
            rows.append(row)
            _write_summary(outdir / "campaign_summary.csv", rows)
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
    write_json(outdir / "campaign_manifest.json", manifest)
    _write_summary(outdir / "campaign_summary.csv", rows)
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
