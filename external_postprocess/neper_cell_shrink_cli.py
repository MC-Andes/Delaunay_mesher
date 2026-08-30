"""CLI de investigación para la estrategia de encogimiento de celdas de Neper."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Sequence

from .campaign import CaseSpec, derive_subseed, expand_campaign
from .campaign_protection import assert_outside_official_campaign
from .cli import _export_and_roundtrip
from .config import CampaignConfig, SamplingPolicy, load_config
from .cuboctahedral_packing import pack_cuboctahedral_particles
from .neper_cell_shrink import (
    NeperCellShrinkError,
    load_neper_cell_shrink_particles,
)
from .neper_container_generation import generate_neper_container_tessellation
from .size_sampling import SampleResult, sample_case
from .spatial_validation import validate_spatial_distribution
from .topology import build_topology
from .validation import validate_geometry, validate_topology, write_json


class NeperCellShrinkCliError(RuntimeError):
    pass


def _case(config: CampaignConfig, case_id: str) -> CaseSpec:
    matches = [item for item in expand_campaign(config) if item.case_id == case_id]
    if len(matches) != 1:
        raise NeperCellShrinkCliError(f"unknown campaign case: {case_id}")
    return matches[0]


def _prepare_output(path: Path) -> None:
    if path.exists() and not path.is_dir():
        raise NeperCellShrinkCliError(f"output exists and is not a directory: {path}")
    if path.is_dir() and any(path.iterdir()):
        raise NeperCellShrinkCliError(
            f"output directory is not empty: {path}; choose a new research directory"
        )
    path.mkdir(parents=True, exist_ok=True)


def _write_sample(path: Path, sample: SampleResult) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            (
                "particle_id",
                "class_id",
                "size_bin",
                "diameter_mm",
                "target_volume_mm3",
                "elongated",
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
                )
            )


def _json(value: object) -> object:
    if hasattr(value, "__dict__"):
        return {key: _json(item) for key, item in vars(value).items()}
    if isinstance(value, dict):
        return {str(key): _json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def generate_neper_cell_shrink_case(
    config: CampaignConfig,
    case: CaseSpec,
    tessellation: str | Path,
    outdir: str | Path,
    *,
    containment_margin: float = 1.0e-6,
    allow_cuboctahedral_fallback: bool = True,
    previews: bool = False,
) -> dict[str, Any]:
    """Genera y valida un caso 3D a partir de una TESS existente de Neper."""

    output = assert_outside_official_campaign(outdir)
    if config.dimension != 3:
        raise NeperCellShrinkCliError("neper-cell-shrink currently requires dimension=3")
    if config.sampling_policy is SamplingPolicy.STEREOLOGICAL_SECTION:
        raise NeperCellShrinkCliError(
            "neper-cell-shrink does not support stereological-section sampling"
        )
    if config.topology_profile.value != "single_matrix":
        raise NeperCellShrinkCliError("neper-cell-shrink requires single_matrix")
    source = Path(tessellation).expanduser().resolve()
    if not source.is_file():
        raise NeperCellShrinkCliError(f"source .tess does not exist: {source}")
    _prepare_output(output)
    audit = output / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    copied_tessellation = audit / "source_container.tess"
    shutil.copy2(source, copied_tessellation)
    sample = sample_case(config, case)
    maximum_aspect = float(config.shape_generation["regular_aspect_ratio_range"][1])
    shrink_rejection: str | None = None
    try:
        result = load_neper_cell_shrink_particles(
            source,
            sample.inclusions,
            config.box,
            maximum_aspect_ratio=maximum_aspect,
            containment_margin=containment_margin,
            tolerance=float(config.placement["tolerance"]),
        )
        particles = result.particles
        placement_report = dict(result.report)
    except NeperCellShrinkError as exc:
        if not allow_cuboctahedral_fallback:
            raise
        shrink_rejection = str(exc)
        fallback = pack_cuboctahedral_particles(
            sample.inclusions,
            config.box,
            tolerance=float(config.placement["tolerance"]),
            seed=derive_subseed(case.seed, "cuboctahedral_spatial_placement"),
        )
        particles = fallback.particles
        placement_report = {
            **fallback.report,
            "neper_cell_shrink_rejection": shrink_rejection,
            "source_tessellation_preserved": str(
                copied_tessellation.relative_to(output)
            ),
        }
        if (
            "stratification_grid" in placement_report
            and not placement_report.get("all_former_stratification_planes_crossed", False)
        ):
            raise NeperCellShrinkCliError(
                "hard-particle diffusion left an artificial stratification plane"
            )
    _write_sample(audit / "sampled_inclusions.csv", sample)
    write_json(audit / "resolved_config.json", config.to_dict())
    write_json(audit / "sample_report.json", sample.report)
    write_json(audit / "placement_report.json", placement_report)

    domain = (config.box.Lx, config.box.Ly, float(config.box.Lz))
    expected_fraction = sum(item.target_measure for item in sample.inclusions)
    expected_fraction /= domain[0] * domain[1] * domain[2]
    geometry_report = validate_geometry(
        particles,
        domain,
        expected_fraction=expected_fraction,
        expected_elongated_fraction=sample.report.target_elongated_fraction,
        maximum_aspect_ratio=maximum_aspect,
    # El usuario eximió explícitamente la garantía exacta del número de caras.
        face_count_range=None,
        minimum_feature_size=float(config.shape_generation["minimum_feature_size"]),
        overlap_tolerance=float(config.placement["tolerance"]),
    )
    spatial_report = validate_spatial_distribution(particles, domain)
    if not spatial_report["valid"]:
        failed = [
            name for name, passed in spatial_report["checks"].items() if not passed
        ]
        raise NeperCellShrinkCliError(
            "spatial distribution failed anti-segregation gates: "
            + ", ".join(failed)
        )
    topology = build_topology(
        3,
        config.box,
        particles,
        config.materials,
        "single_matrix",
        tolerance=float(config.placement["tolerance"]),
    )
    topology_report = validate_topology(topology, domain)
    topology_report.update(
        {
            "profile": topology.profile,
            "matrix_element_count": sum(
                item.phase == "matrix" for item in topology.elements
            ),
            "aggregate_element_count": sum(
                item.phase == "aggregate" for item in topology.elements
            ),
            "interface_face_count": sum(
                item.kind == "interface" for item in topology.faces
            ),
        }
    )
    files, roundtrip_report, file_report = _export_and_roundtrip(
        topology,
        particles,
        output,
        config.materials,
        config.boundary_conditions,
        previews=previews,
    )
    validation_report = {
        "valid": True,
        "geometry": geometry_report,
        "spatial_distribution": spatial_report,
        "topology": topology_report,
        "files": file_report,
    }
    write_json(audit / "validation_report.json", validation_report)
    write_json(audit / "spatial_distribution_report.json", spatial_report)
    write_json(audit / "topology_report.json", topology_report)
    write_json(audit / "roundtrip_report.json", roundtrip_report)
    summary = {
        "valid": True,
        "strategy": placement_report.get("strategy", "neper_cell_shrink"),
        "case_id": case.case_id,
        "seed": case.seed,
        "particle_count": len(particles),
        "source_tessellation": str(source),
        "copied_tessellation": str(copied_tessellation.relative_to(output)),
        "requested_aggregate_fraction": config.coarse_aggregate[
            case.coarse_aggregate_code
        ],
        "realized_aggregate_fraction": geometry_report["aggregate_fraction"],
        "matrix_explicitly_described": file_report[
            "matrix_explicitly_described"
        ],
        "maximum_aspect_ratio": geometry_report["maximum_aspect_ratio"],
        "maximum_absolute_size_axis_spearman": spatial_report[
            "maximum_absolute_size_axis_spearman"
        ],
        "absolute_size_radial_spearman": spatial_report[
            "absolute_size_radial_spearman"
        ],
        "size_quartile_octant_cramers_v": spatial_report[
            "size_quartile_octant_bias_corrected_cramers_v"
        ],
        "grid_normalized_volume_cv": spatial_report[
            "grid_normalized_volume_cv"
        ],
        "face_count_is_reported_but_not_constrained": True,
        "minimum_face_count": geometry_report["minimum_particle_face_count"],
        "maximum_face_count": geometry_report["maximum_particle_face_count"],
        "neper_cell_shrink_rejection": shrink_rejection,
        "outputs": files,
    }
    write_json(output / "summary.json", summary)
    return summary


def generate_neper_cell_shrink_case_from_neper(
    config: CampaignConfig,
    case: CaseSpec,
    outdir: str | Path,
    *,
    neper: str | Path = "neper",
    maximum_nominal_scale: float = 0.90,
    maximum_iterations: int = 5000,
    objective_tolerance: float = 1.0e-3,
    timeout_seconds: float | None = None,
    containment_margin: float = 1.0e-6,
    allow_cuboctahedral_fallback: bool = True,
    previews: bool = False,
) -> dict[str, Any]:
    """Genera una TESS aislada de Neper y encoge inmediatamente un caso."""

    output = assert_outside_official_campaign(outdir)
    sample = sample_case(config, case)
    with tempfile.TemporaryDirectory(prefix="neper-cell-shrink-") as temporary:
        generated = generate_neper_container_tessellation(
            sample.inclusions,
            config.box,
            derive_subseed(case.seed, "neper_cell_containers"),
            temporary,
            neper=neper,
            maximum_nominal_scale=maximum_nominal_scale,
            maximum_iterations=maximum_iterations,
            objective_tolerance=objective_tolerance,
            timeout_seconds=timeout_seconds,
        )
        summary = generate_neper_cell_shrink_case(
            config,
            case,
            generated.tessellation,
            output,
            containment_margin=containment_margin,
            allow_cuboctahedral_fallback=allow_cuboctahedral_fallback,
            previews=previews,
        )
        generation_audit = output / "audit/neper_generation"
        generation_audit.mkdir(parents=True, exist_ok=True)
        artifacts = {
            "log": generated.log,
            "targets": generated.target_file,
            "ids": generated.id_file,
            "report": generated.tessellation.parent
            / "container_generation_report.json",
            "statistics": generated.statistics,
            "geometry": generated.geometry,
        }
        copied: dict[str, str] = {}
        for label, source in artifacts.items():
            if source is None or not source.is_file():
                continue
            target = generation_audit / source.name
            shutil.copy2(source, target)
            copied[label] = str(target.relative_to(output))
    summary["source_tessellation"] = "generated_by_neper"
    summary["neper_generation_outputs"] = copied
    summary["neper_generation"] = {
        "maximum_nominal_scale": maximum_nominal_scale,
        "maximum_iterations": maximum_iterations,
        "objective_tolerance": objective_tolerance,
        "timeout_seconds": timeout_seconds,
    }
    write_json(output / "summary.json", summary)
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Shrink rounded inclusions inside an existing 3-D Neper tessellation"
        )
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--case-id", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tess", type=Path)
    source.add_argument("--generate-neper", action="store_true")
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--containment-margin", type=float, default=1.0e-6)
    parser.add_argument("--neper", default="neper")
    parser.add_argument("--balanced-maximum-scale", type=float, default=0.90)
    parser.add_argument("--neper-maxiter", type=int, default=5000)
    parser.add_argument("--neper-objective-tolerance", type=float, default=1.0e-3)
    parser.add_argument("--neper-timeout", type=float)
    parser.add_argument("--no-cuboctahedral-fallback", action="store_true")
    parser.add_argument("--previews", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        config = load_config(args.config)
        case = _case(config, args.case_id)
        if args.generate_neper:
            summary = generate_neper_cell_shrink_case_from_neper(
                config,
                case,
                args.outdir,
                neper=args.neper,
                maximum_nominal_scale=args.balanced_maximum_scale,
                maximum_iterations=args.neper_maxiter,
                objective_tolerance=args.neper_objective_tolerance,
                timeout_seconds=args.neper_timeout,
                containment_margin=args.containment_margin,
                allow_cuboctahedral_fallback=not args.no_cuboctahedral_fallback,
                previews=args.previews,
            )
        else:
            summary = generate_neper_cell_shrink_case(
                config,
                case,
                args.tess,
                args.outdir,
                containment_margin=args.containment_margin,
                allow_cuboctahedral_fallback=not args.no_cuboctahedral_fallback,
                previews=args.previews,
            )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(_json(summary), ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "NeperCellShrinkCliError",
    "generate_neper_cell_shrink_case",
    "generate_neper_cell_shrink_case_from_neper",
    "main",
]
