"""Campaña paralela y reanudable de 72 casos con inclusiones redondeadas 3D."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

from .campaign import CaseSpec, campaign_manifest, derive_subseed, expand_campaign
from .campaign_protection import assert_outside_official_campaign
from .config import CampaignConfig, load_config
from .cuboctahedral_packing import pack_cuboctahedral_particles
from .neper_cell_shrink_cli import (
    generate_neper_cell_shrink_case,
    generate_neper_cell_shrink_case_from_neper,
)
from .size_sampling import sample_case
from .spatial_validation import validate_spatial_distribution
from .validation import write_json


class NeperCellShrinkCampaignError(RuntimeError):
    pass


_SUMMARY_FIELDS = (
    "case_id",
    "status",
    "seed",
    "strategy",
    "particle_count",
    "requested_aggregate_fraction",
    "realized_aggregate_fraction",
    "maximum_aspect_ratio",
    "minimum_face_count",
    "maximum_face_count",
    "maximum_absolute_size_axis_spearman",
    "absolute_size_radial_spearman",
    "size_quartile_octant_cramers_v",
    "grid_normalized_volume_cv",
    "matrix_explicitly_described",
    "elapsed_seconds",
    "error",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_summary(
    path: Path, rows: Mapping[str, Mapping[str, object]], order: Sequence[str]
) -> None:
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=_SUMMARY_FIELDS,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        for case_id in order:
            if case_id in rows:
                writer.writerow(
                    {field: rows[case_id].get(field, "") for field in _SUMMARY_FIELDS}
                )
    temporary.replace(path)


def _completed_row(root: Path, case: CaseSpec) -> dict[str, Any] | None:
    case_dir = root / "cases" / case.case_id
    summary_path = case_dir / "summary.json"
    validation_path = case_dir / "audit/validation_report.json"
    spatial_path = case_dir / "audit/spatial_distribution_report.json"
    if (
        not summary_path.is_file()
        or not validation_path.is_file()
        or not spatial_path.is_file()
    ):
        return None
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        spatial = json.loads(spatial_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (
        summary.get("valid") is not True
        or validation.get("valid") is not True
        or spatial.get("valid") is not True
    ):
        return None
    return {
        "case_id": case.case_id,
        "status": "ok",
        "seed": case.seed,
        "strategy": summary.get("strategy", ""),
        "particle_count": summary.get("particle_count", ""),
        "requested_aggregate_fraction": summary.get(
            "requested_aggregate_fraction", ""
        ),
        "realized_aggregate_fraction": summary.get(
            "realized_aggregate_fraction", ""
        ),
        "maximum_aspect_ratio": summary.get("maximum_aspect_ratio", ""),
        "minimum_face_count": summary.get("minimum_face_count", ""),
        "maximum_face_count": summary.get("maximum_face_count", ""),
        "maximum_absolute_size_axis_spearman": summary.get(
            "maximum_absolute_size_axis_spearman", ""
        ),
        "absolute_size_radial_spearman": summary.get(
            "absolute_size_radial_spearman", ""
        ),
        "size_quartile_octant_cramers_v": summary.get(
            "size_quartile_octant_cramers_v", ""
        ),
        "grid_normalized_volume_cv": summary.get(
            "grid_normalized_volume_cv", ""
        ),
        "matrix_explicitly_described": summary.get(
            "matrix_explicitly_described", ""
        ),
        "elapsed_seconds": "resumed",
        "error": "",
    }


def _run_case(
    config_path: str,
    case_id: str,
    output_root: str,
    source_tessellation: str | None,
    neper: str | None,
    neper_maximum_iterations: int,
    neper_timeout: float | None,
) -> dict[str, Any]:
    started = time.perf_counter()
    config = load_config(config_path)
    case = next(item for item in expand_campaign(config) if item.case_id == case_id)
    root = Path(output_root)
    cases_root = root / "cases"
    work_root = root / ".work"
    stage = Path(tempfile.mkdtemp(prefix=f"{case_id}.", dir=work_root))
    final = cases_root / case_id
    try:
        if source_tessellation is not None:
            summary = generate_neper_cell_shrink_case(
                config,
                case,
                source_tessellation,
                stage,
                allow_cuboctahedral_fallback=True,
                previews=False,
            )
        else:
            assert neper is not None
            summary = generate_neper_cell_shrink_case_from_neper(
                config,
                case,
                stage,
                neper=neper,
                maximum_iterations=neper_maximum_iterations,
                timeout_seconds=neper_timeout,
                allow_cuboctahedral_fallback=True,
                previews=False,
            )
        if final.exists():
            raise NeperCellShrinkCampaignError(
                f"completed case directory already exists: {final}"
            )
        os.replace(stage, final)
        return {
            "case_id": case.case_id,
            "status": "ok",
            "seed": case.seed,
            "strategy": summary["strategy"],
            "particle_count": summary["particle_count"],
            "requested_aggregate_fraction": summary[
                "requested_aggregate_fraction"
            ],
            "realized_aggregate_fraction": summary[
                "realized_aggregate_fraction"
            ],
            "maximum_aspect_ratio": summary["maximum_aspect_ratio"],
            "minimum_face_count": summary["minimum_face_count"],
            "maximum_face_count": summary["maximum_face_count"],
            "maximum_absolute_size_axis_spearman": summary[
                "maximum_absolute_size_axis_spearman"
            ],
            "absolute_size_radial_spearman": summary[
                "absolute_size_radial_spearman"
            ],
            "size_quartile_octant_cramers_v": summary[
                "size_quartile_octant_cramers_v"
            ],
            "grid_normalized_volume_cv": summary[
                "grid_normalized_volume_cv"
            ],
            "matrix_explicitly_described": summary[
                "matrix_explicitly_described"
            ],
            "elapsed_seconds": time.perf_counter() - started,
            "error": "",
        }
    except Exception as exc:
        failure = work_root / f"{case_id}.failed-{os.getpid()}"
        if stage.exists() and not failure.exists():
            os.replace(stage, failure)
        return {
            "case_id": case.case_id,
            "status": "failed",
            "seed": case.seed,
            "elapsed_seconds": time.perf_counter() - started,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _preflight(config: CampaignConfig, cases: Sequence[CaseSpec]) -> dict[str, Any]:
    started = time.perf_counter()
    total_particles = 0
    maximum_slots = 0.0
    maximum_aspect = 0.0
    maxima = {
        "maximum_absolute_size_axis_spearman": 0.0,
        "absolute_size_radial_spearman": 0.0,
        "size_quartile_octant_bias_corrected_cramers_v": 0.0,
        "grid_normalized_volume_cv": 0.0,
        "maximum_center_mean_deviation": 0.0,
    }
    minimum_coverage = 1.0
    failures: list[dict[str, Any]] = []
    for case in cases:
        sample = sample_case(config, case)
        result = pack_cuboctahedral_particles(
            sample.inclusions,
            config.box,
            tolerance=float(config.placement["tolerance"]),
            seed=derive_subseed(case.seed, "cuboctahedral_spatial_placement"),
        )
        total_particles += len(result.particles)
        maximum_slots = max(
            maximum_slots, float(result.report["bounding_slot_fraction"])
        )
        maximum_aspect = max(
            maximum_aspect, float(result.report["maximum_aspect_ratio"])
        )
        spatial = validate_spatial_distribution(result.particles, config.box)
        for name in maxima:
            maxima[name] = max(maxima[name], float(spatial[name]))
        minimum_coverage = min(
            minimum_coverage, float(spatial["grid_occupied_fraction"])
        )
        failed_checks = [
            name for name, passed in spatial["checks"].items() if not passed
        ]
        if not result.report.get("all_former_stratification_planes_crossed", False):
            failed_checks.append("former_stratification_planes_are_bridged")
        if failed_checks:
            failures.append(
                {
                    "case_id": case.case_id,
                    "failed_checks": failed_checks,
                    "metrics": {
                        name: spatial[name]
                        for name in (
                            "maximum_absolute_size_axis_spearman",
                            "absolute_size_radial_spearman",
                            "size_quartile_octant_bias_corrected_cramers_v",
                            "grid_normalized_volume_cv",
                            "maximum_center_mean_deviation",
                            "grid_occupied_fraction",
                        )
                    },
                }
            )
    return {
        "valid": not failures,
        "case_count": len(cases),
        "total_particles": total_particles,
        "maximum_bounding_slot_fraction": maximum_slots,
        "maximum_aspect_ratio": maximum_aspect,
        **maxima,
        "minimum_grid_occupied_fraction": minimum_coverage,
        "spatial_gate_failure_count": len(failures),
        "spatial_gate_failures": failures,
        "elapsed_seconds": time.perf_counter() - started,
    }


def run_campaign(
    config_path: str | Path,
    outdir: str | Path,
    *,
    source_tessellation: str | Path | None = None,
    neper: str | Path | None = None,
    workers: int = 1,
    selected_case_ids: Sequence[str] = (),
    limit: int | None = None,
    resume: bool = False,
    skip_preflight: bool = False,
    neper_maximum_iterations: int = 5000,
    neper_timeout: float | None = None,
) -> dict[str, Any]:
    """Genera los casos seleccionados y devuelve el informe final de campaña."""

    root = assert_outside_official_campaign(outdir)
    if (source_tessellation is None) == (neper is None):
        raise NeperCellShrinkCampaignError(
            "provide exactly one of source_tessellation or neper"
        )
    if workers < 1:
        raise NeperCellShrinkCampaignError("workers must be positive")
    config_source = Path(config_path).expanduser().resolve()
    config = load_config(config_source)
    if config.dimension != 3:
        raise NeperCellShrinkCampaignError("the campaign requires dimension=3")
    all_cases = expand_campaign(config)
    requested = set(selected_case_ids)
    unknown = requested - {case.case_id for case in all_cases}
    if unknown:
        raise NeperCellShrinkCampaignError(
            "unknown cases: " + ", ".join(sorted(unknown))
        )
    cases = tuple(
        case for case in all_cases if not requested or case.case_id in requested
    )
    if limit is not None:
        if limit < 1:
            raise NeperCellShrinkCampaignError("limit must be positive")
        cases = cases[:limit]
    if not cases:
        raise NeperCellShrinkCampaignError("no campaign cases selected")

    if root.exists() and not root.is_dir():
        raise NeperCellShrinkCampaignError(f"output is not a directory: {root}")
    if root.is_dir() and any(root.iterdir()) and not resume:
        raise NeperCellShrinkCampaignError(
            f"output directory is not empty: {root}; use --resume or a new path"
        )
    root.mkdir(parents=True, exist_ok=True)
    (root / "cases").mkdir(exist_ok=True)
    (root / ".work").mkdir(exist_ok=True)
    audit = root / "audit"
    audit.mkdir(exist_ok=True)
    copied_config = audit / "resolved_campaign_config.json"
    write_json(copied_config, config.to_dict())

    copied_tessellation: Path | None = None
    source_report: dict[str, Any]
    if source_tessellation is not None:
        source = Path(source_tessellation).expanduser().resolve()
        if not source.is_file():
            raise NeperCellShrinkCampaignError(
                f"source tessellation does not exist: {source}"
            )
        copied_tessellation = audit / "source_template.tess"
        if not copied_tessellation.exists():
            shutil.copy2(source, copied_tessellation)
        elif _sha256(copied_tessellation) != _sha256(source):
            raise NeperCellShrinkCampaignError(
                "resume source tessellation differs from the audited copy"
            )
        source_report = {
            "mode": "audited_source_tessellation_with_cuboctahedral_fallback",
            "path": str(copied_tessellation.relative_to(root)),
            "sha256": _sha256(copied_tessellation),
        }
    else:
        source_report = {
            "mode": "generate_neper_per_case",
            "neper": str(neper),
            "maximum_iterations": neper_maximum_iterations,
            "timeout_seconds": neper_timeout,
        }

    preflight_path = audit / "preflight_report.json"
    if skip_preflight:
        preflight_report = {"valid": None, "skipped": True}
    elif resume and preflight_path.is_file():
        preflight_report = json.loads(preflight_path.read_text(encoding="utf-8"))
    else:
        preflight_report = _preflight(config, cases)
        write_json(preflight_path, preflight_report)
    if preflight_report.get("valid") is False:
        raise NeperCellShrinkCampaignError(
            "preflight rejected the campaign: spatial anti-segregation gates failed; "
            f"see {preflight_path}"
        )

    manifest = campaign_manifest(config)
    manifest.update(
        {
            "selected_case_count": len(cases),
            "selected_case_ids": [case.case_id for case in cases],
            "workers": workers,
            "source": source_report,
            "results_versioned_in_git": False,
        }
    )
    write_json(root / "campaign_manifest.json", manifest)

    rows: dict[str, dict[str, Any]] = {}
    pending: list[CaseSpec] = []
    for case in cases:
        completed = _completed_row(root, case) if resume else None
        if completed is None:
            pending.append(case)
        else:
            rows[case.case_id] = completed
    order = [case.case_id for case in cases]
    _write_summary(root / "campaign_summary.csv", rows, order)

    arguments = [
        (
            str(copied_config),
            case.case_id,
            str(root),
            str(copied_tessellation) if copied_tessellation is not None else None,
            str(neper) if neper is not None else None,
            neper_maximum_iterations,
            neper_timeout,
        )
        for case in pending
    ]
    if workers == 1:
        for values in arguments:
            row = _run_case(*values)
            rows[row["case_id"]] = row
            _write_summary(root / "campaign_summary.csv", rows, order)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_run_case, *values): values[1] for values in arguments}
            for future in as_completed(futures):
                case_id = futures[future]
                try:
                    row = future.result()
                except Exception as exc:
                    row = {
                        "case_id": case_id,
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                rows[case_id] = row
                _write_summary(root / "campaign_summary.csv", rows, order)

    failures = [
        rows[case.case_id]
        for case in cases
        if rows.get(case.case_id, {}).get("status") != "ok"
    ]
    final = {
        "valid": not failures and len(rows) == len(cases),
        "expected_case_count": len(cases),
        "completed_case_count": sum(
            row.get("status") == "ok" for row in rows.values()
        ),
        "failed_case_count": len(failures),
        "failures": failures,
        "preflight": preflight_report,
        "source": source_report,
    }
    write_json(root / "campaign_validation.json", final)
    return final


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate the rounded 72-case 3-D campaign"
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tess", type=Path)
    source.add_argument("--neper")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-preflight", action="store_true")
    parser.add_argument("--neper-maxiter", type=int, default=5000)
    parser.add_argument("--neper-timeout", type=float)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        report = run_campaign(
            args.config,
            args.outdir,
            source_tessellation=args.tess,
            neper=args.neper,
            workers=args.workers,
            selected_case_ids=args.case,
            limit=args.limit,
            resume=args.resume,
            skip_preflight=args.skip_preflight,
            neper_maximum_iterations=args.neper_maxiter,
            neper_timeout=args.neper_timeout,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0 if report["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "NeperCellShrinkCampaignError",
    "main",
    "run_campaign",
]
