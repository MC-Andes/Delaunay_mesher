from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from external_postprocess.campaign import campaign_manifest, expand_campaign
from external_postprocess.campaign_characterization import (
    CampaignCharacterizationError,
    _analyze_spatial_distribution_2d,
    _topology_particle_records,
    characterize_campaign,
    characterize_campaign_pair,
    compare_campaigns,
    write_atomic_json,
)
from external_postprocess.config import CampaignConfig
from external_postprocess.export_2d import write_2d
from external_postprocess.topology import build_topology


ROOT = Path(__file__).resolve().parents[1]


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _spatial(axis_spearman: float) -> dict[str, object]:
    return {
        "valid": True,
        "particle_count": 2,
        "maximum_absolute_size_axis_spearman": axis_spearman,
        "absolute_size_radial_spearman": 0.10,
        "size_quartile_octant_bias_corrected_cramers_v": 0.05,
        "grid_normalized_volume_cv": 0.80,
        "maximum_center_mean_deviation": 0.02,
        "grid_occupied_fraction": 1.0,
    }


def _diversity() -> dict[str, object]:
    return {
        "valid": True,
        "particle_count": 2,
        "unique_fingerprint_count": 2,
        "unique_fingerprint_fraction": 1.0,
        "maximum_fingerprint_multiplicity": 1,
        "distinct_face_counts": [6, 7],
        "distinct_irregularity_count": 2,
    }


def _synthetic_campaign(
    parent: Path,
    name: str,
    *,
    candidate: bool,
    spatial_axis: float = 0.08,
    volume_ratio: float = 1.0,
    master_seed: int = 20260828,
    dimension: int = 3,
    artifact_schema: str = "historical",
) -> Path:
    root = parent / name
    mapping = CampaignConfig.default(
        dimension=dimension, Lz=100.0 if dimension == 3 else None
    ).to_dict()
    mapping["master_seed"] = master_seed
    config = CampaignConfig.from_mapping(mapping)
    resolved = config.to_dict()
    cases = expand_campaign(config)
    manifest = campaign_manifest(config)
    if artifact_schema == "historical":
        _write_json(root / "audit" / "resolved_campaign_config.json", resolved)
    elif artifact_schema == "cli":
        manifest.update(
            {
                "format_version": 1,
                "generator": "external_postprocess",
                "selected_case_count": 72,
                "selected_case_ids": [case.case_id for case in cases],
                "successful_case_count": 72,
                "failed_case_count": 0,
                "resolved_config": resolved,
            }
        )
    else:
        raise ValueError(f"unknown synthetic artifact schema: {artifact_schema}")
    _write_json(root / "campaign_manifest.json", manifest)

    fields = (
        "case_id",
        "status",
        "seed",
        "particle_count",
        "requested_aggregate_fraction",
        "realized_aggregate_fraction",
        "elapsed_seconds",
        "final_uniform_scale",
        "contact_count",
        "wall_contact_count",
        "sum_delta_squared",
        "maximum_penetration",
    )
    rows: list[dict[str, object]] = []
    exact_pair_artifact = artifact_schema == "cli"
    domain_measure = 100.0 * 200.0 * (100.0 if dimension == 3 else 1.0)
    for case in cases:
        requested = float(config.coarse_aggregate[case.coarse_aggregate_code])
        realized = requested * volume_ratio
        row: dict[str, object] = {
            "case_id": case.case_id,
            "status": "ok",
            "seed": case.seed,
            "particle_count": 2,
            "requested_aggregate_fraction": requested,
            "realized_aggregate_fraction": realized,
            "elapsed_seconds": 4.0 if not candidate else "",
            "final_uniform_scale": 0.999 if candidate else "",
            "contact_count": 0 if candidate or exact_pair_artifact else "",
            "wall_contact_count": 0 if candidate or exact_pair_artifact else "",
            "sum_delta_squared": 0.0 if candidate or exact_pair_artifact else "",
            "maximum_penetration": 0.0 if candidate or exact_pair_artifact else "",
        }
        rows.append(row)
        case_root = root / "cases" / case.case_id
        audit = case_root / "audit"
        per_case = {**resolved, "case": case.to_dict()}
        _write_json(audit / "resolved_config.json", per_case)
        target_total = requested * domain_measure
        audit.mkdir(parents=True, exist_ok=True)
        with (audit / "sampled_inclusions.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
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
            writer.writerow((1, 1, "a", 10.0, target_total * 0.4, 0, "", 1))
            writer.writerow((2, 2, "b", 12.0, target_total * 0.6, 0, "", 2))
        geometry = {
            "valid": True,
            "particle_count": 2,
            "domain_measure": domain_measure,
            "aggregate_measure": realized * domain_measure,
            "aggregate_fraction": realized,
            "maximum_aspect_ratio": 1.2,
            "minimum_particle_face_count": 6,
            "maximum_particle_face_count": 7,
            "minimum_shape_irregularity": 0.14,
            "mean_shape_irregularity": 0.20,
            "minimum_parallel_separation_degrees": 5.0,
            "minimum_radial_separation_ratio": 0.01,
            "shape_diversity": _diversity(),
        }
        _write_json(
            audit / "validation_report.json",
            {"valid": True, "geometry": geometry, "topology": {"valid": True}},
        )
        placement: dict[str, object]
        if candidate:
            placement = {
                "success": True,
                "particle_count": 2,
                "final_uniform_scale": 0.999,
                "contact_count": 0,
                "wall_contact_count": 0,
                "sum_delta_squared": 0.0,
                "maximum_penetration": 0.0,
                "identity_and_shape": {"valid": True, "uniform_scale": 0.999},
                "timings": {
                    "initialization": 1.0,
                    "pybullet": 2.0,
                    "sqp_exact": 3.0,
                    "total": 6.0,
                },
            }
        else:
            placement = {"valid": True, "particle_count": 2}
            if exact_pair_artifact:
                placement.update(
                    {
                        "contact_count": 0,
                        "wall_contact_count": 0,
                        "sum_delta_squared": 0.0,
                        "maximum_penetration": 0.0,
                    }
                )
        _write_json(audit / "placement_report.json", placement)
        _write_json(audit / "spatial_distribution_report.json", _spatial(spatial_axis))

    root.mkdir(parents=True, exist_ok=True)
    with (root / "campaign_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return root


def test_characterizes_and_compares_exact_synthetic_campaigns(tmp_path: Path) -> None:
    baseline = _synthetic_campaign(
        tmp_path, "external_campaign_3d_w100_randomized_v2", candidate=False
    )
    candidate = _synthetic_campaign(
        tmp_path,
        "external_campaign_3d_w100_randomized_v3_irregular",
        candidate=True,
        spatial_axis=0.075,
        volume_ratio=0.999**3,
    )

    characterized = characterize_campaign(candidate)
    assert characterized["valid"] is True
    assert characterized["expected_case_count"] == 72
    assert characterized["aggregates"]["particles"]["count"]["sum"] == 144.0
    assert characterized["aggregates"]["contacts"]["contact_count"]["max"] == 0.0
    assert characterized["aggregates"]["shape"]["minimum_irregularity"]["min"] == 0.14

    comparison = compare_campaigns(baseline, candidate)
    assert comparison["valid"] is True
    assert len(comparison["case_comparisons"]) == 72
    assert all(item["valid"] for item in comparison["case_comparisons"])
    output = tmp_path / "reports" / "comparison.json"
    write_atomic_json(output, comparison)
    assert json.loads(output.read_text(encoding="utf-8"))["valid"] is True
    assert not list(output.parent.glob(".comparison.json.*.tmp"))


def test_rejects_any_case_directory_outside_the_exact_expected_set(
    tmp_path: Path,
) -> None:
    campaign = _synthetic_campaign(tmp_path, "campaign", candidate=False)
    (campaign / "cases" / "UNEXPECTED").mkdir()

    with pytest.raises(CampaignCharacterizationError, match="unexpected"):
        characterize_campaign(campaign)


def test_compare_reports_spatial_regression_below_the_absolute_gate(
    tmp_path: Path,
) -> None:
    baseline = _synthetic_campaign(
        tmp_path, "baseline", candidate=False, spatial_axis=0.08
    )
    candidate = _synthetic_campaign(
        tmp_path,
        "candidate",
        candidate=True,
        spatial_axis=0.10,
        volume_ratio=0.999**3,
    )

    comparison = compare_campaigns(baseline, candidate)
    assert comparison["valid"] is False
    regression = comparison["campaign_spatial_regression"][
        "maximum_absolute_size_axis_spearman"
    ]
    assert regression["candidate_worst_threshold_utilization"] < 1.0
    assert regression["passed"] is False
    assert any("spatial threshold utilization" in item for item in comparison["failures"])


@pytest.mark.parametrize(
    ("volume_ratio", "master_seed", "message"),
    (
        (0.98, 20260828, "volume check failed"),
        (0.999**3, 20260829, "configuration identity differs"),
    ),
)
def test_compare_fails_closed_on_volume_or_identity_breakage(
    tmp_path: Path, volume_ratio: float, master_seed: int, message: str
) -> None:
    baseline = _synthetic_campaign(tmp_path, "baseline", candidate=False)
    candidate = _synthetic_campaign(
        tmp_path,
        "candidate",
        candidate=True,
        spatial_axis=0.075,
        volume_ratio=volume_ratio,
        master_seed=master_seed,
    )

    comparison = compare_campaigns(baseline, candidate)
    assert comparison["valid"] is False
    assert message in "\n".join(comparison["failures"])


def test_compare_cli_writes_atomic_rejection_and_exits_nonzero(tmp_path: Path) -> None:
    baseline = _synthetic_campaign(
        tmp_path, "baseline", candidate=False, spatial_axis=0.08
    )
    candidate = _synthetic_campaign(
        tmp_path,
        "candidate",
        candidate=True,
        spatial_axis=0.10,
        volume_ratio=0.999**3,
    )
    output = tmp_path / "comparison.json"
    completed = subprocess.run(
        (
            sys.executable,
            str(ROOT / "scripts" / "characterize_irregular_campaign.py"),
            "compare",
            "--baseline",
            str(baseline),
            "--candidate",
            str(candidate),
            "--output",
            str(output),
        ),
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 1
    assert json.loads(output.read_text(encoding="utf-8"))["valid"] is False
    assert not list(tmp_path.glob(".comparison.json.*.tmp"))


def test_paired_characterization_requires_and_namespaces_exactly_144_cases(
    tmp_path: Path,
) -> None:
    campaign_2d = _synthetic_campaign(
        tmp_path,
        "irregular_2d",
        candidate=False,
        spatial_axis=0.04,
        dimension=2,
        artifact_schema="cli",
    )
    campaign_3d = _synthetic_campaign(
        tmp_path,
        "irregular_3d",
        candidate=True,
        spatial_axis=0.075,
        volume_ratio=0.999**3,
        dimension=3,
        artifact_schema="cli",
    )

    report = characterize_campaign_pair(campaign_2d, campaign_3d)

    assert report["valid"] is True
    assert report["completion_contract"] == {
        "required_dimensions": ["2d", "3d"],
        "dimensions_present": ["2d", "3d"],
        "missing_dimensions": [],
        "expected_case_count_by_dimension": {"2d": 72, "3d": 72},
        "observed_case_count_by_dimension": {"2d": 72, "3d": 72},
        "expected_total_case_count": 144,
        "observed_total_case_count": 144,
        "global_key_count": 144,
        "global_keys_are_unique": True,
        "complete": True,
    }
    assert report["campaign_2d"]["dimension"] == 2
    assert report["campaign_3d"]["dimension"] == 3
    assert report["campaign_2d"]["artifact_schema"] == "generate_campaign_cli_v1"
    assert report["campaign_3d"]["artifact_schema"] == "generate_campaign_cli_v1"
    assert report["paired_cases"][0]["global_keys"] == [
        "2d:CA1_A2_G1_R01",
        "3d:CA1_A2_G1_R01",
    ]
    assert len(
        {
            key
            for paired in report["paired_cases"]
            for key in paired["global_keys"]
        }
    ) == 144

    output = tmp_path / "paired_characterization.json"
    completed = subprocess.run(
        (
            sys.executable,
            str(ROOT / "scripts" / "characterize_irregular_campaign.py"),
            "pair",
            "--campaign-2d",
            str(campaign_2d),
            "--campaign-3d",
            str(campaign_3d),
            "--output",
            str(output),
        ),
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0
    assert json.loads(output.read_text(encoding="utf-8"))[
        "completion_contract"
    ]["complete"] is True


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    (
        ("contact_count", 1),
        ("wall_contact_count", 1),
        ("sum_delta_squared", 1.0e-12),
        ("maximum_penetration", 1.0e-12),
        ("contact_count", None),
    ),
)
def test_paired_characterization_rejects_nonzero_or_missing_contact_metrics(
    tmp_path: Path,
    field: str,
    invalid_value: object,
) -> None:
    campaign_2d = _synthetic_campaign(
        tmp_path,
        "irregular_2d",
        candidate=False,
        dimension=2,
        artifact_schema="cli",
    )
    campaign_3d = _synthetic_campaign(
        tmp_path,
        "irregular_3d",
        candidate=True,
        dimension=3,
        artifact_schema="cli",
    )
    summary_path = campaign_2d / "campaign_summary.csv"
    with summary_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        rows = list(reader)
    rows[0][field] = "" if invalid_value is None else str(invalid_value)
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    placement_path = (
        campaign_2d
        / "cases"
        / rows[0]["case_id"]
        / "audit"
        / "placement_report.json"
    )
    placement = json.loads(placement_path.read_text(encoding="utf-8"))
    if invalid_value is None:
        placement.pop(field)
    else:
        placement[field] = invalid_value
    _write_json(placement_path, placement)

    report = characterize_campaign_pair(campaign_2d, campaign_3d)

    assert report["valid"] is False
    assert report["paired_cases"][0]["valid"] is False
    assert report["paired_cases"][0]["checks"]["2d_exact_zero_contacts"] is False


def test_generate_campaign_schema_rejects_a_noncanonical_selection(
    tmp_path: Path,
) -> None:
    campaign = _synthetic_campaign(
        tmp_path,
        "irregular_2d",
        candidate=False,
        dimension=2,
        artifact_schema="cli",
    )
    manifest_path = campaign / "campaign_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["selected_case_count"] = 71
    manifest["selected_case_ids"] = manifest["selected_case_ids"][:-1]
    _write_json(manifest_path, manifest)

    with pytest.raises(
        CampaignCharacterizationError,
        match="incomplete or internally inconsistent",
    ):
        characterize_campaign(campaign, expected_dimension=2)


def test_generate_campaign_schema_rejects_competing_historical_config(
    tmp_path: Path,
) -> None:
    campaign = _synthetic_campaign(
        tmp_path,
        "irregular_3d",
        candidate=True,
        dimension=3,
        artifact_schema="cli",
    )
    manifest = json.loads(
        (campaign / "campaign_manifest.json").read_text(encoding="utf-8")
    )
    _write_json(
        campaign / "audit" / "resolved_campaign_config.json",
        manifest["resolved_config"],
    )

    with pytest.raises(
        CampaignCharacterizationError,
        match="exactly one manifest schema",
    ):
        characterize_campaign(campaign, expected_dimension=3)


def test_paired_completion_cannot_approve_without_the_2d_campaign(
    tmp_path: Path,
) -> None:
    campaign_3d = _synthetic_campaign(
        tmp_path,
        "irregular_3d",
        candidate=True,
        volume_ratio=0.999**3,
        dimension=3,
    )

    with pytest.raises(CampaignCharacterizationError, match="2-D campaign root is required"):
        characterize_campaign_pair(None, campaign_3d)


def test_paired_completion_rejects_one_missing_2d_case(tmp_path: Path) -> None:
    campaign_2d = _synthetic_campaign(
        tmp_path, "irregular_2d", candidate=False, dimension=2
    )
    campaign_3d = _synthetic_campaign(
        tmp_path,
        "irregular_3d",
        candidate=True,
        volume_ratio=0.999**3,
        dimension=3,
    )
    missing = campaign_2d / "cases" / "CA1_A2_G1_R01"
    for path in sorted(missing.rglob("*"), reverse=True):
        if path.is_file():
            path.unlink()
        else:
            path.rmdir()
    missing.rmdir()

    with pytest.raises(CampaignCharacterizationError, match="missing=.*CA1_A2_G1_R01"):
        characterize_campaign_pair(campaign_2d, campaign_3d)


def test_2d_txt_fallback_reconstructs_particles_and_spatial_metrics(
    tmp_path: Path,
) -> None:
    particles = []
    for index in range(16):
        column, row = index % 4, index // 4
        side = 1.0 + 0.08 * index
        x, y = 2.0 + 9.0 * column, 2.0 + 18.0 * row
        particles.append(
            SimpleNamespace(
                particle_id=index + 1,
                vertices=np.asarray(
                    ((x, y), (x + side, y), (x + side, y + side), (x, y + side))
                ),
            )
        )
    topology = build_topology(2, (40.0, 80.0), particles)
    write_2d(topology, tmp_path)

    records, box = _topology_particle_records(tmp_path, 2)
    spatial = _analyze_spatial_distribution_2d(records, box)

    assert len(records) == 16
    assert box == (40.0, 80.0)
    assert spatial["valid"] is True
    assert spatial["statistically_applicable"] is True
    assert spatial["region_partition"] == "quadrants"
    assert 0.0 <= spatial["grid_occupied_fraction"] <= 1.0
    assert np.isfinite(spatial["grid_normalized_volume_cv"])
