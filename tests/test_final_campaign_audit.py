from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

from external_postprocess.campaign import CaseSpec, expand_campaign
from external_postprocess.config import load_config


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/audit_external_campaign_3d.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("audit_external_campaign_3d", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _summary_row(module: ModuleType, case: CaseSpec) -> dict[str, str]:
    row = {field: "" for field in module._SUMMARY_FIELDS}
    row.update(
        {
            "case_id": case.case_id,
            "status": "ok",
            "seed": str(case.seed),
            "particle_count": "1",
            "node_count": "4",
            "element_count": "2",
            "placement_backend": module.BACKEND,
            "final_uniform_scale": "1.0",
            "contact_count": "0",
            "wall_contact_count": "0",
            "sum_delta_squared": "0.0",
            "maximum_penetration": "0.0",
        }
    )
    return row


def test_summary_reader_requires_exact_schema_order_and_unique_ids(tmp_path: Path) -> None:
    module = _load_script()
    path = tmp_path / "campaign_summary.csv"
    row = {field: "" for field in module._SUMMARY_FIELDS}
    row.update({"case_id": "C1", "status": "ok"})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=module._SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerow(row)
    assert module._read_summary(path)[0]["case_id"] == "C1"

    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=module._SUMMARY_FIELDS)
        writer.writerow(row)
    with pytest.raises(module.FinalCampaignAuditError, match="duplicate"):
        module._read_summary(path)


def test_preflight_rejects_extra_root_and_case_entries(tmp_path: Path) -> None:
    module = _load_script()
    campaign = tmp_path / "campaign"
    (campaign / "cases/C1").mkdir(parents=True)
    for name in (".gate_e_campaign.lock", "campaign_manifest.json", "campaign_summary.csv"):
        (campaign / name).write_text("x", encoding="utf-8")
    module._preflight_tree(campaign, ("C1",))

    (campaign / "unexpected.txt").write_text("x", encoding="utf-8")
    with pytest.raises(module.FinalCampaignAuditError, match="root inventory"):
        module._preflight_tree(campaign, ("C1",))


def test_manifest_requires_exact_gate_e_binding() -> None:
    module = _load_script()
    config = load_config(
        ROOT / "examples/external_campaign_3d_w100_pybullet_sqp_exact.json"
    )
    expected_ids = [case.case_id for case in expand_campaign(config)]
    digest = "a" * 64
    manifest = {
        "format_version": 1,
        "generator": "external_postprocess",
        "selected_case_count": 72,
        "successful_case_count": 72,
        "failed_case_count": 0,
        "selected_case_ids": expected_ids,
        "resolved_config": json.loads(json.dumps(config.to_dict())),
        "gate_e_execution": {
            "mode": "authorized_campaign",
            "campaign_execution_allowed": True,
            "authorization_file_sha256": digest,
            "protected_case_ids": list(module.PROTECTED_CASE_IDS),
            "provenance": "mixed_preserved_historical_and_pybullet_sqp_exact",
        },
    }
    module._audit_manifest(
        manifest=manifest,
        config=config,
        expected_ids=expected_ids,
        authorization_sha256=digest,
    )
    manifest["failed_case_count"] = 1
    with pytest.raises(module.FinalCampaignAuditError, match="failed_case_count"):
        module._audit_manifest(
            manifest=manifest,
            config=config,
            expected_ids=expected_ids,
            authorization_sha256=digest,
        )


def test_historical_row_accepts_only_the_six_empty_schema_extensions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_script()
    config = load_config(
        ROOT / "examples/external_campaign_3d_w100_pybullet_sqp_exact.json"
    )
    case = CaseSpec("S1", "CA1", "A2", "G1", 1, "CA1_A2_G1_R01", 123)
    authorized = {
        "case_id": case.case_id,
        "status": "ok",
        "seed": str(case.seed),
        "error": "",
    }
    current = dict(authorized)
    current.update({field: "" for field in module.HISTORICAL_EMPTY_EXTENSION_FIELDS})
    case_dir = tmp_path / "campaign/cases" / case.case_id
    _write_json(case_dir / "audit/placement_report.json", {"success": True})
    monkeypatch.setattr(
        module,
        "_require_valid_persisted_reports",
        lambda *args, **kwargs: {
            "validation": {"geometry": {"valid": True, "problems": []}},
            "topology": {"valid": True},
            "roundtrip": {"valid": True},
        },
    )
    monkeypatch.setattr(
        module, "_reopen_export", lambda *args, **kwargs: {"valid": True}
    )
    result = module._audit_historical_case(
        case=case,
        row=current,
        authorized_row=authorized,
        campaign_root=tmp_path / "campaign",
        config=config,
    )
    assert result["provenance"] == "protected_historical"

    current["contact_count"] = "0"
    with pytest.raises(module.FinalCampaignAuditError, match="extension changed"):
        module._audit_historical_case(
            case=case,
            row=current,
            authorized_row=authorized,
            campaign_root=tmp_path / "campaign",
            config=config,
        )


def test_new_case_completion_tree_and_exact_zero_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_script()
    config = load_config(
        ROOT / "examples/external_campaign_3d_w100_pybullet_sqp_exact.json"
    )
    case = CaseSpec("S2", "CA2", "A2", "G1", 1, "CA2_A2_G1_R01", 123)
    row = _summary_row(module, case)
    campaign = tmp_path / "campaign"
    case_dir = campaign / "cases" / case.case_id
    audit = case_dir / "audit"
    audit.mkdir(parents=True)
    for relative in module._completion_files(3):
        path = case_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"fixture:{relative}\n", encoding="utf-8")
        placement = {
            "backend": module.BACKEND,
            "algorithm_version": "pybullet_sqp_exact/7",
            "success": True,
            "particle_count": 1,
            "requested_count": 1,
            "placed_count": 1,
            "seed": case.seed,
            "box_lower": [0.0, 0.0, 0.0],
            "box_upper": [100.0, 200.0, 100.0],
            "clearance": 0.0,
            "tolerance": 1.0e-9,
            "restart_index": 0,
            "restarts_used": 0,
            "pipeline": {
                "initializer": "certified_zero_contact_global_layers_maxrect",
                "executed_solver_kernels": [
                    "sqp_exact_finish.finish_sqp_exact"
                ],
            },
            "initialization": {
                "strategy": "deterministic_global_layers_maxrect",
                "placement_seed": case.seed,
                "executed_restart_count": 0,
                "structural_attempt_count": 1,
                "sat_separated_growth": None,
                "slot_capacity_gate": {
                    "valid": True,
                    "strategy": "deterministic_global_layers_maxrect",
                    "portfolio_order": [
                        "deterministic_global_layers_maxrect",
                        "deterministic_terminal_layer_exact_continuation",
                    ],
                    "portfolio_policy": "one_global_layers_maxrect_then_one_terminal_layer_exact_continuation_after_certified_layer_exhaustion",
                    "selected_strategy": "deterministic_global_layers_maxrect",
                    "structural_attempt_count": 1,
                    "preceding_certified_layer_failure": None,
                    "dimension": 3,
                    "particle_count": 1,
                    "seed": case.seed,
                    "box_lower": [0.0, 0.0, 0.0],
                    "box_upper": [100.0, 200.0, 100.0],
                    "slot_region_lower": [0.0, 0.0, 0.0],
                    "slot_region_upper": [100.0, 200.0, 100.0],
                    "separation": 0.0,
                    "tolerance": 1.0e-9,
                    "generated_orientation_candidate_count": 24,
                    "aabb_inside_container": True,
                    "aabb_pairwise_interior_disjoint": True,
                    "deterministic_ordering_by_particle_id": True,
                    "maxrect_capacity_gate": True,
                    "layer_count": 1,
                    "layer_axis": 1,
                    "corner_policy": "lower_xz_corner_with_height_slack_first_layer_candidate",
                    "global_dimension_priority": "descending_minimum_side_then_volume",
                    "certified_pairwise_aabb_separation": 0.0,
                    "certified_wall_clearance": 0.0,
                },
                "initial_state_exactly_separated": True,
                "initial_metrics": {
                    "contact_count": 0,
                    "wall_contact_count": 0,
                    "sum_delta_squared": 0.0,
                    "maximum_penetration": 0.0,
                },
            },
        "final_uniform_scale": 1.0,
        "contact_count": 0,
        "wall_contact_count": 0,
        "sum_delta_squared": 0.0,
        "maximum_penetration": 0.0,
        "independent_validation": {"valid": True},
        "identity_and_shape": {"valid": True, "uniform_scale": 1.0},
        "terminal_scale_policy": "full_scale_first",
        "full_scale_solver_attempted": True,
        "full_scale_solver_succeeded": True,
        "sqp_worker_executed": False,
        "pybullet_worker_executed": False,
        "pybullet": {
            "worker_executed": False,
            "skipped": True,
            "reason": "skipped_certified_zero_contact_initialization",
        },
        "uniform_scale_relaxation": None,
        "sqp_exact": {
            "terminal_scale_policy": "full_scale_first",
            "full_scale_solver_attempted": True,
            "full_scale_solver_succeeded": True,
            "sqp_worker_executed": False,
            "final_uniform_scale": 1.0,
            "uniform_scale_relaxation": None,
            "uniform_scale_relaxation_attempts": [],
            "sqp": {
                "success": True,
                "reason": "already_separated",
                "iterations": 0,
                "initial_metrics": {
                    "contact_count": 0,
                    "wall_contact_count": 0,
                    "sum_delta_squared": 0.0,
                    "maximum_penetration": 0.0,
                },
                "final_metrics": {
                    "contact_count": 0,
                    "wall_contact_count": 0,
                    "sum_delta_squared": 0.0,
                    "maximum_penetration": 0.0,
                },
                "solver_reports": [],
            },
            "exact_handoff": None,
            "post_exact_sqp": None,
            "final_exact": None,
            "continuation_stages": [],
        },
        "versions": {
            "osqp": [],
            "pybullet_distribution": None,
            "pybullet_api_version": None,
            "sqp_worker_python": None,
            "sqp_worker_executable": None,
            "sqp_numpy": None,
        },
    }
    _write_json(audit / "placement_report.json", placement)
    validation = {
        "valid": True,
        "geometry": {"valid": True},
        "topology": {"valid": True},
        "files": {"valid": True},
    }
    _write_json(audit / "validation_report.json", validation)
    _write_json(audit / "topology_report.json", {"valid": True})
    _write_json(
        audit / "roundtrip_report.json",
        {
            "valid": True,
            "node_count": 4,
            "edge_count": 6,
            "face_count": 4,
            "element_count": 2,
        },
    )
    files, directories = module._case_completion_tree(case_dir)
    row_payload = module._summary_row_payload(row)
    _write_json(
        audit / "completion_record.json",
        {
            "format_version": 1,
            "case_id": case.case_id,
            "backend": module.BACKEND,
            "resolved_config_sha256": module._json_digest(config.to_dict()),
            "row": row_payload,
            "row_sha256": module._json_digest(row_payload),
            "files": files,
            "directories": directories,
        },
    )
    monkeypatch.setattr(module, "_valid_resumable_case", lambda **kwargs: True)
    monkeypatch.setattr(
        module,
        "_reopen_export",
        lambda *args, **kwargs: {
            "valid": True,
            "node_count": 4,
            "edge_count": 6,
            "face_count": 4,
            "element_count": 2,
            "file_row_counts": {},
            "element_phase_counts": {},
        },
    )
    result = module._audit_new_case(
        case=case, row=row, campaign_root=campaign, config=config
    )
    assert result["final_uniform_scale"] == 1.0
    assert result["contact_count"] == 0

    (case_dir / "Input_nodos.txt").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(module.FinalCampaignAuditError, match="hashes differ"):
        module._audit_new_case(
            case=case, row=row, campaign_root=campaign, config=config
        )


def test_main_refuses_to_write_report_inside_official_campaign(tmp_path: Path) -> None:
    module = _load_script()
    repository = tmp_path / "repository"
    official = repository / module.OFFICIAL_CAMPAIGN_RELATIVE.as_posix()
    official.mkdir(parents=True)
    forbidden = official / "audit.json"
    assert (
        module.main(
            [
                "--repository-root",
                str(repository),
                "--report",
                str(forbidden),
            ]
        )
        == 1
    )
    assert not forbidden.exists()
