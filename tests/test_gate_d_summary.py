from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

from external_postprocess.packing import gate_d_summary
from external_postprocess.packing.gate_d_reference import GATE_D_CASES
from external_postprocess.packing.gate_d_summary import (
    GATE_C_R01_CASES,
    GATE_D_NEW_CASES,
    audit_gate_d_evidence,
)
from external_postprocess.campaign_protection import CampaignProtectionError


EXPORTS = (
    "Input_aristas.txt",
    "Input_caras.txt",
    "Input_nodos.txt",
    "input_elements.txt",
)
COMPARISONS = (
    "algorithm_parameters",
    "case_id",
    "exported_file_sha256",
    "full_validation",
    "particle_ids",
    "semantic_pose_sha256",
    "terminal_metrics",
)
CHECKS = (
    "case_id",
    "config_hash",
    "full_validation",
    "identity_and_shape",
    "performance_budget",
    "reference_success",
    "terminal_metrics_zero",
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _zero_metrics() -> dict[str, Any]:
    return {
        "contact_count": 0,
        "wall_contact_count": 0,
        "sum_delta_squared": 0.0,
        "maximum_penetration": 0.0,
    }


def _full_validation() -> dict[str, Any]:
    return {
        "valid": True,
        "topology_valid": True,
        "roundtrip_valid": True,
        "artifacts": {name: name for name in EXPORTS},
    }


def _sqp_report(case_id: str, *, uniform_scale: float = 1.0) -> dict[str, Any]:
    report = {
        "case_id": case_id,
        "success": True,
        "terminal_scale_policy": "full_scale_first",
        "full_scale_solver_attempted": True,
        "sqp_worker_executed": True,
        "campaign_execution_allowed": False,
        "settings": {"max_iterations": 60, "handoff_contact_count": 16},
        "maximum_alternating_cycles": 10,
        "identity_and_shape": {
            "valid": True,
            "identities_preserved": True,
            "rigid_shapes_preserved": True,
        },
        "full_validation": _full_validation(),
        "sqp": {
            "success": True,
            "solver_reports": [{"solver_version": "mock"}],
            "final_metrics": _zero_metrics(),
        },
        "exact_handoff": None,
        "post_exact_sqp": None,
        "final_exact": None,
        "continuation_stages": [],
        "uniform_scale_relaxation_attempts": [],
    }
    if uniform_scale != 1.0:
        report["final_uniform_scale"] = uniform_scale
        report["identity_and_shape"].update(
            {
                "rigid_shapes_preserved": False,
                "similar_shapes_preserved": True,
                "uniform_scale": uniform_scale,
            }
        )
        report["uniform_scale_relaxation"] = {
            "attempted": True,
            "success": True,
            "uniform_scale": uniform_scale,
            "final_metrics": _zero_metrics(),
            "independent_validation": {"valid": True},
            "uniform_scale_audit": {"valid": True},
        }
        report["uniform_scale_relaxation_attempts"] = [
            {
                "attempt_order": "after_full_scale_solver_exhaustion",
                "accepted": True,
                "evidence": report["uniform_scale_relaxation"],
            }
        ]
    return report


def _write_sqp(
    directory: Path,
    case_id: str,
    index: int,
    *,
    uniform_scale: float = 1.0,
) -> dict[str, Any]:
    report = _sqp_report(case_id, uniform_scale=uniform_scale)
    _write_json(directory / "report.json", report)
    particle_ids = np.asarray([f"{case_id}-p0", f"{case_id}-p1"])
    centers = np.asarray([[index, 1.0, 2.0], [3.0, 4.0, 5.0]], dtype=float)
    orientations = np.repeat(np.eye(3)[None, :, :], 2, axis=0)
    np.savez_compressed(
        directory / "final_poses.npz",
        particle_ids=particle_ids,
        centers=centers,
        orientations=orientations,
        uniform_scale=np.asarray(uniform_scale),
    )
    validation = directory / "validation"
    validation.mkdir()
    for artifact_index, name in enumerate(EXPORTS):
        (validation / name).write_text(
            f"{case_id} export {artifact_index}\n", encoding="utf-8"
        )
    return report


def _comparison_payload(sqp_directory: Path, sqp: dict[str, Any]) -> dict[str, Any]:
    pose = gate_d_summary._pose_semantics(sqp_directory / "final_poses.npz")
    artifacts = gate_d_summary._artifact_hashes(sqp_directory, sqp["full_validation"])
    signature = gate_d_summary._algorithm_signature(sqp)
    return {
        "case_id": {
            "baseline": sqp["case_id"],
            "repetition": sqp["case_id"],
            "match": True,
        },
        "particle_ids": {
            "baseline_count": pose["particle_count"],
            "repetition_count": pose["particle_count"],
            "baseline_sha256": pose["particle_ids_sha256"],
            "repetition_sha256": pose["particle_ids_sha256"],
            "match": True,
        },
        "semantic_pose_sha256": {
            "baseline": pose["semantic_pose_sha256"],
            "repetition": pose["semantic_pose_sha256"],
            "match": True,
        },
        "exported_file_sha256": {
            "baseline": artifacts,
            "repetition": artifacts,
            "match": True,
        },
        "terminal_metrics": {
            "baseline": _zero_metrics(),
            "repetition": _zero_metrics(),
            "match": True,
        },
        "full_validation": {
            "baseline": sqp["full_validation"],
            "repetition": sqp["full_validation"],
            "match": True,
        },
        "algorithm_parameters": {
            "baseline": signature,
            "repetition": signature,
            "match": True,
        },
    }


def test_algorithm_signature_includes_scale_order_and_solver_provenance() -> None:
    signature = gate_d_summary._algorithm_signature(
        _sqp_report(GATE_D_CASES[0])
    )

    assert signature["terminal_scale_policy"] == "full_scale_first"
    assert signature["full_scale_solver_attempted"] is True
    assert signature["sqp_worker_executed"] is True


def _build_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    supplementary_algorithm_case: str | None = None,
    relaxed_gate_d_cases: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    repository = tmp_path / "repository"
    config = repository / "examples" / "external_campaign_3d_w100.json"
    config.parent.mkdir(parents=True)
    config.write_bytes(b"canonical test configuration\n")
    config_hash = hashlib.sha256(config.read_bytes()).hexdigest()
    monkeypatch.setattr(gate_d_summary, "CANONICAL_CONFIG_SHA256", config_hash)

    gate_c_root = repository / "output" / "packing_research" / "gate_c"
    summary_entries: list[dict[str, Any]] = []
    gate_c_reports: dict[str, Path] = {}
    repeated_sqp_reports: dict[str, Path] = {}
    for index, case_id in enumerate(GATE_C_R01_CASES):
        baseline = gate_c_root / case_id / "baseline" / "sqp_exact"
        baseline_sqp = _write_sqp(baseline, case_id, index)
        repeat_root = gate_c_root / case_id / "repeat_02"
        repetition = repeat_root / "gate_b_repeat"
        repeated_directory = repetition / "sqp_exact"
        repeated_sqp = _write_sqp(repeated_directory, case_id, index)
        gate_b = {
            "gate": "B",
            "case_id": case_id,
            "campaign_execution_allowed": False,
            "success": True,
            "sqp_exact": repeated_sqp,
        }
        _write_json(repetition / "gate_report.json", gate_b)
        comparisons = _comparison_payload(repeated_directory, repeated_sqp)
        if supplementary_algorithm_case == case_id:
            comparisons.pop("algorithm_parameters")
            signature = gate_d_summary._algorithm_signature(repeated_sqp)
            _write_json(
                repeat_root / "algorithm_parameters_audit.json",
                {
                    "format_version": 1,
                    "case_id": case_id,
                    "match": True,
                    "baseline": signature,
                    "repetition": signature,
                },
            )
        gate_c_report = {
            "format_version": 1,
            "gate": "C",
            "case_id": case_id,
            "reference_only": True,
            "campaign_execution_allowed": False,
            "success": True,
            "reason": "exactly_reproducible",
            "total_seconds": float(100 + index),
            "baseline_sqp_dir": str(baseline),
            "comparisons": comparisons,
        }
        report_path = repeat_root / "gate_c_report.json"
        _write_json(report_path, gate_c_report)
        pose = gate_d_summary._pose_semantics(repeated_directory / "final_poses.npz")
        summary_entries.append(
            {
                "case_id": case_id,
                "success": True,
                "reason": "exactly_reproducible",
                "all_seven_match": True,
                "comparisons": {name: True for name in COMPARISONS},
                "report": str(report_path.relative_to(repository)),
                "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
                "seconds": float(100 + index),
                "semantic_pose_sha256": pose["semantic_pose_sha256"],
                "terminal_metrics": _zero_metrics(),
            }
        )
        assert baseline_sqp == repeated_sqp
        gate_c_reports[case_id] = report_path
        repeated_sqp_reports[case_id] = repeated_directory / "report.json"

    gate_c_summary = {
        "format_version": 1,
        "gate": "C",
        "reference_only": True,
        "campaign_execution_allowed": False,
        "success": True,
        "total_cases": 6,
        "passed_cases": 6,
        "config": str(config),
        "config_sha256": config_hash,
        "cases": summary_entries,
    }
    gate_c_summary_path = gate_c_root / "gate_c_summary.json"
    _write_json(gate_c_summary_path, gate_c_summary)

    gate_d_root = repository / "output" / "packing_research" / "gate_d"
    gate_d_reports: dict[str, Path] = {}
    gate_d_sqp_reports: dict[str, Path] = {}
    for index, case_id in enumerate(GATE_D_NEW_CASES):
        budget_seconds = {
            "CA2": 600.0,
            "CA3": 1_200.0,
            "CA4": 1_800.0,
        }[case_id.split("_", 1)[0]]
        case_root = gate_d_root / case_id
        reference_root = case_root / "reference"
        sqp_directory = reference_root / "sqp_exact"
        uniform_scale = 0.999 if case_id in relaxed_gate_d_cases else 1.0
        sqp = _write_sqp(
            sqp_directory,
            case_id,
            index + 100,
            uniform_scale=uniform_scale,
        )
        _write_json(
            reference_root / "gate_report.json",
            {
                "gate": "D-reference",
                "case_id": case_id,
                "campaign_execution_allowed": False,
                "success": True,
                "sqp_exact": sqp,
            },
        )
        report = {
            "format_version": 1,
            "gate": "D",
            "case_id": case_id,
            "reference_only": True,
            "campaign_execution_allowed": False,
            "success": True,
            "reason": "case_validated",
            "total_seconds": 100.0,
            "performance_budget": {
                "budget_seconds": budget_seconds,
                "elapsed_seconds": 100.0,
                "elapsed_is_finite": True,
                "within_budget": True,
            },
            "configuration": {
                "sha256": config_hash,
                "expected_sha256": config_hash,
                "canonical_hash_required": True,
                "match": True,
            },
            "checks": {name: True for name in CHECKS},
            "terminal_metrics": _zero_metrics(),
        }
        if uniform_scale != 1.0:
            report["uniform_scale_policy"] = (
                gate_d_summary._uniform_scale_policy(sqp)
            )
        report_path = case_root / "gate_d_report.json"
        _write_json(report_path, report)
        gate_d_reports[case_id] = report_path
        gate_d_sqp_reports[case_id] = sqp_directory / "report.json"
    return {
        "repository": repository,
        "config_hash": config_hash,
        "gate_c_summary": gate_c_summary_path,
        "gate_c_reports": gate_c_reports,
        "repeated_sqp_reports": repeated_sqp_reports,
        "gate_d_root": gate_d_root,
        "gate_d_reports": gate_d_reports,
        "gate_d_sqp_reports": gate_d_sqp_reports,
    }


def _audit(evidence: dict[str, Any]) -> dict[str, Any]:
    return audit_gate_d_evidence(
        evidence["repository"], evidence["gate_c_summary"], evidence["gate_d_root"]
    )


def _mutate_json(path: Path, callback: Callable[[dict[str, Any]], None]) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    callback(payload)
    _write_json(path, payload)


def test_gate_d_summary_uses_the_exact_eighteen_case_source_partition() -> None:
    assert len(GATE_D_CASES) == len(set(GATE_D_CASES)) == 18
    assert len(GATE_C_R01_CASES) == 6
    assert len(GATE_D_NEW_CASES) == 12
    assert set(GATE_C_R01_CASES).isdisjoint(GATE_D_NEW_CASES)
    assert set(GATE_C_R01_CASES) | set(GATE_D_NEW_CASES) == set(GATE_D_CASES)
    assert all(case.endswith("_R01") for case in GATE_C_R01_CASES)
    assert all(case.endswith(("_R02", "_R03")) for case in GATE_D_NEW_CASES)


def test_gate_d_summary_accepts_only_complete_persisted_evidence_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence = _build_evidence(tmp_path, monkeypatch)
    report = _audit(evidence)

    assert report["success"] is True
    assert report["reason"] == "gate_d_passed"
    assert report["campaign_execution_allowed"] is False
    assert report["reference_only"] is True
    assert report["passed_cases"] == report["total_cases"] == 18
    assert report["source_counts"] == {"gate_c_r01": 6, "gate_d_r02_r03": 12}
    assert report["uniform_scale_summary"] == {
        "total_cases": 18,
        "classified_cases": 18,
        "strict_full_scale_count": 18,
        "relaxed_scale_count": 0,
        "relaxed_case_ids": [],
        "approved_relaxed_uniform_scale": 0.999,
        "classification_complete": True,
    }
    assert tuple(case["case_id"] for case in report["cases"]) == GATE_D_CASES
    assert all(len(case["report_sha256"]) == 64 for case in report["cases"])
    r01 = [case for case in report["cases"] if case["source_gate"] == "C"]
    assert all(len(case["persisted_sqp_sha256"]) == 64 for case in r01)
    assert all(len(case["persisted_gate_b_sha256"]) == 64 for case in r01)
    assert all(
        case["uniform_scale_policy"]["strict_full_scale"] is True
        and case["uniform_scale_policy"]["scale_declared_explicitly"] is False
        for case in r01
    )
    assert {
        case["case_id"].split("_", 1)[0]: case["performance"]["budget_seconds"]
        for case in report["cases"]
    } == {"CA2": 600.0, "CA3": 1_200.0, "CA4": 1_800.0}
    assert all(case["performance"]["within_budget"] for case in report["cases"])
    output = evidence["gate_d_root"] / "gate_d_summary.json"
    assert json.loads(output.read_text(encoding="utf-8")) == report
    assert not list(evidence["gate_d_root"].glob(".gate_d_summary.json.*"))


def test_gate_d_read_only_reaudit_preserves_accepted_summary_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence = _build_evidence(tmp_path, monkeypatch)
    accepted = _audit(evidence)
    summary = evidence["gate_d_root"] / "gate_d_summary.json"
    before = summary.read_bytes()

    reaudited = audit_gate_d_evidence(
        evidence["repository"],
        evidence["gate_c_summary"],
        evidence["gate_d_root"],
        persist=False,
    )

    assert reaudited["success"] is True
    assert {key: value for key, value in reaudited.items() if key != "timestamp"} == {
        key: value for key, value in accepted.items() if key != "timestamp"
    }
    assert summary.read_bytes() == before


def test_gate_d_summary_aggregates_only_evidence_backed_relaxed_scales(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    relaxed_cases = frozenset(
        {"CA4_A2_G1_R02", "CA4_A2_G1_R03"}
    )
    evidence = _build_evidence(
        tmp_path,
        monkeypatch,
        relaxed_gate_d_cases=relaxed_cases,
    )

    report = _audit(evidence)

    assert report["success"] is True
    assert report["uniform_scale_summary"] == {
        "total_cases": 18,
        "classified_cases": 18,
        "strict_full_scale_count": 16,
        "relaxed_scale_count": 2,
        "relaxed_case_ids": ["CA4_A2_G1_R02", "CA4_A2_G1_R03"],
        "approved_relaxed_uniform_scale": 0.999,
        "classification_complete": True,
    }


def test_uniform_scale_aggregate_fails_closed_on_ambiguous_policy() -> None:
    case_id = GATE_D_CASES[0]
    policy = gate_d_summary._uniform_scale_policy(_sqp_report(case_id))
    policy["relaxed_scale_used"] = True

    with pytest.raises(ValueError, match="not classified exactly once"):
        gate_d_summary._summarize_uniform_scales(
            [{"case_id": case_id, "uniform_scale_policy": policy}]
        )


def test_gate_d_summary_reaudits_legacy_seventh_comparison_from_persisted_sqp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy_case = GATE_C_R01_CASES[-1]
    evidence = _build_evidence(
        tmp_path, monkeypatch, supplementary_algorithm_case=legacy_case
    )
    report = _audit(evidence)
    assert report["success"] is True
    audited = next(case for case in report["cases"] if case["case_id"] == legacy_case)
    assert len(audited["algorithm_audit_sha256"]) == 64
    assert audited["algorithm_parameters"]["match"] is True


def test_gate_d_summary_cli_has_no_campaign_resume_or_case_execution_path() -> None:
    parser = gate_d_summary._parser()
    option_strings = {
        option for action in parser._actions for option in action.option_strings
    }
    destinations = {action.dest for action in parser._actions}
    assert option_strings >= {"--repository-root", "--gate-c-summary", "--gate-d-root"}
    assert "--campaign" not in option_strings
    assert "--resume" not in option_strings
    assert "--case" not in option_strings
    assert not {"campaign", "resume", "case_id"} & destinations


def test_gate_d_summary_cannot_persist_inside_official_campaign(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    official = repository / "output/external_campaign_3d_w100"
    official.mkdir(parents=True)
    target = official / "cases/CA1_A2_G1_R01"

    with pytest.raises(CampaignProtectionError, match="official campaign"):
        audit_gate_d_evidence(
            repository,
            repository / "missing_gate_c.json",
            target,
        )

    assert not target.exists()


@pytest.mark.parametrize(
    "mutation",
    ("config_hash", "summary_comparison", "source_report", "persisted_metrics"),
)
def test_gate_d_summary_fails_closed_on_invalid_gate_c_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    evidence = _build_evidence(tmp_path, monkeypatch)
    case_id = GATE_C_R01_CASES[0]
    if mutation == "config_hash":
        _mutate_json(
            evidence["gate_c_summary"],
            lambda payload: payload.__setitem__("config_sha256", "0" * 64),
        )
    elif mutation == "summary_comparison":
        def fail_comparison(payload: dict[str, Any]) -> None:
            payload["cases"][0]["comparisons"]["terminal_metrics"] = False

        _mutate_json(evidence["gate_c_summary"], fail_comparison)
    elif mutation == "source_report":
        _mutate_json(
            evidence["gate_c_reports"][case_id],
            lambda payload: payload.__setitem__("success", False),
        )
    # Deliberadamente no se actualiza en el resumen el hash del informe firmado.
    else:
        def add_contact(payload: dict[str, Any]) -> None:
            payload["sqp"]["final_metrics"]["contact_count"] = 1

        _mutate_json(evidence["repeated_sqp_reports"][case_id], add_contact)

    report = _audit(evidence)
    assert report["success"] is False
    assert report["passed_cases"] < 18
    assert report["errors"]
    assert json.loads(
        (evidence["gate_d_root"] / "gate_d_summary.json").read_text(encoding="utf-8")
    ) == report


@pytest.mark.parametrize(
    ("source", "seconds"),
    (
        ("summary", 0.0),
        ("summary", -1.0),
        ("summary", 600.000001),
        ("report", 600.000001),
        ("report", float("inf")),
    ),
)
def test_gate_d_summary_enforces_finite_positive_r01_family_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    seconds: float,
) -> None:
    evidence = _build_evidence(tmp_path, monkeypatch)
    case_id = next(case for case in GATE_C_R01_CASES if case.startswith("CA2_"))
    if source == "summary":
        def alter_summary(payload: dict[str, Any]) -> None:
            entry = next(item for item in payload["cases"] if item["case_id"] == case_id)
            entry["seconds"] = seconds

        _mutate_json(evidence["gate_c_summary"], alter_summary)
    else:
        report_path = evidence["gate_c_reports"][case_id]
        _mutate_json(
            report_path,
            lambda payload: payload.__setitem__("total_seconds", seconds),
        )

        def refresh_hash(payload: dict[str, Any]) -> None:
            entry = next(item for item in payload["cases"] if item["case_id"] == case_id)
            entry["report_sha256"] = hashlib.sha256(report_path.read_bytes()).hexdigest()

        _mutate_json(evidence["gate_c_summary"], refresh_hash)

    report = _audit(evidence)
    assert report["success"] is False
    assert any(
        error.get("case_id") == case_id and "seconds" in error["error"]
        for error in report["errors"]
    )


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("success", False),
        ("configuration.match", False),
        ("checks.full_validation", False),
        ("checks.performance_budget", False),
        ("performance_budget.budget_seconds", 601.0),
        ("performance_budget.elapsed_seconds", 99.0),
        ("performance_budget.within_budget", False),
        ("total_seconds", 600.000001),
        ("total_seconds", 0.0),
        ("terminal_metrics.maximum_penetration", 1.0e-20),
        ("case_id", "CA1_A2_G1_R01"),
    ),
)
def test_gate_d_summary_fails_closed_on_invalid_gate_d_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: Any,
) -> None:
    evidence = _build_evidence(tmp_path, monkeypatch)
    case_id = GATE_D_NEW_CASES[0]

    def mutate(payload: dict[str, Any]) -> None:
        target = payload
        parts = field.split(".")
        for part in parts[:-1]:
            target = target[part]
        target[parts[-1]] = value

    _mutate_json(evidence["gate_d_reports"][case_id], mutate)
    report = _audit(evidence)
    assert report["success"] is False
    assert report["source_counts"]["gate_d_r02_r03"] == 11


def test_gate_d_reaudit_rejects_duplicate_success_key_in_gate_c_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence = _build_evidence(tmp_path, monkeypatch)
    path = evidence["gate_c_summary"]
    raw = path.read_text(encoding="utf-8")
    path.write_text(raw.replace("{", '{\n  "success": false,', 1), encoding="utf-8")

    result = _audit(evidence)

    assert result["success"] is False
    assert "duplicate JSON key" in json.dumps(result["errors"])


def test_gate_d_reaudit_rejects_duplicate_contact_metric_in_raw_sqp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence = _build_evidence(tmp_path, monkeypatch)
    path = next(iter(evidence["gate_d_sqp_reports"].values()))
    raw = path.read_text(encoding="utf-8")
    path.write_text(
        raw.replace(
            '"contact_count": 0,',
            '"contact_count": 0,\n    "contact_count": 0,',
            1,
        ),
        encoding="utf-8",
    )

    result = _audit(evidence)

    assert result["success"] is False
    assert "duplicate JSON key" in json.dumps(result["errors"])


def test_gate_d_summary_reaudits_the_persisted_sqp_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence = _build_evidence(tmp_path, monkeypatch)
    case_id = GATE_D_NEW_CASES[0]

    def add_hidden_contact(payload: dict[str, Any]) -> None:
        payload["sqp"]["final_metrics"]["contact_count"] = 1

    _mutate_json(evidence["gate_d_sqp_reports"][case_id], add_hidden_contact)
    report = _audit(evidence)

    assert report["success"] is False
    assert report["source_counts"]["gate_d_r02_r03"] == 11
    assert any(error.get("case_id") == case_id for error in report["errors"])


def test_gate_d_summary_rejects_missing_and_unexpected_report_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence = _build_evidence(tmp_path, monkeypatch)
    evidence["gate_d_reports"][GATE_D_NEW_CASES[0]].unlink()
    _write_json(
        evidence["gate_d_root"] / "CA1_A2_G1_R01" / "gate_d_report.json",
        {"case_id": "CA1_A2_G1_R01", "success": True},
    )
    report = _audit(evidence)
    assert report["success"] is False
    assert any(error["source"] == "gate_d_discovery" for error in report["errors"])
    assert any(error.get("case_id") == GATE_D_NEW_CASES[0] for error in report["errors"])
