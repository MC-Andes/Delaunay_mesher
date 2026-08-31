from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

import pytest

from external_postprocess.packing import gate_d_reference
from external_postprocess.packing.gate_d_reference import (
    CANONICAL_CONFIG_SHA256,
    GATE_D_CASES,
    GATE_D_TIME_BUDGET_SECONDS,
    run_gate_d_case,
)


EXPECTED_GATE_D_CASES = tuple(
    f"CA{coarse}_A2_G{gradation}_R{replicate:02d}"
    for coarse in (2, 3, 4)
    for gradation in (1, 4)
    for replicate in (1, 2, 3)
)


def _all_campaign_cases() -> set[str]:
    scenario_pairs = (
        ("CA1", "A2"),
        ("CA2", "A2"),
        ("CA3", "A2"),
        ("CA4", "A2"),
        ("CA4", "A1"),
        ("CA4", "A3"),
    )
    return {
        f"{coarse}_{elongated}_{gradation}_{replicate}"
        for (coarse, elongated), gradation, replicate in itertools.product(
            scenario_pairs,
            ("G1", "G2", "G3", "G4"),
            ("R01", "R02", "R03"),
        )
    }


def _sqp_report(
    case_id: str,
    *,
    contacts: int = 0,
    walls: int = 0,
    sum_delta_squared: float = 0.0,
    maximum_penetration: float = 0.0,
    identity_valid: bool = True,
    validation_valid: bool = True,
    uniform_scale: float = 1.0,
) -> dict[str, Any]:
    report = {
        "case_id": case_id,
        "success": True,
        "terminal_scale_policy": "full_scale_first",
        "full_scale_solver_attempted": True,
        "sqp_worker_executed": True,
        "campaign_execution_allowed": False,
        "final_uniform_scale": uniform_scale,
        "identity_and_shape": {
            "valid": identity_valid,
            "identities_preserved": identity_valid,
            "rigid_shapes_preserved": identity_valid and uniform_scale == 1.0,
            "similar_shapes_preserved": identity_valid,
            "uniform_scale": uniform_scale,
        },
        "full_validation": {
            "valid": validation_valid,
            "artifacts": {
                "Input_aristas.txt": "Input_aristas.txt",
                "Input_caras.txt": "Input_caras.txt",
                "Input_nodos.txt": "Input_nodos.txt",
                "input_elements.txt": "input_elements.txt",
            },
        },
        "sqp": {
            "success": contacts == 0 and walls == 0,
            "solver_reports": [{"solver_version": "mock"}],
            "final_metrics": {
                "contact_count": contacts,
                "wall_contact_count": walls,
                "sum_delta_squared": sum_delta_squared,
                "maximum_penetration": maximum_penetration,
            },
        },
        "exact_handoff": None,
        "post_exact_sqp": None,
        "final_exact": None,
        "continuation_stages": [],
        "uniform_scale_relaxation_attempts": [],
    }
    if uniform_scale != 1.0:
        report["uniform_scale_relaxation"] = {
            "attempted": True,
            "success": True,
            "uniform_scale": uniform_scale,
            "final_metrics": {
                "contact_count": 0,
                "wall_contact_count": 0,
                "sum_delta_squared": 0.0,
                "maximum_penetration": 0.0,
            },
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


def _install_reference(
    monkeypatch: pytest.MonkeyPatch,
    *,
    sqp_options: dict[str, Any] | None = None,
    gate_success: bool = True,
    corrupt_persisted_gate: bool = False,
) -> list[tuple[Any, ...]]:
    calls: list[tuple[Any, ...]] = []

    def fake_reference(
        config_path: str | Path,
        options_path: str | Path,
        case_id: str,
        output_directory: str | Path,
        **kwargs: Any,
    ) -> dict[str, Any]:
        destination = Path(output_directory)
        calls.append((config_path, options_path, case_id, destination, kwargs))
        sqp = _sqp_report(case_id, **(sqp_options or {}))
        sqp_directory = destination / "sqp_exact"
        sqp_directory.mkdir(parents=True)
        (sqp_directory / "report.json").write_text(
            json.dumps(sqp, sort_keys=True) + "\n", encoding="utf-8"
        )
        gate = {
            "gate": "D-reference",
            "case_id": case_id,
            "campaign_execution_allowed": False,
            "success": gate_success,
            "sqp_exact": sqp,
        }
        persisted = dict(gate)
        if corrupt_persisted_gate:
            persisted["case_id"] = "wrong-case"
        (destination / "gate_report.json").write_text(
            json.dumps(persisted, sort_keys=True) + "\n", encoding="utf-8"
        )
        return gate

    monkeypatch.setattr(gate_d_reference, "_run_isolated_case", fake_reference)
    return calls


def _run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    sqp_options: dict[str, Any] | None = None,
    gate_success: bool = True,
    corrupt_persisted_gate: bool = False,
) -> tuple[dict[str, Any], Path, list[tuple[Any, ...]], str]:
    config = tmp_path / "copied-config.json"
    config.write_bytes(b"validated configuration\n")
    expected = hashlib.sha256(config.read_bytes()).hexdigest()
    output = tmp_path / "gate-d" / EXPECTED_GATE_D_CASES[0]
    calls = _install_reference(
        monkeypatch,
        sqp_options=sqp_options,
        gate_success=gate_success,
        corrupt_persisted_gate=corrupt_persisted_gate,
    )
    report = run_gate_d_case(
        config,
        tmp_path / "options.json",
        EXPECTED_GATE_D_CASES[0],
        output,
        pybullet_python="python-pybullet",
        qp_python="python-sqp",
        expected_config_sha256=expected,
    )
    return report, output, calls, expected


def test_gate_d_whitelist_is_exactly_the_declared_eighteen_cases() -> None:
    assert GATE_D_CASES == EXPECTED_GATE_D_CASES
    assert len(GATE_D_CASES) == len(set(GATE_D_CASES)) == 18
    assert dict(GATE_D_TIME_BUDGET_SECONDS) == {
        "CA2": 600.0,
        "CA3": 1_200.0,
        "CA4": 1_800.0,
    }


def test_gate_d_rejects_all_other_campaign_cases_before_creating_output(
    tmp_path: Path,
) -> None:
    all_cases = _all_campaign_cases()
    assert len(all_cases) == 72
    rejected = all_cases - set(GATE_D_CASES)
    assert len(rejected) == 54
    output = tmp_path / "must-not-exist"
    for case_id in sorted(rejected):
        with pytest.raises(ValueError, match="Gate-D runner only accepts"):
            run_gate_d_case(
                tmp_path / "config.json",
                tmp_path / "options.json",
                case_id,
                output,
                pybullet_python="python-pybullet",
                qp_python="python-sqp",
            )
    assert not output.exists()


def test_gate_d_cli_has_no_campaign_or_resume_path() -> None:
    parser = gate_d_reference._parser()
    option_strings = {
        option for action in parser._actions for option in action.option_strings
    }
    destinations = {action.dest for action in parser._actions}
    assert "--output" in option_strings
    assert "--expected-config-sha256" in option_strings
    assert "--campaign" not in option_strings
    assert "--resume" not in option_strings
    assert "campaign" not in destinations
    assert "resume" not in destinations


def test_gate_d_cli_dispatches_config_options_case_and_output_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def fake_run(*args: Any, **kwargs: Any) -> dict[str, Any]:
        captured.append((args, kwargs))
        return {"success": True}

    monkeypatch.setattr(gate_d_reference, "run_gate_d_case", fake_run)
    config = tmp_path / "config.json"
    options = tmp_path / "options.json"
    output = tmp_path / "output"
    result = gate_d_reference.main(
        [
            "--config",
            str(config),
            "--options",
            str(options),
            "--case",
            GATE_D_CASES[0],
            "--output",
            str(output),
        ]
    )

    assert result == 0
    assert len(captured) == 1
    positional, keyword = captured[0]
    assert positional == (str(config), str(options), GATE_D_CASES[0], str(output))
    assert keyword["expected_config_sha256"] == CANONICAL_CONFIG_SHA256


def test_gate_d_validates_one_case_in_an_explicit_fresh_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report, output, calls, expected_hash = _run(tmp_path, monkeypatch)
    assert report["success"] is True
    assert report["reason"] == "case_validated"
    assert report["campaign_execution_allowed"] is False
    assert report["case_id"] == EXPECTED_GATE_D_CASES[0]
    assert report["configuration"] == {
        "sha256": expected_hash,
        "expected_sha256": expected_hash,
        "canonical_hash_required": True,
        "match": True,
    }
    assert report["terminal_metrics"] == {
        "contact_count": 0,
        "wall_contact_count": 0,
        "sum_delta_squared": 0.0,
        "maximum_penetration": 0.0,
    }
    assert report["performance_budget"]["budget_seconds"] == 600.0
    assert report["performance_budget"]["elapsed_is_finite"] is True
    assert report["performance_budget"]["within_budget"] is True
    assert report["performance_budget"]["elapsed_seconds"] == report["total_seconds"]
    assert all(report["checks"].values())
    assert len(calls) == 1
    assert calls[0][2] == EXPECTED_GATE_D_CASES[0]
    assert calls[0][3] == output.resolve() / "reference"
    assert calls[0][4]["allowed_cases"] is GATE_D_CASES
    assert calls[0][4]["gate"] == "D-reference"
    assert calls[0][4]["runner_name"] == "Gate-D"
    persisted = json.loads((output / "gate_d_report.json").read_text())
    assert persisted == report
    assert not list(output.glob(".gate_d_report.json.*"))


def test_gate_d_accepts_only_the_explicitly_audited_0999_scale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report, _, _, _ = _run(
        tmp_path,
        monkeypatch,
        sqp_options={"uniform_scale": 0.999},
    )

    assert report["success"] is True
    assert report["uniform_scale_policy"] == {
        "valid": True,
        "scale_declared_explicitly": True,
        "final_uniform_scale": 0.999,
        "strict_full_scale": False,
        "relaxed_scale_allowed": 0.999,
        "relaxed_scale_used": True,
        "relaxed_evidence_valid": True,
    }


def test_gate_d_rejects_an_unapproved_uniform_scale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report, _, _, _ = _run(
        tmp_path,
        monkeypatch,
        sqp_options={"uniform_scale": 0.998},
    )

    assert report["success"] is False
    assert report["reason"] == "reference_validation_failed"
    assert "unapproved scale" in report["error"]


def test_gate_d_scale_policy_rejects_a_strict_claim_with_scaled_preservation() -> None:
    report = _sqp_report(EXPECTED_GATE_D_CASES[0], uniform_scale=0.999)
    report["final_uniform_scale"] = 1.0
    report["uniform_scale_relaxation"] = None

    policy = gate_d_reference._uniform_scale_policy(report)

    assert policy["valid"] is False
    assert policy["strict_full_scale"] is False


@pytest.mark.parametrize(
    ("case_id", "budget_seconds"),
    [
        ("CA2_A2_G1_R02", 600.0),
        ("CA3_A2_G4_R03", 1_200.0),
        ("CA4_A2_G1_R01", 1_800.0),
    ],
)
def test_gate_d_performance_budget_accepts_exact_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_id: str,
    budget_seconds: float,
) -> None:
    config = tmp_path / "config.json"
    config.write_text("config", encoding="utf-8")
    output = tmp_path / case_id
    _install_reference(monkeypatch)
    readings = iter((100.0, 100.1, 100.0 + budget_seconds))
    monkeypatch.setattr(gate_d_reference, "perf_counter", lambda: next(readings))

    report = run_gate_d_case(
        config,
        tmp_path / "options.json",
        case_id,
        output,
        pybullet_python="python-pybullet",
        qp_python="python-sqp",
    )

    assert report["success"] is True
    assert report["checks"]["performance_budget"] is True
    assert report["performance_budget"] == {
        "budget_seconds": budget_seconds,
        "elapsed_seconds": budget_seconds,
        "elapsed_is_finite": True,
        "within_budget": True,
    }
    assert report["total_seconds"] == budget_seconds


@pytest.mark.parametrize(
    ("case_id", "budget_seconds"),
    [
        ("CA2_A2_G4_R01", 600.0),
        ("CA3_A2_G1_R03", 1_200.0),
        ("CA4_A2_G4_R02", 1_800.0),
    ],
)
def test_gate_d_fails_closed_when_elapsed_exceeds_family_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_id: str,
    budget_seconds: float,
) -> None:
    config = tmp_path / "config.json"
    config.write_text("config", encoding="utf-8")
    output = tmp_path / case_id
    _install_reference(monkeypatch)
    readings = iter((50.0, 50.1, 50.0 + budget_seconds + 1.0e-6))
    monkeypatch.setattr(gate_d_reference, "perf_counter", lambda: next(readings))

    report = run_gate_d_case(
        config,
        tmp_path / "options.json",
        case_id,
        output,
        pybullet_python="python-pybullet",
        qp_python="python-sqp",
    )

    assert report["success"] is False
    assert report["reason"] == "performance_budget_failed"
    assert report["checks"]["performance_budget"] is False
    assert report["performance_budget"]["budget_seconds"] == budget_seconds
    assert report["performance_budget"]["elapsed_seconds"] > budget_seconds
    assert report["performance_budget"]["elapsed_is_finite"] is True
    assert report["performance_budget"]["within_budget"] is False
    assert json.loads((output / "gate_d_report.json").read_text()) == report


@pytest.mark.parametrize("non_finite_elapsed", [float("inf"), float("nan")])
def test_gate_d_fails_closed_and_serializes_non_finite_elapsed_as_null(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    non_finite_elapsed: float,
) -> None:
    config = tmp_path / "config.json"
    config.write_text("config", encoding="utf-8")
    output = tmp_path / "output"
    _install_reference(monkeypatch)
    readings = iter((0.0, 0.1, non_finite_elapsed))
    monkeypatch.setattr(gate_d_reference, "perf_counter", lambda: next(readings))

    report = run_gate_d_case(
        config,
        tmp_path / "options.json",
        GATE_D_CASES[0],
        output,
        pybullet_python="python-pybullet",
        qp_python="python-sqp",
    )

    assert report["success"] is False
    assert report["reason"] == "performance_budget_failed"
    assert report["checks"]["performance_budget"] is False
    assert report["performance_budget"]["elapsed_seconds"] is None
    assert report["performance_budget"]["elapsed_is_finite"] is False
    assert report["performance_budget"]["within_budget"] is False
    assert report["total_seconds"] is None
    assert json.loads((output / "gate_d_report.json").read_text()) == report


def test_gate_d_requires_fresh_output_before_running_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "config.json"
    config.write_text("config", encoding="utf-8")
    output = tmp_path / "existing"
    output.mkdir()
    monkeypatch.setattr(
        gate_d_reference,
        "_run_isolated_case",
        lambda *args, **kwargs: pytest.fail("must not reuse Gate-D output"),
    )
    with pytest.raises(FileExistsError, match="fresh Gate-D output"):
        run_gate_d_case(
            config,
            tmp_path / "options.json",
            GATE_D_CASES[0],
            output,
            pybullet_python="python-pybullet",
            qp_python="python-sqp",
        )


def test_gate_d_enforces_known_hash_for_canonical_filename_before_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "external_campaign_3d_w100.json"
    config.write_bytes(b"not the canonical configuration")
    monkeypatch.setattr(
        gate_d_reference,
        "_run_isolated_case",
        lambda *args, **kwargs: pytest.fail("hash mismatch must stop execution"),
    )
    output = tmp_path / "output"
    report = run_gate_d_case(
        config,
        tmp_path / "options.json",
        GATE_D_CASES[0],
        output,
        pybullet_python="python-pybullet",
        qp_python="python-sqp",
    )
    assert report["success"] is False
    assert report["reason"] == "config_hash_mismatch"
    assert report["configuration"]["expected_sha256"] == CANONICAL_CONFIG_SHA256
    assert report["configuration"]["match"] is False
    assert json.loads((output / "gate_d_report.json").read_text()) == report


@pytest.mark.parametrize(
    ("sqp_options", "expected_reason"),
    [
        ({"contacts": 1}, "terminal_metrics_zero_failed"),
        ({"walls": 1}, "terminal_metrics_zero_failed"),
        ({"sum_delta_squared": 1.0e-20}, "terminal_metrics_zero_failed"),
        ({"maximum_penetration": 1.0e-20}, "terminal_metrics_zero_failed"),
        ({"identity_valid": False}, "reference_validation_failed"),
        ({"validation_valid": False}, "reference_validation_failed"),
    ],
)
def test_gate_d_fails_closed_unless_joint_metrics_and_validations_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sqp_options: dict[str, Any],
    expected_reason: str,
) -> None:
    report, output, calls, _ = _run(
        tmp_path, monkeypatch, sqp_options=sqp_options
    )
    assert len(calls) == 1
    assert report["success"] is False
    assert report["reason"] == expected_reason
    assert report["campaign_execution_allowed"] is False
    assert json.loads((output / "gate_d_report.json").read_text()) == report


def test_gate_d_fails_closed_on_unsuccessful_or_inconsistent_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report, _, calls, _ = _run(tmp_path, monkeypatch, gate_success=False)
    assert len(calls) == 1
    assert report["success"] is False
    assert report["reason"] == "reference_validation_failed"
    assert "not successful" in report["error"]

    second_root = tmp_path / "second"
    second_root.mkdir()
    second, _, second_calls, _ = _run(
        second_root, monkeypatch, corrupt_persisted_gate=True
    )
    assert len(second_calls) == 1
    assert second["success"] is False
    assert second["reason"] == "reference_validation_failed"
    assert "differs from return value" in second["error"]


def test_gate_d_records_missing_config_as_atomic_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        gate_d_reference,
        "_run_isolated_case",
        lambda *args, **kwargs: pytest.fail("missing config must stop execution"),
    )
    output = tmp_path / "output"
    report = run_gate_d_case(
        tmp_path / "missing.json",
        tmp_path / "options.json",
        GATE_D_CASES[-1],
        output,
        pybullet_python="python-pybullet",
        qp_python="python-sqp",
    )
    assert report["success"] is False
    assert report["reason"] == "config_preflight_failed"
    assert json.loads((output / "gate_d_report.json").read_text()) == report
