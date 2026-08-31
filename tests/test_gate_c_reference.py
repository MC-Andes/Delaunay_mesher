from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from external_postprocess.packing import gate_c_reference
from external_postprocess.packing.gate_b_reference import GATE_B_CASES
from external_postprocess.packing.gate_c_reference import run_gate_c_case


EXPECTED_CASES = (
    "CA2_A2_G1_R01",
    "CA2_A2_G4_R01",
    "CA3_A2_G1_R01",
    "CA3_A2_G4_R01",
    "CA4_A2_G1_R01",
    "CA4_A2_G4_R01",
)
ARTIFACTS = {
    "Input_aristas.txt": "Input_aristas.txt",
    "Input_caras.txt": "Input_caras.txt",
    "Input_nodos.txt": "Input_nodos.txt",
    "input_elements.txt": "input_elements.txt",
}


def _full_validation(*, node_count: int = 8) -> dict[str, Any]:
    return {
        "valid": True,
        "artifacts": dict(ARTIFACTS),
        "particle_preservation": {"valid": True, "expected_particle_count": 2},
        "sat_and_containment": {"valid": True, "particle_count": 2},
        "topology": {"valid": True, "node_count": node_count},
        "files": {"valid": True},
        "roundtrip": {"valid": True, "max_coordinate_error": 0.0},
        "exported_geometry": {"valid": True, "particle_count": 2},
    }


def _sqp_report(
    case_id: str,
    *,
    full_validation: dict[str, Any] | None = None,
    terminal_contacts: int = 0,
    success: bool = True,
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "case_id": case_id,
        "reference_only": True,
        "campaign_execution_allowed": False,
        "production_backend_registered": False,
        "success": success,
        "terminal_scale_policy": "full_scale_first",
        "full_scale_solver_attempted": True,
        "sqp_worker_executed": True,
        "identity_and_shape": {
            "valid": True,
            "identities_preserved": True,
            "rigid_shapes_preserved": True,
            "expected_particle_count": 2,
            "returned_particle_count": 2,
        },
        "full_validation": _full_validation() if full_validation is None else full_validation,
        "sqp": {
            "success": False,
            "solver_reports": [{"solver_version": "mock"}],
            "final_metrics": {
                "contact_count": 1,
                "wall_contact_count": 0,
                "sum_delta_squared": 1.0e-8,
                "maximum_penetration": 1.0e-4,
            },
        },
        "exact_handoff": {
            "success": terminal_contacts == 0,
            "final_contacts": terminal_contacts,
            "wall_violations": 0,
            "sum_delta_squared": 0.0 if terminal_contacts == 0 else 1.0e-12,
            "maximum_penetration": 0.0 if terminal_contacts == 0 else 1.0e-6,
        },
        "post_exact_sqp": None,
        "final_exact": None,
        "continuation_stages": [],
        "uniform_scale_relaxation_attempts": [],
    }


def test_terminal_metrics_prefer_validated_residual_rotation_escape() -> None:
    report = _sqp_report(EXPECTED_CASES[0], terminal_contacts=2)
    report["residual_rotation_escape"] = {
        "attempted": True,
        "exact_validation": {
            "success": True,
            "final_contacts": 0,
            "wall_violations": 0,
            "sum_delta_squared": 0.0,
            "maximum_penetration": 0.0,
        },
    }

    assert gate_c_reference._terminal_metrics(report) == {
        "contact_count": 0,
        "wall_contact_count": 0,
        "sum_delta_squared": 0.0,
        "maximum_penetration": 0.0,
    }


def test_terminal_metrics_prefer_successful_uniform_scale_relaxation() -> None:
    report = _sqp_report(EXPECTED_CASES[0], terminal_contacts=4)
    report["continuation_stages"] = [
        {
            "cycle": 10,
            "kind": "exact",
            "report": {
                "success": False,
                "final_contacts": 4,
                "wall_violations": 0,
                "sum_delta_squared": 1.0e-8,
                "maximum_penetration": 1.0e-4,
            },
        }
    ]
    report["uniform_scale_relaxation"] = {
        "attempted": True,
        "success": True,
        "uniform_scale": 0.999,
        "independent_validation": {"valid": True},
        "uniform_scale_audit": {"valid": True},
        "final_metrics": {
            "contact_count": 0,
            "wall_contact_count": 0,
            "sum_delta_squared": 0.0,
            "maximum_penetration": 0.0,
        },
    }
    report["uniform_scale_relaxation_attempts"] = [
        {
            "attempt_order": "after_full_scale_solver_exhaustion",
            "accepted": True,
            "evidence": report["uniform_scale_relaxation"],
        }
    ]

    assert gate_c_reference._terminal_metrics(report) == {
        "contact_count": 0,
        "wall_contact_count": 0,
        "sum_delta_squared": 0.0,
        "maximum_penetration": 0.0,
    }


def _write_sqp_directory(
    directory: Path,
    case_id: str,
    *,
    particle_ids: tuple[str, ...] = ("p-001", "p-002"),
    center_offset: float = 0.0,
    artifact_suffix: bytes = b"",
    full_validation: dict[str, Any] | None = None,
    terminal_contacts: int = 0,
    success: bool = True,
    compressed: bool = True,
) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    centers = np.asarray(
        [[1.0 + center_offset, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=float
    )
    orientations = np.repeat(np.eye(3)[None, :, :], 2, axis=0)
    writer = np.savez_compressed if compressed else np.savez
    writer(
        directory / "final_poses.npz",
        particle_ids=np.asarray(particle_ids),
        centers=centers,
        orientations=orientations,
    )
    validation = directory / "validation"
    validation.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(ARTIFACTS.values()):
        (validation / name).write_bytes(
            f"deterministic export {index}\n".encode() + artifact_suffix
        )
    report = _sqp_report(
        case_id,
        full_validation=full_validation,
        terminal_contacts=terminal_contacts,
        success=success,
    )
    (directory / "report.json").write_text(
        json.dumps(report, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def _install_fresh_gate_b(
    monkeypatch: pytest.MonkeyPatch,
    *,
    particle_ids: tuple[str, ...] = ("p-001", "p-002"),
    center_offset: float = 0.0,
    artifact_suffix: bytes = b"",
    full_validation: dict[str, Any] | None = None,
    terminal_contacts: int = 0,
    gate_success: bool = True,
) -> list[tuple[Any, ...]]:
    calls: list[tuple[Any, ...]] = []

    def fake_gate_b(
        config_path: str | Path,
        options_path: str | Path,
        case_id: str,
        output_directory: str | Path,
        *,
        pybullet_python: str | Path,
        qp_python: str | Path,
        pybullet_settings: object,
        sqp_settings: object,
    ) -> dict[str, Any]:
        destination = Path(output_directory)
        calls.append(
            (
                config_path,
                options_path,
                case_id,
                destination,
                pybullet_python,
                qp_python,
                pybullet_settings,
                sqp_settings,
            )
        )
        if not gate_success:
            gate = {"case_id": case_id, "success": False, "sqp_exact": None}
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "gate_report.json").write_text(
                json.dumps(gate, sort_keys=True) + "\n", encoding="utf-8"
            )
            return gate
        sqp = _write_sqp_directory(
            destination / "sqp_exact",
            case_id,
            particle_ids=particle_ids,
            center_offset=center_offset,
            artifact_suffix=artifact_suffix,
            full_validation=full_validation,
            terminal_contacts=terminal_contacts,
            compressed=False,
        )
        gate = {
            "gate": "B",
            "case_id": case_id,
            "campaign_execution_allowed": False,
            "success": True,
            "sqp_exact": sqp,
        }
        (destination / "gate_report.json").write_text(
            json.dumps(gate, sort_keys=True) + "\n", encoding="utf-8"
        )
        return gate

    monkeypatch.setattr(gate_c_reference, "run_gate_b_case", fake_gate_b)
    return calls


def _run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    **fresh_options: Any,
) -> tuple[dict[str, Any], Path, Path, list[tuple[Any, ...]]]:
    case_id = EXPECTED_CASES[0]
    baseline = tmp_path / "baseline" / "sqp_exact"
    _write_sqp_directory(baseline, case_id, compressed=True)
    output = tmp_path / "gate-c"
    calls = _install_fresh_gate_b(monkeypatch, **fresh_options)
    report = run_gate_c_case(
        tmp_path / "campaign.json",
        tmp_path / "options.json",
        case_id,
        baseline,
        output,
        pybullet_python=tmp_path / "envs" / "pybullet" / "bin" / "python",
        qp_python=tmp_path / "envs" / "sqp" / "bin" / "python",
    )
    return report, baseline, output, calls


def test_gate_c_uses_exact_gate_b_whitelist() -> None:
    assert GATE_B_CASES == EXPECTED_CASES
    assert gate_c_reference.GATE_B_CASES is GATE_B_CASES


def test_gate_c_rejects_non_gate_b_case_before_creating_output(tmp_path: Path) -> None:
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="Gate-C runner only accepts"):
        run_gate_c_case(
            tmp_path / "campaign.json",
            tmp_path / "options.json",
            "CA1_A2_G1_R01",
            tmp_path / "baseline",
            output,
            pybullet_python="python-pybullet",
            qp_python="python-sqp",
        )
    assert not output.exists()


def test_gate_c_cli_has_no_campaign_or_resume_option() -> None:
    parser = gate_c_reference._parser()
    option_strings = {
        option for action in parser._actions for option in action.option_strings
    }
    destinations = {action.dest for action in parser._actions}
    assert "--baseline-sqp-dir" in option_strings
    assert "--output" in option_strings
    assert "--campaign" not in option_strings
    assert "--resume" not in option_strings
    assert "campaign" not in destinations
    assert "resume" not in destinations


def test_gate_c_exact_reproduction_uses_semantic_pose_hash_and_file_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report, baseline, output, calls = _run(tmp_path, monkeypatch)

    assert report["success"] is True
    assert report["reason"] == "exactly_reproducible"
    assert report["campaign_execution_allowed"] is False
    assert report["reference_only"] is True
    assert report["comparisons"]["particle_ids"]["match"] is True
    assert report["comparisons"]["semantic_pose_sha256"]["match"] is True
    assert report["comparisons"]["exported_file_sha256"]["match"] is True
    assert report["comparisons"]["terminal_metrics"]["match"] is True
    assert report["comparisons"]["full_validation"]["match"] is True
    assert report["comparisons"]["algorithm_parameters"]["match"] is True
    assert len(report["comparisons"]["exported_file_sha256"]["baseline"]) == 4
    fresh_pose = output / "gate_b_repeat" / "sqp_exact" / "final_poses.npz"
    assert baseline.joinpath("final_poses.npz").read_bytes() != fresh_pose.read_bytes()
    assert len(calls) == 1
    assert calls[0][3] == (output / "gate_b_repeat").resolve()
    assert calls[0][6].max_steps == 7_200
    assert calls[0][7].max_iterations == 60
    assert calls[0][7].handoff_contact_count == 16
    persisted = json.loads((output / "gate_c_report.json").read_text())
    assert persisted == report


@pytest.mark.parametrize(
    ("fresh_options", "reason"),
    [
        ({"particle_ids": ("p-001", "different")}, "particle_ids_mismatch"),
        ({"center_offset": 1.0e-12}, "semantic_pose_mismatch"),
        ({"artifact_suffix": b"changed"}, "exported_file_hash_mismatch"),
        ({"terminal_contacts": 1}, "terminal_metrics_mismatch"),
        (
            {"full_validation": _full_validation(node_count=9)},
            "full_validation_mismatch",
        ),
    ],
)
def test_gate_c_fails_closed_on_exact_reproducibility_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fresh_options: dict[str, Any],
    reason: str,
) -> None:
    report, _, output, calls = _run(tmp_path, monkeypatch, **fresh_options)
    assert len(calls) == 1
    assert report["success"] is False
    assert report["reason"] == reason
    assert report["campaign_execution_allowed"] is False
    assert json.loads((output / "gate_c_report.json").read_text()) == report


@pytest.mark.parametrize("baseline_success", [False, True])
def test_gate_c_rejects_unsuccessful_or_not_fully_valid_baseline_without_repeat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    baseline_success: bool,
) -> None:
    case_id = EXPECTED_CASES[1]
    baseline = tmp_path / "baseline"
    full = _full_validation()
    if baseline_success:
        full["valid"] = False
    _write_sqp_directory(
        baseline,
        case_id,
        success=baseline_success,
        full_validation=full,
    )
    called = False

    def forbidden(*args: object, **kwargs: object) -> dict[str, Any]:
        nonlocal called
        called = True
        raise AssertionError("Gate B must not run for an invalid baseline")

    monkeypatch.setattr(gate_c_reference, "run_gate_b_case", forbidden)
    output = tmp_path / "output"
    report = run_gate_c_case(
        "campaign.json",
        "options.json",
        case_id,
        baseline,
        output,
        pybullet_python="python-pybullet",
        qp_python="python-sqp",
    )
    assert called is False
    assert report["success"] is False
    assert report["reason"] == "baseline_preflight_failed"
    assert (output / "gate_c_report.json").is_file()
    assert not (output / "gate_b_repeat").exists()


def test_gate_c_rejects_nonhistorical_scale_order_without_repeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case_id = EXPECTED_CASES[1]
    baseline = tmp_path / "baseline"
    _write_sqp_directory(baseline, case_id)
    report_path = baseline / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["terminal_scale_policy"] = "prefer_relaxed_0.999"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        gate_c_reference,
        "run_gate_b_case",
        lambda *args, **kwargs: pytest.fail("must not repeat a changed scale order"),
    )

    result = run_gate_c_case(
        "campaign.json",
        "options.json",
        case_id,
        baseline,
        tmp_path / "output",
        pybullet_python="python-pybullet",
        qp_python="python-sqp",
    )

    assert result["success"] is False
    assert result["reason"] == "baseline_preflight_failed"
    assert "historical scale order" in result["error"]


def test_gate_c_fails_closed_when_baseline_artifact_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case_id = EXPECTED_CASES[2]
    baseline = tmp_path / "baseline"
    _write_sqp_directory(baseline, case_id)
    (baseline / "validation" / "Input_caras.txt").unlink()
    monkeypatch.setattr(
        gate_c_reference,
        "run_gate_b_case",
        lambda *args, **kwargs: pytest.fail("must not repeat an incomplete baseline"),
    )
    report = run_gate_c_case(
        "campaign.json",
        "options.json",
        case_id,
        baseline,
        tmp_path / "output",
        pybullet_python="python-pybullet",
        qp_python="python-sqp",
    )
    assert report["success"] is False
    assert report["reason"] == "baseline_preflight_failed"
    assert "missing exported artifact" in report["error"]


def test_gate_c_fails_closed_when_fresh_gate_b_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report, _, output, calls = _run(
        tmp_path, monkeypatch, gate_success=False
    )
    assert len(calls) == 1
    assert report["success"] is False
    assert report["reason"] == "gate_b_repetition_failed"
    assert report["repeated_gate_b_success"] is False
    assert json.loads((output / "gate_c_report.json").read_text()) == report


def test_gate_c_requires_a_fresh_repetition_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case_id = EXPECTED_CASES[3]
    baseline = tmp_path / "baseline"
    _write_sqp_directory(baseline, case_id)
    output = tmp_path / "output"
    (output / "gate_b_repeat").mkdir(parents=True)
    monkeypatch.setattr(
        gate_c_reference,
        "run_gate_b_case",
        lambda *args, **kwargs: pytest.fail("must not reuse an existing repetition"),
    )
    with pytest.raises(FileExistsError, match="fresh Gate-C repetition"):
        run_gate_c_case(
            "campaign.json",
            "options.json",
            case_id,
            baseline,
            output,
            pybullet_python="python-pybullet",
            qp_python="python-sqp",
        )
