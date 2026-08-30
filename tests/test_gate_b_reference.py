from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest

from external_postprocess.packing import gate_b_reference
from external_postprocess.packing.gate_b_reference import (
    GATE_B_CASES,
    run_gate_b_case,
)


EXPECTED_GATE_B_CASES = (
    "CA2_A2_G1_R01",
    "CA2_A2_G4_R01",
    "CA3_A2_G1_R01",
    "CA3_A2_G4_R01",
    "CA4_A2_G1_R01",
    "CA4_A2_G4_R01",
)


def _campaign_case_ids() -> set[str]:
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


def test_gate_b_whitelist_is_exactly_the_six_declared_cases() -> None:
    assert GATE_B_CASES == EXPECTED_GATE_B_CASES
    assert len(GATE_B_CASES) == len(set(GATE_B_CASES)) == 6


def test_gate_b_runner_rejects_every_other_campaign_case(tmp_path: Path) -> None:
    all_cases = _campaign_case_ids()
    assert len(all_cases) == 72
    rejected = all_cases - set(EXPECTED_GATE_B_CASES)
    assert len(rejected) == 66

    output = tmp_path / "must-not-be-created"
    for case_id in sorted(rejected):
        with pytest.raises(ValueError, match="Gate-B runner only accepts"):
            run_gate_b_case(
                tmp_path / "campaign.json",
                tmp_path / "options.json",
                case_id,
                output,
                pybullet_python="python-pybullet",
                qp_python="python-sqp",
            )
    assert not output.exists()


@pytest.mark.parametrize("case_id", ["", "CA2_A2_G1_R01 ", "not-a-case"])
def test_gate_b_runner_rejects_malformed_case_ids(
    tmp_path: Path, case_id: str
) -> None:
    with pytest.raises(ValueError, match="Gate-B runner only accepts"):
        run_gate_b_case(
            tmp_path / "campaign.json",
            tmp_path / "options.json",
            case_id,
            tmp_path / "output",
            pybullet_python="python-pybullet",
            qp_python="python-sqp",
        )


def test_gate_b_cli_exposes_no_campaign_or_resume_option() -> None:
    parser = gate_b_reference._parser()
    option_strings = {
        option
        for action in parser._actions
        for option in action.option_strings
    }
    destinations = {action.dest for action in parser._actions}

    assert "--campaign" not in option_strings
    assert "--resume" not in option_strings
    assert "campaign" not in destinations
    assert "resume" not in destinations

    valid = [
        "--case",
        EXPECTED_GATE_B_CASES[0],
        "--output",
        "gate-b-output",
    ]
    for forbidden in ("--campaign", "--resume"):
        with pytest.raises(SystemExit) as raised:
            parser.parse_args([*valid, forbidden])
        assert raised.value.code == 2


def test_gate_b_cli_runs_pybullet_then_sqp_with_isolated_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    case_id = "CA3_A2_G4_R01"
    config = tmp_path / "campaign.json"
    options = tmp_path / "research-options.json"
    output = tmp_path / "gate-b" / case_id
    pybullet_python = tmp_path / "envs" / "pybullet" / "bin" / "python"
    qp_python = tmp_path / "envs" / "sqp" / "bin" / "python"
    calls: list[tuple[object, ...]] = []

    def fake_pybullet(
        config_path: str | Path,
        options_path: str | Path,
        output_directory: str | Path,
        settings: object,
        *,
        worker_python: str | Path,
        case_id: str,
    ) -> dict[str, object]:
        destination = Path(output_directory)
        calls.append(
            (
                "pybullet",
                config_path,
                options_path,
                destination,
                worker_python,
                case_id,
                settings,
            )
        )
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "final_poses.npz").write_bytes(b"simulated poses")
        return {"case_id": case_id, "success": False, "stage": "pybullet"}

    def fake_sqp(
        config_path: str | Path,
        selected_case: str,
        pose_path: str | Path,
        output_directory: str | Path,
        *,
        worker_python: str | Path,
        settings: object,
    ) -> dict[str, object]:
        source = Path(pose_path)
        calls.append(
            (
                "sqp",
                config_path,
                selected_case,
                source,
                Path(output_directory),
                worker_python,
                settings,
            )
        )
        assert source.read_bytes() == b"simulated poses"
        return {"case_id": selected_case, "success": True, "stage": "sqp_exact"}

    monkeypatch.setattr(gate_b_reference, "run_reference", fake_pybullet)
    monkeypatch.setattr(gate_b_reference, "run_sqp_case_reference", fake_sqp)
    monkeypatch.setattr(gate_b_reference, "_utc_now", lambda: "2030-01-02T03:04:05Z")
    elapsed = iter((100.0, 102.5))
    monkeypatch.setattr(gate_b_reference, "perf_counter", lambda: next(elapsed))

    exit_code = gate_b_reference.main(
        [
            "--case",
            case_id,
            "--config",
            str(config),
            "--options",
            str(options),
            "--output",
            str(output),
            "--pybullet-python",
            str(pybullet_python),
            "--qp-python",
            str(qp_python),
            "--max-pybullet-steps",
            "321",
            "--max-sqp-iterations",
            "7",
        ]
    )

    resolved_output = output.resolve()
    assert exit_code == 0
    assert [call[0] for call in calls] == ["pybullet", "sqp"]
    assert calls[0][1:6] == (
        str(config),
        str(options),
        resolved_output / "pybullet",
        str(pybullet_python),
        case_id,
    )
    assert calls[0][6].max_steps == 321
    assert calls[1][1:6] == (
        str(config),
        case_id,
        resolved_output / "pybullet" / "final_poses.npz",
        resolved_output / "sqp_exact",
        str(qp_python),
    )
    assert calls[1][6].max_iterations == 7
    assert calls[1][6].handoff_contact_count == 16

    report_path = resolved_output / "gate_report.json"
    persisted = json.loads(report_path.read_text(encoding="utf-8"))
    printed = json.loads(capsys.readouterr().out)
    assert persisted == printed
    assert persisted["case_id"] == case_id
    assert persisted["gate"] == "B"
    assert persisted["reference_only"] is True
    assert persisted["campaign_execution_allowed"] is False
    assert persisted["success"] is True
    assert persisted["pybullet"]["case_id"] == case_id
    assert persisted["sqp_exact"]["case_id"] == case_id
    assert persisted["timestamp"] == "2030-01-02T03:04:05Z"
    assert persisted["total_seconds"] == pytest.approx(2.5)
