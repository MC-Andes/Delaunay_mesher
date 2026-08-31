from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from external_postprocess.campaign import expand_campaign
from external_postprocess.config import load_config
from external_postprocess.irregular_campaign import (
    AUTHORIZATION_RELATIVE,
    CANARY_ROOT_RELATIVE,
    EXPECTED_GATE_A_RUNS,
    LAUNCHER_RELATIVE,
    OFFICIAL_CAMPAIGN_RELATIVE,
    PRODUCTION_CONFIG_RELATIVE,
)
import external_postprocess.irregular_gate_e_authorization as authorization_module
from external_postprocess.irregular_gate_e_authorization import (
    IrregularGateEAuthorizationError,
    issue_irregular_gate_e_authorization,
    validate_irregular_gate_e_authorization,
)


ROOT = Path(__file__).resolve().parents[1]
_DELETE = object()


def _relaxed_scale_evidence() -> dict[str, object]:
    return {
        "attempted": True,
        "success": True,
        "uniform_scale": 0.999,
        "final_metrics": {
            "contact_count": 0,
            "wall_contact_count": 0,
            "sum_delta_squared": 0.0,
            "maximum_penetration": 0.0,
        },
        "independent_validation": {"valid": True},
        "uniform_scale_audit": {"valid": True},
    }


def _failed_relaxed_scale_evidence() -> dict[str, object]:
    return {
        "attempted": True,
        "success": False,
        "uniform_scale": 0.999,
        "final_metrics": {
            "contact_count": 1,
            "wall_contact_count": 0,
            "sum_delta_squared": 1.0,
            "maximum_penetration": 1.0,
        },
        "independent_validation": {"valid": False},
        "uniform_scale_audit": {"valid": True},
    }


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fake_probe() -> dict[str, object]:
    return {
        "valid": True,
        "controller": {
            "python": "3.12.3",
            "executable": "/test/controller",
            "numpy": "2.0.2",
        },
        "pybullet": {
            "worker_python": "3.11.16",
            "worker_executable": "/test/pybullet",
            "pybullet_distribution": "3.2.7",
            "pybullet_api_version": 202010061,
        },
        "sqp": {
            "worker_python": "3.12.3",
            "worker_executable": "/test/sqp",
            "numpy": "2.5.2",
            "osqp_distribution": "1.1.0",
            "osqp_module_version": "1.1.0",
        },
        "fingerprint_sha256": "a" * 64,
    }


def _fixture_repository(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    early_relaxed: bool = False,
    late_relaxed: bool = False,
) -> dict[str, Path]:
    assert not (early_relaxed and late_relaxed)
    repository = tmp_path / "repository"
    config_path = repository.joinpath(*PRODUCTION_CONFIG_RELATIVE.parts)
    config_path.parent.mkdir(parents=True)
    shutil.copyfile(
        ROOT.joinpath(*PRODUCTION_CONFIG_RELATIVE.parts), config_path
    )
    monkeypatch.setattr(
        authorization_module, "PRODUCTION_CONFIG_SHA256", _sha256(config_path)
    )
    launcher = repository.joinpath(*LAUNCHER_RELATIVE.parts)
    launcher.parent.mkdir(parents=True)
    launcher.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    config = load_config(config_path)
    cases = {case.case_id: case for case in expand_campaign(config)}
    probe = _fake_probe()

    for run_id in EXPECTED_GATE_A_RUNS:
        case_id = run_id.rsplit("_run", 1)[0]
        case = cases[case_id]
        run_root = repository.joinpath(*CANARY_ROOT_RELATIVE.parts) / run_id
        case_root = run_root / "cases" / case_id
        audit = case_root / "audit"
        final_scale = 0.999 if early_relaxed or late_relaxed else 1.0
        row = {
            "case_id": case_id,
            "status": "ok",
            "seed": str(case.seed),
            "particle_count": "10",
            "requested_aggregate_fraction": str(
                config.coarse_aggregate[case.coarse_aggregate_code]
            ),
            "realized_aggregate_fraction": str(
                config.coarse_aggregate[case.coarse_aggregate_code]
            ),
            "placement_backend": "pybullet_sqp_exact",
            "final_uniform_scale": str(final_scale),
            "contact_count": "0",
            "wall_contact_count": "0",
            "sum_delta_squared": "0.0",
            "maximum_penetration": "0.0",
            "error": "",
        }
        run_root.mkdir(parents=True)
        with (run_root / "campaign_summary.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=tuple(row))
            writer.writeheader()
            writer.writerow(row)
        validation = {
            "valid": True,
            "geometry": {
                "valid": True,
                "minimum_particle_face_count": 5,
                "maximum_particle_face_count": 10,
                "minimum_shape_irregularity": 0.2,
                "minimum_parallel_separation_degrees": 5.0,
                "minimum_radial_separation_ratio": 0.003,
            },
        }
        relaxation = (
            _relaxed_scale_evidence()
            if early_relaxed or late_relaxed
            else None
        )
        placement = {
            "algorithm_version": "pybullet_sqp_exact/2",
            "backend": "pybullet_sqp_exact",
            "final_uniform_scale": final_scale,
            "full_scale_solver_attempted": not early_relaxed,
            "full_scale_solver_succeeded": not early_relaxed and not late_relaxed,
            "sqp_worker_executed": not early_relaxed,
            "terminal_scale_policy": "prefer_relaxed_0.999",
            "uniform_scale_relaxation": relaxation,
            "contact_count": 0,
            "wall_contact_count": 0,
            "sum_delta_squared": 0.0,
            "maximum_penetration": 0.0,
            "independent_validation": {"valid": True},
            "sqp_exact": {
                "sqp": (
                    None
                    if early_relaxed
                    else {"solver_reports": [{"solver_version": "1.1.0"}]}
                ),
                "exact_handoff": None,
                "post_exact_sqp": None,
                "final_exact": None,
                "continuation_stages": [],
                "uniform_scale_relaxation": relaxation,
                "uniform_scale_relaxation_attempts": (
                    [
                        {
                            "attempt_order": "before_full_scale_sqp",
                            "accepted": True,
                            "evidence": relaxation,
                        }
                    ]
                    if early_relaxed
                    else (
                        [
                            {
                                "attempt_order": "before_full_scale_sqp",
                                "accepted": False,
                                "evidence": _failed_relaxed_scale_evidence(),
                            },
                            {
                                "attempt_order": "after_full_scale_solver_exhaustion",
                                "accepted": True,
                                "evidence": relaxation,
                            },
                        ]
                        if late_relaxed
                        else [
                        {
                            "attempt_order": "before_full_scale_sqp",
                            "accepted": False,
                            "evidence": _failed_relaxed_scale_evidence(),
                        }
                        ]
                    )
                ),
                "final_uniform_scale": final_scale,
                "full_scale_solver_attempted": not early_relaxed,
                "full_scale_solver_succeeded": (
                    not early_relaxed and not late_relaxed
                ),
                "sqp_worker_executed": not early_relaxed,
                "terminal_scale_policy": "prefer_relaxed_0.999",
            },
            "versions": {
                "osqp": [] if early_relaxed else ["1.1.0"],
                "controller_python": probe["controller"]["python"],
                "controller_executable": probe["controller"]["executable"],
                "numpy": probe["controller"]["numpy"],
                "pybullet_distribution": probe["pybullet"][
                    "pybullet_distribution"
                ],
                "pybullet_api_version": probe["pybullet"][
                    "pybullet_api_version"
                ],
                "sqp_worker_python": (
                    None if early_relaxed else probe["sqp"]["worker_python"]
                ),
                "sqp_worker_executable": (
                    None if early_relaxed else probe["sqp"]["worker_executable"]
                ),
                "sqp_numpy": None if early_relaxed else probe["sqp"]["numpy"],
            },
        }
        resolved = json.loads(json.dumps(config.to_dict()))
        resolved["case"] = {
            "case_id": case.case_id,
            "scenario_id": case.scenario_id,
            "coarse_aggregate_code": case.coarse_aggregate_code,
            "elongated_code": case.elongated_code,
            "gradation_code": case.gradation_code,
            "replicate": case.replicate,
            "seed": case.seed,
        }
        resolved["sample_report"] = {}
        _write_json(audit / "validation_report.json", validation)
        _write_json(audit / "placement_report.json", placement)
        _write_json(audit / "topology_report.json", {"valid": True})
        _write_json(audit / "roundtrip_report.json", {"valid": True})
        _write_json(audit / "resolved_config.json", resolved)
        (case_root / "Input_nodos.txt").write_text("test\n", encoding="utf-8")
        files = {
            path.relative_to(case_root).as_posix(): _sha256(path)
            for path in sorted(case_root.rglob("*"))
            if path.is_file()
        }
        _write_json(
            audit / "completion_record.json",
            {
                "case_id": case_id,
                "backend": "pybullet_sqp_exact",
                "row": row,
                "files": files,
            },
        )

    source_bundle = {
        "format_version": 1,
        "config_sha256": _sha256(config_path),
        "bundle_sha256": "b" * 64,
    }
    monkeypatch.setattr(
        authorization_module,
        "probe_production_worker_environments",
        lambda *args, **kwargs: probe,
    )
    monkeypatch.setattr(
        authorization_module,
        "production_source_bundle",
        lambda *args, **kwargs: source_bundle,
    )
    return {
        "repository": repository,
        "config": config_path,
        "authorization": repository.joinpath(*AUTHORIZATION_RELATIVE.parts),
        "campaign": repository.joinpath(*OFFICIAL_CAMPAIGN_RELATIVE.parts),
    }


def _mutate_first_placement(
    paths: dict[str, Path], path: tuple[str, ...], value: object
) -> None:
    run_id = EXPECTED_GATE_A_RUNS[0]
    case_id = run_id.rsplit("_run", 1)[0]
    audit = (
        paths["repository"].joinpath(*CANARY_ROOT_RELATIVE.parts)
        / run_id
        / "cases"
        / case_id
        / "audit"
    )
    placement_path = audit / "placement_report.json"
    placement = json.loads(placement_path.read_text(encoding="utf-8"))
    target = placement
    for key in path[:-1]:
        target = target[key]
    if value is _DELETE:
        target.pop(path[-1], None)
    else:
        target[path[-1]] = value
    if path[:2] == ("sqp_exact", "uniform_scale_relaxation"):
        placement["uniform_scale_relaxation"] = placement["sqp_exact"].get(
            "uniform_scale_relaxation"
        )
    _write_json(placement_path, placement)
    completion_path = audit / "completion_record.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    completion["files"]["audit/placement_report.json"] = _sha256(placement_path)
    _write_json(completion_path, completion)


def test_irregular_authorization_is_atomic_profile_specific_and_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _fixture_repository(tmp_path, monkeypatch)

    issued = issue_irregular_gate_e_authorization(
        repository_root=paths["repository"]
    )

    assert issued["campaign_execution_allowed"] is True
    assert issued["authorization_kind"] == "irregular_production_campaign"
    assert issued["protected_case_ids"] == []
    assert issued["evidence"]["gate_a_canaries"]["passed_runs"] == 2
    assert paths["authorization"].is_file()
    before = paths["authorization"].read_bytes()
    validated = validate_irregular_gate_e_authorization(
        repository_root=paths["repository"],
        production_config=paths["config"],
        campaign_outdir=paths["campaign"],
        authorization_path=paths["authorization"],
        backend="pybullet_sqp_exact",
    )
    assert validated["authorization_profile"] == "irregular"
    assert paths["authorization"].read_bytes() == before
    assert not tuple(paths["authorization"].parent.glob(".*.tmp"))


def test_irregular_authorization_rejects_changed_canary_after_issue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _fixture_repository(tmp_path, monkeypatch)
    issue_irregular_gate_e_authorization(repository_root=paths["repository"])
    validation = (
        paths["repository"].joinpath(*CANARY_ROOT_RELATIVE.parts)
        / EXPECTED_GATE_A_RUNS[0]
        / "cases/CA2_A2_G1_R01/audit/validation_report.json"
    )
    payload = json.loads(validation.read_text(encoding="utf-8"))
    payload["geometry"]["minimum_shape_irregularity"] = 0.01
    _write_json(validation, payload)

    with pytest.raises(
        IrregularGateEAuthorizationError,
        match="completion artifact changed|irregularity",
    ):
        validate_irregular_gate_e_authorization(
            repository_root=paths["repository"],
            production_config=paths["config"],
            campaign_outdir=paths["campaign"],
            authorization_path=paths["authorization"],
            backend="pybullet_sqp_exact",
        )


@pytest.mark.parametrize(
    "field,value",
    (
        ("contact_count", "1"),
        ("final_uniform_scale", "0.5"),
        ("sum_delta_squared", "nan"),
    ),
)
def test_irregular_authorization_rejects_terminal_metric_or_scale(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: str,
) -> None:
    paths = _fixture_repository(tmp_path, monkeypatch)
    summary = (
        paths["repository"].joinpath(*CANARY_ROOT_RELATIVE.parts)
        / EXPECTED_GATE_A_RUNS[0]
        / "campaign_summary.csv"
    )
    with summary.open("r", encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    row[field] = value
    with summary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(row))
        writer.writeheader()
        writer.writerow(row)

    with pytest.raises(IrregularGateEAuthorizationError):
        issue_irregular_gate_e_authorization(repository_root=paths["repository"])


def test_irregular_authorization_accepts_early_relaxed_route_without_forging_sqp_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _fixture_repository(tmp_path, monkeypatch, early_relaxed=True)

    issued = issue_irregular_gate_e_authorization(
        repository_root=paths["repository"]
    )

    evidence = issued["evidence"]["gate_a_canaries"]
    assert evidence["worker_probe"]["sqp"]["worker_executable"] == "/test/sqp"
    assert [run["final_uniform_scale"] for run in evidence["runs"]] == [
        0.999,
        0.999,
    ]
    for run_id in EXPECTED_GATE_A_RUNS:
        case_id = run_id.rsplit("_run", 1)[0]
        placement = json.loads(
            (
                paths["repository"].joinpath(*CANARY_ROOT_RELATIVE.parts)
                / run_id
                / "cases"
                / case_id
                / "audit/placement_report.json"
            ).read_text(encoding="utf-8")
        )
        assert placement["sqp_exact"]["full_scale_solver_attempted"] is False
        assert placement["sqp_exact"]["sqp"] is None
        assert placement["versions"]["sqp_worker_python"] is None
        assert placement["versions"]["sqp_worker_executable"] is None
        assert placement["versions"]["sqp_numpy"] is None


def test_irregular_authorization_accepts_late_relaxed_fallback_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _fixture_repository(tmp_path, monkeypatch, late_relaxed=True)

    issued = issue_irregular_gate_e_authorization(
        repository_root=paths["repository"]
    )

    assert [
        run["final_uniform_scale"]
        for run in issued["evidence"]["gate_a_canaries"]["runs"]
    ] == [0.999, 0.999]


@pytest.mark.parametrize("late_relaxed", (False, True))
@pytest.mark.parametrize(
    "attempts",
    (
        _DELETE,
        [],
        [
            {
                "attempt_order": "before_full_scale_sqp",
                "accepted": True,
                "evidence": _relaxed_scale_evidence(),
            }
        ],
    ),
)
def test_irregular_authorization_rejects_incomplete_full_scale_attempt_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    late_relaxed: bool,
    attempts: object,
) -> None:
    paths = _fixture_repository(
        tmp_path, monkeypatch, late_relaxed=late_relaxed
    )
    _mutate_first_placement(
        paths,
        ("sqp_exact", "uniform_scale_relaxation_attempts"),
        attempts,
    )

    with pytest.raises(IrregularGateEAuthorizationError):
        issue_irregular_gate_e_authorization(
            repository_root=paths["repository"]
        )


@pytest.mark.parametrize(
    ("path", "value"),
    (
        pytest.param(("algorithm_version",), _DELETE, id="algorithm-version-missing"),
        pytest.param(
            ("algorithm_version",),
            "pybullet_sqp_exact/1",
            id="algorithm-version-old",
        ),
        pytest.param(
            ("full_scale_solver_attempted",),
            _DELETE,
            id="top-level-attempt-flag-missing",
        ),
        pytest.param(
            ("full_scale_solver_attempted",),
            True,
            id="top-level-attempt-flag-forged",
        ),
        pytest.param(
            ("sqp_exact", "full_scale_solver_attempted"),
            _DELETE,
            id="attempt-flag-missing",
        ),
        pytest.param(
            ("sqp_exact", "full_scale_solver_attempted"),
            True,
            id="attempt-flag-forged",
        ),
        pytest.param(
            ("sqp_worker_executed",),
            True,
            id="top-level-worker-executed-forged",
        ),
        pytest.param(
            ("sqp_exact", "sqp_worker_executed"),
            True,
            id="worker-executed-forged",
        ),
        pytest.param(
            ("terminal_scale_policy",),
            _DELETE,
            id="top-level-policy-missing",
        ),
        pytest.param(
            ("terminal_scale_policy",),
            "full_scale_first",
            id="top-level-policy-wrong",
        ),
        pytest.param(
            ("sqp_exact", "terminal_scale_policy"),
            _DELETE,
            id="policy-missing",
        ),
        pytest.param(
            ("sqp_exact", "terminal_scale_policy"),
            "full_scale_first",
            id="policy-wrong",
        ),
        pytest.param(("sqp_exact", "sqp"), _DELETE, id="sqp-report-missing"),
        pytest.param(("sqp_exact", "sqp"), {}, id="sqp-report-forged"),
        pytest.param(
            ("sqp_exact", "final_uniform_scale"), 1.0, id="finish-scale-wrong"
        ),
        pytest.param(
            ("sqp_exact", "uniform_scale_relaxation"),
            _DELETE,
            id="relaxation-missing",
        ),
        pytest.param(
            ("sqp_exact", "uniform_scale_relaxation", "success"),
            False,
            id="relaxation-failed",
        ),
        pytest.param(
            ("sqp_exact", "uniform_scale_relaxation", "attempted"),
            _DELETE,
            id="relaxation-attempted-missing",
        ),
        pytest.param(
            ("sqp_exact", "uniform_scale_relaxation", "attempted"),
            False,
            id="relaxation-attempted-false",
        ),
        pytest.param(
            ("sqp_exact", "uniform_scale_relaxation", "uniform_scale"),
            1.0,
            id="relaxation-scale-wrong",
        ),
        pytest.param(
            (
                "sqp_exact",
                "uniform_scale_relaxation",
                "independent_validation",
            ),
            _DELETE,
            id="relaxation-sat-missing",
        ),
        pytest.param(
            (
                "sqp_exact",
                "uniform_scale_relaxation",
                "independent_validation",
                "valid",
            ),
            False,
            id="relaxation-sat-failed",
        ),
        pytest.param(
            (
                "sqp_exact",
                "uniform_scale_relaxation",
                "uniform_scale_audit",
            ),
            _DELETE,
            id="scale-audit-missing",
        ),
        pytest.param(
            (
                "sqp_exact",
                "uniform_scale_relaxation",
                "uniform_scale_audit",
                "valid",
            ),
            False,
            id="scale-audit-failed",
        ),
        pytest.param(
            (
                "sqp_exact",
                "uniform_scale_relaxation",
                "final_metrics",
                "contact_count",
            ),
            _DELETE,
            id="contact-count-missing",
        ),
        pytest.param(
            (
                "sqp_exact",
                "uniform_scale_relaxation",
                "final_metrics",
                "contact_count",
            ),
            1,
            id="contact-count-nonzero",
        ),
        pytest.param(
            (
                "sqp_exact",
                "uniform_scale_relaxation",
                "final_metrics",
                "wall_contact_count",
            ),
            _DELETE,
            id="wall-contact-count-missing",
        ),
        pytest.param(
            (
                "sqp_exact",
                "uniform_scale_relaxation",
                "final_metrics",
                "wall_contact_count",
            ),
            1,
            id="wall-contact-count-nonzero",
        ),
        pytest.param(
            (
                "sqp_exact",
                "uniform_scale_relaxation",
                "final_metrics",
                "sum_delta_squared",
            ),
            _DELETE,
            id="sum-delta-squared-missing",
        ),
        pytest.param(
            (
                "sqp_exact",
                "uniform_scale_relaxation",
                "final_metrics",
                "sum_delta_squared",
            ),
            1.0,
            id="sum-delta-squared-nonzero",
        ),
        pytest.param(
            (
                "sqp_exact",
                "uniform_scale_relaxation",
                "final_metrics",
                "maximum_penetration",
            ),
            _DELETE,
            id="maximum-penetration-missing",
        ),
        pytest.param(
            (
                "sqp_exact",
                "uniform_scale_relaxation",
                "final_metrics",
                "maximum_penetration",
            ),
            1.0,
            id="maximum-penetration-nonzero",
        ),
        pytest.param(
            ("sqp_exact", "uniform_scale_relaxation_attempts"),
            _DELETE,
            id="relaxation-attempts-missing",
        ),
        pytest.param(
            ("sqp_exact", "uniform_scale_relaxation_attempts"),
            [],
            id="relaxation-attempts-empty",
        ),
        pytest.param(
            ("sqp_exact", "uniform_scale_relaxation_attempts"),
            [
                {
                    "attempt_order": "after_full_scale_solver_exhaustion",
                    "accepted": True,
                    "evidence": _relaxed_scale_evidence(),
                }
            ],
            id="relaxation-attempt-order-wrong",
        ),
        pytest.param(
            ("sqp_exact", "uniform_scale_relaxation_attempts"),
            [
                {
                    "attempt_order": "before_full_scale_sqp",
                    "accepted": False,
                    "evidence": _relaxed_scale_evidence(),
                }
            ],
            id="relaxation-attempt-rejected",
        ),
        pytest.param(
            ("sqp_exact", "uniform_scale_relaxation_attempts"),
            [
                {
                    "attempt_order": "before_full_scale_sqp",
                    "accepted": True,
                    "evidence": None,
                }
            ],
            id="relaxation-attempt-evidence-missing",
        ),
        pytest.param(
            ("independent_validation",), _DELETE, id="terminal-sat-missing"
        ),
        pytest.param(
            ("independent_validation", "valid"),
            False,
            id="terminal-sat-failed",
        ),
        pytest.param(
            ("versions", "sqp_worker_python"),
            _DELETE,
            id="sqp-python-version-missing",
        ),
        pytest.param(
            ("versions", "sqp_worker_python"),
            "3.12.3",
            id="sqp-python-version-forged",
        ),
        pytest.param(
            ("versions", "sqp_worker_executable"),
            _DELETE,
            id="sqp-executable-version-missing",
        ),
        pytest.param(
            ("versions", "sqp_worker_executable"),
            "/test/sqp",
            id="sqp-executable-forged",
        ),
        pytest.param(
            ("versions", "sqp_numpy"), _DELETE, id="sqp-numpy-version-missing"
        ),
        pytest.param(
            ("versions", "sqp_numpy"), "2.5.2", id="sqp-numpy-forged"
        ),
        pytest.param(
            ("versions", "osqp"), ["1.1.0"], id="osqp-version-forged"
        ),
    ),
)
def test_irregular_authorization_rejects_invalid_early_relaxed_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: tuple[str, ...],
    value: object,
) -> None:
    paths = _fixture_repository(tmp_path, monkeypatch, early_relaxed=True)
    _mutate_first_placement(paths, path, value)

    with pytest.raises(IrregularGateEAuthorizationError):
        issue_irregular_gate_e_authorization(repository_root=paths["repository"])


def test_irregular_launcher_fails_before_creating_state_without_authorization(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    launcher = repository.joinpath(*LAUNCHER_RELATIVE.parts)
    launcher.parent.mkdir(parents=True)
    shutil.copy2(ROOT.joinpath(*LAUNCHER_RELATIVE.parts), launcher)
    completed = subprocess.run(
        [str(launcher), "start"],
        text=True,
        capture_output=True,
        check=False,
        env={**os.environ, "CAMPAIGN_PYTHON": sys.executable},
    )

    assert completed.returncode == 2
    assert "Puerta E irregular cerrada" in completed.stderr
    assert not (repository / ".campaign_runtime_irregular_3d").exists()
    assert not repository.joinpath(*OFFICIAL_CAMPAIGN_RELATIVE.parts).exists()
