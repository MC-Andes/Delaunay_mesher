from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from external_postprocess.packing import gate_e_summary
from external_postprocess.packing_benchmark import (
    production_source_bundle,
    validation_export_bundle,
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _zero_metrics() -> dict[str, int | float]:
    return {
        "contact_count": 0,
        "wall_contact_count": 0,
        "sum_delta_squared": 0.0,
        "maximum_penetration": 0.0,
    }


def _independent_validation() -> dict[str, Any]:
    return {
        "valid": True,
        "particle_count": 10,
        "overlap_count": 0,
        "overlap_pairs": [],
        "outside_count": 0,
        "outside_indices": [],
        "non_finite_indices": [],
        "invalid_orientation_indices": [],
        "inconsistent_measure_indices": [],
        "independent_sat_rebuild": True,
        "independent_sat_cache_rebuilt_from_raw": True,
        "independent_pair_enumeration": "all_combinations",
    }


def _configuration(repository: Path) -> dict[str, Any]:
    return {
        "dimension": 3,
        "placement": {
            "backend": "pybullet_sqp_exact",
            "max_attempts_per_particle": 2000,
            "max_restarts": 2,
            "clearance": 0.0,
            "tolerance": 1.0e-9,
            "relaxation_steps": 5000,
            "pybullet_sqp_exact": {
                "blue_noise": {},
                "pybullet": {},
                "sqp": {},
                "workers": {
                    "pybullet_python": str(
                        repository / ".test-envs/pybullet/bin/python"
                    ),
                    "sqp_python": str(repository / ".test-envs/sqp/bin/python"),
                },
            },
        },
    }


def _backend_report(
    scale: float,
    *,
    config: dict[str, Any],
    repository: Path,
) -> dict[str, Any]:
    relaxed = scale == 0.999
    preservation = {
        "valid": True,
        "expected_particle_count": 10,
        "returned_particle_count": 10,
        "identities_preserved": True,
        "rigid_shapes_preserved": not relaxed,
        "similar_shapes_preserved": True,
        "uniform_scale": scale,
    }
    relaxation = None
    if relaxed:
        relaxation = {
            "attempted": True,
            "success": True,
            "uniform_scale": 0.999,
            "final_metrics": _zero_metrics(),
            "independent_validation": _independent_validation(),
            "uniform_scale_audit": {
                "valid": True,
                "audit_type": "relaxed_uniform_scale",
                "expected_scale": 0.999,
                "particle_count": 10,
                "valid_particles": 10,
                "invalid_indices": [],
                "identity_pose_facets_and_uniform_scale_valid": True,
            },
        }
    return {
        "success": True,
        "format_version": 1,
        "algorithm_version": gate_e_summary.BACKEND_ALGORITHM_VERSION,
        "backend": "pybullet_sqp_exact",
        "production_backend_registered": True,
        "particle_count": 10,
        "requested_count": 10,
        "placed_count": 10,
        "backend_settings": gate_e_summary._expected_backend_settings(config),
        "paths": {
            **config["placement"]["pybullet_sqp_exact"]["workers"],
            "pybullet_worker_script": str(
                (
                    repository
                    / "external_postprocess/packing/pybullet_reference_worker.py"
                ).resolve()
            ),
            "sqp_worker_script": str(
                (
                    repository
                    / "external_postprocess/packing/optimization_finish_worker.py"
                ).resolve()
            ),
        },
        "pipeline": {"independent_pair_enumeration": "all_combinations"},
        "contact_count": 0,
        "wall_contact_count": 0,
        "sum_delta_squared": 0.0,
        "maximum_penetration": 0.0,
        "metrics": _zero_metrics(),
        "final_uniform_scale": scale,
        "terminal_scale_policy": "full_scale_first",
        "full_scale_solver_attempted": True,
        "sqp_worker_executed": True,
        "full_scale_solver_succeeded": not relaxed,
        "uniform_scale_relaxation": relaxation,
        "identity_and_shape": preservation,
        "independent_validation": _independent_validation(),
        "sqp_exact": {
            "terminal_scale_policy": "full_scale_first",
            "full_scale_solver_attempted": True,
            "sqp_worker_executed": True,
            "full_scale_solver_succeeded": not relaxed,
            "final_uniform_scale": scale,
            "uniform_scale_relaxation": relaxation,
            "uniform_scale_relaxation_attempts": (
                []
                if not relaxed
                else [
                    {
                        "attempt_order": "after_full_scale_solver_exhaustion",
                        "accepted": True,
                        "evidence": relaxation,
                    }
                ]
            ),
            "sqp": {"solver_reports": [{"solver_version": "1.0.4"}]},
        },
        "versions": {
            "controller_python": "3.13.7",
            "controller_executable": "/controller/venv/bin/python",
            "numpy": "2.0.2",
            "pybullet_distribution": "3.2.7",
            "pybullet_api_version": 202010061,
            "osqp": ["1.0.4"],
            "sqp_worker_python": "3.12.3",
            "sqp_worker_executable": config["placement"][
                "pybullet_sqp_exact"
            ]["workers"]["sqp_python"],
            "sqp_numpy": "2.0.2",
        },
        "pybullet": {
            "environment": {
                "connection_mode": "DIRECT",
                "controller_executable": "/controller/venv/bin/python",
                "worker_executable": config["placement"]["pybullet_sqp_exact"][
                    "workers"
                ]["pybullet_python"],
                "worker_python": "3.11.16",
                "pybullet_distribution": "3.2.7",
                "pybullet_api_version": 202010061,
            }
        },
    }


def _report(
    *,
    config_path: Path,
    run_root: Path,
    run_id: str,
    config: dict[str, Any],
    scale: float,
    pose_hash: str,
) -> dict[str, Any]:
    case_id = gate_e_summary.RUN_TO_CASE[run_id]
    family = case_id.split("_", 1)[0]
    placement = config["placement"]
    parameters = {
        "placement_settings": {
            name: placement[name]
            for name in (
                "max_attempts_per_particle",
                "max_restarts",
                "clearance",
                "tolerance",
                "relaxation_steps",
            )
        },
        "overrides": placement["pybullet_sqp_exact"],
    }
    preservation = {
        "valid": True,
        "expected_particle_count": 10,
        "returned_particle_count": 10,
        "identities_preserved": True,
        "rigid_shapes_preserved": scale == 1.0,
        "similar_shapes_preserved": True,
        "uniform_scale": scale,
    }
    report = {
        "format_version": 1,
        "status": "ok",
        "error": None,
        "duration_seconds": 100.0,
        "max_seconds": gate_e_summary.PERFORMANCE_BUDGET_SECONDS[family],
        "config_path": str(config_path),
        "case_id": case_id,
        "outdir": str(run_root),
        "case": {
            "case_id": case_id,
            "dimension": 3,
            "packing_dimension": 3,
            "particle_count": 10,
        },
        "backend": {
            "name": "pybullet_sqp_exact",
            "parameters": parameters,
            "parameter_hash": gate_e_summary._json_sha256(parameters),
        },
        "metrics": {
            "final_contacts": 0,
            "wall_violations": 0,
            "overlap_squared_sum": 0.0,
            "maximum_overlap": 0.0,
            "final_uniform_scale": scale,
            "final_pose_sha256": pose_hash,
            "particle_count": 10,
        },
        "backend_report": _backend_report(
            scale, config=config, repository=run_root.parents[4]
        ),
        "validation": {
            "valid": True,
            "particle_preservation": preservation,
            "sat_and_containment": {"valid": True},
            "exported_geometry": {"valid": True},
            "topology": {"valid": True},
            "files": {"valid": True},
            "roundtrip": {"valid": True},
            "artifacts": {name: name for name in gate_e_summary.EXPORT_FILENAMES},
        },
        "production_source_bundle": production_source_bundle(
            run_root.parents[4], config_path
        ),
        "production_source_bundle_end_sha256": production_source_bundle(
            run_root.parents[4], config_path
        )["bundle_sha256"],
        "production_source_bundle_stable": True,
    }
    report["validation_export_bundle"] = validation_export_bundle(
        run_root, report["validation"]
    )
    return report


def _worker_probe(config: dict[str, Any]) -> dict[str, Any]:
    workers = config["placement"]["pybullet_sqp_exact"]["workers"]
    payload = {
        "controller": {
            "python": "3.13.7",
            "executable": "/controller/venv/bin/python",
            "numpy": "2.0.2",
        },
        "pybullet": {
            "worker_python": "3.11.16",
            "worker_executable": workers["pybullet_python"],
            "pybullet_distribution": "3.2.7",
            "pybullet_api_version": 202010061,
        },
        "sqp": {
            "worker_python": "3.12.3",
            "worker_executable": workers["sqp_python"],
            "numpy": "2.0.2",
            "osqp_distribution": "1.0.4",
            "osqp_module_version": "1.0.4",
        },
    }
    return {
        "valid": True,
        **payload,
        "fingerprint_sha256": gate_e_summary._json_sha256(payload),
    }


def _build_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path, dict[str, Path]]:
    repository = tmp_path / "repository"
    gate_e = repository / "output" / "packing_research" / "gate_e"
    raw_config = _configuration(repository)
    config = json.loads(json.dumps(raw_config))
    config["placement"]["pybullet_sqp_exact"] = (
        gate_e_summary._expected_backend_settings(raw_config)
    )
    for launcher in raw_config["placement"]["pybullet_sqp_exact"]["workers"].values():
        path = Path(launcher)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        path.chmod(0o755)
    for relative in gate_e_summary.WORKER_SCRIPT_PATHS.values():
        path = repository / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# fixture {relative.name}\n", encoding="utf-8")
    (repository / gate_e_summary.REQUIREMENTS_PATH).write_text(
        "numpy==2.0.2\n", encoding="utf-8"
    )
    config_path = (
        repository / "examples" / gate_e_summary.PRODUCTION_CONFIG_FILENAME
    )
    _write_json(config_path, raw_config)
    monkeypatch.setattr(
        gate_e_summary,
        "PRODUCTION_CONFIG_SHA256",
        hashlib.sha256(config_path.read_bytes()).hexdigest(),
    )
    monkeypatch.setattr(
        gate_e_summary,
        "load_config",
        lambda path: SimpleNamespace(to_dict=lambda: config),
    )
    monkeypatch.setattr(
        gate_e_summary,
        "_probe_worker_environments",
        lambda repository, resolved: _worker_probe(config),
    )
    report_paths: dict[str, Path] = {}
    for index, run_id in enumerate(gate_e_summary.GATE_E_RUNS):
        run_root = gate_e / "canaries" / run_id
        validation = run_root / "validation"
        validation.mkdir(parents=True)
        repeated = run_id in gate_e_summary.REPRODUCIBILITY_RUNS
        content_case = (
            "CA2_A2_G1_R01"
            if repeated
            else gate_e_summary.RUN_TO_CASE[run_id]
        )
        for artifact_index, name in enumerate(gate_e_summary.EXPORT_FILENAMES):
            (validation / name).write_text(
                f"{content_case} export {artifact_index}\n", encoding="utf-8"
            )
        scale = 0.999 if run_id == "CA4_A2_G1_R02_run01" else 1.0
        pose_source = "CA2-repeat" if repeated else run_id
        pose_hash = hashlib.sha256(pose_source.encode("utf-8")).hexdigest()
        report = _report(
            config_path=config_path,
            run_root=run_root,
            run_id=run_id,
            config=config,
            scale=scale,
            pose_hash=pose_hash,
        )
        report_path = run_root / "report.json"
        _write_json(report_path, report)
        report_paths[run_id] = report_path
    return repository, gate_e, report_paths


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _mutate(path: Path, edit: Callable[[dict[str, Any]], None]) -> None:
    payload = _read(path)
    edit(payload)
    _write_json(path, payload)


def test_gate_e_audits_exact_whitelist_coverage_and_reproducibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, gate_e, _ = _build_evidence(tmp_path, monkeypatch)

    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is True
    assert result["gate"] == "E"
    assert result["reason"] == "gate_e_canaries_passed"
    assert result["campaign_execution_allowed"] is False
    assert result["campaign_authorization_requires_separate_decision"] is True
    assert result["backend"] == "pybullet_sqp_exact"
    assert result["expected_runs"] == list(gate_e_summary.GATE_E_RUNS)
    assert result["passed_runs"] == result["total_runs"] == 9
    assert result["coverage"] == {
        "coarse_aggregate": ["CA1", "CA2", "CA3", "CA4"],
        "aspect": ["A1", "A2", "A3"],
        "gradation": ["G1", "G2", "G3", "G4"],
        "replicate": ["R01", "R02", "R03"],
        "valid": True,
    }
    assert result["reproducibility"]["all_match"] is True
    assert result["reproducibility"]["pose_match"] is True
    assert result["reproducibility"]["export_match"] is True
    assert result["reproducibility"]["metrics_match"] is True
    environment = result["dependency_environment_summary"]
    assert environment["consistent"] is True
    assert environment["audited_run_count"] == 9
    assert len(environment["unique_fingerprints"]) == 1
    assert environment["execution_source_consistent"] is True
    assert len(environment["unique_execution_source_hashes"]) == 1
    assert environment["production_source_bundle"]["bundle_sha256"]
    assert environment["authorization_binding_required"] is True
    assert result["worker_probe"]["valid"] is True
    assert result["worker_probe"]["matches_canary_reports"] is True
    assert all(len(run["export_file_sha256"]) == 4 for run in result["runs"])
    persisted = _read(gate_e / gate_e_summary.SUMMARY_FILENAME)
    assert persisted == result
    assert not list(gate_e.glob(f".{gate_e_summary.SUMMARY_FILENAME}.*.tmp"))


def test_gate_e_compares_reports_with_load_config_resolved_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, gate_e, paths = _build_evidence(tmp_path, monkeypatch)
    raw = _read(
        repository / "examples" / gate_e_summary.PRODUCTION_CONFIG_FILENAME
    )
    persisted = _read(paths[gate_e_summary.GATE_E_RUNS[0]])
    assert raw["placement"]["pybullet_sqp_exact"]["sqp"] == {}
    assert persisted["backend"]["parameters"]["overrides"]["sqp"] != {}

    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is True


def test_historical_gate_e_scale_audit_rejects_early_irregular_order(
    tmp_path: Path,
) -> None:
    config = _configuration(tmp_path)
    report = _backend_report(1.0, config=config, repository=tmp_path)
    report["terminal_scale_policy"] = "prefer_relaxed_0.999"
    report["sqp_exact"]["terminal_scale_policy"] = "prefer_relaxed_0.999"

    with pytest.raises(ValueError, match="historical Gate-E evidence"):
        gate_e_summary._validated_scale(report)


def test_gate_e_rejects_unexpected_or_missing_run_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, gate_e, paths = _build_evidence(tmp_path, monkeypatch)
    (gate_e / "canaries" / "CA2_A2_G1_R01_run01").mkdir()
    paths[gate_e_summary.GATE_E_RUNS[-1]].unlink()

    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is False
    assert result["campaign_execution_allowed"] is False
    assert any(error["source"] == "canary_discovery" for error in result["errors"])
    assert any(
        error.get("run_id") == gate_e_summary.GATE_E_RUNS[-1]
        for error in result["errors"]
    )


def test_gate_e_rejects_config_hash_backend_and_parameter_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, gate_e, paths = _build_evidence(tmp_path, monkeypatch)
    target = paths[gate_e_summary.GATE_E_RUNS[2]]
    _mutate(
        target,
        lambda report: report["backend"]["parameters"]["overrides"].update(
            {"uniform_scale_fallback": 0.998}
        ),
    )
    _mutate(
        paths[gate_e_summary.GATE_E_RUNS[3]],
        lambda report: report["backend"].update({"name": "legacy_growth"}),
    )
    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is False
    rendered = json.dumps(result["errors"])
    assert "backend is not productive" in rendered
    assert "overrides different" in rendered


def test_gate_e_rejects_a_modified_production_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, gate_e, _ = _build_evidence(tmp_path, monkeypatch)
    config_path = repository / "examples" / gate_e_summary.PRODUCTION_CONFIG_FILENAME
    config_path.write_text(config_path.read_text() + " ", encoding="utf-8")

    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is False
    assert "production config hash mismatch" in json.dumps(result["errors"])


@pytest.mark.parametrize(
    ("inner_name", "outer_name"), tuple(gate_e_summary.OUTER_METRICS.items())
)
def test_gate_e_requires_all_four_metrics_exactly_zero_in_both_copies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    inner_name: str,
    outer_name: str,
) -> None:
    repository, gate_e, paths = _build_evidence(tmp_path, monkeypatch)
    target = paths[gate_e_summary.GATE_E_RUNS[4]]

    def edit(report: dict[str, Any]) -> None:
        report["backend_report"][inner_name] = 1.0e-15
        report["backend_report"]["metrics"][inner_name] = 1.0e-15
        report["metrics"][outer_name] = 1.0e-15

    _mutate(target, edit)
    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is False
    assert inner_name in json.dumps(result["errors"])
    assert result["campaign_execution_allowed"] is False


def test_gate_e_rejects_unevidenced_relaxed_scale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, gate_e, paths = _build_evidence(tmp_path, monkeypatch)
    target = paths["CA4_A2_G1_R02_run01"]
    def invalidate_scale_audit(report: dict[str, Any]) -> None:
        backend = report["backend_report"]
        backend["uniform_scale_relaxation"]["uniform_scale_audit"].update(
            {"valid": False}
        )
        backend["sqp_exact"]["uniform_scale_relaxation_attempts"][0][
            "evidence"
        ] = backend["uniform_scale_relaxation"]

    _mutate(target, invalidate_scale_audit)

    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is False
    assert "uniform-scale audit is invalid" in json.dumps(result["errors"])


def test_gate_e_requires_independent_all_pairs_sat_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, gate_e, paths = _build_evidence(tmp_path, monkeypatch)
    target = paths[gate_e_summary.GATE_E_RUNS[6]]
    _mutate(
        target,
        lambda report: report["backend_report"]["independent_validation"].update(
            {"independent_pair_enumeration": "broad_phase_candidates"}
        ),
    )

    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is False
    assert "did not enumerate all combinations" in json.dumps(result["errors"])


def test_gate_e_requires_known_canaries_to_exercise_deterministic_scale_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, gate_e, paths = _build_evidence(tmp_path, monkeypatch)
    target = paths["CA4_A2_G1_R02_run01"]

    def edit(report: dict[str, Any]) -> None:
        backend = report["backend_report"]
        backend["final_uniform_scale"] = 1.0
        backend["full_scale_solver_succeeded"] = True
        backend["uniform_scale_relaxation"] = None
        backend["sqp_exact"].update(
            {
                "final_uniform_scale": 1.0,
                "full_scale_solver_succeeded": True,
                "uniform_scale_relaxation": None,
                "uniform_scale_relaxation_attempts": [],
            }
        )
        backend["identity_and_shape"].update(
            {"rigid_shapes_preserved": True, "uniform_scale": 1.0}
        )
        report["metrics"]["final_uniform_scale"] = 1.0
        report["validation"]["particle_preservation"].update(
            {"rigid_shapes_preserved": True, "uniform_scale": 1.0}
        )

    _mutate(target, edit)
    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is False
    assert "expected deterministic scale path" in json.dumps(result["errors"])


def test_gate_e_rejects_raw_instead_of_resolved_backend_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, gate_e, paths = _build_evidence(tmp_path, monkeypatch)
    target = paths[gate_e_summary.GATE_E_RUNS[3]]
    _mutate(
        target,
        lambda report: report["backend_report"]["backend_settings"].update(
            {"sqp": {}}
        ),
    )

    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is False
    assert "resolved production settings" in json.dumps(result["errors"])


def test_gate_e_rejects_base_interpreter_instead_of_configured_venv_launcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, gate_e, paths = _build_evidence(tmp_path, monkeypatch)
    target = paths[gate_e_summary.GATE_E_RUNS[4]]
    _mutate(
        target,
        lambda report: report["backend_report"]["pybullet"][
            "environment"
        ].update(
            {"worker_executable": "/usr/bin/python3"}
        ),
    )

    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is False
    assert "configured venv launcher" in json.dumps(result["errors"])


def test_gate_e_rejects_external_worker_script_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, gate_e, paths = _build_evidence(tmp_path, monkeypatch)
    target = paths[gate_e_summary.GATE_E_RUNS[5]]
    _mutate(
        target,
        lambda report: report["backend_report"]["paths"].update(
            {"sqp_worker_script": "/tmp/optimization_finish_worker.py"}
        ),
    )

    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is False
    assert "expected repository worker" in json.dumps(result["errors"])


@pytest.mark.parametrize(
    ("name", "value", "expected"),
    (
        ("pybullet_distribution", None, "pybullet_distribution"),
        ("osqp", [], "OSQP"),
    ),
)
def test_gate_e_rejects_missing_dependency_versions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    value: Any,
    expected: str,
) -> None:
    repository, gate_e, paths = _build_evidence(tmp_path, monkeypatch)
    target = paths[gate_e_summary.GATE_E_RUNS[6]]
    _mutate(
        target,
        lambda report: report["backend_report"]["versions"].update(
            {name: value}
        ),
    )

    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is False
    assert expected in json.dumps(result["errors"])


def test_gate_e_rejects_dependency_version_drift_between_canaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, gate_e, paths = _build_evidence(tmp_path, monkeypatch)
    target = paths[gate_e_summary.GATE_E_RUNS[-1]]

    def edit(report: dict[str, Any]) -> None:
        report["backend_report"]["versions"]["pybullet_distribution"] = "3.2.8"
        report["backend_report"]["pybullet"]["environment"][
            "pybullet_distribution"
        ] = "3.2.8"

    _mutate(target, edit)

    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is False
    assert result["dependency_environment_summary"]["consistent"] is False
    assert len(result["dependency_environment_summary"]["unique_fingerprints"]) == 2


def test_gate_e_rejects_core_source_changed_after_canary_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, gate_e, _ = _build_evidence(tmp_path, monkeypatch)
    contact = repository / "external_postprocess/packing/contact.py"
    contact.write_text("# changed core solver after canaries\n", encoding="utf-8")

    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is False
    assert "execution-time production source bundle differs" in json.dumps(
        result["errors"]
    )


def test_gate_e_rejects_tampered_execution_time_source_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, gate_e, paths = _build_evidence(tmp_path, monkeypatch)
    _mutate(
        paths[gate_e_summary.GATE_E_RUNS[0]],
        lambda report: report["production_source_bundle"].update(
            {"bundle_sha256": "f" * 64}
        ),
    )

    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is False
    assert "execution-time production source bundle differs" in json.dumps(
        result["errors"]
    )


def test_gate_e_worker_probe_must_match_reported_osqp_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, gate_e, _ = _build_evidence(tmp_path, monkeypatch)
    config = gate_e_summary.load_config(
        repository / "examples" / gate_e_summary.PRODUCTION_CONFIG_FILENAME
    ).to_dict()
    probe = _worker_probe(config)
    probe["sqp"]["osqp_distribution"] = "2.0.0"
    probe["sqp"]["osqp_module_version"] = "2.0.0"
    probe["fingerprint_sha256"] = gate_e_summary._json_sha256(
        {name: probe[name] for name in ("controller", "pybullet", "sqp")}
    )
    monkeypatch.setattr(
        gate_e_summary, "_probe_worker_environments", lambda *args: probe
    )

    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is False
    assert "current OSQP version differs" in json.dumps(result["errors"])


def test_worker_probe_rejects_non_json_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        gate_e_summary.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout="banner\n{}", stderr=""
        ),
    )

    with pytest.raises(ValueError, match="strict JSON object"):
        gate_e_summary._run_probe(
            "/venv/bin/python",
            "print('{}')",
            repository=tmp_path,
            label="test worker",
        )


def test_worker_probe_executes_both_configured_venv_launchers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _configuration(tmp_path)
    workers = config["placement"]["pybullet_sqp_exact"]["workers"]
    calls: list[str] = []

    def run(arguments, **kwargs):
        del kwargs
        launcher = arguments[0]
        calls.append(launcher)
        if launcher == workers["pybullet_python"]:
            payload = {
                "worker_python": "3.11.16",
                "worker_executable": launcher,
                "pybullet_distribution": "3.2.7",
                "pybullet_api_version": 202010061,
            }
        else:
            payload = {
                "worker_python": "3.12.3",
                "worker_executable": launcher,
                "numpy": "2.0.2",
                "osqp_distribution": "1.1.3",
                "osqp_module_version": "1.1.3",
            }
        return SimpleNamespace(
            returncode=0, stdout=json.dumps(payload), stderr=""
        )

    monkeypatch.setattr(gate_e_summary.subprocess, "run", run)
    probe = gate_e_summary._probe_worker_environments(tmp_path, config)

    assert calls == [workers["pybullet_python"], workers["sqp_python"]]
    assert probe["valid"] is True
    assert len(probe["fingerprint_sha256"]) == 64


@pytest.mark.parametrize(
    "mutation",
    (
        "case_zero",
        "backend_placed",
        "independent",
        "outer_preservation",
        "scale_audit",
        "scale_independent",
    ),
)
def test_gate_e_cross_checks_every_particle_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    repository, gate_e, paths = _build_evidence(tmp_path, monkeypatch)
    target = paths[
        "CA4_A2_G1_R02_run01"
        if mutation in ("scale_audit", "scale_independent")
        else gate_e_summary.GATE_E_RUNS[4]
    ]

    def edit(report: dict[str, Any]) -> None:
        if mutation == "case_zero":
            report["case"]["particle_count"] = 0
        elif mutation == "backend_placed":
            report["backend_report"]["placed_count"] = 9
        elif mutation == "independent":
            report["backend_report"]["independent_validation"]["particle_count"] = 9
        elif mutation == "outer_preservation":
            report["validation"]["particle_preservation"][
                "returned_particle_count"
            ] = 9
        elif mutation == "scale_audit":
            report["backend_report"]["uniform_scale_relaxation"][
                "uniform_scale_audit"
            ]["particle_count"] = 9
            report["backend_report"]["sqp_exact"][
                "uniform_scale_relaxation_attempts"
            ][0]["evidence"] = report["backend_report"][
                "uniform_scale_relaxation"
            ]
        else:
            report["backend_report"]["uniform_scale_relaxation"][
                "independent_validation"
            ]["particle_count"] = 0
            report["backend_report"]["sqp_exact"][
                "uniform_scale_relaxation_attempts"
            ][0]["evidence"] = report["backend_report"][
                "uniform_scale_relaxation"
            ]

    _mutate(target, edit)
    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is False
    assert "particle" in json.dumps(result["errors"]).lower()


def test_gate_e_rejects_permuted_export_manifest_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, gate_e, paths = _build_evidence(tmp_path, monkeypatch)
    target = paths[gate_e_summary.GATE_E_RUNS[3]]

    def edit(report: dict[str, Any]) -> None:
        artifacts = report["validation"]["artifacts"]
        left, right = gate_e_summary.EXPORT_FILENAMES[:2]
        artifacts[left], artifacts[right] = artifacts[right], artifacts[left]

    _mutate(target, edit)
    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is False
    assert "unsafe export path" in json.dumps(result["errors"])


@pytest.mark.parametrize(
    ("needle", "replacement"),
    (
        ('"status": "ok",', '"status": "failed", "status": "ok",'),
        (
            '"contact_count": 0,',
            '"contact_count": 1, "contact_count": 0,',
        ),
    ),
)
def test_gate_e_rejects_duplicate_json_keys_at_any_depth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    needle: str,
    replacement: str,
) -> None:
    repository, gate_e, paths = _build_evidence(tmp_path, monkeypatch)
    target = paths[gate_e_summary.GATE_E_RUNS[2]]
    raw = target.read_text(encoding="utf-8")
    assert needle in raw
    target.write_text(raw.replace(needle, replacement, 1), encoding="utf-8")

    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is False
    assert "duplicate JSON key" in json.dumps(result["errors"])


def test_gate_e_rejects_symlink_ancestor_to_official_campaign_without_writing(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    official = repository / "output" / "external_campaign_3d_w100"
    official.mkdir(parents=True)
    packing_research = repository / "output" / "packing_research"
    packing_research.symlink_to(official, target_is_directory=True)
    gate_e = packing_research / "gate_e"

    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is False
    assert "symlink is forbidden" in json.dumps(result["errors"])
    assert not (official / "gate_e" / gate_e_summary.SUMMARY_FILENAME).exists()


@pytest.mark.parametrize(
    "section",
    (
        "particle_preservation",
        "sat_and_containment",
        "exported_geometry",
        "topology",
        "files",
        "roundtrip",
    ),
)
def test_gate_e_rejects_each_invalid_post_validation_section(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    section: str,
) -> None:
    repository, gate_e, paths = _build_evidence(tmp_path, monkeypatch)
    target = paths[gate_e_summary.GATE_E_RUNS[5]]
    _mutate(
        target,
        lambda report: report["validation"][section].update({"valid": False}),
    )

    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is False
    assert f"validation.{section} is invalid" in json.dumps(result["errors"])


@pytest.mark.parametrize(
    ("duration", "maximum"),
    ((600.000001, 600.0), (0.0, 600.0), (100.0, 601.0)),
)
def test_gate_e_enforces_family_duration_and_declared_wall_clock_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    duration: float,
    maximum: float,
) -> None:
    repository, gate_e, paths = _build_evidence(tmp_path, monkeypatch)
    target = paths["CA2_A2_G3_R02_run01"]

    def edit(report: dict[str, Any]) -> None:
        report["duration_seconds"] = duration
        report["max_seconds"] = maximum

    _mutate(target, edit)
    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is False
    assert "budget" in json.dumps(result["errors"])


def test_gate_e_rejects_export_tampered_after_execution_time_seal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, gate_e, _ = _build_evidence(tmp_path, monkeypatch)
    target = (
        gate_e
        / "canaries"
        / gate_e_summary.REPRODUCIBILITY_RUNS[1]
        / "validation"
        / gate_e_summary.EXPORT_FILENAMES[0]
    )
    target.write_text("tampered but syntactically present\n", encoding="utf-8")

    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is False
    assert result["passed_runs"] == len(gate_e_summary.GATE_E_RUNS) - 1
    assert "execution-time validation export bundle differs" in json.dumps(
        result["errors"]
    )


@pytest.mark.parametrize("mutation", ("missing", "wrong_hash"))
def test_gate_e_requires_untampered_execution_time_export_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    repository, gate_e, paths = _build_evidence(tmp_path, monkeypatch)
    target = paths[gate_e_summary.GATE_E_RUNS[4]]

    def edit(report: dict[str, Any]) -> None:
        if mutation == "missing":
            report.pop("validation_export_bundle")
        else:
            report["validation_export_bundle"]["sha256_by_name"][
                gate_e_summary.EXPORT_FILENAMES[0]
            ] = "f" * 64

    _mutate(target, edit)
    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is False
    assert "execution-time validation export bundle" in json.dumps(result["errors"])


def test_gate_e_detects_pose_hash_reproducibility_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, gate_e, paths = _build_evidence(tmp_path, monkeypatch)
    _mutate(
        paths[gate_e_summary.REPRODUCIBILITY_RUNS[1]],
        lambda report: report["metrics"].update(
            {"final_pose_sha256": "f" * 64}
        ),
    )

    result = gate_e_summary.audit_gate_e_evidence(repository, gate_e)

    assert result["success"] is False
    assert result["reproducibility"]["pose_match"] is False
    assert result["campaign_execution_allowed"] is False


def test_gate_e_cli_returns_nonzero_and_writes_fail_closed_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, gate_e, paths = _build_evidence(tmp_path, monkeypatch)
    paths[gate_e_summary.GATE_E_RUNS[0]].unlink()

    code = gate_e_summary.main(
        ["--repository-root", str(repository), "--gate-e-root", str(gate_e)]
    )

    assert code == 1
    persisted = _read(gate_e / gate_e_summary.SUMMARY_FILENAME)
    assert persisted["success"] is False
    assert persisted["campaign_execution_allowed"] is False


def test_gate_e_read_only_reaudit_does_not_rewrite_accepted_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, gate_e, _ = _build_evidence(tmp_path, monkeypatch)
    accepted = gate_e_summary.audit_gate_e_evidence(repository, gate_e)
    assert accepted["success"] is True
    summary_path = gate_e / gate_e_summary.SUMMARY_FILENAME
    before = summary_path.read_bytes()

    reaudited = gate_e_summary.audit_gate_e_evidence(
        repository, gate_e, persist=False
    )

    assert reaudited["success"] is True
    assert summary_path.read_bytes() == before
