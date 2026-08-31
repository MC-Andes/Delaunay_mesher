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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Path]:
    repository = tmp_path / "repository"
    config_path = repository.joinpath(*PRODUCTION_CONFIG_RELATIVE.parts)
    config_path.parent.mkdir(parents=True)
    shutil.copyfile(
        ROOT.joinpath(*PRODUCTION_CONFIG_RELATIVE.parts), config_path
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
            "final_uniform_scale": "1.0",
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
        placement = {
            "backend": "pybullet_sqp_exact",
            "final_uniform_scale": 1.0,
            "contact_count": 0,
            "wall_contact_count": 0,
            "sum_delta_squared": 0.0,
            "maximum_penetration": 0.0,
            "versions": {
                "controller_python": probe["controller"]["python"],
                "controller_executable": probe["controller"]["executable"],
                "numpy": probe["controller"]["numpy"],
                "pybullet_distribution": probe["pybullet"][
                    "pybullet_distribution"
                ],
                "pybullet_api_version": probe["pybullet"][
                    "pybullet_api_version"
                ],
                "sqp_worker_python": probe["sqp"]["worker_python"],
                "sqp_worker_executable": probe["sqp"]["worker_executable"],
                "sqp_numpy": probe["sqp"]["numpy"],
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
