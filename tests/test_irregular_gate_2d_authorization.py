from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import external_postprocess.cli as cli_module
from external_postprocess.campaign import CaseSpec, expand_campaign
from external_postprocess.config import CampaignConfig, load_config
from external_postprocess.irregular_campaign_2d import (
    AUTHORIZATION_RELATIVE,
    CANARY_ROOT_RELATIVE,
    EXPECTED_GATE_A_RUNS,
    GEOMETRY_GATE_MONTAGE_RELATIVE,
    GEOMETRY_GATE_REPORT_RELATIVE,
    OFFICIAL_CAMPAIGN_RELATIVE,
    PRODUCTION_CONFIG_RELATIVE,
)
import external_postprocess.irregular_gate_2d_authorization as authorization_module
from external_postprocess.irregular_gate_2d_authorization import (
    IrregularGate2DAuthorizationError,
    issue_irregular_gate_2d_authorization,
    validate_irregular_gate_2d_authorization,
    verify_irregular_authorized_campaign_results_2d,
)
from external_postprocess.irregular_geometry_gate_2d import (
    IrregularGeometryGate2DSettings,
    run_irregular_geometry_gate_2d,
)


ROOT = Path(__file__).resolve().parents[1]


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _summary_row(config: CampaignConfig, case: CaseSpec) -> dict[str, str]:
    fraction = str(config.coarse_aggregate[case.coarse_aggregate_code])
    return {
        "case_id": case.case_id,
        "status": "ok",
        "seed": str(case.seed),
        "particle_count": "12",
        "requested_aggregate_fraction": fraction,
        "realized_aggregate_fraction": fraction,
        "gradation_error": "0.0",
        "requested_elongated_fraction": "0.0",
        "realized_elongated_fraction": "0.0",
        "node_count": "48",
        "element_count": "24",
        "placement_backend": "irregular_slot_2d",
        "final_uniform_scale": "1.0",
        "contact_count": "0",
        "wall_contact_count": "0",
        "sum_delta_squared": "0.0",
        "maximum_penetration": "0.0",
        "error": "",
    }


def _write_summary(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=authorization_module.SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _placement_report() -> dict[str, object]:
    return {
        "valid": True,
        "success": True,
        "backend": "irregular_slot_2d",
        "initializer_strategy": "oriented_rectangle_guillotine",
        "strategy": "oriented_rectangle_guillotine",
        "dimension": 2,
        "initial_state_exactly_separated": True,
        "sat_overlap_count": 0,
        "wall_overlap_count": 0,
        "contact_count": 0,
        "wall_contact_count": 0,
        "sum_delta_squared": 0.0,
        "maximum_penetration": 0.0,
        "final_uniform_scale": 1.0,
        "identity_and_shape_preserved": True,
        "fallback_used": False,
        "configured_clearance": 0.0,
        "topology_tolerance_bound": 2.3e-8,
        "certified_topology_clearance": 3.68e-7,
    }


def _validation_report() -> dict[str, object]:
    return {
        "valid": True,
        "geometry": {
            "valid": True,
            "aggregate_fraction": 0.3,
            "minimum_particle_face_count": 5,
            "maximum_particle_face_count": 10,
            "minimum_shape_irregularity": 0.12,
            "minimum_parallel_separation_degrees": 4.0,
            "minimum_radial_separation_ratio": 0.002,
            "shape_diversity": {
                "valid": True,
                "unique_fingerprint_fraction": 1.0,
                "maximum_fingerprint_multiplicity": 1,
                "distinct_face_counts": [5, 6, 7, 8, 9, 10],
                "distinct_irregularity_count": 12,
            },
        },
        "topology": {"valid": True},
        "files": {"valid": True},
    }


def _write_case(
    campaign_root: Path,
    config: CampaignConfig,
    case: CaseSpec,
    row: dict[str, str],
) -> Path:
    case_root = campaign_root / "cases" / case.case_id
    audit = case_root / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    (case_root / "Input_nodos.txt").write_text("1 0 0\n", encoding="utf-8")
    (case_root / "input_elements.txt").write_text("1 1 2 3\n", encoding="utf-8")
    (audit / "sampled_inclusions.csv").write_text("particle_id,area\n1,1.0\n", encoding="utf-8")
    _write_json(
        audit / "resolved_config.json",
        {**config.to_dict(), "case": case.to_dict()},
    )
    _write_json(audit / "placement_report.json", _placement_report())
    _write_json(audit / "topology_report.json", {"valid": True})
    _write_json(audit / "validation_report.json", _validation_report())
    _write_json(audit / "roundtrip_report.json", {"valid": True})
    files = {
        relative: _sha256(case_root / relative)
        for relative in sorted(authorization_module.REQUIRED_COMPLETION_FILES)
    }
    completion = {
        "format_version": 1,
        "case_id": case.case_id,
        "backend": "irregular_slot_2d",
        "resolved_config_sha256": authorization_module._canonical_digest(config.to_dict()),
        "row": row,
        "row_sha256": authorization_module._canonical_digest(row),
        "files": files,
        "directories": ["audit"],
    }
    _write_json(audit / "completion_record.json", completion)
    return case_root


def _refresh_completion_hash(case_root: Path, relative: str) -> None:
    completion_path = case_root / "audit/completion_record.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    completion["files"][relative] = _sha256(case_root / relative)
    _write_json(completion_path, completion)


@pytest.fixture
def authorized_repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    repository = tmp_path / "repository"
    config_path = repository.joinpath(*PRODUCTION_CONFIG_RELATIVE.parts)
    config_path.parent.mkdir(parents=True)
    shutil.copyfile(ROOT.joinpath(*PRODUCTION_CONFIG_RELATIVE.parts), config_path)
    config = load_config(config_path)
    cases = {case.case_id: case for case in expand_campaign(config)}

    geometry_report = repository.joinpath(*GEOMETRY_GATE_REPORT_RELATIVE.parts)
    geometry_montage = repository.joinpath(*GEOMETRY_GATE_MONTAGE_RELATIVE.parts)
    run_irregular_geometry_gate_2d(
        settings=IrregularGeometryGate2DSettings(),
        report_path=geometry_report,
        montage_path=geometry_montage,
    )

    canary_root = repository.joinpath(*CANARY_ROOT_RELATIVE.parts)
    for run_id in EXPECTED_GATE_A_RUNS:
        case = cases[run_id.rsplit("_run", 1)[0]]
        run_root = canary_root / run_id
        row = _summary_row(config, case)
        _write_case(run_root, config, case, row)
        _write_summary(run_root / "campaign_summary.csv", [row])
        _write_json(
            run_root / "campaign_manifest.json",
            {
                "selected_case_count": 1,
                "successful_case_count": 1,
                "failed_case_count": 0,
                "selected_case_ids": [case.case_id],
                "resolved_config": config.to_dict(),
            },
        )

    runtime_binding = {
        "production_source_bundle": {"bundle_sha256": "a" * 64},
        "controller_probe": {"fingerprint_sha256": "b" * 64},
        "scripts": {"test": "c" * 64},
    }
    monkeypatch.setattr(
        authorization_module,
        "_runtime_binding",
        lambda repository, config_path: runtime_binding,
    )
    authorization_path = repository.joinpath(*AUTHORIZATION_RELATIVE.parts)
    authorization = issue_irregular_gate_2d_authorization(
        repository_root=repository,
        production_config=config_path,
        official_campaign_outdir=repository.joinpath(*OFFICIAL_CAMPAIGN_RELATIVE.parts),
        authorization_path=authorization_path,
    )
    return {
        "repository": repository,
        "config_path": config_path,
        "config": config,
        "cases": cases,
        "authorization_path": authorization_path,
        "authorization": authorization,
        "canary_root": canary_root,
    }


def _validate(paths: dict[str, object]) -> dict[str, object]:
    repository = paths["repository"]
    assert isinstance(repository, Path)
    return validate_irregular_gate_2d_authorization(
        authorization_path=paths["authorization_path"],
        repository_root=repository,
        production_config=paths["config_path"],
        campaign_outdir=repository.joinpath(*OFFICIAL_CAMPAIGN_RELATIVE.parts),
        backend="irregular_slot_2d",
    )


def test_issues_and_revalidates_exact_2d_authorization(
    authorized_repository: dict[str, object],
) -> None:
    authorization = authorized_repository["authorization"]
    assert isinstance(authorization, dict)
    assert authorization["backend"] == "irregular_slot_2d"
    assert authorization["expected_case_count"] == 72
    assert authorization["evidence"]["geometry_gate"]["particle_count"] == 1000
    assert authorization["evidence"]["gate_a_canaries"]["passed_runs"] == 6

    validated = _validate(authorized_repository)
    assert validated["authorization_profile"] == "irregular_2d"
    assert len(validated["authorization_file_sha256"]) == 64

    authorization_path = authorized_repository["authorization_path"]
    assert isinstance(authorization_path, Path)
    original = authorization_path.read_bytes()
    persisted = json.loads(original)
    persisted["mode"] = "authorized_campaign"
    _write_json(authorization_path, persisted)
    with pytest.raises(IrregularGate2DAuthorizationError, match="schema changed"):
        _validate(authorized_repository)
    authorization_path.write_bytes(original)


def test_rejects_config_or_geometry_gate_tampering(
    authorized_repository: dict[str, object],
) -> None:
    config_path = authorized_repository["config_path"]
    repository = authorized_repository["repository"]
    assert isinstance(config_path, Path) and isinstance(repository, Path)
    original_config = config_path.read_bytes()
    config_path.write_bytes(original_config + b"\n")
    with pytest.raises(IrregularGate2DAuthorizationError, match="SHA-256"):
        _validate(authorized_repository)
    config_path.write_bytes(original_config)

    report_path = repository.joinpath(*GEOMETRY_GATE_REPORT_RELATIVE.parts)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["audit"]["diversity"]["all_side_counts_present"] = False
    _write_json(report_path, report)
    with pytest.raises(IrregularGate2DAuthorizationError, match="diversity"):
        _validate(authorized_repository)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("backend", "legacy_growth", "placement backend"),
        ("sat_overlap_count", 1, "sat_overlap_count"),
    ),
)
def test_rejects_canary_backend_or_overlap_even_with_refreshed_inventory(
    authorized_repository: dict[str, object],
    field: str,
    value: object,
    message: str,
) -> None:
    canary_root = authorized_repository["canary_root"]
    cases = authorized_repository["cases"]
    assert isinstance(canary_root, Path) and isinstance(cases, dict)
    run_id = EXPECTED_GATE_A_RUNS[0]
    case = cases[run_id.rsplit("_run", 1)[0]]
    case_root = canary_root / run_id / "cases" / case.case_id
    placement_path = case_root / "audit/placement_report.json"
    placement = json.loads(placement_path.read_text(encoding="utf-8"))
    placement[field] = value
    _write_json(placement_path, placement)
    _refresh_completion_hash(case_root, "audit/placement_report.json")

    with pytest.raises(IrregularGate2DAuthorizationError, match=message):
        _validate(authorized_repository)


def test_rejects_unmanaged_canary_tree(
    authorized_repository: dict[str, object],
) -> None:
    canary_root = authorized_repository["canary_root"]
    assert isinstance(canary_root, Path)
    run_root = canary_root / EXPECTED_GATE_A_RUNS[0]
    (run_root / "unexpected.txt").write_text("unmanaged\n", encoding="utf-8")
    with pytest.raises(IrregularGate2DAuthorizationError, match="exact managed tree"):
        _validate(authorized_repository)


def test_final_verifier_requires_exact_72_case_completed_tree(
    authorized_repository: dict[str, object],
) -> None:
    repository = authorized_repository["repository"]
    config = authorized_repository["config"]
    assert isinstance(repository, Path)
    assert isinstance(config, CampaignConfig)
    authorization = _validate(authorized_repository)
    authorization["mode"] = "authorized_campaign"
    output = repository.joinpath(*OFFICIAL_CAMPAIGN_RELATIVE.parts)
    output.mkdir(parents=True)
    (output / ".gate_e_campaign.lock").write_text("", encoding="utf-8")
    cases = tuple(expand_campaign(config))
    rows = []
    for case in cases:
        row = _summary_row(config, case)
        rows.append(row)
        _write_case(output, config, case, row)
    _write_summary(output / "campaign_summary.csv", rows)
    _write_json(
        output / "campaign_manifest.json",
        {
            "format_version": 1,
            "generator": "external_postprocess",
            "selected_case_count": 72,
            "successful_case_count": 72,
            "failed_case_count": 0,
            "selected_case_ids": [case.case_id for case in cases],
            "resolved_config": config.to_dict(),
            "gate_e_execution": {
                "mode": "authorized_campaign",
                "campaign_execution_allowed": True,
                "authorization_file_sha256": authorization[
                    "authorization_file_sha256"
                ],
                "protected_case_ids": [],
                "provenance": "irregular_2d_gate_authorized_production",
            },
        },
    )

    verified = verify_irregular_authorized_campaign_results_2d(
        authorization=authorization,
        repository_root=repository,
        campaign_outdir=output,
    )
    assert verified["valid"] is True
    assert verified["successful_case_count"] == 72

    manifest_path = output / "campaign_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["gate_e_execution"]["provenance"] = "isolated_irregular_2d_canary"
    _write_json(manifest_path, manifest)
    with pytest.raises(IrregularGate2DAuthorizationError, match="provenance"):
        verify_irregular_authorized_campaign_results_2d(
            authorization=authorization,
            repository_root=repository,
            campaign_outdir=output,
        )
    manifest["gate_e_execution"]["provenance"] = (
        "irregular_2d_gate_authorized_production"
    )
    _write_json(manifest_path, manifest)

    # Los 72 casos 2D son la mitad necesaria de la matriz emparejada 144.
    held_case = repository / "held_missing_2d_case"
    first_case = output / "cases" / cases[0].case_id
    first_case.rename(held_case)
    with pytest.raises(IrregularGate2DAuthorizationError, match="not exact"):
        verify_irregular_authorized_campaign_results_2d(
            authorization=authorization,
            repository_root=repository,
            campaign_outdir=output,
        )
    held_case.rename(first_case)

    (output / "unmanaged.txt").write_text("no\n", encoding="utf-8")
    with pytest.raises(IrregularGate2DAuthorizationError, match="unmanaged entries"):
        verify_irregular_authorized_campaign_results_2d(
            authorization=authorization,
            repository_root=repository,
            campaign_outdir=output,
        )
    (output / "unmanaged.txt").unlink()

    geometry_report = repository.joinpath(*GEOMETRY_GATE_REPORT_RELATIVE.parts)
    geometry = json.loads(geometry_report.read_text(encoding="utf-8"))
    geometry["post_authorization_tamper"] = True
    _write_json(geometry_report, geometry)
    with pytest.raises(IrregularGate2DAuthorizationError, match="changed during campaign"):
        verify_irregular_authorized_campaign_results_2d(
            authorization=authorization,
            repository_root=repository,
            campaign_outdir=output,
        )


def test_server_launcher_fails_before_creating_state_without_authorization(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    launcher = repository / "scripts/run_irregular_campaign_2d_server.sh"
    launcher.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "scripts/run_irregular_campaign_2d_server.sh", launcher)
    launcher.chmod(0o755)
    completed = subprocess.run(
        [str(launcher), "run"],
        cwd=repository,
        env={"CAMPAIGN_PYTHON": sys.executable},
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 2
    assert "Puerta E irregular 2D cerrada" in completed.stderr
    assert not (repository / ".campaign_runtime_irregular_2d").exists()
    assert not repository.joinpath(*OFFICIAL_CAMPAIGN_RELATIVE.parts).exists()


def test_resume_rejects_semantically_invalid_2d_placement(
    authorized_repository: dict[str, object], tmp_path: Path
) -> None:
    config = authorized_repository["config"]
    assert isinstance(config, CampaignConfig)
    case = expand_campaign(config)[0]
    outdir = tmp_path / "resume_2d"
    row = _summary_row(config, case)
    case_root = _write_case(outdir, config, case, row)

    assert cli_module._valid_resumable_case(
        outdir=outdir,
        row=row,
        config=config,
        case=case,
    )

    placement_path = case_root / "audit/placement_report.json"
    placement = json.loads(placement_path.read_text(encoding="utf-8"))
    placement["success"] = False
    _write_json(placement_path, placement)
    _refresh_completion_hash(case_root, "audit/placement_report.json")

    assert not cli_module._valid_resumable_case(
        outdir=outdir,
        row=row,
        config=config,
        case=case,
    )


def test_server_launcher_rejects_a_non_campaign_host_before_creating_state(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    launcher = repository / "scripts/run_irregular_campaign_2d_server.sh"
    launcher.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "scripts/run_irregular_campaign_2d_server.sh", launcher)
    launcher.chmod(0o755)
    authorization = repository.joinpath(*AUTHORIZATION_RELATIVE.parts)
    authorization.parent.mkdir(parents=True)
    authorization.write_text("{}\n", encoding="utf-8")

    binaries = tmp_path / "bin"
    binaries.mkdir()
    fake_python = binaries / "python"
    fake_python.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_python.chmod(0o755)
    fake_hostname = binaries / "hostname"
    fake_hostname.write_text(
        "#!/bin/sh\n[ \"$1\" = \"-I\" ] && printf '192.0.2.10\\n'\n",
        encoding="utf-8",
    )
    fake_hostname.chmod(0o755)

    completed = subprocess.run(
        [str(launcher), "run"],
        cwd=repository,
        env={
            "CAMPAIGN_PYTHON": str(fake_python),
            "PATH": f"{binaries}:/usr/bin:/bin",
        },
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 2
    assert "este host no es 100.94.81.39" in completed.stderr
    assert not (repository / ".campaign_runtime_irregular_2d").exists()
    assert not repository.joinpath(*OFFICIAL_CAMPAIGN_RELATIVE.parts).exists()
