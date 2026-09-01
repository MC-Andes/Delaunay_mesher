from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

import external_postprocess.cli as cli_module
import external_postprocess.packing_benchmark as benchmark_module
from external_postprocess.campaign_protection import create_campaign_inventory
from external_postprocess.campaign import expand_campaign
from external_postprocess.config import load_config
from external_postprocess.validation import ValidationError
from external_postprocess.gate_e_authorization import (
    EXPECTED_CANARY_RUNS,
    GateEAuthorizationError,
    PROTECTED_CASE_IDS,
    _canonical_payload_sha256,
    issue_gate_e_authorization,
    validate_authorized_runtime_binding,
    validate_gate_e_authorization,
    verify_authorized_historical_inventory,
)
from external_postprocess.irregular_campaign import (
    CANARY_ROOT_RELATIVE,
    OFFICIAL_CAMPAIGN_RELATIVE,
)
from external_postprocess.packing.gate_d_summary import (
    CANONICAL_CONFIG_SHA256,
    GATE_D_CASES,
)


ROOT = Path(__file__).resolve().parents[1]


def _gate_d(repository: Path) -> dict[str, object]:
    return {
        "format_version": 1,
        "gate": "D",
        "success": True,
        "reference_only": True,
        "campaign_execution_allowed": False,
        "config_sha256": CANONICAL_CONFIG_SHA256,
        "expected_cases": list(GATE_D_CASES),
        "total_cases": 18,
        "passed_cases": 18,
        "uniform_scale_summary": {"classification_complete": True},
        "gate_c_summary": str(repository / "output/packing_research/gate_c/gate_c_summary.json"),
        "gate_d_root": str(repository / "output/packing_research/gate_d"),
        "errors": [],
    }


def _gate_e() -> dict[str, object]:
    fingerprint = "d" * 64
    source_bundle = "e" * 64
    source_inventory = {
        "format_version": 1,
        "hash_algorithm": "sha256",
        "scope": "external_postprocess_python_requirements_and_production_config",
        "config_path": "examples/external_campaign_3d_w100_pybullet_sqp_exact.json",
        "config_sha256": "709206cc95ab9e416f9410211024bac2329200b21994461b7e50c99f95d968d1",
        "file_count": 1,
        "files": [{"path": "source.py", "size_bytes": 1, "sha256": "f" * 64}],
        "bundle_sha256": source_bundle,
    }
    return {
        "format_version": 1,
        "gate": "E",
        "audit_scope": "canary_evidence_only",
        "success": True,
        "campaign_execution_allowed": False,
        "campaign_authorization_requires_separate_decision": True,
        "config_sha256": "709206cc95ab9e416f9410211024bac2329200b21994461b7e50c99f95d968d1",
        "backend": "pybullet_sqp_exact",
        "expected_runs": list(EXPECTED_CANARY_RUNS),
        "total_runs": 9,
        "passed_runs": 9,
        "coverage": {"valid": True},
        "reproducibility": {
            "all_match": True,
            "execution_export_match": True,
        },
        "dependency_environment_summary": {
            "expected_run_count": 9,
            "audited_run_count": 9,
            "fingerprints_by_run": {
                run_id: fingerprint for run_id in EXPECTED_CANARY_RUNS
            },
            "unique_fingerprints": [fingerprint],
            "consistent": True,
            "execution_source_hashes_by_run": {
                run_id: source_bundle for run_id in EXPECTED_CANARY_RUNS
            },
            "unique_execution_source_hashes": [source_bundle],
            "execution_source_consistent": True,
            "production_source_bundle": source_inventory,
            "authorization_binding_required": True,
        },
        "worker_probe": {
            "valid": True,
            "matches_canary_reports": True,
            "fingerprint_sha256": "a" * 64,
            "controller": {
                "python": "test",
                "executable": "/test/controller",
                "numpy": "test",
            },
            "pybullet": {
                "worker_python": "test",
                "worker_executable": "/test/pybullet",
                "pybullet_distribution": "test",
                "pybullet_api_version": 1,
            },
            "sqp": {
                "worker_python": "test",
                "worker_executable": "/test/sqp",
                "numpy": "test",
                "osqp_distribution": "test",
                "osqp_module_version": "test",
            },
        },
        "audit_source_bundle_stable": True,
        "runs": [
            {
                "run_id": run_id,
                "dependency_environment": {"fingerprint_sha256": fingerprint},
                "execution_export_bundle_sha256": "9" * 64,
            }
            for run_id in EXPECTED_CANARY_RUNS
        ],
        "errors": [],
    }


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _fixture_repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    repository = tmp_path / "repository"
    config = repository / "examples/external_campaign_3d_w100_pybullet_sqp_exact.json"
    config.parent.mkdir(parents=True)
    shutil.copyfile(
        ROOT / "examples/external_campaign_3d_w100_pybullet_sqp_exact.json", config
    )
    (repository / "scripts").mkdir()
    (repository / "scripts/run_external_campaign_3d_server.sh").write_text("test\n")

    campaign = repository / "output/external_campaign_3d_w100"
    rows: list[dict[str, str]] = []
    for case_id in PROTECTED_CASE_IDS:
        case = campaign / "cases" / case_id
        _write_json(case / "audit/validation_report.json", {"valid": True})
        (case / "artifact.bin").write_bytes(f"protected:{case_id}".encode())
        rows.append({"case_id": case_id, "status": "ok", "seed": case_id})
    campaign.mkdir(parents=True, exist_ok=True)
    with (campaign / "campaign_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("case_id", "status", "seed"))
        writer.writeheader()
        writer.writerows(rows)

    gate_e_root = repository / "output/packing_research/gate_e"
    inventory = gate_e_root / "historical_12_inventory.json"
    create_campaign_inventory(campaign, PROTECTED_CASE_IDS, inventory)
    gate_d_path = repository / "output/packing_research/gate_d/gate_d_summary.json"
    gate_e_path = gate_e_root / "gate_e_summary.json"
    gate_d = _gate_d(repository)
    gate_e = _gate_e()
    _write_json(gate_d_path, gate_d)
    _write_json(gate_e_path, gate_e)

    import external_postprocess.gate_e_authorization as module

    monkeypatch.setattr(module, "_reaudit_gate_d", lambda *args, **kwargs: gate_d)
    monkeypatch.setattr(module, "_reaudit_gate_e", lambda *args, **kwargs: gate_e)
    monkeypatch.setattr(
        module,
        "_source_bundle",
        lambda repository: {
            "hash_algorithm": "sha256",
            "file_count": 1,
            "files": [{"path": "source.py", "sha256": "a" * 64}],
            "bundle_sha256": "b" * 64,
        },
    )
    return {
        "repository": repository,
        "config": config,
        "campaign": campaign,
        "gate_d": gate_d_path,
        "gate_e_root": gate_e_root,
        "gate_e": gate_e_path,
        "inventory": inventory,
        "authorization": gate_e_root / "gate_e_authorization.json",
    }


def _issue(paths: dict[str, Path]) -> dict[str, object]:
    return issue_gate_e_authorization(
        repository_root=paths["repository"],
        production_config=paths["config"],
        gate_d_summary=paths["gate_d"],
        gate_e_root=paths["gate_e_root"],
        historical_campaign_root=paths["campaign"],
        historical_inventory=paths["inventory"],
        official_campaign_outdir=paths["campaign"],
        authorization_path=paths["authorization"],
    )


def _validate(paths: dict[str, Path]) -> dict[str, object]:
    return validate_gate_e_authorization(
        authorization_path=paths["authorization"],
        repository_root=paths["repository"],
        production_config=paths["config"],
        campaign_outdir=paths["campaign"],
        backend="pybullet_sqp_exact",
    )


def test_issues_atomic_separate_authorization_and_validates_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _fixture_repository(tmp_path, monkeypatch)
    authorization = _issue(paths)

    assert authorization["campaign_execution_allowed"] is True
    assert authorization["protected_case_ids"] == list(PROTECTED_CASE_IDS)
    assert (
        authorization["gate_e_dependency_binding"]["backend_algorithm_version"]
        == "pybullet_sqp_exact/4"
    )
    assert authorization["evidence"]["gate_e_canaries"]["path"].endswith(
        "gate_e_summary.json"
    )
    assert authorization["authorization_payload_sha256"] == _canonical_payload_sha256(
        authorization
    )
    assert not tuple(paths["gate_e_root"].glob(".gate_e_authorization.json.*.tmp"))

    validated = _validate(paths)
    assert validated["runtime_inventory_verification"]["valid"] is True
    assert len(validated["protected_case_rows"]) == 12


@pytest.mark.parametrize("changed", ("source", "probe"))
def test_light_runtime_binding_revalidates_source_and_live_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    repository = tmp_path / "repository"
    config = repository / "examples/external_campaign_3d_w100_pybullet_sqp_exact.json"
    config.parent.mkdir(parents=True)
    shutil.copyfile(
        ROOT / "examples/external_campaign_3d_w100_pybullet_sqp_exact.json", config
    )
    gate_e = _gate_e()
    binding = {
        "production_source_bundle": gate_e["dependency_environment_summary"][
            "production_source_bundle"
        ],
        "worker_probe": gate_e["worker_probe"],
    }
    current_source = dict(binding["production_source_bundle"])
    current_probe = {
        key: value
        for key, value in binding["worker_probe"].items()
        if key != "matches_canary_reports"
    }
    if changed == "source":
        current_source["bundle_sha256"] = "0" * 64
    else:
        current_probe["fingerprint_sha256"] = "0" * 64

    monkeypatch.setattr(
        benchmark_module,
        "production_source_bundle",
        lambda *args, **kwargs: current_source,
    )
    from external_postprocess.packing import gate_e_summary

    monkeypatch.setattr(
        gate_e_summary,
        "probe_production_worker_environments",
        lambda *args, **kwargs: current_probe,
    )
    with pytest.raises(GateEAuthorizationError, match="changed after Gate-E"):
        validate_authorized_runtime_binding(
            authorization={"gate_e_dependency_binding": binding},
            repository_root=repository,
            production_config=config,
        )


def _exercise_authorized_case_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    binding_results: list[bool],
) -> tuple[list[str], list[str], Path]:
    config_path = ROOT / "examples/external_campaign_3d_w100_pybullet_sqp_exact.json"
    config = load_config(config_path)
    selected = tuple(expand_campaign(config)[12:14])
    generated: list[str] = []
    completed: list[str] = []
    import external_postprocess.gate_e_authorization as auth_module

    calls = iter(binding_results)

    def binding_check(**kwargs):
        if next(calls):
            return {
                "production_source_bundle_sha256": "a" * 64,
                "worker_probe_fingerprint_sha256": "b" * 64,
            }
        raise GateEAuthorizationError("live worker environment changed after Gate-E authorization")

    def generate(config, case, sample, case_dir, **kwargs):
        assert kwargs["write_completion"] is False
        generated.append(case.case_id)
        (case_dir / "audit").mkdir(parents=True, exist_ok=True)
        return {"case_id": case.case_id, "status": "ok", "seed": case.seed}

    monkeypatch.setattr(auth_module, "validate_authorized_runtime_binding", binding_check)
    monkeypatch.setattr(cli_module, "sample_case", lambda *args: object())
    monkeypatch.setattr(cli_module, "generate_case", generate)
    monkeypatch.setattr(
        cli_module,
        "_write_completion_record",
        lambda case_dir, row, backend, config, case: completed.append(case.case_id),
    )
    outdir = tmp_path / "authorized-loop"
    args = SimpleNamespace(
        overwrite=False,
        resume=False,
        no_previews=True,
        continue_on_error=True,
        config=str(config_path),
    )
    with pytest.raises(cli_module.ExternalPostprocessError, match="Binding de ejecución"):
        cli_module._generate_campaign_prevalidated(
            args=args,
            config=config,
            all_cases=selected,
            selected=selected,
            outdir=outdir,
            production_access={"mode": "authorized_campaign"},
        )
    return generated, completed, outdir


def test_binding_change_during_case_never_writes_completion_or_ok_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    generated, completed, outdir = _exercise_authorized_case_loop(
        tmp_path, monkeypatch, [True, False]
    )
    assert len(generated) == 1
    assert completed == []
    assert not (outdir / "cases" / generated[0] / "audit/completion_record.json").exists()
    summary = (outdir / "campaign_summary.csv").read_text(encoding="utf-8")
    assert "failed" in summary
    assert "ok" not in summary


def test_binding_change_between_cases_aborts_before_second_solver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    generated, completed, _ = _exercise_authorized_case_loop(
        tmp_path, monkeypatch, [True, True, False]
    )
    assert len(generated) == 1
    assert completed == generated


def test_historical_drift_during_fake_case_blocks_campaign_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = ROOT / "examples/external_campaign_3d_w100_pybullet_sqp_exact.json"
    config = load_config(config_path)
    case = expand_campaign(config)[12]
    outdir = tmp_path / "authorized-finalization"
    historical = tmp_path / "protected-historical.bin"
    historical.write_bytes(b"before")
    import external_postprocess.gate_e_authorization as auth_module

    monkeypatch.setattr(
        auth_module,
        "validate_authorized_runtime_binding",
        lambda **kwargs: {
            "production_source_bundle_sha256": "a" * 64,
            "worker_probe_fingerprint_sha256": "b" * 64,
        },
    )

    def fake_generate(config, case, sample, case_dir, **kwargs):
        assert kwargs["write_completion"] is False
        (case_dir / "audit").mkdir(parents=True)
        historical.write_bytes(b"changed-during-case")
        return {"case_id": case.case_id, "status": "ok", "seed": case.seed}

    def final_inventory_check(**kwargs):
        assert historical.read_bytes() == b"changed-during-case"
        raise GateEAuthorizationError("protected historical case changed during campaign")

    monkeypatch.setattr(auth_module, "verify_authorized_historical_inventory", final_inventory_check)
    monkeypatch.setattr(cli_module, "sample_case", lambda *args: object())
    monkeypatch.setattr(cli_module, "generate_case", fake_generate)
    monkeypatch.setattr(cli_module, "_write_completion_record", lambda *args: None)
    args = SimpleNamespace(
        overwrite=False,
        resume=False,
        no_previews=True,
        continue_on_error=True,
        config=str(config_path),
    )

    with pytest.raises(cli_module.ExternalPostprocessError, match="Inventario histórico"):
        cli_module._generate_campaign_prevalidated(
            args=args,
            config=config,
            all_cases=(case,),
            selected=(case,),
            outdir=outdir,
            production_access={"mode": "authorized_campaign"},
        )

    assert not (outdir / "campaign_manifest.json").exists()


def test_runtime_allows_global_summary_to_evolve_but_not_a_protected_byte(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _fixture_repository(tmp_path, monkeypatch)
    _issue(paths)
    (paths["campaign"] / "campaign_summary.csv").write_text(
        "case_id,status\nNEW,ok\n", encoding="utf-8"
    )
    assert _validate(paths)["runtime_inventory_verification"]["valid"] is True

    target = paths["campaign"] / "cases" / PROTECTED_CASE_IDS[0] / "artifact.bin"
    target.write_bytes(b"changed")
    with pytest.raises(GateEAuthorizationError, match="protected historical case changed"):
        _validate(paths)


def test_light_final_inventory_check_detects_historical_byte_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _fixture_repository(tmp_path, monkeypatch)
    authorization = _issue(paths)
    assert verify_authorized_historical_inventory(
        authorization=authorization,
        repository_root=paths["repository"],
        campaign_outdir=paths["campaign"],
    )["valid"] is True
    target = paths["campaign"] / "cases" / PROTECTED_CASE_IDS[-1] / "artifact.bin"
    target.write_bytes(b"changed-during-campaign")
    with pytest.raises(GateEAuthorizationError, match="changed during campaign"):
        verify_authorized_historical_inventory(
            authorization=authorization,
            repository_root=paths["repository"],
            campaign_outdir=paths["campaign"],
        )


@pytest.mark.parametrize("target", ("authorization", "config", "gate_e", "inventory"))
def test_runtime_fails_closed_when_authorized_input_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    paths = _fixture_repository(tmp_path, monkeypatch)
    _issue(paths)
    path = paths[target]
    if target == "authorization":
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["campaign_execution_allowed"] = False
        _write_json(path, payload)
    else:
        path.write_bytes(path.read_bytes() + b" \n")
    with pytest.raises(GateEAuthorizationError):
        _validate(paths)


def test_issuer_refuses_canary_evidence_that_claims_campaign_permission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _fixture_repository(tmp_path, monkeypatch)
    import external_postprocess.gate_e_authorization as module

    invalid = _gate_e()
    invalid["campaign_execution_allowed"] = True
    monkeypatch.setattr(module, "_reaudit_gate_e", lambda *args, **kwargs: invalid)
    with pytest.raises(GateEAuthorizationError, match="unexpectedly authorizes"):
        _issue(paths)
    assert not paths["authorization"].exists()


def test_issuer_rejects_any_uninventoried_case_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _fixture_repository(tmp_path, monkeypatch)
    extra = paths["campaign"] / "cases/CA4_A3_G4_R03"
    extra.mkdir(parents=True)
    (extra / "unknown.bin").write_bytes(b"must not be mixed")

    with pytest.raises(GateEAuthorizationError, match="exactly the protected"):
        _issue(paths)
    assert not paths["authorization"].exists()


def test_gate_d_reaudit_ignores_no_paths_declared_by_the_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    import external_postprocess.gate_e_authorization as auth_module
    from external_postprocess.packing import gate_d_summary

    called = False

    def forbidden(*args, **kwargs):
        nonlocal called
        called = True
        return {}

    monkeypatch.setattr(gate_d_summary, "audit_gate_d_evidence", forbidden)
    forged = {
        "gate_c_summary": str(repository / "forged/gate_c_summary.json"),
        "gate_d_root": str(repository / "output/packing_research/gate_d"),
    }
    with pytest.raises(GateEAuthorizationError, match="must be exactly"):
        auth_module._reaudit_gate_d(repository, forged, persist=False)
    assert called is False


def test_production_resume_requires_completion_digest_and_semantic_placement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(
        ROOT / "examples/external_campaign_3d_w100_pybullet_sqp_exact.json"
    )
    case = next(
        item for item in expand_campaign(config) if item.case_id == "CA2_A2_G1_R01"
    )
    outdir = tmp_path / "campaign"
    case_dir = outdir / "cases" / case.case_id
    audit = case_dir / "audit"
    audit.mkdir(parents=True)
    for name in (
        "Input_nodos.txt",
        "input_elements.txt",
        "Input_caras.txt",
        "Input_aristas.txt",
    ):
        (case_dir / name).write_text(f"{name}\n", encoding="utf-8")
    (audit / "sampled_inclusions.csv").write_text("particle_id\n", encoding="utf-8")
    _write_json(
        audit / "resolved_config.json",
        {**config.to_dict(), "case": case.to_dict(), "sample_report": {}},
    )
    placement = {
        "success": True,
        "final_uniform_scale": 1.0,
        "contact_count": 0,
        "wall_contact_count": 0,
        "sum_delta_squared": 0.0,
        "maximum_penetration": 0.0,
    }
    _write_json(audit / "placement_report.json", placement)
    _write_json(audit / "topology_report.json", {"valid": True})
    _write_json(
        audit / "validation_report.json",
        {
            "valid": True,
            "geometry": {"valid": True},
            "topology": {"valid": True},
            "files": {"valid": True},
        },
    )
    _write_json(audit / "roundtrip_report.json", {"valid": True})
    row: dict[str, object] = {
        "case_id": case.case_id,
        "status": "ok",
        "seed": case.seed,
        "placement_backend": "pybullet_sqp_exact",
        "final_uniform_scale": 1.0,
        "contact_count": 0,
        "wall_contact_count": 0,
        "sum_delta_squared": 0.0,
        "maximum_penetration": 0.0,
    }

    def exact_zero(report: dict[str, object]) -> None:
        if report["contact_count"] != 0:
            raise ValidationError("contact_count")

    monkeypatch.setattr(cli_module, "_validate_pybullet_sqp_exact_report", exact_zero)
    cli_module._write_completion_record(
        case_dir, row, "pybullet_sqp_exact", config, case
    )
    persisted_row = cli_module._summary_row_payload(row)
    assert cli_module._valid_resumable_case(
        outdir=outdir, row=persisted_row, config=config, case=case
    )

    placement["contact_count"] = 1
    row["contact_count"] = 1
    _write_json(audit / "placement_report.json", placement)
    # Ni siquiera un resumen de finalización recalculado internamente puede
    # eludir la revalidación del contrato final de producción.
    cli_module._write_completion_record(
        case_dir, row, "pybullet_sqp_exact", config, case
    )
    assert not cli_module._valid_resumable_case(
        outdir=outdir,
        row=cli_module._summary_row_payload(row),
        config=config,
        case=case,
    )


def test_production_cli_gate_blocks_campaign_resume_limit_existing_and_overwrite(
    tmp_path: Path,
) -> None:
    config = ROOT / "examples/external_campaign_3d_w100_pybullet_sqp_exact.json"
    parser = cli_module.build_parser()
    commands = (
        ["generate-campaign", "--config", str(config), "--outdir", str(tmp_path / "full")],
        ["generate-campaign", "--config", str(config), "--outdir", str(tmp_path / "resume"), "--case", "CA2_A2_G1_R01", "--resume"],
        ["generate-campaign", "--config", str(config), "--outdir", str(tmp_path / "limit"), "--limit", "1"],
        ["generate-campaign", "--config", str(config), "--outdir", str(tmp_path / "overwrite"), "--case", "CA2_A2_G1_R01", "--overwrite"],
    )
    for command in commands:
        args = parser.parse_args(command)
        with pytest.raises(cli_module.ExternalPostprocessError):
            cli_module.generate_campaign_command(args)

    existing = tmp_path / "existing"
    existing.mkdir()
    args = parser.parse_args(
        ["generate-campaign", "--config", str(config), "--outdir", str(existing), "--case", "CA2_A2_G1_R01"]
    )
    with pytest.raises(cli_module.ExternalPostprocessError, match="outdir nuevo"):
        cli_module.generate_campaign_command(args)


def test_every_legacy_write_path_rejects_the_official_campaign_tree() -> None:
    official = ROOT / "output/external_campaign_3d_w100"
    parser = cli_module.build_parser()
    legacy = parser.parse_args(
        [
            "generate-campaign",
            "--config",
            str(ROOT / "examples/external_campaign_3d_w100.json"),
            "--outdir",
            str(official),
            "--resume",
        ]
    )
    with pytest.raises(cli_module.ExternalPostprocessError, match="protegidos"):
        cli_module.generate_campaign_command(legacy)

    protected_case = official / "cases" / PROTECTED_CASE_IDS[0]
    export = parser.parse_args(
        [
            "export-existing",
            "--result-dir",
            str(ROOT / "does-not-matter"),
            "--config",
            str(ROOT / "does-not-matter.json"),
            "--outdir",
            str(protected_case),
            "--overwrite",
        ]
    )
    with pytest.raises(cli_module.ExternalPostprocessError, match="árbol oficial"):
        cli_module.export_existing_command(export)


def test_production_cli_allows_only_fresh_explicit_canary_before_sampling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = ROOT / "examples/external_campaign_3d_w100_pybullet_sqp_exact.json"
    parser = cli_module.build_parser()
    outdir = (
        ROOT
        / "output/packing_research/gate_e/cli_canaries"
        / "CA2_A2_G1_R01_run99"
    )
    assert not outdir.exists()
    args = parser.parse_args(
        ["generate-campaign", "--config", str(config), "--outdir", str(outdir), "--case", "CA2_A2_G1_R01"]
    )

    class ReachedSampling(RuntimeError):
        pass

    monkeypatch.setattr(
        cli_module, "sample_case", lambda *args: (_ for _ in ()).throw(ReachedSampling())
    )
    with pytest.raises(ReachedSampling):
        cli_module.generate_campaign_command(args)


def test_irregular_exact_backend_allows_final_gate_a_canary_and_rejects_invalid_authorization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = (
        ROOT
        / "examples/external_campaign_irregular_3d_w100_pybullet_sqp_exact.json"
    )
    parser = cli_module.build_parser()
    outdir = (
        ROOT
        / CANARY_ROOT_RELATIVE
        / "CA2_A2_G1_R01_run99"
    )
    assert not outdir.exists()
    args = parser.parse_args(
        [
            "generate-campaign",
            "--config",
            str(config),
            "--outdir",
            str(outdir),
            "--case",
            "CA2_A2_G1_R01",
        ]
    )

    class ReachedSampling(RuntimeError):
        pass

    monkeypatch.setattr(
        cli_module,
        "sample_case",
        lambda *args: (_ for _ in ()).throw(ReachedSampling()),
    )
    with pytest.raises(ReachedSampling):
        cli_module.generate_campaign_command(args)

    full = parser.parse_args(
        [
            "generate-campaign",
            "--config",
            str(config),
            "--outdir",
            str(ROOT.joinpath(*OFFICIAL_CAMPAIGN_RELATIVE.parts)),
            "--resume",
            "--authorization",
            str(ROOT / "not-issued.json"),
        ]
    )
    with pytest.raises(
        cli_module.ExternalPostprocessError,
        match="Autorización irregular de Puerta E rechazada",
    ):
        cli_module.generate_campaign_command(full)


def test_isolated_canary_path_rejects_official_descendants_traversal_and_symlink(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    approved = repository / "output/packing_research/gate_e/cli_canaries"
    official = repository / "output/external_campaign_3d_w100"
    approved.mkdir(parents=True)
    official.mkdir(parents=True)
    case_id = "CA2_A2_G1_R01"

    valid = approved / f"{case_id}_run01"
    assert cli_module._isolated_canary_path_allowed(
        repository=repository,
        requested_outdir=valid,
        resolved_outdir=valid.resolve(),
        case_id=case_id,
    )

    historical_child = official / "cases/CA1_A2_G1_R01/new"
    assert not cli_module._isolated_canary_path_allowed(
        repository=repository,
        requested_outdir=historical_child,
        resolved_outdir=historical_child.resolve(),
        case_id=case_id,
    )
    traversal = approved / ".." / ".." / ".." / "external_campaign_3d_w100" / "new"
    assert not cli_module._isolated_canary_path_allowed(
        repository=repository,
        requested_outdir=traversal,
        resolved_outdir=traversal.resolve(),
        case_id=case_id,
    )

    approved.rmdir()
    approved.symlink_to(official, target_is_directory=True)
    through_symlink = approved / f"{case_id}_run02"
    assert not cli_module._isolated_canary_path_allowed(
        repository=repository,
        requested_outdir=through_symlink,
        resolved_outdir=through_symlink.resolve(),
        case_id=case_id,
    )


def test_production_benchmark_requires_exact_fresh_whitelisted_canary_path(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    config = repository / "examples/external_campaign_3d_w100_pybullet_sqp_exact.json"
    config.parent.mkdir(parents=True)
    shutil.copyfile(
        ROOT / "examples/external_campaign_3d_w100_pybullet_sqp_exact.json", config
    )
    approved = repository / "output/packing_research/gate_e/canaries"
    approved.mkdir(parents=True)
    official = repository / "output/external_campaign_3d_w100"
    official.mkdir(parents=True)
    run_id = "CA2_A2_G1_R01_run02"

    valid = approved / run_id
    assert benchmark_module._approved_production_outdir(
        repository_root=repository,
        config_path=config,
        case_id="CA2_A2_G1_R01",
        outdir=valid,
    ) == valid

    for unsafe in (
        official,
        official / "cases/CA1_A2_G1_R01/new",
        repository / "output",
        approved / "not_whitelisted",
    ):
        with pytest.raises(benchmark_module.PackingBenchmarkError):
            benchmark_module._approved_production_outdir(
                repository_root=repository,
                config_path=config,
                case_id="CA2_A2_G1_R01",
                outdir=unsafe,
            )

    valid.mkdir()
    (valid / "report.json").write_text("existing\n", encoding="utf-8")
    with pytest.raises(benchmark_module.PackingBenchmarkError, match="fresh"):
        benchmark_module._approved_production_outdir(
            repository_root=repository,
            config_path=config,
            case_id="CA2_A2_G1_R01",
            outdir=valid,
        )
    shutil.rmtree(valid)

    approved.rmdir()
    approved.symlink_to(official, target_is_directory=True)
    with pytest.raises(benchmark_module.PackingBenchmarkError, match="symlink"):
        benchmark_module._approved_production_outdir(
            repository_root=repository,
            config_path=config,
            case_id="CA2_A2_G1_R01",
            outdir=approved / run_id,
        )


def test_benchmark_rejects_official_tree_for_every_backend_before_solver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    official = ROOT / "output/external_campaign_3d_w100"
    monkeypatch.setattr(
        benchmark_module,
        "_load_solver",
        lambda: (_ for _ in ()).throw(AssertionError("solver must not load")),
    )
    with pytest.raises(benchmark_module.PackingBenchmarkError, match="official"):
        benchmark_module.run_benchmark(
            config_path=ROOT / "examples/external_campaign_3d_w100.json",
            case_id="CA2_A2_G1_R01",
            backend_name="legacy_growth",
            outdir=official / "cases" / PROTECTED_CASE_IDS[0] / "nested",
        )


def test_authorized_campaign_lock_is_exclusive(tmp_path: Path) -> None:
    outdir = tmp_path / "campaign"
    outdir.mkdir()
    with cli_module._campaign_execution_lock(outdir, enabled=True):
        with pytest.raises(cli_module.ExternalPostprocessError, match="lock exclusivo"):
            with cli_module._campaign_execution_lock(outdir, enabled=True):
                pass
    with cli_module._campaign_execution_lock(outdir, enabled=True):
        pass


@pytest.mark.parametrize("command", ("run", "start"))
def test_server_launcher_requires_authorization_before_run_or_start(
    tmp_path: Path, command: str
) -> None:
    missing = tmp_path / "missing-authorization.json"
    completed = subprocess.run(
        [str(ROOT / "scripts/run_external_campaign_3d_server.sh"), command],
        cwd=ROOT,
        env={
            "PATH": "/usr/bin:/bin",
            "CAMPAIGN_PYTHON": "/usr/bin/true",
            "CAMPAIGN_AUTHORIZATION": str(missing),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 2
    assert "Puerta E cerrada" in completed.stderr
    assert not (tmp_path / "runtime").exists()


def _copy_launcher(tmp_path: Path) -> tuple[Path, Path]:
    project = tmp_path / "launcher-project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    launcher = scripts / "run_external_campaign_3d_server.sh"
    shutil.copy2(ROOT / "scripts/run_external_campaign_3d_server.sh", launcher)
    return project, launcher


def test_server_launcher_rejects_runtime_inside_historical_tree_before_write(
    tmp_path: Path,
) -> None:
    project, launcher = _copy_launcher(tmp_path)
    historical = project / "output/external_campaign_3d_w100"
    historical.mkdir(parents=True)
    protected = historical / "protected.bin"
    protected.write_bytes(b"historical")

    completed = subprocess.run(
        [str(launcher), "status"],
        env={
            "PATH": "/usr/bin:/bin",
            "CAMPAIGN_RUNTIME_DIR": str(historical),
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 2
    assert "Runtime rechazado" in completed.stderr
    assert protected.read_bytes() == b"historical"


def test_server_launcher_rejects_log_symlink_without_touching_target(
    tmp_path: Path,
) -> None:
    project, launcher = _copy_launcher(tmp_path)
    runtime = project / ".campaign_runtime"
    runtime.mkdir()
    protected = tmp_path / "protected-summary.csv"
    protected.write_bytes(b"protected-summary")
    (runtime / "external_campaign_3d.log").symlink_to(protected)

    completed = subprocess.run(
        [str(launcher), "status"],
        env={"PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 2
    assert "enlace simbólico" in completed.stderr
    assert protected.read_bytes() == b"protected-summary"


def test_campaign_manifest_symlink_aborts_before_sampling_or_solver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(ROOT / "examples/external_campaign.json")
    case = expand_campaign(config)[0]
    outdir = tmp_path / "campaign"
    outdir.mkdir()
    protected = tmp_path / "protected-artifact.bin"
    protected.write_bytes(b"protected")
    (outdir / "campaign_manifest.json").symlink_to(protected)
    args = SimpleNamespace(
        overwrite=False,
        resume=False,
        no_previews=True,
        continue_on_error=False,
        config=str(ROOT / "examples/external_campaign.json"),
    )
    monkeypatch.setattr(
        cli_module,
        "sample_case",
        lambda *args: (_ for _ in ()).throw(AssertionError("must not sample")),
    )
    monkeypatch.setattr(
        cli_module,
        "generate_case",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must not solve")),
    )

    with pytest.raises(cli_module.ExternalPostprocessError, match="manifiesto.*simbólico"):
        cli_module._generate_campaign_prevalidated(
            args=args,
            config=config,
            all_cases=(case,),
            selected=(case,),
            outdir=outdir,
            production_access=None,
        )

    assert protected.read_bytes() == b"protected"


def test_resume_rejects_audit_symlink_before_clean_or_solver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = ROOT / "examples/external_campaign.json"
    config = load_config(config_path)
    case = expand_campaign(config)[0]
    outdir = tmp_path / "campaign"
    case_dir = outdir / "cases" / case.case_id
    case_dir.mkdir(parents=True)
    protected_audit = tmp_path / "protected-audit"
    protected_audit.mkdir()
    protected = protected_audit / "placement_report.json"
    protected.write_bytes(b"protected-placement")
    (case_dir / "audit").symlink_to(protected_audit, target_is_directory=True)
    (outdir / "campaign_summary.csv").write_text(
        "case_id,status,seed\n"
        f"{case.case_id},ok,{case.seed}\n",
        encoding="utf-8",
    )
    args = SimpleNamespace(
        overwrite=False,
        resume=True,
        no_previews=True,
        continue_on_error=False,
        config=str(config_path),
    )
    monkeypatch.setattr(cli_module, "sample_case", lambda *args: object())
    monkeypatch.setattr(
        cli_module,
        "generate_case",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must not solve")),
    )

    with pytest.raises(cli_module.ExternalPostprocessError, match="simbólico"):
        cli_module._generate_campaign_prevalidated(
            args=args,
            config=config,
            all_cases=(case,),
            selected=(case,),
            outdir=outdir,
            production_access=None,
        )

    assert protected.read_bytes() == b"protected-placement"


def test_authorized_protected_case_is_reused_without_generate_or_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = ROOT / "examples/external_campaign_3d_w100_pybullet_sqp_exact.json"
    config = load_config(config_path)
    outdir = tmp_path / "official"
    outdir.mkdir()
    case_id = PROTECTED_CASE_IDS[0]
    case = next(item for item in expand_campaign(config) if item.case_id == case_id)
    args = SimpleNamespace(
        overwrite=False,
        resume=True,
        no_previews=True,
        continue_on_error=False,
        config=str(config_path),
    )

    protected_row = {"case_id": case_id, "status": "ok", "seed": "historical"}
    import external_postprocess.gate_e_authorization as auth_module

    monkeypatch.setattr(
        auth_module,
        "verify_authorized_historical_inventory",
        lambda **kwargs: {"valid": True},
    )
    monkeypatch.setattr(cli_module, "sample_case", lambda *args: object())
    monkeypatch.setattr(
        cli_module, "_load_resumable_rows", lambda *args, **kwargs: {}
    )
    monkeypatch.setattr(
        cli_module,
        "generate_case",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must not generate")),
    )
    monkeypatch.setattr(
        cli_module,
        "_clean_known_outputs",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must not clean")),
    )

    assert cli_module._generate_campaign_prevalidated(
        args=args,
        config=config,
        all_cases=(case,),
        selected=(case,),
        outdir=outdir,
        production_access={
            "mode": "authorized_campaign",
            "campaign_execution_allowed": True,
            "authorization_file_sha256": "c" * 64,
            "protected_case_ids": list(PROTECTED_CASE_IDS),
            "protected_case_rows": [protected_row],
        },
    ) == 0
    manifest = json.loads((outdir / "campaign_manifest.json").read_text())
    assert manifest["gate_e_execution"]["provenance"] == (
        "mixed_preserved_historical_and_pybullet_sqp_exact"
    )
    assert manifest["gate_e_execution"]["protected_case_ids"] == list(
        PROTECTED_CASE_IDS
    )


@pytest.mark.parametrize(
    "extra",
    (
        ("--case", "CA1_A2_G1_R01", "--resume"),
        ("--limit", "1", "--resume"),
        (),
    ),
)
def test_authorization_rejects_partial_or_non_resume_official_selection_before_write(
    tmp_path: Path, extra: tuple[str, ...]
) -> None:
    config = ROOT / "examples/external_campaign_3d_w100_pybullet_sqp_exact.json"
    official = ROOT / "output/external_campaign_3d_w100"
    summary = official / "campaign_summary.csv"
    before = summary.read_bytes() if summary.is_file() else None
    parser = cli_module.build_parser()
    args = parser.parse_args(
        [
            "generate-campaign",
            "--config",
            str(config),
            "--outdir",
            str(official),
            "--authorization",
            str(tmp_path / "permit.json"),
            *extra,
        ]
    )

    with pytest.raises(cli_module.ExternalPostprocessError, match="selección productiva completa"):
        cli_module.generate_campaign_command(args)

    assert (summary.read_bytes() if summary.is_file() else None) == before
