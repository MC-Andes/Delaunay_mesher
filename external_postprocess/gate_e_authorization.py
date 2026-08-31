"""Autorización con rechazo seguro para la campaña productiva 3D.

Este módulo está separado de todos los solucionadores y bucles de campaña. Solo
puede emitir un permiso tras volver a auditar las Puertas D y E y verificar el
inventario byte a byte de los doce casos históricos. La CLI consume el resultado
como precondición inmutable; no puede usar este módulo para generar casos ni
reparar evidencia.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
from typing import Any, Mapping, Sequence

from .campaign import expand_campaign
from .campaign_protection import (
    CampaignProtectionError,
    verify_campaign_inventory,
)
from .config import load_config
from .packing.pybullet_sqp_exact import BACKEND_ALGORITHM_VERSION


FORMAT_VERSION = 1
BACKEND = "pybullet_sqp_exact"
PRODUCTION_CONFIG_RELATIVE = PurePosixPath(
    "examples/external_campaign_3d_w100_pybullet_sqp_exact.json"
)
PRODUCTION_CONFIG_SHA256 = (
    "709206cc95ab9e416f9410211024bac2329200b21994461b7e50c99f95d968d1"
)
OFFICIAL_CAMPAIGN_RELATIVE = PurePosixPath("output/external_campaign_3d_w100")
GATE_D_SUMMARY_RELATIVE = PurePosixPath(
    "output/packing_research/gate_d/gate_d_summary.json"
)
GATE_C_SUMMARY_RELATIVE = PurePosixPath(
    "output/packing_research/gate_c/gate_c_summary.json"
)
GATE_D_ROOT_RELATIVE = PurePosixPath("output/packing_research/gate_d")
GATE_E_ROOT_RELATIVE = PurePosixPath("output/packing_research/gate_e")
GATE_E_SUMMARY_RELATIVE = GATE_E_ROOT_RELATIVE / "gate_e_summary.json"
HISTORICAL_INVENTORY_RELATIVE = (
    GATE_E_ROOT_RELATIVE / "historical_12_inventory.json"
)
AUTHORIZATION_RELATIVE = GATE_E_ROOT_RELATIVE / "gate_e_authorization.json"

PROTECTED_CASE_IDS = tuple(
    f"CA1_A2_G{gradation}_R{replicate:02d}"
    for gradation in range(1, 5)
    for replicate in range(1, 4)
)
EXPECTED_CANARY_RUNS = (
    "CA2_A2_G1_R01_run02",
    "CA2_A2_G1_R01_run03",
    "CA4_A2_G1_R02_run01",
    "CA4_A2_G4_R03_run01",
    "CA1_A2_G2_R01_run01",
    "CA2_A2_G3_R02_run01",
    "CA3_A2_G2_R03_run01",
    "CA4_A1_G2_R01_run01",
    "CA4_A3_G3_R03_run01",
)


class GateEAuthorizationError(ValueError):
    """Indica que la evidencia de autorización está incompleta o cambió."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise GateEAuthorizationError(f"required regular file is unavailable: {path}")
    return _sha256_bytes(path.read_bytes())


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise GateEAuthorizationError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _read_json_and_hash(path: Path) -> tuple[dict[str, Any], str]:
    if path.is_symlink() or not path.is_file():
        raise GateEAuthorizationError(f"required JSON file is unavailable: {path}")
    try:
        raw = path.read_bytes()
        value = json.loads(raw, object_pairs_hook=_strict_object)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GateEAuthorizationError(f"cannot read JSON evidence {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise GateEAuthorizationError(f"JSON evidence must be an object: {path}")
    return value, _sha256_bytes(raw)


def _repository(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_symlink():
        raise GateEAuthorizationError("repository root must not be a symlink")
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise GateEAuthorizationError(f"repository root is unavailable: {candidate}") from exc
    if not resolved.is_dir():
        raise GateEAuthorizationError(f"repository root is not a directory: {resolved}")
    return resolved


def _exact_repository_path(
    repository: Path,
    supplied: str | Path,
    expected_relative: PurePosixPath,
    *,
    label: str,
) -> Path:
    expected_lexical = repository.joinpath(*expected_relative.parts)
    candidate = Path(supplied).expanduser()
    lexical = Path(
        os.path.abspath(
            os.fspath(candidate if candidate.is_absolute() else repository / candidate)
        )
    )
    if lexical != expected_lexical:
        raise GateEAuthorizationError(
            f"{label} must be exactly {expected_lexical}, got {lexical}"
        )
    current = lexical
    while current != repository:
        if current.is_symlink():
            raise GateEAuthorizationError(f"symlink is forbidden in {label}: {current}")
        current = current.parent
    if current != repository:
        raise GateEAuthorizationError(f"{label} escapes the repository")
    return lexical.resolve(strict=False)


def _relative(repository: Path, path: Path) -> str:
    try:
        return path.resolve(strict=False).relative_to(repository).as_posix()
    except ValueError as exc:
        raise GateEAuthorizationError(f"path escapes repository: {path}") from exc


def _canonical_payload_sha256(payload: Mapping[str, Any]) -> str:
    unsigned = dict(payload)
    unsigned.pop("authorization_payload_sha256", None)
    encoded = json.dumps(
        unsigned, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("ascii")
    return _sha256_bytes(encoded)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    if path.is_symlink():
        raise GateEAuthorizationError(f"authorization destination is a symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    parent = path.parent.resolve(strict=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        try:
            parent_descriptor = os.open(parent, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(parent_descriptor)
        finally:
            os.close(parent_descriptor)
    except BaseException:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise


def _source_bundle(repository: Path) -> dict[str, Any]:
    """Calcula el hash del código, lanzador y configuración productiva."""

    source_root = repository / "external_postprocess"
    paths = sorted(path for path in source_root.rglob("*.py") if path.is_file())
    paths.extend(
        (
            repository.joinpath(*PRODUCTION_CONFIG_RELATIVE.parts),
            repository / "requirements.txt",
            repository / "scripts" / "run_external_campaign_3d_server.sh",
        )
    )
    entries: list[dict[str, str]] = []
    for path in sorted(set(paths)):
        entries.append({"path": _relative(repository, path), "sha256": _sha256_file(path)})
    encoded = json.dumps(
        entries, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("ascii")
    return {
        "hash_algorithm": "sha256",
        "file_count": len(entries),
        "files": entries,
        "bundle_sha256": _sha256_bytes(encoded),
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GateEAuthorizationError(message)


def _validate_production_config(path: Path) -> None:
    _require(
        _sha256_file(path) == PRODUCTION_CONFIG_SHA256,
        "production configuration SHA-256 is not approved",
    )
    config = load_config(path)
    _require(config.dimension == 3, "production configuration is not 3-D")
    _require(
        config.placement.get("backend") == BACKEND,
        "production configuration does not select pybullet_sqp_exact",
    )
    cases = expand_campaign(config)
    _require(len(cases) == 72, "production configuration does not expand to 72 cases")


def _validate_gate_d(report: Mapping[str, Any]) -> None:
    from .packing.gate_d_summary import CANONICAL_CONFIG_SHA256, GATE_D_CASES

    _require(report.get("gate") == "D", "Gate-D report has the wrong gate")
    _require(report.get("success") is True, "Gate D did not pass")
    _require(report.get("reference_only") is True, "Gate D is not reference-only")
    _require(
        report.get("campaign_execution_allowed") is False,
        "Gate-D evidence unexpectedly authorizes a campaign",
    )
    _require(
        report.get("config_sha256") == CANONICAL_CONFIG_SHA256,
        "Gate-D canonical configuration hash changed",
    )
    _require(report.get("total_cases") == 18, "Gate-D total is not 18")
    _require(report.get("passed_cases") == 18, "Gate-D passed total is not 18")
    _require(
        report.get("expected_cases") == list(GATE_D_CASES),
        "Gate-D whitelist changed",
    )
    scale = report.get("uniform_scale_summary")
    _require(
        isinstance(scale, Mapping) and scale.get("classification_complete") is True,
        "Gate-D scale classification is incomplete",
    )
    _require(not report.get("errors"), "Gate-D report contains errors")


def _validate_gate_e(report: Mapping[str, Any]) -> None:
    _require(report.get("gate") == "E", "Gate-E report has the wrong gate")
    _require(report.get("success") is True, "Gate E canaries did not pass")
    _require(
        report.get("audit_scope") == "canary_evidence_only",
        "Gate-E audit scope changed",
    )
    _require(
        report.get("campaign_execution_allowed") is False,
        "canary evidence unexpectedly authorizes a campaign",
    )
    _require(
        report.get("campaign_authorization_requires_separate_decision") is True,
        "Gate-E canary evidence lost its separate-authorization interlock",
    )
    _require(report.get("config_sha256") == PRODUCTION_CONFIG_SHA256, "Gate-E config hash changed")
    _require(report.get("backend") == BACKEND, "Gate-E backend changed")
    _require(
        report.get("audit_source_bundle_stable") is True,
        "Gate-E source bundle changed during its audit",
    )
    _require(report.get("expected_runs") == list(EXPECTED_CANARY_RUNS), "Gate-E run whitelist changed")
    _require(report.get("total_runs") == len(EXPECTED_CANARY_RUNS), "Gate-E run total changed")
    _require(report.get("passed_runs") == len(EXPECTED_CANARY_RUNS), "Gate-E passed total is incomplete")
    coverage = report.get("coverage")
    _require(
        isinstance(coverage, Mapping) and coverage.get("valid") is True,
        "Gate-E coverage is incomplete",
    )
    reproducibility = report.get("reproducibility")
    _require(
        isinstance(reproducibility, Mapping)
        and reproducibility.get("all_match") is True
        and reproducibility.get("execution_export_match") is True,
        "Gate-E reproducibility failed",
    )
    runs = report.get("runs")
    _require(isinstance(runs, list), "Gate-E run audits are missing")
    _require(
        [entry.get("run_id") for entry in runs if isinstance(entry, Mapping)]
        == list(EXPECTED_CANARY_RUNS),
        "Gate-E audited run order or membership changed",
    )
    dependency = report.get("dependency_environment_summary")
    _require(isinstance(dependency, Mapping), "Gate-E dependency summary is missing")
    _require(
        dependency.get("expected_run_count") == len(EXPECTED_CANARY_RUNS)
        and dependency.get("audited_run_count") == len(EXPECTED_CANARY_RUNS),
        "Gate-E dependency run counts are incomplete",
    )
    _require(dependency.get("consistent") is True, "Gate-E dependency environments differ")
    _require(
        dependency.get("authorization_binding_required") is True,
        "Gate-E dependency environment does not require authorization binding",
    )
    fingerprints = dependency.get("fingerprints_by_run")
    unique = dependency.get("unique_fingerprints")
    _require(
        isinstance(fingerprints, Mapping)
        and set(fingerprints) == set(EXPECTED_CANARY_RUNS),
        "Gate-E dependency fingerprints do not cover the exact run whitelist",
    )
    _require(
        isinstance(unique, list)
        and len(unique) == 1
        and isinstance(unique[0], str)
        and len(unique[0]) == 64
        and set(fingerprints.values()) == {unique[0]},
        "Gate-E dependency fingerprints are not one consistent SHA-256",
    )
    execution_hashes = dependency.get("execution_source_hashes_by_run")
    _require(
        isinstance(execution_hashes, Mapping)
        and set(execution_hashes) == set(EXPECTED_CANARY_RUNS),
        "Gate-E execution source hashes do not cover the exact run whitelist",
    )
    source = dependency.get("production_source_bundle")
    _require(isinstance(source, Mapping), "Gate-E production source bundle is missing")
    source_digest = source.get("bundle_sha256")
    _require(
        dependency.get("authorization_binding_required") is True
        and dependency.get("execution_source_consistent") is True
        and isinstance(source_digest, str)
        and len(source_digest) == 64
        and dependency.get("unique_execution_source_hashes") == [source_digest]
        and set(execution_hashes.values()) == {source_digest},
        "Gate-E execution-time production source bundle is not current and consistent",
    )
    files = source.get("files")
    _require(
        source.get("format_version") == 1
        and source.get("hash_algorithm") == "sha256"
        and source.get("scope")
        == "external_postprocess_python_requirements_and_production_config"
        and source.get("config_path") == PRODUCTION_CONFIG_RELATIVE.as_posix()
        and source.get("config_sha256") == PRODUCTION_CONFIG_SHA256
        and isinstance(files, list)
        and source.get("file_count") == len(files)
        and len(files) > 0,
        "Gate-E production source inventory is incomplete",
    )
    source_paths: list[str] = []
    for entry in files:
        _require(isinstance(entry, Mapping), "Gate-E source inventory entry is invalid")
        path = entry.get("path")
        size = entry.get("size_bytes")
        digest = entry.get("sha256")
        _require(
            isinstance(path, str)
            and path
            and not PurePosixPath(path).is_absolute()
            and ".." not in PurePosixPath(path).parts
            and isinstance(size, int)
            and not isinstance(size, bool)
            and size >= 0
            and isinstance(digest, str)
            and len(digest) == 64,
            "Gate-E source inventory metadata is invalid",
        )
        source_paths.append(path)
    _require(
        source_paths == sorted(set(source_paths)),
        "Gate-E source inventory paths are not unique and sorted",
    )
    worker_probe = report.get("worker_probe")
    _require(
        isinstance(worker_probe, Mapping)
        and worker_probe.get("valid") is True
        and worker_probe.get("matches_canary_reports") is True
        and isinstance(worker_probe.get("fingerprint_sha256"), str)
        and len(worker_probe["fingerprint_sha256"]) == 64,
        "Gate-E live worker probe is invalid or differs from canary reports",
    )
    _require(
        set(worker_probe)
        == {
            "valid",
            "controller",
            "pybullet",
            "sqp",
            "fingerprint_sha256",
            "matches_canary_reports",
        },
        "Gate-E live worker probe key whitelist changed",
    )
    expected_probe_keys = {
        "controller": {"python", "executable", "numpy"},
        "pybullet": {
            "worker_python",
            "worker_executable",
            "pybullet_distribution",
            "pybullet_api_version",
        },
        "sqp": {
            "worker_python",
            "worker_executable",
            "numpy",
            "osqp_distribution",
            "osqp_module_version",
        },
    }
    for section, expected_keys in expected_probe_keys.items():
        payload = worker_probe.get(section)
        _require(
            isinstance(payload, Mapping) and set(payload) == expected_keys,
            f"Gate-E live worker probe {section} fields changed",
        )
        _require(
            all(
                not isinstance(value, bool)
                and value is not None
                and bool(str(value).strip())
                for value in payload.values()
            ),
            f"Gate-E live worker probe {section} contains empty fields",
        )
    for entry in runs:
        environment = entry.get("dependency_environment")
        execution_export_digest = entry.get("execution_export_bundle_sha256")
        _require(
            isinstance(environment, Mapping)
            and environment.get("fingerprint_sha256")
            == fingerprints[entry["run_id"]],
            f"Gate-E dependency fingerprint differs in {entry.get('run_id')}",
        )
        _require(
            isinstance(execution_export_digest, str)
            and len(execution_export_digest) == 64,
            f"Gate-E execution export bundle is missing in {entry.get('run_id')}",
        )
    _require(not report.get("errors"), "Gate-E report contains errors")


def _gate_e_dependency_binding(report: Mapping[str, Any]) -> dict[str, Any]:
    dependency = report["dependency_environment_summary"]
    runs = report["runs"]
    return {
        "environment_fingerprint_sha256": dependency["unique_fingerprints"][0],
        "fingerprints_by_run": dict(dependency["fingerprints_by_run"]),
        "production_source_bundle": dict(dependency["production_source_bundle"]),
        "execution_source_hashes_by_run": dict(
            dependency["execution_source_hashes_by_run"]
        ),
        "worker_probe": dict(report["worker_probe"]),
        "execution_export_bundle_sha256_by_run": {
            entry["run_id"]: entry["execution_export_bundle_sha256"]
            for entry in runs
        },
        "backend_format_version": 1,
        "backend_algorithm_version": BACKEND_ALGORITHM_VERSION,
    }


def validate_authorized_runtime_binding(
    *,
    authorization: Mapping[str, Any],
    repository_root: str | Path,
    production_config: str | Path,
) -> dict[str, Any]:
    """Revalida solo los vínculos mutables durante una ejecución prolongada.

    No vuelve a auditar la evidencia de las Puertas D/E ni las exportaciones. La
    autorización completa lo hace una vez antes de adquirir el bloqueo. Esta
    comprobación ligera puede ejecutarse antes y después de cada caso nuevo para
    cerrar la ventana TOCTOU entre el código y el entorno virtual.
    """

    from .packing.gate_e_summary import probe_production_worker_environments
    from .packing_benchmark import production_source_bundle

    repository = _repository(repository_root)
    config_path = _exact_repository_path(
        repository,
        production_config,
        PRODUCTION_CONFIG_RELATIVE,
        label="production config",
    )
    _validate_production_config(config_path)
    expected = authorization.get("gate_e_dependency_binding")
    _require(
        isinstance(expected, Mapping),
        "authorization runtime dependency binding is missing",
    )
    expected_source = expected.get("production_source_bundle")
    expected_probe = expected.get("worker_probe")
    _require(
        isinstance(expected_source, Mapping),
        "authorized production source bundle is missing",
    )
    _require(
        isinstance(expected_probe, Mapping),
        "authorized worker probe is missing",
    )
    try:
        current_source = production_source_bundle(repository, config_path)
        current_probe = probe_production_worker_environments(
            repository, config_path
        )
    except (OSError, ValueError, RuntimeError) as exc:
        raise GateEAuthorizationError(
            f"cannot revalidate the authorized runtime binding: {exc}"
        ) from exc
    _require(
        dict(expected_source) == current_source,
        "production source bundle changed after Gate-E authorization",
    )
    expected_probe_core = {
        name: expected_probe.get(name)
        for name in ("valid", "controller", "pybullet", "sqp", "fingerprint_sha256")
    }
    _require(
        expected_probe.get("matches_canary_reports") is True,
        "authorized worker probe was not matched to canary reports",
    )
    _require(
        expected_probe_core == current_probe,
        "live worker environment changed after Gate-E authorization",
    )
    return {
        "production_source_bundle_sha256": current_source["bundle_sha256"],
        "worker_probe_fingerprint_sha256": current_probe["fingerprint_sha256"],
    }


def verify_authorized_historical_inventory(
    *,
    authorization: Mapping[str, Any],
    repository_root: str | Path,
    campaign_outdir: str | Path,
) -> dict[str, Any]:
    """Recomprueba al finalizar solo el inventario de los doce casos protegidos."""

    repository = _repository(repository_root)
    outdir = _exact_repository_path(
        repository,
        campaign_outdir,
        OFFICIAL_CAMPAIGN_RELATIVE,
        label="campaign outdir",
    )
    _require(
        authorization.get("protected_case_ids") == list(PROTECTED_CASE_IDS),
        "protected case whitelist changed before finalization",
    )
    record = authorization.get("historical_inventory")
    _require(
        isinstance(record, Mapping),
        "authorized historical inventory is missing before finalization",
    )
    inventory = _authorization_relative_path(
        repository,
        record.get("path"),
        HISTORICAL_INVENTORY_RELATIVE,
        label="historical inventory",
    )
    _require(
        record.get("sha256") == _sha256_file(inventory),
        "historical inventory file changed before finalization",
    )
    try:
        verification = verify_campaign_inventory(
            outdir,
            PROTECTED_CASE_IDS,
            inventory,
            verify_summary=False,
        )
    except CampaignProtectionError as exc:
        raise GateEAuthorizationError(
            f"protected historical case changed during campaign: {exc}"
        ) from exc
    _require(
        verification.get("valid") is True,
        "protected historical case changed during campaign",
    )
    return verification


def _reaudit_gate_d(
    repository: Path, persisted: Mapping[str, Any], *, persist: bool = True
) -> dict[str, Any]:
    from .packing.gate_d_summary import audit_gate_d_evidence

    gate_c_declared = persisted.get("gate_c_summary")
    gate_d_declared = persisted.get("gate_d_root")
    if not isinstance(gate_c_declared, str) or not isinstance(gate_d_declared, str):
        raise GateEAuthorizationError("Gate-D evidence paths are missing")
    gate_c = _exact_repository_path(
        repository,
        gate_c_declared,
        GATE_C_SUMMARY_RELATIVE,
        label="Gate-C summary declared by Gate D",
    )
    gate_d_root = _exact_repository_path(
        repository,
        gate_d_declared,
        GATE_D_ROOT_RELATIVE,
        label="Gate-D root declared by Gate D",
    )
    return audit_gate_d_evidence(
        repository, gate_c, gate_d_root, persist=persist
    )


def _reaudit_gate_e(
    repository: Path, gate_e_root: Path, *, persist: bool = True
) -> dict[str, Any]:
    from .packing.gate_e_summary import audit_gate_e_evidence

    return audit_gate_e_evidence(repository, gate_e_root, persist=persist)


def _without_timestamp(report: Mapping[str, Any]) -> dict[str, Any]:
    normalized = dict(report)
    normalized.pop("timestamp", None)
    return normalized


def _protected_rows(campaign_root: Path) -> list[dict[str, str]]:
    cases_root = campaign_root / "cases"
    if cases_root.is_symlink() or not cases_root.is_dir():
        raise GateEAuthorizationError("historical campaign cases root is unsafe")
    discovered: set[str] = set()
    for entry in cases_root.iterdir():
        if entry.is_symlink() or not entry.is_dir():
            raise GateEAuthorizationError(
                f"unexpected unsafe entry in historical cases root: {entry}"
            )
        discovered.add(entry.name)
    _require(
        discovered == set(PROTECTED_CASE_IDS),
        "historical cases root is not exactly the protected twelve-case set",
    )
    summary = campaign_root / "campaign_summary.csv"
    if summary.is_symlink() or not summary.is_file():
        raise GateEAuthorizationError("historical campaign summary is unavailable")
    with summary.open("r", encoding="utf-8", newline="") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    ids = [row.get("case_id", "") for row in rows]
    _require(len(ids) == len(set(ids)), "historical campaign summary has duplicate cases")
    _require(set(ids) == set(PROTECTED_CASE_IDS), "historical summary is not the exact protected set")
    ordered: list[dict[str, str]] = []
    by_id = {row["case_id"]: row for row in rows}
    for case_id in PROTECTED_CASE_IDS:
        row = by_id[case_id]
        _require(row.get("status") == "ok", f"protected case is not successful: {case_id}")
        marker = campaign_root / "cases" / case_id / "audit" / "validation_report.json"
        validation, _ = _read_json_and_hash(marker)
        _require(validation.get("valid") is True, f"protected case validation failed: {case_id}")
        ordered.append(row)
    return ordered


def issue_gate_e_authorization(
    *,
    repository_root: str | Path,
    production_config: str | Path,
    gate_d_summary: str | Path,
    gate_e_root: str | Path,
    historical_campaign_root: str | Path,
    historical_inventory: str | Path,
    official_campaign_outdir: str | Path,
    authorization_path: str | Path,
) -> dict[str, Any]:
    """Reaudita los requisitos y emite atómicamente el único permiso de campaña."""

    repository = _repository(repository_root)
    config_path = _exact_repository_path(
        repository, production_config, PRODUCTION_CONFIG_RELATIVE, label="production config"
    )
    gate_d_path = _exact_repository_path(
        repository, gate_d_summary, GATE_D_SUMMARY_RELATIVE, label="Gate-D summary"
    )
    gate_e_directory = _exact_repository_path(
        repository, gate_e_root, GATE_E_ROOT_RELATIVE, label="Gate-E root"
    )
    gate_e_path = repository.joinpath(*GATE_E_SUMMARY_RELATIVE.parts)
    historical_root = _exact_repository_path(
        repository,
        historical_campaign_root,
        OFFICIAL_CAMPAIGN_RELATIVE,
        label="historical campaign root",
    )
    official_outdir = _exact_repository_path(
        repository,
        official_campaign_outdir,
        OFFICIAL_CAMPAIGN_RELATIVE,
        label="official campaign outdir",
    )
    inventory_path = _exact_repository_path(
        repository,
        historical_inventory,
        HISTORICAL_INVENTORY_RELATIVE,
        label="historical inventory",
    )
    destination = _exact_repository_path(
        repository,
        authorization_path,
        AUTHORIZATION_RELATIVE,
        label="authorization path",
    )
    _require(historical_root == official_outdir, "historical and official campaign roots differ")

    _validate_production_config(config_path)

    persisted_gate_d, _ = _read_json_and_hash(gate_d_path)
    gate_d = _reaudit_gate_d(repository, persisted_gate_d, persist=True)
    _validate_gate_d(gate_d)
    current_gate_d, gate_d_sha256 = _read_json_and_hash(gate_d_path)
    _validate_gate_d(current_gate_d)
    _require(current_gate_d == gate_d, "persisted Gate-D re-audit differs from its result")

    gate_e = _reaudit_gate_e(repository, gate_e_directory, persist=True)
    _validate_gate_e(gate_e)
    current_gate_e, gate_e_sha256 = _read_json_and_hash(gate_e_path)
    _validate_gate_e(current_gate_e)
    _require(current_gate_e == gate_e, "persisted Gate-E re-audit differs from its result")

    try:
        inventory_verification = verify_campaign_inventory(
            historical_root, PROTECTED_CASE_IDS, inventory_path
        )
    except CampaignProtectionError as exc:
        raise GateEAuthorizationError(f"historical campaign inventory is unsafe: {exc}") from exc
    _require(inventory_verification.get("valid") is True, "historical campaign inventory changed")
    inventory_sha256 = _sha256_file(inventory_path)
    rows = _protected_rows(historical_root)

    payload: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "timestamp": _utc_now(),
        "gate": "E",
        "authorization_kind": "production_campaign",
        "success": True,
        "campaign_execution_allowed": True,
        "backend": BACKEND,
        "production_config": {
            "path": PRODUCTION_CONFIG_RELATIVE.as_posix(),
            "sha256": PRODUCTION_CONFIG_SHA256,
        },
        "official_campaign_outdir": OFFICIAL_CAMPAIGN_RELATIVE.as_posix(),
        "protected_case_ids": list(PROTECTED_CASE_IDS),
        "protected_case_rows": rows,
        "historical_inventory": {
            "path": HISTORICAL_INVENTORY_RELATIVE.as_posix(),
            "sha256": inventory_sha256,
            "verification": inventory_verification,
        },
        "evidence": {
            "gate_d": {
                "path": GATE_D_SUMMARY_RELATIVE.as_posix(),
                "sha256": gate_d_sha256,
            },
            "gate_e_canaries": {
                "path": GATE_E_SUMMARY_RELATIVE.as_posix(),
                "sha256": gate_e_sha256,
            },
        },
        "gate_e_dependency_binding": _gate_e_dependency_binding(gate_e),
        "source_bundle": _source_bundle(repository),
    }
    payload["authorization_payload_sha256"] = _canonical_payload_sha256(payload)
    _atomic_json(destination, payload)
    return payload


def _authorization_relative_path(
    repository: Path, value: Any, expected: PurePosixPath, *, label: str
) -> Path:
    _require(isinstance(value, str), f"authorization {label} path is missing")
    _require(value == expected.as_posix(), f"authorization {label} path changed")
    return _exact_repository_path(
        repository, value, expected, label=f"authorization {label}"
    )


def validate_gate_e_authorization(
    *,
    authorization_path: str | Path,
    repository_root: str | Path,
    production_config: str | Path,
    campaign_outdir: str | Path,
    backend: str,
) -> dict[str, Any]:
    """Valida en modo de solo lectura un permiso emitido y los casos protegidos."""

    repository = _repository(repository_root)
    auth_path = _exact_repository_path(
        repository,
        authorization_path,
        AUTHORIZATION_RELATIVE,
        label="authorization path",
    )
    config_path = _exact_repository_path(
        repository, production_config, PRODUCTION_CONFIG_RELATIVE, label="production config"
    )
    outdir = _exact_repository_path(
        repository, campaign_outdir, OFFICIAL_CAMPAIGN_RELATIVE, label="campaign outdir"
    )
    authorization, authorization_file_sha256 = _read_json_and_hash(auth_path)

    _require(authorization.get("format_version") == FORMAT_VERSION, "authorization format changed")
    _require(authorization.get("gate") == "E", "authorization gate changed")
    _require(
        authorization.get("authorization_kind") == "production_campaign",
        "authorization kind changed",
    )
    _require(authorization.get("success") is True, "authorization is not successful")
    _require(
        authorization.get("campaign_execution_allowed") is True,
        "authorization does not permit campaign execution",
    )
    _require(backend == BACKEND and authorization.get("backend") == BACKEND, "authorized backend mismatch")
    _require(
        authorization.get("authorization_payload_sha256")
        == _canonical_payload_sha256(authorization),
        "authorization payload digest mismatch",
    )
    _require(
        authorization.get("official_campaign_outdir")
        == OFFICIAL_CAMPAIGN_RELATIVE.as_posix(),
        "authorized campaign outdir changed",
    )
    _require(outdir == repository.joinpath(*OFFICIAL_CAMPAIGN_RELATIVE.parts), "campaign outdir mismatch")

    config_record = authorization.get("production_config")
    _require(isinstance(config_record, Mapping), "authorization production config is missing")
    _authorization_relative_path(
        repository,
        config_record.get("path"),
        PRODUCTION_CONFIG_RELATIVE,
        label="production config",
    )
    _require(config_record.get("sha256") == PRODUCTION_CONFIG_SHA256, "authorized config digest changed")
    _validate_production_config(config_path)

    protected_ids = authorization.get("protected_case_ids")
    _require(protected_ids == list(PROTECTED_CASE_IDS), "protected case whitelist changed")
    protected_rows = authorization.get("protected_case_rows")
    _require(isinstance(protected_rows, list), "protected historical rows are missing")
    _require(
        [row.get("case_id") for row in protected_rows if isinstance(row, Mapping)]
        == list(PROTECTED_CASE_IDS),
        "protected historical rows changed",
    )
    _require(
        all(isinstance(row, Mapping) and row.get("status") == "ok" for row in protected_rows),
        "a protected historical row is not successful",
    )

    evidence = authorization.get("evidence")
    _require(isinstance(evidence, Mapping), "authorization evidence is missing")
    gate_d_record = evidence.get("gate_d")
    gate_e_record = evidence.get("gate_e_canaries")
    _require(isinstance(gate_d_record, Mapping), "Gate-D authorization evidence is missing")
    _require(isinstance(gate_e_record, Mapping), "Gate-E authorization evidence is missing")
    gate_d_path = _authorization_relative_path(
        repository,
        gate_d_record.get("path"),
        GATE_D_SUMMARY_RELATIVE,
        label="Gate-D summary",
    )
    gate_e_path = _authorization_relative_path(
        repository,
        gate_e_record.get("path"),
        GATE_E_SUMMARY_RELATIVE,
        label="Gate-E summary",
    )
    gate_d, gate_d_sha256 = _read_json_and_hash(gate_d_path)
    gate_e, gate_e_sha256 = _read_json_and_hash(gate_e_path)
    _require(gate_d_record.get("sha256") == gate_d_sha256, "Gate-D evidence digest changed")
    _require(gate_e_record.get("sha256") == gate_e_sha256, "Gate-E evidence digest changed")
    _validate_gate_d(gate_d)
    _validate_gate_e(gate_e)
    _require(
        authorization.get("gate_e_dependency_binding")
        == _gate_e_dependency_binding(gate_e),
        "authorized Gate-E dependency binding changed",
    )
    gate_d_before = gate_d_path.read_bytes()
    gate_e_before = gate_e_path.read_bytes()
    reaudited_gate_d = _reaudit_gate_d(repository, gate_d, persist=False)
    reaudited_gate_e = _reaudit_gate_e(
        repository, repository.joinpath(*GATE_E_ROOT_RELATIVE.parts), persist=False
    )
    _validate_gate_d(reaudited_gate_d)
    _validate_gate_e(reaudited_gate_e)
    _require(
        _without_timestamp(reaudited_gate_d) == _without_timestamp(gate_d),
        "raw Gate-D re-audit differs from the authorized summary",
    )
    _require(
        _without_timestamp(reaudited_gate_e) == _without_timestamp(gate_e),
        "raw Gate-E re-audit differs from the authorized summary",
    )
    _require(
        gate_d_path.read_bytes() == gate_d_before
        and gate_e_path.read_bytes() == gate_e_before,
        "read-only evidence re-audit modified a summary",
    )

    inventory_record = authorization.get("historical_inventory")
    _require(isinstance(inventory_record, Mapping), "historical inventory authorization is missing")
    inventory_path = _authorization_relative_path(
        repository,
        inventory_record.get("path"),
        HISTORICAL_INVENTORY_RELATIVE,
        label="historical inventory",
    )
    _require(
        inventory_record.get("sha256") == _sha256_file(inventory_path),
        "historical inventory file digest changed",
    )
    try:
        verification = verify_campaign_inventory(
            outdir, PROTECTED_CASE_IDS, inventory_path, verify_summary=False
        )
    except CampaignProtectionError as exc:
        raise GateEAuthorizationError(f"protected campaign cases are unsafe: {exc}") from exc
    _require(verification.get("valid") is True, "a protected historical case changed")

    expected_source = authorization.get("source_bundle")
    _require(isinstance(expected_source, Mapping), "authorization source bundle is missing")
    _require(expected_source == _source_bundle(repository), "authorized source bundle changed")

    result = dict(authorization)
    result["authorization_file_sha256"] = authorization_file_sha256
    result["runtime_inventory_verification"] = verification
    return result


def _parser() -> argparse.ArgumentParser:
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Issue the fail-closed Gate-E campaign authorization")
    parser.add_argument("--repository-root", default=str(repository))
    parser.add_argument("--production-config", default=PRODUCTION_CONFIG_RELATIVE.as_posix())
    parser.add_argument("--gate-d-summary", default=GATE_D_SUMMARY_RELATIVE.as_posix())
    parser.add_argument("--gate-e-root", default=GATE_E_ROOT_RELATIVE.as_posix())
    parser.add_argument("--historical-campaign-root", default=OFFICIAL_CAMPAIGN_RELATIVE.as_posix())
    parser.add_argument("--historical-inventory", default=HISTORICAL_INVENTORY_RELATIVE.as_posix())
    parser.add_argument("--official-campaign-outdir", default=OFFICIAL_CAMPAIGN_RELATIVE.as_posix())
    parser.add_argument("--authorization-path", default=AUTHORIZATION_RELATIVE.as_posix())
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        report = issue_gate_e_authorization(
            repository_root=args.repository_root,
            production_config=args.production_config,
            gate_d_summary=args.gate_d_summary,
            gate_e_root=args.gate_e_root,
            historical_campaign_root=args.historical_campaign_root,
            historical_inventory=args.historical_inventory,
            official_campaign_outdir=args.official_campaign_outdir,
            authorization_path=args.authorization_path,
        )
    except (GateEAuthorizationError, CampaignProtectionError, OSError, ValueError) as exc:
        print(f"gate-e-authorization: {exc}")
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "AUTHORIZATION_RELATIVE",
    "BACKEND",
    "EXPECTED_CANARY_RUNS",
    "GateEAuthorizationError",
    "OFFICIAL_CAMPAIGN_RELATIVE",
    "PRODUCTION_CONFIG_SHA256",
    "PROTECTED_CASE_IDS",
    "issue_gate_e_authorization",
    "validate_gate_e_authorization",
]
