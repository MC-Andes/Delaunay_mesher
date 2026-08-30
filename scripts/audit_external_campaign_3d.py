#!/usr/bin/env python3
"""Auditoría final de solo lectura y cierre seguro para la campaña oficial de 72 casos.

Este programa nunca escribe en el árbol de campaña. Su única salida es un
informe JSON atómico fuera de ese árbol. La auditoría combina deliberadamente
la autorización de puerta E, el inventario histórico SHA-256, los registros de
finalización por caso, las métricas finales de contacto, los informes de
validación persistidos y una lectura nueva de cada malla exportada.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Mapping, Sequence

SCRIPT_REPOSITORY = Path(__file__).resolve().parents[1]
if str(SCRIPT_REPOSITORY) not in sys.path:
    sys.path.insert(0, str(SCRIPT_REPOSITORY))

from external_postprocess.campaign import CaseSpec, expand_campaign
from external_postprocess.campaign_protection import (
    CampaignProtectionError,
    assert_outside_official_campaign,
    verify_campaign_inventory,
)
from external_postprocess.cli import (
    _SUMMARY_FIELDS,
    _case_completion_tree,
    _completion_files,
    _json_digest,
    _summary_row_payload,
    _valid_resumable_case,
    _validate_pybullet_sqp_exact_report,
)
from external_postprocess.config import CampaignConfig, load_config
from external_postprocess.gate_e_authorization import (
    AUTHORIZATION_RELATIVE,
    BACKEND,
    HISTORICAL_INVENTORY_RELATIVE,
    OFFICIAL_CAMPAIGN_RELATIVE,
    PRODUCTION_CONFIG_RELATIVE,
    PRODUCTION_CONFIG_SHA256,
    PROTECTED_CASE_IDS,
    validate_gate_e_authorization,
)
from external_postprocess.roundtrip import read_3d
from external_postprocess.validation import (
    ValidationError,
    validate_output_files,
    validate_topology,
)


FORMAT_VERSION = 1
EXPECTED_CASE_COUNT = 72
EXPECTED_NEW_CASE_COUNT = EXPECTED_CASE_COUNT - len(PROTECTED_CASE_IDS)
DEFAULT_REPORT_RELATIVE = Path(
    "output/packing_research/campaign_final_audit.json"
)
EXPECTED_CAMPAIGN_ROOT_ENTRIES = {
    ".gate_e_campaign.lock",
    "campaign_manifest.json",
    "campaign_summary.csv",
    "cases",
}
ZERO_METRIC_FIELDS = (
    "contact_count",
    "wall_contact_count",
    "sum_delta_squared",
    "maximum_penetration",
)
HISTORICAL_EMPTY_EXTENSION_FIELDS = {
    "placement_backend",
    "final_uniform_scale",
    "contact_count",
    "wall_contact_count",
    "sum_delta_squared",
    "maximum_penetration",
}


class FinalCampaignAuditError(ValueError):
    """Indica que las evidencias finales faltan, están mezcladas o son incoherentes."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise FinalCampaignAuditError(f"required regular file is unavailable: {path}")
    return _sha256_bytes(path.read_bytes())


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise FinalCampaignAuditError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _read_json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise FinalCampaignAuditError(f"required JSON file is unavailable: {path}")
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_strict_object
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FinalCampaignAuditError(f"cannot read JSON evidence {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise FinalCampaignAuditError(f"JSON evidence must be an object: {path}")
    return value


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    if path.is_symlink():
        raise FinalCampaignAuditError(f"audit destination must not be a symlink: {path}")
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


def _exact_repository_path(
    repository: Path, supplied: str | Path, expected_relative: Path, *, label: str
) -> Path:
    expected = repository / expected_relative
    candidate = Path(supplied)
    if not candidate.is_absolute():
        candidate = repository / candidate
    if candidate.is_symlink():
        raise FinalCampaignAuditError(f"{label} must not be a symlink: {candidate}")
    try:
        resolved = candidate.resolve(strict=True)
        expected_resolved = expected.resolve(strict=True)
    except OSError as exc:
        raise FinalCampaignAuditError(f"{label} is unavailable: {candidate}") from exc
    if resolved != expected_resolved:
        raise FinalCampaignAuditError(
            f"{label} must be the exact official path {expected_resolved}, got {resolved}"
        )
    return resolved


def _safe_repository(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_symlink():
        raise FinalCampaignAuditError("repository root must not be a symlink")
    try:
        repository = candidate.resolve(strict=True)
    except OSError as exc:
        raise FinalCampaignAuditError(f"repository root is unavailable: {candidate}") from exc
    if not repository.is_dir():
        raise FinalCampaignAuditError(f"repository root is not a directory: {repository}")
    return repository


def _box_lengths(config: CampaignConfig) -> tuple[float, float, float]:
    if config.dimension != 3 or config.box.Lz is None:
        raise FinalCampaignAuditError("the final campaign configuration must be 3-D")
    return float(config.box.Lx), float(config.box.Ly), float(config.box.Lz)


def _read_summary(path: Path) -> list[dict[str, str]]:
    if path.is_symlink() or not path.is_file():
        raise FinalCampaignAuditError("campaign_summary.csv is not a regular file")
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            if tuple(reader.fieldnames or ()) != tuple(_SUMMARY_FIELDS):
                raise FinalCampaignAuditError(
                    "campaign_summary.csv header differs from the sealed schema"
                )
            rows = [dict(row) for row in reader]
    except (OSError, UnicodeError, csv.Error) as exc:
        raise FinalCampaignAuditError(f"cannot parse campaign_summary.csv: {exc}") from exc
    identifiers = [row.get("case_id", "") for row in rows]
    if len(identifiers) != len(set(identifiers)):
        raise FinalCampaignAuditError("campaign_summary.csv contains duplicate case IDs")
    return rows


def _preflight_tree(campaign_root: Path, expected_ids: Sequence[str]) -> None:
    if campaign_root.is_symlink() or not campaign_root.is_dir():
        raise FinalCampaignAuditError("official campaign root is not a regular directory")
    actual_root_entries = {entry.name for entry in campaign_root.iterdir()}
    if actual_root_entries != EXPECTED_CAMPAIGN_ROOT_ENTRIES:
        missing = sorted(EXPECTED_CAMPAIGN_ROOT_ENTRIES - actual_root_entries)
        extra = sorted(actual_root_entries - EXPECTED_CAMPAIGN_ROOT_ENTRIES)
        raise FinalCampaignAuditError(
            f"official campaign root inventory differs; missing={missing}, extra={extra}"
        )
    for name in EXPECTED_CAMPAIGN_ROOT_ENTRIES - {"cases"}:
        entry = campaign_root / name
        if entry.is_symlink() or not entry.is_file():
            raise FinalCampaignAuditError(f"unsafe campaign control file: {entry}")
    cases_root = campaign_root / "cases"
    if cases_root.is_symlink() or not cases_root.is_dir():
        raise FinalCampaignAuditError("campaign cases root is unsafe")
    entries = tuple(cases_root.iterdir())
    for entry in entries:
        if entry.is_symlink() or not entry.is_dir():
            raise FinalCampaignAuditError(f"unsafe campaign case entry: {entry}")
    discovered = {entry.name for entry in entries}
    if discovered != set(expected_ids):
        missing = sorted(set(expected_ids) - discovered)
        extra = sorted(discovered - set(expected_ids))
        raise FinalCampaignAuditError(
            f"case directory whitelist differs; missing={missing}, extra={extra}"
        )


def _require_valid_persisted_reports(case_dir: Path) -> dict[str, dict[str, Any]]:
    audit = case_dir / "audit"
    reports = {
        name: _read_json(audit / f"{name}_report.json")
        for name in ("validation", "topology", "roundtrip")
    }
    if reports["validation"].get("valid") is not True:
        raise FinalCampaignAuditError(f"persisted validation failed in {case_dir.name}")
    for section in ("geometry", "topology", "files"):
        value = reports["validation"].get(section)
        if not isinstance(value, Mapping) or value.get("valid") is not True:
            raise FinalCampaignAuditError(
                f"persisted validation section {section} failed in {case_dir.name}"
            )
    if reports["topology"].get("valid") is not True:
        raise FinalCampaignAuditError(f"persisted topology failed in {case_dir.name}")
    if reports["roundtrip"].get("valid") is not True:
        raise FinalCampaignAuditError(f"persisted roundtrip failed in {case_dir.name}")
    return reports


def _reopen_export(case_dir: Path, config: CampaignConfig) -> dict[str, Any]:
    loaded = read_3d(case_dir, config.materials)
    files = validate_output_files(case_dir, 3, config.materials)
    topology = validate_topology(
        loaded.topology,
        _box_lengths(config),
        tolerance=float(config.placement["tolerance"]),
    )
    if files.get("valid") is not True or topology.get("valid") is not True:
        raise FinalCampaignAuditError(f"fresh export validation failed in {case_dir.name}")
    return {
        "valid": True,
        "node_count": len(loaded.topology.nodes),
        "edge_count": len(loaded.topology.edges),
        "face_count": len(loaded.topology.faces),
        "element_count": len(loaded.topology.elements),
        "file_row_counts": files.get("row_counts"),
        "element_phase_counts": files.get("element_phase_counts"),
    }


def _audit_historical_case(
    *,
    case: CaseSpec,
    row: Mapping[str, str],
    authorized_row: Mapping[str, Any],
    campaign_root: Path,
    config: CampaignConfig,
) -> dict[str, Any]:
    authorized = dict(authorized_row)
    current = dict(row)
    if {key: current.get(key) for key in authorized} != authorized:
        raise FinalCampaignAuditError(
            f"protected summary row changed for {case.case_id}"
        )
    extensions = set(current) - set(authorized)
    if extensions != HISTORICAL_EMPTY_EXTENSION_FIELDS or any(
        current[field] != "" for field in extensions
    ):
        raise FinalCampaignAuditError(
            f"protected summary row extension changed for {case.case_id}"
        )
    case_dir = campaign_root / "cases" / case.case_id
    reports = _require_valid_persisted_reports(case_dir)
    placement = _read_json(case_dir / "audit/placement_report.json")
    if placement.get("success") is not True:
        raise FinalCampaignAuditError(
            f"protected placement report is unsuccessful in {case.case_id}"
        )
    fresh = _reopen_export(case_dir, config)
    geometry = reports["validation"]["geometry"]
    problems = geometry.get("problems")
    if problems not in ([], ()):
        raise FinalCampaignAuditError(
            f"protected geometry contains validation problems in {case.case_id}"
        )
    return {
        "case_id": case.case_id,
        "provenance": "protected_historical",
        "status": "ok",
        "seed": case.seed,
        "backend": "historical_legacy_growth",
        "final_uniform_scale": None,
        "contact_metrics": "not_recorded_by_historical_backend",
        "contact_free_evidence": "geometry SAT validation valid with no problems",
        "persisted_reports_valid": True,
        "fresh_export_validation": fresh,
    }


def _audit_new_case(
    *,
    case: CaseSpec,
    row: Mapping[str, str],
    campaign_root: Path,
    config: CampaignConfig,
) -> dict[str, Any]:
    if not _valid_resumable_case(
        outdir=campaign_root, row=row, config=config, case=case
    ):
        raise FinalCampaignAuditError(
            f"completion record or semantic resume contract failed in {case.case_id}"
        )
    case_dir = campaign_root / "cases" / case.case_id
    audit = case_dir / "audit"
    completion_path = audit / "completion_record.json"
    completion = _read_json(completion_path)
    actual_files, actual_directories = _case_completion_tree(case_dir)
    if completion.get("files") != actual_files:
        raise FinalCampaignAuditError(f"completion file hashes differ in {case.case_id}")
    if completion.get("directories") != actual_directories:
        raise FinalCampaignAuditError(f"completion directories differ in {case.case_id}")
    if not set(_completion_files(3)).issubset(actual_files):
        raise FinalCampaignAuditError(f"completion artifacts are missing in {case.case_id}")
    row_payload = _summary_row_payload(row)
    if completion.get("row") != row_payload:
        raise FinalCampaignAuditError(f"completion row differs in {case.case_id}")
    if completion.get("row_sha256") != _json_digest(row_payload):
        raise FinalCampaignAuditError(f"completion row digest differs in {case.case_id}")
    if completion.get("resolved_config_sha256") != _json_digest(config.to_dict()):
        raise FinalCampaignAuditError(
            f"completion resolved-config digest differs in {case.case_id}"
        )

    reports = _require_valid_persisted_reports(case_dir)
    placement = _read_json(audit / "placement_report.json")
    try:
        _validate_pybullet_sqp_exact_report(placement)
    except ValidationError as exc:
        raise FinalCampaignAuditError(
            f"terminal placement evidence failed in {case.case_id}: {exc}"
        ) from exc
    if placement.get("backend") != BACKEND or row.get("placement_backend") != BACKEND:
        raise FinalCampaignAuditError(f"production backend differs in {case.case_id}")
    scale = float(placement["final_uniform_scale"])
    for field in ZERO_METRIC_FIELDS:
        value = placement.get(field)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) != 0.0
        ):
            raise FinalCampaignAuditError(
                f"{field} is not exactly zero in {case.case_id}"
            )
        if float(row.get(field, "nan")) != 0.0:
            raise FinalCampaignAuditError(
                f"summary {field} is not exactly zero in {case.case_id}"
            )

    fresh = _reopen_export(case_dir, config)
    expected_counts = {
        "node_count": int(row["node_count"]),
        "element_count": int(row["element_count"]),
    }
    if any(fresh[name] != value for name, value in expected_counts.items()):
        raise FinalCampaignAuditError(
            f"fresh export counts differ from summary in {case.case_id}"
        )
    persisted_roundtrip = reports["roundtrip"]
    for name in ("node_count", "edge_count", "face_count", "element_count"):
        if fresh[name] != persisted_roundtrip.get(name):
            raise FinalCampaignAuditError(
                f"fresh export count {name} differs from roundtrip report in {case.case_id}"
            )
    return {
        "case_id": case.case_id,
        "provenance": "gate_e_authorized_production",
        "status": "ok",
        "seed": case.seed,
        "backend": BACKEND,
        "final_uniform_scale": scale,
        "contact_count": 0,
        "wall_contact_count": 0,
        "sum_delta_squared": 0.0,
        "maximum_penetration": 0.0,
        "full_scale_solver_succeeded": placement.get(
            "full_scale_solver_succeeded"
        ),
        "persisted_reports_valid": True,
        "fresh_export_validation": fresh,
        "completion_record_sha256": _sha256_file(completion_path),
        "completion_artifact_count": len(actual_files),
    }


def _audit_manifest(
    *,
    manifest: Mapping[str, Any],
    config: CampaignConfig,
    expected_ids: Sequence[str],
    authorization_sha256: str,
) -> None:
    required = {
        "format_version": 1,
        "generator": "external_postprocess",
        "selected_case_count": EXPECTED_CASE_COUNT,
        "successful_case_count": EXPECTED_CASE_COUNT,
        "failed_case_count": 0,
    }
    for key, expected in required.items():
        if manifest.get(key) != expected:
            raise FinalCampaignAuditError(
                f"campaign manifest {key} differs: {manifest.get(key)!r} != {expected!r}"
            )
    if manifest.get("selected_case_ids") != list(expected_ids):
        raise FinalCampaignAuditError("campaign manifest case whitelist/order differs")
    # El manifiesto es evidencia JSON, por lo que los intervalos de configuración
    # con tuplas se persisten necesariamente como listas. Se compara la proyección
    # JSON canónica, no detalles de implementación de contenedores Python.
    expected_resolved_config = json.loads(
        json.dumps(config.to_dict(), ensure_ascii=True, sort_keys=True)
    )
    if manifest.get("resolved_config") != expected_resolved_config:
        raise FinalCampaignAuditError("campaign manifest resolved configuration differs")
    gate_e = manifest.get("gate_e_execution")
    if not isinstance(gate_e, Mapping):
        raise FinalCampaignAuditError("campaign manifest Gate-E execution is missing")
    expected_gate_e = {
        "mode": "authorized_campaign",
        "campaign_execution_allowed": True,
        "authorization_file_sha256": authorization_sha256,
        "protected_case_ids": list(PROTECTED_CASE_IDS),
        "provenance": "mixed_preserved_historical_and_pybullet_sqp_exact",
    }
    for key, expected in expected_gate_e.items():
        if gate_e.get(key) != expected:
            raise FinalCampaignAuditError(
                f"campaign manifest Gate-E field {key} differs"
            )


def audit_final_campaign(
    *,
    repository_root: str | Path,
    production_config: str | Path,
    campaign_root: str | Path,
    authorization_path: str | Path,
    historical_inventory: str | Path,
) -> dict[str, Any]:
    repository = _safe_repository(repository_root)
    config_path = _exact_repository_path(
        repository,
        production_config,
        Path(PRODUCTION_CONFIG_RELATIVE.as_posix()),
        label="production configuration",
    )
    campaign = _exact_repository_path(
        repository,
        campaign_root,
        Path(OFFICIAL_CAMPAIGN_RELATIVE.as_posix()),
        label="official campaign root",
    )
    authorization_file = _exact_repository_path(
        repository,
        authorization_path,
        Path(AUTHORIZATION_RELATIVE.as_posix()),
        label="Gate-E authorization",
    )
    inventory_file = _exact_repository_path(
        repository,
        historical_inventory,
        Path(HISTORICAL_INVENTORY_RELATIVE.as_posix()),
        label="historical inventory",
    )
    config_sha256 = _sha256_file(config_path)
    if config_sha256 != PRODUCTION_CONFIG_SHA256:
        raise FinalCampaignAuditError("production configuration SHA-256 differs")
    config = load_config(config_path)
    cases = tuple(expand_campaign(config))
    expected_ids = tuple(case.case_id for case in cases)
    if len(cases) != EXPECTED_CASE_COUNT or len(set(expected_ids)) != EXPECTED_CASE_COUNT:
        raise FinalCampaignAuditError("production configuration does not expand to 72 unique cases")

    authorization = validate_gate_e_authorization(
        authorization_path=authorization_file,
        repository_root=repository,
        production_config=config_path,
        campaign_outdir=campaign,
        backend=BACKEND,
    )
    authorization_sha256 = _sha256_file(authorization_file)
    _preflight_tree(campaign, expected_ids)
    try:
        historical_verification = verify_campaign_inventory(
            campaign,
            PROTECTED_CASE_IDS,
            inventory_file,
            verify_summary=False,
        )
    except CampaignProtectionError as exc:
        raise FinalCampaignAuditError(f"historical inventory is unsafe: {exc}") from exc
    if historical_verification.get("valid") is not True:
        raise FinalCampaignAuditError("historical 12-case inventory differs")

    rows = _read_summary(campaign / "campaign_summary.csv")
    if len(rows) != EXPECTED_CASE_COUNT:
        raise FinalCampaignAuditError(
            f"campaign summary has {len(rows)} rows, expected {EXPECTED_CASE_COUNT}"
        )
    if tuple(row.get("case_id", "") for row in rows) != expected_ids:
        raise FinalCampaignAuditError("campaign summary case whitelist/order differs")
    if any(row.get("status") != "ok" for row in rows):
        raise FinalCampaignAuditError("campaign summary contains a non-ok case")
    by_id = {row["case_id"]: row for row in rows}

    manifest = _read_json(campaign / "campaign_manifest.json")
    _audit_manifest(
        manifest=manifest,
        config=config,
        expected_ids=expected_ids,
        authorization_sha256=authorization_sha256,
    )
    protected_rows_raw = authorization.get("protected_case_rows")
    if not isinstance(protected_rows_raw, list):
        raise FinalCampaignAuditError("authorized historical rows are missing")
    protected_rows = {
        str(row["case_id"]): row
        for row in protected_rows_raw
        if isinstance(row, Mapping) and "case_id" in row
    }
    if set(protected_rows) != set(PROTECTED_CASE_IDS):
        raise FinalCampaignAuditError("authorized historical row whitelist differs")

    case_reports: list[dict[str, Any]] = []
    for case in cases:
        row = by_id[case.case_id]
        if row.get("seed") != str(case.seed):
            raise FinalCampaignAuditError(f"summary seed differs in {case.case_id}")
        if case.case_id in protected_rows:
            case_report = _audit_historical_case(
                case=case,
                row=row,
                authorized_row=protected_rows[case.case_id],
                campaign_root=campaign,
                config=config,
            )
        else:
            case_report = _audit_new_case(
                case=case,
                row=row,
                campaign_root=campaign,
                config=config,
            )
        case_reports.append(case_report)

    new_cases = [
        report
        for report in case_reports
        if report["provenance"] == "gate_e_authorized_production"
    ]
    historical_cases = [
        report
        for report in case_reports
        if report["provenance"] == "protected_historical"
    ]
    if len(new_cases) != EXPECTED_NEW_CASE_COUNT or len(historical_cases) != len(
        PROTECTED_CASE_IDS
    ):
        raise FinalCampaignAuditError("final provenance counts differ")
    scale_one = sum(report["final_uniform_scale"] == 1.0 for report in new_cases)
    scale_relaxed = sum(report["final_uniform_scale"] == 0.999 for report in new_cases)
    if scale_one + scale_relaxed != EXPECTED_NEW_CASE_COUNT:
        raise FinalCampaignAuditError("a production case has an unauthorized scale")

    return {
        "format_version": FORMAT_VERSION,
        "timestamp": _utc_now(),
        "audit": "official_72_case_campaign_final",
        "success": True,
        "campaign_complete": True,
        "campaign_execution_allowed": False,
        "repository_root": str(repository),
        "official_campaign_root": str(campaign),
        "production_config": {
            "path": str(config_path),
            "sha256": config_sha256,
        },
        "authorization": {
            "path": str(authorization_file),
            "file_sha256": authorization_sha256,
            "payload_sha256": authorization.get("authorization_payload_sha256"),
            "valid": True,
        },
        "historical_inventory": {
            "path": str(inventory_file),
            "file_sha256": _sha256_file(inventory_file),
            "verification": historical_verification,
        },
        "counts": {
            "expected": EXPECTED_CASE_COUNT,
            "audited": len(case_reports),
            "passed": len(case_reports),
            "failed": 0,
            "protected_historical": len(historical_cases),
            "gate_e_authorized_new": len(new_cases),
        },
        "contact_policy": {
            "new_case_requirement": "exact_zero",
            "new_cases_exact_zero": len(new_cases),
            "historical_evidence": (
                "byte-preserved outputs plus fresh SAT geometry and export validation"
            ),
        },
        "uniform_scale_summary": {
            "allowed_scales": [1.0, 0.999],
            "scale_1_count": scale_one,
            "scale_0_999_count": scale_relaxed,
            "classification_complete": True,
        },
        "manifest_sha256": _sha256_file(campaign / "campaign_manifest.json"),
        "summary_sha256": _sha256_file(campaign / "campaign_summary.csv"),
        "cases": case_reports,
        "errors": [],
    }


def _parser() -> argparse.ArgumentParser:
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Audit the completed official 72-case 3-D campaign read-only"
    )
    parser.add_argument("--repository-root", default=str(repository))
    parser.add_argument(
        "--production-config", default=PRODUCTION_CONFIG_RELATIVE.as_posix()
    )
    parser.add_argument("--campaign-root", default=OFFICIAL_CAMPAIGN_RELATIVE.as_posix())
    parser.add_argument("--authorization", default=AUTHORIZATION_RELATIVE.as_posix())
    parser.add_argument(
        "--historical-inventory", default=HISTORICAL_INVENTORY_RELATIVE.as_posix()
    )
    parser.add_argument("--report", default=str(DEFAULT_REPORT_RELATIVE))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    repository = Path(args.repository_root).expanduser().resolve(strict=False)
    report_path = Path(args.report).expanduser()
    if not report_path.is_absolute():
        report_path = repository / report_path
    safe_report_path: Path | None = None
    try:
        safe_report_path = assert_outside_official_campaign(
            report_path, repository_root=repository
        )
        report = audit_final_campaign(
            repository_root=repository,
            production_config=args.production_config,
            campaign_root=args.campaign_root,
            authorization_path=args.authorization,
            historical_inventory=args.historical_inventory,
        )
    except Exception as exc:
        failure = {
            "format_version": FORMAT_VERSION,
            "timestamp": _utc_now(),
            "audit": "official_72_case_campaign_final",
            "success": False,
            "campaign_complete": False,
            "campaign_execution_allowed": False,
            "errors": [f"{type(exc).__name__}: {exc}"],
        }
        if safe_report_path is None:
            print(json.dumps(failure, indent=2, sort_keys=True))
        else:
            _atomic_json(safe_report_path, failure)
            print(json.dumps(failure, indent=2, sort_keys=True))
        return 1
    _atomic_json(safe_report_path, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
