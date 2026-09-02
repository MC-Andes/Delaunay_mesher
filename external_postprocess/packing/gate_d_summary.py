"""Auditor de evidencias con cierre seguro para la puerta D de validación.

El auditor nunca ejecuta un caso de empaquetamiento. Cuenta los seis casos R01
solo desde la cadena de evidencias aceptada de la puerta C, y los doce casos
R02/R03 solo desde sus informes persistidos de la puerta D. El resumen solo es
válido si están los 18 casos exactos de la lista blanca y cada artefacto de
origen supera sus comprobaciones.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

from ..campaign_protection import assert_outside_official_campaign
from .diagnostics import json_safe
from .gate_c_reference import (
    _artifact_hashes,
    _pose_semantics,
    _terminal_metrics,
    _validated_sqp_report,
)
from .gate_d_reference import (
    CANONICAL_CONFIG_FILENAME,
    CANONICAL_CONFIG_SHA256,
    GATE_D_CASES,
    GATE_D_TIME_BUDGET_SECONDS,
    _uniform_scale_policy,
    _zero_terminal_metrics,
)
from .scale_relaxation import RELAXED_UNIFORM_SCALE


SUMMARY_FILENAME = "gate_d_summary.json"
GATE_C_R01_CASES = tuple(case for case in GATE_D_CASES if case.endswith("_R01"))
GATE_D_NEW_CASES = tuple(case for case in GATE_D_CASES if not case.endswith("_R01"))
GATE_C_COMPARISONS = frozenset(
    {
        "case_id",
        "particle_ids",
        "semantic_pose_sha256",
        "exported_file_sha256",
        "terminal_metrics",
        "full_validation",
        "algorithm_parameters",
    }
)
GATE_D_CHECKS = frozenset(
    {
        "reference_success",
        "case_id",
        "terminal_metrics_zero",
        "full_validation",
        "identity_and_shape",
        "config_hash",
        "performance_budget",
    }
)
PERFORMANCE_BUDGET_SECONDS = GATE_D_TIME_BUDGET_SECONDS


def _empty_uniform_scale_summary() -> dict[str, Any]:
    return {
        "total_cases": len(GATE_D_CASES),
        "classified_cases": 0,
        "strict_full_scale_count": 0,
        "relaxed_scale_count": 0,
        "relaxed_case_ids": [],
        "approved_relaxed_uniform_scale": RELAXED_UNIFORM_SCALE,
        "classification_complete": False,
    }


def _summarize_uniform_scales(
    cases: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Clasifica cada caso auditado como escala completa o escala relajada aprobada."""

    expected = set(GATE_D_CASES)
    seen: set[str] = set()
    strict_case_ids: list[str] = []
    relaxed_case_ids: list[str] = []
    for case in cases:
        case_id = case.get("case_id")
        if not isinstance(case_id, str) or case_id not in expected:
            raise ValueError(f"unexpected case in uniform-scale audit: {case_id!r}")
        if case_id in seen:
            raise ValueError(f"duplicate case in uniform-scale audit: {case_id}")
        seen.add(case_id)
        policy = case.get("uniform_scale_policy")
        if not isinstance(policy, dict) or policy.get("valid") is not True:
            raise ValueError(f"invalid uniform-scale policy for {case_id}")
        strict = bool(
            policy.get("final_uniform_scale") == 1.0
            and policy.get("strict_full_scale") is True
            and policy.get("relaxed_scale_used") is False
            and policy.get("relaxed_evidence_valid") is False
        )
        relaxed = bool(
            policy.get("final_uniform_scale") == RELAXED_UNIFORM_SCALE
            and policy.get("strict_full_scale") is False
            and policy.get("relaxed_scale_allowed") == RELAXED_UNIFORM_SCALE
            and policy.get("relaxed_scale_used") is True
            and policy.get("relaxed_evidence_valid") is True
        )
        if strict == relaxed:
            raise ValueError(
                f"uniform scale for {case_id} is not classified exactly once"
            )
        (strict_case_ids if strict else relaxed_case_ids).append(case_id)

    strict_case_ids.sort(key=GATE_D_CASES.index)
    relaxed_case_ids.sort(key=GATE_D_CASES.index)
    classified = len(strict_case_ids) + len(relaxed_case_ids)
    return {
        "total_cases": len(GATE_D_CASES),
        "classified_cases": classified,
        "strict_full_scale_count": len(strict_case_ids),
        "relaxed_scale_count": len(relaxed_case_ids),
        "relaxed_case_ids": relaxed_case_ids,
        "approved_relaxed_uniform_scale": RELAXED_UNIFORM_SCALE,
        "classification_complete": bool(
            classified == len(GATE_D_CASES) and seen == expected
        ),
    }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
        json.dump(json_safe(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
    temporary.replace(path)


def _read_json_and_hash(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()

    def strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key in {path}: {key}")
            result[key] = value
        return result

    payload = json.loads(raw, object_pairs_hook=strict_object)
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return payload, hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inside_repository(repository: Path, raw_path: Any, *, label: str) -> Path:
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError(f"{label} must be a non-empty path string")
    supplied = Path(raw_path)
    candidate = (supplied if supplied.is_absolute() else repository / supplied).resolve()
    if candidate != repository and repository not in candidate.parents:
        raise ValueError(f"{label} escapes the repository: {raw_path}")
    return candidate


def _algorithm_signature(report: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "settings": report.get("settings"),
        "maximum_alternating_cycles": report.get("maximum_alternating_cycles"),
        "terminal_scale_policy": report.get("terminal_scale_policy"),
        "full_scale_solver_attempted": report.get("full_scale_solver_attempted"),
        "sqp_worker_executed": report.get("sqp_worker_executed"),
    }


def _require_true(value: Any, message: str) -> None:
    if value is not True:
        raise ValueError(message)


def _require_equal(left: Any, right: Any, message: str) -> None:
    if left != right:
        raise ValueError(message)


def _case_performance_budget(case_id: str) -> float:
    family = case_id.split("_", 1)[0]
    try:
        return PERFORMANCE_BUDGET_SECONDS[family]
    except KeyError as exc:
        raise ValueError(f"no performance budget for Gate-D family {family!r}") from exc


def _validated_elapsed_seconds(value: Any, *, case_id: str, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite positive number")
    try:
        seconds = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite positive number") from exc
    budget = _case_performance_budget(case_id)
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValueError(f"{label} must be a finite positive number")
    if seconds > budget:
        raise ValueError(
            f"{label} exceeds the {budget:g}-second budget for {case_id}"
        )
    return seconds


def _comparison(
    comparisons: Mapping[str, Any], name: str
) -> Mapping[str, Any]:
    value = comparisons.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"Gate-C comparison {name!r} is missing or malformed")
    _require_true(value.get("match"), f"Gate-C comparison {name!r} is not true")
    return value


def _validate_algorithm_comparison(
    *,
    case_id: str,
    gate_c_report: Mapping[str, Any],
    gate_c_report_path: Path,
    comparisons: Mapping[str, Any],
    repeated_sqp: Mapping[str, Any],
    repository: Path,
) -> tuple[dict[str, Any], str | None]:
    repetition_signature = _algorithm_signature(repeated_sqp)
    baseline_directory = _inside_repository(
        repository,
        gate_c_report.get("baseline_sqp_dir"),
        label="Gate-C baseline_sqp_dir",
    )
    baseline_sqp, _ = _read_json_and_hash(baseline_directory / "report.json")
    baseline_signature = _algorithm_signature(baseline_sqp)
    raw_comparison = comparisons.get("algorithm_parameters")
    if isinstance(raw_comparison, dict):
        _require_true(
            raw_comparison.get("match"),
            "Gate-C algorithm-parameter comparison is not true",
        )
        _require_equal(
            raw_comparison.get("baseline"),
            baseline_signature,
            "Gate-C baseline algorithm signature differs from persisted SQP",
        )
        _require_equal(
            raw_comparison.get("repetition"),
            repetition_signature,
            "Gate-C repetition algorithm signature differs from persisted SQP",
        )
        _require_equal(
            baseline_signature,
            repetition_signature,
            "Gate-C algorithm signatures differ",
        )
        return dict(raw_comparison), None

    # Un caso de puerta C es anterior a la séptima comparación integrada. Su
    # auditoría complementaria solo se acepta tras revisar ambos informes SQP.
    audit_path = gate_c_report_path.parent / "algorithm_parameters_audit.json"
    audit, audit_hash = _read_json_and_hash(audit_path)
    _require_equal(audit.get("case_id"), case_id, "algorithm audit case_id mismatch")
    _require_true(audit.get("match"), "supplementary algorithm audit is not true")
    _require_equal(
        audit.get("baseline"),
        baseline_signature,
        "supplementary baseline signature differs from persisted SQP",
    )
    _require_equal(
        audit.get("repetition"),
        repetition_signature,
        "supplementary repetition signature differs from persisted SQP",
    )
    _require_equal(
        baseline_signature,
        repetition_signature,
        "supplementary algorithm signatures differ",
    )
    return {
        "baseline": baseline_signature,
        "repetition": repetition_signature,
        "match": True,
        "supplementary_audit": str(audit_path),
    }, audit_hash


def _validate_gate_c_case(
    *,
    case_id: str,
    summary_entry: Mapping[str, Any],
    repository: Path,
) -> dict[str, Any]:
    _require_equal(summary_entry.get("case_id"), case_id, "Gate-C summary case_id mismatch")
    _require_true(summary_entry.get("success"), "Gate-C summary case is not successful")
    _require_true(
        summary_entry.get("all_seven_match"),
        "Gate-C summary does not assert seven successful comparisons",
    )
    summary_comparisons = summary_entry.get("comparisons")
    if not isinstance(summary_comparisons, dict):
        raise ValueError("Gate-C summary comparisons are missing")
    _require_equal(
        set(summary_comparisons),
        set(GATE_C_COMPARISONS),
        "Gate-C summary comparison whitelist is not exact",
    )
    if any(value is not True for value in summary_comparisons.values()):
        raise ValueError("Gate-C summary contains a failed comparison")

    report_path = _inside_repository(
        repository, summary_entry.get("report"), label="Gate-C report"
    )
    gate_c_report, report_hash = _read_json_and_hash(report_path)
    _require_equal(
        summary_entry.get("report_sha256"),
        report_hash,
        "Gate-C report SHA-256 differs from its summary",
    )
    _require_equal(gate_c_report.get("gate"), "C", "source is not a Gate-C report")
    _require_equal(gate_c_report.get("case_id"), case_id, "Gate-C report case_id mismatch")
    _require_true(gate_c_report.get("success"), "Gate-C report is not successful")
    _require_equal(
        gate_c_report.get("reason"),
        "exactly_reproducible",
        "Gate-C report did not finish as exactly reproducible",
    )
    _require_true(gate_c_report.get("reference_only"), "Gate-C report is not reference-only")
    _require_equal(
        gate_c_report.get("campaign_execution_allowed"),
        False,
        "Gate-C report permits campaign execution",
    )
    summary_seconds = _validated_elapsed_seconds(
        summary_entry.get("seconds"), case_id=case_id, label="Gate-C summary seconds"
    )
    report_seconds = _validated_elapsed_seconds(
        gate_c_report.get("total_seconds"),
        case_id=case_id,
        label="Gate-C report total_seconds",
    )

    comparisons = gate_c_report.get("comparisons")
    if not isinstance(comparisons, dict):
        raise ValueError("Gate-C report comparisons are missing")
    unexpected = set(comparisons) - set(GATE_C_COMPARISONS)
    missing = set(GATE_C_COMPARISONS) - set(comparisons)
    if unexpected or missing not in (set(), {"algorithm_parameters"}):
        raise ValueError("Gate-C report comparison whitelist is not exact")

    repetition_root = report_path.parent / "gate_b_repeat"
    persisted_gate, gate_hash = _read_json_and_hash(repetition_root / "gate_report.json")
    _require_equal(persisted_gate.get("case_id"), case_id, "persisted Gate-B case_id mismatch")
    _require_true(persisted_gate.get("success"), "persisted Gate-B report failed")
    _require_equal(
        persisted_gate.get("campaign_execution_allowed"),
        False,
        "persisted Gate-B report permits campaign execution",
    )
    embedded_sqp = persisted_gate.get("sqp_exact")
    if not isinstance(embedded_sqp, dict):
        raise ValueError("persisted Gate-B report has no SQP report")
    sqp_directory = repetition_root / "sqp_exact"
    repeated_sqp, sqp_hash = _read_json_and_hash(sqp_directory / "report.json")
    _require_equal(embedded_sqp, repeated_sqp, "persisted Gate-B and SQP reports differ")
    full_validation = _validated_sqp_report(repeated_sqp, case_id, label="Gate-C repetition")
    audited_scale_policy = _uniform_scale_policy(repeated_sqp)
    _require_true(
        audited_scale_policy.get("valid"),
        "Gate-C persisted SQP scale policy failed",
    )
    metrics = _terminal_metrics(repeated_sqp)
    if not _zero_terminal_metrics(metrics):
        raise ValueError("Gate-C persisted SQP terminal metrics are not exactly zero")
    pose = _pose_semantics(sqp_directory / "final_poses.npz")
    artifacts = _artifact_hashes(sqp_directory, full_validation)

    case_comparison = _comparison(comparisons, "case_id")
    _require_equal(case_comparison.get("baseline"), case_id, "Gate-C baseline case_id mismatch")
    _require_equal(case_comparison.get("repetition"), case_id, "Gate-C repetition case_id mismatch")
    particle_comparison = _comparison(comparisons, "particle_ids")
    _require_equal(
        particle_comparison.get("repetition_count"),
        pose["particle_count"],
        "Gate-C particle count differs from persisted poses",
    )
    _require_equal(
        particle_comparison.get("repetition_sha256"),
        pose["particle_ids_sha256"],
        "Gate-C particle-ID hash differs from persisted poses",
    )
    _require_equal(
        particle_comparison.get("baseline_count"),
        particle_comparison.get("repetition_count"),
        "Gate-C particle counts differ",
    )
    _require_equal(
        particle_comparison.get("baseline_sha256"),
        particle_comparison.get("repetition_sha256"),
        "Gate-C particle-ID hashes differ",
    )
    pose_comparison = _comparison(comparisons, "semantic_pose_sha256")
    _require_equal(
        pose_comparison.get("repetition"),
        pose["semantic_pose_sha256"],
        "Gate-C pose hash differs from persisted poses",
    )
    _require_equal(pose_comparison.get("baseline"), pose_comparison.get("repetition"), "Gate-C poses differ")
    artifact_comparison = _comparison(comparisons, "exported_file_sha256")
    _require_equal(
        artifact_comparison.get("repetition"),
        artifacts,
        "Gate-C export hashes differ from persisted validation artifacts",
    )
    _require_equal(
        artifact_comparison.get("baseline"),
        artifact_comparison.get("repetition"),
        "Gate-C exports differ",
    )
    metric_comparison = _comparison(comparisons, "terminal_metrics")
    _require_equal(metric_comparison.get("repetition"), metrics, "Gate-C metrics differ from persisted SQP")
    _require_equal(metric_comparison.get("baseline"), metric_comparison.get("repetition"), "Gate-C metrics differ")
    validation_comparison = _comparison(comparisons, "full_validation")
    _require_equal(
        validation_comparison.get("repetition"),
        full_validation,
        "Gate-C validation differs from persisted SQP",
    )
    _require_equal(
        validation_comparison.get("baseline"),
        validation_comparison.get("repetition"),
        "Gate-C full validations differ",
    )
    algorithm_comparison, algorithm_audit_hash = _validate_algorithm_comparison(
        case_id=case_id,
        gate_c_report=gate_c_report,
        gate_c_report_path=report_path,
        comparisons=comparisons,
        repeated_sqp=repeated_sqp,
        repository=repository,
    )

    _require_equal(summary_entry.get("terminal_metrics"), metrics, "Gate-C summary metrics differ")
    _require_equal(
        summary_entry.get("semantic_pose_sha256"),
        pose["semantic_pose_sha256"],
        "Gate-C summary pose hash differs",
    )
    return {
        "case_id": case_id,
        "source_gate": "C",
        "success": True,
        "report": str(report_path),
        "report_sha256": report_hash,
        "persisted_gate_b_sha256": gate_hash,
        "persisted_sqp_sha256": sqp_hash,
        "algorithm_audit_sha256": algorithm_audit_hash,
        "semantic_pose_sha256": pose["semantic_pose_sha256"],
        "terminal_metrics": metrics,
        "uniform_scale_policy": audited_scale_policy,
        "performance": {
            "summary_seconds": summary_seconds,
            "report_seconds": report_seconds,
            "budget_seconds": _case_performance_budget(case_id),
            "within_budget": True,
        },
        "comparisons": {name: True for name in sorted(GATE_C_COMPARISONS)},
        "algorithm_parameters": algorithm_comparison,
    }


def _validate_gate_d_case(*, case_id: str, report_path: Path) -> dict[str, Any]:
    report, report_hash = _read_json_and_hash(report_path)
    _require_equal(report.get("gate"), "D", "source is not a Gate-D report")
    _require_equal(report.get("case_id"), case_id, "Gate-D report case_id mismatch")
    _require_true(report.get("success"), "Gate-D report is not successful")
    _require_equal(report.get("reason"), "case_validated", "Gate-D case was not validated")
    _require_true(report.get("reference_only"), "Gate-D report is not reference-only")
    _require_equal(
        report.get("campaign_execution_allowed"),
        False,
        "Gate-D report permits campaign execution",
    )
    configuration = report.get("configuration")
    if not isinstance(configuration, dict):
        raise ValueError("Gate-D configuration audit is missing")
    _require_equal(configuration.get("sha256"), CANONICAL_CONFIG_SHA256, "Gate-D config hash is not canonical")
    _require_equal(
        configuration.get("expected_sha256"),
        CANONICAL_CONFIG_SHA256,
        "Gate-D expected config hash is not canonical",
    )
    _require_true(configuration.get("canonical_hash_required"), "Gate-D did not require the canonical hash")
    _require_true(configuration.get("match"), "Gate-D config hash did not match")
    checks = report.get("checks")
    if not isinstance(checks, dict) or set(checks) != set(GATE_D_CHECKS):
        raise ValueError("Gate-D check whitelist is not exact")
    if any(value is not True for value in checks.values()):
        raise ValueError("Gate-D report contains a failed check")
    elapsed_seconds = _validated_elapsed_seconds(
        report.get("total_seconds"),
        case_id=case_id,
        label="Gate-D report total_seconds",
    )
    performance = report.get("performance_budget")
    if not isinstance(performance, dict):
        raise ValueError("Gate-D performance-budget evidence is missing")
    expected_budget = _case_performance_budget(case_id)
    _require_equal(
        performance.get("budget_seconds"),
        expected_budget,
        "Gate-D performance budget differs from its family budget",
    )
    _require_equal(
        performance.get("elapsed_seconds"),
        elapsed_seconds,
        "Gate-D performance elapsed time differs from total_seconds",
    )
    _require_true(
        performance.get("elapsed_is_finite"),
        "Gate-D performance time is not declared finite",
    )
    _require_true(
        performance.get("within_budget"),
        "Gate-D performance time is not declared within budget",
    )
    metrics = report.get("terminal_metrics")
    if not isinstance(metrics, dict) or not _zero_terminal_metrics(metrics):
        raise ValueError("Gate-D terminal metrics are not exactly zero")
    reference_root = report_path.parent / "reference"
    persisted_gate, gate_hash = _read_json_and_hash(reference_root / "gate_report.json")
    persisted_sqp, sqp_hash = _read_json_and_hash(
        reference_root / "sqp_exact" / "report.json"
    )
    _require_equal(
        persisted_gate.get("case_id"), case_id, "Gate-D reference case_id mismatch"
    )
    _require_true(
        persisted_gate.get("success"), "Gate-D persisted reference is not successful"
    )
    _require_equal(
        persisted_gate.get("campaign_execution_allowed"),
        False,
        "Gate-D persisted reference permits campaign execution",
    )
    _require_equal(
        persisted_gate.get("sqp_exact"),
        persisted_sqp,
        "Gate-D embedded and persisted SQP reports differ",
    )
    full_validation = _validated_sqp_report(
        persisted_sqp, case_id, label="Gate-D persisted SQP"
    )
    inner_metrics = _terminal_metrics(persisted_sqp)
    _require_equal(
        metrics,
        inner_metrics,
        "Gate-D outer and persisted SQP terminal metrics differ",
    )
    if not _zero_terminal_metrics(inner_metrics):
        raise ValueError("Gate-D persisted SQP metrics are not exactly zero")
    pose = _pose_semantics(reference_root / "sqp_exact" / "final_poses.npz")
    artifacts = _artifact_hashes(reference_root / "sqp_exact", full_validation)
    audited_scale_policy = _uniform_scale_policy(persisted_sqp)
    _require_true(audited_scale_policy.get("valid"), "Gate-D scale policy failed")
    declared_policy = report.get("uniform_scale_policy")
    if declared_policy is None:
        if not audited_scale_policy.get("strict_full_scale"):
            raise ValueError("relaxed Gate-D result omits its scale policy")
    else:
        if not isinstance(declared_policy, dict):
            raise ValueError("Gate-D uniform-scale policy is malformed")
        _require_equal(
            declared_policy,
            audited_scale_policy,
            "Gate-D outer and recomputed scale policies differ",
        )
    if audited_scale_policy.get("scale_declared_explicitly"):
        _require_equal(
            audited_scale_policy.get("relaxed_scale_allowed"),
            RELAXED_UNIFORM_SCALE,
            "Gate-D relaxed scale differs from the approved value",
        )
    return {
        "case_id": case_id,
        "source_gate": "D",
        "success": True,
        "report": str(report_path),
        "report_sha256": report_hash,
        "persisted_gate_sha256": gate_hash,
        "persisted_sqp_sha256": sqp_hash,
        "semantic_pose_sha256": pose["semantic_pose_sha256"],
        "exported_file_sha256": artifacts,
        "terminal_metrics": dict(metrics),
        "uniform_scale_policy": audited_scale_policy,
        "performance": {
            "total_seconds": elapsed_seconds,
            "budget_seconds": expected_budget,
            "within_budget": True,
        },
        "checks": {name: True for name in sorted(GATE_D_CHECKS)},
    }


def audit_gate_d_evidence(
    repository_root: str | Path,
    gate_c_summary_path: str | Path,
    gate_d_root: str | Path,
    *,
    persist: bool = True,
) -> dict[str, Any]:
    """Audita las evidencias de los 18 casos exactos de puerta D y escribe el resumen."""

    repository = Path(repository_root).resolve()
    gate_c_summary_file = Path(gate_c_summary_path).resolve()
    gate_d_directory = assert_outside_official_campaign(
        gate_d_root, repository_root=repository
    )
    output_path = gate_d_directory / SUMMARY_FILENAME
    result: dict[str, Any] = {
        "format_version": 1,
        "timestamp": _utc_now(),
        "gate": "D",
        "reference_only": True,
        "campaign_execution_allowed": False,
        "success": False,
        "reason": "evidence_incomplete_or_invalid",
        "expected_cases": list(GATE_D_CASES),
        "total_cases": len(GATE_D_CASES),
        "passed_cases": 0,
        "source_counts": {"gate_c_r01": 0, "gate_d_r02_r03": 0},
        "uniform_scale_summary": _empty_uniform_scale_summary(),
        "config_sha256": CANONICAL_CONFIG_SHA256,
        "gate_c_summary": str(gate_c_summary_file),
        "gate_d_root": str(gate_d_directory),
        "cases": [],
        "errors": [],
    }

    gate_c_entries: dict[str, Mapping[str, Any]] = {}
    try:
        gate_c_summary, gate_c_summary_hash = _read_json_and_hash(gate_c_summary_file)
        result["gate_c_summary_sha256"] = gate_c_summary_hash
        _require_equal(gate_c_summary.get("gate"), "C", "source summary is not Gate C")
        _require_true(gate_c_summary.get("success"), "Gate-C summary is not successful")
        _require_true(gate_c_summary.get("reference_only"), "Gate-C summary is not reference-only")
        _require_equal(
            gate_c_summary.get("campaign_execution_allowed"),
            False,
            "Gate-C summary permits campaign execution",
        )
        _require_equal(gate_c_summary.get("total_cases"), 6, "Gate-C total_cases is not six")
        _require_equal(gate_c_summary.get("passed_cases"), 6, "Gate-C passed_cases is not six")
        _require_equal(
            gate_c_summary.get("config_sha256"),
            CANONICAL_CONFIG_SHA256,
            "Gate-C summary config hash is not canonical",
        )
        config_path = _inside_repository(
            repository, gate_c_summary.get("config"), label="Gate-C configuration"
        )
        _require_equal(config_path.name, CANONICAL_CONFIG_FILENAME, "Gate-C config filename is not canonical")
        _require_equal(_sha256_file(config_path), CANONICAL_CONFIG_SHA256, "canonical config file hash mismatch")
        raw_entries = gate_c_summary.get("cases")
        if not isinstance(raw_entries, list):
            raise ValueError("Gate-C summary cases are missing")
        for raw_entry in raw_entries:
            if not isinstance(raw_entry, dict) or not isinstance(raw_entry.get("case_id"), str):
                raise ValueError("Gate-C summary contains a malformed case")
            case_id = raw_entry["case_id"]
            if case_id in gate_c_entries:
                raise ValueError(f"duplicate Gate-C case: {case_id}")
            gate_c_entries[case_id] = raw_entry
        _require_equal(set(gate_c_entries), set(GATE_C_R01_CASES), "Gate-C R01 whitelist is not exact")
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        result["errors"].append({
            "source": "gate_c_summary",
            "error": f"{type(exc).__name__}: {exc}",
        })

    for case_id in GATE_C_R01_CASES:
        try:
            entry = gate_c_entries.get(case_id)
            if entry is None:
                raise ValueError("case is absent from accepted Gate-C summary")
            audited = _validate_gate_c_case(
                case_id=case_id, summary_entry=entry, repository=repository
            )
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            result["errors"].append({
                "case_id": case_id,
                "source": "gate_c",
                "error": f"{type(exc).__name__}: {exc}",
            })
        else:
            result["cases"].append(audited)
            result["source_counts"]["gate_c_r01"] += 1

    expected_gate_d_paths = {
        case_id: gate_d_directory / case_id / "gate_d_report.json"
        for case_id in GATE_D_NEW_CASES
    }
    try:
        expected_paths = {path.resolve() for path in expected_gate_d_paths.values()}
        discovered_paths = {
            path.resolve() for path in gate_d_directory.rglob("gate_d_report.json")
        }
        unexpected = discovered_paths - expected_paths
        if unexpected:
            raise ValueError(
                "unexpected Gate-D report paths: "
                f"{[str(path) for path in sorted(unexpected)]}"
            )
    except (OSError, ValueError) as exc:
        result["errors"].append({
            "source": "gate_d_discovery",
            "error": f"{type(exc).__name__}: {exc}",
        })

    for case_id in GATE_D_NEW_CASES:
        try:
            audited = _validate_gate_d_case(
                case_id=case_id, report_path=expected_gate_d_paths[case_id]
            )
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            result["errors"].append({
                "case_id": case_id,
                "source": "gate_d",
                "error": f"{type(exc).__name__}: {exc}",
            })
        else:
            result["cases"].append(audited)
            result["source_counts"]["gate_d_r02_r03"] += 1

    result["cases"].sort(key=lambda item: GATE_D_CASES.index(item["case_id"]))
    result["passed_cases"] = len(result["cases"])
    exact_ids = tuple(item["case_id"] for item in result["cases"])
    try:
        result["uniform_scale_summary"] = _summarize_uniform_scales(result["cases"])
    except ValueError as exc:
        result["errors"].append({
            "source": "uniform_scale_summary",
            "error": f"{type(exc).__name__}: {exc}",
        })
    scale_complete = result["uniform_scale_summary"]["classification_complete"] is True
    result["success"] = (
        not result["errors"]
        and exact_ids == GATE_D_CASES
        and scale_complete
    )
    result["reason"] = "gate_d_passed" if result["success"] else "evidence_incomplete_or_invalid"
    if persist:
        _atomic_json(output_path, result)
    return result


def _parser() -> argparse.ArgumentParser:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Audit persisted Gate-D evidence")
    parser.add_argument("--repository-root", default=str(repository))
    parser.add_argument("--gate-c-summary", required=True)
    parser.add_argument("--gate-d-root", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    report = audit_gate_d_evidence(
        arguments.repository_root,
        arguments.gate_c_summary,
        arguments.gate_d_root,
    )
    print(json.dumps(json_safe(report), indent=2, sort_keys=True))
    return 0 if report["success"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "GATE_C_R01_CASES",
    "GATE_D_NEW_CASES",
    "SUMMARY_FILENAME",
    "_summarize_uniform_scales",
    "audit_gate_d_evidence",
]
