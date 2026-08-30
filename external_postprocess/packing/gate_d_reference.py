"""Ejecutor aislado y de cierre seguro para la puerta D de validación.

La puerta D admite exactamente 18 casos: CA2/CA3/CA4, A2, G1/G4 y tres
réplicas. Cada invocación escribe en un directorio nuevo del caso seleccionado
explícitamente. No permite ejecutar ni reanudar una campaña.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import tempfile
from time import perf_counter
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from ..campaign_protection import assert_outside_official_campaign
from .diagnostics import json_safe
from .gate_b_reference import _run_isolated_case
from .gate_c_reference import _load_json, _terminal_metrics, _validated_sqp_report
from .optimization_finish import SqpFinishSettings
from .pybullet_reference import PyBulletReferenceSettings
from .scale_relaxation import RELAXED_UNIFORM_SCALE


GATE_D_CASES = tuple(
    f"CA{coarse}_A2_G{gradation}_R{replicate:02d}"
    for coarse in (2, 3, 4)
    for gradation in (1, 4)
    for replicate in (1, 2, 3)
)
GATE_D_TIME_BUDGET_SECONDS = MappingProxyType(
    {
        "CA2": 600.0,
        "CA3": 1_200.0,
        "CA4": 1_800.0,
    }
)
CANONICAL_CONFIG_FILENAME = "external_campaign_3d_w100.json"
CANONICAL_CONFIG_SHA256 = (
    "f3294e7c8701e0793dc3082541f498a8e93f685ecec7a61751fdef5f4ea67b7c"
)
REPORT_FILENAME = "gate_d_report.json"
REFERENCE_DIRECTORY = "reference"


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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _expected_config_hash(
    config: Path, explicitly_expected: str | None
) -> str | None:
    if explicitly_expected is not None:
        normalized = str(explicitly_expected).strip().lower()
        if len(normalized) != 64 or any(
            character not in "0123456789abcdef" for character in normalized
        ):
            raise ValueError("expected config SHA-256 must contain 64 hex characters")
        return normalized
    if config.name == CANONICAL_CONFIG_FILENAME:
        return CANONICAL_CONFIG_SHA256
    return None


def _zero_terminal_metrics(metrics: Mapping[str, Any]) -> bool:
    expected_names = (
        "contact_count",
        "wall_contact_count",
        "sum_delta_squared",
        "maximum_penetration",
    )
    if set(metrics) != set(expected_names):
        return False
    try:
        values = tuple(float(metrics[name]) for name in expected_names)
    except (TypeError, ValueError):
        return False
    return all(math.isfinite(value) and value == 0.0 for value in values)


def _uniform_scale_policy(report: Mapping[str, Any]) -> dict[str, Any]:
    """Valida la escala estricta 1 o la única alternativa 0.999 aprobada."""

    explicit_scale = "final_uniform_scale" in report
    raw_scale = report.get("final_uniform_scale", 1.0)
    try:
        scale = float(raw_scale)
    except (TypeError, ValueError):
        scale = float("nan")
    preservation = report.get("identity_and_shape")
    relaxation = report.get("uniform_scale_relaxation")
    preservation_scale = (
        preservation.get("uniform_scale")
        if isinstance(preservation, dict)
        else None
    )
    strict_preservation = bool(
        isinstance(preservation, dict)
        and preservation.get("valid") is True
        and preservation.get("rigid_shapes_preserved") is True
        and preservation_scale in (None, 1.0)
    )
    strict = bool(
        math.isfinite(scale)
        and scale == 1.0
        and strict_preservation
        and relaxation in (None, {})
    )
    relaxed = math.isfinite(scale) and scale == RELAXED_UNIFORM_SCALE
    relaxed_evidence = bool(
        relaxed
        and isinstance(relaxation, dict)
        and relaxation.get("success") is True
        and relaxation.get("uniform_scale") == RELAXED_UNIFORM_SCALE
        and _zero_terminal_metrics(relaxation.get("final_metrics", {}))
        and isinstance(relaxation.get("independent_validation"), dict)
        and relaxation["independent_validation"].get("valid") is True
        and isinstance(relaxation.get("uniform_scale_audit"), dict)
        and relaxation["uniform_scale_audit"].get("valid") is True
        and isinstance(preservation, dict)
        and preservation.get("uniform_scale") == RELAXED_UNIFORM_SCALE
        and preservation.get("similar_shapes_preserved") is True
    )
    return {
        "valid": bool(strict or relaxed_evidence),
        "scale_declared_explicitly": explicit_scale,
        "final_uniform_scale": scale if math.isfinite(scale) else None,
        "strict_full_scale": strict,
        "relaxed_scale_allowed": RELAXED_UNIFORM_SCALE,
        "relaxed_scale_used": relaxed,
        "relaxed_evidence_valid": relaxed_evidence,
    }


def _base_report(
    *, case_id: str, config: Path, output: Path, reference: Path, started: float
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "timestamp": _utc_now(),
        "gate": "D",
        "case_id": case_id,
        "reference_only": True,
        "campaign_execution_allowed": False,
        "success": False,
        "reason": "not_evaluated",
        "config_path": str(config),
        "output_directory": str(output),
        "reference_output": str(reference),
        "configuration": {},
        "checks": {},
        "total_seconds": perf_counter() - started,
    }


def run_gate_d_case(
    config_path: str | Path,
    options_path: str | Path,
    case_id: str,
    output_directory: str | Path,
    *,
    pybullet_python: str | Path,
    qp_python: str | Path,
    expected_config_sha256: str | None = None,
    pybullet_settings: PyBulletReferenceSettings | None = None,
    sqp_settings: SqpFinishSettings | None = None,
) -> dict[str, Any]:
    """Ejecuta y valida exactamente un artefacto nuevo de la puerta D."""

    requested_case = str(case_id)
    if requested_case not in GATE_D_CASES:
        allowed = ", ".join(GATE_D_CASES)
        raise ValueError(f"Gate-D runner only accepts: {allowed}")
    started = perf_counter()
    config = Path(config_path).resolve()
    output = assert_outside_official_campaign(output_directory)
    reference = output / REFERENCE_DIRECTORY
    if output.exists():
        raise FileExistsError(f"fresh Gate-D output directory already exists: {output}")
    output.mkdir(parents=True)
    report_path = output / REPORT_FILENAME
    report = _base_report(
        case_id=requested_case,
        config=config,
        output=output,
        reference=reference,
        started=started,
    )

    try:
        expected_hash = _expected_config_hash(config, expected_config_sha256)
        actual_hash = _sha256_file(config)
    except (OSError, ValueError) as exc:
        report["reason"] = "config_preflight_failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["total_seconds"] = perf_counter() - started
        _atomic_json(report_path, report)
        return report
    hash_match = expected_hash is None or actual_hash == expected_hash
    report["configuration"] = {
        "sha256": actual_hash,
        "expected_sha256": expected_hash,
        "canonical_hash_required": expected_hash is not None,
        "match": hash_match,
    }
    if not hash_match:
        report["reason"] = "config_hash_mismatch"
        report["total_seconds"] = perf_counter() - started
        _atomic_json(report_path, report)
        return report

    bullet_options = pybullet_settings or PyBulletReferenceSettings()
    polish_options = sqp_settings or SqpFinishSettings(
        max_iterations=60, handoff_contact_count=16
    )
    report["settings"] = {
        "pybullet": asdict(bullet_options),
        "sqp": asdict(polish_options),
    }
    try:
        reference_report = _run_isolated_case(
            config,
            options_path,
            requested_case,
            reference,
            pybullet_python=pybullet_python,
            qp_python=qp_python,
            allowed_cases=GATE_D_CASES,
            gate="D-reference",
            runner_name="Gate-D",
            pybullet_settings=bullet_options,
            sqp_settings=polish_options,
        )
    except Exception as exc:  # Cierre seguro ante fallos de procesos externos aislados.
        report["reason"] = "reference_execution_raised"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["total_seconds"] = perf_counter() - started
        _atomic_json(report_path, report)
        return report

    try:
        persisted_gate = _load_json(reference / "gate_report.json")
        if persisted_gate != json_safe(reference_report):
            raise ValueError("persisted reference report differs from return value")
        if reference_report.get("case_id") != requested_case:
            raise ValueError("reference case_id differs from requested Gate-D case")
        if reference_report.get("campaign_execution_allowed") is not False:
            raise ValueError("reference report does not forbid campaign execution")
        if reference_report.get("success") is not True:
            raise ValueError("reference pipeline was not successful")
        sqp_report = reference_report.get("sqp_exact")
        if not isinstance(sqp_report, dict):
            raise ValueError("reference report has no SQP result")
        persisted_sqp = _load_json(reference / "sqp_exact" / "report.json")
        if persisted_sqp != json_safe(sqp_report):
            raise ValueError("persisted SQP report differs from reference result")
        full_validation = _validated_sqp_report(
            persisted_sqp, requested_case, label="Gate-D"
        )
        metrics = _terminal_metrics(persisted_sqp)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        report["reason"] = "reference_validation_failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["total_seconds"] = perf_counter() - started
        _atomic_json(report_path, report)
        return report

    preservation = persisted_sqp["identity_and_shape"]
    scale_policy = _uniform_scale_policy(persisted_sqp)
    elapsed = perf_counter() - started
    elapsed_is_finite = math.isfinite(elapsed)
    budget_seconds = GATE_D_TIME_BUDGET_SECONDS[requested_case.split("_", 1)[0]]
    within_budget = bool(
        elapsed_is_finite and elapsed >= 0.0 and elapsed <= budget_seconds
    )
    report["performance_budget"] = {
        "budget_seconds": budget_seconds,
        "elapsed_seconds": elapsed if elapsed_is_finite else None,
        "elapsed_is_finite": elapsed_is_finite,
        "within_budget": within_budget,
    }
    checks = {
        "reference_success": reference_report.get("success") is True,
        "case_id": persisted_sqp.get("case_id") == requested_case,
        "terminal_metrics_zero": _zero_terminal_metrics(metrics),
        "full_validation": full_validation.get("valid") is True,
        "identity_and_shape": (
            preservation.get("valid") is True and scale_policy["valid"] is True
        ),
        "config_hash": hash_match,
        "performance_budget": within_budget,
    }
    report["terminal_metrics"] = metrics
    report["uniform_scale_policy"] = scale_policy
    report["checks"] = checks
    failed_check = next((name for name, passed in checks.items() if not passed), None)
    report["success"] = failed_check is None
    report["reason"] = "case_validated" if failed_check is None else f"{failed_check}_failed"
    report["total_seconds"] = elapsed if elapsed_is_finite else None
    _atomic_json(report_path, report)
    return report


def _parser() -> argparse.ArgumentParser:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Run one isolated Gate-D case")
    parser.add_argument("--case", required=True, choices=GATE_D_CASES, dest="case_id")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--config",
        default=str(repository / "examples" / CANONICAL_CONFIG_FILENAME),
    )
    parser.add_argument(
        "--options",
        default=str(repository / "examples" / "blue_noise_fire_research.json"),
    )
    parser.add_argument(
        "--expected-config-sha256", default=CANONICAL_CONFIG_SHA256
    )
    parser.add_argument(
        "--pybullet-python",
        default="/home/useche/.venvs/delaunay-pybullet/bin/python",
    )
    parser.add_argument(
        "--qp-python", default="/home/useche/.venvs/delaunay-sqp/bin/python"
    )
    parser.add_argument("--max-pybullet-steps", type=int, default=7_200)
    parser.add_argument("--max-sqp-iterations", type=int, default=60)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    report = run_gate_d_case(
        arguments.config,
        arguments.options,
        arguments.case_id,
        arguments.output,
        pybullet_python=arguments.pybullet_python,
        qp_python=arguments.qp_python,
        expected_config_sha256=arguments.expected_config_sha256,
        pybullet_settings=PyBulletReferenceSettings(
            max_steps=arguments.max_pybullet_steps
        ),
        sqp_settings=SqpFinishSettings(
            max_iterations=arguments.max_sqp_iterations,
            handoff_contact_count=16,
        ),
    )
    print(json.dumps(json_safe(report), indent=2, sort_keys=True))
    return 0 if report["success"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "CANONICAL_CONFIG_SHA256",
    "GATE_D_CASES",
    "GATE_D_TIME_BUDGET_SECONDS",
    "run_gate_d_case",
]
