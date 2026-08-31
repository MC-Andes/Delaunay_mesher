"""Ejecutor aislado de reproducibilidad para la puerta C de validación.

La puerta C repite exactamente uno de los seis casos de la puerta B en un
directorio de salida nuevo y explícito, y compara el artefacto SQP aceptado con
una referencia ya validada. No permite ejecutar ni reanudar una campaña.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct
import tempfile
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np

from ..campaign_protection import assert_outside_official_campaign
from .diagnostics import json_safe
from .gate_b_reference import GATE_B_CASES, run_gate_b_case
from .optimization_finish import SqpFinishSettings
from .pybullet_reference import PyBulletReferenceSettings
from .scale_relaxation import RELAXED_UNIFORM_SCALE
from .sqp_exact_finish import sqp_worker_provenance_valid


REPORT_FILENAME = "gate_c_report.json"
REPETITION_DIRECTORY = "gate_b_repeat"
EXPECTED_EXPORTED_ARTIFACTS = frozenset(
    {
        "Input_aristas.txt",
        "Input_caras.txt",
        "Input_nodos.txt",
        "input_elements.txt",
    }
)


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


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return payload


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _update_shape(digest: Any, shape: Sequence[int]) -> None:
    digest.update(struct.pack("<Q", len(shape)))
    for value in shape:
        digest.update(struct.pack("<Q", int(value)))


def _pose_semantics(path: Path) -> dict[str, Any]:
    """Resume los valores de pose, no los metadatos NPZ ni la estructura ZIP."""

    with np.load(path, allow_pickle=False) as payload:
        missing = {
            name
            for name in ("particle_ids", "centers", "orientations")
            if name not in payload.files
        }
        if missing:
            raise ValueError(f"pose file is missing arrays: {sorted(missing)}")
        raw_ids = np.asarray(payload["particle_ids"])
        centers = np.asarray(payload["centers"], dtype="<f8")
        orientations = np.asarray(payload["orientations"], dtype="<f8")
    if raw_ids.ndim != 1:
        raise ValueError("particle_ids must be a one-dimensional array")
    particle_ids = tuple(str(value) for value in raw_ids.tolist())
    count = len(particle_ids)
    if centers.shape != (count, 3) or orientations.shape != (count, 3, 3):
        raise ValueError("pose arrays do not match the particle ID count")
    if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(orientations)):
        raise ValueError("pose arrays must be finite")

    identifier_digest = hashlib.sha256()
    identifier_digest.update(b"packing-particle-ids-v1\0")
    identifier_digest.update(struct.pack("<Q", count))
    for particle_id in particle_ids:
        encoded = particle_id.encode("utf-8")
        identifier_digest.update(struct.pack("<Q", len(encoded)))
        identifier_digest.update(encoded)

    semantic_digest = hashlib.sha256()
    semantic_digest.update(b"packing-rigid-pose-v1\0")
    semantic_digest.update(identifier_digest.digest())
    for name, array in (("centers", centers), ("orientations", orientations)):
        semantic_digest.update(name.encode("ascii") + b"\0")
        _update_shape(semantic_digest, array.shape)
        semantic_digest.update(np.ascontiguousarray(array, dtype="<f8").tobytes())
    return {
        "particle_ids": particle_ids,
        "particle_count": count,
        "particle_ids_sha256": identifier_digest.hexdigest(),
        "semantic_pose_sha256": semantic_digest.hexdigest(),
    }


def _validated_sqp_report(
    report: Mapping[str, Any], requested_case: str, *, label: str
) -> dict[str, Any]:
    if report.get("case_id") != requested_case:
        raise ValueError(f"{label} case_id does not match the requested Gate-C case")
    if report.get("success") is not True:
        raise ValueError(f"{label} SQP report was not successful")
    if report.get("campaign_execution_allowed") is not False:
        raise ValueError(f"{label} SQP report does not forbid campaign execution")
    if report.get("terminal_scale_policy") != "full_scale_first":
        raise ValueError(f"{label} SQP report did not use the historical scale order")
    if report.get("full_scale_solver_attempted") is not True:
        raise ValueError(f"{label} SQP report did not execute the full-scale solver")
    if not isinstance(report.get("sqp"), dict):
        raise ValueError(f"{label} SQP report omits its executed SQP stage")
    if not sqp_worker_provenance_valid(report):
        raise ValueError(f"{label} SQP worker execution provenance is invalid")
    full_validation = report.get("full_validation")
    if not isinstance(full_validation, dict) or full_validation.get("valid") is not True:
        raise ValueError(f"{label} SQP report is not fully valid")
    preservation = report.get("identity_and_shape")
    if not isinstance(preservation, dict) or preservation.get("valid") is not True:
        raise ValueError(f"{label} SQP report did not preserve particle identities/shapes")
    scale = report.get("final_uniform_scale", 1.0)
    if scale == 1.0:
        if report.get("uniform_scale_relaxation_attempts") != []:
            raise ValueError(f"{label} full-scale SQP report has relaxation attempts")
        if preservation.get("rigid_shapes_preserved") is not True:
            raise ValueError(f"{label} strict SQP report is not rigid/full-scale")
    elif scale == RELAXED_UNIFORM_SCALE:
        relaxation = report.get("uniform_scale_relaxation")
        if (
            preservation.get("similar_shapes_preserved") is not True
            or preservation.get("uniform_scale") != RELAXED_UNIFORM_SCALE
            or not isinstance(relaxation, dict)
            or relaxation.get("attempted") is not True
            or relaxation.get("success") is not True
            or relaxation.get("uniform_scale") != RELAXED_UNIFORM_SCALE
            or not isinstance(relaxation.get("independent_validation"), dict)
            or relaxation["independent_validation"].get("valid") is not True
            or not isinstance(relaxation.get("uniform_scale_audit"), dict)
            or relaxation["uniform_scale_audit"].get("valid") is not True
        ):
            raise ValueError(f"{label} relaxed-scale evidence is incomplete")
        if report.get("uniform_scale_relaxation_attempts") != [
            {
                "attempt_order": "after_full_scale_solver_exhaustion",
                "accepted": True,
                "evidence": relaxation,
            }
        ]:
            raise ValueError(f"{label} relaxed-scale attempt order is malformed")
    else:
        raise ValueError(f"{label} SQP report declares an unapproved scale")
    return dict(full_validation)


def _terminal_stage(report: Mapping[str, Any]) -> Mapping[str, Any]:
    scale_relaxation = report.get("uniform_scale_relaxation")
    if (
        isinstance(scale_relaxation, dict)
        and scale_relaxation.get("success") is True
        and scale_relaxation.get("uniform_scale") == RELAXED_UNIFORM_SCALE
        and isinstance(scale_relaxation.get("independent_validation"), dict)
        and scale_relaxation["independent_validation"].get("valid") is True
        and isinstance(scale_relaxation.get("uniform_scale_audit"), dict)
        and scale_relaxation["uniform_scale_audit"].get("valid") is True
    ):
        return scale_relaxation
    continuation = report.get("continuation_stages")
    if isinstance(continuation, list) and continuation:
        last = continuation[-1]
        if not isinstance(last, dict) or not isinstance(last.get("report"), dict):
            raise ValueError("malformed continuation stage in SQP report")
        return last["report"]
    residual_escape = report.get("residual_rotation_escape")
    if isinstance(residual_escape, dict):
        exact_validation = residual_escape.get("exact_validation")
        if isinstance(exact_validation, dict):
            return exact_validation
    for name in ("final_exact", "post_exact_sqp", "exact_handoff", "sqp"):
        stage = report.get(name)
        if isinstance(stage, dict):
            return stage
    raise ValueError("SQP report has no terminal optimization stage")


def _terminal_metrics(report: Mapping[str, Any]) -> dict[str, Any]:
    stage = _terminal_stage(report)
    final_metrics = stage.get("final_metrics")
    if isinstance(final_metrics, dict):
        required = (
            "contact_count",
            "wall_contact_count",
            "sum_delta_squared",
            "maximum_penetration",
        )
        if any(name not in final_metrics for name in required):
            raise ValueError("terminal SQP metrics are incomplete")
        return {name: final_metrics[name] for name in required}
    required_exact = (
        "final_contacts",
        "wall_violations",
        "sum_delta_squared",
        "maximum_penetration",
    )
    if any(name not in stage for name in required_exact):
        raise ValueError("terminal exact-finish metrics are incomplete")
    return {
        "contact_count": stage["final_contacts"],
        "wall_contact_count": stage["wall_violations"],
        "sum_delta_squared": stage["sum_delta_squared"],
        "maximum_penetration": stage["maximum_penetration"],
    }


def _artifact_paths(
    sqp_directory: Path, full_validation: Mapping[str, Any]
) -> dict[str, Path]:
    artifacts = full_validation.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError("full validation does not declare exported artifacts")
    if set(artifacts) != EXPECTED_EXPORTED_ARTIFACTS:
        raise ValueError("full validation does not declare the four canonical exports")
    validation_root = (sqp_directory / "validation").resolve()
    paths: dict[str, Path] = {}
    for logical_name, raw_relative in artifacts.items():
        if not isinstance(logical_name, str) or not isinstance(raw_relative, str):
            raise ValueError("artifact names and paths must be strings")
        relative = Path(raw_relative)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"unsafe exported artifact path: {raw_relative}")
        if relative.parts and relative.parts[0] == "validation":
            relative = Path(*relative.parts[1:])
        candidate = (validation_root / relative).resolve()
        if candidate != validation_root and validation_root not in candidate.parents:
            raise ValueError(f"exported artifact escapes validation directory: {raw_relative}")
        if not candidate.is_file():
            raise FileNotFoundError(f"missing exported artifact: {candidate}")
        paths[logical_name] = candidate
    return paths


def _artifact_hashes(
    sqp_directory: Path, full_validation: Mapping[str, Any]
) -> dict[str, str]:
    return {
        name: _sha256_file(path)
        for name, path in sorted(_artifact_paths(sqp_directory, full_validation).items())
    }


def _base_report(
    *, case_id: str, baseline: Path, output: Path, repetition: Path, started: float
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "timestamp": _utc_now(),
        "gate": "C",
        "case_id": case_id,
        "reference_only": True,
        "campaign_execution_allowed": False,
        "success": False,
        "reason": "not_evaluated",
        "baseline_sqp_dir": str(baseline),
        "output_directory": str(output),
        "repetition_output": str(repetition),
        "comparisons": {},
        "total_seconds": perf_counter() - started,
    }


def run_gate_c_case(
    config_path: str | Path,
    options_path: str | Path,
    case_id: str,
    baseline_sqp_dir: str | Path,
    output_directory: str | Path,
    *,
    pybullet_python: str | Path,
    qp_python: str | Path,
    pybullet_settings: PyBulletReferenceSettings | None = None,
    sqp_settings: SqpFinishSettings | None = None,
) -> dict[str, Any]:
    """Repite un caso aceptado de puerta B y compara exactamente sus artefactos finales."""

    requested_case = str(case_id)
    if requested_case not in GATE_B_CASES:
        allowed = ", ".join(GATE_B_CASES)
        raise ValueError(f"Gate-C runner only accepts: {allowed}")
    started = perf_counter()
    output = assert_outside_official_campaign(output_directory)
    baseline = Path(baseline_sqp_dir).resolve()
    repetition = output / REPETITION_DIRECTORY
    report_path = output / REPORT_FILENAME
    if (
        baseline == output
        or baseline in output.parents
        or output in baseline.parents
    ):
        raise ValueError("Gate-C output and baseline SQP directories must not overlap")
    if repetition.exists():
        raise FileExistsError(f"fresh Gate-C repetition directory already exists: {repetition}")
    report = _base_report(
        case_id=requested_case,
        baseline=baseline,
        output=output,
        repetition=repetition,
        started=started,
    )

    try:
        baseline_report = _load_json(baseline / "report.json")
        baseline_validation = _validated_sqp_report(
            baseline_report, requested_case, label="baseline"
        )
        baseline_pose = _pose_semantics(baseline / "final_poses.npz")
        baseline_hashes = _artifact_hashes(baseline, baseline_validation)
        baseline_metrics = _terminal_metrics(baseline_report)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        report["reason"] = "baseline_preflight_failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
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
        repeated_gate = run_gate_b_case(
            config_path,
            options_path,
            requested_case,
            repetition,
            pybullet_python=pybullet_python,
            qp_python=qp_python,
            pybullet_settings=bullet_options,
            sqp_settings=polish_options,
        )
    except Exception as exc:  # Cierre seguro ante fallos de procesos aislados externos.
        report["reason"] = "gate_b_repetition_raised"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["total_seconds"] = perf_counter() - started
        _atomic_json(report_path, report)
        return report

    report["repeated_gate_b_success"] = repeated_gate.get("success") is True
    try:
        persisted_gate = _load_json(repetition / "gate_report.json")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        report["reason"] = "repetition_gate_report_missing_or_invalid"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["total_seconds"] = perf_counter() - started
        _atomic_json(report_path, report)
        return report
    if persisted_gate != json_safe(repeated_gate):
        report["reason"] = "repetition_gate_report_mismatch"
        report["total_seconds"] = perf_counter() - started
        _atomic_json(report_path, report)
        return report
    if repeated_gate.get("case_id") != requested_case:
        report["reason"] = "repetition_case_mismatch"
        report["total_seconds"] = perf_counter() - started
        _atomic_json(report_path, report)
        return report
    if repeated_gate.get("success") is not True:
        report["reason"] = "gate_b_repetition_failed"
        report["total_seconds"] = perf_counter() - started
        _atomic_json(report_path, report)
        return report
    repeated_sqp = repeated_gate.get("sqp_exact")
    if not isinstance(repeated_sqp, dict):
        report["reason"] = "repetition_sqp_report_missing"
        report["total_seconds"] = perf_counter() - started
        _atomic_json(report_path, report)
        return report

    repeated_directory = repetition / "sqp_exact"
    try:
        persisted_sqp = _load_json(repeated_directory / "report.json")
        if persisted_sqp != json_safe(repeated_sqp):
            raise ValueError("persisted SQP report differs from Gate-B return value")
        repeated_validation = _validated_sqp_report(
            persisted_sqp, requested_case, label="repetition"
        )
        repeated_pose = _pose_semantics(repeated_directory / "final_poses.npz")
        repeated_hashes = _artifact_hashes(repeated_directory, repeated_validation)
        repeated_metrics = _terminal_metrics(persisted_sqp)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        report["reason"] = "repetition_preflight_failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["total_seconds"] = perf_counter() - started
        _atomic_json(report_path, report)
        return report

    ids_match = baseline_pose["particle_ids"] == repeated_pose["particle_ids"]
    pose_match = (
        baseline_pose["semantic_pose_sha256"]
        == repeated_pose["semantic_pose_sha256"]
    )
    artifacts_match = baseline_hashes == repeated_hashes
    metrics_match = baseline_metrics == repeated_metrics
    validation_match = baseline_validation == repeated_validation
    algorithm_signature_baseline = {
        "settings": baseline_report.get("settings"),
        "maximum_alternating_cycles": baseline_report.get(
            "maximum_alternating_cycles"
        ),
        "terminal_scale_policy": baseline_report.get("terminal_scale_policy"),
        "full_scale_solver_attempted": baseline_report.get(
            "full_scale_solver_attempted"
        ),
        "sqp_worker_executed": baseline_report.get("sqp_worker_executed"),
    }
    algorithm_signature_repetition = {
        "settings": repeated_sqp.get("settings"),
        "maximum_alternating_cycles": repeated_sqp.get(
            "maximum_alternating_cycles"
        ),
        "terminal_scale_policy": repeated_sqp.get("terminal_scale_policy"),
        "full_scale_solver_attempted": repeated_sqp.get(
            "full_scale_solver_attempted"
        ),
        "sqp_worker_executed": repeated_sqp.get("sqp_worker_executed"),
    }
    algorithm_match = (
        algorithm_signature_baseline == algorithm_signature_repetition
    )
    report["comparisons"] = {
        "case_id": {
            "baseline": baseline_report.get("case_id"),
            "repetition": repeated_sqp.get("case_id"),
            "match": baseline_report.get("case_id") == repeated_sqp.get("case_id"),
        },
        "particle_ids": {
            "baseline_count": baseline_pose["particle_count"],
            "repetition_count": repeated_pose["particle_count"],
            "baseline_sha256": baseline_pose["particle_ids_sha256"],
            "repetition_sha256": repeated_pose["particle_ids_sha256"],
            "match": ids_match,
        },
        "semantic_pose_sha256": {
            "baseline": baseline_pose["semantic_pose_sha256"],
            "repetition": repeated_pose["semantic_pose_sha256"],
            "match": pose_match,
        },
        "exported_file_sha256": {
            "baseline": baseline_hashes,
            "repetition": repeated_hashes,
            "match": artifacts_match,
        },
        "terminal_metrics": {
            "baseline": baseline_metrics,
            "repetition": repeated_metrics,
            "match": metrics_match,
        },
        "full_validation": {
            "baseline": baseline_validation,
            "repetition": repeated_validation,
            "match": validation_match,
        },
        "algorithm_parameters": {
            "baseline": algorithm_signature_baseline,
            "repetition": algorithm_signature_repetition,
            "match": algorithm_match,
        },
    }
    failed_reason = next(
        (
            reason
            for condition, reason in (
                (not ids_match, "particle_ids_mismatch"),
                (not pose_match, "semantic_pose_mismatch"),
                (not artifacts_match, "exported_file_hash_mismatch"),
                (not metrics_match, "terminal_metrics_mismatch"),
                (not validation_match, "full_validation_mismatch"),
                (not algorithm_match, "algorithm_parameters_mismatch"),
            )
            if condition
        ),
        None,
    )
    report["success"] = failed_reason is None
    report["reason"] = failed_reason or "exactly_reproducible"
    report["total_seconds"] = perf_counter() - started
    _atomic_json(report_path, report)
    return report


def _parser() -> argparse.ArgumentParser:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Repeat and verify one Gate-C case")
    parser.add_argument("--case", required=True, choices=GATE_B_CASES, dest="case_id")
    parser.add_argument("--baseline-sqp-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--config",
        default=str(repository / "examples" / "external_campaign_3d_w100.json"),
    )
    parser.add_argument(
        "--options",
        default=str(repository / "examples" / "blue_noise_fire_research.json"),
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
    report = run_gate_c_case(
        arguments.config,
        arguments.options,
        arguments.case_id,
        arguments.baseline_sqp_dir,
        arguments.output,
        pybullet_python=arguments.pybullet_python,
        qp_python=arguments.qp_python,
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


__all__ = ["run_gate_c_case"]
