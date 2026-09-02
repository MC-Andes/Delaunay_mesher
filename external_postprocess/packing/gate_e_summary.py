"""Auditor con cierre seguro para los canarios de producción aislados de puerta E.

Este módulo solo lee evidencias producidas por :mod:`packing_benchmark`. No
ejecuta casos de empaquetamiento y su resumen nunca autoriza la campaña de 72
casos. Un resultado correcto solo indica que la lista blanca exacta de canarios
está completa, es válida, cumple el presupuesto y es reproducible donde se exige.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np

from ..config import load_config
from ..packing_benchmark import production_source_bundle, validation_export_bundle
from .diagnostics import json_safe
from .pybullet_sqp_exact import (
    BACKEND_ALGORITHM_VERSION,
    PyBulletSqpExactSettings,
)
from .scale_relaxation import RELAXED_UNIFORM_SCALE
from .sqp_exact_finish import sqp_worker_provenance_valid


SUMMARY_FILENAME = "gate_e_summary.json"
PRODUCTION_CONFIG_FILENAME = "external_campaign_3d_w100_pybullet_sqp_exact.json"
PRODUCTION_CONFIG_SHA256 = (
    "709206cc95ab9e416f9410211024bac2329200b21994461b7e50c99f95d968d1"
)
PRODUCTION_BACKEND = "pybullet_sqp_exact"

REPRODUCIBILITY_RUNS = (
    "CA2_A2_G1_R01_run02",
    "CA2_A2_G1_R01_run03",
)
SINGLE_CANARY_RUNS = (
    "CA4_A2_G1_R02_run01",
    "CA4_A2_G4_R03_run01",
    "CA1_A2_G2_R01_run01",
    "CA2_A2_G3_R02_run01",
    "CA3_A2_G2_R03_run01",
    "CA4_A1_G2_R01_run01",
    "CA4_A3_G3_R03_run01",
)
GATE_E_RUNS = REPRODUCIBILITY_RUNS + SINGLE_CANARY_RUNS
RUN_TO_CASE = {
    run_id: run_id.rsplit("_run", 1)[0]
    for run_id in GATE_E_RUNS
}
EXPECTED_SCALE_BY_RUN = {
    "CA2_A2_G1_R01_run02": 1.0,
    "CA2_A2_G1_R01_run03": 1.0,
    "CA4_A2_G1_R02_run01": RELAXED_UNIFORM_SCALE,
}
PERFORMANCE_BUDGET_SECONDS = {
    "CA1": 600.0,
    "CA2": 600.0,
    "CA3": 1200.0,
    "CA4": 1800.0,
}
TERMINAL_METRICS = (
    "contact_count",
    "wall_contact_count",
    "sum_delta_squared",
    "maximum_penetration",
)
OUTER_METRICS = {
    "contact_count": "final_contacts",
    "wall_contact_count": "wall_violations",
    "sum_delta_squared": "overlap_squared_sum",
    "maximum_penetration": "maximum_overlap",
}
EXPORT_FILENAMES = (
    "Input_aristas.txt",
    "Input_caras.txt",
    "Input_nodos.txt",
    "input_elements.txt",
)
WORKER_SCRIPT_PATHS = {
    "pybullet_worker_script": Path(
        "external_postprocess/packing/pybullet_reference_worker.py"
    ),
    "sqp_worker_script": Path(
        "external_postprocess/packing/optimization_finish_worker.py"
    ),
}
REQUIREMENTS_PATH = Path("requirements.txt")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(json_safe(payload), handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_sha256(value: Any) -> str:
    encoded = json.dumps(
        json_safe(value), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _strict_json_object(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _strict_json_loads(raw: str | bytes, *, label: str) -> Any:
    try:
        return json.loads(raw, object_pairs_hook=_strict_json_object)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {label}: {exc}") from exc


def _read_json_and_hash(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    value = _strict_json_loads(raw, label=str(path))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value, hashlib.sha256(raw).hexdigest()


def _require_descendant(path: Path, root: Path, *, label: str) -> None:
    resolved = path.resolve()
    resolved_root = root.resolve()
    if resolved == resolved_root or resolved_root not in resolved.parents:
        raise ValueError(f"{label} escapes its approved root")


def _reject_symlink_components(path: Path, root: Path, *, label: str) -> None:
    lexical_root = Path(os.path.abspath(os.fspath(root)))
    lexical_path = Path(os.path.abspath(os.fspath(path)))
    try:
        relative = lexical_path.relative_to(lexical_root)
    except ValueError as exc:
        raise ValueError(f"{label} is not lexically below the repository") from exc
    current = lexical_root
    if current.is_symlink():
        raise ValueError("repository root must not be a symlink")
    for component in relative.parts:
        current = current / component
        if current.is_symlink():
            raise ValueError(f"symlink is forbidden in {label}: {current}")


def _outside_official_campaign(repository: Path, candidate: Path) -> bool:
    official = (repository / "output" / "external_campaign_3d_w100").resolve(
        strict=False
    )
    resolved = candidate.resolve(strict=False)
    return not (
        resolved == official
        or official in resolved.parents
        or resolved in official.parents
    )


def _require_equal(actual: Any, expected: Any, message: str) -> None:
    if actual != expected:
        raise ValueError(message)


def _require_true(value: Any, message: str) -> None:
    if value is not True:
        raise ValueError(message)


def _finite_number(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    return result


def _positive_integer(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _zero_metrics(value: Any, *, label: str) -> dict[str, int | float]:
    if not isinstance(value, Mapping) or set(value) != set(TERMINAL_METRICS):
        raise ValueError(f"{label} does not contain the exact metric whitelist")
    result: dict[str, int | float] = {}
    for name in TERMINAL_METRICS:
        number = _finite_number(value[name], label=f"{label}.{name}")
        if number != 0.0:
            raise ValueError(f"{label}.{name} is not exactly zero")
        result[name] = value[name]
    return result


def _validate_independent_evidence(value: Any, *, label: str) -> None:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} is missing")
    _require_true(value.get("valid"), f"{label} is invalid")
    _require_equal(value.get("overlap_count"), 0, f"{label} has overlaps")
    _require_equal(value.get("outside_count"), 0, f"{label} has outside particles")
    for name in (
        "overlap_pairs",
        "outside_indices",
        "non_finite_indices",
        "invalid_orientation_indices",
        "inconsistent_measure_indices",
    ):
        _require_equal(value.get(name), [], f"{label}.{name} is not empty")
    _require_true(
        value.get("independent_sat_rebuild"),
        f"{label} did not rebuild SAT geometry",
    )
    _require_true(
        value.get("independent_sat_cache_rebuilt_from_raw"),
        f"{label} did not rebuild SAT cache from raw geometry",
    )
    _require_equal(
        value.get("independent_pair_enumeration"),
        "all_combinations",
        f"{label} did not enumerate all combinations",
    )


def _validated_scale(backend_report: Mapping[str, Any]) -> tuple[float, dict[str, Any]]:
    scale = _finite_number(
        backend_report.get("final_uniform_scale"),
        label="backend_report.final_uniform_scale",
    )
    if scale not in (1.0, RELAXED_UNIFORM_SCALE):
        raise ValueError("final_uniform_scale is not an approved scale")
    _require_equal(
        backend_report.get("terminal_scale_policy"),
        "full_scale_first",
        "historical Gate-E evidence changed the terminal scale order",
    )
    _require_true(
        backend_report.get("full_scale_solver_attempted"),
        "historical Gate-E evidence did not execute the full-scale solver",
    )
    finish_report = backend_report.get("sqp_exact")
    if not isinstance(finish_report, Mapping):
        raise ValueError("historical Gate-E evidence has no SQP finish report")
    _require_equal(
        finish_report.get("terminal_scale_policy"),
        "full_scale_first",
        "inner Gate-E SQP report changed the terminal scale order",
    )
    _require_true(
        finish_report.get("full_scale_solver_attempted"),
        "inner Gate-E SQP report did not execute the full-scale solver",
    )
    _require_equal(
        finish_report.get("sqp_worker_executed"),
        backend_report.get("sqp_worker_executed"),
        "inner and outer Gate-E SQP worker provenance differ",
    )
    if not sqp_worker_provenance_valid(finish_report):
        raise ValueError("historical Gate-E SQP worker provenance is invalid")
    if not isinstance(finish_report.get("sqp"), Mapping):
        raise ValueError("historical Gate-E evidence has no executed SQP stage")
    relaxation_attempts = finish_report.get("uniform_scale_relaxation_attempts")
    preservation = backend_report.get("identity_and_shape")
    if not isinstance(preservation, Mapping):
        raise ValueError("backend identity_and_shape evidence is missing")
    _require_true(preservation.get("valid"), "backend identity_and_shape is invalid")
    _require_true(
        preservation.get("identities_preserved"),
        "backend particle identities were not preserved",
    )
    _require_true(
        preservation.get("similar_shapes_preserved"),
        "backend similar shapes were not preserved",
    )
    _require_equal(
        preservation.get("uniform_scale"),
        scale,
        "backend preservation scale differs from terminal scale",
    )
    relaxation = backend_report.get("uniform_scale_relaxation")
    if scale == 1.0:
        _require_equal(
            relaxation_attempts,
            [],
            "full-scale Gate-E result declares unexpected relaxation attempts",
        )
        _require_true(
            backend_report.get("full_scale_solver_succeeded"),
            "full-scale result does not declare solver success",
        )
        _require_equal(relaxation, None, "full-scale result declares a relaxation")
        _require_true(
            preservation.get("rigid_shapes_preserved"),
            "full-scale result did not preserve rigid shapes",
        )
        return scale, {
            "valid": True,
            "final_uniform_scale": scale,
            "strict_full_scale": True,
            "relaxed_scale_used": False,
            "relaxed_evidence_valid": False,
        }

    _require_equal(
        backend_report.get("full_scale_solver_succeeded"),
        False,
        "relaxed result does not declare full-scale failure",
    )
    _require_equal(
        preservation.get("rigid_shapes_preserved"),
        False,
        "relaxed result incorrectly declares rigid shape preservation",
    )
    if not isinstance(relaxation, Mapping):
        raise ValueError("relaxed result has no uniform-scale evidence")
    _require_true(
        relaxation.get("attempted"),
        "uniform-scale relaxation was not declared attempted",
    )
    _require_equal(
        relaxation_attempts,
        [
            {
                "attempt_order": "after_full_scale_solver_exhaustion",
                "accepted": True,
                "evidence": relaxation,
            }
        ],
        "historical Gate-E fallback attempt order is malformed",
    )
    _require_true(relaxation.get("success"), "uniform-scale relaxation failed")
    _require_equal(
        relaxation.get("uniform_scale"),
        RELAXED_UNIFORM_SCALE,
        "relaxation scale is not the approved value",
    )
    _zero_metrics(relaxation.get("final_metrics"), label="relaxation.final_metrics")
    independent = relaxation.get("independent_validation")
    audit = relaxation.get("uniform_scale_audit")
    if not isinstance(audit, Mapping):
        raise ValueError("uniform-scale audit is missing")
    _validate_independent_evidence(
        independent, label="relaxed independent validation"
    )
    _require_true(audit.get("valid"), "uniform-scale audit is invalid")
    _require_equal(
        audit.get("audit_type"),
        "relaxed_uniform_scale",
        "uniform-scale audit type is invalid",
    )
    _require_equal(
        audit.get("expected_scale"),
        RELAXED_UNIFORM_SCALE,
        "uniform-scale audit expected scale is invalid",
    )
    _require_equal(
        audit.get("invalid_indices"), [], "uniform-scale audit has invalid particles"
    )
    _require_true(
        audit.get("identity_pose_facets_and_uniform_scale_valid"),
        "uniform-scale semantic audit is invalid",
    )
    _require_equal(
        audit.get("valid_particles"),
        audit.get("particle_count"),
        "uniform-scale audit did not validate every particle",
    )
    return scale, {
        "valid": True,
        "final_uniform_scale": scale,
        "strict_full_scale": False,
        "relaxed_scale_used": True,
        "relaxed_scale_allowed": RELAXED_UNIFORM_SCALE,
        "relaxed_evidence_valid": True,
    }


def _validate_production_parameters(
    report: Mapping[str, Any], config: Mapping[str, Any]
) -> None:
    placement = config.get("placement")
    if not isinstance(placement, Mapping):
        raise ValueError("production configuration placement section is missing")
    _require_equal(
        placement.get("backend"),
        PRODUCTION_BACKEND,
        "configuration does not select the production backend",
    )
    expected_overrides = placement.get(PRODUCTION_BACKEND)
    if not isinstance(expected_overrides, Mapping):
        raise ValueError("production backend configuration section is missing")
    backend = report.get("backend")
    if not isinstance(backend, Mapping):
        raise ValueError("benchmark backend evidence is missing")
    parameters = backend.get("parameters")
    if not isinstance(parameters, Mapping):
        raise ValueError("benchmark backend parameters are missing")
    _require_equal(
        parameters.get("overrides"),
        expected_overrides,
        "benchmark used overrides different from the production configuration",
    )
    expected_placement = {
        name: placement[name]
        for name in (
            "max_attempts_per_particle",
            "max_restarts",
            "clearance",
            "tolerance",
            "relaxation_steps",
        )
    }
    _require_equal(
        parameters.get("placement_settings"),
        expected_placement,
        "benchmark placement settings differ from production configuration",
    )
    _require_equal(
        backend.get("parameter_hash"),
        _json_sha256(parameters),
        "benchmark parameter hash does not match persisted parameters",
    )


def _expected_backend_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    placement = config.get("placement")
    if not isinstance(placement, Mapping):
        raise ValueError("production configuration placement section is missing")
    raw = placement.get(PRODUCTION_BACKEND)
    if not isinstance(raw, Mapping):
        raise ValueError("production backend configuration section is missing")
    return json_safe(asdict(PyBulletSqpExactSettings.from_mapping(raw)))


def _validate_execution_source_bundle(
    report: Mapping[str, Any], current_bundle: Mapping[str, Any]
) -> dict[str, Any]:
    persisted = report.get("production_source_bundle")
    if not isinstance(persisted, Mapping):
        raise ValueError("execution-time production source bundle is missing")
    _require_equal(
        dict(persisted),
        dict(current_bundle),
        "execution-time production source bundle differs from current repository",
    )
    _require_true(
        report.get("production_source_bundle_stable"),
        "production source bundle changed during benchmark execution",
    )
    _require_equal(
        report.get("production_source_bundle_end_sha256"),
        persisted.get("bundle_sha256"),
        "final production source bundle hash differs from execution start",
    )
    return dict(persisted)


def _validate_backend_environment(
    *,
    repository: Path,
    config: Mapping[str, Any],
    backend_report: Mapping[str, Any],
    execution_source_bundle_sha256: str,
) -> dict[str, Any]:
    expected_settings = _expected_backend_settings(config)
    _require_equal(
        backend_report.get("backend_settings"),
        expected_settings,
        "inner backend settings differ from resolved production settings",
    )
    workers = expected_settings.get("workers")
    if not isinstance(workers, Mapping):
        raise ValueError("resolved production worker settings are missing")
    paths = backend_report.get("paths")
    if not isinstance(paths, Mapping):
        raise ValueError("effective backend paths are missing")
    _require_equal(
        set(paths),
        {"pybullet_python", "sqp_python", *WORKER_SCRIPT_PATHS},
        "effective backend path whitelist is not exact",
    )
    effective_paths: dict[str, str] = {}
    for name in ("pybullet_python", "sqp_python"):
        configured = workers.get(name)
        declared = paths.get(name)
        if not isinstance(configured, str) or not Path(configured).is_absolute():
            raise ValueError(f"configured {name} is not an absolute launcher path")
        _require_equal(
            declared,
            configured,
            f"effective {name} differs from the configured venv launcher",
        )
        launcher = Path(configured)
        if not launcher.is_file() or not os.access(launcher, os.X_OK):
            raise ValueError(f"configured {name} is not an executable file")
    # El lanzador no se resuelve deliberadamente. Los lanzadores de entornos
    # virtuales suelen apuntar a un intérprete base y resolverlos pierde el entorno.
        effective_paths[name] = configured
    for name, relative in WORKER_SCRIPT_PATHS.items():
        expected = repository / relative
        _require_descendant(expected, repository, label=name)
        if expected.is_symlink() or not expected.is_file():
            raise ValueError(f"{name} is not a regular repository file")
        _require_equal(
            paths.get(name),
            str(expected.resolve()),
            f"effective {name} is not the expected repository worker",
        )
        effective_paths[name] = str(expected.resolve())

    versions = backend_report.get("versions")
    if not isinstance(versions, Mapping):
        raise ValueError("backend dependency versions are missing")
    normalized_versions: dict[str, Any] = {}
    for name in (
        "controller_python",
        "controller_executable",
        "numpy",
        "pybullet_distribution",
    ):
        value = versions.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"backend version {name} is empty")
        normalized_versions[name] = value.strip()
    api = versions.get("pybullet_api_version")
    if isinstance(api, bool) or not isinstance(api, (int, str)) or not str(api).strip():
        raise ValueError("backend PyBullet API version is empty")
    normalized_versions["pybullet_api_version"] = api
    worker_executed = backend_report.get("sqp_worker_executed")
    if not isinstance(worker_executed, bool):
        raise ValueError("backend SQP worker execution flag is missing")
    normalized_versions["sqp_worker_executed"] = worker_executed
    osqp_versions = versions.get("osqp")
    if worker_executed:
        for name in (
            "sqp_worker_python",
            "sqp_worker_executable",
            "sqp_numpy",
        ):
            value = versions.get(name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"backend version {name} is empty")
            normalized_versions[name] = value.strip()
        if (
            not isinstance(osqp_versions, list)
            or not osqp_versions
            or any(
                not isinstance(value, str) or not value.strip()
                for value in osqp_versions
            )
        ):
            raise ValueError("backend OSQP version list is empty or malformed")
        normalized_osqp = [value.strip() for value in osqp_versions]
        _require_equal(
            normalized_osqp,
            sorted(set(normalized_osqp)),
            "backend OSQP versions are not canonical and unique",
        )
        normalized_versions["osqp"] = normalized_osqp
    else:
        _require_equal(
            osqp_versions,
            [],
            "unexecuted SQP worker declares OSQP versions",
        )
        for name in (
            "sqp_worker_python",
            "sqp_worker_executable",
            "sqp_numpy",
        ):
            _require_equal(
                versions.get(name),
                None,
                f"unexecuted SQP worker declares {name}",
            )
            normalized_versions[name] = None
        normalized_versions["osqp"] = []

    pybullet_report = backend_report.get("pybullet")
    if not isinstance(pybullet_report, Mapping):
        raise ValueError("PyBullet worker report is missing")
    worker_environment = pybullet_report.get("environment")
    if not isinstance(worker_environment, Mapping):
        raise ValueError("PyBullet worker environment is missing")
    _require_equal(
        worker_environment.get("connection_mode"),
        "DIRECT",
        "PyBullet worker did not use DIRECT mode",
    )
    _require_equal(
        worker_environment.get("controller_executable"),
        normalized_versions["controller_executable"],
        "PyBullet report and backend controller executables differ",
    )
    _require_equal(
        worker_environment.get("worker_executable"),
        workers.get("pybullet_python"),
        "PyBullet worker executable differs from the configured venv launcher",
    )
    _require_equal(
        worker_environment.get("pybullet_distribution"),
        normalized_versions["pybullet_distribution"],
        "PyBullet worker and backend distribution versions differ",
    )
    _require_equal(
        worker_environment.get("pybullet_api_version"),
        normalized_versions["pybullet_api_version"],
        "PyBullet worker and backend API versions differ",
    )
    worker_python = worker_environment.get("worker_python")
    if not isinstance(worker_python, str) or not worker_python.strip():
        raise ValueError("PyBullet worker Python version is empty")
    normalized_versions["pybullet_worker_python"] = worker_python.strip()
    if worker_executed:
        _require_equal(
            normalized_versions["sqp_worker_executable"],
            workers.get("sqp_python"),
            "SQP worker executable differs from configured venv launcher",
        )

    fingerprint_payload = {
        "backend_settings": expected_settings,
        "effective_paths": effective_paths,
        "versions": normalized_versions,
        "execution_source_bundle_sha256": execution_source_bundle_sha256,
    }
    return {
        **fingerprint_payload,
        "fingerprint_sha256": _json_sha256(fingerprint_payload),
    }


def _export_hashes(
    run_root: Path,
    validation: Mapping[str, Any],
    report: Mapping[str, Any],
) -> dict[str, str]:
    artifacts = validation.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise ValueError("validation export manifest is missing")
    _require_equal(
        set(artifacts), set(EXPORT_FILENAMES), "export key whitelist is not exact"
    )
    _require_equal(
        set(artifacts.values()),
        set(EXPORT_FILENAMES),
        "export filename whitelist is not exact",
    )
    raw_validation_root = run_root / "validation"
    if raw_validation_root.is_symlink():
        raise ValueError("validation directory must not be a symlink")
    validation_root = raw_validation_root.resolve()
    _require_descendant(validation_root, run_root, label="validation directory")
    result: dict[str, str] = {}
    for name in EXPORT_FILENAMES:
        raw = artifacts[name]
        if not isinstance(raw, str) or raw != name or Path(raw).name != raw:
            raise ValueError(f"unsafe export path for {name}")
        unresolved = validation_root / raw
        path = unresolved.resolve()
        if unresolved.is_symlink() or path.parent != validation_root or not path.is_file():
            raise ValueError(f"missing or unsafe export artifact: {name}")
        result[name] = _sha256_file(path)

    persisted = report.get("validation_export_bundle")
    if not isinstance(persisted, Mapping):
        raise ValueError("execution-time validation export bundle is missing")
    try:
        recomputed = validation_export_bundle(run_root, validation)
    except (OSError, ValueError, RuntimeError) as exc:
        raise ValueError(f"cannot recompute validation export bundle: {exc}") from exc
    _require_equal(
        dict(persisted),
        recomputed,
        "execution-time validation export bundle differs from current exports",
    )
    _require_equal(
        recomputed.get("sha256_by_name"),
        result,
        "validation export hash map differs from independently recomputed hashes",
    )
    return result


def _budget(case_id: str) -> float:
    family = case_id.split("_", 1)[0]
    try:
        return PERFORMANCE_BUDGET_SECONDS[family]
    except KeyError as exc:
        raise ValueError(f"unknown performance family {family!r}") from exc


def _validate_run(
    *,
    repository: Path,
    canonical_config: Path,
    config: Mapping[str, Any],
    current_source_bundle: Mapping[str, Any],
    run_id: str,
    report_path: Path,
) -> dict[str, Any]:
    case_id = RUN_TO_CASE[run_id]
    if report_path.parent.is_symlink():
        raise ValueError("canary run directory must not be a symlink")
    if report_path.is_symlink():
        raise ValueError("benchmark report must not be a symlink")
    run_root = report_path.parent.resolve()
    _require_descendant(run_root, repository, label="canary run")
    report, report_hash = _read_json_and_hash(report_path)
    _require_equal(report.get("format_version"), 1, "unsupported benchmark format")
    _require_equal(report.get("status"), "ok", "benchmark status is not ok")
    _require_equal(report.get("error"), None, "successful benchmark declares an error")
    _require_equal(report.get("case_id"), case_id, "benchmark case_id mismatch")
    _require_equal(
        Path(str(report.get("outdir", ""))).resolve(),
        run_root,
        "benchmark outdir differs from its evidence directory",
    )
    declared_config = Path(str(report.get("config_path", ""))).resolve()
    _require_equal(
        declared_config,
        canonical_config,
        "benchmark did not use the canonical production config path",
    )
    _require_equal(
        _sha256_file(declared_config),
        PRODUCTION_CONFIG_SHA256,
        "benchmark production config hash mismatch",
    )
    case = report.get("case")
    if not isinstance(case, Mapping):
        raise ValueError("benchmark case reconstruction evidence is missing")
    _require_equal(case.get("case_id"), case_id, "reconstructed case_id mismatch")
    _require_equal(case.get("dimension"), 3, "canary campaign dimension is not 3")
    _require_equal(case.get("packing_dimension"), 3, "canary packing is not 3-D")

    backend = report.get("backend")
    if not isinstance(backend, Mapping):
        raise ValueError("benchmark backend evidence is missing")
    _require_equal(backend.get("name"), PRODUCTION_BACKEND, "backend is not productive")
    _validate_production_parameters(report, config)

    backend_report = report.get("backend_report")
    if not isinstance(backend_report, Mapping):
        raise ValueError("production backend report is missing")
    _require_true(backend_report.get("success"), "production backend did not succeed")
    _require_equal(
        backend_report.get("format_version"),
        1,
        "production backend format version changed",
    )
    _require_equal(
        backend_report.get("algorithm_version"),
        BACKEND_ALGORITHM_VERSION,
        "production backend algorithm version changed",
    )
    _require_equal(
        backend_report.get("backend"),
        PRODUCTION_BACKEND,
        "inner backend identity mismatch",
    )
    _require_true(
        backend_report.get("production_backend_registered"),
        "inner report does not declare a registered production backend",
    )
    execution_source_bundle = _validate_execution_source_bundle(
        report, current_source_bundle
    )
    dependency_environment = _validate_backend_environment(
        repository=repository,
        config=config,
        backend_report=backend_report,
        execution_source_bundle_sha256=execution_source_bundle["bundle_sha256"],
    )
    metrics = _zero_metrics(
        {name: backend_report.get(name) for name in TERMINAL_METRICS},
        label="backend_report",
    )
    nested_metrics = _zero_metrics(
        backend_report.get("metrics"), label="backend_report.metrics"
    )
    _require_equal(nested_metrics, metrics, "inner terminal metric copies differ")
    outer = report.get("metrics")
    if not isinstance(outer, Mapping):
        raise ValueError("benchmark outer metrics are missing")
    outer_metrics = _zero_metrics(
        {name: outer.get(OUTER_METRICS[name]) for name in TERMINAL_METRICS},
        label="benchmark.metrics",
    )
    _require_equal(outer_metrics, metrics, "outer and inner terminal metrics differ")
    scale, scale_policy = _validated_scale(backend_report)
    expected_scale = EXPECTED_SCALE_BY_RUN.get(run_id)
    if expected_scale is not None:
        _require_equal(
            scale,
            expected_scale,
            "canary did not exercise its expected deterministic scale path",
        )
    _require_equal(
        outer.get("final_uniform_scale"),
        scale,
        "outer and inner final uniform scales differ",
    )
    pose_hash = outer.get("final_pose_sha256")
    if (
        not isinstance(pose_hash, str)
        or len(pose_hash) != 64
        or any(character not in "0123456789abcdef" for character in pose_hash)
    ):
        raise ValueError("final pose SHA-256 is missing or malformed")

    pipeline = backend_report.get("pipeline")
    if not isinstance(pipeline, Mapping):
        raise ValueError("backend pipeline evidence is missing")
    _require_equal(
        pipeline.get("independent_pair_enumeration"),
        "all_combinations",
        "backend pipeline does not require all-pairs validation",
    )
    _validate_independent_evidence(
        backend_report.get("independent_validation"),
        label="backend independent validation",
    )
    validation = report.get("validation")
    if not isinstance(validation, Mapping):
        raise ValueError("benchmark post-validation evidence is missing")
    _require_true(validation.get("valid"), "benchmark post-validation failed")
    for name in (
        "particle_preservation",
        "sat_and_containment",
        "exported_geometry",
        "topology",
        "files",
        "roundtrip",
    ):
        evidence = validation.get(name)
        if not isinstance(evidence, Mapping):
            raise ValueError(f"validation.{name} evidence is missing")
        _require_true(evidence.get("valid"), f"validation.{name} is invalid")
    outer_preservation = validation["particle_preservation"]
    _require_equal(
        outer_preservation.get("uniform_scale"),
        scale,
        "post-validation preservation scale differs from terminal scale",
    )
    _require_true(
        outer_preservation.get("identities_preserved"),
        "post-validation particle identities were not preserved",
    )
    _require_true(
        outer_preservation.get("similar_shapes_preserved"),
        "post-validation similar shapes were not preserved",
    )
    particle_count = _positive_integer(
        case.get("particle_count"), label="case.particle_count"
    )
    for label, value in (
        ("backend_report.particle_count", backend_report.get("particle_count")),
        ("backend_report.requested_count", backend_report.get("requested_count")),
        ("backend_report.placed_count", backend_report.get("placed_count")),
        (
            "backend independent validation particle_count",
            backend_report["independent_validation"].get("particle_count"),
        ),
        (
            "backend identity expected_particle_count",
            backend_report["identity_and_shape"].get("expected_particle_count"),
        ),
        (
            "backend identity returned_particle_count",
            backend_report["identity_and_shape"].get("returned_particle_count"),
        ),
        (
            "validation preservation expected_particle_count",
            outer_preservation.get("expected_particle_count"),
        ),
        (
            "validation preservation returned_particle_count",
            outer_preservation.get("returned_particle_count"),
        ),
        ("benchmark metrics particle_count", outer.get("particle_count")),
    ):
        _require_equal(
            _positive_integer(value, label=label),
            particle_count,
            f"{label} differs from canonical particle count",
        )
    if scale == RELAXED_UNIFORM_SCALE:
        relaxation_evidence = backend_report["uniform_scale_relaxation"]
        audit = relaxation_evidence["uniform_scale_audit"]
        for label, value in (
            ("uniform scale particle_count", audit.get("particle_count")),
            ("uniform scale valid_particles", audit.get("valid_particles")),
            (
                "uniform scale independent particle_count",
                relaxation_evidence["independent_validation"].get(
                    "particle_count"
                ),
            ),
        ):
            _require_equal(
                _positive_integer(value, label=label),
                particle_count,
                f"{label} differs from canonical particle count",
            )

    duration = _finite_number(
        report.get("duration_seconds"), label="benchmark.duration_seconds"
    )
    budget = _budget(case_id)
    if duration <= 0.0 or duration > budget:
        raise ValueError(f"benchmark exceeds the {budget:g}-second family budget")
    declared_budget = _finite_number(
        report.get("max_seconds"), label="benchmark.max_seconds"
    )
    _require_equal(
        declared_budget,
        budget,
        "benchmark wall-clock limit differs from its family budget",
    )

    exports = _export_hashes(run_root, validation, report)
    return {
        "run_id": run_id,
        "case_id": case_id,
        "success": True,
        "report": str(report_path),
        "report_sha256": report_hash,
        "config_sha256": PRODUCTION_CONFIG_SHA256,
        "backend": PRODUCTION_BACKEND,
        "production_source_bundle_sha256": execution_source_bundle[
            "bundle_sha256"
        ],
        "dependency_environment": dependency_environment,
        "duration_seconds": duration,
        "budget_seconds": budget,
        "within_budget": True,
        "metrics": metrics,
        "metrics_sha256": _json_sha256(metrics),
        "final_uniform_scale": scale,
        "uniform_scale_policy": scale_policy,
        "final_pose_sha256": pose_hash,
        "export_file_sha256": exports,
        "export_bundle_sha256": _json_sha256(exports),
        "execution_export_bundle_sha256": report["validation_export_bundle"][
            "bundle_sha256"
        ],
        "validation": {
            "independent": True,
            "particle_preservation": True,
            "sat_and_containment": True,
            "exported_geometry": True,
            "topology": True,
            "files": True,
            "roundtrip": True,
        },
    }


def _coverage(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    coarse: set[str] = set()
    aspects: set[str] = set()
    gradations: set[str] = set()
    replicates: set[str] = set()
    for run in runs:
        parts = str(run["case_id"]).split("_")
        if len(parts) != 4:
            raise ValueError(f"malformed canonical case id: {run['case_id']!r}")
        ca, aspect, gradation, replicate = parts
        coarse.add(ca)
        aspects.add(aspect)
        gradations.add(gradation)
        replicates.add(replicate)
    result = {
        "coarse_aggregate": sorted(coarse),
        "aspect": sorted(aspects),
        "gradation": sorted(gradations),
        "replicate": sorted(replicates),
    }
    result["valid"] = bool(
        coarse == {"CA1", "CA2", "CA3", "CA4"}
        and aspects == {"A1", "A2", "A3"}
        and gradations == {"G1", "G2", "G3", "G4"}
        and replicates == {"R01", "R02", "R03"}
    )
    return result


def _reproducibility(runs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    left_id, right_id = REPRODUCIBILITY_RUNS
    left = runs[left_id]
    right = runs[right_id]
    pose_match = left["final_pose_sha256"] == right["final_pose_sha256"]
    export_match = left["export_file_sha256"] == right["export_file_sha256"]
    execution_export_match = (
        left["execution_export_bundle_sha256"]
        == right["execution_export_bundle_sha256"]
    )
    metrics_match = left["metrics"] == right["metrics"]
    scale_match = left["final_uniform_scale"] == right["final_uniform_scale"]
    return {
        "case_id": RUN_TO_CASE[left_id],
        "run_ids": [left_id, right_id],
        "pose_sha256": [left["final_pose_sha256"], right["final_pose_sha256"]],
        "pose_match": pose_match,
        "export_bundle_sha256": [
            left["export_bundle_sha256"],
            right["export_bundle_sha256"],
        ],
        "execution_export_bundle_sha256": [
            left["execution_export_bundle_sha256"],
            right["execution_export_bundle_sha256"],
        ],
        "export_match": export_match,
        "execution_export_match": execution_export_match,
        "metrics_sha256": [left["metrics_sha256"], right["metrics_sha256"]],
        "metrics_match": metrics_match,
        "uniform_scales": [
            left["final_uniform_scale"],
            right["final_uniform_scale"],
        ],
        "uniform_scale_match": scale_match,
        "all_match": (
            pose_match
            and export_match
            and execution_export_match
            and metrics_match
            and scale_match
        ),
    }


def _dependency_environment_summary(
    runs: Mapping[str, Mapping[str, Any]],
    current_source_bundle: Mapping[str, Any],
) -> dict[str, Any]:
    fingerprints = {
        run_id: run["dependency_environment"]["fingerprint_sha256"]
        for run_id, run in runs.items()
    }
    unique = sorted(set(fingerprints.values()))
    source_hashes = {
        run_id: run["production_source_bundle_sha256"]
        for run_id, run in runs.items()
    }
    unique_source_hashes = sorted(set(source_hashes.values()))
    return {
        "expected_run_count": len(GATE_E_RUNS),
        "audited_run_count": len(fingerprints),
        "fingerprints_by_run": fingerprints,
        "unique_fingerprints": unique,
        "consistent": len(fingerprints) == len(GATE_E_RUNS) and len(unique) == 1,
        "execution_source_hashes_by_run": source_hashes,
        "unique_execution_source_hashes": unique_source_hashes,
        "execution_source_consistent": bool(
            len(source_hashes) == len(GATE_E_RUNS)
            and unique_source_hashes
            == [current_source_bundle.get("bundle_sha256")]
        ),
        "production_source_bundle": dict(current_source_bundle),
        "authorization_binding_required": True,
    }


def _run_probe(
    launcher: str,
    script: str,
    *,
    repository: Path,
    label: str,
) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            [launcher, "-c", script],
            cwd=repository,
            check=False,
            capture_output=True,
            text=True,
            timeout=30.0,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"{label} probe could not execute: {exc}") from exc
    if completed.returncode != 0:
        raise ValueError(
            f"{label} probe failed with exit code {completed.returncode}: "
            f"{completed.stderr.strip()}"
        )
    raw = completed.stdout.strip()
    try:
        decoded = _strict_json_loads(raw, label=f"{label} probe")
    except ValueError as exc:
        raise ValueError(f"{label} probe did not emit one strict JSON object") from exc
    if not isinstance(decoded, dict):
        raise ValueError(f"{label} probe output is not a JSON object")
    return decoded


_PYBULLET_PROBE_SCRIPT = r"""
import importlib.metadata
import json
import os
import platform
import sys

saved_stdout = os.dup(1)
null_stdout = os.open(os.devnull, os.O_WRONLY)
try:
    os.dup2(null_stdout, 1)
    import pybullet
finally:
    os.dup2(saved_stdout, 1)
    os.close(null_stdout)
    os.close(saved_stdout)
print(json.dumps({
    "worker_python": platform.python_version(),
    "worker_executable": sys.executable,
    "pybullet_distribution": importlib.metadata.version("pybullet"),
    "pybullet_api_version": pybullet.getAPIVersion(),
}, sort_keys=True))
"""

_SQP_PROBE_SCRIPT = r"""
import importlib.metadata
import json
import numpy
import osqp
import platform
import sys

print(json.dumps({
    "worker_python": platform.python_version(),
    "worker_executable": sys.executable,
    "numpy": numpy.__version__,
    "osqp_distribution": importlib.metadata.version("osqp"),
    "osqp_module_version": osqp.__version__,
}, sort_keys=True))
"""


def _probe_worker_environments(
    repository: Path, config: Mapping[str, Any]
) -> dict[str, Any]:
    settings = _expected_backend_settings(config)
    workers = settings["workers"]
    pybullet = _run_probe(
        workers["pybullet_python"],
        _PYBULLET_PROBE_SCRIPT,
        repository=repository,
        label="PyBullet worker",
    )
    sqp = _run_probe(
        workers["sqp_python"],
        _SQP_PROBE_SCRIPT,
        repository=repository,
        label="SQP worker",
    )
    for label, payload, required in (
        (
            "PyBullet worker",
            pybullet,
            (
                "worker_python",
                "worker_executable",
                "pybullet_distribution",
                "pybullet_api_version",
            ),
        ),
        (
            "SQP worker",
            sqp,
            (
                "worker_python",
                "worker_executable",
                "numpy",
                "osqp_distribution",
                "osqp_module_version",
            ),
        ),
    ):
        _require_equal(
            set(payload), set(required), f"{label} probe key whitelist is not exact"
        )
        for name in required:
            value = payload[name]
            if isinstance(value, bool) or value is None or not str(value).strip():
                raise ValueError(f"{label} probe field {name} is empty")
    _require_equal(
        pybullet["worker_executable"],
        workers["pybullet_python"],
        "probed PyBullet executable differs from configured venv launcher",
    )
    _require_equal(
        sqp["worker_executable"],
        workers["sqp_python"],
        "probed SQP executable differs from configured venv launcher",
    )
    _require_equal(
        sqp["osqp_distribution"],
        sqp["osqp_module_version"],
        "probed OSQP distribution and module versions differ",
    )
    payload = {
        "controller": {
            "python": platform.python_version(),
            "executable": sys.executable,
            "numpy": np.__version__,
        },
        "pybullet": pybullet,
        "sqp": sqp,
    }
    return {
        "valid": True,
        **payload,
        "fingerprint_sha256": _json_sha256(payload),
    }


def probe_production_worker_environments(
    repository_root: str | Path,
    config_path: str | Path,
) -> dict[str, Any]:
    """Sondeo activo de solo lectura de los dos entornos de dependencias configurados."""

    repository = Path(repository_root).resolve(strict=True)
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = repository / config_file
    if config_file.is_symlink():
        raise ValueError("production config must not be a symlink for worker probe")
    config_file = config_file.resolve(strict=True)
    _require_descendant(config_file, repository, label="production config")
    config = load_config(config_file).to_dict()
    return _probe_worker_environments(repository, config)


def _validate_probe_against_runs(
    probe: Mapping[str, Any], runs: Mapping[str, Mapping[str, Any]]
) -> None:
    _require_true(probe.get("valid"), "current worker probe is invalid")
    probe_payload = {
        name: probe.get(name) for name in ("controller", "pybullet", "sqp")
    }
    _require_equal(
        probe.get("fingerprint_sha256"),
        _json_sha256(probe_payload),
        "current worker probe fingerprint is invalid",
    )
    if set(runs) != set(GATE_E_RUNS):
        raise ValueError("worker probe cannot compare an incomplete canary set")
    first = runs[GATE_E_RUNS[0]]["dependency_environment"]
    versions = first["versions"]
    paths = first["effective_paths"]
    controller = probe["controller"]
    pybullet = probe["pybullet"]
    sqp = probe["sqp"]
    _require_equal(
        controller["python"], versions["controller_python"],
        "current controller Python differs from canary reports",
    )
    _require_equal(
        controller["numpy"], versions["numpy"],
        "current controller NumPy differs from canary reports",
    )
    _require_equal(
        controller["executable"], versions["controller_executable"],
        "current controller executable differs from canary reports",
    )
    _require_equal(
        pybullet["worker_executable"], paths["pybullet_python"],
        "current PyBullet launcher differs from canary reports",
    )
    _require_equal(
        pybullet["worker_python"], versions["pybullet_worker_python"],
        "current PyBullet Python differs from canary reports",
    )
    _require_equal(
        pybullet["pybullet_distribution"], versions["pybullet_distribution"],
        "current PyBullet distribution differs from canary reports",
    )
    _require_equal(
        pybullet["pybullet_api_version"], versions["pybullet_api_version"],
        "current PyBullet API differs from canary reports",
    )
    _require_equal(
        sqp["worker_executable"], paths["sqp_python"],
        "current SQP launcher differs from canary reports",
    )
    _require_equal(
        sqp["worker_python"], versions["sqp_worker_python"],
        "current SQP Python differs from canary reports",
    )
    _require_equal(
        sqp["numpy"], versions["sqp_numpy"],
        "current SQP NumPy differs from canary reports",
    )
    _require_equal(
        versions["osqp"], [sqp["osqp_module_version"]],
        "current OSQP version differs from canary reports",
    )


def audit_gate_e_evidence(
    repository_root: str | Path,
    gate_e_root: str | Path,
    *,
    persist: bool = True,
) -> dict[str, Any]:
    """Vuelve a auditar las evidencias exactas de los canarios de producción.

    ``persist=False`` es el modo de solo lectura usado por los enclavamientos
    posteriores de autorización: reabre cada artefacto de origen sin cambiar
    los bytes ni la marca de tiempo del resumen aceptado. La interfaz de línea
    de comandos y las llamadas directas conservan resúmenes persistentes de
    forma predeterminada.
    """

    if not isinstance(persist, bool):
        raise TypeError("persist must be a boolean")

    raw_repository = Path(repository_root)
    raw_gate_e = Path(gate_e_root)
    repository = raw_repository.resolve()
    gate_e = raw_gate_e.resolve()
    canaries = gate_e / "canaries"
    output = gate_e / SUMMARY_FILENAME
    result: dict[str, Any] = {
        "format_version": 1,
        "timestamp": _utc_now(),
        "gate": "E",
        "audit_scope": "canary_evidence_only",
        "success": False,
        "reason": "evidence_incomplete_or_invalid",
        "campaign_execution_allowed": False,
        "campaign_authorization_requires_separate_decision": True,
        "config_sha256": PRODUCTION_CONFIG_SHA256,
        "backend": PRODUCTION_BACKEND,
        "canaries_root": str(canaries),
        "expected_runs": list(GATE_E_RUNS),
        "total_runs": len(GATE_E_RUNS),
        "passed_runs": 0,
        "coverage": {
            "coarse_aggregate": [],
            "aspect": [],
            "gradation": [],
            "replicate": [],
            "valid": False,
        },
        "reproducibility": {"all_match": False},
        "dependency_environment_summary": {
            "expected_run_count": len(GATE_E_RUNS),
            "audited_run_count": 0,
            "fingerprints_by_run": {},
            "unique_fingerprints": [],
            "consistent": False,
            "execution_source_hashes_by_run": {},
            "unique_execution_source_hashes": [],
            "execution_source_consistent": False,
            "production_source_bundle": {},
            "authorization_binding_required": True,
        },
        "worker_probe": {"valid": False},
        "audit_source_bundle_stable": False,
        "runs": [],
        "errors": [],
    }
    output_is_safe = True

    try:
        if raw_repository.is_symlink() or raw_gate_e.is_symlink():
            raise ValueError("repository and Gate-E roots must not be symlinks")
        _reject_symlink_components(raw_gate_e, raw_repository, label="Gate-E root")
        _require_descendant(gate_e, repository, label="Gate-E root")
        _require_true(
            _outside_official_campaign(repository, gate_e),
            "Gate-E root overlaps the official campaign",
        )
    except ValueError as exc:
        output_is_safe = False
        result["errors"].append(
            {"source": "gate_e_root", "error": f"ValueError: {exc}"}
        )

    expected_gate_e = repository / "output" / "packing_research" / "gate_e"
    try:
        _require_equal(
            gate_e,
            expected_gate_e.resolve(),
            "Gate-E root is not the exact approved research path",
        )
    except ValueError as exc:
        result["errors"].append(
            {"source": "gate_e_root", "error": f"ValueError: {exc}"}
        )

    canonical_config = repository / "examples" / PRODUCTION_CONFIG_FILENAME
    config: dict[str, Any] = {}
    try:
        if canonical_config.is_symlink():
            raise ValueError("canonical production config must not be a symlink")
        raw_config, _ = _read_json_and_hash(canonical_config)
        _require_equal(
            _sha256_file(canonical_config),
            PRODUCTION_CONFIG_SHA256,
            "canonical production config hash mismatch",
        )
        _require_equal(
            raw_config.get("dimension"), 3, "production config dimension is not 3"
        )
        loaded_config = load_config(canonical_config)
        config = loaded_config.to_dict()
        placement = config.get("placement")
        if not isinstance(placement, Mapping):
            raise ValueError("production config placement section is missing")
        _require_equal(
            placement.get("backend"),
            PRODUCTION_BACKEND,
            "production config backend mismatch",
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        result["errors"].append(
            {
                "source": "production_config",
                "error": f"{type(exc).__name__}: {exc}",
            }
        )

    current_source_bundle: dict[str, Any] = {}
    try:
        current_source_bundle = production_source_bundle(
            repository, canonical_config
        )
    except (OSError, ValueError, RuntimeError) as exc:
        result["errors"].append(
            {
                "source": "production_source_bundle",
                "error": f"{type(exc).__name__}: {exc}",
            }
        )

    expected_paths = {
        run_id: canaries / run_id / "report.json" for run_id in GATE_E_RUNS
    }
    try:
        if not canaries.is_dir():
            raise ValueError("Gate-E canaries directory is missing")
        if canaries.is_symlink():
            raise ValueError("Gate-E canaries directory must not be a symlink")
        children = list(canaries.iterdir())
        if any(path.is_symlink() for path in children):
            raise ValueError("Gate-E run entries must not be symlinks")
        actual_directories = {path.name for path in children if path.is_dir()}
        _require_equal(
            actual_directories,
            set(GATE_E_RUNS),
            "Gate-E run-directory whitelist is not exact",
        )
        discovered_report_paths = list(canaries.rglob("report.json"))
        if any(path.is_symlink() for path in discovered_report_paths):
            raise ValueError("Gate-E reports must not be symlinks")
        discovered_reports = {path.absolute() for path in discovered_report_paths}
        _require_equal(
            discovered_reports,
            {path.absolute() for path in expected_paths.values()},
            "Gate-E report-path whitelist is not exact",
        )
    except (OSError, ValueError) as exc:
        result["errors"].append(
            {
                "source": "canary_discovery",
                "error": f"{type(exc).__name__}: {exc}",
            }
        )

    audited_by_id: dict[str, dict[str, Any]] = {}
    for run_id in GATE_E_RUNS:
        try:
            audited = _validate_run(
                repository=repository,
                canonical_config=canonical_config.resolve(),
                config=config,
                current_source_bundle=current_source_bundle,
                run_id=run_id,
                report_path=expected_paths[run_id],
            )
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            result["errors"].append(
                {
                    "run_id": run_id,
                    "case_id": RUN_TO_CASE[run_id],
                    "source": "canary_report",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        else:
            audited_by_id[run_id] = audited
            result["runs"].append(audited)

    result["passed_runs"] = len(result["runs"])
    try:
        result["coverage"] = _coverage(result["runs"])
        _require_true(result["coverage"]["valid"], "canary coverage is incomplete")
    except (ValueError, KeyError) as exc:
        result["errors"].append(
            {"source": "coverage", "error": f"{type(exc).__name__}: {exc}"}
        )
    try:
        result["reproducibility"] = _reproducibility(audited_by_id)
        _require_true(
            result["reproducibility"]["all_match"],
            "CA2 reproducibility comparison failed",
        )
    except (ValueError, KeyError) as exc:
        result["errors"].append(
            {
                "source": "reproducibility",
                "error": f"{type(exc).__name__}: {exc}",
            }
        )

    try:
        result["dependency_environment_summary"] = (
            _dependency_environment_summary(audited_by_id, current_source_bundle)
        )
        _require_true(
            result["dependency_environment_summary"]["consistent"],
            "canary dependency environments are not identical",
        )
        _require_true(
            result["dependency_environment_summary"][
                "execution_source_consistent"
            ],
            "canary execution-time source bundles are not identical and current",
        )
    except (ValueError, KeyError) as exc:
        result["errors"].append(
            {
                "source": "dependency_environment",
                "error": f"{type(exc).__name__}: {exc}",
            }
        )

    try:
        result["worker_probe"] = probe_production_worker_environments(
            repository, canonical_config
        )
        _validate_probe_against_runs(result["worker_probe"], audited_by_id)
        result["worker_probe"]["matches_canary_reports"] = True
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        result["errors"].append(
            {
                "source": "worker_probe",
                "error": f"{type(exc).__name__}: {exc}",
            }
        )

    try:
        ending_source_bundle = production_source_bundle(repository, canonical_config)
        _require_equal(
            ending_source_bundle,
            current_source_bundle,
            "production source bundle changed during Gate-E audit",
        )
        result["audit_source_bundle_stable"] = True
    except (OSError, ValueError, RuntimeError) as exc:
        result["errors"].append(
            {
                "source": "audit_source_stability",
                "error": f"{type(exc).__name__}: {exc}",
            }
        )

    result["success"] = bool(
        not result["errors"]
        and result["passed_runs"] == len(GATE_E_RUNS)
        and [run["run_id"] for run in result["runs"]] == list(GATE_E_RUNS)
        and result["coverage"].get("valid") is True
        and result["reproducibility"].get("all_match") is True
        and result["dependency_environment_summary"].get("consistent") is True
        and result["dependency_environment_summary"].get(
            "execution_source_consistent"
        ) is True
        and result["worker_probe"].get("valid") is True
        and result["worker_probe"].get("matches_canary_reports") is True
        and result["audit_source_bundle_stable"] is True
    )
    result["reason"] = (
        "gate_e_canaries_passed"
        if result["success"]
        else "evidence_incomplete_or_invalid"
    )
    if persist and output_is_safe:
        _atomic_json(output, result)
    return result


def _parser() -> argparse.ArgumentParser:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Audit persisted Gate-E production-canary evidence"
    )
    parser.add_argument("--repository-root", default=str(repository))
    parser.add_argument("--gate-e-root", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    report = audit_gate_e_evidence(arguments.repository_root, arguments.gate_e_root)
    print(json.dumps(json_safe(report), indent=2, sort_keys=True))
    return 0 if report["success"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "EXPECTED_SCALE_BY_RUN",
    "GATE_E_RUNS",
    "PERFORMANCE_BUDGET_SECONDS",
    "PRODUCTION_BACKEND",
    "PRODUCTION_CONFIG_FILENAME",
    "PRODUCTION_CONFIG_SHA256",
    "REPRODUCIBILITY_RUNS",
    "REQUIREMENTS_PATH",
    "RUN_TO_CASE",
    "SINGLE_CANARY_RUNS",
    "SUMMARY_FILENAME",
    "WORKER_SCRIPT_PATHS",
    "audit_gate_e_evidence",
    "probe_production_worker_environments",
]
