"""Autorización con cierre seguro para la campaña 3D exclusivamente irregular.

La autorización de la campaña histórica no es válida aquí. Este módulo vuelve
a auditar los canarios representativo y extremo de Puerta A, liga el permiso al
hash exacto de configuración/código y a los workers aislados, y solo permite la
selección completa de 72 casos en el directorio oficial irregular.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import tempfile
from typing import Any, Mapping, Sequence

from .campaign import CaseSpec, expand_campaign
from .config import CampaignConfig, load_config
from .irregular_campaign import (
    AUTHORIZATION_RELATIVE,
    CANARY_ROOT_RELATIVE,
    EXPECTED_GATE_A_RUNS,
    LAUNCHER_RELATIVE,
    OFFICIAL_CAMPAIGN_RELATIVE,
    PRODUCTION_CONFIG_RELATIVE,
    PRODUCTION_CONFIG_SHA256,
)
from .packing.gate_e_summary import probe_production_worker_environments
from .packing.scale_relaxation import RELAXED_UNIFORM_SCALE
from .packing.sqp_exact_finish import (
    PREFER_RELAXED_0999,
    relaxation_attempt_history_valid,
    sqp_worker_provenance_valid,
)
from .packing_benchmark import production_source_bundle


FORMAT_VERSION = 1
BACKEND = "pybullet_sqp_exact"
BACKEND_ALGORITHM_VERSION = "pybullet_sqp_exact/2"
TERMINAL_METRICS = (
    "contact_count",
    "wall_contact_count",
    "sum_delta_squared",
    "maximum_penetration",
)
SQP_EXECUTED_VERSION_FIELDS = (
    "sqp_worker_python",
    "sqp_worker_executable",
    "sqp_numpy",
)
EXPECTED_CASE_BY_RUN = {
    run_id: run_id.rsplit("_run", 1)[0] for run_id in EXPECTED_GATE_A_RUNS
}


class IrregularGateEAuthorizationError(ValueError):
    """Indica que la evidencia irregular o su vínculo productivo no es válido."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise IrregularGateEAuthorizationError(message)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise IrregularGateEAuthorizationError(
            f"required regular file is unavailable: {path}"
        )
    return _sha256_bytes(path.read_bytes())


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise IrregularGateEAuthorizationError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _read_json(path: Path) -> tuple[dict[str, Any], str]:
    if path.is_symlink() or not path.is_file():
        raise IrregularGateEAuthorizationError(f"required JSON is unavailable: {path}")
    raw = path.read_bytes()
    try:
        value = json.loads(
            raw,
            object_pairs_hook=_strict_object,
            parse_constant=lambda value: (_ for _ in ()).throw(
                IrregularGateEAuthorizationError(
                    f"non-finite JSON number in {path}: {value}"
                )
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IrregularGateEAuthorizationError(f"invalid JSON evidence {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise IrregularGateEAuthorizationError(f"JSON evidence must be an object: {path}")
    return value, _sha256_bytes(raw)


def _repository(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_symlink():
        raise IrregularGateEAuthorizationError("repository root must not be a symlink")
    resolved = candidate.resolve(strict=True)
    _require(resolved.is_dir(), "repository root must be a directory")
    return resolved


def _exact_repository_path(
    repository: Path,
    supplied: str | Path,
    expected: PurePosixPath,
    *,
    label: str,
) -> Path:
    expected_path = repository.joinpath(*expected.parts)
    candidate = Path(supplied).expanduser()
    lexical = Path(
        os.path.abspath(os.fspath(candidate if candidate.is_absolute() else repository / candidate))
    )
    _require(lexical == expected_path, f"{label} must be exactly {expected_path}")
    current = lexical
    while current != repository:
        _require(not current.is_symlink(), f"symlink is forbidden in {label}: {current}")
        current = current.parent
    _require(current == repository, f"{label} escapes the repository")
    return lexical.resolve(strict=False)


def _canonical_payload_sha256(payload: Mapping[str, Any]) -> str:
    unsigned = dict(payload)
    unsigned.pop("authorization_payload_sha256", None)
    encoded = json.dumps(
        unsigned, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("ascii")
    return _sha256_bytes(encoded)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    _require(not path.is_symlink(), "authorization destination must not be a symlink")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _finite(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise IrregularGateEAuthorizationError(f"{label} must be a finite number")
    try:
        number = float(value)
    except ValueError as exc:
        raise IrregularGateEAuthorizationError(
            f"{label} must be a finite number"
        ) from exc
    _require(math.isfinite(number), f"{label} must be a finite number")
    return number


def _validate_config(path: Path) -> CampaignConfig:
    _require(
        _sha256_file(path) == PRODUCTION_CONFIG_SHA256,
        "irregular production configuration SHA-256 is not approved",
    )
    config = load_config(path)
    _require(config.dimension == 3, "irregular production configuration is not 3-D")
    _require(config.placement.get("backend") == BACKEND, "irregular backend changed")
    _require(len(expand_campaign(config)) == 72, "irregular configuration is not 72 cases")
    _require(
        tuple(config.shape_generation["face_count_range"]) == (5, 10),
        "irregular face-count contract changed",
    )
    _require(
        float(config.shape_generation["minimum_irregularity"]) > 0.0,
        "irregularity threshold is not positive",
    )
    _require(
        float(config.shape_generation["minimum_parallel_angle_degrees"]) > 0.0,
        "parallel-separation threshold is not positive",
    )
    _require(
        float(config.shape_generation["minimum_radial_separation_ratio"]) > 0.0,
        "radial symmetry-breaking threshold is not positive",
    )
    return config


def _read_single_summary(path: Path, expected_case_id: str) -> tuple[dict[str, str], str]:
    if path.is_symlink() or not path.is_file():
        raise IrregularGateEAuthorizationError(f"canary summary is unavailable: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    _require(len(rows) == 1, f"canary summary must contain one row: {path}")
    row = dict(rows[0])
    _require(row.get("case_id") == expected_case_id, "canary case identity changed")
    _require(row.get("status") == "ok", f"canary did not pass: {expected_case_id}")
    return row, _sha256_file(path)


def _verify_completion_files(case_dir: Path, completion: Mapping[str, Any]) -> None:
    files = completion.get("files")
    _require(isinstance(files, Mapping) and bool(files), "completion file inventory is missing")
    for relative, expected_hash in files.items():
        _require(isinstance(relative, str), "completion inventory path is invalid")
        pure = PurePosixPath(relative)
        _require(not pure.is_absolute() and ".." not in pure.parts, "completion path escapes case")
        path = case_dir.joinpath(*pure.parts)
        _require(_sha256_file(path) == expected_hash, f"completion artifact changed: {relative}")


def _validate_resolved_config(
    resolved: Mapping[str, Any], config: CampaignConfig, case: CaseSpec
) -> None:
    canonical = json.loads(json.dumps(config.to_dict()))
    for key, expected in canonical.items():
        _require(resolved.get(key) == expected, f"resolved canary configuration changed: {key}")
    case_record = resolved.get("case")
    _require(isinstance(case_record, Mapping), "resolved canary case is missing")
    expected_case = {
        "case_id": case.case_id,
        "scenario_id": case.scenario_id,
        "coarse_aggregate_code": case.coarse_aggregate_code,
        "elongated_code": case.elongated_code,
        "gradation_code": case.gradation_code,
        "replicate": case.replicate,
        "seed": case.seed,
    }
    _require(dict(case_record) == expected_case, "resolved canary case/seed changed")


def _validate_relaxed_scale_evidence(relaxation: Any, *, case_id: str) -> None:
    _require(
        isinstance(relaxation, Mapping),
        f"relaxed-scale evidence is missing in {case_id}",
    )
    _require(
        relaxation.get("attempted") is True and relaxation.get("success") is True,
        f"relaxed-scale evidence did not succeed in {case_id}",
    )
    _require(
        relaxation.get("uniform_scale") == RELAXED_UNIFORM_SCALE,
        f"relaxed-scale evidence has an unapproved scale in {case_id}",
    )
    metrics = relaxation.get("final_metrics")
    _require(
        isinstance(metrics, Mapping) and set(metrics) == set(TERMINAL_METRICS),
        f"relaxed-scale terminal metrics are incomplete in {case_id}",
    )
    for name in TERMINAL_METRICS:
        value = metrics[name]
        _require(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            and float(value) == 0.0,
            f"relaxed-scale {name} is not exactly zero in {case_id}",
        )
    independent = relaxation.get("independent_validation")
    _require(
        isinstance(independent, Mapping) and independent.get("valid") is True,
        f"relaxed-scale independent SAT evidence failed in {case_id}",
    )
    scale_audit = relaxation.get("uniform_scale_audit")
    _require(
        isinstance(scale_audit, Mapping) and scale_audit.get("valid") is True,
        f"relaxed-scale similarity audit failed in {case_id}",
    )


def _validate_worker_versions(
    placement: Mapping[str, Any],
    probe: Mapping[str, Any],
    *,
    case_id: str,
    sqp_worker_executed: bool,
) -> None:
    versions = placement.get("versions")
    _require(isinstance(versions, Mapping), f"worker versions are missing in {case_id}")
    expected = {
        "controller_python": probe["controller"]["python"],
        "controller_executable": probe["controller"]["executable"],
        "numpy": probe["controller"]["numpy"],
        "pybullet_distribution": probe["pybullet"]["pybullet_distribution"],
        "pybullet_api_version": probe["pybullet"]["pybullet_api_version"],
    }
    for key, value in expected.items():
        _require(versions.get(key) == value, f"worker environment changed since canary {case_id}: {key}")
    if sqp_worker_executed:
        expected_sqp = {
            "sqp_worker_python": probe["sqp"]["worker_python"],
            "sqp_worker_executable": probe["sqp"]["worker_executable"],
            "sqp_numpy": probe["sqp"]["numpy"],
        }
        for key, value in expected_sqp.items():
            _require(
                versions.get(key) == value,
                f"worker environment changed since canary {case_id}: {key}",
            )
        _require(
            versions.get("osqp") == [probe["sqp"]["osqp_module_version"]],
            f"worker environment changed since canary {case_id}: osqp",
        )
    else:
        _require(
            versions.get("osqp") == [],
            f"unexecuted SQP worker must have an empty OSQP list in {case_id}",
        )
        for key in SQP_EXECUTED_VERSION_FIELDS:
            _require(
                key in versions and versions.get(key) is None,
                f"unexecuted SQP version field must be null in {case_id}: {key}",
            )


def _validate_solver_provenance(
    placement: Mapping[str, Any],
    *,
    config: CampaignConfig,
    probe: Mapping[str, Any] | None,
    case_id: str,
    scale: float,
) -> None:
    _require(
        placement.get("algorithm_version") == BACKEND_ALGORITHM_VERSION,
        f"backend algorithm version changed in {case_id}",
    )
    finish = placement.get("sqp_exact")
    _require(isinstance(finish, Mapping), f"SQP/exact report is missing in {case_id}")
    attempted = finish.get("full_scale_solver_attempted")
    _require(
        isinstance(attempted, bool),
        f"full-scale solver attempt provenance is missing in {case_id}",
    )
    _require(
        placement.get("full_scale_solver_attempted") is attempted,
        f"full-scale attempt provenance differs within placement report in {case_id}",
    )
    worker_executed = finish.get("sqp_worker_executed")
    _require(
        isinstance(worker_executed, bool)
        and placement.get("sqp_worker_executed") is worker_executed,
        f"SQP worker execution provenance differs within placement report in {case_id}",
    )
    _require(
        sqp_worker_provenance_valid(finish),
        f"SQP worker execution provenance is invalid in {case_id}",
    )
    settings = config.placement.get("pybullet_sqp_exact")
    _require(isinstance(settings, Mapping), "irregular backend settings are missing")
    expected_policy = settings.get("terminal_scale_policy")
    _require(
        placement.get("terminal_scale_policy") == expected_policy
        and finish.get("terminal_scale_policy") == expected_policy,
        f"terminal scale policy differs from the sealed configuration in {case_id}",
    )
    _require(
        _finite(finish.get("final_uniform_scale"), label="SQP/exact final scale")
        == scale,
        f"SQP/exact scale evidence differs in {case_id}",
    )
    independent = placement.get("independent_validation")
    _require(
        isinstance(independent, Mapping) and independent.get("valid") is True,
        f"terminal independent SAT evidence failed in {case_id}",
    )
    relaxation = finish.get("uniform_scale_relaxation")
    _require(
        placement.get("uniform_scale_relaxation") == relaxation,
        f"relaxed-scale evidence differs within placement report in {case_id}",
    )
    full_scale_succeeded = finish.get("full_scale_solver_succeeded")
    _require(
        placement.get("full_scale_solver_succeeded") is full_scale_succeeded,
        f"full-scale success provenance differs within placement report in {case_id}",
    )
    _require(
        relaxation_attempt_history_valid(finish),
        f"relaxed-scale attempt history is invalid in {case_id}",
    )

    if attempted:
        _require(
            isinstance(finish.get("sqp"), Mapping),
            f"attempted full-scale solver has no SQP report in {case_id}",
        )
        _require(
            full_scale_succeeded is (scale == 1.0),
            f"full-scale solver success is inconsistent in {case_id}",
        )
        if scale == 1.0:
            _require(
                relaxation is None,
                f"full-scale canary has unexpected relaxed-scale evidence in {case_id}",
            )
        else:
            _validate_relaxed_scale_evidence(relaxation, case_id=case_id)
    else:
        _require(
            expected_policy == PREFER_RELAXED_0999
            and finish.get("terminal_scale_policy") == PREFER_RELAXED_0999,
            f"early relaxed-scale route has an invalid policy in {case_id}",
        )
        _require(
            scale == RELAXED_UNIFORM_SCALE,
            f"unexecuted full-scale solver requires scale 0.999 in {case_id}",
        )
        _require(
            "sqp" in finish and finish.get("sqp") is None,
            f"unexecuted full-scale solver must have a null SQP report in {case_id}",
        )
        _require(
            full_scale_succeeded is False,
            f"unexecuted full-scale solver cannot report success in {case_id}",
        )
        _validate_relaxed_scale_evidence(relaxation, case_id=case_id)

    if probe is not None:
        _validate_worker_versions(
            placement,
            probe,
            case_id=case_id,
            sqp_worker_executed=worker_executed,
        )


def _audit_case(
    run_root: Path,
    *,
    config: CampaignConfig,
    case: CaseSpec,
    probe: Mapping[str, Any] | None,
    validate_resolved: bool = True,
) -> dict[str, Any]:
    _require(not run_root.is_symlink() and run_root.is_dir(), f"unsafe canary root: {run_root}")
    row, summary_sha256 = _read_single_summary(run_root / "campaign_summary.csv", case.case_id)
    case_dir = run_root / "cases" / case.case_id
    audit_dir = case_dir / "audit"
    completion, completion_sha256 = _read_json(audit_dir / "completion_record.json")
    validation, validation_sha256 = _read_json(audit_dir / "validation_report.json")
    placement, placement_sha256 = _read_json(audit_dir / "placement_report.json")
    topology, _ = _read_json(audit_dir / "topology_report.json")
    roundtrip, _ = _read_json(audit_dir / "roundtrip_report.json")
    resolved, _ = _read_json(audit_dir / "resolved_config.json")

    _require(completion.get("case_id") == case.case_id, "completion case identity changed")
    _require(completion.get("backend") == BACKEND, "completion backend changed")
    _require(completion.get("row") == row, "completion row differs from summary")
    _verify_completion_files(case_dir, completion)
    _require(validation.get("valid") is True, "canary validation failed")
    _require(topology.get("valid") is True, "canary topology failed")
    _require(roundtrip.get("valid") is True, "canary roundtrip failed")
    if validate_resolved:
        _validate_resolved_config(resolved, config, case)

    geometry = validation.get("geometry")
    _require(isinstance(geometry, Mapping) and geometry.get("valid") is True, "geometry audit failed")
    lower, upper = config.shape_generation["face_count_range"]
    _require(int(geometry.get("minimum_particle_face_count", -1)) >= lower, "too few faces")
    _require(int(geometry.get("maximum_particle_face_count", upper + 1)) <= upper, "too many faces")
    irregularity = _finite(geometry.get("minimum_shape_irregularity"), label="minimum irregularity")
    separation = _finite(
        geometry.get("minimum_parallel_separation_degrees"), label="parallel separation"
    )
    radial_separation = _finite(
        geometry.get("minimum_radial_separation_ratio"), label="radial separation"
    )
    _require(
        irregularity >= float(config.shape_generation["minimum_irregularity"]),
        "canary irregularity is below the sealed threshold",
    )
    _require(
        separation >= float(config.shape_generation["minimum_parallel_angle_degrees"]),
        "canary contains prohibited near-parallel faces",
    )
    _require(
        radial_separation
        >= float(config.shape_generation["minimum_radial_separation_ratio"]),
        "canary contains a prohibited radial symmetry",
    )
    requested = float(config.coarse_aggregate[case.coarse_aggregate_code])
    realized = _finite(row.get("realized_aggregate_fraction"), label="realized fraction")
    _require(
        abs(realized - requested) <= config.sampling_tolerance,
        "canary aggregate fraction is outside tolerance",
    )
    _require(row.get("placement_backend") == BACKEND, "summary backend changed")
    scale = _finite(row.get("final_uniform_scale"), label="final scale")
    _require(scale in (1.0, RELAXED_UNIFORM_SCALE), "canary scale is not approved")
    _require(placement.get("backend") == BACKEND, "placement backend changed")
    _require(_finite(placement.get("final_uniform_scale"), label="placement scale") == scale, "scale evidence differs")
    for name in TERMINAL_METRICS:
        _require(_finite(row.get(name), label=f"summary {name}") == 0.0, f"summary {name} is not zero")
        _require(_finite(placement.get(name), label=f"placement {name}") == 0.0, f"placement {name} is not zero")
    _validate_solver_provenance(
        placement,
        config=config,
        probe=probe,
        case_id=case.case_id,
        scale=scale,
    )
    return {
        "case_id": case.case_id,
        "summary_sha256": summary_sha256,
        "completion_sha256": completion_sha256,
        "validation_sha256": validation_sha256,
        "placement_sha256": placement_sha256,
        "particle_count": int(row["particle_count"]),
        "requested_aggregate_fraction": requested,
        "realized_aggregate_fraction": realized,
        "minimum_particle_face_count": int(geometry["minimum_particle_face_count"]),
        "maximum_particle_face_count": int(geometry["maximum_particle_face_count"]),
        "minimum_shape_irregularity": irregularity,
        "minimum_parallel_separation_degrees": separation,
        "minimum_radial_separation_ratio": radial_separation,
        "final_uniform_scale": scale,
        "terminal_metrics": {name: 0.0 for name in TERMINAL_METRICS},
    }


def audit_gate_a_canaries(repository: Path, config: CampaignConfig) -> dict[str, Any]:
    canary_root = repository.joinpath(*CANARY_ROOT_RELATIVE.parts)
    _require(not canary_root.is_symlink() and canary_root.is_dir(), "Gate-A canary root is unavailable")
    discovered: set[str] = set()
    for entry in canary_root.iterdir():
        _require(
            not entry.is_symlink() and entry.is_dir(),
            f"unsafe or unexpected Gate-A entry: {entry}",
        )
        discovered.add(entry.name)
    _require(
        discovered == set(EXPECTED_GATE_A_RUNS),
        "Gate-A root is not the exact final canary whitelist",
    )
    expected_cases = {case.case_id: case for case in expand_campaign(config)}
    try:
        probe = probe_production_worker_environments(
            repository, repository.joinpath(*PRODUCTION_CONFIG_RELATIVE.parts)
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise IrregularGateEAuthorizationError(f"cannot probe isolated workers: {exc}") from exc
    _require(probe.get("valid") is True, "isolated worker probe failed")
    runs: list[dict[str, Any]] = []
    for run_id in EXPECTED_GATE_A_RUNS:
        case_id = EXPECTED_CASE_BY_RUN[run_id]
        case = expected_cases[case_id]
        run = _audit_case(
            canary_root / run_id,
            config=config,
            case=case,
            probe=probe,
        )
        runs.append({"run_id": run_id, **run})
    return {
        "gate": "A",
        "success": True,
        "campaign_execution_allowed": False,
        "expected_runs": list(EXPECTED_GATE_A_RUNS),
        "passed_runs": len(runs),
        "worker_probe": probe,
        "runs": runs,
    }


def _runtime_binding(repository: Path, config_path: Path, launcher: Path) -> dict[str, Any]:
    try:
        source = production_source_bundle(repository, config_path)
        probe = probe_production_worker_environments(repository, config_path)
    except (OSError, RuntimeError, ValueError) as exc:
        raise IrregularGateEAuthorizationError(f"cannot bind production runtime: {exc}") from exc
    _require(probe.get("valid") is True, "production worker probe failed")
    return {
        "production_source_bundle": source,
        "worker_probe": probe,
        "launcher": {
            "path": LAUNCHER_RELATIVE.as_posix(),
            "sha256": _sha256_file(launcher),
        },
    }


def issue_irregular_gate_e_authorization(
    *,
    repository_root: str | Path,
    production_config: str | Path = PRODUCTION_CONFIG_RELATIVE.as_posix(),
    official_campaign_outdir: str | Path = OFFICIAL_CAMPAIGN_RELATIVE.as_posix(),
    authorization_path: str | Path = AUTHORIZATION_RELATIVE.as_posix(),
) -> dict[str, Any]:
    """Reaudita Puerta A y emite atómicamente el permiso irregular."""

    repository = _repository(repository_root)
    config_path = _exact_repository_path(
        repository, production_config, PRODUCTION_CONFIG_RELATIVE, label="production config"
    )
    official_outdir = _exact_repository_path(
        repository, official_campaign_outdir, OFFICIAL_CAMPAIGN_RELATIVE, label="campaign outdir"
    )
    destination = _exact_repository_path(
        repository, authorization_path, AUTHORIZATION_RELATIVE, label="authorization path"
    )
    launcher = _exact_repository_path(repository, LAUNCHER_RELATIVE, LAUNCHER_RELATIVE, label="launcher")
    config = _validate_config(config_path)
    _require(
        not official_outdir.exists(),
        "official irregular campaign outdir must not exist when authorization is issued",
    )
    evidence = audit_gate_a_canaries(repository, config)
    binding = _runtime_binding(repository, config_path, launcher)
    _require(
        evidence["worker_probe"] == binding["worker_probe"],
        "worker environment changed while issuing authorization",
    )
    payload: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "timestamp": _utc_now(),
        "gate": "E",
        "authorization_kind": "irregular_production_campaign",
        "success": True,
        "campaign_execution_allowed": True,
        "backend": BACKEND,
        "production_config": {
            "path": PRODUCTION_CONFIG_RELATIVE.as_posix(),
            "sha256": PRODUCTION_CONFIG_SHA256,
        },
        "official_campaign_outdir": OFFICIAL_CAMPAIGN_RELATIVE.as_posix(),
        "protected_case_ids": [],
        "protected_case_rows": [],
        "evidence": {"gate_a_canaries": evidence},
        "runtime_binding": binding,
    }
    payload["authorization_payload_sha256"] = _canonical_payload_sha256(payload)
    _atomic_json(destination, payload)
    return payload


def validate_irregular_authorized_runtime_binding(
    *, authorization: Mapping[str, Any], repository_root: str | Path, production_config: str | Path
) -> dict[str, Any]:
    repository = _repository(repository_root)
    config_path = _exact_repository_path(
        repository, production_config, PRODUCTION_CONFIG_RELATIVE, label="production config"
    )
    launcher = _exact_repository_path(repository, LAUNCHER_RELATIVE, LAUNCHER_RELATIVE, label="launcher")
    _validate_config(config_path)
    expected = authorization.get("runtime_binding")
    _require(isinstance(expected, Mapping), "irregular runtime binding is missing")
    current = _runtime_binding(repository, config_path, launcher)
    _require(dict(expected) == current, "irregular production runtime changed after authorization")
    return {
        "production_source_bundle_sha256": current["production_source_bundle"]["bundle_sha256"],
        "worker_probe_fingerprint_sha256": current["worker_probe"]["fingerprint_sha256"],
    }


def validate_irregular_gate_e_authorization(
    *,
    authorization_path: str | Path,
    repository_root: str | Path,
    production_config: str | Path,
    campaign_outdir: str | Path,
    backend: str,
) -> dict[str, Any]:
    """Valida en solo lectura el permiso, la evidencia y el runtime irregular."""

    repository = _repository(repository_root)
    auth_path = _exact_repository_path(
        repository, authorization_path, AUTHORIZATION_RELATIVE, label="authorization path"
    )
    config_path = _exact_repository_path(
        repository, production_config, PRODUCTION_CONFIG_RELATIVE, label="production config"
    )
    outdir = _exact_repository_path(
        repository, campaign_outdir, OFFICIAL_CAMPAIGN_RELATIVE, label="campaign outdir"
    )
    authorization, file_sha256 = _read_json(auth_path)
    _require(authorization.get("format_version") == FORMAT_VERSION, "authorization format changed")
    _require(authorization.get("gate") == "E", "authorization gate changed")
    _require(
        authorization.get("authorization_kind") == "irregular_production_campaign",
        "authorization kind changed",
    )
    _require(authorization.get("success") is True, "authorization is not successful")
    _require(authorization.get("campaign_execution_allowed") is True, "campaign is not authorized")
    _require(backend == BACKEND and authorization.get("backend") == BACKEND, "backend mismatch")
    _require(
        authorization.get("authorization_payload_sha256")
        == _canonical_payload_sha256(authorization),
        "authorization payload digest mismatch",
    )
    _require(
        authorization.get("official_campaign_outdir") == OFFICIAL_CAMPAIGN_RELATIVE.as_posix()
        and outdir == repository.joinpath(*OFFICIAL_CAMPAIGN_RELATIVE.parts),
        "authorized irregular campaign outdir changed",
    )
    config_record = authorization.get("production_config")
    _require(isinstance(config_record, Mapping), "authorization config record is missing")
    _require(
        config_record.get("path") == PRODUCTION_CONFIG_RELATIVE.as_posix()
        and config_record.get("sha256") == PRODUCTION_CONFIG_SHA256,
        "authorized irregular config changed",
    )
    config = _validate_config(config_path)
    _require(authorization.get("protected_case_ids") == [], "irregular campaign must not protect legacy cases")
    _require(authorization.get("protected_case_rows") == [], "irregular campaign has unexpected legacy rows")
    evidence = authorization.get("evidence")
    _require(isinstance(evidence, Mapping), "authorization evidence is missing")
    persisted_gate_a = evidence.get("gate_a_canaries")
    _require(isinstance(persisted_gate_a, Mapping), "Gate-A evidence is missing")
    current_gate_a = audit_gate_a_canaries(repository, config)
    _require(dict(persisted_gate_a) == current_gate_a, "Gate-A evidence changed after authorization")
    validate_irregular_authorized_runtime_binding(
        authorization=authorization,
        repository_root=repository,
        production_config=config_path,
    )
    result = dict(authorization)
    result["authorization_file_sha256"] = file_sha256
    result["authorization_profile"] = "irregular"
    return result


def verify_irregular_authorized_campaign_results(
    *, authorization: Mapping[str, Any], repository_root: str | Path, campaign_outdir: str | Path
) -> dict[str, Any]:
    """Rechaza el cierre si los 72 resultados no son completos y exactamente nulos."""

    repository = _repository(repository_root)
    outdir = _exact_repository_path(
        repository, campaign_outdir, OFFICIAL_CAMPAIGN_RELATIVE, label="campaign outdir"
    )
    config_path = repository.joinpath(*PRODUCTION_CONFIG_RELATIVE.parts)
    config = _validate_config(config_path)
    validate_irregular_authorized_runtime_binding(
        authorization=authorization,
        repository_root=repository,
        production_config=config_path,
    )
    summary = outdir / "campaign_summary.csv"
    if summary.is_symlink() or not summary.is_file():
        raise IrregularGateEAuthorizationError("irregular campaign summary is unavailable")
    with summary.open("r", encoding="utf-8", newline="") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    expected = tuple(expand_campaign(config))
    _require(len(rows) == len(expected) == 72, "irregular campaign is not exactly 72 rows")
    by_id = {row.get("case_id", ""): row for row in rows}
    _require(len(by_id) == 72, "irregular campaign contains duplicate case IDs")
    _require(set(by_id) == {case.case_id for case in expected}, "irregular campaign case set changed")
    for case in expected:
        row = by_id[case.case_id]
        _require(row.get("status") == "ok", f"irregular case failed: {case.case_id}")
        _require(row.get("placement_backend") == BACKEND, f"backend changed: {case.case_id}")
        _require(
            _finite(row.get("final_uniform_scale"), label="final scale")
            in (1.0, RELAXED_UNIFORM_SCALE),
            f"scale is not approved: {case.case_id}",
        )
        for name in TERMINAL_METRICS:
            _require(_finite(row.get(name), label=name) == 0.0, f"{name} is not zero: {case.case_id}")
        validation, _ = _read_json(
            outdir / "cases" / case.case_id / "audit" / "validation_report.json"
        )
        completion, _ = _read_json(
            outdir / "cases" / case.case_id / "audit" / "completion_record.json"
        )
        _require(validation.get("valid") is True, f"validation failed: {case.case_id}")
        _require(completion.get("row") == row, f"completion row changed: {case.case_id}")
        _verify_completion_files(outdir / "cases" / case.case_id, completion)
    return {"valid": True, "successful_case_count": 72, "failed_case_count": 0}


def _parser() -> argparse.ArgumentParser:
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Issue the fail-closed irregular Gate-E campaign authorization"
    )
    parser.add_argument("--repository-root", default=str(repository))
    parser.add_argument("--production-config", default=PRODUCTION_CONFIG_RELATIVE.as_posix())
    parser.add_argument("--official-campaign-outdir", default=OFFICIAL_CAMPAIGN_RELATIVE.as_posix())
    parser.add_argument("--authorization-path", default=AUTHORIZATION_RELATIVE.as_posix())
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        report = issue_irregular_gate_e_authorization(
            repository_root=args.repository_root,
            production_config=args.production_config,
            official_campaign_outdir=args.official_campaign_outdir,
            authorization_path=args.authorization_path,
        )
    except (IrregularGateEAuthorizationError, OSError, RuntimeError, ValueError) as exc:
        print(f"irregular-gate-e-authorization: {exc}")
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "IrregularGateEAuthorizationError",
    "audit_gate_a_canaries",
    "issue_irregular_gate_e_authorization",
    "validate_irregular_authorized_runtime_binding",
    "validate_irregular_gate_e_authorization",
    "verify_irregular_authorized_campaign_results",
]
