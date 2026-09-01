"""Autorización fail-closed de la campaña irregular 2D de 72 casos."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import sys
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np

from .campaign import CaseSpec, derive_subseed, expand_campaign
from .config import CampaignConfig, load_config
from .irregular_campaign_2d import (
    AUTHORIZATION_RELATIVE,
    CANARY_ROOT_RELATIVE,
    EXPECTED_CASE_COUNT,
    EXPECTED_GATE_A_RUNS,
    GEOMETRY_GATE_MONTAGE_RELATIVE,
    GEOMETRY_GATE_REPORT_RELATIVE,
    GEOMETRY_GATE_RUNNER_RELATIVE,
    LAUNCHER_RELATIVE,
    OFFICIAL_CAMPAIGN_RELATIVE,
    PRODUCTION_CONFIG_RELATIVE,
    PRODUCTION_CONFIG_SHA256,
    PROGRESSIVE_LAUNCHER_RELATIVE,
)
from .irregular_geometry_gate_2d import (
    GEOMETRY_GATE_2D_COUNT,
    GEOMETRY_GATE_2D_MONTAGE_COUNT,
    GEOMETRY_GATE_2D_SEED,
    MAXIMUM_MEAN_ORIENTED_BOUNDING_BOX_RATIO,
    MAXIMUM_ORIENTED_BOUNDING_BOX_RATIO,
    SEED_NAMESPACE,
)
from .packing_benchmark import production_source_bundle


FORMAT_VERSION = 1
BACKEND = "irregular_slot_2d"
AUTHORIZATION_FILE_FIELDS = {
    "format_version",
    "timestamp",
    "gate",
    "authorization_kind",
    "success",
    "campaign_execution_allowed",
    "backend",
    "production_config",
    "official_campaign_outdir",
    "expected_case_count",
    "evidence",
    "runtime_binding",
    "authorization_payload_sha256",
}
EXPECTED_CASE_BY_RUN = {run_id: run_id.rsplit("_run", 1)[0] for run_id in EXPECTED_GATE_A_RUNS}
SUMMARY_FIELDS = (
    "case_id",
    "status",
    "seed",
    "particle_count",
    "requested_aggregate_fraction",
    "realized_aggregate_fraction",
    "gradation_error",
    "requested_elongated_fraction",
    "realized_elongated_fraction",
    "node_count",
    "element_count",
    "placement_backend",
    "final_uniform_scale",
    "contact_count",
    "wall_contact_count",
    "sum_delta_squared",
    "maximum_penetration",
    "error",
)
REQUIRED_COMPLETION_FILES = {
    "Input_nodos.txt",
    "input_elements.txt",
    "audit/resolved_config.json",
    "audit/sampled_inclusions.csv",
    "audit/placement_report.json",
    "audit/topology_report.json",
    "audit/validation_report.json",
    "audit/roundtrip_report.json",
}
ALLOWED_COMPLETION_FILES = REQUIRED_COMPLETION_FILES | {
    "audit/section_report.json",
    "preview.png",
    "preview.vtm",
    "preview_particles.vtp",
    "preview_domain.vtp",
}


class IrregularGate2DAuthorizationError(ValueError):
    """Indica evidencia, identidad o resultados 2D no autorizables."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise IrregularGate2DAuthorizationError(message)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise IrregularGate2DAuthorizationError(f"required regular file is unavailable: {path}")
    return _sha256_bytes(path.read_bytes())


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise IrregularGate2DAuthorizationError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _read_json(path: Path) -> tuple[dict[str, Any], str]:
    if path.is_symlink() or not path.is_file():
        raise IrregularGate2DAuthorizationError(f"required JSON is unavailable: {path}")
    raw = path.read_bytes()
    try:
        value = json.loads(
            raw,
            object_pairs_hook=_strict_object,
            parse_constant=lambda value: (_ for _ in ()).throw(
                IrregularGate2DAuthorizationError(f"non-finite JSON number in {path}: {value}")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IrregularGate2DAuthorizationError(f"invalid JSON evidence {path}: {exc}") from exc
    _require(isinstance(value, dict), f"JSON evidence must be an object: {path}")
    return value, _sha256_bytes(raw)


def _repository(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    _require(not candidate.is_symlink(), "repository root must not be a symlink")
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
    _require(current == repository, f"{label} escapes repository")
    return lexical.resolve(strict=False)


def _canonical_digest(value: object) -> str:
    return _sha256_bytes(
        json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("ascii")
    )


def _canonical_payload_sha256(payload: Mapping[str, Any]) -> str:
    unsigned = dict(payload)
    for name in (
        "authorization_payload_sha256",
        "authorization_file_sha256",
        "authorization_profile",
        "mode",
    ):
        unsigned.pop(name, None)
    return _canonical_digest(unsigned)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    _require(not path.exists() and not path.is_symlink(), "authorization destination must be fresh")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _finite(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise IrregularGate2DAuthorizationError(f"{label} must be a finite number")
    try:
        result = float(value)
    except ValueError as exc:
        raise IrregularGate2DAuthorizationError(f"{label} must be a finite number") from exc
    _require(math.isfinite(result), f"{label} must be a finite number")
    return result


def _validate_config(path: Path) -> CampaignConfig:
    _require(
        _sha256_file(path) == PRODUCTION_CONFIG_SHA256,
        "2-D production configuration SHA-256 is not approved",
    )
    config = load_config(path)
    _require(config.dimension == 2, "production configuration is not 2-D")
    _require(config.placement.get("backend") == BACKEND, "2-D backend changed")
    cases = expand_campaign(config)
    _require(len(cases) == EXPECTED_CASE_COUNT, "configuration is not exactly 72 cases")
    _require(
        tuple(config.shape_generation["face_count_range"]) == (5, 10), "side-count contract changed"
    )
    _require(
        float(config.shape_generation["minimum_irregularity"]) == 0.12,
        "irregularity contract changed",
    )
    _require(
        float(config.shape_generation["minimum_parallel_angle_degrees"]) == 4.0,
        "parallel-angle contract changed",
    )
    _require(
        float(config.shape_generation["minimum_radial_separation_ratio"]) == 0.002,
        "radial-separation contract changed",
    )
    return config


def _read_single_summary(path: Path, case: CaseSpec) -> tuple[dict[str, str], str]:
    if path.is_symlink() or not path.is_file():
        raise IrregularGate2DAuthorizationError(f"canary summary is unavailable: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        _require(tuple(reader.fieldnames or ()) == SUMMARY_FIELDS, "summary schema changed")
        rows = [dict(row) for row in reader]
    _require(len(rows) == 1, "canary summary must contain exactly one row")
    row = rows[0]
    _require(row.get("case_id") == case.case_id, "canary case identity changed")
    _require(row.get("seed") == str(case.seed), "canary case seed changed")
    _require(row.get("status") == "ok", f"canary failed: {case.case_id}")
    return row, _sha256_file(path)


def _verify_completion_tree(
    case_dir: Path,
    completion: Mapping[str, Any],
    *,
    config: CampaignConfig,
    case: CaseSpec,
    row: Mapping[str, str],
) -> None:
    _require(not case_dir.is_symlink() and case_dir.is_dir(), "case directory is unsafe")
    _require(completion.get("format_version") == 1, "completion format changed")
    _require(completion.get("case_id") == case.case_id, "completion case changed")
    _require(completion.get("backend") == BACKEND, "completion backend changed")
    _require(
        completion.get("resolved_config_sha256") == _canonical_digest(config.to_dict()),
        "completion resolved-config digest changed",
    )
    _require(completion.get("row") == dict(row), "completion row differs from summary")
    _require(
        completion.get("row_sha256") == _canonical_digest(dict(row)),
        "completion row digest changed",
    )
    files = completion.get("files")
    directories = completion.get("directories")
    _require(isinstance(files, Mapping), "completion file inventory is missing")
    _require(directories == ["audit"], "completion directory inventory changed")
    _require(REQUIRED_COMPLETION_FILES.issubset(files), "completion required files are missing")
    _require(set(files).issubset(ALLOWED_COMPLETION_FILES), "completion contains unmanaged files")
    expected_files: dict[str, str] = {}
    for relative, expected_hash in files.items():
        _require(isinstance(relative, str), "completion path is invalid")
        pure = PurePosixPath(relative)
        _require(
            not pure.is_absolute()
            and pure.as_posix() == relative
            and all(part not in {"", ".", ".."} for part in pure.parts),
            "completion path escapes case",
        )
        _require(
            isinstance(expected_hash, str)
            and len(expected_hash) == 64
            and all(character in "0123456789abcdef" for character in expected_hash),
            f"invalid completion hash: {relative}",
        )
        _require(
            _sha256_file(case_dir.joinpath(*pure.parts)) == expected_hash,
            f"completion artifact changed: {relative}",
        )
        expected_files[relative] = expected_hash
    actual_files: set[str] = set()
    actual_directories: set[str] = set()
    for path in sorted(case_dir.rglob("*")):
        relative = path.relative_to(case_dir).as_posix()
        if relative == "audit/completion_record.json":
            continue
        _require(not path.is_symlink(), f"symlink in completion tree: {relative}")
        if path.is_dir():
            actual_directories.add(relative)
        elif path.is_file():
            actual_files.add(relative)
        else:
            raise IrregularGate2DAuthorizationError(f"unsupported completion entry: {relative}")
    _require(actual_files == set(expected_files), "completion file inventory is not exact")
    _require(actual_directories == {"audit"}, "completion directory inventory is not exact")


def _validate_resolved_config(
    resolved: Mapping[str, Any], config: CampaignConfig, case: CaseSpec
) -> None:
    normalized_config = json.loads(json.dumps(config.to_dict(), allow_nan=False))
    for key, expected in normalized_config.items():
        _require(resolved.get(key) == expected, f"resolved configuration changed: {key}")
    normalized_case = json.loads(json.dumps(case.to_dict(), allow_nan=False))
    _require(resolved.get("case") == normalized_case, "resolved case/seed changed")


def _validate_geometry(
    validation: Mapping[str, Any], config: CampaignConfig, case: CaseSpec, row: Mapping[str, str]
) -> dict[str, Any]:
    _require(validation.get("valid") is True, f"validation failed: {case.case_id}")
    for section in ("geometry", "topology", "files"):
        value = validation.get(section)
        _require(
            isinstance(value, Mapping) and value.get("valid") is True,
            f"validation section failed in {case.case_id}: {section}",
        )
    geometry = validation["geometry"]
    assert isinstance(geometry, Mapping)
    lower, upper = config.shape_generation["face_count_range"]
    _require(
        int(geometry.get("minimum_particle_face_count", -1)) >= lower
        and int(geometry.get("maximum_particle_face_count", upper + 1)) <= upper,
        f"side-count contract failed: {case.case_id}",
    )
    _require(
        _finite(geometry.get("minimum_shape_irregularity"), label="minimum irregularity")
        >= float(config.shape_generation["minimum_irregularity"]),
        f"irregularity contract failed: {case.case_id}",
    )
    _require(
        _finite(
            geometry.get("minimum_parallel_separation_degrees"),
            label="minimum parallel separation",
        )
        >= float(config.shape_generation["minimum_parallel_angle_degrees"]),
        f"parallel-angle contract failed: {case.case_id}",
    )
    _require(
        _finite(
            geometry.get("minimum_radial_separation_ratio"),
            label="minimum radial separation",
        )
        >= float(config.shape_generation["minimum_radial_separation_ratio"]),
        f"radial-separation contract failed: {case.case_id}",
    )
    diversity = geometry.get("shape_diversity")
    _require(
        isinstance(diversity, Mapping) and diversity.get("valid") is True,
        f"shape diversity failed: {case.case_id}",
    )
    _require(
        _finite(diversity.get("unique_fingerprint_fraction"), label="unique fraction") >= 0.99,
        f"unique fingerprint fraction failed: {case.case_id}",
    )
    maximum_multiplicity = diversity.get("maximum_fingerprint_multiplicity")
    distinct_sides = diversity.get("distinct_face_counts")
    distinct_irregularity = diversity.get("distinct_irregularity_count")
    _require(
        isinstance(maximum_multiplicity, int)
        and not isinstance(maximum_multiplicity, bool)
        and maximum_multiplicity <= 2
        and isinstance(distinct_sides, list)
        and len(distinct_sides) >= 2
        and isinstance(distinct_irregularity, int)
        and not isinstance(distinct_irregularity, bool)
        and distinct_irregularity >= 2,
        f"shape diversity contract failed: {case.case_id}",
    )
    requested = float(config.coarse_aggregate[case.coarse_aggregate_code])
    _require(
        _finite(row.get("requested_aggregate_fraction"), label="requested fraction") == requested,
        f"requested fraction changed: {case.case_id}",
    )
    realized = _finite(row.get("realized_aggregate_fraction"), label="realized fraction")
    assert config.sampling_tolerance is not None
    _require(
        abs(realized - requested) <= config.sampling_tolerance,
        f"realized fraction is outside tolerance: {case.case_id}",
    )
    return dict(geometry)


def _validate_irregular_slot_2d_placement(
    placement: Mapping[str, Any], case: CaseSpec, row: Mapping[str, str]
) -> None:
    """Verifica la evidencia terminal exacta del inicializador certificado 2D."""

    label = case.case_id
    _require(placement.get("success") is True, f"placement failed: {label}")
    _require(placement.get("dimension") == 2, f"placement dimension changed: {label}")
    _require(placement.get("backend") == BACKEND, f"placement backend changed: {label}")
    _require(
        placement.get("initializer_strategy")
        in {"oriented_rectangle_guillotine", "sequential_sat"},
        f"initializer strategy changed: {label}",
    )
    _require(
        placement.get("initial_state_exactly_separated") is True,
        f"initial state is not exactly separated: {label}",
    )
    _require(
        placement.get("identity_and_shape_preserved") is True,
        f"particle identity or shape changed: {label}",
    )
    for field in (
        "sat_overlap_count",
        "wall_overlap_count",
        "sum_delta_squared",
        "maximum_penetration",
    ):
        _require(
            _finite(placement.get(field), label=f"placement {field}") == 0.0,
            f"nonzero certified placement metric {field}: {label}",
        )
    _require(
        _finite(placement.get("final_uniform_scale"), label="final uniform scale") == 1.0,
        f"placement changed particle scale: {label}",
    )
    configured_clearance = _finite(
        placement.get("configured_clearance"), label="configured clearance"
    )
    topology_tolerance_bound = _finite(
        placement.get("topology_tolerance_bound"), label="topology tolerance bound"
    )
    certified_topology_clearance = _finite(
        placement.get("certified_topology_clearance"),
        label="certified topology clearance",
    )
    _require(
        configured_clearance >= 0.0
        and topology_tolerance_bound > 0.0
        and certified_topology_clearance > topology_tolerance_bound
        and certified_topology_clearance >= configured_clearance,
        f"topology clearance certificate failed: {label}",
    )
    _require(
        row.get("placement_backend") == BACKEND,
        f"summary placement backend changed: {label}",
    )
    for field in (
        "final_uniform_scale",
        "contact_count",
        "wall_contact_count",
        "sum_delta_squared",
        "maximum_penetration",
    ):
        _require(
            _finite(row.get(field), label=f"summary {field}")
            == _finite(placement.get(field), label=f"placement {field}"),
            f"summary/placement mismatch for {field}: {label}",
        )


def _audit_case(
    run_root: Path,
    *,
    config: CampaignConfig,
    case: CaseSpec,
    supplied_row: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    _require(not run_root.is_symlink() and run_root.is_dir(), f"unsafe run root: {run_root}")
    expected_root_entries = {"campaign_manifest.json", "campaign_summary.csv", "cases"}
    _require(
        {path.name for path in run_root.iterdir()} == expected_root_entries,
        f"run root is not the exact managed tree: {run_root}",
    )
    manifest, manifest_sha256 = _read_json(run_root / "campaign_manifest.json")
    normalized_config = json.loads(json.dumps(config.to_dict(), allow_nan=False))
    _require(
        manifest.get("selected_case_count") == 1
        and manifest.get("successful_case_count") == 1
        and manifest.get("failed_case_count") == 0
        and manifest.get("selected_case_ids") == [case.case_id]
        and manifest.get("resolved_config") == normalized_config,
        f"canary manifest is incomplete or divergent: {case.case_id}",
    )
    cases_root = run_root / "cases"
    _require(
        not cases_root.is_symlink()
        and cases_root.is_dir()
        and {path.name for path in cases_root.iterdir()} == {case.case_id},
        f"run case tree changed: {run_root}",
    )
    row, summary_sha256 = (
        _read_single_summary(run_root / "campaign_summary.csv", case)
        if supplied_row is None
        else (dict(supplied_row), _sha256_file(run_root / "campaign_summary.csv"))
    )
    case_dir = cases_root / case.case_id
    audit = case_dir / "audit"
    completion, completion_sha256 = _read_json(audit / "completion_record.json")
    validation, validation_sha256 = _read_json(audit / "validation_report.json")
    placement, placement_sha256 = _read_json(audit / "placement_report.json")
    topology, _ = _read_json(audit / "topology_report.json")
    roundtrip, _ = _read_json(audit / "roundtrip_report.json")
    resolved, _ = _read_json(audit / "resolved_config.json")
    _verify_completion_tree(case_dir, completion, config=config, case=case, row=row)
    _validate_resolved_config(resolved, config, case)
    _require(topology.get("valid") is True, f"topology failed: {case.case_id}")
    _require(roundtrip.get("valid") is True, f"roundtrip failed: {case.case_id}")
    geometry = _validate_geometry(validation, config, case, row)
    _validate_irregular_slot_2d_placement(placement, case, row)
    return {
        "case_id": case.case_id,
        "summary_sha256": summary_sha256,
        "manifest_sha256": manifest_sha256,
        "completion_sha256": completion_sha256,
        "validation_sha256": validation_sha256,
        "placement_sha256": placement_sha256,
        "particle_count": int(row["particle_count"]),
        "requested_aggregate_fraction": float(config.coarse_aggregate[case.coarse_aggregate_code]),
        "realized_aggregate_fraction": float(row["realized_aggregate_fraction"]),
        "minimum_shape_irregularity": float(geometry["minimum_shape_irregularity"]),
        "minimum_parallel_separation_degrees": float(
            geometry["minimum_parallel_separation_degrees"]
        ),
        "minimum_radial_separation_ratio": float(geometry["minimum_radial_separation_ratio"]),
    }


def audit_gate_a_canaries_2d(repository: Path, config: CampaignConfig) -> dict[str, Any]:
    root = repository.joinpath(*CANARY_ROOT_RELATIVE.parts)
    _require(not root.is_symlink() and root.is_dir(), "2-D canary root is unavailable")
    discovered = {entry.name for entry in root.iterdir()}
    _require(discovered == set(EXPECTED_GATE_A_RUNS), "2-D canary whitelist changed")
    cases = {case.case_id: case for case in expand_campaign(config)}
    runs = []
    for run_id in EXPECTED_GATE_A_RUNS:
        case = cases[EXPECTED_CASE_BY_RUN[run_id]]
        runs.append({"run_id": run_id, **_audit_case(root / run_id, config=config, case=case)})
    return {
        "gate": "A-2D",
        "success": True,
        "campaign_execution_allowed": False,
        "expected_runs": list(EXPECTED_GATE_A_RUNS),
        "passed_runs": len(runs),
        "runs": runs,
    }


def audit_geometry_gate_2d(repository: Path, config: CampaignConfig) -> dict[str, Any]:
    report_path = repository.joinpath(*GEOMETRY_GATE_REPORT_RELATIVE.parts)
    montage_path = repository.joinpath(*GEOMETRY_GATE_MONTAGE_RELATIVE.parts)
    report, report_sha256 = _read_json(report_path)
    _require(report.get("format_version") == 1, "2-D geometry-gate format changed")
    _require(report.get("gate") == "irregular_polygon_geometry_2d", "2-D geometry gate changed")
    _require(report.get("valid") is True, "2-D geometry gate failed")
    contract = report.get("contract")
    generation = report.get("generation")
    audit = report.get("audit")
    montage = report.get("montage")
    _require(
        isinstance(contract, Mapping)
        and contract.get("dimension") == 2
        and contract.get("side_count_range") == [5, 10]
        and contract.get("radial_jitter") == float(config.shape_generation["radial_jitter"])
        and contract.get("minimum_irregularity")
        == float(config.shape_generation["minimum_irregularity"])
        and contract.get("minimum_parallel_angle_degrees")
        == float(config.shape_generation["minimum_parallel_angle_degrees"])
        and contract.get("minimum_radial_separation_ratio")
        == float(config.shape_generation["minimum_radial_separation_ratio"])
        and contract.get("maximum_mean_oriented_bounding_box_ratio")
        == MAXIMUM_MEAN_ORIENTED_BOUNDING_BOX_RATIO
        and contract.get("maximum_oriented_bounding_box_ratio")
        == MAXIMUM_ORIENTED_BOUNDING_BOX_RATIO
        and contract.get("montage_particle_count") == GEOMETRY_GATE_2D_MONTAGE_COUNT,
        "2-D geometry contract differs from sealed config",
    )
    expected_subseeds = [
        derive_subseed(GEOMETRY_GATE_2D_SEED, SEED_NAMESPACE, particle_id)
        for particle_id in range(1, GEOMETRY_GATE_2D_COUNT + 1)
    ]
    _require(
        isinstance(generation, Mapping)
        and generation.get("requested_count") == GEOMETRY_GATE_2D_COUNT
        and generation.get("generated_count") == GEOMETRY_GATE_2D_COUNT
        and generation.get("seed") == GEOMETRY_GATE_2D_SEED == config.master_seed
        and generation.get("regular_fallback_allowed") is False
        and generation.get("subseeds") == expected_subseeds
        and generation.get("subseed_derivation")
        == {
            "function": "external_postprocess.campaign.derive_subseed",
            "namespace": SEED_NAMESPACE,
            "index": "particle_id",
        },
        "2-D geometry generation evidence is incomplete",
    )
    _require(
        isinstance(audit, Mapping)
        and audit.get("valid") is True
        and audit.get("particle_count") == GEOMETRY_GATE_2D_COUNT,
        "2-D geometry audit is incomplete",
    )
    diversity = audit.get("diversity")
    individual = audit.get("individual_contract")
    extrema = individual.get("extrema") if isinstance(individual, Mapping) else None
    maximum_multiplicity = (
        diversity.get("maximum_fingerprint_multiplicity")
        if isinstance(diversity, Mapping)
        else None
    )
    distinct_side_count = (
        diversity.get("distinct_side_count") if isinstance(diversity, Mapping) else None
    )
    _require(
        isinstance(diversity, Mapping)
        and diversity.get("valid") is True
        and _finite(diversity.get("unique_fingerprint_fraction"), label="geometry unique fraction")
        >= 0.99
        and isinstance(maximum_multiplicity, int)
        and not isinstance(maximum_multiplicity, bool)
        and maximum_multiplicity <= 2
        and isinstance(distinct_side_count, int)
        and not isinstance(distinct_side_count, bool)
        and distinct_side_count == 6
        and diversity.get("distinct_face_counts") == [5, 6, 7, 8, 9, 10]
        and diversity.get("all_side_counts_present") is True
        and _finite(
            diversity.get("distinct_irregularity_fraction"),
            label="geometry irregularity diversity",
        )
        >= 0.90,
        "2-D geometry diversity is insufficient",
    )
    histogram = diversity.get("side_count_histogram")
    _require(
        isinstance(histogram, Mapping)
        and set(histogram) == {"5", "6", "7", "8", "9", "10"}
        and all(
            isinstance(histogram[str(side_count)], int)
            and not isinstance(histogram[str(side_count)], bool)
            and histogram[str(side_count)] > 0
            for side_count in range(5, 11)
        )
        and sum(histogram.values()) == GEOMETRY_GATE_2D_COUNT,
        "2-D geometry side-count coverage is incomplete",
    )
    _require(isinstance(extrema, Mapping), "2-D geometry extrema are unavailable")
    required_extrema = {
        "side_count",
        "area",
        "aspect_ratio",
        "minimum_edge_length",
        "shape_irregularity",
        "minimum_parallel_separation_degrees",
        "minimum_radial_separation_ratio",
        "oriented_bounding_box_ratio",
        "oriented_bounding_box_area",
        "oriented_bounding_box_excess_area",
        "vertex_centroid_norm",
        "area_centroid_norm",
    }
    _require(
        required_extrema.issubset(extrema),
        "2-D geometry extrema omit sealed metrics",
    )
    _require(
        isinstance(individual, Mapping)
        and individual.get("valid") is True
        and _finite(extrema["side_count"]["minimum"], label="minimum side count") >= 5
        and _finite(extrema["side_count"]["maximum"], label="maximum side count") <= 10
        and _finite(extrema["aspect_ratio"]["maximum"], label="maximum aspect ratio") <= 1.35
        and _finite(extrema["shape_irregularity"]["minimum"], label="minimum irregularity") >= 0.12
        and _finite(
            extrema["minimum_parallel_separation_degrees"]["minimum"],
            label="minimum parallel separation",
        )
        >= 4.0
        and _finite(
            extrema["minimum_radial_separation_ratio"]["minimum"],
            label="minimum radial separation",
        )
        >= 0.002
        and _finite(
            extrema["oriented_bounding_box_ratio"]["maximum"],
            label="maximum oriented bounding-box ratio",
        )
        <= MAXIMUM_ORIENTED_BOUNDING_BOX_RATIO
        and _finite(
            extrema["oriented_bounding_box_excess_area"]["minimum"],
            label="minimum oriented bounding-box excess area",
        )
        >= 0.0,
        "2-D geometry extrema violate sealed thresholds",
    )
    _require(
        _finite(
            diversity.get("mean_oriented_bounding_box_ratio"),
            label="mean oriented bounding-box ratio",
        )
        <= MAXIMUM_MEAN_ORIENTED_BOUNDING_BOX_RATIO
        and _finite(
            diversity.get("maximum_oriented_bounding_box_ratio"),
            label="population maximum oriented bounding-box ratio",
        )
        == _finite(
            extrema["oriented_bounding_box_ratio"]["maximum"],
            label="extrema maximum oriented bounding-box ratio",
        ),
        "2-D oriented bounding-box capacity contract failed",
    )
    records = audit.get("records")
    _require(
        isinstance(records, list) and len(records) == GEOMETRY_GATE_2D_COUNT,
        "2-D individual geometry evidence is incomplete",
    )
    reported_histogram = {str(side_count): 0 for side_count in range(5, 11)}
    for particle_id, record in enumerate(records, 1):
        _require(
            isinstance(record, Mapping)
            and record.get("particle_id") == particle_id
            and record.get("ccw") is True
            and record.get("strictly_convex") is True
            and record.get("facets_empty") is True
            and record.get("vertex_centered") is True,
            f"2-D individual polygon invariant failed: {particle_id}",
        )
        side_count = record.get("side_count")
        _require(
            isinstance(side_count, int)
            and not isinstance(side_count, bool)
            and 5 <= side_count <= 10,
            f"2-D polygon side count failed: {particle_id}",
        )
        reported_histogram[str(side_count)] += 1
        area = _finite(record.get("area"), label="polygon area")
        ratio = _finite(
            record.get("oriented_bounding_box_ratio"),
            label="polygon oriented bounding-box ratio",
        )
        box_area = _finite(
            record.get("oriented_bounding_box_area"),
            label="polygon oriented bounding-box area",
        )
        excess = _finite(
            record.get("oriented_bounding_box_excess_area"),
            label="polygon oriented bounding-box excess area",
        )
        _require(
            area > 0.0
            and math.isclose(box_area, area * ratio, rel_tol=1.0e-12, abs_tol=1.0e-12)
            and math.isclose(excess, box_area - area, rel_tol=1.0e-12, abs_tol=1.0e-12),
            f"2-D polygon bounding-box evidence is inconsistent: {particle_id}",
        )
    _require(reported_histogram == dict(histogram), "2-D side histogram differs from records")
    _require(
        isinstance(montage, Mapping)
        and montage.get("requested") is True
        and montage.get("particle_count") == GEOMETRY_GATE_2D_MONTAGE_COUNT
        and Path(str(montage.get("path"))).resolve(strict=False) == montage_path,
        "2-D montage evidence is incomplete",
    )
    montage_sha256 = _sha256_file(montage_path)
    _require(montage_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", "2-D montage is not PNG")
    return {
        "gate": "geometry-2D",
        "success": True,
        "particle_count": GEOMETRY_GATE_2D_COUNT,
        "report_path": GEOMETRY_GATE_REPORT_RELATIVE.as_posix(),
        "report_sha256": report_sha256,
        "montage_path": GEOMETRY_GATE_MONTAGE_RELATIVE.as_posix(),
        "montage_sha256": montage_sha256,
        "unique_fingerprint_fraction": diversity["unique_fingerprint_fraction"],
        "maximum_fingerprint_multiplicity": diversity["maximum_fingerprint_multiplicity"],
        "side_count_histogram": dict(histogram),
        "mean_oriented_bounding_box_ratio": diversity["mean_oriented_bounding_box_ratio"],
        "maximum_oriented_bounding_box_ratio": diversity["maximum_oriented_bounding_box_ratio"],
    }


def _controller_probe() -> dict[str, Any]:
    executable = Path(sys.executable).resolve(strict=True)
    payload = {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "executable": str(executable),
        "numpy": np.__version__,
        "platform_system": platform.system(),
        "platform_machine": platform.machine(),
    }
    payload["fingerprint_sha256"] = _canonical_digest(payload)
    return payload


def _runtime_binding(repository: Path, config_path: Path) -> dict[str, Any]:
    try:
        source = production_source_bundle(repository, config_path)
    except (OSError, RuntimeError, ValueError) as exc:
        raise IrregularGate2DAuthorizationError(
            f"cannot bind 2-D production source: {exc}"
        ) from exc
    scripts = {}
    for relative in (
        LAUNCHER_RELATIVE,
        PROGRESSIVE_LAUNCHER_RELATIVE,
        GEOMETRY_GATE_RUNNER_RELATIVE,
    ):
        path = repository.joinpath(*relative.parts)
        scripts[relative.as_posix()] = _sha256_file(path)
    return {
        "production_source_bundle": source,
        "controller_probe": _controller_probe(),
        "scripts": scripts,
    }


def issue_irregular_gate_2d_authorization(
    *,
    repository_root: str | Path,
    production_config: str | Path = PRODUCTION_CONFIG_RELATIVE.as_posix(),
    official_campaign_outdir: str | Path = OFFICIAL_CAMPAIGN_RELATIVE.as_posix(),
    authorization_path: str | Path = AUTHORIZATION_RELATIVE.as_posix(),
) -> dict[str, Any]:
    repository = _repository(repository_root)
    config_path = _exact_repository_path(
        repository, production_config, PRODUCTION_CONFIG_RELATIVE, label="production config"
    )
    outdir = _exact_repository_path(
        repository, official_campaign_outdir, OFFICIAL_CAMPAIGN_RELATIVE, label="campaign outdir"
    )
    destination = _exact_repository_path(
        repository, authorization_path, AUTHORIZATION_RELATIVE, label="authorization path"
    )
    config = _validate_config(config_path)
    _require(not outdir.exists(), "official 2-D campaign outdir must not exist at authorization")
    geometry = audit_geometry_gate_2d(repository, config)
    canaries = audit_gate_a_canaries_2d(repository, config)
    payload: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "timestamp": _utc_now(),
        "gate": "E-2D",
        "authorization_kind": "irregular_2d_production_campaign",
        "success": True,
        "campaign_execution_allowed": True,
        "backend": BACKEND,
        "production_config": {
            "path": PRODUCTION_CONFIG_RELATIVE.as_posix(),
            "sha256": PRODUCTION_CONFIG_SHA256,
        },
        "official_campaign_outdir": OFFICIAL_CAMPAIGN_RELATIVE.as_posix(),
        "expected_case_count": EXPECTED_CASE_COUNT,
        "evidence": {"geometry_gate": geometry, "gate_a_canaries": canaries},
        "runtime_binding": _runtime_binding(repository, config_path),
    }
    payload["authorization_payload_sha256"] = _canonical_payload_sha256(payload)
    _atomic_json(destination, payload)
    return payload


def validate_irregular_gate_2d_runtime_binding(
    *,
    authorization: Mapping[str, Any],
    repository_root: str | Path,
    production_config: str | Path,
) -> dict[str, Any]:
    repository = _repository(repository_root)
    config_path = _exact_repository_path(
        repository, production_config, PRODUCTION_CONFIG_RELATIVE, label="production config"
    )
    _validate_config(config_path)
    expected = authorization.get("runtime_binding")
    _require(isinstance(expected, Mapping), "2-D runtime binding is missing")
    current = _runtime_binding(repository, config_path)
    _require(dict(expected) == current, "2-D production runtime changed after authorization")
    return {
        "production_source_bundle_sha256": current["production_source_bundle"]["bundle_sha256"],
        "controller_fingerprint_sha256": current["controller_probe"]["fingerprint_sha256"],
    }


def validate_irregular_gate_2d_authorization(
    *,
    authorization_path: str | Path,
    repository_root: str | Path,
    production_config: str | Path,
    campaign_outdir: str | Path,
    backend: str,
) -> dict[str, Any]:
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
    _require(
        set(authorization) == AUTHORIZATION_FILE_FIELDS,
        "authorization file schema changed",
    )
    _require(authorization.get("format_version") == FORMAT_VERSION, "authorization format changed")
    _require(authorization.get("gate") == "E-2D", "authorization gate changed")
    _require(
        authorization.get("authorization_kind") == "irregular_2d_production_campaign",
        "authorization kind changed",
    )
    _require(
        authorization.get("success") is True
        and authorization.get("campaign_execution_allowed") is True,
        "2-D campaign is not authorized",
    )
    _require(backend == BACKEND and authorization.get("backend") == BACKEND, "backend mismatch")
    _require(
        authorization.get("authorization_payload_sha256")
        == _canonical_payload_sha256(authorization),
        "authorization payload digest mismatch",
    )
    _require(
        authorization.get("expected_case_count") == EXPECTED_CASE_COUNT,
        "authorized 2-D case count changed",
    )
    _require(
        authorization.get("official_campaign_outdir") == OFFICIAL_CAMPAIGN_RELATIVE.as_posix()
        and outdir == repository.joinpath(*OFFICIAL_CAMPAIGN_RELATIVE.parts),
        "authorized 2-D outdir changed",
    )
    record = authorization.get("production_config")
    _require(
        isinstance(record, Mapping)
        and record.get("path") == PRODUCTION_CONFIG_RELATIVE.as_posix()
        and record.get("sha256") == PRODUCTION_CONFIG_SHA256,
        "authorized 2-D config changed",
    )
    config = _validate_config(config_path)
    evidence = authorization.get("evidence")
    _require(isinstance(evidence, Mapping), "authorization evidence is missing")
    _require(
        evidence.get("geometry_gate") == audit_geometry_gate_2d(repository, config),
        "2-D geometry evidence changed",
    )
    _require(
        evidence.get("gate_a_canaries") == audit_gate_a_canaries_2d(repository, config),
        "2-D canary evidence changed",
    )
    validate_irregular_gate_2d_runtime_binding(
        authorization=authorization,
        repository_root=repository,
        production_config=config_path,
    )
    result = dict(authorization)
    result["authorization_file_sha256"] = file_sha256
    result["authorization_profile"] = "irregular_2d"
    return result


def verify_irregular_authorized_campaign_results_2d(
    *,
    authorization: Mapping[str, Any],
    repository_root: str | Path,
    campaign_outdir: str | Path,
) -> dict[str, Any]:
    repository = _repository(repository_root)
    outdir = _exact_repository_path(
        repository, campaign_outdir, OFFICIAL_CAMPAIGN_RELATIVE, label="campaign outdir"
    )
    config_path = repository.joinpath(*PRODUCTION_CONFIG_RELATIVE.parts)
    config = _validate_config(config_path)
    _require(
        authorization.get("success") is True
        and authorization.get("campaign_execution_allowed") is True
        and authorization.get("backend") == BACKEND
        and authorization.get("expected_case_count") == EXPECTED_CASE_COUNT
        and authorization.get("authorization_profile") == "irregular_2d"
        and authorization.get("mode") == "authorized_campaign"
        and isinstance(authorization.get("authorization_file_sha256"), str)
        and len(authorization["authorization_file_sha256"]) == 64
        and authorization.get("authorization_payload_sha256")
        == _canonical_payload_sha256(authorization),
        "2-D authorization payload is invalid at final verification",
    )
    validate_irregular_gate_2d_runtime_binding(
        authorization=authorization,
        repository_root=repository,
        production_config=config_path,
    )
    evidence = authorization.get("evidence")
    _require(isinstance(evidence, Mapping), "authorization evidence is missing at closeout")
    _require(
        evidence.get("geometry_gate") == audit_geometry_gate_2d(repository, config),
        "2-D geometry evidence changed during campaign execution",
    )
    _require(
        evidence.get("gate_a_canaries") == audit_gate_a_canaries_2d(repository, config),
        "2-D canary evidence changed during campaign execution",
    )
    _require(not outdir.is_symlink() and outdir.is_dir(), "official 2-D output is unavailable")
    _require(
        {path.name for path in outdir.iterdir()}
        == {
            ".gate_e_campaign.lock",
            "campaign_manifest.json",
            "campaign_summary.csv",
            "cases",
        },
        "official 2-D output tree contains unmanaged entries",
    )
    lock_path = outdir / ".gate_e_campaign.lock"
    _require(
        not lock_path.is_symlink() and lock_path.is_file(),
        "official 2-D execution lock is unsafe",
    )
    manifest, manifest_sha256 = _read_json(outdir / "campaign_manifest.json")
    summary = outdir / "campaign_summary.csv"
    with summary.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        _require(
            tuple(reader.fieldnames or ()) == SUMMARY_FIELDS, "campaign summary schema changed"
        )
        rows = [dict(row) for row in reader]
    expected = tuple(expand_campaign(config))
    expected_ids = [case.case_id for case in expected]
    _require(len(rows) == len(expected) == EXPECTED_CASE_COUNT, "campaign is not exactly 72 rows")
    by_id = {row.get("case_id", ""): row for row in rows}
    _require(
        len(by_id) == EXPECTED_CASE_COUNT and set(by_id) == set(expected_ids),
        "campaign case set changed",
    )
    normalized_config = json.loads(json.dumps(config.to_dict(), allow_nan=False))
    gate_execution = manifest.get("gate_e_execution")
    _require(
        manifest.get("format_version") == FORMAT_VERSION
        and manifest.get("generator") == "external_postprocess"
        and manifest.get("selected_case_count") == EXPECTED_CASE_COUNT
        and manifest.get("successful_case_count") == EXPECTED_CASE_COUNT
        and manifest.get("failed_case_count") == 0
        and manifest.get("selected_case_ids") == expected_ids
        and manifest.get("resolved_config") == normalized_config,
        "campaign manifest is incomplete or divergent",
    )
    _require(
        isinstance(gate_execution, Mapping)
        and gate_execution.get("mode") == "authorized_campaign"
        and gate_execution.get("campaign_execution_allowed") is True
        and gate_execution.get("authorization_file_sha256")
        == authorization["authorization_file_sha256"]
        and gate_execution.get("protected_case_ids") == []
        and gate_execution.get("provenance")
        == "irregular_2d_gate_authorized_production",
        "campaign manifest authorization provenance is incomplete or divergent",
    )
    cases_root = outdir / "cases"
    _require(
        not cases_root.is_symlink()
        and cases_root.is_dir()
        and {path.name for path in cases_root.iterdir()} == set(expected_ids),
        "campaign cases directory is not exact",
    )
    for case in expected:
        row = by_id[case.case_id]
        _require(row.get("status") == "ok", f"2-D case failed: {case.case_id}")
        _require(row.get("seed") == str(case.seed), f"2-D case seed changed: {case.case_id}")
        case_dir = cases_root / case.case_id
        audit = case_dir / "audit"
        completion, _ = _read_json(audit / "completion_record.json")
        validation, _ = _read_json(audit / "validation_report.json")
        placement, _ = _read_json(audit / "placement_report.json")
        topology, _ = _read_json(audit / "topology_report.json")
        roundtrip, _ = _read_json(audit / "roundtrip_report.json")
        resolved, _ = _read_json(audit / "resolved_config.json")
        _verify_completion_tree(case_dir, completion, config=config, case=case, row=row)
        _validate_resolved_config(resolved, config, case)
        _validate_geometry(validation, config, case, row)
        _require(topology.get("valid") is True, f"topology failed: {case.case_id}")
        _require(roundtrip.get("valid") is True, f"roundtrip failed: {case.case_id}")
        _validate_irregular_slot_2d_placement(placement, case, row)
    return {
        "valid": True,
        "successful_case_count": EXPECTED_CASE_COUNT,
        "failed_case_count": 0,
        "campaign_manifest_sha256": manifest_sha256,
        "campaign_summary_sha256": _sha256_file(summary),
    }


def _parser() -> argparse.ArgumentParser:
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Issue the fail-closed irregular 2-D authorization"
    )
    parser.add_argument("--repository-root", default=str(repository))
    parser.add_argument("--production-config", default=PRODUCTION_CONFIG_RELATIVE.as_posix())
    parser.add_argument("--official-campaign-outdir", default=OFFICIAL_CAMPAIGN_RELATIVE.as_posix())
    parser.add_argument("--authorization-path", default=AUTHORIZATION_RELATIVE.as_posix())
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        result = issue_irregular_gate_2d_authorization(
            repository_root=args.repository_root,
            production_config=args.production_config,
            official_campaign_outdir=args.official_campaign_outdir,
            authorization_path=args.authorization_path,
        )
    except (IrregularGate2DAuthorizationError, OSError, RuntimeError, ValueError) as exc:
        print(f"irregular-gate-2d-authorization: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "IrregularGate2DAuthorizationError",
    "audit_gate_a_canaries_2d",
    "audit_geometry_gate_2d",
    "issue_irregular_gate_2d_authorization",
    "validate_irregular_gate_2d_authorization",
    "validate_irregular_gate_2d_runtime_binding",
    "verify_irregular_authorized_campaign_results_2d",
]
