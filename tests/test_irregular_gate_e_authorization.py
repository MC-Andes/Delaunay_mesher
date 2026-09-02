from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest

from external_postprocess.campaign import campaign_manifest, expand_campaign
from external_postprocess.config import load_config
from external_postprocess.irregular_campaign import (
    AUTHORIZATION_RELATIVE,
    CANARY_ROOT_RELATIVE,
    EXPECTED_GATE_A_RUNS,
    GEOMETRY_GATE_MONTAGE_RELATIVE,
    GEOMETRY_GATE_REPORT_RELATIVE,
    LAUNCHER_RELATIVE,
    OFFICIAL_CAMPAIGN_RELATIVE,
    PRODUCTION_CONFIG_RELATIVE,
)
import external_postprocess.irregular_gate_e_authorization as authorization_module
from external_postprocess.irregular_gate_e_authorization import (
    IrregularGateEAuthorizationError,
    issue_irregular_gate_e_authorization,
    validate_irregular_gate_e_authorization,
    verify_irregular_authorized_campaign_results,
)


ROOT = Path(__file__).resolve().parents[1]
_DELETE = object()


def _relaxed_scale_evidence() -> dict[str, object]:
    return {
        "attempted": True,
        "success": True,
        "uniform_scale": 0.999,
        "final_metrics": {
            "contact_count": 0,
            "wall_contact_count": 0,
            "sum_delta_squared": 0.0,
            "maximum_penetration": 0.0,
        },
        "independent_validation": {"valid": True},
        "uniform_scale_audit": {"valid": True},
    }


def _failed_relaxed_scale_evidence() -> dict[str, object]:
    return {
        "attempted": True,
        "success": False,
        "uniform_scale": 0.999,
        "final_metrics": {
            "contact_count": 1,
            "wall_contact_count": 0,
            "sum_delta_squared": 1.0,
            "maximum_penetration": 1.0,
        },
        "independent_validation": {"valid": False},
        "uniform_scale_audit": {"valid": True},
    }


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fake_probe() -> dict[str, object]:
    return {
        "valid": True,
        "controller": {
            "python": "3.12.3",
            "executable": "/test/controller",
            "numpy": "2.0.2",
        },
        "pybullet": {
            "worker_python": "3.11.16",
            "worker_executable": "/test/pybullet",
            "pybullet_distribution": "3.2.7",
            "pybullet_api_version": 202010061,
        },
        "sqp": {
            "worker_python": "3.12.3",
            "worker_executable": "/test/sqp",
            "numpy": "2.5.2",
            "osqp_distribution": "1.1.0",
            "osqp_module_version": "1.1.0",
        },
        "fingerprint_sha256": "a" * 64,
    }


def _fixture_repository(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    early_relaxed: bool = False,
    late_relaxed: bool = False,
) -> dict[str, Path]:
    assert not (early_relaxed and late_relaxed)
    repository = tmp_path / "repository"
    config_path = repository.joinpath(*PRODUCTION_CONFIG_RELATIVE.parts)
    config_path.parent.mkdir(parents=True)
    shutil.copyfile(
        ROOT.joinpath(*PRODUCTION_CONFIG_RELATIVE.parts), config_path
    )
    monkeypatch.setattr(
        authorization_module, "PRODUCTION_CONFIG_SHA256", _sha256(config_path)
    )
    launcher = repository.joinpath(*LAUNCHER_RELATIVE.parts)
    launcher.parent.mkdir(parents=True)
    launcher.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    geometry_report = repository.joinpath(*GEOMETRY_GATE_REPORT_RELATIVE.parts)
    _write_json(
        geometry_report,
        {
            "valid": True,
            "contract": {
                "dimension": 3,
                "polyhedron_strategy": "compact_chamfered_cube",
                "generated_face_count_range": [6, 10],
                "maximum_mean_oriented_bounding_box_ratio": 1.55,
                "maximum_particle_oriented_bounding_box_ratio": 2.0,
            },
            "generation": {
                "requested_count": 1000,
                "generated_count": 1000,
                "regular_fallback_allowed": False,
            },
            "audit": {
                "valid": True,
                "particle_count": 1000,
                "individual_contract": {
                    "valid": True,
                    "extrema": {
                        "face_count": {"minimum": 5, "maximum": 10},
                        "aspect_ratio": {"minimum": 1.0, "maximum": 1.35},
                        "shape_irregularity": {"minimum": 0.12, "maximum": 0.4},
                        "minimum_parallel_separation_degrees": {
                            "minimum": 4.0,
                            "maximum": 12.0,
                        },
                        "minimum_radial_separation_ratio": {
                            "minimum": 0.002,
                            "maximum": 0.02,
                        },
                        "oriented_bounding_box_ratio": {
                            "minimum": 1.1,
                            "maximum": 1.8,
                        },
                    },
                },
                "diversity": {
                    "valid": True,
                    "unique_fingerprint_fraction": 1.0,
                    "maximum_fingerprint_multiplicity": 1,
                    "distinct_face_count": 6,
                    "distinct_irregularity_fraction": 1.0,
                    "mean_oriented_bounding_box_ratio": 1.45,
                    "maximum_oriented_bounding_box_ratio": 1.8,
                },
            },
        },
    )
    montage = repository.joinpath(*GEOMETRY_GATE_MONTAGE_RELATIVE.parts)
    montage.parent.mkdir(parents=True, exist_ok=True)
    montage.write_bytes(b"\x89PNG\r\n\x1a\nfixture")
    config = load_config(config_path)
    cases = {case.case_id: case for case in expand_campaign(config)}
    probe = _fake_probe()

    for run_id in EXPECTED_GATE_A_RUNS:
        case_id = run_id.rsplit("_run", 1)[0]
        case = cases[case_id]
        run_root = repository.joinpath(*CANARY_ROOT_RELATIVE.parts) / run_id
        case_root = run_root / "cases" / case_id
        audit = case_root / "audit"
        final_scale = 0.999 if early_relaxed or late_relaxed else 1.0
        row = {
            "case_id": case_id,
            "status": "ok",
            "seed": str(case.seed),
            "particle_count": "10",
            "requested_aggregate_fraction": str(
                config.coarse_aggregate[case.coarse_aggregate_code]
            ),
            "realized_aggregate_fraction": str(
                config.coarse_aggregate[case.coarse_aggregate_code]
            ),
            "placement_backend": "pybullet_sqp_exact",
            "final_uniform_scale": str(final_scale),
            "contact_count": "0",
            "wall_contact_count": "0",
            "sum_delta_squared": "0.0",
            "maximum_penetration": "0.0",
            "error": "",
        }
        run_root.mkdir(parents=True)
        with (run_root / "campaign_summary.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=tuple(row))
            writer.writeheader()
            writer.writerow(row)
        validation = {
            "valid": True,
            "geometry": {
                "valid": True,
                "minimum_particle_face_count": 5,
                "maximum_particle_face_count": 10,
                "minimum_shape_irregularity": 0.2,
                "minimum_parallel_separation_degrees": 5.0,
                "minimum_radial_separation_ratio": 0.003,
                "shape_diversity": {
                    "valid": True,
                    "unique_fingerprint_fraction": 1.0,
                    "maximum_fingerprint_multiplicity": 1,
                    "distinct_face_counts": [5, 6],
                    "distinct_irregularity_count": 10,
                },
            },
        }
        relaxation = (
            _relaxed_scale_evidence()
            if early_relaxed or late_relaxed
            else None
        )
        certified_short_circuit = not early_relaxed and not late_relaxed
        sqp_worker_executed = late_relaxed
        pybullet_worker_executed = not certified_short_circuit
        zero_metrics = {
            "contact_count": 0,
            "wall_contact_count": 0,
            "sum_delta_squared": 0.0,
            "maximum_penetration": 0.0,
        }
        placement = {
            "algorithm_version": authorization_module.BACKEND_ALGORITHM_VERSION,
            "backend": "pybullet_sqp_exact",
            "particle_count": 10,
            "requested_count": 10,
            "placed_count": 10,
            "seed": case.seed,
            "box_lower": [0.0, 0.0, 0.0],
            "box_upper": [100.0, 200.0, 100.0],
            "clearance": 0.0,
            "tolerance": 1.0e-9,
            "restart_index": 0,
            "restarts_used": 0,
            "pipeline": {
                "initializer": "certified_zero_contact_global_layers_maxrect",
                "executed_solver_kernels": [
                    "sqp_exact_finish.finish_sqp_exact"
                ],
            },
            "initialization": {
                "strategy": "deterministic_global_layers_maxrect",
                "placement_seed": case.seed,
                "executed_restart_count": 0,
                "structural_attempt_count": 1,
                "sat_separated_growth": None,
                "slot_capacity_gate": {
                    "valid": True,
                    "strategy": "deterministic_global_layers_maxrect",
                    "portfolio_order": [
                        "deterministic_global_layers_maxrect",
                        "deterministic_terminal_layer_exact_continuation",
                    ],
                    "portfolio_policy": "one_global_layers_maxrect_then_one_terminal_layer_exact_continuation_after_certified_layer_exhaustion",
                    "selected_strategy": "deterministic_global_layers_maxrect",
                    "structural_attempt_count": 1,
                    "preceding_certified_layer_failure": None,
                    "dimension": 3,
                    "particle_count": 10,
                    "seed": case.seed,
                    "box_lower": [0.0, 0.0, 0.0],
                    "box_upper": [100.0, 200.0, 100.0],
                    "slot_region_lower": [0.0, 0.0, 0.0],
                    "slot_region_upper": [100.0, 200.0, 100.0],
                    "separation": 0.0,
                    "tolerance": 1.0e-9,
                    "generated_orientation_candidate_count": 24,
                    "aabb_inside_container": True,
                    "aabb_pairwise_interior_disjoint": True,
                    "deterministic_ordering_by_particle_id": True,
                    "maxrect_capacity_gate": True,
                    "layer_count": 1,
                    "layer_axis": 1,
                    "corner_policy": "lower_xz_corner_with_height_slack_first_layer_candidate",
                    "global_dimension_priority": "descending_minimum_side_then_volume",
                    "certified_pairwise_aabb_separation": 0.0,
                    "certified_wall_clearance": 0.0,
                },
                "initial_state_exactly_separated": True,
                "initial_metrics": {
                    "contact_count": 0,
                    "wall_contact_count": 0,
                    "sum_delta_squared": 0.0,
                    "maximum_penetration": 0.0,
                },
            },
            "final_uniform_scale": final_scale,
            "full_scale_solver_attempted": not early_relaxed,
            "full_scale_solver_succeeded": not early_relaxed and not late_relaxed,
            "sqp_worker_executed": sqp_worker_executed,
            "pybullet_worker_executed": pybullet_worker_executed,
            "pybullet": (
                {
                    "worker_executed": False,
                    "skipped": True,
                    "reason": "skipped_certified_zero_contact_initialization",
                }
                if certified_short_circuit
                else {"worker_executed": True, "skipped": False}
            ),
            "terminal_scale_policy": "prefer_relaxed_0.999",
            "uniform_scale_relaxation": relaxation,
            "contact_count": 0,
            "wall_contact_count": 0,
            "sum_delta_squared": 0.0,
            "maximum_penetration": 0.0,
            "independent_validation": {"valid": True},
            "sqp_exact": {
                "sqp": (
                    None
                    if early_relaxed
                    else (
                        {
                            "success": True,
                            "reason": "already_separated",
                            "iterations": 0,
                            "initial_metrics": zero_metrics,
                            "final_metrics": zero_metrics,
                            "solver_reports": [],
                        }
                        if certified_short_circuit
                        else {"solver_reports": [{"solver_version": "1.1.0"}]}
                    )
                ),
                "exact_handoff": None,
                "post_exact_sqp": None,
                "final_exact": None,
                "continuation_stages": [],
                "uniform_scale_relaxation": relaxation,
                "uniform_scale_relaxation_attempts": (
                    []
                    if certified_short_circuit
                    else (
                    [
                        {
                            "attempt_order": "before_full_scale_sqp",
                            "accepted": True,
                            "evidence": relaxation,
                        }
                    ]
                    if early_relaxed
                    else (
                        [
                            {
                                "attempt_order": "before_full_scale_sqp",
                                "accepted": False,
                                "evidence": _failed_relaxed_scale_evidence(),
                            },
                            {
                                "attempt_order": "after_full_scale_solver_exhaustion",
                                "accepted": True,
                                "evidence": relaxation,
                            },
                        ]
                        if late_relaxed
                        else [
                        {
                            "attempt_order": "before_full_scale_sqp",
                            "accepted": False,
                            "evidence": _failed_relaxed_scale_evidence(),
                        }
                        ]
                    ))
                ),
                "initial_metrics_recomputed": zero_metrics,
                "final_uniform_scale": final_scale,
                "full_scale_solver_attempted": not early_relaxed,
                "full_scale_solver_succeeded": (
                    not early_relaxed and not late_relaxed
                ),
                "sqp_worker_executed": sqp_worker_executed,
                "terminal_scale_policy": "prefer_relaxed_0.999",
            },
            "versions": {
                "osqp": [] if not sqp_worker_executed else ["1.1.0"],
                "controller_python": probe["controller"]["python"],
                "controller_executable": probe["controller"]["executable"],
                "numpy": probe["controller"]["numpy"],
                "pybullet_distribution": (
                    probe["pybullet"]["pybullet_distribution"]
                    if pybullet_worker_executed
                    else None
                ),
                "pybullet_api_version": (
                    probe["pybullet"]["pybullet_api_version"]
                    if pybullet_worker_executed
                    else None
                ),
                "sqp_worker_python": (
                    probe["sqp"]["worker_python"]
                    if sqp_worker_executed
                    else None
                ),
                "sqp_worker_executable": (
                    probe["sqp"]["worker_executable"]
                    if sqp_worker_executed
                    else None
                ),
                "sqp_numpy": probe["sqp"]["numpy"] if sqp_worker_executed else None,
            },
        }
        resolved = json.loads(json.dumps(config.to_dict()))
        resolved["case"] = {
            "case_id": case.case_id,
            "scenario_id": case.scenario_id,
            "coarse_aggregate_code": case.coarse_aggregate_code,
            "elongated_code": case.elongated_code,
            "gradation_code": case.gradation_code,
            "replicate": case.replicate,
            "seed": case.seed,
        }
        resolved["sample_report"] = {}
        _write_json(audit / "validation_report.json", validation)
        _write_json(audit / "placement_report.json", placement)
        _write_json(audit / "topology_report.json", {"valid": True})
        _write_json(audit / "roundtrip_report.json", {"valid": True})
        _write_json(audit / "resolved_config.json", resolved)
        (case_root / "Input_nodos.txt").write_text("test\n", encoding="utf-8")
        files = {
            path.relative_to(case_root).as_posix(): _sha256(path)
            for path in sorted(case_root.rglob("*"))
            if path.is_file()
        }
        _write_json(
            audit / "completion_record.json",
            {
                "case_id": case_id,
                "backend": "pybullet_sqp_exact",
                "row": row,
                "files": files,
                "directories": ["audit"],
            },
        )

    source_bundle = {
        "format_version": 1,
        "config_sha256": _sha256(config_path),
        "bundle_sha256": "b" * 64,
    }
    monkeypatch.setattr(
        authorization_module,
        "probe_production_worker_environments",
        lambda *args, **kwargs: probe,
    )
    monkeypatch.setattr(
        authorization_module,
        "production_source_bundle",
        lambda *args, **kwargs: source_bundle,
    )
    return {
        "repository": repository,
        "config": config_path,
        "authorization": repository.joinpath(*AUTHORIZATION_RELATIVE.parts),
        "campaign": repository.joinpath(*OFFICIAL_CAMPAIGN_RELATIVE.parts),
    }


def _complete_summary_row(config, case) -> dict[str, str]:
    fraction = str(config.coarse_aggregate[case.coarse_aggregate_code])
    return {
        "case_id": case.case_id,
        "status": "ok",
        "seed": str(case.seed),
        "particle_count": "10",
        "requested_aggregate_fraction": fraction,
        "realized_aggregate_fraction": fraction,
        "gradation_error": "0.0",
        "requested_elongated_fraction": "0.0",
        "realized_elongated_fraction": "0.0",
        "node_count": "1",
        "element_count": "1",
        "placement_backend": "pybullet_sqp_exact",
        "final_uniform_scale": "1.0",
        "contact_count": "0",
        "wall_contact_count": "0",
        "sum_delta_squared": "0.0",
        "maximum_penetration": "0.0",
        "error": "",
    }


def _write_official_campaign(paths: dict[str, Path]) -> tuple[dict[str, object], object]:
    repository = paths["repository"]
    config = load_config(paths["config"])
    issued = issue_irregular_gate_e_authorization(repository_root=repository)
    authorization = validate_irregular_gate_e_authorization(
        repository_root=repository,
        production_config=paths["config"],
        campaign_outdir=paths["campaign"],
        authorization_path=paths["authorization"],
        backend="pybullet_sqp_exact",
    )
    assert issued["authorization_payload_sha256"] == authorization[
        "authorization_payload_sha256"
    ]
    authorization["mode"] = "authorized_campaign"

    first_run = EXPECTED_GATE_A_RUNS[0]
    first_case_id = first_run.rsplit("_run", 1)[0]
    template_audit = (
        repository.joinpath(*CANARY_ROOT_RELATIVE.parts)
        / first_run
        / "cases"
        / first_case_id
        / "audit"
    )
    templates = {
        name: json.loads((template_audit / name).read_text(encoding="utf-8"))
        for name in (
            "validation_report.json",
            "placement_report.json",
            "topology_report.json",
            "roundtrip_report.json",
        )
    }
    campaign = paths["campaign"]
    campaign.mkdir(parents=True)
    (campaign / ".gate_e_campaign.lock").write_text("", encoding="utf-8")
    cases = tuple(expand_campaign(config))
    rows: list[dict[str, str]] = []
    for case in cases:
        row = _complete_summary_row(config, case)
        rows.append(row)
        case_root = campaign / "cases" / case.case_id
        audit = case_root / "audit"
        for name, payload in templates.items():
            _write_json(audit / name, payload)
        resolved = json.loads(json.dumps(config.to_dict()))
        resolved["case"] = case.to_dict()
        resolved["sample_report"] = {}
        _write_json(audit / "resolved_config.json", resolved)
        (case_root / "Input_nodos.txt").write_text("test\n", encoding="utf-8")
        files = {
            path.relative_to(case_root).as_posix(): _sha256(path)
            for path in sorted(case_root.rglob("*"))
            if path.is_file()
        }
        _write_json(
            audit / "completion_record.json",
            {
                "case_id": case.case_id,
                "backend": "pybullet_sqp_exact",
                "row": row,
                "files": files,
                "directories": ["audit"],
            },
        )
    with (campaign / "campaign_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=authorization_module.SUMMARY_FIELDS,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    manifest = campaign_manifest(config)
    manifest.update(
        {
            "format_version": 1,
            "generator": "external_postprocess",
            "selected_case_count": 72,
            "selected_case_ids": [case.case_id for case in cases],
            "successful_case_count": 72,
            "failed_case_count": 0,
            "resolved_config": config.to_dict(),
            "gate_e_execution": {
                "mode": "authorized_campaign",
                "campaign_execution_allowed": True,
                "authorization_file_sha256": authorization[
                    "authorization_file_sha256"
                ],
                "protected_case_ids": [],
                "provenance": "irregular_gate_a_authorized_production",
            },
        }
    )
    _write_json(campaign / "campaign_manifest.json", manifest)
    return authorization, config


def _refresh_case_completion_hash(case_root: Path, relative: str) -> None:
    completion_path = case_root / "audit/completion_record.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    completion["files"][relative] = _sha256(case_root / relative)
    _write_json(completion_path, completion)


def _mutate_first_placement(
    paths: dict[str, Path], path: tuple[str, ...], value: object
) -> None:
    run_id = EXPECTED_GATE_A_RUNS[0]
    case_id = run_id.rsplit("_run", 1)[0]
    audit = (
        paths["repository"].joinpath(*CANARY_ROOT_RELATIVE.parts)
        / run_id
        / "cases"
        / case_id
        / "audit"
    )
    placement_path = audit / "placement_report.json"
    placement = json.loads(placement_path.read_text(encoding="utf-8"))
    target = placement
    for key in path[:-1]:
        target = target[key]
    if value is _DELETE:
        target.pop(path[-1], None)
    else:
        target[path[-1]] = value
    if path[:2] == ("sqp_exact", "uniform_scale_relaxation"):
        placement["uniform_scale_relaxation"] = placement["sqp_exact"].get(
            "uniform_scale_relaxation"
        )
    _write_json(placement_path, placement)
    completion_path = audit / "completion_record.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    completion["files"]["audit/placement_report.json"] = _sha256(placement_path)
    _write_json(completion_path, completion)


def test_irregular_authorization_rejects_the_legacy_guillotine_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _fixture_repository(tmp_path, monkeypatch)
    _mutate_first_placement(
        paths,
        ("initialization", "strategy"),
        "deterministic_concentrated_guillotine",
    )
    _mutate_first_placement(
        paths,
        ("pipeline", "initializer"),
        "certified_zero_contact_concentrated_guillotine",
    )
    _mutate_first_placement(
        paths,
        ("initialization", "slot_capacity_gate", "strategy"),
        "deterministic_concentrated_guillotine",
    )
    for name, value in (
        ("guillotine_capacity_gate", True),
        ("minimum_useful_free_span", 5.0),
        (
            "split_policy",
            "minimum_dead_volume_then_maximum_volume_concentration",
        ),
        (
            "global_layers_maxrect_attempt",
            {
                "valid": False,
                "reason": "global_layers_maxrect_exhausted",
            },
        ),
        ("choice_namespace", "irregular_slot_choice"),
        ("guillotine_attempt_count", 1),
        ("restarts_used", 0),
        (
            "concentrated_guillotine_attempts",
            [
                {
                    "valid": True,
                    "choice_namespace": "irregular_slot_choice",
                    "restart_index": 0,
                    "placed_count": 10,
                }
            ],
        ),
    ):
        _mutate_first_placement(
            paths,
            ("initialization", "slot_capacity_gate", name),
            value,
        )

    with pytest.raises(
        IrregularGateEAuthorizationError,
        match="certified separated initialization",
    ):
        issue_irregular_gate_e_authorization(repository_root=paths["repository"])


def test_irregular_authorization_is_atomic_profile_specific_and_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _fixture_repository(tmp_path, monkeypatch)

    issued = issue_irregular_gate_e_authorization(
        repository_root=paths["repository"]
    )

    assert issued["campaign_execution_allowed"] is True
    assert issued["authorization_kind"] == "irregular_production_campaign"
    assert issued["protected_case_ids"] == []
    assert issued["evidence"]["gate_a_canaries"]["passed_runs"] == len(
        EXPECTED_GATE_A_RUNS
    )
    assert paths["authorization"].is_file()
    before = paths["authorization"].read_bytes()
    validated = validate_irregular_gate_e_authorization(
        repository_root=paths["repository"],
        production_config=paths["config"],
        campaign_outdir=paths["campaign"],
        authorization_path=paths["authorization"],
        backend="pybullet_sqp_exact",
    )
    assert validated["authorization_profile"] == "irregular"
    assert paths["authorization"].read_bytes() == before
    assert not tuple(paths["authorization"].parent.glob(".*.tmp"))

    with pytest.raises(
        IrregularGateEAuthorizationError,
        match="destination must be fresh",
    ):
        issue_irregular_gate_e_authorization(
            repository_root=paths["repository"]
        )
    assert paths["authorization"].read_bytes() == before


def test_irregular_authorization_rejects_changed_canary_after_issue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _fixture_repository(tmp_path, monkeypatch)
    issue_irregular_gate_e_authorization(repository_root=paths["repository"])
    validation = (
        paths["repository"].joinpath(*CANARY_ROOT_RELATIVE.parts)
        / EXPECTED_GATE_A_RUNS[0]
        / "cases"
        / EXPECTED_GATE_A_RUNS[0].rsplit("_run", 1)[0]
        / "audit/validation_report.json"
    )
    payload = json.loads(validation.read_text(encoding="utf-8"))
    payload["geometry"]["minimum_shape_irregularity"] = 0.01
    _write_json(validation, payload)

    with pytest.raises(
        IrregularGateEAuthorizationError,
        match="completion artifact changed|irregularity",
    ):
        validate_irregular_gate_e_authorization(
            repository_root=paths["repository"],
            production_config=paths["config"],
            campaign_outdir=paths["campaign"],
            authorization_path=paths["authorization"],
            backend="pybullet_sqp_exact",
        )


def test_irregular_authorization_rejects_changed_geometry_gate_after_issue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _fixture_repository(tmp_path, monkeypatch)
    issue_irregular_gate_e_authorization(repository_root=paths["repository"])
    report_path = paths["repository"].joinpath(*GEOMETRY_GATE_REPORT_RELATIVE.parts)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["audit"]["diversity"]["unique_fingerprint_fraction"] = 0.5
    _write_json(report_path, report)

    with pytest.raises(
        IrregularGateEAuthorizationError,
        match="geometry gate|geometry-gate",
    ):
        validate_irregular_gate_e_authorization(
            repository_root=paths["repository"],
            production_config=paths["config"],
            campaign_outdir=paths["campaign"],
            authorization_path=paths["authorization"],
            backend="pybullet_sqp_exact",
        )


def test_irregular_authorization_rejects_uninventoried_canary_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _fixture_repository(tmp_path, monkeypatch)
    run_id = EXPECTED_GATE_A_RUNS[0]
    case_id = run_id.rsplit("_run", 1)[0]
    extra = (
        paths["repository"].joinpath(*CANARY_ROOT_RELATIVE.parts)
        / run_id
        / "cases"
        / case_id
        / "audit"
        / "uninventoried.json"
    )
    extra.write_text("{}\n", encoding="utf-8")

    with pytest.raises(
        IrregularGateEAuthorizationError,
        match="exact case tree",
    ):
        issue_irregular_gate_e_authorization(repository_root=paths["repository"])


@pytest.mark.parametrize(
    "field,value",
    (
        ("contact_count", "1"),
        ("final_uniform_scale", "0.5"),
        ("sum_delta_squared", "nan"),
    ),
)
def test_irregular_authorization_rejects_terminal_metric_or_scale(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: str,
) -> None:
    paths = _fixture_repository(tmp_path, monkeypatch)
    summary = (
        paths["repository"].joinpath(*CANARY_ROOT_RELATIVE.parts)
        / EXPECTED_GATE_A_RUNS[0]
        / "campaign_summary.csv"
    )
    with summary.open("r", encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    row[field] = value
    with summary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(row))
        writer.writeheader()
        writer.writerow(row)

    with pytest.raises(IrregularGateEAuthorizationError):
        issue_irregular_gate_e_authorization(repository_root=paths["repository"])


def test_irregular_authorization_rejects_relaxing_a_certified_full_scale_state_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _fixture_repository(tmp_path, monkeypatch, early_relaxed=True)

    with pytest.raises(
        IrregularGateEAuthorizationError,
        match="unnecessarily|full-scale",
    ):
        issue_irregular_gate_e_authorization(repository_root=paths["repository"])


def test_irregular_authorization_rejects_relaxing_a_certified_full_scale_state_late(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _fixture_repository(tmp_path, monkeypatch, late_relaxed=True)

    with pytest.raises(
        IrregularGateEAuthorizationError,
        match="unnecessarily|full-scale",
    ):
        issue_irregular_gate_e_authorization(repository_root=paths["repository"])


@pytest.mark.parametrize(
    "attempts",
    (
        _DELETE,
        [],
        [
            {
                "attempt_order": "before_full_scale_sqp",
                "accepted": True,
                "evidence": _relaxed_scale_evidence(),
            }
        ],
    ),
)
def test_irregular_authorization_rejects_incomplete_full_scale_attempt_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attempts: object,
) -> None:
    paths = _fixture_repository(tmp_path, monkeypatch, late_relaxed=True)
    _mutate_first_placement(
        paths,
        ("sqp_exact", "uniform_scale_relaxation_attempts"),
        attempts,
    )

    with pytest.raises(IrregularGateEAuthorizationError):
        issue_irregular_gate_e_authorization(
            repository_root=paths["repository"]
        )


@pytest.mark.parametrize(
    ("path", "value"),
    (
        pytest.param(("algorithm_version",), _DELETE, id="algorithm-version-missing"),
        pytest.param(
            ("algorithm_version",),
            "pybullet_sqp_exact/1",
            id="algorithm-version-old",
        ),
        pytest.param(
            ("initialization", "strategy"),
            "oriented_aabb_guillotine",
            id="initializer-strategy-legacy-guillotine",
        ),
        pytest.param(
            ("initialization", "strategy"),
            "sat_separated_growth",
            id="initializer-strategy-legacy-sat-growth",
        ),
        pytest.param(
            ("pipeline", "initializer"),
            "certified_zero_contact_slots_or_sat_growth",
            id="initializer-pipeline-legacy",
        ),
        pytest.param(
            ("initialization", "slot_capacity_gate"),
            _DELETE,
            id="slot-capacity-gate-missing",
        ),
        pytest.param(
            ("initialization", "slot_capacity_gate", "valid"),
            False,
            id="slot-capacity-gate-invalid",
        ),
        pytest.param(
            ("initialization", "slot_capacity_gate", "particle_count"),
            11,
            id="slot-capacity-gate-count-changed",
        ),
        pytest.param(
            (
                "initialization",
                "slot_capacity_gate",
                "certified_wall_clearance",
            ),
            0.1,
            id="slot-capacity-gate-clearance-changed",
        ),
        pytest.param(
            ("initialization", "sat_separated_growth"),
            {"success": True},
            id="sat-growth-fallback-forged",
        ),
        pytest.param(
            ("full_scale_solver_attempted",),
            _DELETE,
            id="top-level-attempt-flag-missing",
        ),
        pytest.param(
            ("full_scale_solver_attempted",),
            True,
            id="top-level-attempt-flag-forged",
        ),
        pytest.param(
            ("sqp_exact", "full_scale_solver_attempted"),
            _DELETE,
            id="attempt-flag-missing",
        ),
        pytest.param(
            ("sqp_exact", "full_scale_solver_attempted"),
            True,
            id="attempt-flag-forged",
        ),
        pytest.param(
            ("sqp_worker_executed",),
            True,
            id="top-level-worker-executed-forged",
        ),
        pytest.param(
            ("sqp_exact", "sqp_worker_executed"),
            True,
            id="worker-executed-forged",
        ),
        pytest.param(
            ("terminal_scale_policy",),
            _DELETE,
            id="top-level-policy-missing",
        ),
        pytest.param(
            ("terminal_scale_policy",),
            "full_scale_first",
            id="top-level-policy-wrong",
        ),
        pytest.param(
            ("sqp_exact", "terminal_scale_policy"),
            _DELETE,
            id="policy-missing",
        ),
        pytest.param(
            ("sqp_exact", "terminal_scale_policy"),
            "full_scale_first",
            id="policy-wrong",
        ),
        pytest.param(("sqp_exact", "sqp"), _DELETE, id="sqp-report-missing"),
        pytest.param(("sqp_exact", "sqp"), {}, id="sqp-report-forged"),
        pytest.param(
            ("sqp_exact", "final_uniform_scale"), 1.0, id="finish-scale-wrong"
        ),
        pytest.param(
            ("sqp_exact", "uniform_scale_relaxation"),
            _DELETE,
            id="relaxation-missing",
        ),
        pytest.param(
            ("sqp_exact", "uniform_scale_relaxation", "success"),
            False,
            id="relaxation-failed",
        ),
        pytest.param(
            ("sqp_exact", "uniform_scale_relaxation", "attempted"),
            _DELETE,
            id="relaxation-attempted-missing",
        ),
        pytest.param(
            ("sqp_exact", "uniform_scale_relaxation", "attempted"),
            False,
            id="relaxation-attempted-false",
        ),
        pytest.param(
            ("sqp_exact", "uniform_scale_relaxation", "uniform_scale"),
            1.0,
            id="relaxation-scale-wrong",
        ),
        pytest.param(
            (
                "sqp_exact",
                "uniform_scale_relaxation",
                "independent_validation",
            ),
            _DELETE,
            id="relaxation-sat-missing",
        ),
        pytest.param(
            (
                "sqp_exact",
                "uniform_scale_relaxation",
                "independent_validation",
                "valid",
            ),
            False,
            id="relaxation-sat-failed",
        ),
        pytest.param(
            (
                "sqp_exact",
                "uniform_scale_relaxation",
                "uniform_scale_audit",
            ),
            _DELETE,
            id="scale-audit-missing",
        ),
        pytest.param(
            (
                "sqp_exact",
                "uniform_scale_relaxation",
                "uniform_scale_audit",
                "valid",
            ),
            False,
            id="scale-audit-failed",
        ),
        pytest.param(
            (
                "sqp_exact",
                "uniform_scale_relaxation",
                "final_metrics",
                "contact_count",
            ),
            _DELETE,
            id="contact-count-missing",
        ),
        pytest.param(
            (
                "sqp_exact",
                "uniform_scale_relaxation",
                "final_metrics",
                "contact_count",
            ),
            1,
            id="contact-count-nonzero",
        ),
        pytest.param(
            (
                "sqp_exact",
                "uniform_scale_relaxation",
                "final_metrics",
                "wall_contact_count",
            ),
            _DELETE,
            id="wall-contact-count-missing",
        ),
        pytest.param(
            (
                "sqp_exact",
                "uniform_scale_relaxation",
                "final_metrics",
                "wall_contact_count",
            ),
            1,
            id="wall-contact-count-nonzero",
        ),
        pytest.param(
            (
                "sqp_exact",
                "uniform_scale_relaxation",
                "final_metrics",
                "sum_delta_squared",
            ),
            _DELETE,
            id="sum-delta-squared-missing",
        ),
        pytest.param(
            (
                "sqp_exact",
                "uniform_scale_relaxation",
                "final_metrics",
                "sum_delta_squared",
            ),
            1.0,
            id="sum-delta-squared-nonzero",
        ),
        pytest.param(
            (
                "sqp_exact",
                "uniform_scale_relaxation",
                "final_metrics",
                "maximum_penetration",
            ),
            _DELETE,
            id="maximum-penetration-missing",
        ),
        pytest.param(
            (
                "sqp_exact",
                "uniform_scale_relaxation",
                "final_metrics",
                "maximum_penetration",
            ),
            1.0,
            id="maximum-penetration-nonzero",
        ),
        pytest.param(
            ("sqp_exact", "uniform_scale_relaxation_attempts"),
            _DELETE,
            id="relaxation-attempts-missing",
        ),
        pytest.param(
            ("sqp_exact", "uniform_scale_relaxation_attempts"),
            [],
            id="relaxation-attempts-empty",
        ),
        pytest.param(
            ("sqp_exact", "uniform_scale_relaxation_attempts"),
            [
                {
                    "attempt_order": "after_full_scale_solver_exhaustion",
                    "accepted": True,
                    "evidence": _relaxed_scale_evidence(),
                }
            ],
            id="relaxation-attempt-order-wrong",
        ),
        pytest.param(
            ("sqp_exact", "uniform_scale_relaxation_attempts"),
            [
                {
                    "attempt_order": "before_full_scale_sqp",
                    "accepted": False,
                    "evidence": _relaxed_scale_evidence(),
                }
            ],
            id="relaxation-attempt-rejected",
        ),
        pytest.param(
            ("sqp_exact", "uniform_scale_relaxation_attempts"),
            [
                {
                    "attempt_order": "before_full_scale_sqp",
                    "accepted": True,
                    "evidence": None,
                }
            ],
            id="relaxation-attempt-evidence-missing",
        ),
        pytest.param(
            ("independent_validation",), _DELETE, id="terminal-sat-missing"
        ),
        pytest.param(
            ("independent_validation", "valid"),
            False,
            id="terminal-sat-failed",
        ),
        pytest.param(
            ("versions", "sqp_worker_python"),
            _DELETE,
            id="sqp-python-version-missing",
        ),
        pytest.param(
            ("versions", "sqp_worker_python"),
            "3.12.3",
            id="sqp-python-version-forged",
        ),
        pytest.param(
            ("versions", "sqp_worker_executable"),
            _DELETE,
            id="sqp-executable-version-missing",
        ),
        pytest.param(
            ("versions", "sqp_worker_executable"),
            "/test/sqp",
            id="sqp-executable-forged",
        ),
        pytest.param(
            ("versions", "sqp_numpy"), _DELETE, id="sqp-numpy-version-missing"
        ),
        pytest.param(
            ("versions", "sqp_numpy"), "2.5.2", id="sqp-numpy-forged"
        ),
        pytest.param(
            ("versions", "osqp"), ["1.1.0"], id="osqp-version-forged"
        ),
    ),
)
def test_irregular_authorization_rejects_invalid_early_relaxed_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: tuple[str, ...],
    value: object,
) -> None:
    paths = _fixture_repository(tmp_path, monkeypatch, early_relaxed=True)
    _mutate_first_placement(paths, path, value)

    with pytest.raises(IrregularGateEAuthorizationError):
        issue_irregular_gate_e_authorization(repository_root=paths["repository"])


def test_final_verifier_requires_exact_manifest_and_managed_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _fixture_repository(tmp_path, monkeypatch)
    authorization, _config = _write_official_campaign(paths)

    verified = verify_irregular_authorized_campaign_results(
        authorization=authorization,
        repository_root=paths["repository"],
        campaign_outdir=paths["campaign"],
    )
    assert verified["valid"] is True
    assert len(verified["campaign_manifest_sha256"]) == 64

    manifest_path = paths["campaign"] / "campaign_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["gate_e_execution"]["provenance"] = "isolated_pybullet_sqp_exact_canary"
    _write_json(manifest_path, manifest)
    with pytest.raises(IrregularGateEAuthorizationError, match="provenance"):
        verify_irregular_authorized_campaign_results(
            authorization=authorization,
            repository_root=paths["repository"],
            campaign_outdir=paths["campaign"],
        )

    manifest["gate_e_execution"]["provenance"] = (
        "irregular_gate_a_authorized_production"
    )
    _write_json(manifest_path, manifest)
    unmanaged = paths["campaign"] / "unmanaged.txt"
    unmanaged.write_text("no\n", encoding="utf-8")
    with pytest.raises(IrregularGateEAuthorizationError, match="unmanaged entries"):
        verify_irregular_authorized_campaign_results(
            authorization=authorization,
            repository_root=paths["repository"],
            campaign_outdir=paths["campaign"],
        )


def test_final_verifier_reaudits_gate_evidence_and_worker_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _fixture_repository(tmp_path, monkeypatch)
    authorization, config = _write_official_campaign(paths)
    first_case = next(iter(expand_campaign(config)))
    case_root = paths["campaign"] / "cases" / first_case.case_id
    placement_path = case_root / "audit/placement_report.json"
    placement = json.loads(placement_path.read_text(encoding="utf-8"))
    placement["versions"]["controller_executable"] = "/forged/controller"
    _write_json(placement_path, placement)
    _refresh_case_completion_hash(case_root, "audit/placement_report.json")

    with pytest.raises(IrregularGateEAuthorizationError, match="worker environment"):
        verify_irregular_authorized_campaign_results(
            authorization=authorization,
            repository_root=paths["repository"],
            campaign_outdir=paths["campaign"],
        )

    placement["versions"]["controller_executable"] = _fake_probe()["controller"][
        "executable"
    ]
    _write_json(placement_path, placement)
    _refresh_case_completion_hash(case_root, "audit/placement_report.json")
    authorization_path = paths["authorization"]
    authorization_bytes = authorization_path.read_bytes()
    persisted_authorization = json.loads(authorization_bytes)
    persisted_authorization["timestamp"] = "forged"
    _write_json(authorization_path, persisted_authorization)

    with pytest.raises(
        IrregularGateEAuthorizationError,
        match="authorization file changed during campaign",
    ):
        verify_irregular_authorized_campaign_results(
            authorization=authorization,
            repository_root=paths["repository"],
            campaign_outdir=paths["campaign"],
        )

    authorization_path.write_bytes(authorization_bytes)
    geometry_path = paths["repository"].joinpath(
        *GEOMETRY_GATE_REPORT_RELATIVE.parts
    )
    geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
    geometry["post_authorization_tamper"] = True
    _write_json(geometry_path, geometry)

    with pytest.raises(
        IrregularGateEAuthorizationError,
        match="geometry-gate evidence changed during campaign",
    ):
        verify_irregular_authorized_campaign_results(
            authorization=authorization,
            repository_root=paths["repository"],
            campaign_outdir=paths["campaign"],
        )


def test_progressive_launcher_rejects_an_existing_authorization(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    launcher = repository / "scripts/run_irregular_progressive_gates_3d.sh"
    launcher.parent.mkdir(parents=True)
    shutil.copy2(ROOT / "scripts/run_irregular_progressive_gates_3d.sh", launcher)
    authorization = repository.joinpath(*AUTHORIZATION_RELATIVE.parts)
    authorization.parent.mkdir(parents=True)
    authorization.write_text("{}\n", encoding="utf-8")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    hostname = fake_bin / "hostname"
    hostname.write_text(
        "#!/bin/sh\n"
        "if [ \"$1\" = \"-I\" ]; then\n"
        "  echo 100.94.81.39\n"
        "  exit 0\n"
        "fi\n"
        "exit 1\n",
        encoding="utf-8",
    )
    hostname.chmod(0o755)

    completed = subprocess.run(
        [str(launcher)],
        text=True,
        capture_output=True,
        check=False,
        env={
            **os.environ,
            "PATH": f"{fake_bin}:{os.environ['PATH']}",
            "CAMPAIGN_PYTHON": sys.executable,
            "IRREGULAR_REMOTE_EXECUTION": "1",
        },
    )

    assert completed.returncode == 2
    assert "autorización 3D ya existe y es inmutable" in completed.stderr
    assert not repository.joinpath(*CANARY_ROOT_RELATIVE.parts).exists()


def test_irregular_launcher_fails_before_creating_state_without_authorization(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    launcher = repository.joinpath(*LAUNCHER_RELATIVE.parts)
    launcher.parent.mkdir(parents=True)
    shutil.copy2(ROOT.joinpath(*LAUNCHER_RELATIVE.parts), launcher)
    completed = subprocess.run(
        [str(launcher), "start"],
        text=True,
        capture_output=True,
        check=False,
        env={**os.environ, "CAMPAIGN_PYTHON": sys.executable},
    )

    assert completed.returncode == 2
    assert "Puerta E irregular cerrada" in completed.stderr
    assert not (repository / ".campaign_runtime_irregular_3d").exists()
    assert not repository.joinpath(*OFFICIAL_CAMPAIGN_RELATIVE.parts).exists()


def _copy_irregular_server_launcher(project: Path) -> Path:
    launcher = project.joinpath(*LAUNCHER_RELATIVE.parts)
    launcher.parent.mkdir(parents=True)
    shutil.copy2(ROOT.joinpath(*LAUNCHER_RELATIVE.parts), launcher)
    authorization = project.joinpath(*AUTHORIZATION_RELATIVE.parts)
    authorization.parent.mkdir(parents=True)
    authorization.write_text("{}\n", encoding="utf-8")
    return launcher


def _host_lock_test_tools(tmp_path: Path) -> tuple[Path, Path]:
    fake_bin = tmp_path / "host-lock-bin"
    fake_bin.mkdir()
    hostname = fake_bin / "hostname"
    hostname.write_text(
        "#!/bin/sh\n"
        "if [ \"${1:-}\" = \"-I\" ]; then\n"
        "  echo 100.94.81.39\n"
        "  exit 0\n"
        "fi\n"
        "exit 1\n",
        encoding="utf-8",
    )
    hostname.chmod(0o755)
    flock = fake_bin / "flock"
    flock.write_text(
        f"#!{sys.executable}\n"
        "import fcntl\n"
        "import sys\n"
        "fd = int(sys.argv[-1])\n"
        "try:\n"
        "    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "except BlockingIOError:\n"
        "    raise SystemExit(1)\n",
        encoding="utf-8",
    )
    flock.chmod(0o755)
    controller = tmp_path / "host-lock-controller"
    controller.write_text(
        "#!/bin/sh\n"
        "if [ \"${1:-}\" = \"-\" ]; then\n"
        "  exit 0\n"
        "fi\n"
        ": >\"$HOST_LOCK_TEST_READY\"\n"
        "while [ ! -e \"$HOST_LOCK_TEST_RELEASE\" ]; do\n"
        "  sleep 0.02\n"
        "done\n",
        encoding="utf-8",
    )
    controller.chmod(0o755)
    return fake_bin, controller


def test_irregular_launcher_rejects_an_unsafe_xdg_runtime_before_authorization(
    tmp_path: Path,
) -> None:
    launcher = _copy_irregular_server_launcher(tmp_path / "snapshot")
    runtime = (tmp_path / "unsafe-xdg-runtime").resolve()
    runtime.mkdir(mode=0o700)
    runtime.chmod(0o755)

    completed = subprocess.run(
        [str(launcher), "run"],
        text=True,
        capture_output=True,
        check=False,
        env={
            **os.environ,
            "CAMPAIGN_PYTHON": sys.executable,
            "XDG_RUNTIME_DIR": str(runtime),
        },
    )

    assert completed.returncode == 2
    assert "XDG_RUNTIME_DIR debe tener modo 0700" in completed.stderr
    assert not launcher.parents[1].joinpath(*OFFICIAL_CAMPAIGN_RELATIVE.parts).exists()


def test_irregular_launcher_rejects_a_symbolic_xdg_runtime(
    tmp_path: Path,
) -> None:
    launcher = _copy_irregular_server_launcher(tmp_path / "snapshot")
    runtime = (tmp_path / "real-xdg-runtime").resolve()
    runtime.mkdir(mode=0o700)
    symbolic_runtime = tmp_path / "symbolic-xdg-runtime"
    symbolic_runtime.symlink_to(runtime, target_is_directory=True)

    completed = subprocess.run(
        [str(launcher), "run"],
        text=True,
        capture_output=True,
        check=False,
        env={
            **os.environ,
            "CAMPAIGN_PYTHON": sys.executable,
            "XDG_RUNTIME_DIR": str(symbolic_runtime),
        },
    )

    assert completed.returncode == 2
    assert "XDG_RUNTIME_DIR no puede ser un enlace simbólico" in completed.stderr


def test_irregular_launcher_holds_one_global_lock_across_snapshots_and_exec(
    tmp_path: Path,
) -> None:
    first_launcher = _copy_irregular_server_launcher(tmp_path / "snapshot-a")
    second_launcher = _copy_irregular_server_launcher(tmp_path / "snapshot-b")
    fake_bin, controller = _host_lock_test_tools(tmp_path)
    xdg_runtime = (tmp_path / "xdg-runtime").resolve()
    xdg_runtime.mkdir(mode=0o700)
    ready = tmp_path / "first-ready"
    release = tmp_path / "release-first"
    environment = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "CAMPAIGN_PYTHON": str(controller),
        "HOST_LOCK_TEST_READY": str(ready),
        "HOST_LOCK_TEST_RELEASE": str(release),
        "XDG_RUNTIME_DIR": str(xdg_runtime),
    }
    first = subprocess.Popen(
        [str(first_launcher), "run"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=environment,
    )
    try:
        deadline = time.monotonic() + 5.0
        while not ready.exists() and first.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        if not ready.exists():
            stdout, stderr = first.communicate(timeout=1.0)
            pytest.fail(
                "the first snapshot did not reach its exec'ed campaign process: "
                f"stdout={stdout!r}, stderr={stderr!r}"
            )

        blocked = subprocess.run(
            [str(second_launcher), "run"],
            text=True,
            capture_output=True,
            check=False,
            timeout=5.0,
            env={
                **environment,
                "HOST_LOCK_TEST_READY": str(tmp_path / "second-ready"),
            },
        )

        assert blocked.returncode == 2
        assert "ya existe otra campaña 3D activa en este host" in blocked.stderr
        assert not second_launcher.parents[1].joinpath(
            *OFFICIAL_CAMPAIGN_RELATIVE.parts
        ).exists()
        lock_file = xdg_runtime / "delaunay_mesher_irregular_3d_campaign.lock"
        assert lock_file.is_file()
        assert lock_file.stat().st_mode & 0o777 == 0o600
    finally:
        release.touch()
        try:
            stdout, stderr = first.communicate(timeout=5.0)
        except subprocess.TimeoutExpired:
            first.terminate()
            stdout, stderr = first.communicate(timeout=5.0)
    assert first.returncode == 0, (stdout, stderr)

    released = subprocess.run(
        [str(second_launcher), "run"],
        text=True,
        capture_output=True,
        check=False,
        timeout=5.0,
        env={
            **environment,
            "HOST_LOCK_TEST_READY": str(tmp_path / "released-ready"),
        },
    )
    assert released.returncode == 0, released.stderr
