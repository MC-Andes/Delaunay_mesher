from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import external_postprocess.cli as cli_module
import external_postprocess.packing as packing_module
from external_postprocess.campaign import expand_campaign
from external_postprocess.config import CampaignConfig, ConfigError, load_config
from external_postprocess.validation import ValidationError


ROOT = Path(__file__).resolve().parents[1]


def _production_mapping(*, dimension: int = 3) -> dict[str, object]:
    config = CampaignConfig.default(
        dimension=dimension,
        Lz=100.0 if dimension == 3 else None,
    ).to_dict()
    config["placement"].update(
        {
            "backend": "pybullet_sqp_exact",
            "pybullet_sqp_exact": {
                "blue_noise": {},
                "pybullet": {},
                "sqp": {},
                "workers": {
                    "pybullet_python": "/opt/packing/pybullet/bin/python",
                    "sqp_python": "/opt/packing/sqp/bin/python",
                },
            },
        }
    )
    return config


def _valid_terminal_report() -> dict[str, object]:
    report: dict[str, object] = {
        "backend": "pybullet_sqp_exact",
        "algorithm_version": "pybullet_sqp_exact/7",
        "success": True,
        "particle_count": 1,
        "requested_count": 1,
        "placed_count": 1,
        "seed": 77,
        "box_lower": [0.0, 0.0, 0.0],
        "box_upper": [20.0, 20.0, 20.0],
        "clearance": 0.0,
        "tolerance": 1.0e-9,
        "restart_index": 0,
        "restarts_used": 0,
        "pipeline": {
            "initializer": "certified_zero_contact_global_layers_maxrect",
        },
        "initialization": {
            "strategy": "deterministic_global_layers_maxrect",
            "placement_seed": 77,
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
                "particle_count": 1,
                "seed": 77,
                "box_lower": [0.0, 0.0, 0.0],
                "box_upper": [20.0, 20.0, 20.0],
                "slot_region_lower": [0.0, 0.0, 0.0],
                "slot_region_upper": [20.0, 20.0, 20.0],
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
        "final_uniform_scale": 0.999,
        "terminal_scale_policy": "prefer_relaxed_0.999",
        "full_scale_solver_attempted": False,
        "full_scale_solver_succeeded": False,
        "sqp_worker_executed": False,
        "pybullet_worker_executed": False,
        "pybullet": {
            "worker_executed": False,
            "skipped": True,
            "reason": "skipped_certified_zero_contact_initialization",
        },
        "contact_count": 0,
        "wall_contact_count": 0,
        "sum_delta_squared": 0.0,
        "maximum_penetration": 0.0,
        "independent_validation": {"valid": True},
        "identity_and_shape": {"valid": True, "uniform_scale": 0.999},
        "uniform_scale_relaxation": {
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
        },
        "sqp_exact": {
            "terminal_scale_policy": "prefer_relaxed_0.999",
            "full_scale_solver_attempted": False,
            "full_scale_solver_succeeded": False,
            "sqp_worker_executed": False,
            "final_uniform_scale": 0.999,
            "sqp": None,
            "exact_handoff": None,
            "post_exact_sqp": None,
            "final_exact": None,
            "continuation_stages": [],
            "uniform_scale_relaxation": None,
            "uniform_scale_relaxation_attempts": [],
        },
        "versions": {
            "osqp": [],
            "sqp_worker_python": None,
            "sqp_worker_executable": None,
            "sqp_numpy": None,
            "pybullet_distribution": None,
            "pybullet_api_version": None,
        },
    }
    report["sqp_exact"]["uniform_scale_relaxation"] = report[
        "uniform_scale_relaxation"
    ]
    report["sqp_exact"]["uniform_scale_relaxation_attempts"] = [
        {
            "attempt_order": "before_full_scale_sqp",
            "accepted": True,
            "evidence": report["uniform_scale_relaxation"],
        }
    ]
    return report


def test_production_settings_are_resolved_deeply_immutable_and_json_roundtrippable():
    config = CampaignConfig.from_mapping(_production_mapping())
    settings = config.placement["pybullet_sqp_exact"]

    assert set(settings) == {
        "blue_noise",
        "pybullet",
        "sqp",
        "terminal_scale_policy",
        "workers",
    }
    assert settings["terminal_scale_policy"] == "full_scale_first"
    assert settings["sqp"]["handoff_contact_count"] == 16
    assert settings["workers"] == {
        "pybullet_python": "/opt/packing/pybullet/bin/python",
        "sqp_python": "/opt/packing/sqp/bin/python",
    }
    with pytest.raises(TypeError):
        settings["sqp"]["max_iterations"] = 1
    with pytest.raises(TypeError):
        settings["workers"]["sqp_python"] = "changed"

    resolved = config.to_dict()
    json.dumps(resolved)
    assert CampaignConfig.from_mapping(resolved).to_dict() == resolved


def test_production_example_is_a_backend_only_derivative_of_the_canonical_3d_config():
    canonical_path = ROOT / "examples" / "external_campaign_3d_w100.json"
    production_path = (
        ROOT / "examples" / "external_campaign_3d_w100_pybullet_sqp_exact.json"
    )
    canonical = json.loads(canonical_path.read_text(encoding="utf-8"))
    production = json.loads(production_path.read_text(encoding="utf-8"))
    production_placement = dict(production["placement"])
    production_placement.pop("backend")
    exact = production_placement.pop("pybullet_sqp_exact")

    assert production_placement == canonical["placement"]
    production["placement"] = production_placement
    assert production == canonical
    assert exact["workers"] == {
        "pybullet_python": "/home/useche/.venvs/delaunay-pybullet/bin/python",
        "sqp_python": "/home/useche/.venvs/delaunay-sqp/bin/python",
    }
    assert load_config(production_path).placement["backend"] == "pybullet_sqp_exact"
    assert (
        load_config(production_path)
        .placement["pybullet_sqp_exact"]["terminal_scale_policy"]
        == "full_scale_first"
    )


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        (
            lambda raw: raw["placement"]["pybullet_sqp_exact"].update({"typo": 1}),
            "unknown PyBulletSqpExactSettings",
        ),
        (
            lambda raw: raw["placement"]["pybullet_sqp_exact"]["workers"].pop(
                "sqp_python"
            ),
            "sqp_python",
        ),
        (
            lambda raw: raw["placement"].update({"fire": {"max_steps": 10}}),
            "cannot be mixed",
        ),
    ),
)
def test_production_settings_reject_unknown_missing_and_mixed_fields(mutation, message):
    raw = _production_mapping()
    mutation(raw)
    with pytest.raises(ConfigError, match=message):
        CampaignConfig.from_mapping(raw)


def test_production_backend_is_3d_only_and_requires_its_dedicated_section():
    with pytest.raises(ConfigError, match="only for dimension=3"):
        CampaignConfig.from_mapping(_production_mapping(dimension=2))

    raw = _production_mapping()
    del raw["placement"]["pybullet_sqp_exact"]
    with pytest.raises(ConfigError, match="requires placement.pybullet_sqp_exact"):
        CampaignConfig.from_mapping(raw)


def test_place_propagates_only_the_dedicated_production_section(monkeypatch):
    config = CampaignConfig.from_mapping(_production_mapping())
    case = expand_campaign(config)[0]
    sentinel = object()
    captured: dict[str, object] = {}

    def fake_solve(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return sentinel

    monkeypatch.setattr(packing_module, "solve_packing", fake_solve)
    assert cli_module._place(config, case, ()) is sentinel

    kwargs = captured["kwargs"]
    assert kwargs["backend"] == "pybullet_sqp_exact"
    assert kwargs["backend_settings"] == dict(
        config.placement["pybullet_sqp_exact"]
    )
    assert set(kwargs["backend_settings"]) == {
        "blue_noise",
        "pybullet",
        "sqp",
        "terminal_scale_policy",
        "workers",
    }


def test_production_terminal_report_accepts_only_exact_zero_evidence():
    cli_module._validate_pybullet_sqp_exact_report(_valid_terminal_report())
    full_scale = _valid_terminal_report()
    full_scale["final_uniform_scale"] = 1.0
    full_scale["terminal_scale_policy"] = "full_scale_first"
    full_scale["full_scale_solver_attempted"] = True
    full_scale["full_scale_solver_succeeded"] = True
    full_scale["sqp_worker_executed"] = True
    full_scale["identity_and_shape"] = {"valid": True, "uniform_scale": 1.0}
    full_scale["uniform_scale_relaxation"] = None
    full_scale["sqp_exact"] = {
        "terminal_scale_policy": "full_scale_first",
        "full_scale_solver_attempted": True,
        "full_scale_solver_succeeded": True,
        "sqp_worker_executed": True,
        "final_uniform_scale": 1.0,
        "uniform_scale_relaxation": None,
        "uniform_scale_relaxation_attempts": [],
        "sqp": {"solver_reports": [{"solver_version": "1.0.4"}]},
    }
    full_scale["versions"] = {
        "osqp": ["1.0.4"],
        "sqp_worker_python": "3.12.3",
        "sqp_worker_executable": "/opt/packing/sqp/bin/python",
        "sqp_numpy": "2.0.2",
    }
    cli_module._validate_pybullet_sqp_exact_report(full_scale)

    for key, value in (
        ("success", False),
        ("final_uniform_scale", 0.998),
        ("contact_count", 1),
        ("wall_contact_count", 1),
        ("sum_delta_squared", 1.0e-30),
        ("maximum_penetration", 1.0e-30),
        ("independent_validation", {"valid": False}),
        ("identity_and_shape", {"valid": False}),
        ("terminal_scale_policy", "full_scale_first"),
        ("full_scale_solver_attempted", True),
        ("full_scale_solver_succeeded", True),
        ("uniform_scale_relaxation", None),
    ):
        report = _valid_terminal_report()
        report[key] = value
        with pytest.raises(ValidationError, match="rechazado antes de exportar"):
            cli_module._validate_pybullet_sqp_exact_report(report)


@pytest.mark.parametrize(
    ("section", "field", "legacy_value"),
    (
        ("initialization", "strategy", "oriented_aabb_guillotine"),
        (
            "initialization",
            "strategy",
            "deterministic_maximal_empty_boxes_3d",
        ),
        (
            "initialization",
            "strategy",
            "sat_separated_growth",
        ),
        (
            "pipeline",
            "initializer",
            "certified_zero_contact_slots_or_sat_growth",
        ),
        (
            "pipeline",
            "initializer",
            "certified_zero_contact_maximal_empty_boxes_3d",
        ),
    ),
)
def test_production_terminal_report_rejects_legacy_initializer_contract(
    section: str,
    field: str,
    legacy_value: str,
) -> None:
    report = _valid_terminal_report()
    report[section][field] = legacy_value

    with pytest.raises(ValidationError, match="rechazado antes de exportar"):
        cli_module._validate_pybullet_sqp_exact_report(report)


def test_production_terminal_report_rejects_algorithm_version_6() -> None:
    report = _valid_terminal_report()
    report["algorithm_version"] = "pybullet_sqp_exact/6"

    with pytest.raises(ValidationError, match="algorithm_version"):
        cli_module._validate_pybullet_sqp_exact_report(report)


@pytest.mark.parametrize(
    ("path", "value", "delete"),
    (
        (("initialization", "slot_capacity_gate"), None, True),
        (
            ("initialization", "slot_capacity_gate", "aabb_inside_container"),
            False,
            False,
        ),
        (
            ("initialization", "slot_capacity_gate", "particle_count"),
            2,
            False,
        ),
        (
            (
                "initialization",
                "slot_capacity_gate",
                "certified_wall_clearance",
            ),
            0.1,
            False,
        ),
        (("initialization", "sat_separated_growth"), {"success": True}, False),
    ),
)
def test_production_terminal_report_rejects_invalid_slot_certificate(
    path: tuple[str, ...],
    value: object,
    delete: bool,
) -> None:
    report = _valid_terminal_report()
    target = report
    for name in path[:-1]:
        target = target[name]
    if delete:
        target.pop(path[-1])
    else:
        target[path[-1]] = value

    with pytest.raises(ValidationError, match="portafolio estructural 3D"):
        cli_module._validate_pybullet_sqp_exact_report(report)


def test_early_terminal_report_does_not_claim_an_unexecuted_sqp_worker():
    report = _valid_terminal_report()
    report["versions"]["sqp_worker_python"] = "3.12.3"

    with pytest.raises(ValidationError, match="worker SQP no ejecutado"):
        cli_module._validate_pybullet_sqp_exact_report(report)


def test_invalid_production_report_stops_generate_case_before_export(monkeypatch, tmp_path):
    config = CampaignConfig.from_mapping(_production_mapping())
    case = expand_campaign(config)[0]
    invalid = _valid_terminal_report()
    invalid["contact_count"] = 1
    placement = SimpleNamespace(report=invalid, particles=())
    sample = SimpleNamespace(inclusions=(), report={})
    exported = False

    monkeypatch.setattr(cli_module, "_make_shapes", lambda *args: ())
    monkeypatch.setattr(cli_module, "_place", lambda *args: placement)

    def forbidden_export(*args, **kwargs):
        nonlocal exported
        exported = True
        raise AssertionError("export must not run")

    monkeypatch.setattr(cli_module, "_export_and_roundtrip", forbidden_export)
    with pytest.raises(ValidationError, match="contact_count"):
        cli_module.generate_case(config, case, sample, tmp_path, previews=False)
    assert exported is False
    persisted = json.loads(
        (tmp_path / "audit" / "placement_report.json").read_text(encoding="utf-8")
    )
    assert persisted["contact_count"] == 1


def test_atomic_summary_persists_production_scale_and_zero_metrics(tmp_path):
    path = tmp_path / "campaign_summary.csv"
    report = _valid_terminal_report()
    row = {
        "case_id": "CA4_A2_G1_R02",
        "status": "ok",
        "placement_backend": "pybullet_sqp_exact",
        **{
            key: report[key]
            for key in (
                "final_uniform_scale",
                "contact_count",
                "wall_contact_count",
                "sum_delta_squared",
                "maximum_penetration",
            )
        },
    }
    cli_module._write_summary(path, [row])

    with path.open("r", encoding="utf-8", newline="") as handle:
        persisted = next(csv.DictReader(handle))
    assert persisted["placement_backend"] == "pybullet_sqp_exact"
    assert persisted["final_uniform_scale"] == "0.999"
    assert persisted["contact_count"] == "0"
    assert persisted["maximum_penetration"] == "0.0"
    assert not tuple(tmp_path.glob(".campaign_summary.csv.*.tmp"))
