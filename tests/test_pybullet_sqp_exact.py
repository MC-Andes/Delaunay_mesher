from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from external_postprocess.packing import (
    PyBulletSqpExactBackend,
    PyBulletSqpExactSettings,
    available_backends,
    get_backend,
)
from external_postprocess.packing import pybullet_sqp_exact as backend_module
from external_postprocess.packing.sqp_exact_finish import SqpExactFinishResult
from external_postprocess.cli import _validate_pybullet_sqp_exact_report
from external_postprocess.placement import (
    PlacementError,
    PlacementSettings,
)
from external_postprocess.packing.irregular_slot_packing import (
    IrregularSlotPackingError,
    IrregularSlotPackingResult,
)
from external_postprocess.shape_generation import (
    ConvexParticle,
    polyhedron_volume,
)
from external_postprocess.validation import ValidationError


_FACETS = ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3))


def _particle() -> ConvexParticle:
    vertices = np.asarray(
        [
            [-1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [1.0, -1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        dtype=float,
    )
    measure = polyhedron_volume(vertices, _FACETS)
    return ConvexParticle(
        particle_id="P1",
        class_id="CA2",
        size_bin="test",
        diameter=2.0,
        target_measure=measure,
        elongated=False,
        target_aspect_ratio=None,
        vertices=vertices,
        facets=_FACETS,
        aspect_ratio=1.0,
        measure=measure,
    )


def _settings(**updates):
    values = {
        "workers": {
            "pybullet_python": "/isolated/pybullet/python",
            "sqp_python": "/isolated/sqp/python",
        }
    }
    values.update(updates)
    return values


def _fake_kernels(monkeypatch, *, finish_success: bool = True):
    calls = []

    def fake_finish(population, lower, upper, **kwargs):
        calls.append(("finish_sqp_exact", tuple(population), lower, upper, kwargs))
        zero_metrics = {
            "contact_count": 0,
            "wall_contact_count": 0,
            "sum_delta_squared": 0.0,
            "maximum_penetration": 0.0,
        }
        return SqpExactFinishResult(
            particles=tuple(population),
            success=finish_success,
            final_uniform_scale=1.0,
            report={
                "uniform_scale_relaxation": None,
                "uniform_scale_relaxation_attempts": [],
                "final_uniform_scale": 1.0,
                "full_scale_solver_attempted": True,
                "full_scale_solver_succeeded": finish_success,
                "sqp_worker_executed": False,
                "terminal_scale_policy": kwargs["terminal_scale_policy"],
                "sqp": {
                    "success": finish_success,
                    "reason": "already_separated",
                    "iterations": 0,
                    "initial_metrics": zero_metrics,
                    "final_metrics": zero_metrics,
                    "solver_reports": [],
                },
                "exact_handoff": None,
                "post_exact_sqp": None,
                "final_exact": None,
                "continuation_stages": [],
            },
            trace=({"phase": "sqp_finish", "step": 0},),
        )

    monkeypatch.setattr(backend_module, "finish_sqp_exact", fake_finish)
    return calls


def test_backend_is_registered_but_requires_explicit_workers() -> None:
    assert "pybullet_sqp_exact" in available_backends()
    with pytest.raises(ValueError, match="explicit workers"):
        get_backend("pybullet_sqp_exact")
    backend = get_backend("pybullet_sqp_exact", **_settings())
    assert isinstance(backend, PyBulletSqpExactBackend)


def test_settings_are_nested_strict_and_keep_validated_defaults() -> None:
    settings = PyBulletSqpExactSettings.from_mapping(_settings())
    assert settings.blue_noise.initial_radius_scale == pytest.approx(0.55)
    assert settings.sqp.handoff_contact_count == 16
    assert settings.terminal_scale_policy == "full_scale_first"
    preferred = PyBulletSqpExactSettings.from_mapping(
        _settings(terminal_scale_policy="prefer_relaxed_0.999")
    )
    assert preferred.terminal_scale_policy == "prefer_relaxed_0.999"
    with pytest.raises(ValueError, match="explicit workers"):
        PyBulletSqpExactSettings.from_mapping(None)
    with pytest.raises(ValueError, match="unknown pybullet settings"):
        PyBulletSqpExactSettings.from_mapping(
            _settings(pybullet={"max_steps": 3, "typo": True})
        )
    with pytest.raises(ValueError, match="unknown workers settings"):
        PyBulletSqpExactSettings.from_mapping(
            _settings(workers={"pybullet_python": "a", "sqp_python": "b", "x": 1})
        )
    with pytest.raises(ValueError, match="unknown PyBulletSqpExactSettings"):
        PyBulletSqpExactSettings.from_mapping(_settings(fire={}))
    with pytest.raises(ValueError, match="terminal_scale_policy"):
        PyBulletSqpExactSettings.from_mapping(
            _settings(terminal_scale_policy="relax_contacts")
        )


def test_worker_paths_preserve_virtual_environment_launchers(tmp_path: Path) -> None:
    base = tmp_path / "base-python"
    base.write_text("interpreter\n", encoding="utf-8")
    pybullet = tmp_path / "pybullet-venv-python"
    sqp = tmp_path / "sqp-venv-python"
    pybullet.symlink_to(base)
    sqp.symlink_to(base)
    settings = PyBulletSqpExactSettings.from_mapping(
        {
            "workers": {
                "pybullet_python": str(pybullet),
                "sqp_python": str(sqp),
            }
        }
    )

    paths = backend_module._worker_paths(settings)

    assert paths["pybullet_python"] == str(pybullet.absolute())
    assert paths["sqp_python"] == str(sqp.absolute())
    assert paths["pybullet_python"] != str(base.resolve())


def test_backend_runs_only_the_two_validated_kernels_and_reports_exact_acceptance(
    monkeypatch,
) -> None:
    calls = _fake_kernels(monkeypatch)
    backend = PyBulletSqpExactBackend(**_settings())
    result = backend.solve(
        (_particle(),),
        (20.0, 20.0, 20.0),
        77,
        PlacementSettings(max_restarts=2, tolerance=1.0e-9),
    )
    assert [call[0] for call in calls] == [
        "finish_sqp_exact",
    ]
    assert calls[0][4]["terminal_scale_policy"] == "full_scale_first"
    assert result.report["success"] is True
    assert result.report["algorithm_version"] == "pybullet_sqp_exact/6"
    assert result.report["production_backend_registered"] is True
    assert result.report["initialization"]["strategy"] == (
        "deterministic_global_layers_maxrect"
    )
    assert result.report["pipeline"]["initializer"] == (
        "certified_zero_contact_global_layers_maxrect"
    )
    assert result.report["initialization"]["initial_state_exactly_separated"] is True
    assert result.report["initialization"]["initial_metrics"] == {
        "contact_count": 0,
        "wall_contact_count": 0,
        "sum_delta_squared": 0.0,
        "maximum_penetration": 0.0,
    }
    assert result.report["initialization"]["executed_restart_count"] == 0
    assert result.report["initialization"]["structural_attempt_count"] == 1
    assert result.report["initialization"]["requested_max_restarts"] == 2
    assert result.report["metrics"] == {
        "contact_count": 0,
        "wall_contact_count": 0,
        "sum_delta_squared": 0.0,
        "maximum_penetration": 0.0,
    }
    assert result.report["independent_validation"]["valid"] is True
    assert result.report["independent_validation"]["independent_pair_enumeration"] == "all_combinations"
    assert result.report["identity_and_shape"]["valid"] is True
    assert result.report["final_uniform_scale"] == 1.0
    assert result.report["full_scale_solver_attempted"] is True
    assert result.report["full_scale_solver_succeeded"] is True
    assert result.report["terminal_scale_policy"] == "full_scale_first"
    assert result.report["pybullet_worker_executed"] is False
    assert result.report["pybullet"]["skipped"] is True
    assert result.report["contact_count"] == 0
    assert result.report["wall_contact_count"] == 0
    assert result.report["sum_delta_squared"] == 0.0
    assert result.report["maximum_penetration"] == 0.0
    assert result.report["versions"]["osqp"] == []
    assert isinstance(result.report["versions"]["controller_executable"], str)
    assert result.report["versions"]["pybullet_distribution"] is None
    assert result.report["versions"]["pybullet_api_version"] is None
    assert result.report["versions"]["sqp_worker_python"] is None
    assert result.report["versions"]["sqp_worker_executable"] is None
    assert result.report["versions"]["sqp_numpy"] is None
    assert result.report["paths"]["pybullet_python"].endswith(
        "/isolated/pybullet/python"
    )
    assert result.report["timings"]["total"] >= 0.0
    assert [row["phase"] for row in result.report["trace"]] == [
        "certified_zero_contact_initialization",
        "pybullet_skipped",
        "sqp_finish",
        "production_acceptance",
    ]


def test_restart_zero_orientation_is_deterministic(monkeypatch) -> None:
    captured = []

    def fake_finish(population, *args, **kwargs):
        captured.append(tuple(population))
        return SqpExactFinishResult(
            tuple(population),
            True,
            1.0,
            {
                "final_uniform_scale": 1.0,
                "full_scale_solver_attempted": True,
                "full_scale_solver_succeeded": True,
                "sqp_worker_executed": True,
                "terminal_scale_policy": kwargs["terminal_scale_policy"],
                "uniform_scale_relaxation": None,
                "uniform_scale_relaxation_attempts": [],
                "sqp": {"solver_reports": [{"solver_version": "mock"}]},
            },
            (),
        )

    monkeypatch.setattr(backend_module, "finish_sqp_exact", fake_finish)
    backend = PyBulletSqpExactBackend(**_settings())
    for _ in range(2):
        backend.solve(
            (_particle(),),
            (20.0, 20.0, 20.0),
            91,
            PlacementSettings(max_restarts=2),
        )
    np.testing.assert_array_equal(captured[0][0].center, captured[1][0].center)
    np.testing.assert_array_equal(
        captured[0][0].orientation, captured[1][0].orientation
    )


def test_backend_rejects_concentrated_guillotine_route(
    monkeypatch,
) -> None:
    original_pack = backend_module.pack_irregular_slots

    def concentrated_route(*args, **kwargs):
        packed = original_pack(*args, **kwargs)
        report = dict(packed.report)
        report.update(
            {
                "strategy": "deterministic_concentrated_guillotine",
                "guillotine_capacity_gate": True,
                "minimum_useful_free_span": 5.0,
                "split_policy": (
                    "minimum_dead_volume_then_maximum_volume_concentration"
                ),
                "global_layers_maxrect_attempt": {
                    "valid": False,
                    "reason": "global_layers_maxrect_exhausted",
                },
                "choice_namespace": "irregular_slot_choice",
                "guillotine_attempt_count": 1,
                "restarts_used": 0,
                "concentrated_guillotine_attempts": [
                    {
                        "valid": True,
                        "choice_namespace": "irregular_slot_choice",
                        "restart_index": 0,
                        "placed_count": len(packed.placements),
                    }
                ],
            }
        )
        return IrregularSlotPackingResult(packed.placements, report)

    monkeypatch.setattr(backend_module, "pack_irregular_slots", concentrated_route)
    _fake_kernels(monkeypatch)

    with pytest.raises(PlacementError, match="failed during initialization") as caught:
        PyBulletSqpExactBackend(**_settings()).solve(
            (_particle(),),
            (20.0, 20.0, 20.0),
            77,
            PlacementSettings(max_restarts=0, tolerance=1.0e-9),
        )
    assert "unapproved certified slot strategy" in (
        caught.value.report["error"]["message"]
    )


def test_backend_rejects_concentrated_guillotine_restarts(
    monkeypatch,
) -> None:
    original_pack = backend_module.pack_irregular_slots

    def restarted_route(*args, **kwargs):
        packed = original_pack(*args, **kwargs)
        report = dict(packed.report)
        report.update(
            {
                "strategy": "deterministic_concentrated_guillotine_restarts",
                "guillotine_capacity_gate": True,
                "minimum_useful_free_span": 5.0,
                "split_policy": (
                    "minimum_dead_volume_then_maximum_volume_concentration"
                ),
                "global_layers_maxrect_attempt": {
                    "valid": False,
                    "reason": "global_layers_maxrect_exhausted",
                },
                "choice_namespace": "irregular_slot_choice_retry_1",
                "guillotine_attempt_count": 2,
                "restarts_used": 1,
                "concentrated_guillotine_attempts": [
                    {
                        "valid": False,
                        "reason": "concentrated_guillotine_exhausted",
                        "choice_namespace": "irregular_slot_choice",
                        "restart_index": 0,
                    },
                    {
                        "valid": True,
                        "choice_namespace": "irregular_slot_choice_retry_1",
                        "restart_index": 1,
                        "placed_count": len(packed.placements),
                    },
                ],
            }
        )
        return IrregularSlotPackingResult(packed.placements, report)

    monkeypatch.setattr(backend_module, "pack_irregular_slots", restarted_route)
    _fake_kernels(monkeypatch)

    with pytest.raises(PlacementError, match="failed during initialization") as caught:
        PyBulletSqpExactBackend(**_settings()).solve(
            (_particle(),),
            (20.0, 20.0, 20.0),
            77,
            PlacementSettings(max_restarts=0, tolerance=1.0e-9),
        )
    assert "unapproved certified slot strategy" in (
        caught.value.report["error"]["message"]
    )


@pytest.mark.parametrize("as_mapping", [False, True])
def test_backend_places_inside_offset_box_bounds(as_mapping: bool) -> None:
    lower = np.asarray((-8.0, 5.0, 13.0))
    upper = np.asarray((8.0, 21.0, 29.0))
    box = (
        {"lower": lower, "upper": upper}
        if as_mapping
        else (lower, upper)
    )

    result = PyBulletSqpExactBackend(**_settings()).solve(
        (_particle(),),
        box,
        191,
        PlacementSettings(max_restarts=0, tolerance=1.0e-9),
    )

    vertices = result.particles[0].vertices
    assert np.all(np.min(vertices, axis=0) >= lower)
    assert np.all(np.max(vertices, axis=0) <= upper)
    assert result.report["box_lower"] == pytest.approx(lower)
    assert result.report["box_upper"] == pytest.approx(upper)


def test_backend_fails_fast_without_sat_growth_when_certified_slots_do_not_fit(
    monkeypatch,
) -> None:
    source = _particle()

    def reject_slots(*args, **kwargs):
        raise IrregularSlotPackingError(
            "capacity",
            report={"valid": False, "reason": "slot_volume_exceeds_container"},
        )

    monkeypatch.setattr(backend_module, "pack_irregular_slots", reject_slots)

    with pytest.raises(PlacementError, match="failed fast") as caught:
        PyBulletSqpExactBackend(**_settings()).solve(
            (source,),
            (20.0, 20.0, 20.0),
            918,
            PlacementSettings(max_restarts=2, tolerance=1.0e-9),
        )

    assert caught.value.report["failed_phase"] == "initialization"
    assert caught.value.report["error"]["message"].endswith(": capacity")
    assert caught.value.report["initializer_capacity_failure"] == {
        "valid": False,
        "reason": "slot_volume_exceeds_container",
    }
    initialization = caught.value.report["initialization"]
    assert initialization["strategy"] is None
    assert initialization["initial_state_exactly_separated"] is False
    assert initialization["slot_capacity_gate"] == (
        caught.value.report["initializer_capacity_failure"]
    )


def test_preferred_relaxed_policy_preserves_a_certified_full_scale_state() -> None:
    result = PyBulletSqpExactBackend(
        **_settings(terminal_scale_policy="prefer_relaxed_0.999")
    ).solve(
        (_particle(),),
        (20.0, 20.0, 20.0),
        29,
        PlacementSettings(max_restarts=0),
    )
    assert result.report["final_uniform_scale"] == 1.0
    assert result.report["full_scale_solver_attempted"] is True
    assert result.report["full_scale_solver_succeeded"] is True
    assert result.report["terminal_scale_policy"] == "prefer_relaxed_0.999"
    assert result.report["uniform_scale_relaxation"] is None
    assert result.report["identity_and_shape"]["uniform_scale"] == 1.0
    assert result.report["pybullet_worker_executed"] is False
    assert result.report["sqp_worker_executed"] is False
    assert result.report["versions"]["sqp_worker_python"] is None
    assert result.report["versions"]["sqp_worker_executable"] is None
    assert result.report["versions"]["sqp_numpy"] is None


def test_full_scale_already_separated_does_not_forge_worker_execution() -> None:
    """La inicialización cero no debe fingir la ejecución de ningún worker."""
    result = PyBulletSqpExactBackend(**_settings()).solve(
        (_particle(),),
        (20.0, 20.0, 20.0),
        29,
        PlacementSettings(max_restarts=0),
    )

    assert result.report["full_scale_solver_attempted"] is True
    assert result.report["sqp_worker_executed"] is False
    assert result.report["sqp_exact"]["sqp_worker_executed"] is False
    assert result.report["sqp_exact"]["sqp"]["reason"] == "already_separated"
    assert result.report["versions"]["osqp"] == []
    assert result.report["versions"]["sqp_worker_python"] is None
    _validate_pybullet_sqp_exact_report(result.report)

    forged_pybullet = deepcopy(result.report)
    forged_pybullet["versions"]["pybullet_distribution"] = "fabricated"
    with pytest.raises(ValidationError, match="finge versiones.*PyBullet"):
        _validate_pybullet_sqp_exact_report(forged_pybullet)

    dishonest = deepcopy(result.report)
    dishonest["sqp_exact"]["sqp"]["initial_metrics"][
        "contact_count"
    ] = False
    with pytest.raises(ValidationError, match="procedencia"):
        _validate_pybullet_sqp_exact_report(dishonest)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("full_scale_solver_attempted",), None),
        (("terminal_scale_policy",), "full_scale_first"),
        (("sqp",), {"solver": "fabricated"}),
        (("exact_handoff",), {"success": True}),
        (("uniform_scale_relaxation", "final_metrics", "contact_count"), 1),
        (("uniform_scale_relaxation", "independent_validation", "valid"), False),
        (("uniform_scale_relaxation", "uniform_scale_audit", "valid"), False),
        (("uniform_scale_relaxation_attempts", 0, "accepted"), False),
    ],
)
def test_scale_evidence_rejects_dishonest_early_relaxation(path, value) -> None:
    relaxation = {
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
    report = {
        "final_uniform_scale": 0.999,
        "full_scale_solver_attempted": False,
        "full_scale_solver_succeeded": False,
        "sqp_worker_executed": False,
        "terminal_scale_policy": "prefer_relaxed_0.999",
        "uniform_scale_relaxation": relaxation,
        "uniform_scale_relaxation_attempts": [
            {
                "attempt_order": "before_full_scale_sqp",
                "accepted": True,
                "evidence": relaxation,
            }
        ],
        "sqp": None,
        "exact_handoff": None,
        "post_exact_sqp": None,
        "final_exact": None,
    }
    altered = deepcopy(report)
    target = altered
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    finish = SimpleNamespace(final_uniform_scale=0.999, report=altered)

    assert not backend_module._scale_evidence_valid(
        finish, expected_policy="prefer_relaxed_0.999"
    )


def test_terminal_failure_raises_placement_error_with_solver_evidence(
    monkeypatch,
) -> None:
    _fake_kernels(monkeypatch, finish_success=False)
    backend = PyBulletSqpExactBackend(**_settings())
    with pytest.raises(PlacementError) as captured:
        backend.solve(
            (_particle(),),
            (20.0, 20.0, 20.0),
            77,
            PlacementSettings(max_restarts=0),
        )
    report = captured.value.report
    assert report["success"] is False
    assert report["reason"] == "terminal_acceptance_failed"
    assert report["failed_checks"]["finish_success"] is False
    assert report["sqp_exact"]["full_scale_solver_succeeded"] is False
    assert report["full_scale_solver_attempted"] is True
    assert report["terminal_scale_policy"] == "full_scale_first"


def test_backend_rejects_two_dimensional_input_with_structured_report() -> None:
    particle = SimpleNamespace(dimension=2)
    backend = PyBulletSqpExactBackend(**_settings())
    with pytest.raises(PlacementError, match="only 3-D") as captured:
        backend.solve((particle,), (10.0, 10.0), 1)
    assert captured.value.report["reason"] == "invalid_input_dimension"
    assert captured.value.report["dimension"] == 2
    assert captured.value.report["full_scale_solver_attempted"] is None
    assert captured.value.report["terminal_scale_policy"] == "full_scale_first"
