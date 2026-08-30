from __future__ import annotations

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
from external_postprocess.packing.pybullet_reference import PyBulletPopulationResult
from external_postprocess.packing.scale_relaxation import relax_uniform_scale
from external_postprocess.packing.sqp_exact_finish import SqpExactFinishResult
from external_postprocess.placement import PlacementError, PlacementSettings
from external_postprocess.shape_generation import (
    ConvexParticle,
    polyhedron_volume,
)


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

    def fake_simulation(population, bounds, settings, **kwargs):
        calls.append(("simulate_population", tuple(population), bounds, settings, kwargs))
        return PyBulletPopulationResult(
            tuple(population),
            {
                "success": False,
                "environment": {
                    "controller_executable": "/controller/python",
                    "pybullet_distribution": "test",
                    "pybullet_api_version": 1,
                },
                "final_metrics": {"contact_count": 1},
            },
            ({"step": 1, "contact_count": 1},),
        )

    def fake_finish(population, lower, upper, **kwargs):
        calls.append(("finish_sqp_exact", tuple(population), lower, upper, kwargs))
        return SqpExactFinishResult(
            particles=tuple(population),
            success=finish_success,
            final_uniform_scale=1.0,
            report={
                "uniform_scale_relaxation": None,
                "final_uniform_scale": 1.0,
                "full_scale_solver_succeeded": finish_success,
                "sqp": {
                    "solver_reports": [
                        {
                            "solver_version": "test-osqp",
                            "worker_python": "3.12.3",
                            "worker_executable": "/isolated/sqp/python",
                            "numpy": "2.0.2",
                        }
                    ]
                },
            },
            trace=({"phase": "sqp_finish", "step": 0},),
        )

    monkeypatch.setattr(backend_module, "simulate_population", fake_simulation)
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
        "simulate_population",
        "finish_sqp_exact",
    ]
    assert result.report["success"] is True
    assert result.report["production_backend_registered"] is True
    assert result.report["initialization"]["restart_index"] == 0
    assert result.report["initialization"]["executed_restart_count"] == 1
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
    assert result.report["full_scale_solver_succeeded"] is True
    assert result.report["contact_count"] == 0
    assert result.report["wall_contact_count"] == 0
    assert result.report["sum_delta_squared"] == 0.0
    assert result.report["maximum_penetration"] == 0.0
    assert result.report["versions"]["osqp"] == ["test-osqp"]
    assert result.report["versions"]["controller_executable"] == "/controller/python"
    assert result.report["versions"]["sqp_worker_python"] == "3.12.3"
    assert result.report["versions"]["sqp_worker_executable"] == "/isolated/sqp/python"
    assert result.report["versions"]["sqp_numpy"] == "2.0.2"
    assert result.report["paths"]["pybullet_python"].endswith(
        "/isolated/pybullet/python"
    )
    assert result.report["timings"]["total"] >= 0.0
    assert [row["phase"] for row in result.report["trace"]] == [
        "blue_noise_restart_zero",
        "pybullet",
        "sqp_finish",
        "production_acceptance",
    ]


def test_restart_zero_orientation_is_deterministic(monkeypatch) -> None:
    captured = []

    def fake_simulation(population, *args, **kwargs):
        captured.append(tuple(population))
        return PyBulletPopulationResult(
            tuple(population), {"success": True, "environment": {}}, ()
        )

    def fake_finish(population, *args, **kwargs):
        return SqpExactFinishResult(
            tuple(population),
            True,
            1.0,
            {
                "final_uniform_scale": 1.0,
                "full_scale_solver_succeeded": True,
                "uniform_scale_relaxation": None,
            },
            (),
        )

    monkeypatch.setattr(backend_module, "simulate_population", fake_simulation)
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


def test_relaxed_success_exposes_complete_scale_evidence_at_top_level(
    monkeypatch,
) -> None:
    def fake_simulation(population, *args, **kwargs):
        return PyBulletPopulationResult(
            tuple(population), {"success": True, "environment": {}}, ()
        )

    def fake_finish(population, lower, upper, **kwargs):
        relaxed = relax_uniform_scale(
            population,
            lower,
            upper,
            tolerance=kwargs["tolerance"],
            clearance=kwargs["clearance"],
        )
        assert relaxed.success
        return SqpExactFinishResult(
            relaxed.particles,
            True,
            0.999,
            {
                "final_uniform_scale": 0.999,
                "full_scale_solver_succeeded": False,
                "uniform_scale_relaxation": relaxed.report,
            },
            (),
        )

    monkeypatch.setattr(backend_module, "simulate_population", fake_simulation)
    monkeypatch.setattr(backend_module, "finish_sqp_exact", fake_finish)
    result = PyBulletSqpExactBackend(**_settings()).solve(
        (_particle(),),
        (20.0, 20.0, 20.0),
        29,
        PlacementSettings(max_restarts=0),
    )
    assert result.report["final_uniform_scale"] == 0.999
    assert result.report["full_scale_solver_succeeded"] is False
    assert result.report["uniform_scale_relaxation"]["success"] is True
    assert result.report["uniform_scale_relaxation"]["final_metrics"] == {
        "contact_count": 0,
        "wall_contact_count": 0,
        "sum_delta_squared": 0.0,
        "maximum_penetration": 0.0,
    }
    assert result.report["identity_and_shape"]["uniform_scale"] == 0.999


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


def test_backend_rejects_two_dimensional_input_with_structured_report() -> None:
    particle = SimpleNamespace(dimension=2)
    backend = PyBulletSqpExactBackend(**_settings())
    with pytest.raises(PlacementError, match="only 3-D") as captured:
        backend.solve((particle,), (10.0, 10.0), 1)
    assert captured.value.report["reason"] == "invalid_input_dimension"
    assert captured.value.report["dimension"] == 2
