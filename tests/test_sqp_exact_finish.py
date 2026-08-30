from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from external_postprocess.packing import sqp_exact_finish, sqp_reference
from external_postprocess.packing.optimization_finish import SqpFinishSettings
from external_postprocess.packing.sqp_exact_finish import (
    SqpExactFinishResult,
    finish_sqp_exact,
)


class _Trace:
    def __init__(self, phase: str) -> None:
        self.phase = phase

    def as_list(self):
        return [{"phase": self.phase, "step": 0}]


def _evaluation(contacts: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        contact_count=contacts,
        wall_contact_count=0,
        energy=float(contacts),
        maximum_penetration=float(contacts),
    )


def _stage(name: str, particles, success: bool, **report):
    return SimpleNamespace(
        particles=tuple(particles),
        success=success,
        report={"stage": name, **report},
        trace=_Trace(name),
    )


def test_reusable_finish_stops_after_successful_initial_sqp(monkeypatch) -> None:
    particles = (object(),)
    calls = []
    monkeypatch.setattr(
        sqp_exact_finish,
        "evaluate_contacts",
        lambda *args, **kwargs: _evaluation(3),
    )

    def fake_sqp(population, lower, upper, **kwargs):
        calls.append(kwargs)
        return _stage("sqp", population, True)

    monkeypatch.setattr(sqp_exact_finish, "finish_sqp", fake_sqp)
    monkeypatch.setattr(
        sqp_exact_finish,
        "finish_exact",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("exact finish must not run")
        ),
    )
    result = finish_sqp_exact(
        particles,
        np.zeros(3),
        np.ones(3),
        tolerance=1.0e-9,
        clearance=0.0,
        worker_python="/isolated/python",
    )

    assert result.success
    assert result.particles == particles
    assert result.final_uniform_scale == 1.0
    assert result.report["initial_metrics_recomputed"]["contact_count"] == 3
    assert result.report["sqp"] == {"stage": "sqp"}
    assert result.report["exact_handoff"] is None
    assert result.report["uniform_scale_relaxation"] is None
    assert result.trace == ({"phase": "sqp", "step": 0},)
    assert calls[0]["worker_python"] == "/isolated/python"
    assert calls[0]["settings"].handoff_contact_count == 16


def test_reusable_finish_preserves_sqp_then_exact_evidence(monkeypatch) -> None:
    initial = (object(),)
    polished = (object(),)
    finished = (object(),)
    monkeypatch.setattr(
        sqp_exact_finish,
        "evaluate_contacts",
        lambda *args, **kwargs: _evaluation(2),
    )
    monkeypatch.setattr(
        sqp_exact_finish,
        "finish_sqp",
        lambda *args, **kwargs: _stage("sqp", polished, False),
    )
    monkeypatch.setattr(
        sqp_exact_finish,
        "finish_exact",
        lambda *args, **kwargs: _stage("exact", finished, True),
    )

    result = finish_sqp_exact(
        initial,
        np.zeros(3),
        np.ones(3),
        tolerance=1.0e-9,
        clearance=0.0,
        worker_python="python",
        settings=SqpFinishSettings(max_iterations=4),
    )

    assert result.success
    assert result.particles == finished
    assert result.report["exact_handoff"] == {"stage": "exact"}
    assert result.report["post_exact_sqp"] is None
    assert [row["phase"] for row in result.trace] == ["sqp", "exact"]


def test_reusable_finish_uses_uniform_scale_only_after_full_scale_exhaustion(
    monkeypatch,
) -> None:
    initial = (object(),)
    scaled = (object(),)
    sqp_calls = []
    exact_calls = []
    monkeypatch.setattr(sqp_exact_finish, "MAX_ALTERNATING_CYCLES", 2)
    monkeypatch.setattr(
        sqp_exact_finish,
        "evaluate_contacts",
        lambda *args, **kwargs: _evaluation(4),
    )

    def fake_sqp(population, *args, **kwargs):
        sqp_calls.append(tuple(population))
        return _stage(f"sqp_{len(sqp_calls)}", population, False)

    def fake_exact(population, *args, **kwargs):
        exact_calls.append(tuple(population))
        return _stage(
            f"exact_{len(exact_calls)}",
            population,
            False,
            final_contacts=17,
        )

    def fake_relax(population, *args, **kwargs):
        assert len(sqp_calls) == 2
        assert len(exact_calls) == 2
        assert kwargs["scale"] == 0.999
        return SimpleNamespace(
            particles=scaled,
            success=True,
            report={
                "final_metrics": {
                    "contact_count": 0,
                    "wall_contact_count": 0,
                    "sum_delta_squared": 0.0,
                    "maximum_penetration": 0.0,
                },
                "independent_validation": {"valid": True},
            },
        )

    monkeypatch.setattr(sqp_exact_finish, "finish_sqp", fake_sqp)
    monkeypatch.setattr(sqp_exact_finish, "finish_exact", fake_exact)
    monkeypatch.setattr(sqp_exact_finish, "relax_uniform_scale", fake_relax)
    result = finish_sqp_exact(
        initial,
        np.zeros(3),
        np.ones(3),
        tolerance=1.0e-9,
        clearance=0.0,
        worker_python="python",
    )

    assert result.success
    assert result.particles == scaled
    assert result.final_uniform_scale == 0.999
    assert not result.report["full_scale_solver_succeeded"]
    assert result.report["uniform_scale_relaxation"]["final_metrics"][
        "contact_count"
    ] == 0
    assert result.trace[-1]["phase"] == "uniform_scale_relaxation"
    assert result.trace[-1]["accepted"] is True


def test_reference_runner_delegates_solver_and_persists_same_evidence(
    tmp_path, monkeypatch
) -> None:
    particle = SimpleNamespace(
        particle_id=7,
        center=np.asarray([0.5, 0.5, 0.5]),
        orientation=np.eye(3),
    )
    reconstructed = SimpleNamespace(
        box=SimpleNamespace(width=1.0, height=1.0, depth=1.0),
        particles=(particle,),
        settings=SimpleNamespace(tolerance=1.0e-9, clearance=0.0),
    )
    monkeypatch.setattr(
        sqp_reference,
        "load_frozen_case_pose",
        lambda *args, **kwargs: (reconstructed, (particle,)),
    )
    monkeypatch.setattr(
        sqp_reference,
        "box_bounds",
        lambda *args, **kwargs: (np.zeros(3), np.ones(3)),
    )
    core_report = {
        "initial_metrics_recomputed": {"contact_count": 1},
        "sqp": {"solver": "mock"},
        "exact_handoff": {"valid": True},
        "post_exact_sqp": None,
        "final_exact": None,
        "continuation_stages": [],
        "residual_rotation_escape": {"attempted": False},
        "uniform_scale_relaxation": None,
        "final_uniform_scale": 1.0,
        "full_scale_solver_succeeded": True,
        "settings": {"max_iterations": 60},
        "maximum_alternating_cycles": 10,
    }
    core_result = SqpExactFinishResult(
        particles=(particle,),
        success=True,
        final_uniform_scale=1.0,
        report=core_report,
        trace=({"phase": "sqp", "step": 0},),
    )
    delegated = []

    def fake_finish(*args, **kwargs):
        delegated.append((args, kwargs))
        return core_result

    monkeypatch.setattr(sqp_reference, "finish_sqp_exact", fake_finish)
    import external_postprocess.packing_benchmark as benchmark

    monkeypatch.setattr(
        benchmark,
        "_validate_particle_preservation",
        lambda *args, **kwargs: {"valid": True},
    )
    monkeypatch.setattr(
        benchmark,
        "_post_validate",
        lambda *args, **kwargs: {"valid": True},
    )
    output = tmp_path / "reference"
    report = sqp_reference.run_sqp_case_reference(
        "config.json",
        "CASE",
        "poses.npz",
        output,
        worker_python="/isolated/python",
    )

    assert delegated
    assert delegated[0][1]["tolerance"] == 1.0e-9
    assert report["sqp"] == core_report["sqp"]
    assert report["exact_handoff"] == core_report["exact_handoff"]
    assert report["full_scale_solver_succeeded"] is True
    assert json.loads((output / "report.json").read_text())["sqp"] == {
        "solver": "mock"
    }
    assert json.loads((output / "trace.jsonl").read_text()) == {
        "phase": "sqp",
        "step": 0,
    }
    with np.load(output / "final_poses.npz") as payload:
        assert float(payload["uniform_scale"]) == 1.0
