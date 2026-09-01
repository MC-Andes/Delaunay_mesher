from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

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


def _relaxation(
    particles,
    *,
    success: bool,
    contacts: int = 0,
    independent_valid: bool | None = None,
    audit_valid: bool | None = None,
):
    if independent_valid is None:
        independent_valid = success
    if audit_valid is None:
        audit_valid = success
    report = {
        "attempted": True,
        "success": success,
        "uniform_scale": 0.999,
        "final_metrics": {
            "contact_count": contacts,
            "wall_contact_count": 0,
            "sum_delta_squared": float(contacts),
            "maximum_penetration": float(contacts),
        },
        "independent_validation": {"valid": independent_valid},
        "uniform_scale_audit": {"valid": audit_valid},
    }
    return SimpleNamespace(
        particles=tuple(particles),
        success=success,
        report=report,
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
    assert result.report["uniform_scale_relaxation_attempts"] == []
    assert result.report["full_scale_solver_attempted"] is True
    assert result.report["full_scale_solver_succeeded"] is True
    assert result.report["terminal_scale_policy"] == "full_scale_first"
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
        lambda *args, **kwargs: _stage(
            "sqp", polished, False, final_metrics={"contact_count": 2}
        ),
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


def test_reusable_finish_does_not_hand_a_dense_residual_to_exact(monkeypatch) -> None:
    initial = (object(),)
    polished = (object(),)
    scaled = (object(),)
    monkeypatch.setattr(
        sqp_exact_finish,
        "evaluate_contacts",
        lambda *args, **kwargs: _evaluation(100),
    )
    monkeypatch.setattr(
        sqp_exact_finish,
        "finish_sqp",
        lambda *args, **kwargs: _stage(
            "sqp", polished, False, final_metrics={"contact_count": 100}
        ),
    )
    monkeypatch.setattr(
        sqp_exact_finish,
        "finish_exact",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("dense residual must not enter the local exact projector")
        ),
    )
    monkeypatch.setattr(
        sqp_exact_finish,
        "relax_uniform_scale",
        lambda population, *args, **kwargs: _relaxation(scaled, success=True),
    )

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
    assert result.report["exact_handoff"] is None
    assert result.report["post_exact_sqp"] is None
    assert result.report["exact_handoff_contact_limit"] == 16
    assert result.report["dense_exact_handoff_skipped"] is True
    assert result.report["full_scale_solver_succeeded"] is False
    assert [row["phase"] for row in result.trace] == [
        "sqp",
        "uniform_scale_relaxation",
    ]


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
        return _stage(
            f"sqp_{len(sqp_calls)}",
            population,
            False,
            final_metrics={"contact_count": 10},
        )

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
        return _relaxation(scaled, success=True)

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
    assert result.report["full_scale_solver_attempted"] is True
    assert not result.report["full_scale_solver_succeeded"]
    assert result.report["uniform_scale_relaxation"]["final_metrics"][
        "contact_count"
    ] == 0
    assert result.trace[-1]["phase"] == "uniform_scale_relaxation"
    assert result.trace[-1]["accepted"] is True
    assert result.trace[-1]["attempt_order"] == "after_full_scale_solver_exhaustion"
    assert [row["phase"] for row in result.trace].count(
        "uniform_scale_relaxation"
    ) == 1


def test_reusable_finish_can_accept_relaxed_scale_before_sqp(monkeypatch) -> None:
    initial = (object(),)
    scaled = (object(),)
    monkeypatch.setattr(
        sqp_exact_finish,
        "evaluate_contacts",
        lambda *args, **kwargs: _evaluation(21),
    )
    monkeypatch.setattr(
        sqp_exact_finish,
        "finish_sqp",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("SQP must be skipped after accepted early relaxation")
        ),
    )

    def fake_relax(population, *args, **kwargs):
        assert population == initial
        assert kwargs["scale"] == 0.999
        return _relaxation(scaled, success=True)

    monkeypatch.setattr(sqp_exact_finish, "relax_uniform_scale", fake_relax)
    result = finish_sqp_exact(
        initial,
        np.zeros(3),
        np.ones(3),
        tolerance=1.0e-9,
        clearance=0.0,
        worker_python="python",
        terminal_scale_policy="prefer_relaxed_0.999",
    )

    assert result.success
    assert result.particles == scaled
    assert result.final_uniform_scale == 0.999
    assert result.report["sqp"] is None
    assert result.report["full_scale_solver_attempted"] is False
    assert result.report["full_scale_solver_succeeded"] is False
    assert result.report["terminal_scale_policy"] == "prefer_relaxed_0.999"
    assert result.trace[0]["attempt_order"] == "before_full_scale_sqp"
    assert result.report["uniform_scale_relaxation_attempts"] == [
        {
            "attempt_order": "before_full_scale_sqp",
            "accepted": True,
            "evidence": result.report["uniform_scale_relaxation"],
        }
    ]


def test_preferred_relaxation_keeps_an_already_separated_full_scale_state(
    monkeypatch,
) -> None:
    particles = (object(),)
    monkeypatch.setattr(
        sqp_exact_finish,
        "evaluate_contacts",
        lambda *args, **kwargs: _evaluation(0),
    )
    monkeypatch.setattr(
        sqp_exact_finish,
        "relax_uniform_scale",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("a valid full-scale state must not be shrunk")
        ),
    )
    monkeypatch.setattr(
        sqp_exact_finish,
        "finish_sqp",
        lambda population, *args, **kwargs: _stage(
            "sqp",
            population,
            True,
            reason="already_separated",
            solver_reports=[],
        ),
    )

    result = finish_sqp_exact(
        particles,
        np.zeros(3),
        np.ones(3),
        tolerance=1.0e-9,
        clearance=0.0,
        worker_python="python",
        terminal_scale_policy="prefer_relaxed_0.999",
    )

    assert result.success
    assert result.particles == particles
    assert result.final_uniform_scale == 1.0
    assert result.report["sqp"]["reason"] == "already_separated"
    assert result.report["uniform_scale_relaxation_attempts"] == []


def test_reusable_finish_continues_full_scale_when_early_relaxation_fails(
    monkeypatch,
) -> None:
    particles = (object(),)
    monkeypatch.setattr(
        sqp_exact_finish,
        "evaluate_contacts",
        lambda *args, **kwargs: _evaluation(3),
    )
    failed_relaxation = _relaxation(particles, success=False, contacts=1)
    monkeypatch.setattr(
        sqp_exact_finish,
        "relax_uniform_scale",
        lambda *args, **kwargs: failed_relaxation,
    )
    calls = []

    def fake_sqp(population, *args, **kwargs):
        calls.append(tuple(population))
        return _stage("sqp", population, True)

    monkeypatch.setattr(sqp_exact_finish, "finish_sqp", fake_sqp)
    result = finish_sqp_exact(
        particles,
        np.zeros(3),
        np.ones(3),
        tolerance=1.0e-9,
        clearance=0.0,
        worker_python="python",
        terminal_scale_policy="prefer_relaxed_0.999",
    )

    assert calls == [particles]
    assert result.success
    assert result.final_uniform_scale == 1.0
    assert result.report["full_scale_solver_attempted"] is True
    assert result.report["terminal_scale_policy"] == "prefer_relaxed_0.999"
    assert result.report["uniform_scale_relaxation"] is None
    assert result.report["uniform_scale_relaxation_attempts"][0] == {
        "attempt_order": "before_full_scale_sqp",
        "accepted": False,
        "evidence": failed_relaxation.report,
    }
    assert [row["phase"] for row in result.trace] == [
        "uniform_scale_relaxation",
        "sqp",
    ]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("final_metrics", {"contact_count": 0}),
        ("independent_validation", {"valid": False}),
        ("uniform_scale_audit", {"valid": False}),
        ("uniform_scale", 0.998),
    ],
)
def test_reusable_finish_rejects_incomplete_early_scale_evidence(
    monkeypatch, field, value
) -> None:
    particles = (object(),)
    monkeypatch.setattr(
        sqp_exact_finish,
        "evaluate_contacts",
        lambda *args, **kwargs: _evaluation(2),
    )
    invalid = _relaxation((object(),), success=True)
    invalid.report[field] = value
    monkeypatch.setattr(
        sqp_exact_finish,
        "relax_uniform_scale",
        lambda *args, **kwargs: invalid,
    )
    sqp_calls = []

    def fake_sqp(population, *args, **kwargs):
        sqp_calls.append(tuple(population))
        return _stage("sqp", population, True)

    monkeypatch.setattr(sqp_exact_finish, "finish_sqp", fake_sqp)
    result = finish_sqp_exact(
        particles,
        np.zeros(3),
        np.ones(3),
        tolerance=1.0e-9,
        clearance=0.0,
        worker_python="python",
        terminal_scale_policy="prefer_relaxed_0.999",
    )

    assert sqp_calls == [particles]
    assert result.success
    assert result.final_uniform_scale == 1.0
    assert result.report["full_scale_solver_attempted"] is True
    assert result.report["uniform_scale_relaxation_attempts"][0][
        "accepted"
    ] is False


def test_reusable_finish_preserves_both_relaxation_attempts_during_fallback(
    monkeypatch,
) -> None:
    particles = (object(),)
    scaled = (object(),)
    calls = []
    monkeypatch.setattr(sqp_exact_finish, "MAX_ALTERNATING_CYCLES", 2)
    monkeypatch.setattr(
        sqp_exact_finish,
        "evaluate_contacts",
        lambda *args, **kwargs: _evaluation(20),
    )
    monkeypatch.setattr(
        sqp_exact_finish,
        "finish_sqp",
        lambda population, *args, **kwargs: _stage(
            "sqp", population, False, final_metrics={"contact_count": 10}
        ),
    )
    monkeypatch.setattr(
        sqp_exact_finish,
        "finish_exact",
        lambda population, *args, **kwargs: _stage(
            "exact", population, False, final_contacts=17
        ),
    )

    def fake_relax(population, *args, **kwargs):
        calls.append(tuple(population))
        return (
            _relaxation(population, success=False, contacts=1)
            if len(calls) == 1
            else _relaxation(scaled, success=True)
        )

    monkeypatch.setattr(sqp_exact_finish, "relax_uniform_scale", fake_relax)
    result = finish_sqp_exact(
        particles,
        np.zeros(3),
        np.ones(3),
        tolerance=1.0e-9,
        clearance=0.0,
        worker_python="python",
        terminal_scale_policy="prefer_relaxed_0.999",
    )

    assert result.success
    assert result.particles == scaled
    assert result.report["full_scale_solver_attempted"] is True
    assert result.report["full_scale_solver_succeeded"] is False
    assert [
        attempt["attempt_order"]
        for attempt in result.report["uniform_scale_relaxation_attempts"]
    ] == ["before_full_scale_sqp", "after_full_scale_solver_exhaustion"]
    assert [attempt["accepted"] for attempt in result.report[
        "uniform_scale_relaxation_attempts"
    ]] == [False, True]


def test_reusable_finish_does_not_claim_full_scale_success_when_all_paths_fail(
    monkeypatch,
) -> None:
    particles = (object(),)
    monkeypatch.setattr(sqp_exact_finish, "MAX_ALTERNATING_CYCLES", 2)
    monkeypatch.setattr(
        sqp_exact_finish,
        "evaluate_contacts",
        lambda *args, **kwargs: _evaluation(20),
    )
    monkeypatch.setattr(
        sqp_exact_finish,
        "finish_sqp",
        lambda population, *args, **kwargs: _stage(
            "sqp", population, False, final_metrics={"contact_count": 10}
        ),
    )
    monkeypatch.setattr(
        sqp_exact_finish,
        "finish_exact",
        lambda population, *args, **kwargs: _stage(
            "exact", population, False, final_contacts=17
        ),
    )
    monkeypatch.setattr(
        sqp_exact_finish,
        "relax_uniform_scale",
        lambda population, *args, **kwargs: _relaxation(
            population, success=False, contacts=1
        ),
    )
    result = finish_sqp_exact(
        particles,
        np.zeros(3),
        np.ones(3),
        tolerance=1.0e-9,
        clearance=0.0,
        worker_python="python",
    )

    assert result.success is False
    assert result.final_uniform_scale == 1.0
    assert result.report["full_scale_solver_attempted"] is True
    assert result.report["full_scale_solver_succeeded"] is False


def test_reusable_finish_rejects_non_string_policy_before_solver(monkeypatch) -> None:
    monkeypatch.setattr(
        sqp_exact_finish,
        "evaluate_contacts",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("invalid policy must fail before evaluation")
        ),
    )
    with pytest.raises(ValueError, match="terminal_scale_policy"):
        finish_sqp_exact(
            (object(),),
            np.zeros(3),
            np.ones(3),
            tolerance=1.0e-9,
            clearance=0.0,
            worker_python="python",
            terminal_scale_policy=[],
        )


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
        "uniform_scale_relaxation_attempts": [],
        "final_uniform_scale": 1.0,
        "full_scale_solver_attempted": True,
        "full_scale_solver_succeeded": True,
        "sqp_worker_executed": True,
        "terminal_scale_policy": "full_scale_first",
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
    assert report["full_scale_solver_attempted"] is True
    assert report["terminal_scale_policy"] == "full_scale_first"
    assert json.loads((output / "report.json").read_text())["sqp"] == {
        "solver": "mock"
    }
    assert json.loads((output / "trace.jsonl").read_text()) == {
        "phase": "sqp",
        "step": 0,
    }
    with np.load(output / "final_poses.npz") as payload:
        assert float(payload["uniform_scale"]) == 1.0
