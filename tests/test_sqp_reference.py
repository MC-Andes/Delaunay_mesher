from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from external_postprocess.packing import sqp_exact_finish
from external_postprocess.packing.sqp_reference import (
    RESIDUAL_ROTATION_CONTACT_LIMIT,
    RESIDUAL_ROTATION_SETTINGS,
    _residual_rotation_escape,
    load_frozen_case_pose,
)
from external_postprocess.placement import PlacedParticle


def _evaluation(contacts: int, energy: float) -> SimpleNamespace:
    return SimpleNamespace(
        contact_count=contacts,
        wall_contact_count=0,
        energy=energy,
        maximum_penetration=energy,
    )


def test_residual_rotation_branch_cannot_capture_dense_gate_c_state() -> None:
    assert RESIDUAL_ROTATION_CONTACT_LIMIT == 16
    assert 84 > RESIDUAL_ROTATION_CONTACT_LIMIT


def test_residual_rotation_escape_stops_after_exact_zero(monkeypatch) -> None:
    particles = (object(), object())
    evaluations = iter((_evaluation(2, 1.0), _evaluation(0, 0.0)))
    calls: list[float] = []

    monkeypatch.setattr(
        sqp_exact_finish,
        "evaluate_contacts",
        lambda *args, **kwargs: next(evaluations),
    )

    def fake_rotation(population, evaluation, *args, angle, **kwargs):
        calls.append(angle)
        return SimpleNamespace(
            particles=tuple(population),
            report={
                "accepted_count": 2,
                "accepted_indices": [0, 1],
                "attempted_count": 4,
                "angle": angle,
            },
        )

    monkeypatch.setattr(
        sqp_exact_finish, "deterministic_rotation_search", fake_rotation
    )
    result, reports = _residual_rotation_escape(
        particles,
        np.zeros(3),
        np.ones(3),
        tolerance=1.0e-9,
        clearance=0.0,
    )

    assert result == particles
    assert calls == [RESIDUAL_ROTATION_SETTINGS.initial_angle]
    assert len(reports) == 1
    assert reports[0]["before_metrics"]["contact_count"] == 2
    assert reports[0]["after_metrics"]["contact_count"] == 0


def test_residual_rotation_escape_uses_bounded_halving_schedule(monkeypatch) -> None:
    particles = (object(),)
    calls: list[float] = []
    monkeypatch.setattr(
        sqp_exact_finish,
        "evaluate_contacts",
        lambda *args, **kwargs: _evaluation(1, 1.0),
    )

    def fake_rotation(population, evaluation, *args, angle, **kwargs):
        calls.append(angle)
        return SimpleNamespace(
            particles=tuple(population),
            report={
                "accepted_count": 0,
                "accepted_indices": [],
                "attempted_count": 1,
                "angle": angle,
            },
        )

    monkeypatch.setattr(
        sqp_exact_finish, "deterministic_rotation_search", fake_rotation
    )
    _, reports = _residual_rotation_escape(
        particles,
        np.zeros(3),
        np.ones(3),
        tolerance=1.0e-9,
        clearance=0.0,
    )

    assert calls == [0.08, 0.04, 0.02, 0.01, 0.005, 0.0025]
    assert len(reports) == len(calls)


def test_frozen_pose_persists_and_reconstructs_the_relaxed_uniform_scale(
    tmp_path, monkeypatch
) -> None:
    center = np.asarray([1.0, 1.0, 1.0])
    local = np.asarray(
        [(x, y, z) for x in (-0.4, 0.4) for y in (-0.4, 0.4) for z in (-0.4, 0.4)],
        dtype=float,
    )
    facets = (
        (0, 4, 6, 2),
        (1, 3, 7, 5),
        (0, 1, 5, 4),
        (2, 6, 7, 3),
        (0, 2, 3, 1),
        (4, 5, 7, 6),
    )
    source = PlacedParticle(
        particle_id=1,
        class_id="test",
        size_bin="test",
        diameter=0.8,
        target_measure=0.8**3,
        elongated=False,
        target_aspect_ratio=None,
        center=center,
        orientation=np.eye(3),
        vertices=center + local,
        facets=facets,
        aspect_ratio=1.0,
        measure=0.8**3,
    )
    reconstructed = SimpleNamespace(
        config=SimpleNamespace(dimension=3),
        particles=(source,),
    )
    monkeypatch.setattr(
        "external_postprocess.packing_benchmark.reconstruct_case",
        lambda config, case: reconstructed,
    )
    pose = tmp_path / "final_poses.npz"
    np.savez_compressed(
        pose,
        particle_ids=np.asarray(["1"]),
        centers=np.asarray([center]),
        orientations=np.asarray([np.eye(3)]),
        uniform_scale=np.asarray(0.999),
    )

    _, population = load_frozen_case_pose("config.json", "case", pose)

    assert population[0].diameter == source.diameter * 0.999
    assert population[0].measure == source.measure * 0.999**3
    assert np.allclose(
        population[0].vertices - population[0].center,
        0.999 * local,
        rtol=0.0,
        atol=2.0e-15,
    )
