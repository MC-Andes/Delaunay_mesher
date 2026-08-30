from __future__ import annotations

import numpy as np
import pytest

from external_postprocess.packing.base import FireSettings, RotationSettings
from external_postprocess.packing.contact import evaluate_contacts
from external_postprocess.packing.diagnostics import (
    assess_joint_progress,
    joint_plateau_detected,
)
from external_postprocess.packing.fire import (
    FireState,
    rotate_within_box,
    run_fire,
    update_fire_velocities,
)
from external_postprocess.placement import PlacedParticle


_FACETS = (
    (0, 4, 6, 2),
    (1, 3, 7, 5),
    (0, 1, 5, 4),
    (2, 6, 7, 3),
    (0, 2, 3, 1),
    (4, 5, 7, 6),
)


def _box_particle(
    particle_id: int,
    center: tuple[float, float, float],
    *,
    half_extents: tuple[float, float, float],
    angle: float = 0.0,
) -> PlacedParticle:
    half = np.asarray(half_extents, dtype=float)
    local = np.asarray(
        [
            (x, y, z)
            for x in (-half[0], half[0])
            for y in (-half[1], half[1])
            for z in (-half[2], half[2])
        ],
        dtype=float,
    )
    cosine, sine = np.cos(angle), np.sin(angle)
    orientation = np.array(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]]
    )
    center_array = np.asarray(center, dtype=float)
    vertices = local @ orientation.T + center_array
    volume = float(8.0 * np.prod(half))
    return PlacedParticle(
        particle_id=particle_id,
        class_id="angular-test",
        size_bin="angular-test",
        diameter=float(np.cbrt(6.0 * volume / np.pi)),
        target_measure=volume,
        elongated=True,
        target_aspect_ratio=float(max(half) / min(half)),
        center=center_array,
        orientation=orientation,
        vertices=vertices,
        facets=_FACETS,
        aspect_ratio=float(max(half) / min(half)),
        measure=volume,
    )


def test_joint_power_includes_torque_and_negative_total_resets_both_velocities():
    settings = FireSettings(dt_initial=0.1, dt_max=0.2)
    positive = FireState(
        np.array([[-0.2, 0.0, 0.0]]),
        0.1,
        settings.alpha_initial,
        angular_velocities=np.array([[0.0, 0.0, 1.0]]),
    )
    power = update_fire_velocities(
        positive,
        np.array([[1.0, 0.0, 0.0]]),
        np.ones(1),
        settings,
        np.array([[0.0, 0.0, 1.0]]),
        np.ones(1),
        np.array([2.0]),
    )
    # Antes de la mezcla FIRE: v_x=-0.1 y omega_z=1.1; por tanto, P=1.0.
    assert power == pytest.approx(1.0)
    assert positive.resets == 0

    negative = FireState(
        np.array([[1.0, 0.0, 0.0]]),
        0.1,
        settings.alpha_initial,
        angular_velocities=np.array([[0.0, 0.0, -3.0]]),
    )
    power = update_fire_velocities(
        negative,
        np.array([[1.0, 0.0, 0.0]]),
        np.ones(1),
        settings,
        np.array([[0.0, 0.0, 1.0]]),
        np.ones(1),
        np.array([0.5]),
    )
    assert power == pytest.approx(-1.8)
    assert negative.resets == 1
    np.testing.assert_array_equal(negative.velocities, np.zeros((1, 3)))
    np.testing.assert_array_equal(negative.angular_velocities, np.zeros((1, 3)))


def test_physical_torque_rotates_eccentric_contact_and_reduces_energy():
    lower = np.zeros(3)
    upper = np.full(3, 8.0)
    particles = (
        _box_particle(
            1, (3.0, 3.0, 3.0), half_extents=(0.9, 0.25, 0.2), angle=0.4
        ),
        _box_particle(
            2, (3.4, 3.5, 3.0), half_extents=(0.8, 0.3, 0.2)
        ),
    )
    initial = evaluate_contacts(particles, lower, upper, tolerance=1.0e-12)
    assert initial.maximum_torque > 0.0

    result = run_fire(
        particles,
        lower,
        upper,
        tolerance=1.0e-12,
        settings=FireSettings(
            max_steps=1,
            dt_initial=0.02,
            dt_max=0.02,
            max_displacement_fraction=0.001,
            max_rotation_per_step=0.01,
            switch_contact_fraction=0.0,
            switch_energy_fraction=0.0,
            switch_max_penetration_fraction=0.0,
            trace_interval=1,
        ),
        rotation_settings=RotationSettings(plateau_window=20),
    )

    assert result.report["angular_steps"] == 2
    assert result.evaluation.energy < initial.energy
    assert any(
        not np.allclose(before.orientation, after.orientation)
        for before, after in zip(particles, result.particles)
    )
    for particle in result.particles:
        np.testing.assert_allclose(
            particle.orientation.T @ particle.orientation, np.eye(3), atol=1.0e-14
        )
        assert np.linalg.det(particle.orientation) == pytest.approx(1.0, abs=1.0e-14)


def test_rotation_step_is_capped_and_wall_crossing_is_limited():
    lower = np.zeros(3)
    upper = np.full(3, 6.0)
    interior = _box_particle(
        1, (3.0, 3.0, 3.0), half_extents=(0.9, 0.2, 0.2)
    )
    rotated, applied = rotate_within_box(
        interior,
        np.array([0.0, 0.0, 0.8]),
        lower,
        upper,
        max_rotation=0.03,
        tolerance=1.0e-12,
    )
    assert np.linalg.norm(applied) == pytest.approx(0.03)
    np.testing.assert_allclose(
        rotated.orientation.T @ rotated.orientation, np.eye(3), atol=1.0e-14
    )

    touching = _box_particle(
        2, (0.9, 3.0, 3.0), half_extents=(0.9, 0.2, 0.2)
    )
    limited, wall_applied = rotate_within_box(
        touching,
        np.array([0.0, 0.0, 0.2]),
        lower,
        upper,
        max_rotation=0.2,
        tolerance=1.0e-12,
    )
    assert np.linalg.norm(wall_applied) < 0.2
    assert np.min(limited.vertices[:, 0]) >= -2.1e-12


def test_joint_plateau_requires_material_progress_without_regression():
    improving = [(10, 100.0, 0.5), (10, 90.0, 0.49)]
    assessment = assess_joint_progress(
        improving, window=2, relative_improvement=0.05
    )
    assert assessment.improved
    assert not assessment.plateau
    assert assessment.reason == "joint_progress:energy"

    masked_by_regression = [(10, 100.0, 0.5), (12, 80.0, 0.49)]
    assessment = assess_joint_progress(
        masked_by_regression, window=2, relative_improvement=0.05
    )
    assert assessment.improved
    assert not assessment.plateau
    assert assessment.excessive_regressions == ("contact_count",)

    fragmented_but_better = [(100, 100.0, 5.0), (110, 40.0, 2.0)]
    assessment = assess_joint_progress(
        fragmented_but_better, window=2, relative_improvement=0.05
    )
    assert assessment.improved
    assert not assessment.plateau
    assert "contact_churn" in assessment.reason

    stalled = [(10, 100.0, 0.5), (10, 98.0, 0.495)]
    assert joint_plateau_detected(
        stalled, window=2, relative_improvement=0.05
    )


def test_fire_handoff_requires_all_three_metrics_and_reports_histories():
    particles = (
        _box_particle(1, (2.0, 2.0, 2.0), half_extents=(0.4, 0.4, 0.4)),
        _box_particle(2, (2.5, 2.0, 2.0), half_extents=(0.4, 0.4, 0.4)),
    )
    result = run_fire(
        particles,
        np.zeros(3),
        np.full(3, 5.0),
        tolerance=1.0e-12,
        settings=FireSettings(
            max_steps=0,
            switch_contact_fraction=1.0,
            switch_energy_fraction=0.1,
            switch_max_penetration_fraction=0.1,
        ),
    )
    assert result.evaluation.contact_count <= result.report["handoff_contact_count"]
    assert not result.converged
    assert result.reason == "step_budget_exhausted"
    assert len(result.report["contact_count_history"]) == 1
    assert len(result.report["energy_history"]) == 1
    assert len(result.report["maximum_penetration_history"]) == 1
    assert result.report["sum_squared_penetration_history"][0] == pytest.approx(
        2.0 * result.report["energy_history"][0]
    )


def test_angular_settings_are_validated():
    with pytest.raises(ValueError, match="mobility"):
        FireSettings(angular_mobility_ratio_limit=0.9)
    with pytest.raises(ValueError, match="max_rotation_per_step"):
        FireSettings(max_rotation_per_step=0.0)
    with pytest.raises(ValueError, match="switch fractions"):
        FireSettings(switch_energy_fraction=1.1)
    with pytest.raises(ValueError, match="dt_min_fraction"):
        FireSettings(dt_min_fraction=0.0)


def test_fire_state_and_mobilities_reject_incompatible_or_nonpositive_values():
    with pytest.raises(ValueError, match="angular velocities"):
        FireState(
            np.zeros((1, 3)),
            0.1,
            0.1,
            angular_velocities=np.zeros((1, 1)),
        )
    state = FireState(np.zeros((1, 3)), 0.1, 0.1)
    with pytest.raises(ValueError, match="mobility"):
        update_fire_velocities(
            state,
            np.ones((1, 3)),
            np.zeros(1),
            FireSettings(),
        )


def test_repeated_resets_do_not_collapse_time_step_below_configured_floor():
    settings = FireSettings(dt_initial=0.1, dt_max=0.2, dt_min_fraction=0.02)
    state = FireState(np.ones((1, 3)), 0.1, settings.alpha_initial)
    for _ in range(20):
        state.velocities[:] = -1.0
        update_fire_velocities(state, np.ones((1, 3)), np.ones(1), settings)
    assert state.dt == pytest.approx(settings.dt_initial * settings.dt_min_fraction)
