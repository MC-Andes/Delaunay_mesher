from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
import pytest

import external_postprocess.packing.exact_finish as exact_finish_module
from external_postprocess.packing import (
    BlueNoiseSettings,
    BlueNoiseFireSettings,
    DiagnosticTrace,
    ExactFinishSettings,
    FireSettings,
    FireState,
    RotationSettings,
    StepMetrics,
    available_backends,
    deterministic_rotation_search,
    evaluate_contacts,
    finish_exact,
    get_backend,
    independent_validate_exact,
    precondition_centers,
    rotate_particle,
    run_fire,
    solve_packing,
    update_fire_velocities,
    write_trace_csv,
    write_trace_json,
)
from external_postprocess.packing.contact import candidate_pairs, translate_within_box
from external_postprocess.placement import PlacementSettings, PlacedParticle, sat_overlap
from external_postprocess.shape_generation import generate_shapes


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
    half_extents: tuple[float, float, float] = (0.4, 0.4, 0.4),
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
    orientation = np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])
    center_array = np.asarray(center, dtype=float)
    vertices = local @ orientation.T + center_array
    volume = float(8.0 * np.prod(half))
    return PlacedParticle(
        particle_id=particle_id,
        class_id="test",
        size_bin="test",
        diameter=float(np.cbrt(6.0 * volume / np.pi)),
        target_measure=volume,
        elongated=False,
        target_aspect_ratio=None,
        center=center_array,
        orientation=orientation,
        vertices=vertices,
        facets=_FACETS,
        aspect_ratio=float(max(half) / min(half)),
        measure=volume,
    )


def _generated_particles(count: int = 6):
    samples = [
        {
            "particle_id": index + 1,
            "diameter": 1.0,
            "target_aspect_ratio": 1.1,
            "elongated": False,
        }
        for index in range(count)
    ]
    return generate_shapes(samples, 3, 1234, face_count_range=(6, 6))


def test_contact_forces_are_equal_opposite_and_wall_force_is_inward():
    first = _box_particle(1, (2.0, 2.0, 2.0))
    second = _box_particle(2, (2.5, 2.0, 2.0))
    evaluation = evaluate_contacts((first, second), np.zeros(3), np.full(3, 5.0), tolerance=1.0e-12)
    assert evaluation.contact_count == 1
    assert evaluation.energy > 0.0
    np.testing.assert_allclose(evaluation.forces[0], -evaluation.forces[1], atol=1.0e-14)

    outside = _box_particle(3, (0.2, 2.0, 2.0))
    wall = evaluate_contacts((outside,), np.zeros(3), np.full(3, 5.0), tolerance=1.0e-12)
    assert wall.wall_contact_count == 1
    assert wall.forces[0, 0] > 0.0


def test_wall_limited_translation_preserves_requested_direction():
    particle = _box_particle(1, (4.5, 2.0, 2.0))
    requested = np.array([0.5, 0.5, 0.0])
    moved, applied = translate_within_box(particle, requested, np.zeros(3), np.full(3, 5.0))
    np.testing.assert_allclose(applied, [0.1, 0.1, 0.0], atol=1.0e-14)
    np.testing.assert_allclose(applied[0] * requested[1], applied[1] * requested[0], atol=1.0e-14)
    assert np.max(moved.vertices[:, 0]) <= 5.0


def test_broadphase_contains_every_exhaustive_sat_overlap():
    particles = (
        _box_particle(1, (1.0, 1.0, 1.0)),
        _box_particle(2, (1.5, 1.0, 1.0)),
        _box_particle(3, (3.0, 3.0, 3.0)),
        _box_particle(4, (3.3, 3.2, 3.0)),
        _box_particle(5, (5.0, 1.0, 1.0)),
    )
    broad = set(candidate_pairs(particles, 1.0e-12))
    exhaustive = {
        (first, second)
        for first in range(len(particles))
        for second in range(first + 1, len(particles))
        if sat_overlap(particles[first], particles[second], tolerance=1.0e-12)
    }
    assert exhaustive
    assert exhaustive <= broad


def test_fire_resets_for_nonpositive_power_and_decreases_contact_energy():
    settings = FireSettings(max_steps=100, switch_contact_fraction=0.0, trace_interval=1)
    state = FireState(np.array([[-10.0, 0.0, 0.0]]), settings.dt_initial, settings.alpha_initial)
    power = update_fire_velocities(state, np.array([[1.0, 0.0, 0.0]]), np.ones(1), settings)
    assert power < 0.0
    assert state.resets == 1
    np.testing.assert_array_equal(state.velocities, np.zeros((1, 3)))

    population = (
        _box_particle(1, (2.0, 2.0, 2.0)),
        _box_particle(2, (2.5, 2.0, 2.0)),
    )
    result = run_fire(
        population,
        np.zeros(3),
        np.full(3, 5.0),
        tolerance=1.0e-12,
        settings=settings,
        rotation_settings=RotationSettings(plateau_window=20, candidate_count=2),
    )
    assert result.evaluation.energy < result.trace.records[0].energy
    assert result.evaluation.contact_count == 0


def test_blue_noise_is_seed_deterministic_and_contained():
    particles = _generated_particles(8)
    settings = BlueNoiseSettings(
        growth_steps=4,
        relaxation_steps_per_growth=4,
        final_relaxation_steps=8,
        candidate_count=8,
    )
    first = precondition_centers(particles, (6.0, 6.0, 6.0), 99, settings)
    second = precondition_centers(particles, (6.0, 6.0, 6.0), 99, settings)
    np.testing.assert_array_equal(first.centers, second.centers)
    radii = np.full(len(particles), 0.5)
    assert np.all(first.centers >= radii[:, None])
    assert np.all(first.centers <= 6.0 - radii[:, None])


def test_advanced_settings_reject_bool_nonfinite_and_duplicate_aliases():
    with pytest.raises(ValueError, match="max_steps must be an integer"):
        FireSettings(max_steps=True)
    with pytest.raises(ValueError, match="stiffness must be a finite"):
        FireSettings(stiffness=float("nan"))
    with pytest.raises(ValueError, match="max_displacement_fraction must be a finite"):
        BlueNoiseSettings(max_displacement_fraction=float("inf"))
    with pytest.raises(ValueError, match="max_sweeps must be an integer"):
        ExactFinishSettings(max_sweeps=False)
    with pytest.raises(ValueError, match="duplicate.*rotations"):
        BlueNoiseFireSettings.from_mapping({"rotation": {}, "rotations": {}})


def test_rotation_preserves_orthogonality_and_plateau_search_reduces_energy():
    first = _box_particle(1, (2.0, 2.0, 2.0), half_extents=(0.8, 0.2, 0.2), angle=0.2)
    second = _box_particle(2, (2.0, 2.5, 2.0), half_extents=(0.8, 0.2, 0.2))
    rotated = rotate_particle(first, np.array([1.0, 2.0, 3.0]), 0.15)
    np.testing.assert_allclose(rotated.orientation.T @ rotated.orientation, np.eye(3), atol=1.0e-14)
    np.testing.assert_allclose(np.linalg.det(rotated.orientation), 1.0, atol=1.0e-14)

    population = (first, second)
    evaluation = evaluate_contacts(population, np.zeros(3), np.full(3, 5.0), tolerance=1.0e-12)
    search = deterministic_rotation_search(
        population,
        evaluation,
        np.zeros(3),
        np.full(3, 5.0),
        angle=0.1,
        tolerance=1.0e-12,
        clearance=0.0,
        stiffness=1.0,
        settings=RotationSettings(candidate_count=2, initial_angle=0.1, minimum_angle=0.01),
    )
    assert search.accepted_count >= 1
    assert search.energy_after < search.energy_before


def test_exact_finish_removes_overlap_and_rebuild_validation_accepts():
    population = (
        _box_particle(1, (2.0, 2.0, 2.0)),
        _box_particle(2, (2.5, 2.0, 2.0)),
    )
    result = finish_exact(
        population,
        np.zeros(3),
        np.full(3, 5.0),
        tolerance=1.0e-12,
        settings=ExactFinishSettings(max_sweeps=50, trace_interval=1),
    )
    assert result.success
    assert result.report["final_contacts"] == 0
    assert result.validation.report["independent_sat_rebuild"]
    assert result.validation.report["independent_sat_cache_rebuilt_from_raw"]
    assert result.validation.report["independent_pair_enumeration"] == "all_combinations"
    assert independent_validate_exact(
        result.particles, np.zeros(3), np.full(3, 5.0), tolerance=1.0e-12
    ).valid


def test_exact_finish_hands_a_large_plateau_back_before_sweep_budget(monkeypatch):
    population = (
        _box_particle(1, (2.0, 2.0, 2.0)),
        _box_particle(2, (2.5, 2.0, 2.0)),
    )
    bounds = (np.zeros(3), np.full(3, 5.0))
    stalled = evaluate_contacts(population, *bounds, tolerance=1.0e-12)
    assert stalled.contact_count > 0
    monkeypatch.setattr(
        exact_finish_module,
        "evaluate_contacts",
        lambda *args, **kwargs: stalled,
    )
    monkeypatch.setattr(exact_finish_module, "candidate_pairs", lambda *args, **kwargs: ())

    result = finish_exact(
        population,
        *bounds,
        tolerance=1.0e-12,
        settings=ExactFinishSettings(
            max_sweeps=100,
            plateau_window=3,
            max_local_contacts=0,
            trace_interval=10,
        ),
    )

    assert not result.success
    assert result.sweeps_used == 3
    assert result.report["reason"] == "contact_plateau"
    assert result.report["sweeps_used"] == 3
    assert result.trace.records[-1].step == 3


def test_exact_finish_does_not_call_decreasing_energy_a_contact_plateau(monkeypatch):
    population = (
        _box_particle(1, (2.0, 2.0, 2.0)),
        _box_particle(2, (2.5, 2.0, 2.0)),
    )
    bounds = (np.zeros(3), np.full(3, 5.0))
    stalled = evaluate_contacts(population, *bounds, tolerance=1.0e-12)
    evaluations = iter(
        replace(
            stalled,
            energy=stalled.energy * factor,
            maximum_penetration=stalled.maximum_penetration * factor,
        )
        for factor in (1.0, 0.8, 0.6, 0.4, 0.2)
    )
    monkeypatch.setattr(
        exact_finish_module,
        "evaluate_contacts",
        lambda *args, **kwargs: next(evaluations),
    )
    monkeypatch.setattr(exact_finish_module, "candidate_pairs", lambda *args, **kwargs: ())

    result = finish_exact(
        population,
        *bounds,
        tolerance=1.0e-12,
        settings=ExactFinishSettings(
            max_sweeps=4,
            plateau_window=3,
            max_local_contacts=0,
        ),
    )

    assert not result.success
    assert result.sweeps_used == 4
    assert result.report["reason"] == "sweep_budget_exhausted"


def test_independent_validation_rejects_nonfinite_pose_and_wrong_measure():
    valid = _box_particle(1, (2.0, 2.0, 2.0))
    bad_pose = replace(valid, center=np.array([np.nan, 2.0, 2.0]))
    bad_measure = replace(valid, particle_id=2, measure=valid.measure * 0.9)
    validation = independent_validate_exact(
        (bad_pose, bad_measure),
        np.zeros(3),
        np.full(3, 5.0),
        tolerance=1.0e-12,
    )
    assert not validation.valid
    assert validation.report["non_finite_indices"] == [0]
    assert validation.report["inconsistent_measure_indices"] == [1]


def test_diagnostics_serialize_to_json_and_csv(tmp_path):
    trace = DiagnosticTrace(
        [StepMetrics("fire", 0, 2, 0.5, 0.3), StepMetrics("fire", 1, 0, 0.0, 0.0)]
    )
    json_path = write_trace_json(tmp_path / "trace.json", trace, seed=np.int64(7))
    csv_path = write_trace_csv(tmp_path / "trace.csv", trace)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["metadata"]["seed"] == 7
    assert payload["summary"]["record_count"] == 2
    assert csv_path.read_text(encoding="utf-8").count("\n") == 3


def test_dispatcher_exposes_legacy_and_runs_new_backend_end_to_end():
    assert available_backends() == (
        "legacy_growth",
        "irregular_slot_2d",
        "blue_noise_fire",
        "pybullet_sqp_exact",
    )
    assert get_backend("legacy_growth").name == "legacy_growth"
    assert get_backend("fire").name == "blue_noise_fire"
    particles = _generated_particles(4)
    result = solve_packing(
        particles,
        (6.0, 6.0, 6.0),
        17,
        PlacementSettings(max_restarts=0, tolerance=1.0e-10),
        backend="blue_noise_fire",
        backend_settings={
            "blue_noise": {
                "growth_steps": 3,
                "relaxation_steps_per_growth": 3,
                "final_relaxation_steps": 5,
                "candidate_count": 6,
            },
            "fire": {"max_steps": 30, "trace_interval": 1},
            "exact_finish": {"max_sweeps": 30, "trace_interval": 1},
        },
    )
    assert result.report["success"]
    assert result.report["backend"] == "blue_noise_fire"
    assert result.report["initial_scale"] == result.report["final_scale"] == 1.0
    assert result.report["final_contacts"] == 0
    assert set(result.report["timings"]) == {"blue_noise", "fire", "exact_finish", "total"}
