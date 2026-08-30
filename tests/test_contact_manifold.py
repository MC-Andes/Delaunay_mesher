from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from external_postprocess.packing import contact as contact_module
from external_postprocess.packing.contact import (
    evaluate_contacts,
    local_energy_for_candidate,
    pair_contact,
)
from external_postprocess.packing.rotations import rotate_particle
from external_postprocess.placement import PlacedParticle, _penetration_axis


_FACETS = (
    (0, 4, 6, 2),
    (1, 3, 7, 5),
    (0, 1, 5, 4),
    (2, 6, 7, 3),
    (0, 2, 3, 1),
    (4, 5, 7, 6),
)


def _box(
    particle_id: int,
    center: tuple[float, float, float],
    half_extents: tuple[float, float, float] = (0.4, 0.4, 0.4),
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
    center_array = np.asarray(center, dtype=float)
    vertices = local + center_array
    measure = float(8.0 * np.prod(half))
    return PlacedParticle(
        particle_id=particle_id,
        class_id="test",
        size_bin="test",
        diameter=float(np.cbrt(6.0 * measure / np.pi)),
        target_measure=measure,
        elongated=False,
        target_aspect_ratio=None,
        center=center_array,
        orientation=np.eye(3),
        vertices=vertices,
        facets=_FACETS,
        aspect_ratio=float(max(half) / min(half)),
        measure=measure,
    )


def _rigid_transform(
    particle: PlacedParticle, rotation: np.ndarray, translation: np.ndarray
) -> PlacedParticle:
    return PlacedParticle(
        particle_id=particle.particle_id,
        class_id=particle.class_id,
        size_bin=particle.size_bin,
        diameter=particle.diameter,
        target_measure=particle.target_measure,
        elongated=particle.elongated,
        target_aspect_ratio=particle.target_aspect_ratio,
        center=rotation @ particle.center + translation,
        orientation=rotation @ particle.orientation,
        vertices=particle.vertices @ rotation.T + translation,
        facets=particle.facets,
        aspect_ratio=particle.aspect_ratio,
        measure=particle.measure,
    )


def _square(particle_id: int, center: tuple[float, float]) -> PlacedParticle:
    center_array = np.asarray(center, dtype=float)
    vertices = np.asarray(
        [(-0.4, -0.4), (0.4, -0.4), (0.4, 0.4), (-0.4, 0.4)],
        dtype=float,
    ) + center_array
    return PlacedParticle(
        particle_id=particle_id,
        class_id="test",
        size_bin="test",
        diameter=1.0,
        target_measure=0.64,
        elongated=False,
        target_aspect_ratio=None,
        center=center_array,
        orientation=0.0,
        vertices=vertices,
        facets=(),
        aspect_ratio=1.0,
        measure=0.64,
    )


def _legacy_all_axes_penetration(first, second, tolerance, clearance):
    if (
        float(np.linalg.norm(second._sat_center - first._sat_center))
        >= first._sat_radius + second._sat_radius + clearance + tolerance
    ):
        return None
    edge_axes = np.cross(
        first._sat_edge_vectors[:, None, :],
        second._sat_edge_vectors[None, :, :],
    ).reshape(-1, 3)
    candidates = np.vstack(
        (first._sat_face_axes, second._sat_face_axes, edge_axes)
    )
    norms = np.linalg.norm(candidates, axis=1)
    usable = norms > max(64.0 * np.finfo(float).eps, tolerance * 1.0e-3)
    if not np.any(usable):
        return None
    axes = candidates[usable] / norms[usable, None]
    projection_first = np.einsum(
        "ij,kj->ik", first.vertices, axes, optimize=False
    )
    projection_second = np.einsum(
        "ij,kj->ik", second.vertices, axes, optimize=False
    )
    negative = np.max(projection_first, axis=0) - np.min(
        projection_second, axis=0
    ) + clearance
    positive = np.max(projection_second, axis=0) - np.min(
        projection_first, axis=0
    ) + clearance
    depths = np.minimum(negative, positive)
    if np.any(depths <= tolerance):
        return None
    index = int(np.argmin(depths))
    axis = axes[index]
    if positive[index] < negative[index]:
        axis = -axis
    return axis, float(depths[index])


def test_progressive_face_then_edge_sat_matches_legacy_all_axes_order():
    rng = np.random.default_rng(20260828)
    first_base = _box(1, (0.0, 0.0, 0.0), (0.47, 0.31, 0.23))
    second_base = _box(2, (0.0, 0.0, 0.0), (0.41, 0.36, 0.19))

    def random_rotation():
        matrix, triangular = np.linalg.qr(rng.normal(size=(3, 3)))
        matrix *= np.sign(np.diag(triangular))[None, :]
        if np.linalg.det(matrix) < 0.0:
            matrix[:, 0] *= -1.0
        return matrix

    for _ in range(250):
        first = _rigid_transform(
            first_base, random_rotation(), rng.uniform(-0.2, 0.2, 3)
        )
        second = _rigid_transform(
            second_base, random_rotation(), rng.uniform(-1.4, 1.4, 3)
        )
        expected = _legacy_all_axes_penetration(first, second, 1.0e-12, 0.0)
        actual = _penetration_axis(first, second, 1.0e-12, 0.0)
        assert (actual is None) is (expected is None)
        if expected is not None:
            np.testing.assert_array_equal(actual[0], expected[0])
            assert actual[1] == expected[1]


def test_face_witnesses_use_support_features_and_common_tangent_point():
    first = _box(1, (2.0, 2.0, 2.0))
    second = _box(2, (2.5, 2.2, 2.0))

    contact = pair_contact(0, 1, (first, second), tolerance=1.0e-12)

    assert contact is not None
    np.testing.assert_allclose(contact.axis, [1.0, 0.0, 0.0], atol=1.0e-13)
    np.testing.assert_allclose(contact.point_first, [2.4, 2.1, 2.0], atol=1.0e-13)
    np.testing.assert_allclose(contact.point_second, [2.1, 2.1, 2.0], atol=1.0e-13)
    np.testing.assert_allclose(
        contact.point_first - np.dot(contact.point_first, contact.axis) * contact.axis,
        contact.point_second - np.dot(contact.point_second, contact.axis) * contact.axis,
        atol=1.0e-13,
    )
    assert not any(np.allclose(contact.point_first, vertex) for vertex in first.vertices)
    np.testing.assert_allclose(
        contact.point, 0.5 * (contact.point_first + contact.point_second)
    )


def test_central_face_contact_has_zero_torque_and_equal_opposite_forces():
    particles = (_box(1, (2.0, 2.0, 2.0)), _box(2, (2.5, 2.0, 2.0)))

    evaluation = evaluate_contacts(
        particles, np.zeros(3), np.full(3, 5.0), tolerance=1.0e-12
    )

    np.testing.assert_allclose(evaluation.forces[0], -evaluation.forces[1])
    np.testing.assert_allclose(evaluation.torques, np.zeros((2, 3)), atol=1.0e-14)
    assert evaluation.maximum_torque <= 1.0e-14


def test_eccentric_contact_has_nonzero_opposite_physical_moments():
    # Se mantiene fija la geometría de colisión, pero ambos centros físicos de
    # rotación se ubican bajo la línea común de contacto. Las fuerzas normales
    # opuestas producen así momentos no nulos con signos opuestos.
    first = replace(_box(1, (2.0, 2.0, 2.0)), center=np.array([2.0, 1.75, 2.0]))
    second = replace(_box(2, (2.5, 2.0, 2.0)), center=np.array([2.5, 1.75, 2.0]))

    evaluation = evaluate_contacts(
        (first, second), np.zeros(3), np.full(3, 5.0), tolerance=1.0e-12
    )
    contact = evaluation.contacts[0]

    assert evaluation.maximum_torque > 0.0
    np.testing.assert_allclose(evaluation.torques[0], -evaluation.torques[1])
    np.testing.assert_allclose(
        evaluation.torques[0],
        np.cross(contact.point_first - first.center, evaluation.forces[0]),
    )
    np.testing.assert_allclose(
        evaluation.torques[1],
        np.cross(contact.point_second - second.center, evaluation.forces[1]),
    )


def test_pair_force_and_torque_have_zero_total_moment_about_common_origin():
    particles = (_box(1, (2.0, 2.0, 2.0)), _box(2, (2.5, 2.2, 2.0)))
    evaluation = evaluate_contacts(
        particles, np.zeros(3), np.full(3, 5.0), tolerance=1.0e-12
    )

    total_moment = sum(
        (
            np.cross(particle.center, force) + torque
            for particle, force, torque in zip(
                particles, evaluation.forces, evaluation.torques
            )
        ),
        start=np.zeros(3),
    )
    np.testing.assert_allclose(total_moment, np.zeros(3), atol=1.0e-14)


def test_contact_torque_matches_negative_rotational_energy_derivative():
    first = _box(1, (2.0, 2.0, 2.0))
    second = _box(2, (2.5, 2.2, 2.0))
    bounds = (np.zeros(3), np.full(3, 5.0))
    evaluation = evaluate_contacts(
        (first, second), *bounds, tolerance=1.0e-12
    )
    step = 1.0e-7
    plus = rotate_particle(first, np.array([0.0, 0.0, 1.0]), step)
    minus = rotate_particle(first, np.array([0.0, 0.0, 1.0]), -step)
    energy_plus = evaluate_contacts(
        (plus, second), *bounds, tolerance=1.0e-12
    ).energy
    energy_minus = evaluate_contacts(
        (minus, second), *bounds, tolerance=1.0e-12
    ).energy
    derivative = (energy_plus - energy_minus) / (2.0 * step)

    assert derivative == pytest.approx(-evaluation.torques[0, 2], rel=2.0e-6)


def test_witness_force_and_torque_are_rigid_transform_covariant():
    particles = (
        _box(1, (0.0, 0.0, 0.0), (0.45, 0.35, 0.3)),
        _box(2, (0.55, 0.1, 0.0), (0.45, 0.35, 0.3)),
    )
    original = evaluate_contacts(
        particles, np.full(3, -5.0), np.full(3, 5.0), tolerance=1.0e-12
    )
    angle = 0.37
    rotation = np.asarray(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    translation = np.asarray([1.1, -0.7, 0.9])
    transformed_particles = tuple(
        _rigid_transform(particle, rotation, translation) for particle in particles
    )
    transformed = evaluate_contacts(
        transformed_particles,
        np.full(3, -5.0),
        np.full(3, 5.0),
        tolerance=1.0e-12,
    )

    np.testing.assert_allclose(
        transformed.contacts[0].point_first,
        rotation @ original.contacts[0].point_first + translation,
        atol=2.0e-13,
    )
    np.testing.assert_allclose(
        transformed.contacts[0].point_second,
        rotation @ original.contacts[0].point_second + translation,
        atol=2.0e-13,
    )
    np.testing.assert_allclose(transformed.forces, original.forces @ rotation.T, atol=2.0e-13)
    np.testing.assert_allclose(transformed.torques, original.torques @ rotation.T, atol=2.0e-13)


def test_wall_witness_and_moment_use_particle_surface_point():
    particle = replace(
        _box(1, (0.2, 2.0, 2.0)), center=np.array([0.2, 1.75, 2.0])
    )
    evaluation = evaluate_contacts(
        (particle,), np.zeros(3), np.full(3, 5.0), tolerance=1.0e-12
    )
    contact = evaluation.contacts[0]

    assert contact.kind == "wall_lower"
    np.testing.assert_allclose(contact.point_first, [-0.2, 2.0, 2.0])
    np.testing.assert_allclose(contact.point_second, [0.0, 2.0, 2.0])
    np.testing.assert_allclose(
        evaluation.torques[0],
        np.cross(contact.point_first - particle.center, evaluation.forces[0]),
    )


def test_contact_manifold_is_finite_and_bitwise_deterministic():
    particles = (
        _box(1, (2.0, 2.0, 2.0), (0.45, 0.35, 0.3)),
        _box(2, (2.55, 2.1, 2.05), (0.45, 0.35, 0.3)),
    )
    first = evaluate_contacts(
        particles, np.zeros(3), np.full(3, 5.0), tolerance=1.0e-12
    )
    second = evaluate_contacts(
        particles, np.zeros(3), np.full(3, 5.0), tolerance=1.0e-12
    )

    for contact in first.contacts:
        assert np.all(np.isfinite(contact.point_first))
        assert np.all(np.isfinite(contact.point_second))
    assert np.all(np.isfinite(first.torques))
    assert np.isfinite(first.maximum_torque)
    np.testing.assert_array_equal(first.forces, second.forces)
    np.testing.assert_array_equal(first.torques, second.torques)
    np.testing.assert_array_equal(
        first.contacts[0].point_first, second.contacts[0].point_first
    )
    np.testing.assert_array_equal(
        first.contacts[0].point_second, second.contacts[0].point_second
    )


def test_two_dimensional_torque_is_a_signed_scalar_column():
    particles = (_square(1, (2.0, 2.0)), _square(2, (2.5, 2.2)))
    evaluation = evaluate_contacts(
        particles, np.zeros(2), np.full(2, 5.0), tolerance=1.0e-12
    )
    contact = evaluation.contacts[0]

    assert evaluation.torques.shape == (2, 1)
    lever = contact.point_first - particles[0].center
    expected = lever[0] * evaluation.forces[0, 1] - lever[1] * evaluation.forces[0, 0]
    np.testing.assert_allclose(evaluation.torques[0, 0], expected)


def test_local_candidate_energy_aabb_cache_preserves_sat_and_skips_far_pairs(
    monkeypatch: pytest.MonkeyPatch,
):
    particles = (
        _box(1, (2.0, 2.0, 2.0)),
        _box(2, (2.6, 2.0, 2.0)),
        _box(3, (20.0, 20.0, 20.0)),
    )
    minimums = np.asarray([np.min(item.vertices, axis=0) for item in particles])
    maximums = np.asarray([np.max(item.vertices, axis=0) for item in particles])
    calls: list[int] = []
    original = contact_module._placement_penetration_axis

    def counted(first, second, tolerance, clearance):
        calls.append(int(second.particle_id))
        return original(first, second, tolerance, clearance)

    monkeypatch.setattr(contact_module, "_placement_penetration_axis", counted)
    cached = local_energy_for_candidate(
        0,
        particles[0],
        particles,
        np.full(3, -100.0),
        np.full(3, 100.0),
        tolerance=1.0e-12,
        aabb_minimums=minimums,
        aabb_maximums=maximums,
    )

    assert calls == [2]
    assert cached[1] == 1
    assert cached[0] > 0.0
    assert cached[2] > 0.0


def test_local_candidate_energy_cached_and_computed_bounds_are_identical():
    particles = (
        _box(1, (2.0, 2.0, 2.0)),
        _box(2, (2.6, 2.0, 2.0)),
        _box(3, (4.0, 4.0, 4.0)),
    )
    bounds = (np.zeros(3), np.full(3, 6.0))
    computed = local_energy_for_candidate(
        0, particles[0], particles, *bounds, tolerance=1.0e-12
    )
    cached = local_energy_for_candidate(
        0,
        particles[0],
        particles,
        *bounds,
        tolerance=1.0e-12,
        aabb_minimums=np.asarray(
            [np.min(item.vertices, axis=0) for item in particles]
        ),
        aabb_maximums=np.asarray(
            [np.max(item.vertices, axis=0) for item in particles]
        ),
    )

    assert cached == computed
