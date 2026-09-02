from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from external_postprocess.packing.scale_relaxation import (
    RELAXED_UNIFORM_SCALE,
    audit_uniform_similarity_after_solver,
    audit_uniform_scale,
    relax_uniform_scale,
    scale_particles_uniformly,
)
from external_postprocess.packing.contact import translate_particle
from external_postprocess.packing.rotations import rotate_particle
from external_postprocess.packing_benchmark import (
    PackingBenchmarkError,
    _validate_particle_preservation,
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


def _cube(particle_id: int, center: tuple[float, float, float]) -> PlacedParticle:
    center_array = np.asarray(center, dtype=float)
    local = np.asarray(
        [(x, y, z) for x in (-0.4, 0.4) for y in (-0.4, 0.4) for z in (-0.4, 0.4)],
        dtype=float,
    )
    measure = 0.8**3
    return PlacedParticle(
        particle_id=particle_id,
        class_id="test",
        size_bin="test",
        diameter=0.8,
        target_measure=measure,
        elongated=False,
        target_aspect_ratio=None,
        center=center_array,
        orientation=np.eye(3),
        vertices=center_array + local,
        facets=_FACETS,
        aspect_ratio=1.0,
        measure=measure,
    )


def test_relaxed_uniform_scale_resolves_shallow_contacts_and_validates_exactly() -> None:
    population = (
        _cube(1, (1.0, 1.0, 1.0)),
        _cube(2, (1.7999, 1.0, 1.0)),
    )

    result = relax_uniform_scale(
        population,
        np.zeros(3),
        np.full(3, 3.0),
        tolerance=1.0e-9,
    )

    assert result.success is True
    assert result.report["uniform_scale"] == RELAXED_UNIFORM_SCALE
    assert result.report["measure_scale"] == RELAXED_UNIFORM_SCALE**3
    assert result.report["final_metrics"] == {
        "contact_count": 0,
        "wall_contact_count": 0,
        "sum_delta_squared": 0.0,
        "maximum_penetration": 0.0,
    }
    assert result.validation.valid is True
    assert result.audit["valid"] is True
    assert all(
        np.array_equal(before.center, after.center)
        and np.array_equal(before.orientation, after.orientation)
        for before, after in zip(population, result.particles)
    )


def test_uniform_scale_audit_fails_if_metadata_is_not_scaled_coherently() -> None:
    source = (_cube(1, (1.0, 1.0, 1.0)),)
    scaled = scale_particles_uniformly(source, RELAXED_UNIFORM_SCALE)
    corrupted = (replace(scaled[0], diameter=source[0].diameter),)

    audit = audit_uniform_scale(
        source, corrupted, expected_scale=RELAXED_UNIFORM_SCALE
    )

    assert audit["valid"] is False
    assert audit["invalid_indices"] == [0]


def test_similarity_audit_allows_a_new_rigid_pose_after_scaling() -> None:
    source = (_cube(1, (1.0, 1.0, 1.0)),)
    scaled = scale_particles_uniformly(source, RELAXED_UNIFORM_SCALE)
    moved = translate_particle(
        rotate_particle(scaled[0], np.asarray([1.0, 2.0, 3.0]), 0.3),
        np.asarray([0.4, -0.2, 0.1]),
    )

    audit = audit_uniform_similarity_after_solver(
        source,
        (moved,),
        expected_scale=RELAXED_UNIFORM_SCALE,
    )

    assert audit["valid"] is True
    assert audit["invalid_indices"] == []
    assert audit["poses_may_change"] is True


@pytest.mark.parametrize(
    ("corrupt", "reason"),
    [
        (lambda particle: replace(particle, particle_id=99), "identity_or_classification"),
        (lambda particle: replace(particle, facets=particle.facets[:-1]), "facets"),
        (
            lambda particle: replace(
                particle,
                vertices=np.asarray(particle.vertices)
                + np.asarray([[1.0e-3, 0.0, 0.0]] + [[0.0, 0.0, 0.0]] * 7),
            ),
            "shape_or_scale",
        ),
        (lambda particle: replace(particle, measure=particle.measure * 0.99), "measure"),
    ],
)
def test_similarity_audit_rejects_non_rigid_or_metadata_changes(corrupt, reason) -> None:
    source = (_cube(1, (1.0, 1.0, 1.0)),)
    scaled = scale_particles_uniformly(source, RELAXED_UNIFORM_SCALE)

    audit = audit_uniform_similarity_after_solver(
        source,
        (corrupt(scaled[0]),),
        expected_scale=RELAXED_UNIFORM_SCALE,
    )

    assert audit["valid"] is False
    assert reason in audit["invalid_reasons"]["0"]


def test_preservation_requires_explicit_opt_in_for_uniform_scale() -> None:
    source = (_cube(1, (1.0, 1.0, 1.0)),)
    scaled = scale_particles_uniformly(source, RELAXED_UNIFORM_SCALE)

    with pytest.raises(PackingBenchmarkError, match="changed diameter"):
        _validate_particle_preservation(source, scaled)

    report = _validate_particle_preservation(
        source,
        scaled,
        expected_uniform_scale=RELAXED_UNIFORM_SCALE,
    )
    assert report["valid"] is True
    assert report["uniform_scale"] == RELAXED_UNIFORM_SCALE
    assert report["rigid_shapes_preserved"] is False
    assert report["similar_shapes_preserved"] is True


@pytest.mark.parametrize("scale", [0.0, -0.1, 1.001, float("nan")])
def test_uniform_scale_rejects_values_outside_the_declared_contract(scale: float) -> None:
    with pytest.raises(ValueError, match="in \\(0, 1\\]"):
        scale_particles_uniformly((_cube(1, (1.0, 1.0, 1.0)),), scale)


def test_terminal_relaxation_rejects_any_scale_other_than_0999() -> None:
    with pytest.raises(ValueError, match="permits only 0.999"):
        relax_uniform_scale(
            (_cube(1, (1.0, 1.0, 1.0)),),
            np.zeros(3),
            np.full(3, 3.0),
            tolerance=1.0e-9,
            scale=0.998,
        )
