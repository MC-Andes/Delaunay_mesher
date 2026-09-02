from __future__ import annotations

import math

import numpy as np
import pytest

from external_postprocess.campaign import derive_subseed
from external_postprocess.irregular_geometry_gate import (
    IrregularGeometryGateSettings,
    run_irregular_geometry_gate,
)
from external_postprocess.shape_generation import (
    generate_shape,
    minimum_parallel_separation_degrees,
    oriented_bounding_box_ratio,
    radial_symmetry_break_index,
    shape_irregularity_index,
)


def _sample(particle_id: int) -> dict[str, object]:
    return {
        "particle_id": particle_id,
        "diameter": 1.0,
        "target_measure": 1.0,
        "elongated": False,
    }


def _compact(particle_id: int, face_count: int):
    return generate_shape(
        _sample(particle_id),
        3,
        derive_subseed(20260831, "compact_test", particle_id),
        face_count_range=(face_count, face_count),
        radial_jitter=0.28,
        regular_aspect_range=(1.0, 1.35),
        minimum_irregularity=0.12,
        minimum_parallel_angle_degrees=4.0,
        minimum_radial_separation_ratio=0.002,
        max_regeneration_attempts=256,
        polyhedron_strategy="compact_chamfered_cube",
    )


def test_explicit_historical_strategy_preserves_the_default_stream() -> None:
    default = generate_shape(
        _sample(1),
        3,
        9911,
        face_count_range=(5, 10),
        radial_jitter=0.28,
    )
    explicit = generate_shape(
        _sample(1),
        3,
        9911,
        face_count_range=(5, 10),
        radial_jitter=0.28,
        polyhedron_strategy="random_halfspaces",
    )

    np.testing.assert_array_equal(default.vertices, explicit.vertices)
    assert default.facets == explicit.facets


def test_compact_strategy_covers_six_through_ten_faces_and_contract() -> None:
    particles = [
        _compact(replicate, face_count)
        for face_count in range(6, 11)
        for replicate in range(1, 5)
    ]
    ratios = [
        oriented_bounding_box_ratio(particle.vertices, particle.facets)
        for particle in particles
    ]

    assert {len(particle.facets) for particle in particles} == set(range(6, 11))
    assert min(
        shape_irregularity_index(particle.vertices, particle.facets)
        for particle in particles
    ) >= 0.12
    assert min(
        minimum_parallel_separation_degrees(particle.vertices, particle.facets)
        for particle in particles
    ) >= 4.0
    assert min(
        radial_symmetry_break_index(particle.vertices) for particle in particles
    ) >= 0.002
    assert max(particle.aspect_ratio for particle in particles) <= 1.35
    assert math.fsum(ratios) / len(ratios) <= 1.55
    assert max(ratios) <= 2.0


def test_compact_progressive_gate_seals_efficiency_and_diversity() -> None:
    result = run_irregular_geometry_gate(
        settings=IrregularGeometryGateSettings(count=100, seed=20260831)
    )
    diversity = result.report["audit"]["diversity"]

    assert result.report["valid"] is True
    assert diversity["unique_fingerprint_fraction"] >= 0.99
    assert diversity["distinct_face_count"] >= 2
    assert diversity["mean_oriented_bounding_box_ratio"] <= 1.55
    assert diversity["maximum_oriented_bounding_box_ratio"] <= 2.0


def test_compact_strategy_is_explicit_and_three_dimensional() -> None:
    with pytest.raises(ValueError, match="only to 3-D"):
        generate_shape(
            _sample(1),
            2,
            5,
            face_count_range=(5, 10),
            polyhedron_strategy="compact_chamfered_cube",
        )
    with pytest.raises(ValueError, match="at least six"):
        generate_shape(
            _sample(1),
            3,
            5,
            face_count_range=(5, 5),
            polyhedron_strategy="compact_chamfered_cube",
        )
