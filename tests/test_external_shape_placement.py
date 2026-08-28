from collections import Counter

import numpy as np
import pytest

from external_postprocess.placement import (
    PlacedParticle,
    PlacementError,
    PlacementSettings,
    _penetration_axis,
    contains_shape,
    place_shapes,
    sat_overlap,
)
from external_postprocess.shape_generation import (
    generate_shape,
    generate_shapes,
    polygon_area,
    polygon_signed_area,
    polyhedron_signed_volume,
    polyhedron_volume,
    section_particle,
)


def _sample(particle_id, measure, ratio, elongated=False):
    return {
        "particle_id": particle_id,
        "class_id": 2,
        "size_bin": "test",
        "diameter": 2.0,
        "target_measure": measure,
        "elongated": elongated,
        "target_aspect_ratio": ratio,
    }


def _is_strictly_convex_ccw(vertices):
    edges = np.roll(vertices, -1, axis=0) - vertices
    crosses = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
    return np.all(crosses > 0.0)


@pytest.mark.parametrize("elongated,ratio", [(False, 1.65), (True, 3.55)])
def test_generate_polygon_has_exact_area_aspect_and_convexity(elongated, ratio):
    particle = generate_shape(
        _sample(7, 137.25, ratio, elongated),
        2,
        1122,
        vertex_count=12,
        minimum_feature_size=1.0e-8,
        radial_jitter=0.13,
    )

    assert particle.facets == ()
    assert polygon_signed_area(particle.vertices) > 0.0
    assert _is_strictly_convex_ccw(particle.vertices)
    assert particle.measure == pytest.approx(137.25, rel=2.0e-14)
    assert polygon_area(particle.vertices) == pytest.approx(137.25, rel=2.0e-14)
    assert particle.aspect_ratio == pytest.approx(ratio, rel=2.0e-13)
    assert (particle.aspect_ratio > 3.0) is elongated


def test_generate_irregular_polyhedron_is_closed_outward_and_exact():
    particle = generate_shape(
        _sample("P3", 481.125, 3.4, True),
        3,
        9988,
        vertex_count=12,
        radial_jitter=0.17,
    )

    assert len(particle.vertices) >= 8
    assert len(particle.facets) >= 12
    assert all(len(face) == 3 for face in particle.facets)
    incidence = Counter(
        tuple(sorted((face[index], face[(index + 1) % len(face)])))
        for face in particle.facets
        for index in range(len(face))
    )
    assert set(incidence.values()) == {2}
    assert polyhedron_signed_volume(particle.vertices, particle.facets) > 0.0
    assert polyhedron_volume(particle.vertices, particle.facets) == pytest.approx(
        481.125, rel=3.0e-14
    )
    assert particle.aspect_ratio == pytest.approx(3.4, rel=3.0e-13)
    # Independent radii/directions make opposite-vertex symmetry vanishingly
    # unlikely; this guards against regressing to a regular box/octahedron.
    centered = particle.vertices - np.mean(particle.vertices, axis=0)
    assert not all(
        np.min(np.linalg.norm(centered + vertex, axis=1)) < 1.0e-10
        for vertex in centered
    )


@pytest.mark.parametrize("dimension", (2, 3))
@pytest.mark.parametrize("face_count", range(5, 11))
def test_controlled_face_count_is_exact_in_2d_and_3d(dimension, face_count):
    particle = generate_shape(
        _sample(21, 125.0, 1.2),
        dimension,
        7000 + 10 * dimension + face_count,
        face_count_range=(face_count, face_count),
        minimum_feature_size=1.0e-8,
    )
    actual = len(particle.vertices) if dimension == 2 else len(particle.facets)
    assert actual == face_count
    assert particle.aspect_ratio == pytest.approx(1.2, rel=2.0e-12)


def test_stereological_section_intersects_convex_polyhedron_exactly():
    particle = generate_shape(_sample(9, 1000.0, 1.6), 3, 7788, vertex_count=12)
    section = section_particle(particle, 0.0)
    assert section is not None
    assert section.dimension == 2
    assert polygon_signed_area(section.vertices) > 0.0
    assert section.target_measure == pytest.approx(polygon_area(section.vertices))
    assert section_particle(particle, 1.0e6) is None


def test_shape_generation_is_seed_deterministic():
    first = generate_shape(_sample(1, 90.0, 1.3), 3, 314159, vertex_count=11)
    second = generate_shape(_sample(1, 90.0, 1.3), 3, 314159, vertex_count=11)

    np.testing.assert_array_equal(first.vertices, second.vertices)
    assert first.facets == second.facets
    assert first.measure == second.measure


def test_sat_2d_distinguishes_overlap_touching_clearance_and_separation():
    first = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])
    overlapping = first + np.array([1.5, 0.25])
    touching = first + np.array([2.0, 0.0])
    small_gap = first + np.array([2.05, 0.0])
    separated = first + np.array([3.0, 0.0])

    assert sat_overlap(first, overlapping)
    assert not sat_overlap(first, touching)
    assert sat_overlap(first, touching, touching_is_overlap=True)
    assert not sat_overlap(first, small_gap)
    assert sat_overlap(first, small_gap, clearance=0.1)
    assert not sat_overlap(first, separated, clearance=0.1)


def test_penetration_axis_handles_contained_projection_exactly():
    outer_vertices = np.array(
        [[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0]]
    )
    inner_vertices = np.array(
        [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]
    )

    def placed(particle_id, vertices):
        return PlacedParticle(
            particle_id=particle_id,
            class_id=1,
            size_bin="test",
            diameter=1.0,
            target_measure=polygon_area(vertices),
            elongated=False,
            target_aspect_ratio=1.0,
            center=np.zeros(2),
            orientation=0.0,
            vertices=vertices,
            facets=(),
            aspect_ratio=1.0,
            measure=polygon_area(vertices),
        )

    outer = placed("outer", outer_vertices)
    inner = placed("inner", inner_vertices)
    axis, depth = _penetration_axis(outer, inner, 1.0e-10, 0.0)

    assert depth == pytest.approx(3.0)
    assert not sat_overlap(
        outer_vertices - axis * depth / 2.0,
        inner_vertices + axis * depth / 2.0,
    )


def test_sat_3d_uses_faces_and_edge_cross_axes():
    particle = generate_shape(_sample(1, 8.0, 1.4), 3, 4455, vertex_count=10)
    overlapping = particle.with_vertices(particle.vertices + np.array([0.2, 0.1, -0.1]))
    separated = particle.with_vertices(particle.vertices + np.array([20.0, 0.0, 0.0]))

    assert sat_overlap(particle, overlapping)
    assert not sat_overlap(particle, separated)


def test_contains_shape_accepts_lengths_bounds_and_mapping():
    polygon = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 3.0], [0.0, 3.0]])

    assert contains_shape(polygon, (2.0, 3.0))
    assert contains_shape(polygon, ((0.0, 0.0), (2.0, 3.0)))
    assert contains_shape(polygon, {"Lx": 2.0, "Ly": 3.0})
    assert not contains_shape(polygon + np.array([0.01, 0.0]), (2.0, 3.0))


def test_placement_is_descending_contained_disjoint_and_deterministic():
    samples = [
        _sample("small", 8.0, 1.2),
        _sample("large", 30.0, 1.4),
        _sample("middle", 15.0, 3.2, True),
    ]
    # Diameter is the placement ordering contract and need not be inferred by
    # shape generation when a sampler supplies it explicitly.
    for sample, diameter in zip(samples, (3.0, 7.0, 5.0)):
        sample["diameter"] = diameter
    particles = generate_shapes(samples, 2, 7788)
    settings = PlacementSettings(
        max_attempts_per_particle=200,
        max_restarts=1,
        relaxation_steps=100,
    )

    first = place_shapes(particles, (30.0, 40.0), 2233, settings=settings)
    second = place_shapes(particles, (30.0, 40.0), 2233, settings=settings)

    assert first.report["placement_order"] == ["large", "middle", "small"]
    assert first.report["accepted_order"] == first.report["placement_order"]
    assert all(contains_shape(particle, (30.0, 40.0)) for particle in first.particles)
    assert not any(
        sat_overlap(first.particles[index], other)
        for index in range(len(first.particles))
        for other in first.particles[index + 1 :]
    )
    for placed_first, placed_second in zip(first.particles, second.particles):
        np.testing.assert_array_equal(placed_first.vertices, placed_second.vertices)
        np.testing.assert_array_equal(placed_first.center, placed_second.center)
    assert first.report == second.report


def test_collective_relaxation_places_40_particles_at_55_percent_area():
    domain_area = 100.0 * 200.0
    particle_area = 0.55 * domain_area / 40
    diameter = np.sqrt(4.0 * particle_area / np.pi)
    samples = []
    for particle_id in range(40):
        sample = _sample(particle_id, particle_area, 1.0)
        sample["diameter"] = diameter
        samples.append(sample)
    particles = generate_shapes(samples, 2, 123, radial_jitter=0.06)

    result = place_shapes(
        particles,
        (100.0, 200.0),
        456,
        settings=PlacementSettings(
            max_attempts_per_particle=50,
            max_restarts=0,
            relaxation_steps=300,
        ),
    )

    assert len(result.particles) == 40
    assert sum(particle.measure for particle in result.particles) == pytest.approx(
        0.55 * domain_area, rel=2.0e-14
    )
    assert result.report["restart_summaries"][0]["relaxation"]["reason"] in {
        "already_separated",
        "inflation_resolved",
        "resolved",
    }
    assert result.report["restart_summaries"][0]["relaxation"]["orientation_updates"] >= 0
    assert not any(
        sat_overlap(result.particles[index], other)
        for index in range(len(result.particles))
        for other in result.particles[index + 1 :]
    )


def test_failed_placement_raises_with_a_reproducible_diagnostic_report():
    particle = generate_shape(_sample("oversized", 100.0, 1.0), 2, 55)

    with pytest.raises(PlacementError) as captured:
        place_shapes(
            [particle],
            (1.0, 1.0),
            123,
            settings=PlacementSettings(
                max_attempts_per_particle=2,
                max_restarts=1,
                relaxation_steps=2,
            ),
        )

    report = captured.value.report
    assert report["success"] is False
    assert report["reason"] == "search_budget_exhausted"
    assert report["requested_count"] == 1
    assert report["rejection_counts"]["too_large"] == 4
    assert len(report["restart_summaries"]) == 2
