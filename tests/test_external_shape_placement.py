from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from external_postprocess.placement import (
    PlacedParticle,
    PlacementError,
    PlacementSettings,
    _directional_capacity,
    _edge_vectors,
    _penetration_axis,
    _project_pair_apart,
    _resize_placed,
    contains_shape,
    place_shapes,
    sat_overlap,
)
from external_postprocess.shape_generation import (
    generate_shape,
    generate_shapes,
    minimum_parallel_separation_degrees,
    radial_symmetry_break_index,
    polygon_area,
    polygon_signed_area,
    polyhedron_signed_volume,
    polyhedron_volume,
    section_particle,
    shape_irregularity_index,
)
from external_postprocess.validation import shape_fingerprint, validate_shape_diversity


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
    # Los radios y direcciones independientes hacen casi imposible la simetría
    # de vértices opuestos; esto evita regresar a una caja u octaedro regular.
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


def test_shape_fingerprint_is_rigid_scale_invariant_and_detects_diversity():
    shapes = tuple(
        generate_shape(
            _sample(index, 90.0 + index, 1.2),
            3,
            314159 + index,
            face_count_range=(5, 10),
            radial_jitter=0.28,
            minimum_irregularity=0.12,
            minimum_parallel_angle_degrees=4.0,
            minimum_radial_separation_ratio=0.002,
        )
        for index in range(1, 41)
    )
    rotation = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    transformed = shapes[0].vertices @ rotation.T * 3.75 + np.array([9.0, -4.0, 2.0])

    assert shape_fingerprint(shapes[0].vertices, shapes[0].facets) == shape_fingerprint(
        transformed, shapes[0].facets
    )
    report = validate_shape_diversity(shapes)
    assert report["valid"] is True
    assert report["unique_fingerprint_fraction"] == 1.0
    assert report["maximum_fingerprint_multiplicity"] == 1
    assert len(report["distinct_face_counts"]) >= 2
    assert report["distinct_irregularity_count"] == len(shapes)


def test_shape_diversity_rejects_reused_templates_even_after_similarity_transform():
    shape = generate_shape(
        _sample(1, 90.0, 1.2),
        3,
        271828,
        face_count_range=(7, 7),
    )
    copies = tuple(
        shape.with_vertices(shape.vertices * scale + np.array([10.0 * index, 0.0, 0.0]))
        for index, scale in enumerate((1.0, 1.5, 2.0, 2.5), start=1)
    )

    report = validate_shape_diversity(copies)
    assert report["valid"] is False
    assert report["unique_fingerprint_count"] == 1
    assert report["maximum_fingerprint_multiplicity"] == 4
    assert "único conteo" in " ".join(report["problems"])
    assert "constante" in " ".join(report["problems"])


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


def test_pair_projection_stays_parallel_and_shares_by_inverse_volume():
    def placed(particle_id, center, diameter):
        local = np.array(
            [[-0.25, -0.25], [0.25, -0.25], [0.25, 0.25], [-0.25, 0.25]]
        )
        vertices = local + np.asarray(center, dtype=float)
        return PlacedParticle(
            particle_id=particle_id,
            class_id=1,
            size_bin="test",
            diameter=diameter,
            target_measure=polygon_area(vertices),
            elongated=False,
            target_aspect_ratio=None,
            center=np.asarray(center, dtype=float),
            orientation=0.0,
            vertices=vertices,
            facets=(),
            aspect_ratio=1.0,
            measure=polygon_area(vertices),
        )

    first = placed("large", [3.0, 3.0], 4.0)
    second = placed("small", [6.0, 6.0], 1.0)
    axis = np.array([1.0, 2.0])
    unit = axis / np.linalg.norm(axis)
    moved_first, moved_second, achieved = _project_pair_apart(
        first,
        second,
        axis,
        1.0,
        np.zeros(2),
        np.full(2, 10.0),
    )

    first_shift = moved_first.center - first.center
    second_shift = moved_second.center - second.center
    assert achieved == pytest.approx(1.0)
    assert np.linalg.norm(first_shift + unit / 65.0) == pytest.approx(0.0, abs=1e-12)
    assert np.linalg.norm(second_shift - unit * 64.0 / 65.0) == pytest.approx(
        0.0, abs=1e-12
    )
    assert _directional_capacity(
        moved_first, -unit, np.zeros(2), np.full(2, 10.0)
    ) > 0.0


def test_sat_3d_uses_faces_and_edge_cross_axes():
    particle = generate_shape(_sample(1, 8.0, 1.4), 3, 4455, vertex_count=10)
    overlapping = particle.with_vertices(particle.vertices + np.array([0.2, 0.1, -0.1]))
    separated = particle.with_vertices(particle.vertices + np.array([20.0, 0.0, 0.0]))

    assert sat_overlap(particle, overlapping)
    assert not sat_overlap(particle, separated)


def test_irregular_polyhedron_caches_all_unique_edge_directions_through_resize():
    particle = generate_shape(
        _sample("cached-irregular", 125.0, 1.2),
        3,
        8321,
        face_count_range=(10, 10),
    )
    center = np.array([20.0, 20.0, 20.0])
    placed = PlacedParticle(
        particle_id=particle.particle_id,
        class_id=particle.class_id,
        size_bin=particle.size_bin,
        diameter=particle.diameter,
        target_measure=particle.target_measure,
        elongated=particle.elongated,
        target_aspect_ratio=particle.target_aspect_ratio,
        center=center,
        orientation=np.eye(3),
        vertices=particle.vertices + center,
        facets=particle.facets,
        aspect_ratio=particle.aspect_ratio,
        measure=particle.measure,
    )

    raw_edges = _edge_vectors(placed.vertices, placed.facets)
    directions = placed._sat_edge_vectors
    assert len(raw_edges) == 24
    assert len(directions) == len(raw_edges)
    np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1.0, atol=2.0e-15)
    pairwise_alignment = np.abs(directions @ directions.T)
    assert np.all(pairwise_alignment[np.triu_indices(len(directions), 1)] < 1.0 - 1.0e-12)

    resized = _resize_placed(
        placed,
        1.25,
        np.zeros(3),
        np.full(3, 40.0),
    )
    np.testing.assert_array_equal(resized._sat_edge_vectors, directions)
    np.testing.assert_allclose(
        np.linalg.norm(resized._sat_edge_vectors, axis=1), 1.0, atol=2.0e-15
    )


@pytest.mark.parametrize("dimension", (2, 3))
def test_all_controlled_shapes_are_measurably_irregular_without_parallel_features(
    dimension,
):
    particles = [
        generate_shape(
            _sample(seed, 125.0, 1.2),
            dimension,
            12000 + seed,
            face_count_range=(5, 10),
            radial_jitter=0.28,
            minimum_irregularity=0.12,
            minimum_parallel_angle_degrees=4.0,
            minimum_radial_separation_ratio=0.002,
            max_regeneration_attempts=128,
        )
        for seed in range(40)
    ]

    assert all(
        5 <= (len(particle.vertices) if dimension == 2 else len(particle.facets)) <= 10
        for particle in particles
    )
    assert min(
        shape_irregularity_index(particle.vertices, particle.facets)
        for particle in particles
    ) >= 0.12
    assert min(
        minimum_parallel_separation_degrees(particle.vertices, particle.facets)
        for particle in particles
    ) >= 4.0
    assert min(
        radial_symmetry_break_index(particle.vertices)
        for particle in particles
    ) >= 0.002


def test_radial_separation_rejects_a_visually_symmetric_square_pyramid():
    vertices = np.asarray(
        [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [0.0, 0.0, 2.0],
        ]
    )
    facets = (
        (0, 3, 2, 1),
        (0, 1, 4),
        (1, 2, 4),
        (2, 3, 4),
        (3, 0, 4),
    )

    assert shape_irregularity_index(vertices, facets) > 0.12
    assert radial_symmetry_break_index(vertices) == pytest.approx(0.0)
    assert minimum_parallel_separation_degrees(vertices, facets) == pytest.approx(0.0)


def test_cached_unique_edge_directions_match_full_edge_sat_and_penetration():
    first_shape = generate_shape(
        _sample("first", 125.0, 1.25),
        3,
        9101,
        face_count_range=(10, 10),
    )
    second_shape = generate_shape(
        _sample("second", 110.0, 1.15),
        3,
        9102,
        face_count_range=(9, 9),
    )
    rng = np.random.default_rng(9103)

    def random_rotation():
        matrix, triangular = np.linalg.qr(rng.normal(size=(3, 3)))
        matrix *= np.sign(np.diag(triangular))[None, :]
        if np.linalg.det(matrix) < 0.0:
            matrix[:, 0] *= -1.0
        return matrix

    def placed(shape, particle_id, rotation, center):
        return PlacedParticle(
            particle_id=particle_id,
            class_id=shape.class_id,
            size_bin=shape.size_bin,
            diameter=shape.diameter,
            target_measure=shape.target_measure,
            elongated=shape.elongated,
            target_aspect_ratio=shape.target_aspect_ratio,
            center=center,
            orientation=rotation,
            vertices=shape.vertices @ rotation.T + center,
            facets=shape.facets,
            aspect_ratio=shape.aspect_ratio,
            measure=shape.measure,
        )

    for sample_index in range(80):
        first = placed(first_shape, "first", random_rotation(), np.zeros(3))
        second = placed(
            second_shape,
            "second",
            random_rotation(),
            rng.uniform(-8.0, 8.0, size=3),
        )
        cached_overlap = sat_overlap(first, second, tolerance=1.0e-10)
        full_edge_overlap = sat_overlap(
            first,
            second,
            facets_first=first.facets,
            facets_second=second.facets,
            tolerance=1.0e-10,
        )
        assert cached_overlap is full_edge_overlap, sample_index

        raw_first = replace(
            first,
            _sat_face_axes=first._sat_face_axes,
            _sat_edge_vectors=np.asarray(
                _edge_vectors(first.vertices, first.facets), dtype=float
            ),
        )
        raw_second = replace(
            second,
            _sat_face_axes=second._sat_face_axes,
            _sat_edge_vectors=np.asarray(
                _edge_vectors(second.vertices, second.facets), dtype=float
            ),
        )
        cached_penetration = _penetration_axis(first, second, 1.0e-10, 0.0)
        full_edge_penetration = _penetration_axis(
            raw_first, raw_second, 1.0e-10, 0.0
        )
        assert (cached_penetration is None) is (full_edge_penetration is None)
        if cached_penetration is not None:
            assert cached_penetration[1] == pytest.approx(
                full_edge_penetration[1], rel=2.0e-13, abs=2.0e-13
            )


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
    # El diámetro es el contrato de orden de colocación y no debe inferirse en
    # la generación de formas cuando el muestreador lo proporciona explícitamente.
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
        0.55 * domain_area, rel=5.0e-14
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
