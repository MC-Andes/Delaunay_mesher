import math

import numpy as np
import pytest

from external_postprocess.campaign import derive_subseed, expand_campaign
from external_postprocess.cli import _make_shapes
from external_postprocess.config import load_config
from external_postprocess.packing.irregular_slot_packing_2d import (
    IrregularSlot2DBackend,
    IrregularSlotPacking2DError,
    IrregularSlotRequest2D,
    OrientedExtent2D,
    initialize_irregular_polygons,
    oriented_extents_from_polygon,
    pack_irregular_slots_2d,
    validate_irregular_slot_2d_report,
)
from external_postprocess.placement import PlacementSettings, sat_overlap
from external_postprocess.shape_generation import (
    ConvexParticle,
    measure_aspect_ratio,
    polygon_area,
)
from external_postprocess.size_sampling import sample_case
from external_postprocess.topology import build_topology


def _rectangle(lengths, offset=(0.0, 0.0), angle=0.0):
    half = np.asarray(lengths, dtype=float) / 2.0
    vertices = np.asarray(
        [(-half[0], -half[1]), (half[0], -half[1]), (half[0], half[1]), (-half[0], half[1])]
    )
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    return vertices @ rotation.T + np.asarray(offset, dtype=float)


def _snapshot(result):
    return [
        (
            item.particle_id,
            item.orientation_index,
            item.angle,
            item.translation.tolist(),
            item.aabb_lower.tolist(),
            item.aabb_upper.tolist(),
            item.slot_lower.tolist(),
            item.slot_upper.tolist(),
        )
        for item in result.placements
    ]


def _particle(particle_id, vertices):
    vertices = np.asarray(vertices, dtype=float)
    area = polygon_area(vertices)
    return ConvexParticle(
        particle_id=particle_id,
        class_id="test",
        size_bin="test",
        diameter=float(np.sqrt(4.0 * area / np.pi)),
        target_measure=area,
        elongated=False,
        target_aspect_ratio=None,
        vertices=vertices,
        facets=(),
        aspect_ratio=measure_aspect_ratio(vertices),
        measure=area,
    )


def test_polygon_slot_packing_is_seeded_deterministic_and_order_independent():
    requests = [
        IrregularSlotRequest2D("a", vertices=_rectangle((2.4, 1.3))),
        IrregularSlotRequest2D(2, vertices=_rectangle((1.8, 1.1), offset=(0.2, -0.1))),
        IrregularSlotRequest2D(7, vertices=_rectangle((1.2, 1.7), angle=0.3)),
    ]

    first = pack_irregular_slots_2d(
        requests, (8.0, 7.0), 91, separation=0.2, orientation_candidates=12
    )
    repeated = pack_irregular_slots_2d(
        requests, (8.0, 7.0), 91, separation=0.2, orientation_candidates=12
    )
    reordered = pack_irregular_slots_2d(
        requests[::-1], (8.0, 7.0), 91, separation=0.2, orientation_candidates=12
    )
    different = pack_irregular_slots_2d(
        requests, (8.0, 7.0), 92, separation=0.2, orientation_candidates=12
    )

    assert _snapshot(first) == _snapshot(repeated) == _snapshot(reordered)
    assert _snapshot(first) != _snapshot(different)
    assert not first.positions.flags.writeable
    assert not first.orientations.flags.writeable


def test_transformed_polygons_match_contained_aabbs_with_certified_separation():
    separation = 0.3
    vertices_by_id = {
        1: _rectangle((2.0, 1.0), offset=(0.4, -0.2), angle=0.2),
        2: _rectangle((1.6, 1.4), offset=(-0.3, 0.1), angle=-0.4),
        3: _rectangle((1.3, 1.8), offset=(0.2, 0.3), angle=0.6),
        4: _rectangle((1.1, 1.2), offset=(-0.1, -0.25), angle=-0.7),
    }
    result = pack_irregular_slots_2d(
        [
            IrregularSlotRequest2D(particle_id, vertices=vertices)
            for particle_id, vertices in vertices_by_id.items()
        ],
        (9.0, 8.0),
        711,
        separation=separation,
        orientation_candidates=16,
    )

    for placed in result.placements:
        cosine, sine = np.cos(placed.angle), np.sin(placed.angle)
        rotation = np.array([[cosine, -sine], [sine, cosine]])
        transformed = vertices_by_id[placed.particle_id] @ rotation.T + placed.position
        assert np.min(transformed, axis=0) == pytest.approx(placed.aabb_lower)
        assert np.max(transformed, axis=0) == pytest.approx(placed.aabb_upper)
        assert np.all(placed.aabb_lower >= 0.0)
        assert np.all(placed.aabb_upper <= (9.0, 8.0))

    for index, first in enumerate(result.placements):
        for second in result.placements[index + 1 :]:
            certified_axis = np.logical_or(
                first.aabb_upper + separation <= second.aabb_lower + 1.0e-12,
                second.aabb_upper + separation <= first.aabb_lower + 1.0e-12,
            )
            assert np.any(certified_axis)
    assert result.report["initial_state_exactly_separated"]


def test_edge_frames_recover_the_exact_rectangle_from_an_oblique_polygon():
    vertices = _rectangle((3.0, 1.0), angle=0.47)

    candidates = oriented_extents_from_polygon(
        vertices, seed=17, particle_id="edge", candidate_count=12
    )

    areas = [float(np.prod(item.extents)) for item in candidates]
    assert min(areas) == pytest.approx(3.0, rel=1.0e-12)
    assert min(areas) < areas[0]


def test_precomputed_extents_choose_only_orientation_that_fits():
    request = IrregularSlotRequest2D(
        "elongated",
        oriented_extents=(
            OrientedExtent2D(0.0, np.array((5.5, 1.0))),
            OrientedExtent2D(math.pi / 2.0, np.array((1.0, 4.0)), np.array((0.1, 0.2))),
        ),
    )

    result = pack_irregular_slots_2d([request], (5.0, 4.5), 93, separation=0.1)

    placed = result.placements[0]
    assert placed.orientation_index == 1
    assert placed.angle == pytest.approx(math.pi / 2.0)
    assert placed.aabb_upper - placed.aabb_lower == pytest.approx((1.0, 4.0))


def test_initializer_returns_real_placed_particles_with_zero_sat_contacts():
    sources = (
        _particle(1, _rectangle((2.0, 1.0), angle=0.2)),
        _particle(2, _rectangle((1.6, 1.2), angle=-0.4)),
        _particle(3, _rectangle((1.2, 1.4), angle=0.6)),
    )

    result = initialize_irregular_polygons(
        sources,
        (8.0, 7.0),
        55,
        separation=0.1,
        orientation_candidates=12,
    )

    assert result.report["strategy"] == "oriented_rectangle_guillotine"
    assert result.report["sat_overlap_count"] == 0
    assert result.report["wall_overlap_count"] == 0
    assert result.report["identity_and_shape_preserved"]
    assert [item.particle_id for item in result.particles] == [1, 2, 3]
    assert [item.measure for item in result.particles] == pytest.approx(
        [item.measure for item in sources]
    )
    assert all(
        not sat_overlap(first, second, tolerance=1.0e-10)
        for index, first in enumerate(result.particles)
        for second in result.particles[index + 1 :]
    )


def test_backend_reports_certified_zero_contact_initialization():
    sources = (
        _particle(1, _rectangle((2.0, 1.0), angle=0.2)),
        _particle(2, _rectangle((1.6, 1.2), angle=-0.4)),
    )

    result = IrregularSlot2DBackend().solve(
        sources,
        (7.0, 6.0),
        55,
        PlacementSettings(clearance=0.1, tolerance=1.0e-10),
    )

    assert result.report["backend"] == "irregular_slot_2d"
    assert result.report["initial_state_exactly_separated"] is True
    assert result.report["fallback_used"] is False
    assert result.report["contact_count"] == 0
    assert result.report["wall_contact_count"] == 0
    assert result.report["final_uniform_scale"] == 1.0
    validate_irregular_slot_2d_report(result.report)

    invalid = dict(result.report)
    invalid["success"] = False
    with pytest.raises(ValueError, match="did not succeed"):
        validate_irregular_slot_2d_report(invalid)


def test_area_capacity_failure_is_explicit_and_structured():
    requests = [
        IrregularSlotRequest2D(
            particle_id,
            oriented_extents=(OrientedExtent2D(0.0, np.array((2.0, 2.0))),),
        )
        for particle_id in (1, 2)
    ]

    with pytest.raises(IrregularSlotPacking2DError, match="exceeds") as caught:
        pack_irregular_slots_2d(requests, (2.0, 3.0), 5)

    assert caught.value.report == {
        "valid": False,
        "reason": "slot_area_exceeds_container",
        "minimum_slot_area": 8.0,
        "box_area": 6.0,
    }


def test_official_representative_matrix_spans_ca1_to_ca4_without_overlap():
    config = load_config("examples/external_campaign_irregular_2d.json")
    expected_ids = (
        "CA1_A2_G1_R01",
        "CA2_A2_G2_R01",
        "CA3_A2_G3_R02",
        "CA4_A1_G1_R02",
        "CA4_A2_G4_R01",
        "CA4_A3_G4_R03",
    )
    cases = {case.case_id: case for case in expand_campaign(config)}

    for case_id in expected_ids:
        case = cases[case_id]
        sample = sample_case(config, case)
        shapes = _make_shapes(config, case, sample)
        result = IrregularSlot2DBackend().solve(
            shapes,
            (config.box.Lx, config.box.Ly),
            derive_subseed(case.seed, "placement"),
            PlacementSettings(
                max_attempts_per_particle=int(
                    config.placement["max_attempts_per_particle"]
                ),
                max_restarts=int(config.placement["max_restarts"]),
                clearance=float(config.placement["clearance"]),
                tolerance=float(config.placement["tolerance"]),
                relaxation_steps=int(config.placement["relaxation_steps"]),
            ),
        )
        build_topology(
            2,
            config.box,
            result.particles,
            config.materials,
            config.topology_profile.value,
        )

        assert result.report["valid"]
        assert result.report["initial_state_exactly_separated"]
        assert result.report["sat_overlap_count"] == 0
        assert result.report["particle_count"] == len(sample.inclusions)
        assert result.report["minimum_requested_slot_fraction"] < 0.80
        assert result.report["occupied_slot_fraction"] < 0.80
        assert result.report["certified_topology_clearance"] > result.report[
            "topology_tolerance_bound"
        ]


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (
            lambda: OrientedExtent2D(float("nan"), np.ones(2)),
            "angle must be finite",
        ),
        (
            lambda: OrientedExtent2D(0.0, np.array((1.0, 0.0))),
            "strictly positive",
        ),
        (
            lambda: pack_irregular_slots_2d(
                [
                    IrregularSlotRequest2D(1, vertices=_rectangle((1.0, 1.0))),
                    IrregularSlotRequest2D(1, vertices=_rectangle((1.0, 1.0))),
                ],
                (5.0, 5.0),
                1,
            ),
            "identifiers must be unique",
        ),
        (
            lambda: pack_irregular_slots_2d(
                [IrregularSlotRequest2D(1, vertices=_rectangle((1.0, 1.0)))],
                (5.0, 5.0),
                1,
                separation=-0.1,
            ),
            "separation must be finite and non-negative",
        ),
    ],
)
def test_invalid_contract_inputs_are_rejected(call, message):
    with pytest.raises(IrregularSlotPacking2DError, match=message):
        call()
