import numpy as np
import pytest

from external_postprocess.packing import irregular_slot_packing as slot_module
from external_postprocess.packing.irregular_slot_packing import (
    IrregularSlotPackingError,
    IrregularSlotRequest,
    OrientedExtent,
    maximal_empty_boxes_certificate_problems,
    oriented_extents_from_vertices,
    pack_irregular_slots,
)


def _box_vertices(lengths, offset=(0.0, 0.0, 0.0)):
    half = np.asarray(lengths, dtype=float) / 2.0
    center = np.asarray(offset, dtype=float)
    return np.asarray(
        [
            center + (sx * half[0], sy * half[1], sz * half[2])
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ]
    )


def _snapshot(result):
    return [
        (
            item.particle_id,
            item.orientation_index,
            item.translation.tolist(),
            item.orientation.tolist(),
            item.aabb_lower.tolist(),
            item.aabb_upper.tolist(),
            item.slot_lower.tolist(),
            item.slot_upper.tolist(),
        )
        for item in result.placements
    ]


_BOX_FACETS = (
    (0, 1, 3, 2),
    (4, 6, 7, 5),
    (0, 4, 5, 1),
    (2, 3, 7, 6),
    (0, 2, 6, 4),
    (1, 5, 7, 3),
)


def test_vertex_packing_is_deterministic_and_input_order_independent():
    requests = [
        IrregularSlotRequest("coarse", vertices=_box_vertices((2.4, 1.7, 1.2))),
        IrregularSlotRequest(2, vertices=_box_vertices((1.8, 1.1, 1.4))),
        IrregularSlotRequest(7, vertices=_box_vertices((1.2, 1.5, 0.9))),
    ]

    first = pack_irregular_slots(
        requests, (8.0, 7.0, 6.0), 18273, separation=0.2, orientation_candidates=12
    )
    repeated = pack_irregular_slots(
        requests, (8.0, 7.0, 6.0), 18273, separation=0.2, orientation_candidates=12
    )
    reordered = pack_irregular_slots(
        requests[::-1], (8.0, 7.0, 6.0), 18273, separation=0.2, orientation_candidates=12
    )
    assert _snapshot(first) == _snapshot(repeated) == _snapshot(reordered)
    assert not first.positions.flags.writeable
    assert not first.orientations.flags.writeable
    assert first.report["deterministic_ordering_by_particle_id"]
    assert first.report["strategy"] == "deterministic_maximal_empty_boxes_3d"
    assert first.report["maximal_empty_boxes_capacity_gate"] is True


def test_public_route_uses_only_certified_maximal_empty_boxes(monkeypatch):
    def reject_legacy(*args, **kwargs):
        raise AssertionError("the production route invoked a legacy initializer")

    monkeypatch.setattr(slot_module, "_pack_global_layers_maxrect", reject_legacy)
    monkeypatch.setattr(slot_module, "_pack_concentrated_guillotine", reject_legacy)
    result = pack_irregular_slots(
        [
            IrregularSlotRequest(
                1,
                oriented_extents=(
                    OrientedExtent(np.eye(3), np.asarray((1.0, 1.0, 1.0))),
                ),
            )
        ],
        (3.0, 3.0, 3.0),
        41,
    )

    assert result.report["strategy"] == "deterministic_maximal_empty_boxes_3d"
    initialization = {
        "placement_seed": 41,
        "sat_separated_growth": None,
        "slot_capacity_gate": result.report,
    }
    assert maximal_empty_boxes_certificate_problems(
        initialization,
        particle_count=1,
        seed=41,
        box_lower=[0.0, 0.0, 0.0],
        box_upper=[3.0, 3.0, 3.0],
        separation=0.0,
        tolerance=1.0e-10,
    ) == ()


def test_maximal_empty_box_subtraction_updates_every_intersecting_box():
    free_boxes = [
        slot_module._FreeBox(np.zeros(3), np.full(3, 4.0)),
        slot_module._FreeBox(np.ones(3), np.full(3, 5.0)),
    ]
    slot_lower = np.full(3, 2.0)
    slot_upper = np.full(3, 3.0)

    remaining, intersected = slot_module._subtract_slot_from_all_free_boxes(
        free_boxes,
        slot_lower,
        slot_upper,
        tolerance=1.0e-12,
        remaining_component_minimum=None,
    )

    assert intersected == 2
    assert remaining
    for free_box in remaining:
        intersection_lower = np.maximum(free_box.lower, slot_lower)
        intersection_upper = np.minimum(free_box.upper, slot_upper)
        assert np.any(intersection_upper <= intersection_lower)
    for index, free_box in enumerate(remaining):
        for other in remaining[index + 1 :]:
            assert not (
                np.all(free_box.lower >= other.lower)
                and np.all(free_box.upper <= other.upper)
            )


def test_transformed_vertices_match_certified_aabb_inside_disjoint_slots():
    separation = 0.35
    vertices_by_id = {
        1: _box_vertices((2.0, 1.0, 1.5), offset=(0.4, -0.2, 0.1)),
        2: _box_vertices((1.6, 1.4, 1.1), offset=(-0.3, 0.1, 0.2)),
        3: _box_vertices((1.3, 1.8, 0.8), offset=(0.2, 0.3, -0.15)),
        4: _box_vertices((1.1, 1.2, 1.7), offset=(-0.1, -0.25, 0.3)),
    }
    result = slot_module._pack_maximal_empty_boxes(
        [
            IrregularSlotRequest(particle_id, vertices=vertices)
            for particle_id, vertices in vertices_by_id.items()
        ],
        (9.0, 8.0, 7.0),
        711,
        separation=separation,
        orientation_candidates=16,
    )

    for placed in result.placements:
        transformed = (
            vertices_by_id[placed.particle_id] @ placed.orientation.T
            + placed.position
        )
        assert np.min(transformed, axis=0) == pytest.approx(placed.aabb_lower)
        assert np.max(transformed, axis=0) == pytest.approx(placed.aabb_upper)
        assert np.all(placed.aabb_lower >= separation)
        assert np.all(placed.aabb_upper <= np.asarray((9.0, 8.0, 7.0)) - separation)
        assert placed.orientation.T @ placed.orientation == pytest.approx(np.eye(3))
        assert np.linalg.det(placed.orientation) == pytest.approx(1.0)

    for index, first in enumerate(result.placements):
        for second in result.placements[index + 1 :]:
            certified_axis = np.logical_or(
                first.aabb_upper + separation <= second.aabb_lower + 1.0e-12,
                second.aabb_upper + separation <= first.aabb_lower + 1.0e-12,
            )
            assert np.any(certified_axis)
    assert result.report["certified_pairwise_aabb_separation"] == separation
    assert result.report["certified_wall_clearance"] == separation


def test_maximal_empty_boxes_exhaustively_certifies_many_slots():
    requests = [
        IrregularSlotRequest(
            particle_id,
            oriented_extents=(
                OrientedExtent(
                    np.eye(3),
                    np.asarray(
                        (
                            0.55 + 0.05 * (particle_id % 5),
                            0.45 + 0.04 * (particle_id % 7),
                            0.50 + 0.03 * (particle_id % 11),
                        )
                    ),
                ),
            ),
        )
        for particle_id in range(120)
    ]
    separation = 0.05

    result = slot_module._pack_maximal_empty_boxes(
        requests, (6.0, 8.0, 6.0), 781, separation=separation
    )

    assert len(result.placements) == len(requests)
    assert result.report["maximal_empty_boxes_capacity_gate"] is True
    assert result.report["maximum_free_box_count"] > 1
    for index, first in enumerate(result.placements):
        assert np.all(first.aabb_lower >= separation)
        assert np.all(
            first.aabb_upper <= np.asarray((6.0, 8.0, 6.0)) - separation
        )
        for second in result.placements[index + 1 :]:
            assert np.any(
                np.logical_or(
                    first.slot_upper <= second.slot_lower + 1.0e-12,
                    second.slot_upper <= first.slot_lower + 1.0e-12,
                )
            )


def test_maximal_empty_box_subtraction_removes_sub_tolerance_overlap():
    tolerance = 1.0e-6
    overlap = 0.5 * tolerance
    free_box = slot_module._FreeBox(np.zeros(3), np.ones(3))
    slot_lower = np.asarray((1.0 - overlap, 0.0, 0.0))
    slot_upper = np.asarray((2.0, 1.0, 1.0))

    remaining, intersected = slot_module._subtract_slot_from_all_free_boxes(
        [free_box],
        slot_lower,
        slot_upper,
        tolerance=tolerance,
        remaining_component_minimum=None,
    )

    assert intersected == 1
    assert len(remaining) == 1
    assert remaining[0].lower == pytest.approx((0.0, 0.0, 0.0))
    assert remaining[0].upper == pytest.approx((slot_lower[0], 1.0, 1.0))
    assert remaining[0].upper[0] <= slot_lower[0]


def test_maximal_empty_boxes_fails_fast_with_structured_fragmentation_report():
    requests = [
        IrregularSlotRequest(
            particle_id,
            oriented_extents=(
                OrientedExtent(np.eye(3), np.asarray((1.1, 1.1, 2.0))),
            ),
        )
        for particle_id in (1, 2)
    ]

    with pytest.raises(IrregularSlotPackingError, match="rank 2") as caught:
        slot_module._pack_maximal_empty_boxes(requests, (2.0, 2.0, 2.0), 9)

    assert caught.value.report["reason"] == "maximal_empty_boxes_exhausted"
    assert caught.value.report["placed_count"] == 1
    assert caught.value.report["strategy"] == "deterministic_maximal_empty_boxes_3d"


def test_maximal_empty_boxes_is_deterministic_and_certificate_is_sealed():
    dimensions = (
        (2.1, 2.3, 1.5),
        (1.2, 2.2, 2.7),
        (1.3, 1.3, 3.7),
    )
    requests = [
        IrregularSlotRequest(
            particle_id,
            oriented_extents=(
                OrientedExtent(np.eye(3), np.asarray(extents, dtype=float)),
            ),
        )
        for particle_id, extents in enumerate(dimensions)
    ]

    first = slot_module._pack_maximal_empty_boxes(requests, (4.0, 4.0, 4.0), 17)
    repeated = slot_module._pack_maximal_empty_boxes(
        requests[::-1], (4.0, 4.0, 4.0), 17
    )

    assert _snapshot(first) == _snapshot(repeated)
    assert first.report["strategy"] == "deterministic_maximal_empty_boxes_3d"
    assert first.report["free_boxes_may_overlap"] is True
    for index, placed in enumerate(first.placements):
        assert np.all(placed.aabb_lower >= 0.0)
        assert np.all(placed.aabb_upper <= 4.0)
        for other in first.placements[index + 1 :]:
            assert np.any(
                np.logical_or(
                    placed.slot_upper <= other.slot_lower + 1.0e-12,
                    other.slot_upper <= placed.slot_lower + 1.0e-12,
                )
            )

    initialization = {
        "strategy": first.report["strategy"],
        "placement_seed": 17,
        "sat_separated_growth": None,
        "slot_capacity_gate": first.report,
    }
    assert maximal_empty_boxes_certificate_problems(
        initialization,
        particle_count=3,
        seed=17,
        box_lower=[0.0, 0.0, 0.0],
        box_upper=[4.0, 4.0, 4.0],
        separation=0.0,
        tolerance=1.0e-10,
    ) == ()

    tampered = dict(initialization["slot_capacity_gate"])
    tampered["free_space_rule"] = "guillotine"
    initialization["slot_capacity_gate"] = tampered
    assert "slot_capacity_gate.free_space_rule changed" in (
        maximal_empty_boxes_certificate_problems(
            initialization,
            particle_count=3,
            seed=17,
            box_lower=[0.0, 0.0, 0.0],
            box_upper=[4.0, 4.0, 4.0],
            separation=0.0,
            tolerance=1.0e-10,
        )
    )


def test_precomputed_oriented_extents_select_a_fitting_orientation():
    quarter_turn = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    request = IrregularSlotRequest(
        "elongated",
        oriented_extents=(
            OrientedExtent(np.eye(3), np.array((5.5, 1.0, 1.0))),
            OrientedExtent(quarter_turn, np.array((1.0, 4.0, 1.0)), np.array((0.1, 0.2, 0.0))),
        ),
    )

    result = pack_irregular_slots([request], (5.0, 4.5, 2.0), 93, separation=0.1)

    placed = result.placements[0]
    assert placed.orientation_index == 1
    assert placed.orientation == pytest.approx(quarter_turn)
    assert placed.aabb_upper - placed.aabb_lower == pytest.approx((1.0, 4.0, 1.0))


def test_offset_box_contract_matches_backend_bounds_and_uses_real_lower_corner():
    lower = np.asarray((-4.0, 11.0, 2.5))
    upper = np.asarray((4.0, 18.0, 8.5))
    request = IrregularSlotRequest(
        "offset",
        oriented_extents=(
            OrientedExtent(
                np.eye(3),
                np.asarray((2.0, 1.5, 1.0)),
                np.asarray((0.2, -0.1, 0.3)),
            ),
        ),
    )

    paired = pack_irregular_slots(
        [request], (lower, upper), 19, separation=0.2
    )
    mapped = pack_irregular_slots(
        [request], {"lower": lower, "upper": upper}, 19, separation=0.2
    )

    assert _snapshot(paired) == _snapshot(mapped)
    placed = paired.placements[0]
    assert placed.slot_lower == pytest.approx(lower + 0.1)
    assert placed.aabb_lower == pytest.approx(lower + 0.2)
    assert np.all(placed.aabb_upper <= upper - 0.2)
    assert paired.report["box_lower"] == pytest.approx(lower)
    assert paired.report["box_upper"] == pytest.approx(upper)
    assert slot_module._box_lengths((lower, upper)) == pytest.approx(upper - lower)


def test_absolute_tolerance_does_not_scale_with_container_dimensions():
    requests = [
        IrregularSlotRequest(
            1,
            oriented_extents=(
                OrientedExtent(np.eye(3), np.asarray((999.5, 1.0, 1.0))),
            ),
        ),
        IrregularSlotRequest(
            2,
            oriented_extents=(
                OrientedExtent(np.eye(3), np.asarray((0.4, 1.0, 1.0))),
            ),
        ),
    ]

    result = pack_irregular_slots(
        requests, (1000.0, 1.0, 1.0), 7, tolerance=1.0e-3
    )

    assert len(result.placements) == 2
    assert result.report["free_space_pruning_tolerance"] == pytest.approx(1.0e-3)
    assert result.report["free_space_pruning_tolerance"] < 0.5


def test_oriented_extents_from_vertices_preserve_offset_and_are_reproducible():
    vertices = _box_vertices((2.0, 1.0, 0.5), offset=(0.7, -0.4, 0.2))
    first = oriented_extents_from_vertices(
        vertices, seed=17, particle_id="p-1", candidate_count=5
    )
    repeated = oriented_extents_from_vertices(
        vertices, seed=17, particle_id="p-1", candidate_count=5
    )

    assert len(first) == 5
    assert first[0].orientation == pytest.approx(np.eye(3))
    assert first[0].extents == pytest.approx((2.0, 1.0, 0.5))
    assert first[0].center_offset == pytest.approx((0.7, -0.4, 0.2))
    for candidate, copy in zip(first, repeated):
        assert candidate.orientation == pytest.approx(copy.orientation)
        assert candidate.extents == pytest.approx(copy.extents)
        assert candidate.center_offset == pytest.approx(copy.center_offset)
        assert not candidate.orientation.flags.writeable


def test_face_edge_frames_recover_tight_box_for_rotated_isotropic_mesh():
    angle = 0.37
    tilt = -0.61
    rotation_z = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rotation_y = np.array(
        [
            [np.cos(tilt), 0.0, np.sin(tilt)],
            [0.0, 1.0, 0.0],
            [-np.sin(tilt), 0.0, np.cos(tilt)],
        ]
    )
    vertices = _box_vertices((2.0, 2.0, 2.0)) @ (rotation_z @ rotation_y).T

    candidates = oriented_extents_from_vertices(
        vertices,
        facets=_BOX_FACETS,
        seed=41,
        particle_id=9,
        candidate_count=24,
    )

    volumes = [float(np.prod(item.extents)) for item in candidates]
    assert min(volumes) == pytest.approx(8.0, rel=1.0e-12)
    assert min(volumes) < volumes[0]


def test_impossible_capacity_has_an_explicit_structured_error():
    request = IrregularSlotRequest(
        1,
        oriented_extents=(OrientedExtent(np.eye(3), np.array((4.0, 4.0, 4.0))),),
    )

    with pytest.raises(IrregularSlotPackingError, match="no oriented AABB") as caught:
        pack_irregular_slots([request], (3.0, 3.0, 3.0), 1)

    assert caught.value.report["reason"] == "particle_does_not_fit"
    assert caught.value.report["particle_id"] == 1


def test_total_minimum_slot_volume_is_a_fail_fast_capacity_gate():
    requests = [
        IrregularSlotRequest(
            particle_id,
            oriented_extents=(OrientedExtent(np.eye(3), np.array((2.0, 2.0, 2.0))),),
        )
        for particle_id in (1, 2)
    ]

    with pytest.raises(IrregularSlotPackingError, match="exceeds") as caught:
        pack_irregular_slots(requests, (2.0, 2.0, 3.0), 5)

    assert caught.value.report == {
        "valid": False,
        "reason": "slot_volume_exceeds_container",
        "minimum_slot_volume": 16.0,
        "box_volume": 12.0,
    }


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (
            lambda: OrientedExtent(np.diag((1.0, 1.0, -1.0)), np.ones(3)),
            "proper rotation",
        ),
        (
            lambda: OrientedExtent(np.eye(3), np.array((1.0, 0.0, 1.0))),
            "strictly positive",
        ),
        (
            lambda: pack_irregular_slots(
                [
                    IrregularSlotRequest(1, vertices=_box_vertices((1.0, 1.0, 1.0))),
                    IrregularSlotRequest(1, vertices=_box_vertices((1.0, 1.0, 1.0))),
                ],
                (5.0, 5.0, 5.0),
                1,
            ),
            "identifiers must be unique",
        ),
        (
            lambda: pack_irregular_slots(
                [IrregularSlotRequest(1, vertices=_box_vertices((1.0, 1.0, 1.0)))],
                (5.0, 5.0, 5.0),
                1,
                separation=-0.1,
            ),
            "separation must be finite and non-negative",
        ),
    ],
)
def test_invalid_contract_inputs_are_rejected(call, message):
    with pytest.raises(IrregularSlotPackingError, match=message):
        call()
