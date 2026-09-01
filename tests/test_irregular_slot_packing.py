from itertools import permutations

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


def _certified_layer_exhaustion_report() -> dict[str, object]:
    return {
        "valid": False,
        "reason": "global_layers_maxrect_exhausted",
        "strategy": "deterministic_global_layers_maxrect",
        "dimension": 3,
        "seed": 41,
        "box_lower": [0.0, 0.0, 0.0],
        "box_upper": [3.0, 3.0, 3.0],
        "slot_region_lower": [0.0, 0.0, 0.0],
        "slot_region_upper": [3.0, 3.0, 3.0],
        "separation": 0.0,
        "tolerance": 1.0e-10,
        "layer_axis": 1,
        "corner_policy": "lower_xz_corner_with_height_slack_first_layer_candidate",
        "global_dimension_priority": "descending_minimum_side_then_volume",
        "particle_id": 2,
        "rank": 2,
        "particle_count": 2,
        "layer_count": 1,
        "used_layer_height": 1.0,
        "remaining_layer_height": 2.0,
        "remaining_free_rectangle_count": 1,
        "placed_count": 1,
        "minimum_requested_slot_volume": 2.0,
        "occupied_slot_volume_before_failure": 1.0,
    }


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
    assert first.report["strategy"] == "deterministic_global_layers_maxrect"
    assert first.report["maxrect_capacity_gate"] is True
    assert first.report["structural_attempt_count"] == 1
    assert first.report["preceding_certified_layer_failure"] is None


def test_public_route_uses_one_layer_attempt_and_no_meb_when_layers_succeed(
    monkeypatch,
):
    original_layers = slot_module._pack_global_layers_maxrect
    original_meb = slot_module._pack_maximal_empty_boxes
    original_continuation = slot_module._pack_terminal_layer_exact_continuation
    calls = {"layers": 0, "continuation": 0, "meb": 0}

    def counted_layers(*args, **kwargs):
        calls["layers"] += 1
        return original_layers(*args, **kwargs)

    def counted_meb(*args, **kwargs):
        calls["meb"] += 1
        return original_meb(*args, **kwargs)

    def counted_continuation(*args, **kwargs):
        calls["continuation"] += 1
        return original_continuation(*args, **kwargs)

    monkeypatch.setattr(slot_module, "_pack_global_layers_maxrect", counted_layers)
    monkeypatch.setattr(slot_module, "_pack_maximal_empty_boxes", counted_meb)
    monkeypatch.setattr(
        slot_module,
        "_pack_terminal_layer_exact_continuation",
        counted_continuation,
    )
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

    assert calls == {"layers": 1, "continuation": 0, "meb": 0}
    assert not hasattr(slot_module, "_pack_concentrated_guillotine")
    assert result.report["strategy"] == "deterministic_global_layers_maxrect"
    assert result.report["portfolio_order"] == [
        "deterministic_global_layers_maxrect",
        "deterministic_terminal_layer_exact_continuation",
    ]
    assert result.report["structural_attempt_count"] == 1
    initialization = {
        "strategy": result.report["strategy"],
        "placement_seed": 41,
        "executed_restart_count": 0,
        "structural_attempt_count": 1,
        "sat_separated_growth": None,
        "slot_capacity_gate": result.report,
    }
    assert slot_module.certified_slot_portfolio_problems(
        initialization,
        particle_count=1,
        seed=41,
        box_lower=[0.0, 0.0, 0.0],
        box_upper=[3.0, 3.0, 3.0],
        separation=0.0,
        tolerance=1.0e-10,
    ) == ()


def test_public_route_rejects_public_exhaustion_without_private_state(
    monkeypatch,
):
    calls = {"layers": 0, "continuation": 0, "meb": 0}
    failure = _certified_layer_exhaustion_report()

    def exhausted_layers(*args, **kwargs):
        calls["layers"] += 1
        raise IrregularSlotPackingError("exhausted", report=failure)

    def forbidden_continuation(*args, **kwargs):
        calls["continuation"] += 1
        raise AssertionError("continuation must be unreachable")

    def forbidden_meb(*args, **kwargs):
        calls["meb"] += 1
        raise AssertionError("full MEB must be unreachable")

    monkeypatch.setattr(slot_module, "_pack_global_layers_maxrect", exhausted_layers)
    monkeypatch.setattr(
        slot_module,
        "_pack_terminal_layer_exact_continuation",
        forbidden_continuation,
    )
    monkeypatch.setattr(slot_module, "_pack_maximal_empty_boxes", forbidden_meb)
    requests = [
        IrregularSlotRequest(
            particle_id,
            oriented_extents=(
                OrientedExtent(np.eye(3), np.asarray((1.0, 1.0, 1.0))),
            ),
        )
        for particle_id in (1, 2)
    ]

    with pytest.raises(
        IrregularSlotPackingError,
        match="missing authentic partial state",
    ):
        pack_irregular_slots(requests, (3.0, 3.0, 3.0), 41)

    assert calls == {"layers": 1, "continuation": 0, "meb": 0}


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    (
        ("valid", True),
        ("particle_count", 1),
        ("rank", 1),
        ("used_layer_height", 0.0),
        ("minimum_requested_slot_volume", None),
        ("occupied_slot_volume_before_failure", float("nan")),
    ),
)
def test_public_route_rejects_false_layer_exhaustion_before_continuation(
    monkeypatch,
    field,
    invalid_value,
):
    failure = _certified_layer_exhaustion_report()
    failure[field] = invalid_value
    calls = {"continuation": 0}

    def false_exhaustion(*args, **kwargs):
        raise IrregularSlotPackingError("false exhaustion", report=failure)

    def counted_continuation(*args, **kwargs):
        calls["continuation"] += 1
        raise AssertionError("continuation must be unreachable")

    monkeypatch.setattr(slot_module, "_pack_global_layers_maxrect", false_exhaustion)
    monkeypatch.setattr(
        slot_module,
        "_pack_terminal_layer_exact_continuation",
        counted_continuation,
    )
    requests = [
        IrregularSlotRequest(
            particle_id,
            oriented_extents=(
                OrientedExtent(np.eye(3), np.asarray((1.0, 1.0, 1.0))),
            ),
        )
        for particle_id in (1, 2)
    ]

    with pytest.raises(
        IrregularSlotPackingError,
        match="uncertified global layers/maxrect failure",
    ):
        pack_irregular_slots(requests, (3.0, 3.0, 3.0), 41)
    assert calls["continuation"] == 0


def test_real_small_layer_exhaustion_rolls_terminal_layer_and_continues_once(
    monkeypatch,
):
    dimensions = (
        (3.1, 3.15, 1.5),
        (1.21, 2.37, 1.86),
        (2.3, 2.44, 2.29),
        (2.2, 2.62, 1.7),
        (3.01, 2.41, 1.05),
        (3.14, 2.34, 2.06),
        (2.62, 2.36, 1.64),
        (1.12, 3.09, 3.13),
        (1.58, 1.35, 2.84),
    )
    requests = [
        IrregularSlotRequest(
            particle_id,
            oriented_extents=tuple(
                OrientedExtent(np.eye(3), np.asarray(extents))
                for extents in sorted(set(permutations(lengths)))
            ),
        )
        for particle_id, lengths in enumerate(dimensions)
    ]
    with pytest.raises(IrregularSlotPackingError) as caught:
        slot_module._pack_global_layers_maxrect(requests, (5.0, 5.0, 5.0), 41)
    failure = caught.value.report
    partial_state = caught.value._partial_state
    assert slot_module.global_layers_maxrect_failure_problems(
        failure,
        particle_count=len(requests),
        seed=41,
        box_lower=[0.0, 0.0, 0.0],
        box_upper=[5.0, 5.0, 5.0],
        separation=0.0,
        tolerance=1.0e-10,
    ) == ()

    original_continuation = slot_module._pack_terminal_layer_exact_continuation
    calls = {"continuation": 0, "meb": 0}

    def counted_continuation(*args, **kwargs):
        calls["continuation"] += 1
        return original_continuation(*args, **kwargs)

    def forbidden_meb(*args, **kwargs):
        calls["meb"] += 1
        raise AssertionError("full MEB must be unreachable")

    monkeypatch.setattr(
        slot_module,
        "_pack_terminal_layer_exact_continuation",
        counted_continuation,
    )
    monkeypatch.setattr(slot_module, "_pack_maximal_empty_boxes", forbidden_meb)
    result = pack_irregular_slots(requests, (5.0, 5.0, 5.0), 41)
    repeated = pack_irregular_slots(requests[::-1], (5.0, 5.0, 5.0), 41)

    assert calls == {"continuation": 2, "meb": 0}
    assert _snapshot(result) == _snapshot(repeated)
    assert result.report["strategy"] == (
        "deterministic_terminal_layer_exact_continuation"
    )
    assert result.report["preceding_certified_layer_failure"] == failure
    assert result.report["structural_attempt_count"] == 2
    assert result.report["exact_free_space_reconstruction"] is True
    assert result.report["frozen_reconstruction_order"] == (
        "original_deterministic_layer_placement_order"
    )
    assert result.report["residual_component_pruning"] is True
    assert result.report["frozen_placements_preserved"] is True
    assert result.report["rolled_back_placement_count"] > 0
    terminal_lower = max(
        lower for lower, _upper in partial_state.layer_bounds
    )
    assert result.report["terminal_layer_lower"] == terminal_lower
    assert (
        result.report["frozen_placement_count"]
        + result.report["rolled_back_placement_count"]
        == failure["placed_count"]
    )
    assert result.report["residual_particle_count"] == (
        len(requests) - result.report["frozen_placement_count"]
    )
    assert len(result.report["frozen_placements_sha256"]) == 64
    frozen = tuple(
        item
        for item in partial_state.placements
        if item.slot_lower[1] != terminal_lower
    )
    assert result.report["frozen_placements_sha256"] == (
        slot_module._placements_sha256(frozen)
    )
    result_by_id = {item.particle_id: item for item in result.placements}
    for placed in frozen:
        preserved = result_by_id[placed.particle_id]
        assert preserved.orientation_index == placed.orientation_index
        for name in (
            "translation",
            "orientation",
            "aabb_lower",
            "aabb_upper",
            "slot_lower",
            "slot_upper",
        ):
            assert np.array_equal(getattr(preserved, name), getattr(placed, name))

    initialization = {
        "strategy": result.report["strategy"],
        "placement_seed": 41,
        "executed_restart_count": 0,
        "structural_attempt_count": 2,
        "sat_separated_growth": None,
        "slot_capacity_gate": result.report,
    }
    certificate_args = {
        "particle_count": len(requests),
        "seed": 41,
        "box_lower": [0.0, 0.0, 0.0],
        "box_upper": [5.0, 5.0, 5.0],
        "separation": 0.0,
        "tolerance": 1.0e-10,
    }
    assert slot_module.certified_slot_portfolio_problems(
        initialization, **certificate_args
    ) == ()

    for key, value in (
        ("frozen_placement_count", failure["placed_count"]),
        ("rolled_back_placement_count", 0),
        ("residual_particle_count", 1),
        ("exact_free_space_reconstruction", False),
        ("residual_component_pruning", False),
        ("frozen_reconstruction_order", "particle_id_order"),
        ("frozen_placements_preserved", False),
        ("frozen_placements_sha256", "0" * 63),
    ):
        tampered_gate = dict(result.report)
        tampered_gate[key] = value
        tampered = dict(initialization)
        tampered["slot_capacity_gate"] = tampered_gate
        assert slot_module.certified_slot_portfolio_problems(
            tampered, **certificate_args
        )

    for forbidden_token in (
        "guillotine",
        "restart",
        "retry",
        "rescue",
        "fallback",
        "pybullet",
        "sqp",
        "sat",
    ):
        tampered_gate = dict(result.report)
        tampered_preceding = dict(failure)
        forbidden_key = f"{forbidden_token}_attempt"
        tampered_preceding["diagnostics"] = {
            "history": [{forbidden_key: 1}]
        }
        tampered_gate["preceding_certified_layer_failure"] = tampered_preceding
        tampered = dict(initialization)
        tampered["slot_capacity_gate"] = tampered_gate
        problems = slot_module.certified_slot_portfolio_problems(
            tampered, **certificate_args
        )
        expected_path = (
            "slot_capacity_gate.preceding_certified_layer_failure."
            f"diagnostics.history[0].{forbidden_key}"
        )
        assert any(expected_path in problem for problem in problems)


def test_terminal_continuation_exhaustion_reports_one_sealed_second_attempt():
    dimensions = (
        (1.62, 2.87, 2.56),
        (1.82, 1.67, 2.36),
        (1.29, 2.55, 3.25),
        (1.45, 3.27, 2.53),
        (1.05, 1.95, 3.10),
        (2.61, 1.65, 2.71),
        (1.37, 1.01, 1.22),
        (1.68, 2.01, 1.49),
        (2.92, 1.30, 1.14),
        (1.04, 2.36, 3.02),
        (2.36, 3.22, 2.68),
        (3.04, 3.22, 2.22),
    )
    requests = [
        IrregularSlotRequest(
            particle_id,
            oriented_extents=tuple(
                OrientedExtent(np.eye(3), np.asarray(extents))
                for extents in sorted(set(permutations(lengths)))
            ),
        )
        for particle_id, lengths in enumerate(dimensions)
    ]

    with pytest.raises(IrregularSlotPackingError) as caught:
        pack_irregular_slots(requests, (5.0, 5.0, 5.0), 41)

    report = caught.value.report
    preceding = report["preceding_certified_layer_failure"]
    assert report["reason"] == "terminal_layer_exact_continuation_exhausted"
    assert report["strategy"] == "deterministic_terminal_layer_exact_continuation"
    assert report["selected_strategy"] == report["strategy"]
    assert report["structural_attempt_count"] == 2
    assert report["frozen_placements_preserved"] is True
    assert report["exact_free_space_reconstruction"] is True
    assert report["terminal_layer_selected_by_maximum_lower"] is True
    assert report["rolled_back_placement_count"] > 0
    assert (
        report["frozen_placement_count"] + report["rolled_back_placement_count"]
        == preceding["placed_count"]
    )
    assert report["residual_particle_count"] == (
        len(requests) - report["frozen_placement_count"]
    )
    assert slot_module._forbidden_slot_gate_rescue_paths(report) == ()


def test_terminal_continuation_rejects_zero_frozen_placements(monkeypatch):
    requests = [
        IrregularSlotRequest(
            particle_id,
            oriented_extents=(
                OrientedExtent(np.eye(3), np.asarray((1.1, 1.1, 1.8))),
            ),
        )
        for particle_id in (1, 2)
    ]
    original_selector = slot_module._select_maximal_empty_box_candidate
    calls = {"selector": 0}

    def counted_selector(*args, **kwargs):
        calls["selector"] += 1
        return original_selector(*args, **kwargs)

    monkeypatch.setattr(
        slot_module,
        "_select_maximal_empty_box_candidate",
        counted_selector,
    )
    with pytest.raises(
        IrregularSlotPackingError,
        match="requires frozen placements",
    ) as caught:
        pack_irregular_slots(requests, (2.0, 2.0, 2.0), 41)

    report = caught.value.report
    assert calls["selector"] == 0
    assert report["reason"] == (
        "terminal_layer_exact_continuation_requires_frozen_placements"
    )
    assert report["frozen_placement_count"] == 0
    assert report["rolled_back_placement_count"] == 1
    assert report["residual_particle_count"] == len(requests)
    assert report["structural_attempt_count"] == 2
    assert report["preceding_certified_layer_failure"]["placed_count"] == 1


def test_public_route_does_not_rescue_non_exhaustion_layer_errors(monkeypatch):
    calls = {"continuation": 0}

    def invalid_layers(*args, **kwargs):
        raise IrregularSlotPackingError(
            "invalid", report={"valid": False, "reason": "particle_does_not_fit"}
        )

    def counted_continuation(*args, **kwargs):
        calls["continuation"] += 1
        raise AssertionError("continuation must be unreachable")

    monkeypatch.setattr(slot_module, "_pack_global_layers_maxrect", invalid_layers)
    monkeypatch.setattr(
        slot_module,
        "_pack_terminal_layer_exact_continuation",
        counted_continuation,
    )

    with pytest.raises(IrregularSlotPackingError, match="invalid"):
        pack_irregular_slots(
            [
                IrregularSlotRequest(
                    1,
                    oriented_extents=(
                        OrientedExtent(np.eye(3), np.ones(3)),
                    ),
                )
            ],
            (3.0, 3.0, 3.0),
            41,
        )
    assert calls["continuation"] == 0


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
