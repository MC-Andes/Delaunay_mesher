from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from external_postprocess.campaign import derive_subseed, expand_campaign
from external_postprocess.cli import _make_shapes
from external_postprocess.config import load_config
from external_postprocess.packing.contact import evaluate_contacts
from external_postprocess.packing.exact_finish import independent_validate_exact
from external_postprocess.packing.irregular_slot_packing import pack_irregular_slots
from external_postprocess.packing.pybullet_sqp_exact import _metrics, _placed_from_slot
from external_postprocess.packing_benchmark import _validate_particle_preservation
from external_postprocess.size_sampling import sample_case


ROOT = Path(__file__).resolve().parents[1]
RUN_PRODUCTION = os.environ.get("RUN_IRREGULAR_SLOT_PRODUCTION_TESTS") == "1"


def _pose_digest(result) -> str:
    payload = [
        (
            placement.particle_id,
            placement.orientation_index,
            [float(value) for value in placement.translation],
            [float(value) for value in placement.orientation.flat],
        )
        for placement in result.placements
    ]
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":")).encode("ascii")
    ).hexdigest()


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(
    not RUN_PRODUCTION,
    reason=(
        "usar RUN_IRREGULAR_SLOT_PRODUCTION_TESTS=1 para los canarios "
        "productivos 3D"
    ),
)
@pytest.mark.parametrize(
    ("case_id", "expected_strategy", "repeat_for_determinism"),
    (
        (
            "CA1_A2_G1_R01",
            "deterministic_global_layers_maxrect",
            True,
        ),
        (
            "CA2_A2_G2_R01",
            "deterministic_global_layers_maxrect",
            True,
        ),
        (
            "CA3_A2_G3_R02",
            "deterministic_global_layers_maxrect",
            True,
        ),
        (
            "CA4_A1_G1_R02",
            "deterministic_terminal_layer_exact_continuation",
            True,
        ),
        (
            "CA4_A1_G4_R02",
            "deterministic_terminal_layer_exact_continuation",
            True,
        ),
        (
            "CA4_A2_G1_R01",
            "deterministic_terminal_layer_exact_continuation",
            True,
        ),
        (
            "CA4_A2_G4_R01",
            "deterministic_global_layers_maxrect",
            True,
        ),
        (
            "CA4_A3_G2_R02",
            "deterministic_terminal_layer_exact_continuation",
            True,
        ),
        (
            "CA4_A3_G4_R03",
            "deterministic_global_layers_maxrect",
            True,
        ),
    ),
)
def test_production_dense_cases_are_full_scale_deterministic_and_exactly_separated(
    case_id: str,
    expected_strategy: str,
    repeat_for_determinism: bool,
) -> None:
    if case_id == "CA4_A3_G4_R03" and sys.version_info < (3, 12):
        pytest.skip(
            "el canario extremo sella las geometrías del controller productivo Python 3.12"
        )
    config = load_config(
        ROOT / "examples/external_campaign_irregular_3d_w100_pybullet_sqp_exact.json"
    )
    case = next(item for item in expand_campaign(config) if item.case_id == case_id)
    shapes = _make_shapes(config, case, sample_case(config, case))
    placement_seed = derive_subseed(case.seed, "placement")

    packed = pack_irregular_slots(
        shapes,
        config.box,
        placement_seed,
        separation=float(config.placement["clearance"]),
        tolerance=float(config.placement["tolerance"]),
        orientation_candidates=24,
    )
    placed = _placed_from_slot(shapes, packed)
    lower = np.zeros(3)
    upper = np.asarray((config.box.Lx, config.box.Ly, config.box.Lz), dtype=float)

    assert len(packed.placements) == len(shapes)
    assert packed.report["strategy"] == expected_strategy
    expected_attempts = (
        1
        if expected_strategy == "deterministic_global_layers_maxrect"
        else 2
    )
    assert packed.report["structural_attempt_count"] == expected_attempts
    if expected_attempts == 2:
        assert packed.report["exact_free_space_reconstruction"] is True
        assert packed.report["frozen_placements_preserved"] is True
        assert packed.report["frozen_reconstruction_order"] == (
            "original_deterministic_layer_placement_order"
        )
        assert packed.report["residual_component_pruning"] is True
        assert packed.report["frozen_placement_count"] > 0
        assert packed.report["rolled_back_placement_count"] > 0
        assert packed.report["residual_particle_count"] == (
            len(shapes) - packed.report["frozen_placement_count"]
        )
    assert packed.report["aabb_inside_container"] is True
    assert packed.report["aabb_pairwise_interior_disjoint"] is True
    assert _metrics(
        evaluate_contacts(placed, lower, upper, tolerance=1.0e-9)
    ) == {
        "contact_count": 0,
        "wall_contact_count": 0,
        "sum_delta_squared": 0.0,
        "maximum_penetration": 0.0,
    }
    assert independent_validate_exact(
        placed, lower, upper, tolerance=1.0e-9
    ).valid
    assert _validate_particle_preservation(
        shapes, placed, expected_uniform_scale=1.0
    )["valid"]

    if repeat_for_determinism:
        repeated = pack_irregular_slots(
            shapes,
            config.box,
            placement_seed,
            separation=float(config.placement["clearance"]),
            tolerance=float(config.placement["tolerance"]),
            orientation_candidates=24,
        )
        assert _pose_digest(repeated) == _pose_digest(packed)
