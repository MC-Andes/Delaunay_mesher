from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from particle_container_solver import (
    ContainerSolverError,
    ContinuationProgress,
    build_container_target_plan,
    interpolate_container_targets,
    targets_in_neper_entity_order,
    write_target_file,
)
from particle_model import build_particle_model_plan


def _reference_plan():
    return build_particle_model_plan(
        Path("examples/gradation_case_001.csv"),
        spatial_dimension=3,
        particle_count=1000,
        particle_fraction=0.50,
        gradation_tolerance=0.01,
        seed=20260824,
    )


def _target_plan():
    plan = _reference_plan()
    targets = build_container_target_plan(
        [value.target_particle_measure for value in plan.instances],
        plan.container_targets,
        domain_measure=plan.domain_measure,
        spatial_dimension=plan.spatial_dimension,
        maximum_nominal_scale=0.95,
    )
    return plan, targets


def test_reference_water_filling_is_deterministic_and_preserves_invariants():
    plan, first = _target_plan()
    _, second = _target_plan()

    assert first == second
    assert first.gamma == pytest.approx(1.0 / 0.95**3)
    assert first.tau == pytest.approx(0.0012408962344932243)
    assert math.fsum(first.balanced_targets) == pytest.approx(
        plan.domain_measure, rel=1.0e-12
    )
    assert all(
        target > particle.target_particle_measure
        for target, particle in zip(first.balanced_targets, plan.instances)
    )
    strict_ratio = max(first.strict_targets) / min(first.strict_targets)
    balanced_ratio = max(first.balanced_targets) / min(first.balanced_targets)
    assert strict_ratio == pytest.approx(216.0)
    assert balanced_ratio < 26.0


@pytest.mark.parametrize("lambda_value", [0.0, 0.1, 0.5, 0.95, 1.0])
def test_interpolation_preserves_domain_and_nominal_containment(lambda_value: float):
    plan, target_plan = _target_plan()
    values = interpolate_container_targets(target_plan, lambda_value)

    assert math.fsum(values) == pytest.approx(plan.domain_measure, rel=1.0e-12)
    assert all(
        target > particle.target_particle_measure
        for target, particle in zip(values, plan.instances)
    )
    if lambda_value == 0.0:
        assert values == target_plan.balanced_targets
    if lambda_value == 1.0:
        assert values == target_plan.strict_targets


def test_adaptive_progress_accepts_and_rolls_back_with_bounds():
    progress = ContinuationProgress(0.0, 0.10)
    accepted = progress.accepted(maximum_step=0.20)
    assert accepted.lambda_value == pytest.approx(0.10)
    assert accepted.delta_lambda == pytest.approx(0.15)

    capped = accepted.accepted(maximum_step=0.20)
    assert capped.lambda_value == pytest.approx(0.25)
    assert capped.delta_lambda == pytest.approx(0.20)

    rejected = capped.rejected()
    assert rejected.lambda_value == pytest.approx(0.25)
    assert rejected.delta_lambda == pytest.approx(0.10)


def test_targets_are_converted_to_internal_neper_order():
    assert targets_in_neper_entity_order(
        (10.0, 20.0, 30.0), {1: 3, 2: 1, 3: 2}
    ) == (30.0, 10.0, 20.0)
    with pytest.raises(ContainerSolverError, match="permutacion"):
        targets_in_neper_entity_order((10.0, 20.0), {1: 1, 2: 1})


def test_target_file_and_report_values_are_finite_json(tmp_path: Path):
    _, target_plan = _target_plan()
    path = tmp_path / "targets.txt"
    write_target_file(path, target_plan.balanced_targets)
    values = tuple(float(value) for value in path.read_text().splitlines())
    assert values == target_plan.balanced_targets
    encoded = json.dumps(
        {
            "gamma": target_plan.gamma,
            "tau": target_plan.tau,
            "targets": list(values),
        },
        allow_nan=False,
    )
    assert "NaN" not in encoded and "Infinity" not in encoded


def test_incompatible_nominal_scale_is_rejected():
    with pytest.raises(ContainerSolverError, match="mas medida que el dominio"):
        build_container_target_plan(
            (1.0, 1.0),
            (1.25, 1.25),
            domain_measure=2.5,
            spatial_dimension=3,
            maximum_nominal_scale=0.5,
        )
