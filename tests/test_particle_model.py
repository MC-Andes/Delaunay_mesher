from __future__ import annotations

from collections import Counter
import csv
import json
import math
from pathlib import Path

import pytest

from particle_model import (
    GRADATION_HEADER,
    GradationCSVError,
    GradationToleranceError,
    ParticleModelError,
    build_particle_model_plan,
    derive_seed,
    equivalent_diameter_from_measure,
    load_gradation_csv,
    particle_measure_from_diameter,
    particle_plan_to_dict,
    write_particle_model_outputs,
)


REFERENCE_GRADATION = Path("examples/gradation_case_001.csv")


def write_gradation(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "gradation.csv"
    path.write_text(body, encoding="utf-8")
    return path


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("diameter", [0.0625, 0.125, 0.375, 1.25])
def test_equivalent_measure_conversion_round_trip(dimension: int, diameter: float):
    measure = particle_measure_from_diameter(diameter, dimension)
    expected = math.pi * diameter**dimension / (4.0 if dimension == 2 else 6.0)
    assert measure == pytest.approx(expected, rel=1.0e-15)
    assert equivalent_diameter_from_measure(measure, dimension) == pytest.approx(
        diameter, rel=1.0e-15
    )


@pytest.mark.parametrize(
    ("function", "arguments", "message"),
    [
        (particle_measure_from_diameter, (0.0, 2), "strictly positive"),
        (particle_measure_from_diameter, (math.inf, 3), "finite"),
        (particle_measure_from_diameter, (1.0, 4), "exactly 2 or 3"),
        (equivalent_diameter_from_measure, (-1.0, 2), "strictly positive"),
        (equivalent_diameter_from_measure, (math.nan, 3), "finite"),
    ],
)
def test_measure_conversion_rejects_invalid_values(function, arguments, message):
    with pytest.raises(ParticleModelError, match=message):
        function(*arguments)


def test_loads_approved_gradation_with_exact_schema():
    rows = load_gradation_csv(REFERENCE_GRADATION)
    assert len(rows) == 5
    assert [row.class_id for row in rows] == [1, 2, 3, 4, 5]
    assert [row.diameter_in for row in rows] == [
        0.0625,
        0.125,
        0.1875,
        0.25,
        0.375,
    ]
    assert [row.particle_volume_percent for row in rows] == [10, 25, 30, 20, 15]
    assert math.fsum(row.requested_fraction for row in rows) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("", "file is empty"),
        ("diameter,percent\n1,100\n", "invalid header"),
        (
            "particle_volume_percent,diameter_in\n100,1\n",
            "invalid header",
        ),
        ("diameter_in,particle_volume_percent\n", "no gradation classes"),
        ("diameter_in,particle_volume_percent\n1\n", "row 2.*exactly 2"),
        ("diameter_in,particle_volume_percent\n1,100,extra\n", "row 2.*exactly 2"),
        ("diameter_in,particle_volume_percent\n\n", "row 2.*exactly 2"),
    ],
)
def test_gradation_csv_rejects_invalid_structure(
    tmp_path: Path, contents: str, message: str
):
    path = write_gradation(tmp_path, contents)
    with pytest.raises(GradationCSVError, match=message):
        load_gradation_csv(path)


@pytest.mark.parametrize(
    ("diameter", "percentage", "field", "problem"),
    [
        ("bad", "100", "diameter_in", "numeric"),
        ("nan", "100", "diameter_in", "finite"),
        ("inf", "100", "diameter_in", "finite"),
        ("0", "100", "diameter_in", "strictly positive"),
        ("-1", "100", "diameter_in", "strictly positive"),
        ("1", "bad", "particle_volume_percent", "numeric"),
        ("1", "NaN", "particle_volume_percent", "finite"),
        ("1", "-inf", "particle_volume_percent", "finite"),
        ("1", "0", "particle_volume_percent", "strictly positive"),
        ("1", "-10", "particle_volume_percent", "strictly positive"),
    ],
)
def test_gradation_csv_reports_row_field_and_bad_value(
    tmp_path: Path,
    diameter: str,
    percentage: str,
    field: str,
    problem: str,
):
    path = write_gradation(
        tmp_path,
        f"diameter_in,particle_volume_percent\n{diameter},{percentage}\n",
    )
    with pytest.raises(GradationCSVError) as raised:
        load_gradation_csv(path)
    message = str(raised.value)
    assert "row 2" in message
    assert field in message
    assert problem in message
    assert diameter in message or percentage in message


def test_gradation_csv_rejects_numerically_duplicate_diameters(tmp_path: Path):
    path = write_gradation(
        tmp_path,
        "diameter_in,particle_volume_percent\n0.125,50\n0.1250,50\n",
    )
    with pytest.raises(GradationCSVError, match="row 3.*duplicate.*row 2"):
        load_gradation_csv(path)


def test_gradation_csv_rejects_percentage_sum_with_values(tmp_path: Path):
    path = write_gradation(
        tmp_path,
        "diameter_in,particle_volume_percent\n0.1,20\n0.2,79\n",
    )
    with pytest.raises(GradationCSVError, match=r"sum to 99.*not 100.*values"):
        load_gradation_csv(path)


def test_gradation_csv_sum_tolerance_is_explicit(tmp_path: Path):
    path = write_gradation(
        tmp_path,
        "diameter_in,particle_volume_percent\n0.1,50\n0.2,50.0000005\n",
    )
    assert len(load_gradation_csv(path)) == 2
    with pytest.raises(GradationCSVError, match="sum to"):
        load_gradation_csv(path, percent_sum_tolerance=1.0e-8)


def test_gradation_csv_rejects_missing_path(tmp_path: Path):
    path = tmp_path / "missing.csv"
    with pytest.raises(GradationCSVError, match=r"Cannot read.*missing\.csv"):
        load_gradation_csv(path)


@pytest.mark.parametrize("dimension", [2, 3])
def test_integer_assignment_has_exact_count_and_one_per_class(dimension: int):
    plan = build_particle_model_plan(
        REFERENCE_GRADATION,
        spatial_dimension=dimension,
        particle_count=1000,
        particle_fraction=0.5,
        seed=20260824,
    )
    counts = [item.integer_count for item in plan.classes]
    assert plan.integer_counts == tuple(counts)
    assert plan.continuous_counts == tuple(
        item.continuous_count for item in plan.classes
    )
    assert plan.class_absolute_errors == tuple(
        item.absolute_error for item in plan.classes
    )
    assert sum(counts) == 1000
    assert min(counts) >= 1
    assert Counter(item.class_id for item in plan.instances) == {
        item.class_id: item.integer_count for item in plan.classes
    }


def test_reference_3d_plan_matches_exact_expected_solution():
    plan = build_particle_model_plan(
        REFERENCE_GRADATION,
        spatial_dimension=3,
        particle_count=1000,
        particle_fraction=0.50,
        gradation_tolerance=0.01,
        seed=20260824,
    )
    assert [item.integer_count for item in plan.classes] == [677, 217, 79, 22, 5]
    assert [item.continuous_count for item in plan.classes] == pytest.approx(
        [
            684.085510688836,
            213.77672209026125,
            76.00950118764845,
            21.377672209026127,
            4.750593824228028,
        ],
        rel=1.0e-14,
    )
    assert [item.realized_fraction for item in plan.classes] == pytest.approx(
        [
            0.09624680125106626,
            0.24680125106624964,
            0.3032413989195337,
            0.20017059994313335,
            0.15353994882001706,
        ],
        abs=1.0e-15,
    )
    assert plan.max_absolute_error == pytest.approx(
        0.0037531987489337476, abs=1.0e-15
    )
    assert plan.total_particle_measure == pytest.approx(0.8991684051656332, abs=1e-15)
    assert plan.domain_measure == pytest.approx(1.7983368103312663, abs=1e-15)
    assert plan.domain_side_length == pytest.approx(1.2160656223448028, abs=1e-15)
    assert plan.gradation_acceptable


def test_reference_2d_plan_is_independent_and_matches_expected_solution():
    plan = build_particle_model_plan(
        REFERENCE_GRADATION,
        spatial_dimension=2,
        particle_count=1000,
        particle_fraction=0.50,
        gradation_tolerance=0.01,
        seed=20260824,
    )
    assert [item.integer_count for item in plan.classes] == [466, 296, 159, 59, 20]
    assert [item.realized_fraction for item in plan.classes] == pytest.approx(
        [
            0.0982086406743941,
            0.24952581664910434,
            0.30158061116965224,
            0.19894625922023182,
            0.1517386722866175,
        ],
        abs=1.0e-15,
    )
    assert plan.total_particle_measure == pytest.approx(14.557477677034734, abs=1e-14)
    assert plan.domain_measure == pytest.approx(29.114955354069468, abs=1e-14)
    assert plan.domain_side_length == pytest.approx(5.395827587504021, abs=1e-15)
    assert plan.gradation_acceptable


def test_count_allocation_is_independent_of_seed_but_mixture_is_not():
    arguments = dict(
        gradation_file=REFERENCE_GRADATION,
        spatial_dimension=3,
        particle_count=1000,
        particle_fraction=0.5,
    )
    first = build_particle_model_plan(**arguments, seed=1)
    repeated = build_particle_model_plan(**arguments, seed=1)
    second = build_particle_model_plan(**arguments, seed=2)
    assert first == repeated
    assert first.classes == second.classes
    assert first.domain_side_length == second.domain_side_length
    assert [item.class_id for item in first.instances] != [
        item.class_id for item in second.instances
    ]
    assert len({first.mixture_seed, first.neper_seed, first.shape_seed}) == 3
    assert first.mixture_seed == derive_seed(1, "class-mixture")


def test_particle_and_cell_ids_are_stable_and_targets_close_domain_measure():
    plan = build_particle_model_plan(
        REFERENCE_GRADATION,
        spatial_dimension=3,
        particle_count=1000,
        particle_fraction=0.5,
        seed=20260824,
    )
    assert [item.particle_id for item in plan.instances] == list(range(1, 1001))
    assert plan.cell_assignments == tuple((index, index) for index in range(1, 1001))
    assert plan.container_targets == tuple(
        item.target_container_measure for item in plan.instances
    )
    assert math.fsum(plan.container_targets) == pytest.approx(
        plan.domain_measure, rel=1.0e-15
    )
    for item in plan.instances:
        assert item.target_container_measure == pytest.approx(
            item.target_particle_measure / plan.particle_fraction
        )


def test_minimum_one_constraint_with_particle_count_equal_to_classes(tmp_path: Path):
    path = write_gradation(
        tmp_path,
        "diameter_in,particle_volume_percent\n1,1\n2,1\n3,98\n",
    )
    plan = build_particle_model_plan(
        path,
        spatial_dimension=3,
        particle_count=3,
        particle_fraction=0.5,
        gradation_tolerance=1.0,
    )
    assert [item.integer_count for item in plan.classes] == [1, 1, 1]


def test_tolerance_failure_explains_integer_discretization_and_remedy():
    with pytest.raises(GradationToleranceError) as raised:
        build_particle_model_plan(
            REFERENCE_GRADATION,
            spatial_dimension=3,
            particle_count=5,
            particle_fraction=0.5,
            gradation_tolerance=0.01,
        )
    message = str(raised.value)
    assert "Integer-particle discretization" in message
    assert "Increase particle_count" in message
    assert "not rescaled" in message


def test_tolerance_can_be_inspected_without_enforcement():
    plan = build_particle_model_plan(
        REFERENCE_GRADATION,
        spatial_dimension=3,
        particle_count=5,
        particle_fraction=0.5,
        gradation_tolerance=0.01,
        enforce_tolerance=False,
    )
    assert not plan.gradation_acceptable
    assert plan.max_absolute_error > plan.gradation_tolerance


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"spatial_dimension": 1}, "exactly 2 or 3"),
        ({"particle_count": 4}, "integer >= number of classes"),
        ({"particle_count": 5.0}, "integer >= number of classes"),
        ({"particle_fraction": 0.0}, "strictly between 0 and 1"),
        ({"particle_fraction": 1.0}, "strictly between 0 and 1"),
        ({"particle_fraction": math.nan}, "strictly between 0 and 1"),
        ({"particle_fraction": None}, "strictly between 0 and 1"),
        ({"gradation_tolerance": -0.1}, "finite non-negative"),
        ({"gradation_tolerance": math.inf}, "finite non-negative"),
        ({"gradation_tolerance": None}, "finite non-negative"),
        ({"seed": 1.5}, "seed must be an integer"),
    ],
)
def test_plan_rejects_invalid_parameters(overrides, message):
    arguments = dict(
        spatial_dimension=3,
        particle_count=1000,
        particle_fraction=0.5,
        gradation_tolerance=0.01,
        seed=1,
    )
    arguments.update(overrides)
    with pytest.raises(ParticleModelError, match=message):
        build_particle_model_plan(REFERENCE_GRADATION, **arguments)


def test_plan_dictionary_exposes_counts_assignments_and_derived_seeds():
    plan = build_particle_model_plan(
        REFERENCE_GRADATION,
        spatial_dimension=3,
        particle_count=1000,
        particle_fraction=0.5,
        seed=20260824,
    )
    data = particle_plan_to_dict(plan)
    assert data["schema_version"] == 1
    assert data["integer_counts"] == [677, 217, 79, 22, 5]
    assert data["cell_assignments"][0] == {"particle_id": 1, "cell_id": 1}
    assert data["derived_seeds"] == {
        "class_mixture": plan.mixture_seed,
        "neper_candidates": plan.neper_seed,
        "particle_shapes": plan.shape_seed,
    }


def test_writes_all_stage_one_outputs_with_auditable_contents(tmp_path: Path):
    plan = build_particle_model_plan(
        REFERENCE_GRADATION,
        spatial_dimension=3,
        particle_count=1000,
        particle_fraction=0.5,
        seed=20260824,
    )
    paths = write_particle_model_outputs(plan, tmp_path / "nested" / "case")
    assert set(paths) == {
        "gradation_input.csv",
        "particle_plan.json",
        "gradation_report.csv",
        "particle_instances.csv",
        "particle_container_targets.txt",
    }
    assert all(path.is_file() for path in paths.values())

    with paths["gradation_input.csv"].open(newline="", encoding="utf-8") as handle:
        input_rows = list(csv.reader(handle))
    assert tuple(input_rows[0]) == GRADATION_HEADER
    assert len(input_rows) == 6

    json_plan = json.loads(paths["particle_plan.json"].read_text(encoding="utf-8"))
    assert json_plan["spatial_dimension"] == 3
    assert json_plan["integer_counts"] == [677, 217, 79, 22, 5]
    assert len(json_plan["instances"]) == 1000

    with paths["gradation_report.csv"].open(newline="", encoding="utf-8") as handle:
        report = list(csv.DictReader(handle))
    assert [int(row["integer_count"]) for row in report] == [677, 217, 79, 22, 5]
    assert all(row["acceptable"] == "true" for row in report)
    assert float(report[0]["gradation_tolerance_fraction"]) == 0.01

    with paths["particle_instances.csv"].open(newline="", encoding="utf-8") as handle:
        instances = list(csv.DictReader(handle))
    assert len(instances) == 1000
    assert instances[0]["particle_id"] == instances[0]["cell_id"] == "1"
    assert instances[-1]["particle_id"] == instances[-1]["cell_id"] == "1000"
    assert instances[0]["real_container_measure"] == ""

    targets = [
        float(value)
        for value in paths["particle_container_targets.txt"]
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(targets) == 1000
    assert targets == pytest.approx(plan.container_targets, rel=1.0e-15)
    assert math.fsum(targets) == pytest.approx(plan.domain_measure, rel=1.0e-15)


def test_output_files_are_byte_reproducible(tmp_path: Path):
    plan = build_particle_model_plan(
        REFERENCE_GRADATION,
        spatial_dimension=2,
        particle_count=1000,
        particle_fraction=0.5,
        seed=20260824,
    )
    first = write_particle_model_outputs(plan, tmp_path / "first")
    second = write_particle_model_outputs(plan, tmp_path / "second")
    for name in first:
        assert first[name].read_bytes() == second[name].read_bytes()
