from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

import neper_delaunay as pipeline
from neper_delaunay import (
    MeshData,
    PipelineError,
    analyze_tessellation,
    automatic_mesh_size,
    build_parser,
    equivalent_diameter_to_volume,
    morphology_arguments,
    regular_grid_shape,
    resolve_inclusion_plan,
    select_inclusion_cell_ids,
    tessellation_3d_irregularity_report,
    validate_mesh,
    volume_to_equivalent_diameter,
)


def test_automatic_mesh_size_scales_with_cell_count():
    coarse = automatic_mesh_size((1.0, 1.0, 1.0), 8)
    fine = automatic_mesh_size((1.0, 1.0, 1.0), 64)
    assert coarse == pytest.approx(2.0 * fine)


def test_analyze_tessellation_accepts_complete_domain(tmp_path: Path):
    stats = tmp_path / "tessellation.stcell"
    stats.write_text(
        "1 0.49 6 0.2 0.2 0.2 0.8\n"
        "2 0.51 7 0.7 0.7 0.7 0.9\n",
        encoding="utf-8",
    )
    report = analyze_tessellation(stats, 2, (1.0, 1.0, 1.0))
    assert report["valid"]
    assert report["faces_per_cell"]["min"] == 6
    assert report["cell_volume"]["relative_difference"] == pytest.approx(0.04)


def test_analyze_tessellation_rejects_face_outside_limits(tmp_path: Path):
    stats = tmp_path / "tessellation.stcell"
    stats.write_text(
        "1 0.5 6 0.2 0.2 0.2 0.8\n"
        "2 0.5 11 0.7 0.7 0.7 0.9\n",
        encoding="utf-8",
    )
    with pytest.raises(PipelineError, match="faces_within_limits"):
        analyze_tessellation(stats, 2, (1.0, 1.0, 1.0))


def test_analyze_tessellation_rejects_global_volume_difference(tmp_path: Path):
    stats = tmp_path / "tessellation.stcell"
    stats.write_text(
        "1 0.48 6 0.2 0.2 0.2 0.8\n"
        "2 0.52 6 0.7 0.7 0.7 0.9\n",
        encoding="utf-8",
    )
    # Cada celda se desvia solo 4 %, pero entre los dos extremos hay 8 %.
    with pytest.raises(PipelineError, match="volume_difference_within_limit"):
        analyze_tessellation(stats, 2, (1.0, 1.0, 1.0))
    report = json.loads((tmp_path / "tessellation_report.json").read_text())
    assert report["violations"]["volume_cell_ids"] == [1, 2]


def test_irregular_validation_requires_more_than_one_face_count(tmp_path: Path):
    stats = tmp_path / "tessellation.stcell"
    stats.write_text(
        "1 0.5 6 0.2 0.2 0.2 0.8\n"
        "2 0.5 6 0.7 0.7 0.7 0.9\n",
        encoding="utf-8",
    )
    with pytest.raises(PipelineError, match="face_count_variation"):
        analyze_tessellation(
            stats,
            2,
            (1.0, 1.0, 1.0),
            require_irregular=True,
        )


def test_irregular_validation_rejects_geometrically_uniform_cells(tmp_path: Path):
    stats = tmp_path / "tessellation.stcell"
    stats.write_text(
        "1 0.5 6 0.2 0.2 0.2 0.8\n"
        "2 0.5 7 0.7 0.7 0.7 0.8\n",
        encoding="utf-8",
    )
    with pytest.raises(PipelineError, match="geometric_irregularity"):
        analyze_tessellation(
            stats,
            2,
            (1.0, 1.0, 1.0),
            require_irregular=True,
        )


def test_minimize_mode_reports_faces_without_enforcing_range(tmp_path: Path):
    stats = tmp_path / "tessellation.stcell"
    stats.write_text(
        "1 0.49 6 0.2 0.2 0.2 0.8\n"
        "2 0.51 17 0.7 0.7 0.7 0.9\n",
        encoding="utf-8",
    )
    (tmp_path / "irregularity_report.json").write_text(
        json.dumps({"valid": True}), encoding="utf-8"
    )
    report = analyze_tessellation(
        stats,
        2,
        (1.0, 1.0, 1.0),
        require_irregular=True,
        enforce_face_limits=False,
    )
    assert report["valid"]
    assert not report["checks"]["faces_within_limits"]
    assert "faces_within_limits" not in report["required_checks"]
    assert not report["observations"]["faces_within_requested_limits"]
    assert not report["constraints"]["face_limits_enforced"]


def test_irregular_is_the_default_morphology():
    arguments = build_parser().parse_args([])
    assert arguments.morphology == "irregular"
    assert arguments.face_mode == "minimize"


def test_parser_accepts_tessellation_only_mode():
    arguments = build_parser().parse_args(["--mesher", "none"])
    assert arguments.mesher == "none"


def test_tessellation_only_skips_gmsh_mesh_size_and_all_meshers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    arguments = build_parser().parse_args(
        [
            "--mesher",
            "none",
            "--morphology",
            "voronoi",
            "--mesh-size",
            "-2",
            "--quality-threshold",
            "-1",
            "--outdir",
            str(tmp_path),
        ]
    )
    executable_requests = []

    def fake_find_executable(name: str) -> Path:
        executable_requests.append(name)
        if name == "gmsh":
            raise AssertionError("No se debe buscar Gmsh")
        return Path("/fake/neper")

    def fake_generate(**kwargs):
        assert kwargs["inclusion_plan"] is None
        return tuple(
            tmp_path / f"tessellation.{suffix}"
            for suffix in ("tess", "geo", "stcell")
        )

    def fail_mesher(*args, **kwargs):
        raise AssertionError("No se debe ejecutar ninguna funcion de mallado")

    monkeypatch.setattr(pipeline, "find_executable", fake_find_executable)
    monkeypatch.setattr(pipeline, "tool_version", lambda executable: "fake")
    monkeypatch.setattr(pipeline, "generate_tessellation", fake_generate)
    monkeypatch.setattr(
        pipeline,
        "analyze_tessellation",
        lambda *args, **kwargs: {"valid": True},
    )
    monkeypatch.setattr(pipeline, "mesh_with_neper", fail_mesher)
    monkeypatch.setattr(pipeline, "mesh_surface_with_neper", fail_mesher)
    monkeypatch.setattr(pipeline, "mesh_with_gmsh", fail_mesher)

    summary = pipeline.run_pipeline(arguments)

    assert executable_requests == ["neper"]
    assert summary["valid"]
    assert summary["configuration"]["mesh_size"] is None
    assert summary["environment"]["gmsh"] is None
    assert summary["meshes"] == {}
    assert json.loads((tmp_path / "summary.json").read_text())["meshes"] == {}
    assert not list(tmp_path.glob("mesh_neper.*"))
    assert not list(tmp_path.glob("mesh_gmsh.*"))


def test_volume_and_equivalent_diameter_are_inverse():
    diameter = 0.42
    volume = equivalent_diameter_to_volume(diameter)
    assert volume == pytest.approx(math.pi * diameter**3 / 6.0)
    assert volume_to_equivalent_diameter(volume) == pytest.approx(diameter)


def test_inclusion_plan_from_count_and_volume_fraction():
    plan = resolve_inclusion_plan(
        cells=20,
        dimensions=(1.0, 1.0, 1.0),
        seed=4,
        inclusion_count=4,
        inclusion_volume_fraction=0.10,
    )
    assert plan is not None
    assert plan.count == 4
    assert plan.cell_volume == pytest.approx(0.025)
    assert plan.matrix_cell_volume == pytest.approx(0.9 / 16)
    assert math.fsum(plan.target_volumes) == pytest.approx(1.0)


def test_inclusion_plan_from_cell_fraction_and_diameter():
    inclusion_volume = 0.03
    diameter = volume_to_equivalent_diameter(inclusion_volume)
    plan = resolve_inclusion_plan(
        cells=10,
        dimensions=(1.0, 1.0, 1.0),
        seed=4,
        inclusion_cell_fraction=0.20,
        inclusion_equivalent_diameter=diameter,
    )
    assert plan is not None
    assert plan.count == 2
    assert plan.cell_volume == pytest.approx(inclusion_volume)
    assert plan.volume_fraction == pytest.approx(0.06)


def test_inclusion_plan_from_volume_fraction_and_size():
    plan = resolve_inclusion_plan(
        cells=20,
        dimensions=(1.0, 1.0, 1.0),
        seed=4,
        inclusion_volume_fraction=0.20,
        inclusion_cell_volume=0.05,
    )
    assert plan is not None
    assert plan.count == 4
    assert plan.volume_fraction == pytest.approx(0.20)
    assert plan.rounding is not None
    assert plan.rounding["selected"]["absolute_error"] == pytest.approx(0.0)


def test_inclusion_count_rounding_reports_both_neighbors_when_too_inexact():
    with pytest.raises(PipelineError) as error:
        resolve_inclusion_plan(
            cells=10,
            dimensions=(1.0, 1.0, 1.0),
            seed=4,
            inclusion_volume_fraction=0.20,
            inclusion_cell_volume=0.06,
            volume_fraction_tolerance=0.01,
        )
    message = str(error.value)
    assert "Inferior: n=3" in message
    assert "superior: n=4" in message
    assert "desviacion" in message


@pytest.mark.parametrize(
    "options",
    [
        {"inclusion_count": 1},
        {
            "inclusion_count": 1,
            "inclusion_cell_fraction": 0.2,
            "inclusion_volume_fraction": 0.1,
        },
        {
            "inclusion_count": 1,
            "inclusion_cell_volume": 0.1,
            "inclusion_equivalent_diameter": 0.2,
        },
        {"inclusion_count": 10, "inclusion_volume_fraction": 0.2},
        {"inclusion_count": 1, "inclusion_volume_fraction": 1.0},
        {"inclusion_count": 1, "inclusion_cell_volume": -0.1},
    ],
)
def test_impossible_or_overspecified_inclusion_plans_are_rejected(options):
    with pytest.raises(PipelineError):
        resolve_inclusion_plan(
            cells=10,
            dimensions=(1.0, 1.0, 1.0),
            seed=3,
            **options,
        )


def test_inclusion_ids_are_deterministic_for_the_seed():
    first = select_inclusion_cell_ids(20, 4, 77)
    second = select_inclusion_cell_ids(20, 4, 77)
    third = select_inclusion_cell_ids(20, 4, 78)
    assert first == second
    assert first != third
    assert len(set(first)) == 4


def _write_population_stats(
    path: Path,
    plan,
    overrides: dict[int, float] | None = None,
) -> None:
    overrides = overrides or {}
    rows = []
    for cell_id, target in enumerate(plan.target_volumes, start=1):
        volume = overrides.get(cell_id, target)
        faces = 6 + cell_id % 2
        rows.append(
            f"{cell_id} {volume:.17g} {faces} 0.2 0.3 0.4 "
            f"{0.7 + cell_id * 0.01:.8g}\n"
        )
    path.write_text("".join(rows), encoding="utf-8")


def test_bimodal_tessellation_is_validated_by_population(tmp_path: Path):
    plan = resolve_inclusion_plan(
        cells=4,
        dimensions=(1.0, 1.0, 1.0),
        seed=9,
        inclusion_count=2,
        inclusion_volume_fraction=0.20,
    )
    assert plan is not None
    stats = tmp_path / "tessellation.stcell"
    _write_population_stats(stats, plan)

    report = analyze_tessellation(stats, 4, (1.0, 1.0, 1.0), inclusion_plan=plan)

    assert report["valid"]
    assert report["cell_volume"]["relative_difference"] is None
    assert not report["cell_volume"]["global_extremes_compared_for_acceptance"]
    assert report["volume_populations"]["inclusions"]["target"] == pytest.approx(
        0.1
    )
    assert report["volume_populations"]["matrix"]["target"] == pytest.approx(0.4)
    inclusion_report = json.loads((tmp_path / "inclusion_report.json").read_text())
    assert inclusion_report["valid"]
    assert inclusion_report["inclusion_cell_ids"] == list(plan.inclusion_cell_ids)


def test_inclusion_volume_fraction_is_checked_separately(tmp_path: Path):
    plan = resolve_inclusion_plan(
        cells=4,
        dimensions=(1.0, 1.0, 1.0),
        seed=9,
        inclusion_count=2,
        inclusion_volume_fraction=0.20,
    )
    assert plan is not None
    overrides = {
        **{cell_id: 0.11 for cell_id in plan.inclusion_cell_ids},
        **{cell_id: 0.39 for cell_id in plan.matrix_cell_ids},
    }
    stats = tmp_path / "tessellation.stcell"
    _write_population_stats(stats, plan, overrides)

    report = analyze_tessellation(
        stats,
        4,
        (1.0, 1.0, 1.0),
        max_volume_difference=0.20,
        inclusion_plan=plan,
        raise_on_invalid=False,
    )

    assert report["checks"]["inclusion_volume_difference_within_limit"]
    assert report["checks"]["matrix_volume_difference_within_limit"]
    assert not report["checks"]["inclusion_volume_fraction_within_tolerance"]
    assert report["inclusion_volume_fraction"]["actual"] == pytest.approx(0.22)
    assert not report["valid"]


@pytest.mark.parametrize("population", ["inclusions", "matrix"])
def test_population_validation_detects_excessive_internal_spread(
    tmp_path: Path, population: str
):
    plan = resolve_inclusion_plan(
        cells=4,
        dimensions=(1.0, 1.0, 1.0),
        seed=9,
        inclusion_count=2,
        inclusion_volume_fraction=0.20,
    )
    assert plan is not None
    ids = (
        plan.inclusion_cell_ids
        if population == "inclusions"
        else plan.matrix_cell_ids
    )
    target = (
        plan.cell_volume
        if population == "inclusions"
        else plan.matrix_cell_volume
    )
    delta = target * 0.03
    stats = tmp_path / "tessellation.stcell"
    _write_population_stats(
        stats,
        plan,
        {ids[0]: target - delta, ids[1]: target + delta},
    )

    report = analyze_tessellation(
        stats,
        4,
        (1.0, 1.0, 1.0),
        inclusion_plan=plan,
        raise_on_invalid=False,
    )

    assert not report["valid"]
    check_prefix = "inclusion" if population == "inclusions" else "matrix"
    assert not report["checks"][
        f"{check_prefix}_volume_difference_within_limit"
    ]


def test_per_cell_irregularity_rejects_a_regular_tetrahedron(tmp_path: Path):
    tessellation = tmp_path / "regular.tess"
    tessellation.write_text(
        "***tess\n"
        " **vertex\n4\n"
        "1 0 0 0 0\n2 1 0 0 0\n"
        "3 0.5 0.866025403784 0 0\n"
        "4 0.5 0.288675134595 0.816496580928 0\n"
        " **edge\n6\n"
        "1 1 2 0\n2 2 3 0\n3 3 1 0\n"
        "4 1 4 0\n5 2 4 0\n6 3 4 0\n"
        " **face\n4\n"
        "1 3 1 2 3\n3 1 2 3\n0 0 0 1\n0 0 0 0 0\n"
        "2 3 1 2 4\n3 1 5 -4\n0 0 -0.942809 0.333333\n0 0 0 0 0\n"
        "3 3 2 3 4\n3 2 6 -5\n0 0.816497 0.471405 0.333333\n0 0 0 0 0\n"
        "4 3 3 1 4\n3 3 4 -6\n0 -0.816497 0.471405 0.333333\n0 0 0 0 0\n"
        " **polyhedron\n1\n1 4 1 2 3 4\n"
        "***end\n",
        encoding="utf-8",
    )
    report = tessellation_3d_irregularity_report(tessellation)
    assert not report["valid"]
    assert report["failed_cell_ids"] == [1]
    assert report[
        "minimum_observed_edge_length_coefficient_of_variation"
    ] == pytest.approx(0.0, abs=1e-10)


def test_constrained_morphology_uses_balanced_exact_factorization():
    shape = regular_grid_shape((1.0, 1.0, 1.0), 100)
    assert math.prod(shape) == 100
    assert sorted(shape) == [4, 5, 5]
    assert morphology_arguments("constrained", (1.0, 1.0, 1.0), 100) == [
        "-morpho",
        f"cube({shape[0]},{shape[1]},{shape[2]})",
    ]


def test_validate_regular_tetrahedron():
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, np.sqrt(3.0) / 2.0, 0.0],
            [0.5, np.sqrt(3.0) / 6.0, np.sqrt(2.0 / 3.0)],
        ]
    )
    mesh = MeshData(
        node_ids=np.arange(1, 5),
        points=points,
        element_ids=np.array([1]),
        gmsh_element_type=4,
        connectivity_ids=np.array([[1, 2, 3, 4]]),
        connectivity=np.array([[0, 1, 2, 3]]),
        physical_ids=np.array([1]),
        total_element_count=1,
    )
    expected_volume = np.sqrt(2.0) / 12.0
    report = validate_mesh(
        mesh,
        dimensions=(1.0, 1.0, expected_volume),
        expected_physical_volumes=1,
        quality_threshold=0.99,
    )
    # El dominio de validacion es un cuboide, no el tetraedro aislado; aun asi
    # la metrica geometrica elemental debe reconocer la calidad perfecta.
    assert report["mean_ratio_quality"]["min"] == pytest.approx(1.0)
    assert report["inverted_tetrahedra"] == 0
    assert not report["checks"]["closed_internal_interfaces"]
