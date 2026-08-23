import json
import math
from pathlib import Path

import numpy as np
import pytest

from neper_delaunay import (
    MeshData,
    PipelineError,
    analyze_tessellation,
    automatic_mesh_size,
    build_parser,
    morphology_arguments,
    regular_grid_shape,
    tessellation_3d_irregularity_report,
    validate_mesh,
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
