from pathlib import Path

import numpy as np
import pytest

from neper_delaunay import (
    MeshData,
    analyze_tessellation,
    automatic_mesh_size,
    validate_mesh,
)


def test_automatic_mesh_size_scales_with_cell_count():
    coarse = automatic_mesh_size((1.0, 1.0, 1.0), 8)
    fine = automatic_mesh_size((1.0, 1.0, 1.0), 64)
    assert coarse == pytest.approx(2.0 * fine)


def test_analyze_tessellation_accepts_complete_domain(tmp_path: Path):
    stats = tmp_path / "tessellation.stcell"
    stats.write_text(
        "1 0.4 6 0.2 0.2 0.2 0.8\n"
        "2 0.6 7 0.7 0.7 0.7 0.9\n",
        encoding="utf-8",
    )
    report = analyze_tessellation(stats, 2, (1.0, 1.0, 1.0))
    assert report["valid"]
    assert report["faces_per_cell"]["min"] == 6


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
