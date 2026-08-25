from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import meshio
import numpy as np

from particle_validation import export_particle_mesh, validate_particle_mesh


@dataclass(frozen=True)
class _Plan:
    domain_measure: float = 1.0
    particle_fraction: float = 0.5
    particle_count: int = 1
    classes: tuple[int, ...] = (1,)


def _write_conforming_square(path: Path) -> None:
    points = np.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
    )
    mesh = meshio.Mesh(
        points,
        [
            ("line", np.asarray([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]])),
            ("triangle", np.asarray([[0, 1, 2], [0, 2, 3]])),
        ],
        cell_data={
            "gmsh:physical": [np.asarray([3, 4, 5, 6, 2]), np.asarray([1, 7])],
            "gmsh:geometrical": [np.asarray([3, 4, 5, 6, 2]), np.asarray([1, 7])],
        },
        field_data={
            "MATRIX": np.asarray([1, 2]),
            "PARTICLE_MATRIX_INTERFACE": np.asarray([2, 1]),
            "X0": np.asarray([3, 1]),
            "X1": np.asarray([4, 1]),
            "Y0": np.asarray([5, 1]),
            "Y1": np.asarray([6, 1]),
            "PARTICLE_CLASS_001": np.asarray([7, 2]),
        },
    )
    meshio.write(path, mesh, file_format="gmsh22", binary=False)


def test_validate_particle_mesh_accepts_conforming_2d_phases(tmp_path: Path):
    path = tmp_path / "mesh.msh"
    _write_conforming_square(path)
    report = validate_particle_mesh(
        path, spatial_dimension=2, plan=_Plan(), quality_threshold=0.4
    )
    assert report["valid"]
    assert report["components"] == {
        "matrix": 1,
        "particles": 1,
        "expected_particles": 1,
    }
    assert report["particle_fraction"]["actual"] == 0.5


def test_validate_particle_mesh_detects_fraction_mismatch(tmp_path: Path):
    path = tmp_path / "mesh.msh"
    _write_conforming_square(path)
    report = validate_particle_mesh(
        path,
        spatial_dimension=2,
        plan=_Plan(particle_fraction=0.4),
        quality_threshold=0.4,
    )
    assert not report["valid"]
    assert not report["checks"]["particle_fraction"]


def test_export_particle_mesh_preserves_phase_and_boundary_sets(tmp_path: Path):
    path = tmp_path / "mesh.msh"
    _write_conforming_square(path)
    outputs = export_particle_mesh(path, tmp_path / "mesh_gmsh")
    source = outputs["inp"].read_text(encoding="utf-8")

    assert "*ELEMENT, TYPE=CPS3" in source
    assert "*ELSET, ELSET=MATRIX" in source
    assert "*ELSET, ELSET=PARTICLE_CLASS_001" in source
    assert "*NSET, NSET=PARTICLE_MATRIX_INTERFACE" in source
    for name in ("X0", "X1", "Y0", "Y1"):
        assert f"*NSET, NSET={name}" in source
