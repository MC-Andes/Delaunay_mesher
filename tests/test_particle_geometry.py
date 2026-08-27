from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path

import pytest

from particle_geometry import (
    ConvexCell,
    ParticleGeometryError,
    ParticleTarget,
    build_homothetic_particle,
    build_particle_matrix_geometry,
    cell_measure_and_centroid,
    convex_cells_overlap,
    equivalent_diameter,
    homothety_factor,
    point_in_convex_cell,
    write_gmsh_brep,
)


CUBE_VERTICES = (
    (0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0),
    (1.0, 1.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
    (1.0, 0.0, 1.0),
    (1.0, 1.0, 1.0),
    (0.0, 1.0, 1.0),
)
CUBE_FACES = (
    (0, 3, 2, 1),
    (4, 5, 6, 7),
    (0, 4, 7, 3),
    (1, 2, 6, 5),
    (0, 1, 5, 4),
    (3, 7, 6, 2),
)


def _square(cell_id: int, x: float, y: float, side: float = 1.0) -> ConvexCell:
    return ConvexCell(
        cell_id,
        (
            (x, y),
            (x + side, y),
            (x + side, y + side),
            (x, y + side),
        ),
    )


def _cube(cell_id: int, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> ConvexCell:
    vertices = tuple((px + x, py + y, pz + z) for px, py, pz in CUBE_VERTICES)
    return ConvexCell(cell_id, vertices, CUBE_FACES)


def _scaled_cube(
    cell_id: int,
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
    side: float = 1.0,
) -> ConvexCell:
    vertices = tuple(
        (side * px + x, side * py + y, side * pz + z)
        for px, py, pz in CUBE_VERTICES
    )
    return ConvexCell(cell_id, vertices, CUBE_FACES)


def test_polygon_measure_centroid_and_clockwise_normalisation():
    square = ConvexCell(1, tuple(reversed(((0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0)))))
    measure, centroid = cell_measure_and_centroid(square)
    assert measure == pytest.approx(2.0)
    assert centroid == pytest.approx((1.0, 0.5))
    assert point_in_convex_cell(centroid, square)


def test_polyhedron_measure_centroid_and_unoriented_faces():
    # Algunas caras se invierten adrede: la normalizacion usa un punto interior.
    faces = tuple(face if index % 2 else tuple(reversed(face)) for index, face in enumerate(CUBE_FACES))
    cube = ConvexCell(1, CUBE_VERTICES, faces)
    measure, centroid = cell_measure_and_centroid(cube)
    assert measure == pytest.approx(1.0)
    assert centroid == pytest.approx((0.5, 0.5, 0.5))
    assert point_in_convex_cell((0.0, 0.5, 0.5), cube)
    assert not point_in_convex_cell((1.01, 0.5, 0.5), cube)


def test_polyhedron_face_plane_does_not_depend_on_first_three_vertices():
    vertices = CUBE_VERTICES + ((2.0 / 3.0, 0.0, 0.0), (1.0 / 3.0, 0.0, 0.0))
    faces = (
        (0, 3, 2, 1, 8, 9),
        CUBE_FACES[1],
        CUBE_FACES[2],
        CUBE_FACES[3],
        (0, 9, 8, 1, 5, 4),
        CUBE_FACES[5],
    )
    cell = ConvexCell(1, vertices, faces)

    measure, centroid = cell_measure_and_centroid(cell)

    assert measure == pytest.approx(1.0)
    assert centroid == pytest.approx((0.5, 0.5, 0.5))


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("target,container", [(0.0, 1.0), (-1.0, 1.0), (1.0, 1.0), (2.0, 1.0)])
def test_homothety_factor_rejects_non_strict_reduction(dimension, target, container):
    with pytest.raises(ParticleGeometryError, match="medida objetivo|estrictamente menor"):
        homothety_factor(target, container, dimension)


def test_square_homothety_has_exact_target_area_and_diameter():
    diameter = math.sqrt(1.0 / math.pi)
    particle = build_homothetic_particle(
        _square(1, 0.0, 0.0),
        ParticleTarget(1, 4, 0.25, target_diameter=diameter),
    )
    assert particle.center == pytest.approx((0.5, 0.5))
    assert particle.scale_factor == pytest.approx(0.5)
    assert particle.final_measure == pytest.approx(0.25)
    assert particle.equivalent_diameter == pytest.approx(diameter)
    expected = ((0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75))
    assert all(actual == pytest.approx(wanted) for actual, wanted in zip(particle.vertices, expected))


def test_cube_homothety_has_exact_target_volume_and_diameter():
    diameter = equivalent_diameter(0.125, 3)
    particle = build_homothetic_particle(
        _cube(1), ParticleTarget(1, 2, 0.125, target_diameter=diameter)
    )
    assert particle.center == pytest.approx((0.5, 0.5, 0.5))
    assert particle.scale_factor == pytest.approx(0.5)
    assert particle.final_measure == pytest.approx(0.125)
    assert particle.equivalent_diameter == pytest.approx(diameter)
    assert all(point_in_convex_cell(vertex, _cube(1)) for vertex in particle.vertices)


def test_feature_regularization_removes_tiny_2d_edge_without_changing_area():
    container = ConvexCell(
        1,
        ((0.0, 0.0), (1.0, 0.0), (1.0, 0.99), (0.99, 1.0), (0.0, 1.0)),
    )
    target_area = 0.5
    diameter = equivalent_diameter(target_area, 2)

    particle = build_homothetic_particle(
        container,
        ParticleTarget(1, 1, target_area, target_diameter=diameter),
        minimum_feature_ratio=0.05,
    )

    assert particle.feature_regularized
    assert particle.regularization_operation_count == 1
    assert len(particle.vertices) == 4
    assert particle.final_measure == pytest.approx(target_area)
    assert particle.equivalent_diameter == pytest.approx(diameter)
    assert particle.minimum_edge_length >= particle.minimum_feature_size
    assert all(point_in_convex_cell(vertex, container) for vertex in particle.vertices)


def test_feature_regularization_removes_tiny_3d_face_without_changing_volume():
    vertices = (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (0.0, 1.0, 1.0),
        (0.97, 1.0, 1.0),
        (1.0, 0.97, 1.0),
        (1.0, 1.0, 0.97),
    )
    facets = (
        (0, 3, 2, 1),
        (4, 5, 8, 7, 6),
        (0, 4, 6, 3),
        (1, 2, 9, 8, 5),
        (0, 1, 5, 4),
        (3, 6, 7, 9, 2),
        (7, 8, 9),
    )
    container = ConvexCell(1, vertices, facets)
    target_volume = 0.5
    diameter = equivalent_diameter(target_volume, 3)

    particle = build_homothetic_particle(
        container,
        ParticleTarget(1, 1, target_volume, target_diameter=diameter),
        minimum_feature_ratio=0.05,
    )

    assert particle.feature_regularized
    assert particle.regularization_operation_count == 1
    assert len(particle.facets) == 6
    assert particle.final_measure == pytest.approx(target_volume)
    assert particle.equivalent_diameter == pytest.approx(diameter)
    assert particle.minimum_edge_length >= particle.minimum_feature_size
    assert (
        particle.minimum_face_equivalent_diameter
        >= particle.minimum_feature_size
    )
    assert all(point_in_convex_cell(vertex, container) for vertex in particle.vertices)


@pytest.mark.parametrize("scale", [1.0e-6, 1.0, 1.0e6])
def test_geometry_tolerances_are_invariant_under_length_scaling(scale: float):
    square = _square(1, 0.0, 0.0, scale)
    square_particle = build_homothetic_particle(
        square, ParticleTarget(1, 1, 0.25 * scale**2)
    )
    cube = _scaled_cube(1, side=scale)
    cube_particle = build_homothetic_particle(
        cube, ParticleTarget(1, 1, 0.125 * scale**3)
    )

    assert square_particle.final_measure == pytest.approx(0.25 * scale**2)
    assert cube_particle.final_measure == pytest.approx(0.125 * scale**3)
    assert square_particle.scale_factor == pytest.approx(0.5)
    assert cube_particle.scale_factor == pytest.approx(0.5)


def test_homothety_rejects_target_diameter_inconsistent_with_measure():
    with pytest.raises(ParticleGeometryError, match="diametro equivalente"):
        build_homothetic_particle(
            _square(1, 0.0, 0.0),
            ParticleTarget(1, 1, 0.25, target_diameter=12.0),
        )


def test_convex_overlap_uses_interior_not_boundary_contact_in_2d_and_3d():
    assert convex_cells_overlap(_square(1, 0.0, 0.0), _square(2, 0.5, 0.5))
    assert not convex_cells_overlap(_square(1, 0.0, 0.0), _square(2, 1.0, 0.0))
    assert convex_cells_overlap(_cube(1), _cube(2, 0.5, 0.5, 0.5))
    assert not convex_cells_overlap(_cube(1), _cube(2, 1.0, 0.0, 0.0))


def test_geometry_validates_containment_non_overlap_and_matrix_measure():
    geometry = build_particle_matrix_geometry(
        [_square(1, 0.0, 0.0), _square(2, 1.0, 0.0)],
        [ParticleTarget(1, 1, 0.25), ParticleTarget(2, 2, 0.25)],
        2.0,
    )
    assert len(geometry.particles) == 2
    assert geometry.particle_measure == pytest.approx(0.5)
    assert geometry.matrix_measure == pytest.approx(3.5)
    assert geometry.particle_fraction == pytest.approx(0.125)


def test_geometry_rejects_overlapping_particles():
    first = _square(1, 0.0, 0.0)
    second = _square(2, 0.2, 0.2)
    with pytest.raises(ParticleGeometryError, match="se solapan"):
        build_particle_matrix_geometry(
            [first, second],
            [ParticleTarget(1, 1, 0.81), ParticleTarget(2, 1, 0.81)],
            2.0,
        )


def test_geometry_rejects_particle_outside_physical_domain():
    with pytest.raises(ParticleGeometryError, match="sale del dominio"):
        build_particle_matrix_geometry(
            [_square(1, 1.5, 1.5)], [ParticleTarget(1, 1, 0.81)], 2.0
        )


def test_open_or_degenerate_topology_is_rejected():
    open_cube = ConvexCell(1, CUBE_VERTICES, CUBE_FACES[:-1])
    with pytest.raises(ParticleGeometryError, match="no es cerrada"):
        cell_measure_and_centroid(open_cube)
    with pytest.raises(ParticleGeometryError, match="area nula|convexo"):
        cell_measure_and_centroid(
            ConvexCell(1, ((0.0, 0.0), (1.0, 0.0), (2.0, 0.0)))
        )


def test_write_2d_brep_has_one_matrix_shared_interfaces_and_all_groups(tmp_path: Path):
    geometry = build_particle_matrix_geometry(
        [_square(1, 0.0, 0.0), _square(2, 1.0, 0.0)],
        [ParticleTarget(1, 3, 0.25), ParticleTarget(2, 7, 0.25)],
        2.0,
    )
    result = write_gmsh_brep(tmp_path / "particles.geo", geometry, mesh_size=0.1)
    source = result.path.read_text(encoding="utf-8")
    assert len(result.particle_entity_ids) == 2
    assert len(result.interface_entity_ids) == 2
    assert all(len(entities) == 4 for entities in result.interface_entity_ids.values())
    assert set(result.physical_groups) == {
        "MATRIX",
        "PARTICLE_CLASS_3",
        "PARTICLE_CLASS_7",
        "PARTICLE_MATRIX_INTERFACE",
        "X0",
        "X1",
        "Y0",
        "Y1",
    }
    assert source.count('Physical Surface("MATRIX")') == 1
    assert 'Physical Curve("PARTICLE_MATRIX_INTERFACE")' in source
    # Dos Curve Loop por particula: uno para su superficie y otro, invertido,
    # para la cavidad de la unica superficie de matriz.
    for curves in result.interface_entity_ids.values():
        assert all(f"-{curve}" in source for curve in curves)


def test_write_3d_brep_has_one_matrix_shared_faces_and_boundaries(tmp_path: Path):
    geometry = build_particle_matrix_geometry(
        [_cube(1)], [ParticleTarget(1, 5, 0.125)], 2.0
    )
    result = write_gmsh_brep(tmp_path / "particle.geo", geometry, mesh_size=0.2)
    source = result.path.read_text(encoding="utf-8")
    assert result.dimension == 3
    assert len(result.interface_entity_ids[1]) == 6
    assert set(result.physical_groups) == {
        "MATRIX",
        "PARTICLE_CLASS_5",
        "PARTICLE_MATRIX_INTERFACE",
        "X0",
        "X1",
        "Y0",
        "Y1",
        "Z0",
        "Z1",
    }
    assert source.count('Physical Volume("MATRIX")') == 1
    assert 'Physical Surface("PARTICLE_MATRIX_INTERFACE")' in source
    for surface in result.interface_entity_ids[1]:
        assert f"-{surface}" in source


GMSH_GATE_ENABLED = (
    os.environ.get("RUN_GMSH_GEOMETRY_TESTS") == "1"
    and importlib.util.find_spec("gmsh") is not None
)


@pytest.mark.skipif(
    not GMSH_GATE_ENABLED,
    reason="puerta tecnica opcional; usar RUN_GMSH_GEOMETRY_TESTS=1",
)
@pytest.mark.parametrize("hole_count", [2, 10, 50])
def test_gmsh_2d_technical_gate_for_conforming_holes(tmp_path: Path, hole_count: int):
    import gmsh

    columns = 5
    containers = []
    targets = []
    for index in range(hole_count):
        x = 0.5 + 1.0 * (index % columns)
        y = 0.5 + 1.0 * (index // columns)
        particle_id = index + 1
        containers.append(_square(particle_id, x, y, 0.7))
        targets.append(ParticleTarget(particle_id, 1 + index % 2, 0.1225))
    domain_side = max(6.0, math.ceil(hole_count / columns) + 0.5)
    geometry = build_particle_matrix_geometry(containers, targets, domain_side)
    result = write_gmsh_brep(tmp_path / f"holes_{hole_count}.geo", geometry, mesh_size=0.18)

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(result.path))
        assert len(gmsh.model.getEntities(2)) == hole_count + 1
        physical_names = {
            gmsh.model.getPhysicalName(dimension, tag)
            for dimension, tag in gmsh.model.getPhysicalGroups()
        }
        assert {
            "MATRIX",
            "PARTICLE_CLASS_1",
            "PARTICLE_CLASS_2",
            "PARTICLE_MATRIX_INTERFACE",
            "X0",
            "X1",
            "Y0",
            "Y1",
        } <= physical_names
        for particle_id, curves in result.interface_entity_ids.items():
            expected_surfaces = {
                result.matrix_entity_id,
                result.particle_entity_ids[particle_id],
            }
            for curve in curves:
                upward, _ = gmsh.model.getAdjacencies(1, curve)
                assert set(map(int, upward)) == expected_surfaces
        gmsh.model.mesh.generate(2)
        _, element_tags, _ = gmsh.model.mesh.getElements(2)
        assert sum(len(tags) for tags in element_tags) > 0
    finally:
        gmsh.finalize()


@pytest.mark.skipif(
    not GMSH_GATE_ENABLED,
    reason="puerta tecnica opcional; usar RUN_GMSH_GEOMETRY_TESTS=1",
)
@pytest.mark.parametrize("hole_count", [2, 10, 50])
def test_gmsh_3d_technical_gate_for_conforming_holes(tmp_path: Path, hole_count: int):
    import gmsh

    columns = 5
    rows = 5
    containers = []
    targets = []
    for index in range(hole_count):
        x = 0.3 + 1.0 * (index % columns)
        y = 0.3 + 1.0 * ((index // columns) % rows)
        z = 0.3 + 1.0 * (index // (columns * rows))
        particle_id = index + 1
        containers.append(_scaled_cube(particle_id, x, y, z, side=0.6))
        targets.append(ParticleTarget(particle_id, 1 + index % 2, 0.027))
    geometry = build_particle_matrix_geometry(containers, targets, 5.5)
    result = write_gmsh_brep(
        tmp_path / f"holes_3d_{hole_count}.geo", geometry, mesh_size=0.3
    )

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(result.path))
        assert len(gmsh.model.getEntities(3)) == hole_count + 1
        physical_names = {
            gmsh.model.getPhysicalName(dimension, tag)
            for dimension, tag in gmsh.model.getPhysicalGroups()
        }
        assert {
            "MATRIX",
            "PARTICLE_CLASS_1",
            "PARTICLE_CLASS_2",
            "PARTICLE_MATRIX_INTERFACE",
            "X0",
            "X1",
            "Y0",
            "Y1",
            "Z0",
            "Z1",
        } <= physical_names
        for particle_id, surfaces in result.interface_entity_ids.items():
            expected_volumes = {
                result.matrix_entity_id,
                result.particle_entity_ids[particle_id],
            }
            for surface in surfaces:
                upward, _ = gmsh.model.getAdjacencies(2, surface)
                assert set(map(int, upward)) == expected_volumes
        gmsh.model.mesh.generate(3)
        _, element_tags, _ = gmsh.model.mesh.getElements(3)
        assert sum(len(tags) for tags in element_tags) > 0
    finally:
        gmsh.finalize()
