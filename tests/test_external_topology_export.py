from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from external_postprocess.boundary_conditions import (
    BoundaryConditionError,
    apply_boundary_conditions,
)
from external_postprocess.config import (
    BoundaryConditions,
    BoundaryValue,
    Box,
    Material as ConfigMaterial,
    Materials,
    TopologyProfile,
)
from external_postprocess.export_2d import write_2d
from external_postprocess.export_3d import write_3d
from external_postprocess.roundtrip import (
    RoundtripError,
    read_2d,
    read_3d,
    roundtrip_2d,
    roundtrip_3d,
    validate_roundtrip,
)
from external_postprocess.topology import (
    TopologyError,
    build_topology,
    signed_polygon_area,
)
from external_postprocess.validation import ValidationError, validate_output_files


def rectangle(particle_id: int = 1):
    return SimpleNamespace(
        particle_id=particle_id,
        vertices=((2.0, 2.0), (4.0, 2.0), (4.0, 4.0), (2.0, 4.0)),
        facets=(),
    )


BOX_FACETS = (
    (0, 3, 2, 1),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (1, 2, 6, 5),
    (2, 3, 7, 6),
    (3, 0, 4, 7),
)


def cube(particle_id: int = 1):
    return SimpleNamespace(
        particle_id=particle_id,
        vertices=(
            (2.0, 2.0, 2.0),
            (4.0, 2.0, 2.0),
            (4.0, 4.0, 2.0),
            (2.0, 4.0, 2.0),
            (2.0, 2.0, 4.0),
            (4.0, 2.0, 4.0),
            (4.0, 4.0, 4.0),
            (2.0, 4.0, 4.0),
        ),
        facets=BOX_FACETS,
    )


def polygon_area(topology, loop):
    return signed_polygon_area([topology.node(node_id).coordinates for node_id in loop])


def polyhedron_volume(topology, element):
    result = 0.0
    for reference in element.faces:
        cycle = topology.faces[abs(reference) - 1].nodes
        if reference < 0:
            cycle = tuple(reversed(cycle))
        points = [topology.node(node_id).coordinates for node_id in cycle]
        for index in range(1, len(points) - 1):
            a, b, c = points[0], points[index], points[index + 1]
            cross = (
                b[1] * c[2] - b[2] * c[1],
                b[2] * c[0] - b[0] * c[2],
                b[0] * c[1] - b[1] * c[0],
            )
            result += sum(a[axis] * cross[axis] for axis in range(3)) / 6.0
    return result


def test_single_matrix_2d_has_shared_global_interface_and_oriented_hole():
    topology = build_topology(2, (10.0, 10.0), [rectangle()])

    assert [node.node_id for node in topology.nodes] == list(range(1, 9))
    assert [element.phase for element in topology.elements] == ["matrix", "aggregate"]
    matrix, aggregate = topology.elements
    assert len(matrix.node_loops) == 2
    assert polygon_area(topology, matrix.node_loops[0]) == pytest.approx(100.0)
    assert polygon_area(topology, matrix.node_loops[1]) == pytest.approx(-4.0)
    assert polygon_area(topology, aggregate.nodes) == pytest.approx(4.0)
    interface = [edge for edge in topology.edges if edge.kind == "interface"]
    assert len(interface) == 4
    assert all(edge.adjacent_element_ids == (1, 2) for edge in interface)


def test_config_objects_and_enum_are_accepted_by_topology():
    materials = Materials(
        ConfigMaterial(35_000.0, 0.16),
        ConfigMaterial(162_000.0, 0.17),
    )
    topology = build_topology(
        2,
        Box(10.0, 10.0),
        [rectangle()],
        materials,
        TopologyProfile.SINGLE_MATRIX,
    )
    assert topology.box == (10.0, 10.0)
    assert topology.matrix_material.E == 35_000.0
    assert topology.aggregate_material.E == 162_000.0


def test_boundary_regions_combine_components_but_reject_dof_conflicts():
    topology = build_topology(2, (10.0, 10.0), [rectangle()])
    config = BoundaryConditions(
        default={"x": BoundaryValue(0.0, 2), "y": BoundaryValue(0.0, 2)},
        regions=(
            {"region": "X0", "x": {"value": 0.0, "type": 1}},
            {"region": "Y0", "y": {"value": -2.0, "type": 1}},
        ),
    )
    conditions = apply_boundary_conditions(topology, config)
    corner = conditions.for_node(1)
    assert corner.values == (0.0, -2.0)
    assert corner.types == (1, 1)

    with pytest.raises(BoundaryConditionError, match="conflicting rules"):
        apply_boundary_conditions(
            topology,
            {
                "regions": [
                    {"region": "X0", "x": {"value": 0.0, "type": 1}},
                    {"region": "Y0", "x": {"value": 1.0, "type": 1}},
                ]
            },
        )


def test_traction_is_distributed_by_boundary_tributary_length():
    topology = build_topology(2, (10.0, 20.0), [])
    conditions = apply_boundary_conditions(
        topology,
        {
            "natural_mode": "traction",
            "regions": [{"region": "X0", "y": {"value": 3.0, "type": 2}}],
        },
    )
    selected = [
        conditions.for_node(node.node_id).values[1]
        for node in topology.nodes
        if node.coordinates[0] == 0.0
    ]
    assert selected == pytest.approx([30.0, 30.0])
    assert sum(selected) == pytest.approx(60.0)


def test_2d_files_are_exact_deterministic_and_roundtrip(tmp_path: Path):
    topology = build_topology(2, (10.0, 10.0), [rectangle()])
    boundary = {
        "regions": [{"region": "X0", "x": {"value": 0.0, "type": 1}}]
    }
    first = write_2d(topology, tmp_path / "one", boundary)
    second = write_2d(topology, tmp_path / "two", boundary)
    assert first.nodes.read_bytes() == second.nodes.read_bytes()
    assert first.elements.read_bytes() == second.elements.read_bytes()
    assert first.nodes.read_text(encoding="utf-8").splitlines()[0] == "1,2,0,0,0,1,0,2"
    assert first.elements.read_text(encoding="utf-8").splitlines() == [
        "1,35000,0.16,1,2,3,4,0,8,7,6,5",
        "2,162000,0.17000000000000001,5,6,7,8",
    ]
    file_report = validate_output_files(
        tmp_path / "one", 2, materials=topology.materials
    )
    assert file_report["matrix_explicitly_described"] is True
    assert file_report["element_phase_counts"] == {"matrix": 1, "aggregate": 1}
    loaded = read_2d(tmp_path / "one", topology.materials)
    assert loaded.topology.elements == tuple(
    # particle_id no forma parte deliberadamente del contrato de archivo externo.
        element if element.particle_id is None else element.__class__(
            element.element_id, element.phase, element.E, element.nu,
            element.node_loops, element.faces, None,
        )
        for element in topology.elements
    )
    verified = roundtrip_2d(topology, tmp_path / "roundtrip", boundary)
    assert verified.report is not None and verified.report.valid
    assert verified.report.max_boundary_value_error == 0.0

    expected = apply_boundary_conditions(topology, boundary)
    node_lines = first.nodes.read_text(encoding="utf-8").splitlines()
    values = node_lines[0].split(",")
    values[4] = "1"
    node_lines[0] = ",".join(values)
    first.nodes.write_text("\n".join(node_lines) + "\n", encoding="utf-8")
    changed = read_2d(tmp_path / "one", topology.materials)
    with pytest.raises(RoundtripError, match="boundary-condition values changed"):
        validate_roundtrip(topology, changed, boundary_conditions=expected)


def test_2d_reader_rejects_unknown_node_and_material(tmp_path: Path):
    topology = build_topology(2, (10.0, 10.0), [rectangle()])
    paths = write_2d(topology, tmp_path)
    original = paths.elements.read_text(encoding="utf-8")
    paths.elements.write_text(original.replace(",5,6,7,8\n", ",5,6,7,99\n"), encoding="utf-8")
    with pytest.raises(RoundtripError, match="invalid node references"):
        read_2d(tmp_path, topology.materials)
    paths.elements.write_text(original.replace("162000", "123"), encoding="utf-8")
    with pytest.raises(RoundtripError, match="does not match configured materials"):
        read_2d(tmp_path, topology.materials)


def test_output_validation_rejects_a_tessellation_without_matrix_row(tmp_path: Path):
    topology = build_topology(2, (10.0, 10.0), [rectangle()])
    paths = write_2d(topology, tmp_path)
    aggregate_only = paths.elements.read_text(encoding="utf-8").splitlines()[1:]
    paths.elements.write_text("\n".join(aggregate_only) + "\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="elemento explícito de matriz"):
        validate_output_files(tmp_path, 2, materials=topology.materials)


def test_conforming_partition_2d_is_exact_for_rectangles():
    topology = build_topology(
        2, (10.0, 10.0), [rectangle()], matrix_profile="conforming_partition"
    )
    assert topology.profile == "conforming_partition"
    assert len(topology.elements) == 9
    matrix_area = sum(polygon_area(topology, element.nodes) for element in topology.elements if element.phase == "matrix")
    aggregate_area = sum(polygon_area(topology, element.nodes) for element in topology.elements if element.phase == "aggregate")
    assert matrix_area == pytest.approx(96.0)
    assert aggregate_area == pytest.approx(4.0)
    assert any(edge.kind == "interface" for edge in topology.edges)

    triangle = SimpleNamespace(
        particle_id=1,
        vertices=((2.0, 2.0), (4.0, 2.0), (3.0, 4.0)),
        facets=(),
    )
    with pytest.raises(TopologyError, match="axis-aligned rectangular"):
        build_topology(2, (10.0, 10.0), [triangle], matrix_profile="conforming_partition")


def test_single_matrix_3d_shares_faces_with_opposite_orientation():
    topology = build_topology(3, (10.0, 10.0, 10.0), [cube()])
    matrix, aggregate = topology.elements
    assert len(topology.nodes) == 16
    assert len(topology.faces) == 12
    assert matrix.faces[6:] == tuple(-reference for reference in aggregate.faces)
    interface = [face for face in topology.faces if face.kind == "interface"]
    assert len(interface) == 6
    assert all(face.adjacent_element_ids == (1, 2) for face in interface)
    assert polyhedron_volume(topology, matrix) == pytest.approx(992.0)
    assert polyhedron_volume(topology, aggregate) == pytest.approx(8.0)


def test_3d_writer_roundtrip_and_corrupt_reference_detection(tmp_path: Path):
    topology = build_topology(3, (10.0, 10.0, 10.0), [cube()])
    conditions = {
        "regions": [
            {"region": "Z0", "z": {"value": 0.0, "type": 1}},
            {"region": "X1", "x": {"value": 4.5, "type": 2}},
        ]
    }
    first = write_3d(topology, tmp_path / "one", conditions)
    second = write_3d(topology, tmp_path / "two", conditions)
    for name in first.as_dict():
        assert first.as_dict()[name].read_bytes() == second.as_dict()[name].read_bytes()
    assert first.nodes.read_text(encoding="utf-8").splitlines()[0] == "1,2,3,0,0,0,0,2,0,2,0,1"
    loaded = read_3d(tmp_path / "one", topology.materials)
    assert len(loaded.faces) == len(topology.faces)
    verified = roundtrip_3d(topology, tmp_path / "roundtrip", conditions)
    assert verified.report is not None and verified.report.valid

    lines = first.faces.read_text(encoding="utf-8").splitlines()
    values = lines[0].split(",")
    values[-1] = "999"
    lines[0] = ",".join(values)
    first.faces.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(RoundtripError, match="unknown edge reference"):
        read_3d(tmp_path / "one", topology.materials)


def test_conforming_partition_3d_is_exact_for_boxes(tmp_path: Path):
    topology = build_topology(
        3,
        (10.0, 10.0, 10.0),
        [cube()],
        matrix_profile="conforming_partition",
    )
    assert len(topology.elements) == 27
    matrix_volume = sum(polyhedron_volume(topology, element) for element in topology.elements if element.phase == "matrix")
    aggregate_volume = sum(polyhedron_volume(topology, element) for element in topology.elements if element.phase == "aggregate")
    assert matrix_volume == pytest.approx(992.0)
    assert aggregate_volume == pytest.approx(8.0)
    assert roundtrip_3d(topology, tmp_path).report.valid
