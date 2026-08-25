import math
from pathlib import Path
from typing import Iterable, Sequence, Tuple

import pytest

from neper_topology import (
    TessellationParseError,
    load_tessellation,
    parse_tessellation,
)


Point3 = Tuple[float, float, float]


def _polygon_tess(
    points: Sequence[Tuple[float, float]],
    *,
    reverse: bool = False,
    omit_last_edge: bool = False,
    domain: bool = False,
) -> str:
    vertex_lines = [
        f"{index} {x:.17g} {y:.17g} 0 0"
        for index, (x, y) in enumerate(points, start=1)
    ]
    count = len(points)
    edge_lines = [
        f"{index} {index} {index % count + 1} 0"
        for index in range(1, count + 1)
    ]
    if reverse:
        vertex_order = (1,) + tuple(range(count, 1, -1))
        signed_edges = tuple(-value for value in range(count, 0, -1))
    else:
        vertex_order = tuple(range(1, count + 1))
        signed_edges = tuple(range(1, count + 1))
    if omit_last_edge:
        signed_edges = signed_edges[:-1]

    domain_text = ""
    if domain:
        assert len(points) == 4
        domain_text = """
 **domain
  *general
   cube
  *vertex
   4
   1 0 0 0 x0y0
     1 1
   2 1 0 0 x1y0
     1 2
   3 1 1 0 x1y1
     1 3
   4 0 1 0 x0y1
     1 4
  *edge
   4
   1 2 2 1
     line
     0
     y0
     1 1
   2 2 3 2
     line
     0
     x1
     1 2
   3 2 4 3
     line
     0
     y1
     1 3
   4 2 1 4
     line
     0
     x0
     1 4
"""
    return (
        "***tess\n"
        " **format\n   3.5\n"
        " **general\n   2 standard\n"
        " **vertex\n"
        f" {len(vertex_lines)}\n"
        + "\n".join(vertex_lines)
        + "\n **edge\n"
        f" {len(edge_lines)}\n"
        + "\n".join(edge_lines)
        + "\n **face\n 1\n"
        + f"1 {len(vertex_order)} {' '.join(map(str, vertex_order))}\n"
        + f"{len(signed_edges)} {' '.join(map(str, signed_edges))}\n"
        + "0 0 0 1\n"
        + "0 -1 0 0 0\n"
        + domain_text
        + "***end\n"
    )


def _polyhedron_tess(
    points: Sequence[Point3],
    facets: Sequence[Sequence[int]],
    *,
    signed_face_ids: Sequence[int] = (),
) -> str:
    """Escribe el subconjunto lineal de TESS usado por Neper.

    Los indices en ``facets`` son IDs de vertice base uno y deben venir
    orientados de forma consistente.
    """

    edge_by_pair = {}
    edges = []
    face_edges = []
    for facet in facets:
        signed_edges = []
        for first, second in zip(facet, tuple(facet[1:]) + (facet[0],)):
            key = tuple(sorted((first, second)))
            if key not in edge_by_pair:
                edge_id = len(edges) + 1
                edge_by_pair[key] = (edge_id, first, second)
                edges.append((edge_id, first, second))
                signed_edges.append(edge_id)
            else:
                edge_id, stored_first, stored_second = edge_by_pair[key]
                signed_edges.append(
                    edge_id if (first, second) == (stored_first, stored_second) else -edge_id
                )
        face_edges.append(tuple(signed_edges))

    vertex_lines = [
        f"{index} {x:.17g} {y:.17g} {z:.17g} 0"
        for index, (x, y, z) in enumerate(points, start=1)
    ]
    edge_lines = [f"{edge_id} {first} {second} 0" for edge_id, first, second in edges]
    face_lines = []
    for face_id, (facet, edge_ids) in enumerate(zip(facets, face_edges), start=1):
        face_lines.extend(
            (
                f"{face_id} {len(facet)} {' '.join(map(str, facet))}",
                f"{len(edge_ids)} {' '.join(map(str, edge_ids))}",
                "0 0 0 1",
                "0 0 0 0 0",
            )
        )
    if not signed_face_ids:
        signed_face_ids = tuple(range(1, len(facets) + 1))
    return (
        "***tess\n"
        " **format\n   3.5\n"
        " **general\n   3 standard\n"
        " **vertex\n"
        f" {len(vertex_lines)}\n"
        + "\n".join(vertex_lines)
        + "\n **edge\n"
        f" {len(edge_lines)}\n"
        + "\n".join(edge_lines)
        + "\n **face\n"
        f" {len(facets)}\n"
        + "\n".join(face_lines)
        + "\n **polyhedron\n 1\n"
        + f"1 {len(signed_face_ids)} {' '.join(map(str, signed_face_ids))}\n"
        + "***end\n"
    )


CUBE_POINTS = (
    (0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0),
    (1.0, 1.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
    (1.0, 0.0, 1.0),
    (1.0, 1.0, 1.0),
    (0.0, 1.0, 1.0),
)
CUBE_FACETS = (
    (1, 4, 3, 2),
    (5, 6, 7, 8),
    (1, 2, 6, 5),
    (2, 3, 7, 6),
    (4, 8, 7, 3),
    (1, 5, 8, 4),
)
TETRA_POINTS = (
    (0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)
TETRA_FACETS = ((2, 3, 4), (1, 4, 3), (1, 2, 4), (1, 3, 2))


def test_square_metrics_bbox_orientation_and_boundary_relations(tmp_path: Path):
    path = tmp_path / "square.tess"
    path.write_text(
        _polygon_tess(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)), domain=True),
        encoding="utf-8",
    )

    topology = load_tessellation(path)
    cell = topology.cells[1]

    assert topology.dimension == 2
    assert topology.valid
    assert cell.area == pytest.approx(1.0)
    assert cell.volume is None
    assert cell.centroid == pytest.approx((0.5, 0.5, 0.0))
    assert cell.bbox == ((0.0, 0.0, 0.0), (1.0, 1.0, 0.0))
    assert cell.min_edge_length == pytest.approx(1.0)
    assert cell.orientation == 1
    assert cell.closed and cell.centroid_inside and not cell.degenerate
    assert topology.boundaries["x0"].entity_ids == (4,)
    assert topology.edges[4].boundary_names == ("x0",)
    assert set(cell.boundary_names) == {"x0", "x1", "y0", "y1"}


def test_irregular_polygon_has_known_area_and_centroid():
    topology = parse_tessellation(
        _polygon_tess(((0, 0), (4, 0), (4, 1), (2, 3), (0, 1)))
    )
    cell = topology.cells[1]

    assert cell.measure == pytest.approx(8.0)
    assert cell.centroid == pytest.approx((2.0, 13.0 / 12.0, 0.0))
    assert cell.min_edge_length == pytest.approx(1.0)
    assert cell.valid


def test_reversed_polygon_preserves_measure_and_reports_orientation():
    text = _polygon_tess(((0, 0), (2, 0), (2, 1), (0, 1)), reverse=True)
    cell = parse_tessellation(text).cells[1]

    assert cell.measure == pytest.approx(2.0)
    assert cell.signed_measure == pytest.approx(-2.0)
    assert cell.orientation == -1
    assert cell.centroid == pytest.approx((1.0, 0.5, 0.0))
    assert cell.valid


def test_open_polygon_is_reported_without_losing_available_metrics():
    text = _polygon_tess(
        ((0, 0), (1, 0), (1, 1), (0, 1)), omit_last_edge=True
    )
    topology = parse_tessellation(text)
    cell = topology.cells[1]

    assert not topology.valid
    assert not cell.closed
    assert not cell.valid
    assert cell.measure == pytest.approx(1.0)
    assert "contorno abierto" in cell.problems


def test_zero_length_polygon_edge_is_degenerate():
    text = _polygon_tess(((0, 0), (1, 0), (1, 0), (0, 1)))
    cell = parse_tessellation(text).cells[1]

    assert cell.closed
    assert cell.degenerate
    assert not cell.valid
    assert cell.min_edge_length == pytest.approx(0.0)


def test_cube_metrics_closure_minima_and_convex_cell_adapter():
    topology = parse_tessellation(_polyhedron_tess(CUBE_POINTS, CUBE_FACETS))
    cell = topology.cells[1]

    assert topology.dimension == 3
    assert topology.valid
    assert cell.volume == pytest.approx(1.0)
    assert cell.area is None
    assert cell.centroid == pytest.approx((0.5, 0.5, 0.5))
    assert cell.bbox == ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    assert cell.min_edge_length == pytest.approx(1.0)
    assert cell.min_face_area == pytest.approx(1.0)
    assert cell.orientation == 1
    assert cell.closed and cell.centroid_inside and not cell.degenerate

    adapted = topology.to_convex_cell_data(1)
    assert adapted.cell_id == 1
    assert len(adapted.vertices) == 8
    assert len(adapted.facets) == 6
    assert all(len(facet) == 4 for facet in adapted.facets)
    assert all(0 <= index < 8 for facet in adapted.facets for index in facet)


def test_tetrahedron_has_known_volume_centroid_and_face_area():
    topology = parse_tessellation(_polyhedron_tess(TETRA_POINTS, TETRA_FACETS))
    cell = topology.cells[1]

    assert cell.volume == pytest.approx(1.0 / 6.0)
    assert cell.centroid == pytest.approx((0.25, 0.25, 0.25))
    assert cell.min_face_area == pytest.approx(0.5)
    assert cell.closed and cell.centroid_inside and cell.valid


@pytest.mark.parametrize("scale", [1.0e-6, 1.0, 1.0e6])
def test_topology_tolerances_are_invariant_under_length_scaling(scale: float):
    points = tuple(
        (scale * x, scale * y, scale * z) for x, y, z in CUBE_POINTS
    )
    cell = parse_tessellation(
        _polyhedron_tess(points, CUBE_FACETS), tolerance=1.0e-9
    ).cells[1]

    assert cell.valid
    assert cell.measure == pytest.approx(scale**3)
    assert cell.min_edge_length == pytest.approx(scale)


def test_globally_inverted_polyhedron_is_closed_and_has_negative_orientation():
    text = _polyhedron_tess(
        TETRA_POINTS, TETRA_FACETS, signed_face_ids=(-1, -2, -3, -4)
    )
    cell = parse_tessellation(text).cells[1]

    assert cell.volume == pytest.approx(1.0 / 6.0)
    assert cell.signed_measure == pytest.approx(-1.0 / 6.0)
    assert cell.orientation == -1
    assert cell.closed and cell.centroid_inside and cell.valid


def test_open_polyhedron_is_rejected_by_oriented_edge_incidence():
    text = _polyhedron_tess(
        CUBE_POINTS, CUBE_FACETS, signed_face_ids=(1, 2, 3, 4, 5)
    )
    cell = parse_tessellation(text).cells[1]

    assert not cell.closed
    assert not cell.valid
    assert "superficie abierta" in cell.problems[0]


def test_degenerate_polyhedron_face_and_volume_are_detected():
    points = (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (2.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    cell = parse_tessellation(_polyhedron_tess(points, TETRA_FACETS)).cells[1]

    assert cell.closed
    assert cell.degenerate
    assert cell.volume == pytest.approx(0.0)
    assert cell.min_face_area == pytest.approx(0.0)
    assert not cell.centroid_inside
    assert not cell.valid


def test_missing_reference_and_truncated_file_raise_contextual_errors():
    text = _polygon_tess(((0, 0), (1, 0), (0, 1))).replace(
        "1 1 2 0", "1 1 99 0"
    )
    with pytest.raises(TessellationParseError, match="vertice inexistente 99"):
        parse_tessellation(text, source="broken.tess")

    with pytest.raises(TessellationParseError, match=r"falta \*\*\*end"):
        parse_tessellation(_polygon_tess(((0, 0), (1, 0), (0, 1))).replace("***end", ""))


def test_tolerance_must_be_finite_and_positive():
    text = _polygon_tess(((0, 0), (1, 0), (0, 1)))
    for tolerance in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="tolerance"):
            parse_tessellation(text, tolerance=tolerance)


def test_cell_geometry_can_be_rechecked_with_a_stricter_tolerance():
    text = _polygon_tess(((0, 0), (1.0e-8, 0), (1, 1), (0, 1)))
    topology = parse_tessellation(text)

    assert topology.cells[1].valid
    stricter = topology.cell_geometry(1, tolerance=1.0e-6)
    assert stricter.degenerate
    assert not stricter.valid


def test_explicit_cell_id_labels_are_mapped_to_topological_entities():
    text = _polygon_tess(((0, 0), (1, 0), (1, 1), (0, 1))).replace(
        " **vertex\n",
        " **cell\n  1\n  *id\n   17\n  *crysym\n   triclinic\n **vertex\n",
    )
    topology = parse_tessellation(text)

    assert set(topology.cells) == {17}
    assert topology.cells[17].measure == pytest.approx(1.0)
    assert topology.cells[17].logical_cell_id == 17
    assert topology.cells[17].neper_entity_id == 1
    assert dict(topology.logical_cell_id_to_neper_entity_id) == {17: 1}
    assert dict(topology.neper_entity_id_to_logical_cell_id) == {1: 17}
    assert topology.cell_ids_in_neper_entity_order == (17,)
    assert topology.neper_entity_id(17) == 1
    assert topology.particle_id(1) == 17
    assert topology.face_cells[1] == (17,)
    assert topology.to_convex_cell_data(17).cell_id == 17


def test_cell_seed_coordinates_and_weights_are_preserved_for_warm_starts():
    text = _polygon_tess(((0, 0), (1, 0), (1, 1), (0, 1))).replace(
        " **vertex\n",
        " **cell\n"
        "  1\n"
        "  *id\n"
        "   1\n"
        "  *crysym\n"
        "   triclinic\n"
        "  *seed\n"
        "   1 0.25 0.75 0 0.4\n"
        " **vertex\n",
    )
    topology = parse_tessellation(text)

    assert set(topology.seeds) == {1}
    assert topology.seeds[1].coordinates == pytest.approx((0.25, 0.75, 0.0))
    assert topology.seeds[1].weight == pytest.approx(0.4)


def test_multiple_logical_ids_follow_entity_ids_not_face_record_order():
    text = """***tess
 **format
   3.5
 **general
   2 standard
 **cell
   2
  *id
   17 3
  *crysym
   triclinic
 **vertex
 8
1 0 0 0 0
2 1 0 0 0
3 1 1 0 0
4 0 1 0 0
5 2 0 0 0
6 4 0 0 0
7 4 1 0 0
8 2 1 0 0
 **edge
 8
1 1 2 0
2 2 3 0
3 3 4 0
4 4 1 0
5 5 6 0
6 6 7 0
7 7 8 0
8 8 5 0
 **face
 2
2 4 5 6 7 8
4 5 6 7 8
0 0 0 1
0 -1 0 0 0
1 4 1 2 3 4
4 1 2 3 4
0 0 0 1
0 -1 0 0 0
***end
"""
    topology = parse_tessellation(text)

    assert topology.cell_ids_in_neper_entity_order == (17, 3)
    assert dict(topology.neper_entity_id_to_logical_cell_id) == {1: 17, 2: 3}
    assert dict(topology.logical_cell_id_to_neper_entity_id) == {17: 1, 3: 2}
    assert topology.cells[17].measure == pytest.approx(1.0)
    assert topology.cells[3].measure == pytest.approx(2.0)
    assert topology.cells[17].neper_entity_id == 1
    assert topology.cells[3].neper_entity_id == 2
    assert topology.face_cells[1] == (17,)
    assert topology.face_cells[2] == (3,)
    with pytest.raises(TypeError):
        topology.particle_to_neper_entity[17] = 2


def test_cell_id_section_rejects_extra_labels():
    text = _polygon_tess(((0, 0), (1, 0), (1, 1), (0, 1))).replace(
        " **vertex\n",
        " **cell\n  1\n  *id\n   1 2\n  *crysym\n   triclinic\n **vertex\n",
    )
    with pytest.raises(TessellationParseError, match="2 IDs y se esperaban 1"):
        parse_tessellation(text)


def test_noncontiguous_topological_cell_entity_ids_are_rejected():
    text = _polygon_tess(((0, 0), (1, 0), (1, 1), (0, 1))).replace(
        "\n1 4 1 2 3 4\n", "\n2 4 1 2 3 4\n"
    )
    with pytest.raises(TessellationParseError, match="IDs contiguos 1..N"):
        parse_tessellation(text)
