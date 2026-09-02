from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import pytest

from external_postprocess.preview import write_previews
from external_postprocess.shape_generation import generate_shape
from external_postprocess.validation import ValidationError, validate_geometry


@dataclass(frozen=True)
class Particle:
    particle_id: int
    vertices: tuple[tuple[float, float], ...]
    target_measure: float
    aspect_ratio: float = 1.0
    elongated: bool = False
    facets: tuple[tuple[int, ...], ...] = ()


def test_validation_and_dependency_free_previews(tmp_path: Path) -> None:
    particle = Particle(
        1,
        ((1.0, 1.0), (3.0, 1.0), (3.0, 2.0), (1.0, 2.0)),
        2.0,
        aspect_ratio=2.0,
    )
    report = validate_geometry(
        (particle,),
        (10.0, 5.0),
        expected_fraction=0.04,
        expected_elongated_fraction=0.0,
    )
    assert report["valid"]
    vtm, png = write_previews(tmp_path, (particle,), (10.0, 5.0))
    assert vtm.read_text(encoding="utf-8").startswith("<?xml")
    assert (tmp_path / "preview_particles.vtp").is_file()
    assert ET.parse(vtm).getroot().attrib["type"] == "vtkMultiBlockDataSet"
    assert ET.parse(tmp_path / "preview_particles.vtp").getroot().attrib["type"] == "PolyData"
    assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_validation_rejects_clockwise_or_outside_geometry() -> None:
    particle = Particle(1, ((-1.0, 1.0), (-1.0, 2.0), (1.0, 2.0), (1.0, 1.0)), 2.0)
    with pytest.raises(ValidationError, match="sale del dominio|antihorario"):
        validate_geometry((particle,), (10.0, 5.0))


def test_validation_rejects_closed_but_concave_polyhedron() -> None:
    vertices = (
        (2.0, 2.0, 2.0), (4.0, 2.0, 2.0), (4.0, 4.0, 2.0), (2.0, 4.0, 2.0),
        (2.0, 2.0, 4.0), (4.0, 2.0, 4.0), (4.0, 4.0, 4.0), (2.0, 4.0, 4.0),
        (3.0, 3.0, 2.5),
    )
    facets = (
        (0, 3, 2, 1), (0, 1, 5, 4), (1, 2, 6, 5),
        (2, 3, 7, 6), (3, 0, 4, 7),
        (4, 5, 8), (5, 6, 8), (6, 7, 8), (7, 4, 8),
    )
    particle = SimpleNamespace(
        particle_id=1,
        vertices=vertices,
        facets=facets,
        aspect_ratio=1.0,
        elongated=False,
    )
    with pytest.raises(ValidationError, match="no es convexo"):
        validate_geometry((particle,), (10.0, 10.0, 10.0))


@pytest.mark.parametrize("reverse_all", (False, True))
def test_validation_rejects_mixed_or_inward_polyhedron_faces(reverse_all: bool) -> None:
    shape = generate_shape(
        {
            "particle_id": 1,
            "diameter": 2.0,
            "target_measure": 8.0,
            "target_aspect_ratio": 1.2,
        },
        3,
        9301,
        face_count_range=(7, 7),
    )
    facets = tuple(tuple(reversed(face)) for face in shape.facets)
    if not reverse_all:
        facets = (facets[0], *shape.facets[1:])
    particle = SimpleNamespace(
        particle_id=1,
        vertices=shape.vertices + 5.0,
        facets=facets,
        target_measure=shape.target_measure,
        aspect_ratio=shape.aspect_ratio,
        elongated=False,
    )

    with pytest.raises(ValidationError, match="orientada hacia afuera|superficie no cerrada"):
        validate_geometry((particle,), (10.0, 10.0, 10.0))


@pytest.mark.parametrize("declared", (1.0, float("nan")))
def test_validation_recomputes_aspect_ratio_and_rejects_false_metadata(declared: float) -> None:
    particle = Particle(
        1,
        ((1.0, 1.0), (5.0, 1.0), (5.0, 2.0), (1.0, 2.0)),
        4.0,
        aspect_ratio=declared,
    )

    with pytest.raises(ValidationError, match="L/D declarado|excede el máximo"):
        validate_geometry((particle,), (10.0, 5.0), maximum_aspect_ratio=1.35)


def test_validation_propagates_internal_sat_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    first = Particle(1, ((1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)), 4.0)
    second = Particle(2, ((2.0, 2.0), (4.0, 2.0), (4.0, 4.0), (2.0, 4.0)), 4.0)

    def fail_sat(*args, **kwargs):
        raise TypeError("simulated SAT failure")

    monkeypatch.setattr("external_postprocess.placement.sat_overlap", fail_sat)
    with pytest.raises(TypeError, match="simulated SAT failure"):
        validate_geometry((first, second), (10.0, 10.0))
