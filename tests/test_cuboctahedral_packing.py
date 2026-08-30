from types import SimpleNamespace

import pytest

from external_postprocess.campaign import expand_campaign
from external_postprocess.config import load_config
from external_postprocess.cuboctahedral_packing import (
    CuboctahedralPackingError,
    _BOUNDING_FILL,
    _TEMPLATE_FACETS,
    _TEMPLATE_VERTICES,
    _TEMPLATE_VOLUME,
    pack_cuboctahedral_particles,
)
from external_postprocess.shape_generation import (
    measure_aspect_ratio,
    polyhedron_volume,
)
from external_postprocess.size_sampling import sample_case
from external_postprocess.spatial_validation import validate_spatial_distribution
from external_postprocess.validation import validate_geometry


def _inclusion(particle_id, volume):
    return SimpleNamespace(
        particle_id=particle_id,
        class_id=1,
        size_bin="test",
        diameter=1.0,
        target_measure=volume,
        elongated=False,
        target_aspect_ratio=None,
    )


def test_cuboctahedron_is_closed_equiaxial_and_fills_five_sixths_of_cube():
    assert len(_TEMPLATE_VERTICES) == 12
    assert len(_TEMPLATE_FACETS) == 14
    assert sorted(map(len, _TEMPLATE_FACETS)) == [3] * 8 + [4] * 6
    assert polyhedron_volume(_TEMPLATE_VERTICES, _TEMPLATE_FACETS) == pytest.approx(
        _TEMPLATE_VOLUME
    )
    assert _TEMPLATE_VOLUME / 8.0 == pytest.approx(_BOUNDING_FILL)
    assert measure_aspect_ratio(_TEMPLATE_VERTICES) == pytest.approx(1.0)


def test_cuboctahedra_have_exact_volume_and_nonoverlapping_slots():
    inclusions = tuple(_inclusion(index, volume) for index, volume in enumerate((80, 40, 20, 10), 1))
    result = pack_cuboctahedral_particles(inclusions, (10.0, 20.0, 10.0))

    assert sum(item.measure for item in result.particles) == pytest.approx(150.0)
    assert result.report["particle_face_count"] == 14
    assert result.report["maximum_aspect_ratio"] == pytest.approx(1.0)
    report = validate_geometry(
        result.particles,
        (10.0, 20.0, 10.0),
        expected_fraction=150.0 / 2000.0,
        expected_elongated_fraction=0.0,
        maximum_aspect_ratio=1.35,
        face_count_range=None,
    )
    assert report["valid"]


def test_cuboctahedral_fallback_packs_previous_case_13():
    config = load_config("examples/external_campaign_3d_w100.json")
    case = next(
        item
        for item in expand_campaign(config)
        if item.case_id == "CA2_A2_G1_R01"
    )
    sample = sample_case(config, case)

    result = pack_cuboctahedral_particles(
        sample.inclusions,
        config.box,
        tolerance=float(config.placement["tolerance"]),
    )

    assert len(result.particles) == 480
    assert result.report["aggregate_measure"] == pytest.approx(
        sum(item.target_measure for item in sample.inclusions)
    )
    assert result.report["maximum_aspect_ratio"] <= 1.0 + 1.0e-12
    assert result.report["bounding_slot_fraction"] < 1.0
    assert result.report["all_former_stratification_planes_crossed"]
    geometry = validate_geometry(
        result.particles,
        (config.box.Lx, config.box.Ly, config.box.Lz),
        expected_fraction=sum(
            item.target_measure for item in sample.inclusions
        )
        / (config.box.Lx * config.box.Ly * config.box.Lz),
        expected_elongated_fraction=0.0,
        maximum_aspect_ratio=1.35,
        face_count_range=None,
    )
    assert geometry["valid"]
    spatial = validate_spatial_distribution(result.particles, config.box)
    assert spatial["valid"], spatial


def test_randomized_packing_is_reproducible_and_seed_sensitive():
    inclusions = tuple(
        _inclusion(index, 2.0 + index / 10.0) for index in range(1, 33)
    )
    first = pack_cuboctahedral_particles(
        inclusions, (20.0, 40.0, 20.0), seed=9173, layout_candidates=16
    )
    repeated = pack_cuboctahedral_particles(
        inclusions, (20.0, 40.0, 20.0), seed=9173, layout_candidates=16
    )
    different = pack_cuboctahedral_particles(
        inclusions, (20.0, 40.0, 20.0), seed=9174, layout_candidates=16
    )

    assert [slot.lower for slot in first.slots] == [
        slot.lower for slot in repeated.slots
    ]
    assert [slot.lower for slot in first.slots] != [
        slot.lower for slot in different.slots
    ]
    assert first.report["spatial_seed"] == 9173


def test_cuboctahedral_packing_rejects_impossible_volume_and_elongated_input():
    with pytest.raises(CuboctahedralPackingError, match="exceed the specimen"):
        pack_cuboctahedral_particles(
            (_inclusion(1, 1900.0),), (10.0, 20.0, 10.0), clearance=0.0
        )
    elongated = _inclusion(1, 10.0)
    elongated.elongated = True
    with pytest.raises(CuboctahedralPackingError, match="non-elongated"):
        pack_cuboctahedral_particles((elongated,), (10.0, 20.0, 10.0))
