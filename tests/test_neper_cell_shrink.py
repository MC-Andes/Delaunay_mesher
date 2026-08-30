from types import SimpleNamespace

import numpy as np
import pytest

from neper_topology import ConvexCellData

from external_postprocess.neper_cell_shrink import (
    NeperCellShrinkResult,
    NeperCellShrinkError,
    _rounding_transform,
    build_neper_cell_shrink_particles,
)
from external_postprocess.neper_cell_shrink_cli import (
    generate_neper_cell_shrink_case,
    generate_neper_cell_shrink_case_from_neper,
)
from external_postprocess.campaign import expand_campaign
from external_postprocess.config import CampaignConfig
from external_postprocess.placement import PlacedParticle
from external_postprocess.shape_generation import measure_aspect_ratio
from external_postprocess.size_sampling import SampleReport, diameter_from_particle_measure
from external_postprocess.validation import validate_geometry


_FACETS = (
    (0, 3, 2, 1),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (1, 2, 6, 5),
    (2, 3, 7, 6),
    (3, 0, 4, 7),
)


def _cuboid(cell_id, x0, x1, y0=0.0, y1=20.0, z0=0.0, z1=10.0):
    vertices = (
        (x0, y0, z0),
        (x1, y0, z0),
        (x1, y1, z0),
        (x0, y1, z0),
        (x0, y0, z1),
        (x1, y0, z1),
        (x1, y1, z1),
        (x0, y1, z1),
    )
    volume = (x1 - x0) * (y1 - y0) * (z1 - z0)
    center = ((x0 + x1) / 2.0, (y0 + y1) / 2.0, (z0 + z1) / 2.0)
    return ConvexCellData(cell_id, vertices, _FACETS), SimpleNamespace(
        valid=True, centroid=center, measure=volume
    )


class _FakeTopology:
    dimension = 3
    valid = True

    def __init__(self, definitions):
        self._data = {data.cell_id: data for data, _ in definitions}
        self.cells = {data.cell_id: cell for data, cell in definitions}
        unique = sorted(
            {
                tuple(point)
                for data, _ in definitions
                for point in data.vertices
            }
        )
        self.vertices = {
            index: SimpleNamespace(coordinates=point)
            for index, point in enumerate(unique, start=1)
        }

    def to_convex_cell_data(self, cell_id):
        return self._data[cell_id]


def _inclusion(particle_id, volume):
    return SimpleNamespace(
        particle_id=particle_id,
        class_id=1,
        size_bin="test",
        diameter=diameter_from_particle_measure(volume, 3),
        target_measure=volume,
        elongated=False,
        target_aspect_ratio=None,
    )


def test_rounding_transform_is_volume_preserving_and_rotation_invariant():
    data, _ = _cuboid(1, 0.0, 2.0)
    vertices = np.asarray(data.vertices)
    angle = 0.61
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rotated = vertices @ rotation.T

    transform, source, rounded, strength = _rounding_transform(rotated, 1.35)

    assert source == pytest.approx(measure_aspect_ratio(vertices))
    assert rounded == pytest.approx(1.35)
    assert 0.0 < strength <= 1.0
    assert np.linalg.det(transform) == pytest.approx(1.0)


def test_cell_shrink_assigns_by_capacity_and_builds_exact_rounded_particles():
    topology = _FakeTopology(
        (_cuboid(1, 0.0, 7.0), _cuboid(2, 7.0, 10.0))
    )
    result = build_neper_cell_shrink_particles(
        topology,
        (_inclusion(1, 100.0), _inclusion(2, 15.0)),
        (10.0, 20.0, 10.0),
        maximum_aspect_ratio=1.35,
    )

    assignments = {item.particle_id: item for item in result.assignments}
    assert assignments[1].rounded_capacity > assignments[2].rounded_capacity
    assert assignments[1].target_measure == 100.0
    assert assignments[2].target_measure == 15.0
    assert all(item.final_aspect_ratio <= 1.35 * (1.0 + 1e-10) for item in result.assignments)
    assert sum(item.measure for item in result.particles) == pytest.approx(115.0)
    assert result.report["matrix_measure"] == pytest.approx(1885.0)
    assert result.report["maximum_source_face_count"] == 6

    report = validate_geometry(
        result.particles,
        (10.0, 20.0, 10.0),
        expected_fraction=115.0 / 2000.0,
        expected_elongated_fraction=0.0,
        maximum_aspect_ratio=1.35,
        face_count_range=None,
    )
    assert report["valid"]


def test_cell_shrink_rejects_a_particle_larger_than_rounded_capacity():
    topology = _FakeTopology((_cuboid(1, 0.0, 10.0),))

    with pytest.raises(NeperCellShrinkError, match="rounded cell capacity"):
        build_neper_cell_shrink_particles(
            topology,
            (_inclusion(1, 1500.0),),
            (10.0, 20.0, 10.0),
            maximum_aspect_ratio=1.05,
        )


def test_cell_shrink_rejects_wrong_cell_count_and_box():
    topology = _FakeTopology((_cuboid(1, 0.0, 10.0),))

    with pytest.raises(NeperCellShrinkError, match="cells for 2 inclusions"):
        build_neper_cell_shrink_particles(
            topology,
            (_inclusion(1, 10.0), _inclusion(2, 10.0)),
            (10.0, 20.0, 10.0),
        )
    with pytest.raises(NeperCellShrinkError, match="domain bounds"):
        build_neper_cell_shrink_particles(
            topology,
            (_inclusion(1, 10.0),),
            (10.0, 21.0, 10.0),
        )


def test_cell_shrink_rejects_elongated_inclusions():
    topology = _FakeTopology((_cuboid(1, 0.0, 10.0),))
    inclusion = _inclusion(1, 10.0)
    inclusion.elongated = True

    with pytest.raises(NeperCellShrinkError, match="non-elongated"):
        build_neper_cell_shrink_particles(
            topology,
            (inclusion,),
            (10.0, 20.0, 10.0),
        )


def test_case_writer_exports_explicit_matrix_and_copies_source_tess(
    tmp_path, monkeypatch
):
    config = CampaignConfig.default(dimension=3, Lz=100.0)
    case = expand_campaign(config)[0]
    inclusions = (_inclusion(1, 1000.0), _inclusion(2, 1000.0))
    sample = SimpleNamespace(
        inclusions=inclusions,
        report=SampleReport(
            case_id=case.case_id,
            policy="test",
            dimension=3,
            target_measure=2000.0,
            achieved_measure=2000.0,
            relative_error=0.0,
            gradation_normalized_absolute_error=0.0,
            target_elongated_fraction=0.0,
            achieved_elongated_fraction=0.0,
            bin_reports=(),
        ),
    )

    def cube_particle(particle_id, origin):
        data, _ = _cuboid(
            particle_id,
            origin[0],
            origin[0] + 10.0,
            origin[1],
            origin[1] + 10.0,
            origin[2],
            origin[2] + 10.0,
        )
        vertices = np.asarray(data.vertices)
        return PlacedParticle(
            particle_id=particle_id,
            class_id=1,
            size_bin="test",
            diameter=diameter_from_particle_measure(1000.0, 3),
            target_measure=1000.0,
            elongated=False,
            target_aspect_ratio=None,
            center=np.mean(vertices, axis=0),
            orientation=np.eye(3),
            vertices=vertices,
            facets=data.facets,
            aspect_ratio=1.0,
            measure=1000.0,
        )

    particles = (cube_particle(1, (10.0, 10.0, 10.0)), cube_particle(2, (40.0, 40.0, 40.0)))
    shrink_result = NeperCellShrinkResult(
        particles=particles,
        assignments=(),
        report={"valid": True},
    )
    monkeypatch.setattr(
        "external_postprocess.neper_cell_shrink_cli.sample_case",
        lambda _config, _case: sample,
    )
    monkeypatch.setattr(
        "external_postprocess.neper_cell_shrink_cli.load_neper_cell_shrink_particles",
        lambda *args, **kwargs: shrink_result,
    )
    source = tmp_path / "source.tess"
    source.write_text("synthetic tess copy\n", encoding="utf-8")
    output = tmp_path / "result"

    summary = generate_neper_cell_shrink_case(config, case, source, output)

    assert summary["valid"]
    assert summary["matrix_explicitly_described"]
    assert (output / "Input_nodos.txt").is_file()
    assert (output / "Input_caras.txt").is_file()
    assert (output / "input_elements.txt").read_text(encoding="utf-8").splitlines()[0].startswith("1,35000")
    assert (output / "audit/source_container.tess").read_text(encoding="utf-8") == "synthetic tess copy\n"


def test_case_writer_uses_cuboctahedral_fallback_and_keeps_matrix(
    tmp_path, monkeypatch
):
    config = CampaignConfig.default(dimension=3, Lz=100.0)
    case = expand_campaign(config)[0]
    sample = SimpleNamespace(
        inclusions=(_inclusion(1, 1000.0), _inclusion(2, 500.0)),
        report=SampleReport(
            case_id=case.case_id,
            policy="test",
            dimension=3,
            target_measure=1500.0,
            achieved_measure=1500.0,
            relative_error=0.0,
            gradation_normalized_absolute_error=0.0,
            target_elongated_fraction=0.0,
            achieved_elongated_fraction=0.0,
            bin_reports=(),
        ),
    )
    monkeypatch.setattr(
        "external_postprocess.neper_cell_shrink_cli.sample_case",
        lambda _config, _case: sample,
    )

    def reject_shrink(*_args, **_kwargs):
        raise NeperCellShrinkError("synthetic rounded capacity rejection")

    monkeypatch.setattr(
        "external_postprocess.neper_cell_shrink_cli.load_neper_cell_shrink_particles",
        reject_shrink,
    )
    source = tmp_path / "source.tess"
    source.write_text("synthetic tess copy\n", encoding="utf-8")
    output = tmp_path / "fallback"

    summary = generate_neper_cell_shrink_case(config, case, source, output)

    assert summary["strategy"] == "randomized_cuboctahedral_guillotine_fallback"
    assert summary["maximum_aspect_ratio"] == pytest.approx(1.0)
    assert summary["matrix_explicitly_described"]
    assert "rounded capacity rejection" in summary["neper_cell_shrink_rejection"]
    assert (output / "input_elements.txt").read_text(
        encoding="utf-8"
    ).splitlines()[0].startswith("1,35000")


def test_generated_neper_case_preserves_generation_audit(tmp_path, monkeypatch):
    config = CampaignConfig.default(dimension=3, Lz=100.0)
    case = expand_campaign(config)[0]

    def fake_generate(_inclusions, _box, _seed, workdir, **_kwargs):
        directory = type(tmp_path)(workdir)
        artifacts = {}
        for name in (
            "container_tessellation.tess",
            "container_tessellation.log",
            "balanced_container_targets.txt",
            "balanced_container_ids.txt",
            "container_generation_report.json",
            "container_tessellation.stcell",
            "container_tessellation.geo",
        ):
            path = directory / name
            path.write_text(f"{name}\n", encoding="utf-8")
            artifacts[name] = path
        return SimpleNamespace(
            tessellation=artifacts["container_tessellation.tess"],
            log=artifacts["container_tessellation.log"],
            target_file=artifacts["balanced_container_targets.txt"],
            id_file=artifacts["balanced_container_ids.txt"],
            statistics=artifacts["container_tessellation.stcell"],
            geometry=artifacts["container_tessellation.geo"],
        )

    def fake_case(_config, _case, source, outdir, **_kwargs):
        output = type(tmp_path)(outdir)
        (output / "audit").mkdir(parents=True)
        (output / "audit/source_container.tess").write_text(
            type(tmp_path)(source).read_text(encoding="utf-8"), encoding="utf-8"
        )
        return {"valid": True, "source_tessellation": str(source)}

    monkeypatch.setattr(
        "external_postprocess.neper_cell_shrink_cli.generate_neper_container_tessellation",
        fake_generate,
    )
    monkeypatch.setattr(
        "external_postprocess.neper_cell_shrink_cli.sample_case",
        lambda _config, _case: SimpleNamespace(inclusions=(_inclusion(1, 10.0),)),
    )
    monkeypatch.setattr(
        "external_postprocess.neper_cell_shrink_cli.generate_neper_cell_shrink_case",
        fake_case,
    )
    output = tmp_path / "generated"

    summary = generate_neper_cell_shrink_case_from_neper(
        config,
        case,
        output,
        neper="/fake/neper",
    )

    assert summary["valid"]
    assert summary["source_tessellation"] == "generated_by_neper"
    assert set(summary["neper_generation_outputs"]) == {
        "log",
        "targets",
        "ids",
        "report",
        "statistics",
        "geometry",
    }
    for relative_path in summary["neper_generation_outputs"].values():
        assert (output / relative_path).is_file()
