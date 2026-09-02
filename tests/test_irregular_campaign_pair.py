from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from external_postprocess.campaign import expand_campaign
from external_postprocess.cli import _make_shapes
from external_postprocess.config import load_config
from external_postprocess.irregular_campaign import PRODUCTION_CONFIG_SHA256
from external_postprocess.irregular_campaign_2d import (
    PRODUCTION_CONFIG_SHA256 as PRODUCTION_CONFIG_2D_SHA256,
)
from external_postprocess.shape_generation import (
    minimum_parallel_separation_degrees,
    radial_symmetry_break_index,
    shape_irregularity_index,
)
from external_postprocess.size_sampling import sample_case


ROOT = Path(__file__).resolve().parents[1]
CONFIG_2D = ROOT / "examples/external_campaign_irregular_2d.json"
CONFIG_3D = ROOT / "examples/external_campaign_irregular_3d_w100.json"
CONFIG_3D_EXACT = (
    ROOT / "examples/external_campaign_irregular_3d_w100_pybullet_sqp_exact.json"
)


def _shared_particle_contract(config) -> dict[str, object]:
    resolved = config.to_dict()
    keys = (
        "master_seed",
        "units",
        "materials",
        "coarse_aggregate",
        "elongated_particles",
        "gradations",
        "scenarios",
        "replicates",
        "sampling_policy",
        "sampling_tolerance",
        "topology_profile",
        "shape_generation",
    )
    contract = {key: resolved[key] for key in keys}
    shape_generation = dict(contract["shape_generation"])
    shape_generation.pop("polyhedron_strategy", None)
    contract["shape_generation"] = shape_generation
    return contract


def test_2d_and_3d_campaigns_share_the_exact_particle_contract():
    config_2d = load_config(CONFIG_2D)
    config_3d = load_config(CONFIG_3D)

    assert _shared_particle_contract(config_2d) == _shared_particle_contract(config_3d)
    assert (config_2d.box.Lx, config_2d.box.Ly) == (
        config_3d.box.Lx,
        config_3d.box.Ly,
    )
    assert config_2d.box.Lz is None
    assert config_3d.box.Lz == 100.0
    cases_2d = expand_campaign(config_2d)
    cases_3d = expand_campaign(config_3d)
    assert len(cases_2d) == len(cases_3d) == 72
    assert [(case.case_id, case.seed) for case in cases_2d] == [
        (case.case_id, case.seed) for case in cases_3d
    ]


def test_exact_3d_config_is_only_a_backend_derivative():
    canonical = json.loads(CONFIG_3D.read_text(encoding="utf-8"))
    production = json.loads(CONFIG_3D_EXACT.read_text(encoding="utf-8"))
    placement = dict(production["placement"])
    placement.pop("backend")
    exact = placement.pop("pybullet_sqp_exact")

    assert placement == canonical["placement"]
    production["placement"] = placement
    assert production == canonical
    assert set(exact) == {
        "blue_noise",
        "pybullet",
        "sqp",
        "terminal_scale_policy",
        "workers",
    }
    assert exact["terminal_scale_policy"] == "prefer_relaxed_0.999"
    assert hashlib.sha256(CONFIG_3D_EXACT.read_bytes()).hexdigest() == (
        PRODUCTION_CONFIG_SHA256
    )


def test_2d_config_is_sealed_for_the_final_paired_audit():
    assert hashlib.sha256(CONFIG_2D.read_bytes()).hexdigest() == PRODUCTION_CONFIG_2D_SHA256


def test_final_pair_audit_rejects_a_modified_2d_production_config(tmp_path: Path):
    document = json.loads(CONFIG_2D.read_text(encoding="utf-8"))
    document["placement"]["clearance"] = 1.0e-6
    modified = tmp_path / "external_campaign_irregular_2d.json"
    modified.write_text(json.dumps(document, sort_keys=True) + "\n", encoding="utf-8")
    completed = subprocess.run(
        (
            sys.executable,
            str(ROOT / "scripts/audit_irregular_campaign_pair.py"),
            "--config-2d",
            str(modified),
            "--campaign-2d",
            str(tmp_path / "campaign_2d"),
            "--campaign-3d",
            str(tmp_path / "campaign_3d"),
        ),
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 1
    assert "configuración exacta sellada" in completed.stderr


def test_pair_auditor_accepts_the_sealed_configuration_contract():
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts/audit_irregular_campaign_pair.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["valid"] is True
    assert report["case_count_per_dimension"] == 72
    assert report["total_case_count"] == 144


@pytest.mark.parametrize("config_path", (CONFIG_2D, CONFIG_3D))
def test_representative_shapes_satisfy_fraction_faces_and_irregularity(config_path):
    config = load_config(config_path)
    case = next(
        item for item in expand_campaign(config) if item.case_id == "CA2_A2_G1_R01"
    )
    sample = sample_case(config, case)
    shapes = _make_shapes(config, case, sample)
    domain_measure = config.box.Lx * config.box.Ly
    if config.dimension == 3:
        domain_measure *= config.box.Lz

    assert math.fsum(shape.measure for shape in shapes) == pytest.approx(
        sample.report.achieved_measure,
        rel=2.0e-14,
    )
    assert sample.report.achieved_measure / domain_measure == pytest.approx(
        config.coarse_aggregate[case.coarse_aggregate_code],
        abs=config.sampling_tolerance,
    )
    assert all(
        5 <= (len(shape.vertices) if config.dimension == 2 else len(shape.facets)) <= 10
        for shape in shapes
    )
    assert min(
        shape_irregularity_index(shape.vertices, shape.facets) for shape in shapes
    ) >= config.shape_generation["minimum_irregularity"]
    assert min(
        minimum_parallel_separation_degrees(shape.vertices, shape.facets)
        for shape in shapes
    ) >= config.shape_generation["minimum_parallel_angle_degrees"]
    assert min(
        radial_symmetry_break_index(shape.vertices) for shape in shapes
    ) >= config.shape_generation["minimum_radial_separation_ratio"]


def test_particle_shape_seed_is_stable_when_sample_order_changes():
    config = load_config(CONFIG_3D)
    case = next(
        item for item in expand_campaign(config) if item.case_id == "CA2_A2_G1_R01"
    )
    sample = sample_case(config, case)
    inclusions = tuple(sample.inclusions[:12])
    forward = _make_shapes(config, case, SimpleNamespace(inclusions=inclusions))
    reverse = _make_shapes(
        config,
        case,
        SimpleNamespace(inclusions=tuple(reversed(inclusions))),
    )

    forward_by_id = {shape.particle_id: shape for shape in forward}
    reverse_by_id = {shape.particle_id: shape for shape in reverse}
    assert set(forward_by_id) == set(reverse_by_id)
    for particle_id in forward_by_id:
        first = forward_by_id[particle_id]
        second = reverse_by_id[particle_id]
        assert first.facets == second.facets
        assert first.vertices.tolist() == second.vertices.tolist()


def test_adjacent_particle_ids_receive_distinct_shape_subseeds():
    config = load_config(CONFIG_3D)
    case = next(iter(expand_campaign(config)))
    sample = sample_case(config, case)
    shapes = _make_shapes(
        config,
        case,
        SimpleNamespace(inclusions=tuple(sample.inclusions[:2])),
    )

    assert shapes[0].facets != shapes[1].facets or not (
        shapes[0].vertices.shape == shapes[1].vertices.shape
        and shapes[0].vertices.tolist() == shapes[1].vertices.tolist()
    )
