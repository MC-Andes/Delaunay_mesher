from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

import external_postprocess.irregular_geometry_gate_2d as geometry_gate_module
from external_postprocess.irregular_geometry_gate_2d import (
    GEOMETRY_GATE_2D_COUNT,
    GEOMETRY_GATE_2D_MONTAGE_COUNT,
    GEOMETRY_GATE_2D_SEED,
    IrregularGeometryGate2DError,
    IrregularGeometryGate2DResult,
    IrregularGeometryGate2DSettings,
    audit_geometry_population_2d,
    run_irregular_geometry_gate_2d,
)


@pytest.fixture(scope="module")
def geometry_gate_result(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path, IrregularGeometryGate2DResult]:
    root = tmp_path_factory.mktemp("irregular_geometry_gate_2d")
    report = root / "geometry_gate_report.json"
    montage = root / "geometry_gate_montage.png"
    result = run_irregular_geometry_gate_2d(
        settings=IrregularGeometryGate2DSettings(),
        report_path=report,
        montage_path=montage,
    )
    return report, montage, result


def test_sealed_population_covers_geometry_and_capacity_contract(
    geometry_gate_result: tuple[Path, Path, IrregularGeometryGate2DResult],
) -> None:
    report_path, montage_path, result = geometry_gate_result
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert result.report == report
    assert report["valid"] is True
    assert report["gate"] == "irregular_polygon_geometry_2d"
    assert report["generation"]["requested_count"] == GEOMETRY_GATE_2D_COUNT
    assert report["generation"]["generated_count"] == GEOMETRY_GATE_2D_COUNT
    assert report["generation"]["seed"] == GEOMETRY_GATE_2D_SEED
    assert report["generation"]["regular_fallback_allowed"] is False
    assert len(report["generation"]["subseeds"]) == GEOMETRY_GATE_2D_COUNT
    assert len(set(report["generation"]["subseeds"])) == GEOMETRY_GATE_2D_COUNT

    diversity = report["audit"]["diversity"]
    assert diversity["side_count_histogram"] == {
        "5": 384,
        "6": 293,
        "7": 188,
        "8": 96,
        "9": 33,
        "10": 6,
    }
    assert diversity["all_side_counts_present"] is True
    assert diversity["unique_fingerprint_fraction"] == 1.0
    assert diversity["maximum_fingerprint_multiplicity"] == 1
    assert diversity["mean_oriented_bounding_box_ratio"] == pytest.approx(1.3183649427978472)
    assert diversity["maximum_oriented_bounding_box_ratio"] == pytest.approx(1.6586915311364874)
    records = report["audit"]["records"]
    assert len(records) == GEOMETRY_GATE_2D_COUNT
    assert all(
        record["ccw"]
        and record["strictly_convex"]
        and record["facets_empty"]
        and record["vertex_centered"]
        and record["oriented_bounding_box_excess_area"] >= 0.0
        for record in records
    )
    assert report["montage"]["particle_count"] == GEOMETRY_GATE_2D_MONTAGE_COUNT
    assert montage_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert not tuple(report_path.parent.glob(".geometry_gate_report.json.*"))


def test_gate_is_byte_deterministic_and_rejects_stale_or_overcapacity_evidence(
    geometry_gate_result: tuple[Path, Path, IrregularGeometryGate2DResult],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report_path, montage_path, first = geometry_gate_result
    first_report = report_path.read_bytes()
    first_montage = montage_path.read_bytes()
    second = run_irregular_geometry_gate_2d(
        settings=IrregularGeometryGate2DSettings(),
        report_path=report_path,
        montage_path=montage_path,
    )
    assert report_path.read_bytes() == first_report
    assert montage_path.read_bytes() == first_montage
    assert [particle.vertices.tolist() for particle in second.particles] == [
        particle.vertices.tolist() for particle in first.particles
    ]

    stale = replace(first.particles[0], measure=2.0)
    with pytest.raises(IrregularGeometryGate2DError, match="stored measure"):
        audit_geometry_population_2d((stale, *first.particles[1:]))

    monkeypatch.setattr(geometry_gate_module, "MAXIMUM_ORIENTED_BOUNDING_BOX_RATIO", 1.0)
    with pytest.raises(IrregularGeometryGate2DError, match="capacity contract"):
        audit_geometry_population_2d(first.particles)
