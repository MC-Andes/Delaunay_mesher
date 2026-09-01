from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from external_postprocess.campaign import derive_subseed
import external_postprocess.irregular_geometry_gate as gate_module
from external_postprocess.irregular_geometry_gate import (
    IrregularGeometryGateError,
    IrregularGeometryGateSettings,
    audit_geometry_population,
    audit_particle_geometry,
    run_irregular_geometry_gate,
    shape_fingerprint,
)
from external_postprocess.shape_generation import ShapeGenerationError


def _small_gate():
    return run_irregular_geometry_gate(
        settings=IrregularGeometryGateSettings(count=8, seed=123, montage_count=8)
    )


def test_small_geometry_gate_is_deterministic_diverse_and_atomic(tmp_path: Path) -> None:
    report_path = tmp_path / "gate.json"
    montage_path = tmp_path / "montage.png"
    settings = IrregularGeometryGateSettings(count=8, seed=123, montage_count=8)

    first = run_irregular_geometry_gate(
        settings=settings,
        report_path=report_path,
        montage_path=montage_path,
    )
    second = run_irregular_geometry_gate(settings=settings)

    assert first.report["valid"] is True
    assert first.report["audit"]["particle_count"] == 8
    assert first.report["audit"]["diversity"]["unique_fingerprint_fraction"] == 1.0
    assert first.report["audit"]["diversity"]["distinct_face_count"] >= 2
    assert first.report["generation"]["subseeds"] == [
        derive_subseed(123, "irregular_shape", particle_id)
        for particle_id in range(1, 9)
    ]
    assert first.report["audit"] == second.report["audit"]
    assert json.loads(report_path.read_text(encoding="utf-8")) == first.report
    assert montage_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert first.report["montage"]["particle_count"] == 8
    assert sorted(path.name for path in tmp_path.iterdir()) == ["gate.json", "montage.png"]


def test_fingerprint_is_rigid_and_scale_invariant_but_duplicates_are_rejected() -> None:
    result = _small_gate()
    particle = result.particles[0]
    angle = 0.71
    rotation = np.asarray(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    transformed = particle.with_vertices(
        3.7 * particle.vertices @ rotation.T + np.asarray((11.0, -4.0, 8.0))
    )

    assert shape_fingerprint(transformed) == shape_fingerprint(particle)
    duplicates = tuple(replace(particle, particle_id=index) for index in range(1, 9))
    with pytest.raises(IrregularGeometryGateError, match="fingerprint|face counts") as caught:
        audit_geometry_population(duplicates)
    assert caught.value.report is not None
    assert caught.value.report["valid"] is False


def test_independent_audit_rejects_inward_face_orientation() -> None:
    particle = _small_gate().particles[0]
    facets = list(particle.facets)
    facets[0] = tuple(reversed(facets[0]))
    altered = replace(particle, facets=tuple(facets))

    with pytest.raises(IrregularGeometryGateError, match="oriented|outward"):
        audit_particle_geometry(altered)


def test_generation_failure_is_explicit_and_persists_no_fallback_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args, **kwargs):
        raise ShapeGenerationError("fixture exhaustion")

    monkeypatch.setattr(gate_module, "generate_shape", fail)
    report_path = tmp_path / "failure.json"

    with pytest.raises(IrregularGeometryGateError, match="no fallback"):
        run_irregular_geometry_gate(
            settings=IrregularGeometryGateSettings(count=2, seed=55),
            report_path=report_path,
        )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["valid"] is False
    assert report["generation"]["regular_fallback_allowed"] is False
    assert "no fallback was used" in report["failure"]["message"]
