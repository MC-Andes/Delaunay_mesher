import csv
import json

from external_postprocess.neper_cell_shrink_campaign import run_campaign


def test_campaign_runner_writes_manifest_summary_and_resumes(
    tmp_path, monkeypatch
):
    source = tmp_path / "template.tess"
    source.write_text("audited template\n", encoding="utf-8")
    output = tmp_path / "campaign"
    calls = []

    def fake_preflight(_config, cases):
        return {
            "valid": True,
            "case_count": len(cases),
            "total_particles": 2,
            "maximum_bounding_slot_fraction": 0.5,
            "maximum_aspect_ratio": 1.0,
        }

    def fake_case(
        _config_path,
        case_id,
        output_root,
        _source_tessellation,
        _neper,
        _neper_maximum_iterations,
        _neper_timeout,
    ):
        calls.append(case_id)
        case_dir = type(output)(output_root) / "cases" / case_id
        (case_dir / "audit").mkdir(parents=True)
        summary = {
            "valid": True,
            "strategy": "cuboctahedral_guillotine_fallback",
            "particle_count": 1,
            "requested_aggregate_fraction": 0.3,
            "realized_aggregate_fraction": 0.3,
            "maximum_aspect_ratio": 1.0,
            "minimum_face_count": 14,
            "maximum_face_count": 14,
            "matrix_explicitly_described": True,
        }
        (case_dir / "summary.json").write_text(
            json.dumps(summary), encoding="utf-8"
        )
        (case_dir / "audit/validation_report.json").write_text(
            json.dumps({"valid": True}), encoding="utf-8"
        )
        (case_dir / "audit/spatial_distribution_report.json").write_text(
            json.dumps({"valid": True}), encoding="utf-8"
        )
        return {
            "case_id": case_id,
            "status": "ok",
            "seed": 1,
            "strategy": summary["strategy"],
            "particle_count": 1,
            "requested_aggregate_fraction": 0.3,
            "realized_aggregate_fraction": 0.3,
            "maximum_aspect_ratio": 1.0,
            "minimum_face_count": 14,
            "maximum_face_count": 14,
            "matrix_explicitly_described": True,
            "elapsed_seconds": 0.01,
            "error": "",
        }

    monkeypatch.setattr(
        "external_postprocess.neper_cell_shrink_campaign._preflight", fake_preflight
    )
    monkeypatch.setattr(
        "external_postprocess.neper_cell_shrink_campaign._run_case", fake_case
    )
    config = "examples/external_campaign_3d_w100.json"

    first = run_campaign(
        config,
        output,
        source_tessellation=source,
        workers=1,
        limit=2,
    )

    assert first["valid"]
    assert first["completed_case_count"] == 2
    assert len(calls) == 2
    manifest = json.loads((output / "campaign_manifest.json").read_text())
    assert manifest["selected_case_count"] == 2
    assert manifest["results_versioned_in_git"] is False
    with (output / "campaign_summary.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["case_id"] for row in rows] == manifest["selected_case_ids"]
    assert all(row["status"] == "ok" for row in rows)

    calls.clear()
    second = run_campaign(
        config,
        output,
        source_tessellation=source,
        workers=1,
        limit=2,
        resume=True,
    )

    assert second["valid"]
    assert second["completed_case_count"] == 2
    assert calls == []
