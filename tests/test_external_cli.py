from __future__ import annotations

import json
from pathlib import Path

from external_postprocess.cli import main
from external_postprocess.roundtrip import read_2d
from external_postprocess.roundtrip import read_3d


ROOT = Path(__file__).resolve().parents[1]


def test_generate_campaign_cli_one_case_is_complete_and_reproducible(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    arguments = [
        "generate-campaign",
        "--config",
        str(ROOT / "examples" / "external_campaign.json"),
        "--case",
        "CA1_A2_G1_R01",
    ]
    assert main([*arguments, "--outdir", str(first)]) == 0
    assert main([*arguments, "--outdir", str(second)]) == 0
    relative_files = sorted(path.relative_to(first) for path in first.rglob("*") if path.is_file())
    assert relative_files
    assert all((first / path).read_bytes() == (second / path).read_bytes() for path in relative_files)
    case = first / "cases" / "CA1_A2_G1_R01"
    assert read_2d(case).topology.dimension == 2
    assert (case / "preview.png").read_bytes().startswith(b"\x89PNG")
    manifest = json.loads((first / "campaign_manifest.json").read_text())
    assert manifest["selected_case_count"] == 1
    report = json.loads((case / "audit" / "validation_report.json").read_text())
    assert report["geometry"]["elongated_count"] == 0
    assert report["geometry"]["maximum_aspect_ratio"] <= 1.35
    assert report["geometry"]["minimum_particle_face_count"] >= 5
    assert report["geometry"]["maximum_particle_face_count"] <= 10
    assert report["geometry"]["allowed_face_count_range"] == [5, 10]
    assert report["files"]["matrix_explicitly_described"] is True
    assert report["files"]["element_phase_counts"]["matrix"] == 1


def test_cli_refuses_to_overwrite_output_without_explicit_option(tmp_path: Path) -> None:
    outdir = tmp_path / "existing"
    outdir.mkdir()
    (outdir / "owned.txt").write_text("keep", encoding="utf-8")
    result = main(
        [
            "generate-campaign",
            "--config",
            str(ROOT / "examples" / "external_campaign.json"),
            "--outdir",
            str(outdir),
            "--limit",
            "1",
        ]
    )
    assert result == 2
    assert (outdir / "owned.txt").read_text(encoding="utf-8") == "keep"


def test_overwrite_removes_owned_stale_previews_and_old_cases(tmp_path: Path) -> None:
    outdir = tmp_path / "campaign"
    base = [
        "generate-campaign", "--config", str(ROOT / "examples" / "external_campaign.json"),
        "--outdir", str(outdir),
    ]
    assert main([*base, "--case", "CA1_A2_G1_R01"]) == 0
    old_case = outdir / "cases" / "CA1_A2_G1_R01"
    assert (old_case / "preview.png").is_file()
    assert main(
        [
            *base,
            "--case", "CA1_A2_G1_R02",
            "--overwrite",
            "--no-previews",
        ]
    ) == 0
    assert not (old_case / "preview.png").exists()
    assert not any(old_case.rglob("Input_nodos.txt"))
    new_case = outdir / "cases" / "CA1_A2_G1_R02"
    assert (new_case / "Input_nodos.txt").is_file()
    assert not (new_case / "preview.png").exists()


def test_resume_keeps_completed_case_and_rebuilds_manifest(tmp_path: Path) -> None:
    outdir = tmp_path / "campaign"
    arguments = [
        "generate-campaign",
        "--config",
        str(ROOT / "examples" / "external_campaign.json"),
        "--outdir",
        str(outdir),
        "--case",
        "CA1_A2_G1_R01",
        "--no-previews",
    ]
    assert main(arguments) == 0
    marker = outdir / "cases" / "CA1_A2_G1_R01" / "audit" / "placement_report.json"
    before = marker.stat().st_mtime_ns

    assert main([*arguments, "--resume"]) == 0

    assert marker.stat().st_mtime_ns == before
    manifest = json.loads((outdir / "campaign_manifest.json").read_text())
    assert manifest["successful_case_count"] == 1
    assert manifest["failed_case_count"] == 0


def test_resume_fails_closed_on_unmanaged_case_residue(tmp_path: Path) -> None:
    outdir = tmp_path / "campaign"
    arguments = [
        "generate-campaign",
        "--config",
        str(ROOT / "examples/external_campaign.json"),
        "--outdir",
        str(outdir),
        "--case",
        "CA1_A2_G1_R01",
        "--no-previews",
    ]
    assert main(arguments) == 0
    unknown = outdir / "cases/CA1_A2_G1_R01/user-owned.bin"
    unknown.write_bytes(b"do not mix or delete")

    assert main([*arguments, "--resume"]) == 2
    assert unknown.read_bytes() == b"do not mix or delete"


def test_resume_rejects_duplicate_summary_case_ids(tmp_path: Path) -> None:
    outdir = tmp_path / "campaign"
    arguments = [
        "generate-campaign",
        "--config",
        str(ROOT / "examples/external_campaign.json"),
        "--outdir",
        str(outdir),
        "--case",
        "CA1_A2_G1_R01",
        "--no-previews",
    ]
    assert main(arguments) == 0
    summary = outdir / "campaign_summary.csv"
    lines = summary.read_text(encoding="utf-8").splitlines()
    summary.write_text("\n".join([*lines, lines[-1]]) + "\n", encoding="utf-8")
    marker = outdir / "cases/CA1_A2_G1_R01/audit/placement_report.json"
    before = marker.read_bytes()

    assert main([*arguments, "--resume"]) == 2
    assert marker.read_bytes() == before


def test_generated_campaign_rejects_unsupported_partition_before_writing(tmp_path: Path) -> None:
    raw = json.loads((ROOT / "examples" / "external_campaign.json").read_text())
    raw["topology_profile"] = "conforming_partition"
    raw["decisions"]["D5"] = "conforming_partition"
    path = tmp_path / "partition.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    outdir = tmp_path / "partition-output"
    assert main(
        [
            "generate-campaign", "--config", str(path), "--outdir", str(outdir), "--limit", "1"
        ]
    ) == 2
    assert not outdir.exists()


def test_export_existing_cli_converts_units_and_roundtrips(tmp_path: Path) -> None:
    result_dir = tmp_path / "legacy"
    result_dir.mkdir()
    geometry = {
        "dimension": 2,
        "length_unit": "cm",
        "box": [10.0, 20.0],
        "particles": [
            {
                "particle_id": 1,
                "class_id": 7,
                "vertices": [[2.0, 3.0], [4.0, 3.0], [4.0, 5.0], [2.0, 5.0]],
                "facets": [],
            }
        ],
    }
    (result_dir / "geometry.json").write_text(json.dumps(geometry), encoding="utf-8")
    config = {
        "source_length_unit": "cm",
        "materials": {
            "matrix": {"E": 35.0, "nu": 0.16, "E_unit": "GPa"},
            "aggregate": {"E": 162.0, "nu": 0.17, "E_unit": "GPa"},
        },
        "topology_profile": "single_matrix",
    }
    config_path = tmp_path / "export.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    outdir = tmp_path / "exported"
    assert main(
        [
            "export-existing",
            "--result-dir",
            str(result_dir),
            "--config",
            str(config_path),
            "--outdir",
            str(outdir),
            "--no-previews",
        ]
    ) == 0
    loaded = read_2d(outdir)
    assert loaded.topology.box == (100.0, 200.0)
    assert loaded.topology.elements[0].E == 35000.0
    assert loaded.topology.elements[1].E == 162000.0
    manifest = json.loads((outdir / "export_manifest.json").read_text(encoding="utf-8"))
    assert manifest["particle_count"] == 1


def test_export_existing_3d_writes_four_file_contract(tmp_path: Path) -> None:
    result_dir = tmp_path / "source3d"
    result_dir.mkdir()
    vertices = [
        [2, 2, 2], [4, 2, 2], [4, 4, 2], [2, 4, 2],
        [2, 2, 4], [4, 2, 4], [4, 4, 4], [2, 4, 4],
    ]
    facets = [
        [0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4],
        [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7],
    ]
    geometry = {
        "dimension": 3,
        "length_unit": "mm",
        "box": [10, 10, 10],
        "particles": [{"particle_id": 1, "vertices": vertices, "facets": facets}],
    }
    (result_dir / "geometry.json").write_text(json.dumps(geometry), encoding="utf-8")
    config_path = tmp_path / "export3d.json"
    config_path.write_text(
        json.dumps(
            {
                "source_length_unit": "mm",
                "materials": {
                    "matrix": {"E": 35000, "nu": 0.16},
                    "aggregate": {"E": 162000, "nu": 0.17},
                },
            }
        ),
        encoding="utf-8",
    )
    outdir = tmp_path / "out3d"
    assert main(
        [
            "export-existing",
            "--result-dir", str(result_dir),
            "--config", str(config_path),
            "--outdir", str(outdir),
            "--no-previews",
        ]
    ) == 0
    assert read_3d(outdir).topology.dimension == 3
    assert {path.name for path in outdir.glob("*.txt")} == {
        "Input_nodos.txt", "input_elements.txt", "Input_caras.txt", "Input_aristas.txt"
    }


def test_export_existing_rejects_malformed_dimension_box_and_indices(tmp_path: Path) -> None:
    result_dir = tmp_path / "bad"
    result_dir.mkdir()
    config_path = tmp_path / "materials.json"
    config_path.write_text(
        json.dumps(
            {
                "source_length_unit": "mm",
                "materials": {
                    "matrix": {"E": 35000, "nu": 0.16},
                    "aggregate": {"E": 162000, "nu": 0.17},
                },
            }
        ),
        encoding="utf-8",
    )
    bad_geometries = (
        {"dimension": 2.7, "box": [10, 10], "particles": []},
        {"dimension": 3, "box": {"Lx": 10, "Ly": 10}, "particles": []},
        {
            "dimension": 3,
            "box": [10, 10, 10],
            "particles": [
                {
                    "particle_id": 1,
                    "vertices": [[1, 1, 1], [2, 1, 1], [1, 2, 1], [1, 1, 2]],
                    "facets": [[0, 1, 2.5], [0, 3, 1], [1, 3, 2], [2, 3, 0]],
                }
            ],
        },
    )
    for index, geometry in enumerate(bad_geometries):
        (result_dir / "geometry.json").write_text(json.dumps(geometry), encoding="utf-8")
        assert main(
            [
                "export-existing", "--result-dir", str(result_dir),
                "--config", str(config_path), "--outdir", str(tmp_path / f"bad-{index}"),
            ]
        ) == 2
