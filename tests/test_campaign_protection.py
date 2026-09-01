from __future__ import annotations

import json
import os
from pathlib import Path
import importlib
import sys
from types import SimpleNamespace

import pytest

from external_postprocess.campaign_protection import (
    CampaignProtectionError,
    assert_outside_official_campaign,
    build_campaign_inventory,
    create_campaign_inventory,
    verify_campaign_inventory,
)
from external_postprocess.packing import (
    gate_b_reference,
    gate_c_reference,
    gate_d_reference,
    pybullet_reference,
    sqp_reference,
)
from external_postprocess import neper_cell_shrink_cli
from external_postprocess import neper_cell_shrink_campaign
from external_postprocess import neper_container_generation


CASE_IDS = ("CA2_A2_G1_R01", "CA4_A3_G4_R01")


def _campaign(tmp_path: Path, *, summary: bool = True) -> Path:
    root = tmp_path / "campaign"
    for index, case_id in enumerate(CASE_IDS):
        case = root / "cases" / case_id
        (case / "audit").mkdir(parents=True)
        (case / "summary.json").write_text(
            json.dumps({"case_id": case_id, "index": index}) + "\n",
            encoding="utf-8",
        )
        (case / "audit" / "validation.json").write_bytes(
            f"valid:{case_id}\n".encode("ascii")
        )
    if summary:
        (root / "campaign_summary.csv").write_text(
            "case_id,status\n" + "\n".join(f"{case_id},ok" for case_id in CASE_IDS),
            encoding="utf-8",
        )
    return root


def _case_snapshot(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted((root / "cases").rglob("*"))
        if path.is_file()
    }


def test_create_is_atomic_read_only_and_roundtrips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _campaign(tmp_path)
    before = _case_snapshot(root)
    inventory_path = tmp_path / "audit" / "historical_cases.json"
    replacements: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def record_replace(source: str | Path, destination: str | Path) -> None:
        replacements.append((Path(source), Path(destination)))
        real_replace(source, destination)

    monkeypatch.setattr(os, "replace", record_replace)
    inventory = create_campaign_inventory(root, reversed(CASE_IDS), inventory_path)

    assert inventory["case_ids"] == sorted(CASE_IDS)
    assert inventory["hash_algorithm"] == "sha256"
    assert len(inventory["cases"][CASE_IDS[0]]["files"]) == 2
    assert inventory["campaign_summary_csv"]["path"] == "campaign_summary.csv"
    assert replacements == [(replacements[0][0], inventory_path)]
    assert replacements[0][0].parent == inventory_path.parent
    assert not replacements[0][0].exists()
    assert _case_snapshot(root) == before

    verification = verify_campaign_inventory(root, CASE_IDS, inventory_path)
    assert verification["valid"] is True
    assert verification["missing"] == []
    assert verification["changed"] == []
    assert verification["extra"] == []


def test_verify_detects_missing_changed_and_extra_paths(tmp_path: Path) -> None:
    root = _campaign(tmp_path)
    inventory_path = tmp_path / "historical.json"
    create_campaign_inventory(root, CASE_IDS, inventory_path)

    (root / "cases" / CASE_IDS[0] / "summary.json").write_text(
        "changed\n", encoding="utf-8"
    )
    (root / "cases" / CASE_IDS[0] / "audit" / "validation.json").unlink()
    extra_directory = root / "cases" / CASE_IDS[1] / "new" / "empty"
    extra_directory.mkdir(parents=True)
    (root / "cases" / CASE_IDS[1] / "new" / "artifact.bin").write_bytes(b"extra")
    (root / "campaign_summary.csv").write_text("changed\n", encoding="utf-8")

    verification = verify_campaign_inventory(root, CASE_IDS, inventory_path)

    assert verification["valid"] is False
    assert verification["changed"] == [
        "campaign_summary.csv",
        f"cases/{CASE_IDS[0]}/summary.json",
    ]
    assert verification["missing"] == [
        f"cases/{CASE_IDS[0]}/audit/validation.json"
    ]
    assert verification["extra"] == [
        f"cases/{CASE_IDS[1]}/new",
        f"cases/{CASE_IDS[1]}/new/artifact.bin",
        f"cases/{CASE_IDS[1]}/new/empty",
    ]


def test_verify_detects_missing_case_but_ignores_unprotected_case(tmp_path: Path) -> None:
    root = _campaign(tmp_path)
    inventory_path = tmp_path / "historical.json"
    create_campaign_inventory(root, CASE_IDS, inventory_path)
    missing_case = root / "cases" / CASE_IDS[0]
    for path in sorted(missing_case.rglob("*"), reverse=True):
        if path.is_file():
            path.unlink()
        else:
            path.rmdir()
    missing_case.rmdir()
    (root / "cases" / "UNPROTECTED" / "artifact.txt").mkdir(parents=True)

    verification = verify_campaign_inventory(root, CASE_IDS, inventory_path)

    assert verification["missing"] == [f"cases/{CASE_IDS[0]}"]
    assert verification["extra"] == []


def test_summary_presence_is_part_of_inventory(tmp_path: Path) -> None:
    root = _campaign(tmp_path, summary=False)
    inventory_path = tmp_path / "historical.json"
    inventory = create_campaign_inventory(root, CASE_IDS, inventory_path)
    assert inventory["campaign_summary_csv"] is None

    (root / "campaign_summary.csv").write_text("case_id,status\n", encoding="utf-8")
    verification = verify_campaign_inventory(root, CASE_IDS, inventory_path)
    assert verification["valid"] is False
    assert verification["extra"] == ["campaign_summary.csv"]


def test_resume_verification_can_ignore_only_the_evolving_global_summary(
    tmp_path: Path,
) -> None:
    root = _campaign(tmp_path)
    inventory_path = tmp_path / "historical.json"
    create_campaign_inventory(root, CASE_IDS, inventory_path)
    (root / "campaign_summary.csv").write_text(
        "case_id,status\nNEW_CASE,ok\n", encoding="utf-8"
    )

    strict = verify_campaign_inventory(root, CASE_IDS, inventory_path)
    resume = verify_campaign_inventory(
        root, CASE_IDS, inventory_path, verify_summary=False
    )

    assert strict["valid"] is False
    assert strict["changed"] == ["campaign_summary.csv"]
    assert resume["valid"] is True
    assert resume["missing"] == resume["changed"] == resume["extra"] == []


@pytest.mark.parametrize(
    "case_ids",
    [
        (),
        (CASE_IDS[0], CASE_IDS[0]),
        ("../escape",),
        ("nested/case",),
        ("nested\\case",),
        ("",),
    ],
)
def test_rejects_invalid_exact_case_lists(tmp_path: Path, case_ids: tuple[str, ...]) -> None:
    root = _campaign(tmp_path)
    with pytest.raises(CampaignProtectionError):
        build_campaign_inventory(root, case_ids)


def test_verify_requires_same_exact_case_list(tmp_path: Path) -> None:
    root = _campaign(tmp_path)
    inventory_path = tmp_path / "historical.json"
    create_campaign_inventory(root, CASE_IDS, inventory_path)

    with pytest.raises(CampaignProtectionError, match="exact requested list"):
        verify_campaign_inventory(root, CASE_IDS[:1], inventory_path)


def test_inventory_destination_cannot_modify_cases(tmp_path: Path) -> None:
    root = _campaign(tmp_path)
    destination = root / "cases" / CASE_IDS[0] / "inventory.json"
    with pytest.raises(CampaignProtectionError, match="campaign root"):
        create_campaign_inventory(root, CASE_IDS, destination)
    assert not destination.exists()


def test_inventory_destination_cannot_reach_cases_through_parent_symlink(
    tmp_path: Path,
) -> None:
    root = _campaign(tmp_path)
    alias = tmp_path / "case-alias"
    alias.symlink_to(root / "cases" / CASE_IDS[0], target_is_directory=True)
    destination = alias / "inventory.json"

    with pytest.raises(CampaignProtectionError, match="campaign root"):
        create_campaign_inventory(root, CASE_IDS, destination)
    assert not destination.exists()


def test_inventory_cannot_replace_global_campaign_files(tmp_path: Path) -> None:
    root = _campaign(tmp_path)
    summary = root / "campaign_summary.csv"
    before = summary.read_bytes()

    with pytest.raises(CampaignProtectionError, match="campaign root"):
        create_campaign_inventory(root, CASE_IDS, summary)

    assert summary.read_bytes() == before


def test_rejects_symlinks_in_case_tree(tmp_path: Path) -> None:
    root = _campaign(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("outside\n", encoding="utf-8")
    link = root / "cases" / CASE_IDS[0] / "outside-link"
    link.symlink_to(outside)

    with pytest.raises(CampaignProtectionError, match="symlinks are forbidden"):
        build_campaign_inventory(root, CASE_IDS)


def test_rejects_symlinked_case_directory_and_summary(tmp_path: Path) -> None:
    root = _campaign(tmp_path)
    real_case = root / "cases" / CASE_IDS[0]
    moved_case = tmp_path / "moved-case"
    real_case.rename(moved_case)
    real_case.symlink_to(moved_case, target_is_directory=True)
    with pytest.raises(CampaignProtectionError, match="symlinks are forbidden"):
        build_campaign_inventory(root, CASE_IDS)

    real_case.unlink()
    moved_case.rename(real_case)
    summary = root / "campaign_summary.csv"
    actual_summary = tmp_path / "summary.csv"
    summary.rename(actual_summary)
    summary.symlink_to(actual_summary)
    with pytest.raises(CampaignProtectionError, match="symlinks are forbidden"):
        build_campaign_inventory(root, CASE_IDS)


def test_verify_rejects_dangling_symlinked_case(tmp_path: Path) -> None:
    root = _campaign(tmp_path)
    inventory_path = tmp_path / "historical.json"
    create_campaign_inventory(root, CASE_IDS, inventory_path)
    case = root / "cases" / CASE_IDS[0]
    for path in sorted(case.rglob("*"), reverse=True):
        if path.is_file():
            path.unlink()
        else:
            path.rmdir()
    case.rmdir()
    case.symlink_to(tmp_path / "does-not-exist", target_is_directory=True)

    with pytest.raises(CampaignProtectionError, match="symlinks are forbidden"):
        verify_campaign_inventory(root, CASE_IDS, inventory_path)


def test_rejects_manifest_paths_outside_case_root(tmp_path: Path) -> None:
    root = _campaign(tmp_path)
    inventory_path = tmp_path / "historical.json"
    payload = create_campaign_inventory(root, CASE_IDS, inventory_path)
    payload["cases"][CASE_IDS[0]]["files"][0]["path"] = "../campaign_summary.csv"
    inventory_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(CampaignProtectionError, match="unsafe file path"):
        verify_campaign_inventory(root, CASE_IDS, inventory_path)


def test_changed_inventory_file_is_not_trusted(tmp_path: Path) -> None:
    root = _campaign(tmp_path)
    inventory_path = tmp_path / "historical.json"
    payload = create_campaign_inventory(root, CASE_IDS, inventory_path)
    payload["case_ids"] = [CASE_IDS[0]]
    payload["cases"] = {CASE_IDS[0]: payload["cases"][CASE_IDS[0]]}
    inventory_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(CampaignProtectionError, match="exact requested list"):
        verify_campaign_inventory(root, CASE_IDS, inventory_path)


def test_inventory_decoder_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    root = _campaign(tmp_path)
    inventory_path = tmp_path / "historical.json"
    create_campaign_inventory(root, CASE_IDS, inventory_path)
    text = inventory_path.read_text(encoding="utf-8")
    text = text.replace(
        '"format_version": 1,',
        '"format_version": 1,\n  "format_version": 1,',
        1,
    )
    inventory_path.write_text(text, encoding="utf-8")

    with pytest.raises(CampaignProtectionError, match="duplicate key"):
        verify_campaign_inventory(root, CASE_IDS, inventory_path)


def test_common_research_guard_rejects_official_descendants_and_symlink(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    official = repository / "output/external_campaign_3d_w100"
    official.mkdir(parents=True)
    protected = official / "cases/CA1_A2_G1_R01/research"
    with pytest.raises(CampaignProtectionError, match="official campaign"):
        assert_outside_official_campaign(
            protected, repository_root=repository
        )

    alias = tmp_path / "official-alias"
    alias.symlink_to(official, target_is_directory=True)
    with pytest.raises(CampaignProtectionError, match="official campaign"):
        assert_outside_official_campaign(
            alias / "nested", repository_root=repository
        )
    irregular = repository / "output/external_campaign_irregular_3d_w100"
    with pytest.raises(CampaignProtectionError, match="official campaign"):
        assert_outside_official_campaign(
            irregular / "cases/CA4_A3_G4_R03/research",
            repository_root=repository,
        )
    for protected_campaign in (
        "external_campaign_3d_w100_randomized_v2",
        "external_campaign_3d_w100_randomized_v3_irregular",
        "external_campaign_2d_randomized_v3_irregular",
    ):
        with pytest.raises(CampaignProtectionError, match="official campaign"):
            assert_outside_official_campaign(
                repository / "output" / protected_campaign / "sentinel",
                repository_root=repository,
            )
    safe = repository / "output/packing_research/gate_b/case"
    assert assert_outside_official_campaign(
        safe, repository_root=repository
    ) == safe


@pytest.mark.parametrize(
    "invoke",
    (
        lambda output: gate_b_reference.run_gate_b_case(
            "config", "options", gate_b_reference.GATE_B_CASES[0], output,
            pybullet_python="pybullet", qp_python="sqp"
        ),
        lambda output: gate_c_reference.run_gate_c_case(
            "config", "options", gate_b_reference.GATE_B_CASES[0], "baseline",
            output, pybullet_python="pybullet", qp_python="sqp"
        ),
        lambda output: gate_d_reference.run_gate_d_case(
            "config", "options", gate_d_reference.GATE_D_CASES[0], output,
            pybullet_python="pybullet", qp_python="sqp"
        ),
        lambda output: pybullet_reference.run_reference(
            "config", "options", output
        ),
        lambda output: sqp_reference.run_sqp_case_reference(
            "config", "CA2_A2_G1_R01", "poses.npz", output,
            worker_python="sqp"
        ),
    ),
)
def test_every_isolated_research_runner_rejects_official_output_before_write(
    invoke,
) -> None:
    repository = Path(__file__).resolve().parents[1]
    target = (
        repository
        / "output/external_campaign_3d_w100/cases/CA1_A2_G1_R01/forbidden"
    )
    before = target.exists()
    with pytest.raises(CampaignProtectionError, match="official campaign"):
        invoke(target)
    assert target.exists() is before


@pytest.mark.parametrize(
    "invoke",
    (
        lambda output: neper_cell_shrink_cli.generate_neper_cell_shrink_case(
            None, None, "source.tess", output
        ),
        lambda output: neper_cell_shrink_cli.generate_neper_cell_shrink_case_from_neper(
            None, None, output
        ),
        lambda output: neper_cell_shrink_campaign.run_campaign(
            "config.json", output
        ),
        lambda output: neper_container_generation.generate_neper_container_tessellation(
            (), (1.0, 1.0, 1.0), 1, output
        ),
    ),
)
def test_neper_writers_reject_official_output_before_validation_or_mkdir(
    invoke,
) -> None:
    repository = Path(__file__).resolve().parents[1]
    target = repository / "output/external_campaign_3d_w100/neper-forbidden"
    before = target.exists()
    with pytest.raises(CampaignProtectionError, match="official campaign"):
        invoke(target)
    assert target.exists() is before


def test_direct_workers_reject_official_result_or_report_before_solver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from external_postprocess.packing import optimization_finish_worker

    monkeypatch.setitem(sys.modules, "pybullet", SimpleNamespace())
    pybullet_worker = importlib.import_module(
        "external_postprocess.packing.pybullet_reference_worker"
    )
    repository = Path(__file__).resolve().parents[1]
    official = repository / "output/external_campaign_3d_w100"
    forbidden_result = official / "worker/result.npz"
    forbidden_report = official / "worker/report.json"
    safe_result = tmp_path / "result.npz"

    with pytest.raises(CampaignProtectionError, match="official campaign"):
        optimization_finish_worker.main(
            [
                "--problem", str(tmp_path / "missing-problem.npz"),
                "--result", str(forbidden_result),
                "--report", str(tmp_path / "report.json"),
                "--settings", str(tmp_path / "missing-settings.json"),
            ]
        )
    with pytest.raises(CampaignProtectionError, match="official campaign"):
        pybullet_worker.run(
            tmp_path / "missing-input.npz",
            safe_result,
            forbidden_report,
            {},
        )
    assert not forbidden_result.exists()
    assert not forbidden_report.exists()
