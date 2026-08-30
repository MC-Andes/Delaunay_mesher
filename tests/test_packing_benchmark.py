from __future__ import annotations

import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from external_postprocess import packing_benchmark
from external_postprocess.campaign import derive_subseed
from external_postprocess.placement import PlacementError, PlacementResult, place_shapes


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "examples" / "external_campaign.json"
CASE_ID = "CA1_A2_G1_R01"


def _legacy_test_solve(
    particles, box, seed, settings, *, backend, backend_settings=None
):
    del backend, backend_settings
    result = place_shapes(particles, box, seed, settings=settings)
    report = {
        **result.report,
        "seed_received": seed,
        "initial_scale": 1.0,
        "final_scale": 1.0,
        "initial_contacts": 0,
        "final_contacts": 0,
        "sum_delta": 0.0,
        "sum_delta_squared": 0.0,
        "max_delta": 0.0,
        "wall_violations": 0,
        "accepted_rotations": 0,
        "accepted_moves": len(result.particles),
        "timings": {"seeding": 0.001, "broadphase": 0.002},
    }
    return type(result)(particles=result.particles, report=report)


def _read_report(outdir: Path) -> dict:
    return json.loads(
        (outdir / packing_benchmark.REPORT_FILENAME).read_text(encoding="utf-8")
    )


def _relaxed_scale_evidence() -> dict:
    return {
        "success": True,
        "uniform_scale": 0.999,
        "final_metrics": {
            "contact_count": 0,
            "wall_contact_count": 0,
            "sum_delta_squared": 0.0,
            "maximum_penetration": 0.0,
        },
        "independent_validation": {"valid": True},
        "uniform_scale_audit": {"valid": True},
    }


def test_production_backend_scale_must_be_explicit_and_evidenced() -> None:
    with np.testing.assert_raises_regex(
        packing_benchmark.PackingBenchmarkError, "must declare"
    ):
        packing_benchmark._validated_backend_uniform_scale(
            {"success": True}, "pybullet_sqp_exact"
        )
    with np.testing.assert_raises_regex(
        packing_benchmark.PackingBenchmarkError, "evidence is invalid"
    ):
        packing_benchmark._validated_backend_uniform_scale(
            {
                "success": True,
                "final_uniform_scale": 0.999,
                "uniform_scale_relaxation": {
                    **_relaxed_scale_evidence(),
                    "final_metrics": {
                        **_relaxed_scale_evidence()["final_metrics"],
                        "contact_count": 1,
                    },
                },
            },
            "pybullet_sqp_exact",
        )

    assert packing_benchmark._validated_backend_uniform_scale(
        {
            "success": True,
            "final_uniform_scale": 0.999,
            "uniform_scale_relaxation": _relaxed_scale_evidence(),
        },
        "pybullet_sqp_exact",
    ) == 0.999


def test_production_backend_options_use_its_nested_config_section() -> None:
    configured = SimpleNamespace(
        placement={
            "pybullet_sqp_exact": {
                "workers": {"qp_python": "/isolated/qp"}
            }
        }
    )
    assert packing_benchmark._configured_backend_overrides(
        configured,
        "pybullet_sqp_exact",
        {"uniform_scale_fallback": 0.999},
    ) == {
        "workers": {"qp_python": "/isolated/qp"},
        "uniform_scale_fallback": 0.999,
    }


def test_reconstruct_case_repeats_real_campaign_sampling_and_shape_generation() -> None:
    first = packing_benchmark.reconstruct_case(CONFIG, CASE_ID)
    second = packing_benchmark.reconstruct_case(CONFIG, CASE_ID)

    assert first.case == second.case
    assert first.case.seed == 7259952857075019525
    assert first.sample == second.sample
    assert first.box == (100.0, 200.0)
    assert len(first.particles) == len(first.sample.inclusions) == 28
    for left, right in zip(first.particles, second.particles):
        assert left.particle_id == right.particle_id
        assert np.array_equal(left.vertices, right.vertices)
        assert left.facets == right.facets


def test_success_report_contains_identity_metrics_validation_and_incremental_trace(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        packing_benchmark,
        "_load_solver",
        lambda: _legacy_test_solve,
    )
    outdir = tmp_path / "research" / CASE_ID

    code, returned = packing_benchmark.run_benchmark(
        config_path=CONFIG,
        case_id=CASE_ID,
        backend_name="legacy_growth",
        outdir=outdir,
        max_seconds=10.0,
        max_restarts_override=0,
    )

    report = _read_report(outdir)
    assert code == 0
    assert returned["status"] == report["status"] == "ok"
    assert report["case"]["seed"] == 7259952857075019525
    assert report["case"]["subseeds"]["shape_generation"] == derive_subseed(
        report["case"]["seed"], "shape_generation"
    )
    assert report["case"]["particle_count"] == 28
    assert report["backend"]["parameter_hash"]
    assert report["backend"]["parameters"]["placement_settings"]["max_restarts"] == 0
    assert report["backend"]["seed"] == derive_subseed(
        report["case"]["seed"], "placement"
    )
    assert report["backend_report"]["seed_received"] == report["backend"]["seed"]
    assert report["environment"]["python"]["version"]
    assert report["environment"]["numpy_version"]
    assert report["environment"]["git"]["commit"]
    assert report["timings"]["case_reconstruction"] >= 0.0
    assert report["timings"]["backend_solve"] >= 0.0
    assert report["timings"]["backend.broadphase"] == 0.002
    assert report["metrics"]["final_contacts"] == 0
    assert report["metrics"]["final_pose_sha256"]
    assert report["validation"]["valid"] is True
    assert report["validation"]["sat_and_containment"]["valid"] is True
    assert report["validation"]["roundtrip"]["valid"] is True
    assert (outdir / "validation" / "Input_nodos.txt").is_file()

    events = [
        json.loads(line)["event"]
        for line in (outdir / packing_benchmark.TRACE_FILENAME)
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert events[0] == "benchmark_started"
    assert "phase_finished" in events
    assert events[-1] == "benchmark_finished"


def test_backend_failure_still_finalizes_report_and_trace(
    tmp_path: Path, monkeypatch
) -> None:
    class FailingBackend:
        pass

    def fail(particles, box, seed, settings, *, backend, backend_settings=None):
        raise RuntimeError("deliberate backend failure")

    monkeypatch.setattr(
        packing_benchmark,
        "_load_solver",
        lambda: fail,
    )
    outdir = tmp_path / "failed"

    code, _ = packing_benchmark.run_benchmark(
        config_path=CONFIG,
        case_id=CASE_ID,
        backend_name="broken",
        outdir=outdir,
    )

    report = _read_report(outdir)
    assert code == 1
    assert report["status"] == "failed"
    assert report["finished_at"].endswith("Z")
    assert report["duration_seconds"] >= 0.0
    assert report["error"]["type"] == "RuntimeError"
    assert report["error"]["message"] == "deliberate backend failure"
    assert "RuntimeError: deliberate backend failure" in report["error"]["traceback"]
    assert report["case"]["particle_count"] == 28
    assert report["environment"]["git"]["commit"]
    assert "benchmark_failed" in (
        outdir / packing_benchmark.TRACE_FILENAME
    ).read_text(encoding="utf-8")


def test_backend_failure_preserves_structured_solver_diagnostics(
    tmp_path: Path, monkeypatch
) -> None:
    def fail(particles, box, seed, settings, *, backend, backend_settings=None):
        del particles, box, seed, settings, backend, backend_settings
        raise PlacementError(
            "controlled packing failure",
            {
                "success": False,
                "final_contacts": 3,
                "sum_delta_squared": 1.25,
                "timings": {"fire": 0.5},
                "trace": [{"phase": "fire", "step": 4, "contact_count": 3}],
            },
        )

    monkeypatch.setattr(packing_benchmark, "_load_solver", lambda: fail)
    outdir = tmp_path / "structured-failure"
    code, _ = packing_benchmark.run_benchmark(
        config_path=CONFIG,
        case_id=CASE_ID,
        backend_name="blue_noise_fire",
        outdir=outdir,
    )

    report = _read_report(outdir)
    assert code == 1
    assert report["backend_report"]["final_contacts"] == 3
    assert report["metrics"]["final_contacts"] == 3
    assert report["metrics"]["overlap_squared_sum"] == 1.25
    assert report["metrics"]["solver_trace_record_count"] == 1
    assert report["timings"]["backend.fire"] == 0.5


def test_benchmark_rejects_particle_loss_even_when_remaining_geometry_is_valid(
    tmp_path: Path, monkeypatch
) -> None:
    def lose_one(particles, box, seed, settings, *, backend, backend_settings=None):
        del box, seed, settings, backend, backend_settings
        placed = place_shapes(particles, (100.0, 200.0), 7).particles
        return PlacementResult(
            particles=placed[:-1], report={"success": True, "final_contacts": 0}
        )

    monkeypatch.setattr(packing_benchmark, "_load_solver", lambda: lose_one)
    outdir = tmp_path / "particle-loss"
    code, _ = packing_benchmark.run_benchmark(
        config_path=CONFIG,
        case_id=CASE_ID,
        backend_name="adversarial",
        outdir=outdir,
    )
    report = _read_report(outdir)
    assert code == 1
    assert report["status"] == "failed"
    assert "expected exactly" in report["error"]["message"]


def test_benchmark_rejects_backend_result_that_declares_failure(
    tmp_path: Path, monkeypatch
) -> None:
    def declared_failure(
        particles, box, seed, settings, *, backend, backend_settings=None
    ):
        del backend, backend_settings
        result = place_shapes(particles, box, seed, settings=settings)
        return type(result)(
            particles=result.particles,
            report={**result.report, "success": False, "final_contacts": 0},
        )

    monkeypatch.setattr(
        packing_benchmark, "_load_solver", lambda: declared_failure
    )
    outdir = tmp_path / "declared-failure"
    code, _ = packing_benchmark.run_benchmark(
        config_path=CONFIG,
        case_id=CASE_ID,
        backend_name="adversarial",
        outdir=outdir,
    )
    report = _read_report(outdir)
    assert code == 1
    assert report["status"] == "failed"
    assert "success=true" in report["error"]["message"]


def test_timeout_returns_124_and_writes_final_report(tmp_path: Path, monkeypatch) -> None:
    reconstructed = packing_benchmark.reconstruct_case(CONFIG, CASE_ID)

    class SlowBackend:
        pass

    def slow(particles, box, seed, settings, *, backend, backend_settings=None):
        time.sleep(1.0)
        raise AssertionError("the timeout should interrupt this sleep")

    monkeypatch.setattr(
        packing_benchmark,
        "reconstruct_case",
        lambda config_path, case_id: reconstructed,
    )
    monkeypatch.setattr(
        packing_benchmark,
        "_load_solver",
        lambda: slow,
    )
    outdir = tmp_path / "timeout"

    started = time.perf_counter()
    code, _ = packing_benchmark.run_benchmark(
        config_path=CONFIG,
        case_id=CASE_ID,
        backend_name="slow",
        outdir=outdir,
        max_seconds=0.25,
    )
    elapsed = time.perf_counter() - started

    report = _read_report(outdir)
    assert code == 124
    assert elapsed < 0.75
    assert report["status"] == "timeout"
    assert report["error"]["type"] == "PackingBenchmarkTimeout"
    assert report["case"]["case_id"] == CASE_ID
    assert report["timings"]["backend_solve"] < 0.75


def test_production_source_bundle_changes_when_core_source_changes(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    source = repository / "external_postprocess" / "packing" / "contact.py"
    source.parent.mkdir(parents=True)
    source.write_text("VERSION = 1\n", encoding="utf-8")
    (repository / "requirements.txt").write_text("numpy==2.0.2\n", encoding="utf-8")
    config = repository / "examples" / "production.json"
    config.parent.mkdir()
    config.write_text('{"dimension": 3}\n', encoding="utf-8")

    before = packing_benchmark.production_source_bundle(repository, config)
    source.write_text("VERSION = 2\n", encoding="utf-8")
    after = packing_benchmark.production_source_bundle(repository, config)

    assert before["scope"] == (
        "external_postprocess_python_requirements_and_production_config"
    )
    assert [entry["path"] for entry in before["files"]] == [
        "examples/production.json",
        "external_postprocess/packing/contact.py",
        "requirements.txt",
    ]
    assert before["file_count"] == 3
    assert before["config_sha256"]
    assert before["bundle_sha256"] != after["bundle_sha256"]
    assert before["files"] != after["files"]


def test_production_bundle_is_persisted_before_solve_and_survives_failure(
    tmp_path: Path, monkeypatch
) -> None:
    outdir = tmp_path / "approved-canary"
    observed: dict[str, object] = {}

    monkeypatch.setattr(
        packing_benchmark,
        "_approved_production_outdir",
        lambda **kwargs: outdir.resolve(),
    )

    def fail_after_inspecting_running_report(*args, **kwargs):
        del args, kwargs
        running = _read_report(outdir)
        observed["status"] = running["status"]
        observed["bundle"] = running["production_source_bundle"]
        raise RuntimeError("failure after provenance persistence")

    monkeypatch.setattr(
        packing_benchmark, "_load_solver", lambda: fail_after_inspecting_running_report
    )
    code, report = packing_benchmark.run_benchmark(
        config_path=CONFIG,
        case_id=CASE_ID,
        backend_name="pybullet_sqp_exact",
        outdir=outdir,
        max_seconds=10.0,
    )

    assert code == 1
    assert observed["status"] == "running"
    assert observed["bundle"]
    assert report["production_source_bundle"] == observed["bundle"]
    assert report["production_source_bundle_stable"] is True
    assert report["production_source_bundle_end_sha256"] == report[
        "production_source_bundle"
    ]["bundle_sha256"]


def test_production_export_bundle_is_persisted_before_final_source_hash(
    tmp_path: Path, monkeypatch
) -> None:
    parent = tmp_path / "canaries"
    parent.mkdir()
    outdir = parent / "approved-canary"
    observed: dict[str, object] = {}
    source_bundle = {
        "format_version": 1,
        "bundle_sha256": "a" * 64,
        "files": [],
    }
    bundle_calls = 0

    monkeypatch.setattr(
        packing_benchmark,
        "_approved_production_outdir",
        lambda **kwargs: outdir.resolve(),
    )

    def inspect_on_final_source_hash(*args, **kwargs):
        nonlocal bundle_calls
        del args, kwargs
        bundle_calls += 1
        if bundle_calls == 2:
            running = _read_report(outdir)
            observed["status"] = running["status"]
            observed["validation_export_bundle"] = running[
                "validation_export_bundle"
            ]
        return source_bundle

    monkeypatch.setattr(
        packing_benchmark, "production_source_bundle", inspect_on_final_source_hash
    )

    def solve(particles, box, seed, settings, *, backend, backend_settings=None):
        result = _legacy_test_solve(
            particles,
            box,
            seed,
            settings,
            backend=backend,
            backend_settings=backend_settings,
        )
        return type(result)(
            particles=result.particles,
            report={**result.report, "final_uniform_scale": 1.0},
        )

    def validate(reconstructed, particles, output, *, expected_uniform_scale):
        del reconstructed, particles, expected_uniform_scale
        validation_dir = output / "validation"
        validation_dir.mkdir()
        for index, name in enumerate(
            packing_benchmark.VALIDATION_EXPORT_FILENAMES
        ):
            (validation_dir / name).write_text(
                f"sealed export {index}\n", encoding="utf-8"
            )
        return {
            "valid": True,
            "sat_and_containment": {"aggregate_fraction": 0.25},
            "artifacts": {
                name: name
                for name in packing_benchmark.VALIDATION_EXPORT_FILENAMES
            },
        }

    monkeypatch.setattr(packing_benchmark, "_load_solver", lambda: solve)
    monkeypatch.setattr(packing_benchmark, "_post_validate", validate)

    code, report = packing_benchmark.run_benchmark(
        config_path=CONFIG,
        case_id=CASE_ID,
        backend_name="pybullet_sqp_exact",
        outdir=outdir,
        max_seconds=10.0,
    )

    assert code == 0
    assert bundle_calls == 2
    assert observed["status"] == "running"
    assert observed["validation_export_bundle"] == report[
        "validation_export_bundle"
    ]
    assert report["validation_export_bundle"]["file_count"] == 4
    assert set(report["validation_export_bundle"]["sha256_by_name"]) == set(
        packing_benchmark.VALIDATION_EXPORT_FILENAMES
    )


def test_validation_export_bundle_changes_after_export_mutation(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    validation_root = run_root / "validation"
    validation_root.mkdir(parents=True)
    artifacts = {
        name: name for name in packing_benchmark.VALIDATION_EXPORT_FILENAMES
    }
    for index, name in enumerate(packing_benchmark.VALIDATION_EXPORT_FILENAMES):
        (validation_root / name).write_text(
            f"validated export {index}\n", encoding="utf-8"
        )

    sealed = packing_benchmark.validation_export_bundle(
        run_root, {"artifacts": artifacts}
    )
    (validation_root / packing_benchmark.VALIDATION_EXPORT_FILENAMES[0]).write_text(
        "post-run mutation\n", encoding="utf-8"
    )
    current = packing_benchmark.validation_export_bundle(
        run_root, {"artifacts": artifacts}
    )

    assert sealed["bundle_sha256"] != current["bundle_sha256"]
    assert sealed["sha256_by_name"] != current["sha256_by_name"]


def test_production_run_fails_if_source_bundle_changes_during_execution(
    tmp_path: Path, monkeypatch
) -> None:
    outdir = tmp_path / "approved-canary"
    first = {
        "format_version": 1,
        "bundle_sha256": "a" * 64,
        "files": [],
    }
    second = {**first, "bundle_sha256": "b" * 64}
    bundles = iter((first, second))
    monkeypatch.setattr(
        packing_benchmark,
        "_approved_production_outdir",
        lambda **kwargs: outdir.resolve(),
    )
    monkeypatch.setattr(
        packing_benchmark,
        "production_source_bundle",
        lambda *args, **kwargs: next(bundles),
    )
    monkeypatch.setattr(packing_benchmark, "_load_solver", lambda: _legacy_test_solve)

    code, report = packing_benchmark.run_benchmark(
        config_path=CONFIG,
        case_id=CASE_ID,
        backend_name="pybullet_sqp_exact",
        outdir=outdir,
        max_seconds=10.0,
    )

    assert code == 1
    assert report["status"] == "failed"
    assert report["production_source_bundle_stable"] is False
    assert report["production_source_bundle_end_sha256"] == "b" * 64
    assert "source bundle changed" in report["error"]["message"]


def test_production_outdir_claim_is_atomic_and_preserves_racing_writer(
    tmp_path: Path, monkeypatch
) -> None:
    parent = tmp_path / "canaries"
    parent.mkdir()
    outdir = parent / "approved-run"

    def race(**kwargs):
        del kwargs
        outdir.mkdir()
        (outdir / "winner.txt").write_text("other process\n", encoding="utf-8")
        return outdir

    monkeypatch.setattr(packing_benchmark, "_approved_production_outdir", race)

    with np.testing.assert_raises_regex(
        packing_benchmark.PackingBenchmarkError, "claimed concurrently"
    ):
        packing_benchmark.run_benchmark(
            config_path=CONFIG,
            case_id=CASE_ID,
            backend_name="pybullet_sqp_exact",
            outdir=outdir,
        )

    assert (outdir / "winner.txt").read_text(encoding="utf-8") == "other process\n"
    assert not (outdir / packing_benchmark.REPORT_FILENAME).exists()


def test_unknown_case_and_missing_config_are_audited(tmp_path: Path) -> None:
    for config, case_id, name in (
        (CONFIG, "NOT_A_CASE", "unknown"),
        (tmp_path / "missing.json", CASE_ID, "missing"),
    ):
        outdir = tmp_path / name
        code, _ = packing_benchmark.run_benchmark(
            config_path=config,
            case_id=case_id,
            backend_name="legacy_growth",
            outdir=outdir,
        )
        report = _read_report(outdir)
        assert code == 1
        assert report["status"] == "failed"
        assert report["error"]["message"]
        assert report["finished_at"] is not None
