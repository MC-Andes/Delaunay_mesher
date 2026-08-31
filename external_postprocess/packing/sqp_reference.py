"""Ejecutor exclusivo de puerta A para pulir una pose de referencia congelada.

Este comando no puede iniciar ni reanudar una campaña. Reconstruye la geometría
canónica de ``CA2_A2_G1_R01``, aplica las poses rígidas proporcionadas, ejecuta
el pulidor SQP opcional y persiste un artefacto de investigación validado de
forma independiente.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np

from ..campaign_protection import assert_outside_official_campaign
from ..placement import PlacedParticle
from .base import box_bounds
from .diagnostics import json_safe
from .optimization_finish import SqpFinishSettings
from .pybullet_reference import CASE_ID
from .scale_relaxation import RELAXED_UNIFORM_SCALE
from .sqp_exact_finish import (
    MAX_ALTERNATING_CYCLES,
    RESIDUAL_ROTATION_CONTACT_LIMIT,
    RESIDUAL_ROTATION_SETTINGS,
    finish_sqp_exact,
    residual_rotation_escape as _residual_rotation_escape,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
        json.dump(json_safe(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
    temporary.replace(path)


def _placed_from_matrix_pose(
    source: Any,
    center: np.ndarray,
    orientation: np.ndarray,
    *,
    uniform_scale: float = 1.0,
) -> PlacedParticle:
    position = np.asarray(center, dtype=float)
    rotation = np.asarray(orientation, dtype=float)
    if position.shape != (3,) or rotation.shape != (3, 3):
        raise ValueError("each frozen pose requires one center and one 3x3 orientation")
    if not np.all(np.isfinite(position)) or not np.all(np.isfinite(rotation)):
        raise ValueError("frozen poses must be finite")
    if not np.allclose(rotation.T @ rotation, np.eye(3), rtol=1.0e-10, atol=1.0e-10):
        raise ValueError("frozen pose orientation is not orthogonal")
    if not np.isclose(np.linalg.det(rotation), 1.0, rtol=1.0e-10, atol=1.0e-10):
        raise ValueError("frozen pose orientation is not proper")
    scale = float(uniform_scale)
    if scale not in (1.0, RELAXED_UNIFORM_SCALE):
        raise ValueError("frozen pose declares an unapproved uniform scale")
    dimension = int(np.asarray(source.vertices).shape[1])
    measure_scale = scale**dimension
    local = np.asarray(source.vertices, dtype=float) - np.mean(source.vertices, axis=0)
    vertices = scale * local @ rotation.T + position
    return PlacedParticle(
        particle_id=source.particle_id,
        class_id=source.class_id,
        size_bin=source.size_bin,
        diameter=float(source.diameter) * scale,
        target_measure=float(source.target_measure) * measure_scale,
        elongated=source.elongated,
        target_aspect_ratio=source.target_aspect_ratio,
        center=position,
        orientation=rotation,
        vertices=vertices,
        facets=source.facets,
        aspect_ratio=source.aspect_ratio,
        measure=float(source.measure) * measure_scale,
    )


def load_frozen_case_pose(
    config_path: str | Path, case_id: str, pose_path: str | Path
) -> tuple[Any, tuple[PlacedParticle, ...]]:
    """Reconstruye formas canónicas y aplica un conjunto auditado de poses rígidas."""

    from ..packing_benchmark import reconstruct_case

    requested_case = str(case_id)
    reconstructed = reconstruct_case(config_path, requested_case)
    if reconstructed.config.dimension != 3:
        raise RuntimeError(f"SQP reference requires explicit 3-D case {requested_case}")
    with np.load(pose_path) as payload:
        particle_ids = tuple(str(value) for value in payload["particle_ids"])
        centers = np.asarray(payload["centers"], dtype=float)
        orientations = np.asarray(payload["orientations"], dtype=float)
        uniform_scale = (
            float(np.asarray(payload["uniform_scale"], dtype=float))
            if "uniform_scale" in payload.files
            else 1.0
        )
    if uniform_scale not in (1.0, RELAXED_UNIFORM_SCALE):
        raise ValueError("frozen pose uniform_scale is not approved")
    expected_ids = tuple(str(item.particle_id) for item in reconstructed.particles)
    count = len(expected_ids)
    if particle_ids != expected_ids:
        raise ValueError("frozen-pose particle IDs/order do not match the canonical case")
    if centers.shape != (count, 3) or orientations.shape != (count, 3, 3):
        raise ValueError("frozen-pose arrays do not match the canonical particle count")
    population = tuple(
        _placed_from_matrix_pose(
            source,
            center,
            orientation,
            uniform_scale=uniform_scale,
        )
        for source, center, orientation in zip(
            reconstructed.particles, centers, orientations
        )
    )
    return reconstructed, population


def load_frozen_gate_a_pose(
    config_path: str | Path, pose_path: str | Path
) -> tuple[Any, tuple[PlacedParticle, ...]]:
    """Cargador de poses congeladas de puerta A compatible con versiones anteriores."""

    return load_frozen_case_pose(config_path, CASE_ID, pose_path)


def run_sqp_case_reference(
    config_path: str | Path,
    case_id: str,
    pose_path: str | Path,
    output_directory: str | Path,
    *,
    worker_python: str | Path,
    settings: SqpFinishSettings | None = None,
) -> dict[str, Any]:
    """Ejecuta el pulidor QP aislado en un caso de investigación seleccionado explícitamente."""

    started = perf_counter()
    options = settings or SqpFinishSettings(handoff_contact_count=16)
    output = assert_outside_official_campaign(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    requested_case = str(case_id)
    reconstructed, initial = load_frozen_case_pose(
        config_path, requested_case, pose_path
    )
    lower, upper = box_bounds(reconstructed.box, 3)
    finish = finish_sqp_exact(
        initial,
        lower,
        upper,
        tolerance=reconstructed.settings.tolerance,
        clearance=reconstructed.settings.clearance,
        settings=options,
        worker_python=worker_python,
    )
    final_particles = finish.particles

    from ..packing_benchmark import _post_validate, _validate_particle_preservation

    final_uniform_scale = finish.final_uniform_scale
    preservation = _validate_particle_preservation(
        reconstructed.particles,
        final_particles,
        expected_uniform_scale=final_uniform_scale,
    )
    geometric_success = bool(finish.success and preservation["valid"])
    full_validation = (
        _post_validate(
            reconstructed,
            final_particles,
            output,
            expected_uniform_scale=final_uniform_scale,
        )
        if geometric_success
        else None
    )
    success = bool(geometric_success and full_validation and full_validation["valid"])
    report = {
        "format_version": 1,
        "timestamp": _utc_now(),
        "reference_only": True,
        "production_backend_registered": False,
        "campaign_execution_allowed": False,
        "case_id": requested_case,
        "source_pose": str(Path(pose_path).resolve()),
        "worker_python": str(Path(worker_python).resolve()),
        "success": success,
        "identity_and_shape": preservation,
        "initial_metrics_recomputed": finish.report["initial_metrics_recomputed"],
        "sqp": finish.report["sqp"],
        "exact_handoff": finish.report["exact_handoff"],
        "post_exact_sqp": finish.report["post_exact_sqp"],
        "final_exact": finish.report["final_exact"],
        "continuation_stages": finish.report["continuation_stages"],
        "residual_rotation_escape": finish.report["residual_rotation_escape"],
        "uniform_scale_relaxation": finish.report["uniform_scale_relaxation"],
        "uniform_scale_relaxation_attempts": finish.report[
            "uniform_scale_relaxation_attempts"
        ],
        "final_uniform_scale": final_uniform_scale,
        "full_scale_solver_succeeded": finish.report[
            "full_scale_solver_succeeded"
        ],
        "full_scale_solver_attempted": finish.report[
            "full_scale_solver_attempted"
        ],
        "sqp_worker_executed": finish.report["sqp_worker_executed"],
        "terminal_scale_policy": finish.report["terminal_scale_policy"],
        "full_validation": full_validation,
        "settings": finish.report["settings"],
        "maximum_alternating_cycles": finish.report[
            "maximum_alternating_cycles"
        ],
        "total_seconds": perf_counter() - started,
    }
    _atomic_json(output / "report.json", report)
    with (output / "trace.jsonl").open("w", encoding="utf-8") as handle:
        for row in finish.trace:
            handle.write(json.dumps(json_safe(row), sort_keys=True) + "\n")
    np.savez_compressed(
        output / "final_poses.npz",
        particle_ids=np.asarray([str(item.particle_id) for item in final_particles]),
        centers=np.asarray([item.center for item in final_particles]),
        orientations=np.asarray([item.orientation for item in final_particles]),
        uniform_scale=np.asarray(final_uniform_scale, dtype=float),
    )
    return report


def run_sqp_reference(
    config_path: str | Path,
    pose_path: str | Path,
    output_directory: str | Path,
    *,
    worker_python: str | Path,
    settings: SqpFinishSettings | None = None,
) -> dict[str, Any]:
    """Ejecutor SQP de referencia para puerta A compatible con versiones anteriores."""

    return run_sqp_case_reference(
        config_path,
        CASE_ID,
        pose_path,
        output_directory,
        worker_python=worker_python,
        settings=settings,
    )


def _parser() -> argparse.ArgumentParser:
    repository = Path(__file__).resolve().parents[2]
    source = (
        repository
        / "output"
        / "packing_research"
        / CASE_ID
        / "pybullet_reference_placement_seed_7200"
        / "final_poses.npz"
    )
    parser = argparse.ArgumentParser(description=f"SQP reference for {CASE_ID} only")
    parser.add_argument(
        "--config",
        default=str(repository / "examples" / "external_campaign_3d_w100.json"),
    )
    parser.add_argument("--poses", default=str(source))
    parser.add_argument(
        "--output",
        default=str(repository / "output" / "packing_research" / CASE_ID / "sqp_reference"),
    )
    parser.add_argument(
        "--worker-python",
        default="/home/useche/.venvs/delaunay-sqp/bin/python",
    )
    parser.add_argument("--max-iterations", type=int, default=SqpFinishSettings.max_iterations)
    parser.add_argument(
        "--max-translation-fraction",
        type=float,
        default=SqpFinishSettings.max_translation_fraction,
    )
    parser.add_argument(
        "--max-rotation-radians",
        type=float,
        default=SqpFinishSettings.max_rotation_radians,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    settings = SqpFinishSettings(
        max_iterations=arguments.max_iterations,
        max_translation_fraction=arguments.max_translation_fraction,
        max_rotation_radians=arguments.max_rotation_radians,
        handoff_contact_count=16,
    )
    report = run_sqp_reference(
        arguments.config,
        arguments.poses,
        arguments.output,
        worker_python=arguments.worker_python,
        settings=settings,
    )
    print(json.dumps(json_safe(report), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "finish_sqp_exact",
    "load_frozen_case_pose",
    "load_frozen_gate_a_pose",
    "run_sqp_case_reference",
    "run_sqp_reference",
]
