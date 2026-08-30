"""Proceso Python 3.11/PyBullet puro para la referencia aislada de puerta A.

Este archivo no importa deliberadamente ningún módulo del proyecto. El
controlador Python 3.12 solo intercambia poses NPZ numéricas con este proceso,
lo que mantiene el entorno PyBullet opcional separado del entorno de campaña.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pybullet

if __package__:
    from .worker_path_guard import assert_outside_official_campaign
else:  # pragma: no cover - el intérprete aislado ejecuta este archivo
    from worker_path_guard import assert_outside_official_campaign


def _walls(lower: np.ndarray, upper: np.ndarray) -> tuple[int, ...]:
    lengths = upper - lower
    midpoint = 0.5 * (lower + upper)
    thickness = float(np.max(lengths))
    result: list[int] = []
    for axis in range(3):
        half = 0.5 * lengths + thickness
        half[axis] = 0.5 * thickness
        shape = pybullet.createCollisionShape(
            pybullet.GEOM_BOX, halfExtents=half.tolist()
        )
        for side in (-1, 1):
            center = np.array(midpoint, copy=True)
            center[axis] = (
                lower[axis] - 0.5 * thickness
                if side < 0
                else upper[axis] + 0.5 * thickness
            )
            result.append(
                pybullet.createMultiBody(
                    baseMass=0.0,
                    baseCollisionShapeIndex=shape,
                    basePosition=center.tolist(),
                )
            )
    return tuple(result)


def _bodies(data: np.lib.npyio.NpzFile, settings: dict[str, object]) -> tuple[int, ...]:
    vertices = np.asarray(data["vertices"], dtype=float)
    offsets = np.asarray(data["vertex_offsets"], dtype=int)
    centers = np.asarray(data["centers"], dtype=float)
    quaternions = np.asarray(data["quaternions"], dtype=float)
    measures = np.asarray(data["measures"], dtype=float)
    median_measure = float(np.median(measures))
    result: list[int] = []
    for index, (center, quaternion, measure) in enumerate(
        zip(centers, quaternions, measures)
    ):
        local = vertices[offsets[index] : offsets[index + 1]]
        shape = pybullet.createCollisionShape(
            pybullet.GEOM_MESH,
            vertices=local.tolist(),
        )
        body = pybullet.createMultiBody(
            baseMass=max(float(measure) / median_measure, 1.0e-6),
            baseCollisionShapeIndex=shape,
            basePosition=center.tolist(),
            baseOrientation=quaternion.tolist(),
        )
        pybullet.changeDynamics(
            body,
            -1,
            lateralFriction=float(settings["lateral_friction"]),
            restitution=float(settings["restitution"]),
            linearDamping=float(settings["linear_damping"]),
            angularDamping=float(settings["angular_damping"]),
            activationState=pybullet.ACTIVATION_STATE_DISABLE_SLEEPING,
        )
        result.append(body)
    return tuple(result)


def _poses(body_ids: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    values = [pybullet.getBasePositionAndOrientation(body) for body in body_ids]
    return (
        np.asarray([item[0] for item in values], dtype=float),
        np.asarray([item[1] for item in values], dtype=float),
    )


def _speeds(body_ids: tuple[int, ...]) -> dict[str, float]:
    values = [pybullet.getBaseVelocity(body) for body in body_ids]
    return {
        "maximum_linear_speed": max(
            (float(np.linalg.norm(item[0])) for item in values), default=0.0
        ),
        "maximum_angular_speed": max(
            (float(np.linalg.norm(item[1])) for item in values), default=0.0
        ),
    }


def _contacts(
    body_ids: tuple[int, ...], wall_ids: tuple[int, ...]
) -> dict[str, float | int]:
    particles = set(body_ids)
    walls = set(wall_ids)
    point_count = 0
    pairs: set[tuple[int, int]] = set()
    minimum_distance = 0.0
    for contact in pybullet.getContactPoints():
        first, second = int(contact[1]), int(contact[2])
        if first not in particles and second not in particles:
            continue
        distance = float(contact[8])
        if distance > 0.0:
            continue
        point_count += 1
        minimum_distance = min(minimum_distance, distance)
        if first in walls or second in walls:
            particle = second if first in walls else first
            wall = first if first in walls else second
            pairs.add((particle, wall))
        else:
            pairs.add(tuple(sorted((first, second))))
    return {
        "manifold_point_count": point_count,
        "body_pair_count": len(pairs),
        "maximum_reported_penetration": -minimum_distance,
    }


def run(
    input_path: Path,
    result_path: Path,
    report_path: Path,
    settings: dict[str, object],
) -> None:
    result_path = assert_outside_official_campaign(result_path)
    report_path = assert_outside_official_campaign(report_path)
    data = np.load(input_path)
    lower = np.asarray(data["lower"], dtype=float)
    upper = np.asarray(data["upper"], dtype=float)
    client = pybullet.connect(pybullet.DIRECT)
    if client < 0:
        raise RuntimeError("PyBullet DIRECT connection failed")
    started = perf_counter()
    checkpoint_steps: list[int] = []
    checkpoint_centers: list[np.ndarray] = []
    checkpoint_quaternions: list[np.ndarray] = []
    trace: list[dict[str, object]] = []
    reason = "step_budget_exhausted"
    stable = 0
    steps_used = 0
    try:
        pybullet.resetSimulation()
        pybullet.setGravity(0.0, 0.0, 0.0)
        pybullet.setTimeStep(float(settings["time_step"]))
        pybullet.setPhysicsEngineParameter(
            fixedTimeStep=float(settings["time_step"]),
            numSolverIterations=int(settings["solver_iterations"]),
            numSubSteps=0,
            deterministicOverlappingPairs=1,
            enableConeFriction=0,
        )
        wall_ids = _walls(lower, upper)
        body_ids = _bodies(data, settings)
        max_steps = int(settings["max_steps"])
        interval = int(settings["check_interval"])
        for step in range(1, max_steps + 1):
            pybullet.stepSimulation()
            steps_used = step
            elapsed = perf_counter() - started
            if step == 1 or step % interval == 0 or step == max_steps:
                centers, quaternions = _poses(body_ids)
                speed = _speeds(body_ids)
                contact = _contacts(body_ids, wall_ids)
                checkpoint_steps.append(step)
                checkpoint_centers.append(centers)
                checkpoint_quaternions.append(quaternions)
                trace.append(
                    {
                        "step": step,
                        "worker_elapsed_seconds": elapsed,
                        **speed,
                        **contact,
                    }
                )
                if (
                    int(contact["body_pair_count"]) == 0
                    and speed["maximum_linear_speed"]
                    <= float(settings["speed_tolerance"])
                    and speed["maximum_angular_speed"]
                    <= float(settings["angular_speed_tolerance"])
                ):
                    stable += 1
                else:
                    stable = 0
                if stable >= int(settings["stable_checks"]):
                    reason = "bullet_clear_and_stationary"
                    break
            if elapsed >= float(settings["wall_time_limit_seconds"]):
                reason = "wall_time_budget_exhausted"
                break
        centers, quaternions = _poses(body_ids)
        final_speed = _speeds(body_ids)
        final_contacts = _contacts(body_ids, wall_ids)
    finally:
        pybullet.disconnect(client)

    np.savez_compressed(
        result_path,
        centers=centers,
        quaternions=quaternions,
        checkpoint_steps=np.asarray(checkpoint_steps, dtype=np.int64),
        checkpoint_centers=np.asarray(checkpoint_centers, dtype=float),
        checkpoint_quaternions=np.asarray(checkpoint_quaternions, dtype=float),
    )
    report = {
        "format_version": 1,
        "reason": reason,
        "steps_used": steps_used,
        "environment": {
            "worker_python": platform.python_version(),
            "worker_executable": __import__("sys").executable,
            "pybullet_distribution": importlib.metadata.version("pybullet"),
            "pybullet_api_version": pybullet.getAPIVersion(),
            "connection_mode": "DIRECT",
        },
        "final_speed": final_speed,
        "final_contact_metrics": final_contacts,
        "elapsed_seconds": perf_counter() - started,
        "trace": trace,
    }
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--settings", required=True)
    arguments = parser.parse_args()
    settings = json.loads(arguments.settings)
    if not isinstance(settings, dict):
        raise ValueError("--settings must decode to an object")
    run(arguments.input, arguments.result, arguments.report, settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
