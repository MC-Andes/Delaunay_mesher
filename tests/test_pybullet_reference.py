from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from external_postprocess.placement import PlacedParticle
from external_postprocess.packing import pybullet_reference
from external_postprocess.packing.pybullet_reference import (
    CASE_ID,
    PyBulletPopulationResult,
    PyBulletReferenceSettings,
    _body_local_vertices,
    _matrix_to_xyzw,
    _placed_from_pose,
    _xyzw_to_matrix,
    simulate_population,
)
from external_postprocess.shape_generation import ConvexParticle, polyhedron_volume


def _tetrahedron() -> ConvexParticle:
    vertices = np.asarray(
        [
            [-1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [1.0, -1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ]
    )
    facets = ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3))
    measure = polyhedron_volume(vertices, facets)
    return ConvexParticle(
        particle_id="P1",
        class_id="CA2",
        size_bin="b1",
        diameter=2.0,
        target_measure=measure,
        elongated=False,
        target_aspect_ratio=None,
        vertices=vertices,
        facets=facets,
        aspect_ratio=1.0,
        measure=measure,
    )


def test_reference_is_pinned_to_only_gate_a_case() -> None:
    assert CASE_ID == "CA2_A2_G1_R01"


def test_quaternion_rotation_round_trip() -> None:
    axis = np.asarray([1.0, -2.0, 3.0])
    axis /= np.linalg.norm(axis)
    angle = 1.7
    cross = np.asarray(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
    )
    rotation = np.eye(3) + np.sin(angle) * cross + (1.0 - np.cos(angle)) * (cross @ cross)
    recovered = _xyzw_to_matrix(_matrix_to_xyzw(rotation))
    assert np.allclose(recovered, rotation, atol=1.0e-14)
    assert np.allclose(recovered.T @ recovered, np.eye(3), atol=1.0e-14)
    assert np.linalg.det(recovered) == pytest.approx(1.0)


def test_pose_reconstruction_preserves_full_scale_rigid_shape() -> None:
    source = _tetrahedron()
    angle = 0.4
    rotation = np.asarray(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    placed = _placed_from_pose(source, [10.0, 11.0, 12.0], _matrix_to_xyzw(rotation))
    original = source.vertices - np.mean(source.vertices, axis=0)
    transformed = placed.vertices - placed.center
    assert placed.particle_id == source.particle_id
    assert placed.measure == pytest.approx(source.measure)
    assert np.allclose(original @ original.T, transformed @ transformed.T, atol=1.0e-13)
    assert np.allclose(placed.center, [10.0, 11.0, 12.0])
    body_local = _body_local_vertices(placed)
    rebuilt = body_local @ placed.orientation.T + placed.center
    assert np.allclose(rebuilt, placed.vertices, atol=1.0e-14)


@pytest.mark.parametrize(
    "values",
    [
        {"max_steps": 0},
        {"check_interval": 0},
        {"wall_time_limit_seconds": 0.0},
        {"linear_damping": 1.1},
        {"speed_tolerance": -1.0},
    ],
)
def test_reference_settings_reject_invalid_budgets(values: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        PyBulletReferenceSettings(**values)


def _placed_tetrahedron() -> PlacedParticle:
    source = _tetrahedron()
    center = np.asarray([5.0, 5.0, 5.0])
    # El centroide de vértices se desplaza deliberadamente del origen declarado
    # del cuerpo rígido. La API genérica debe conservar este marco local existente.
    vertices = source.vertices + center + np.asarray([0.25, 0.0, 0.0])
    return PlacedParticle(
        particle_id=source.particle_id,
        class_id=source.class_id,
        size_bin=source.size_bin,
        diameter=source.diameter,
        target_measure=source.target_measure,
        elongated=source.elongated,
        target_aspect_ratio=source.target_aspect_ratio,
        center=center,
        orientation=np.eye(3),
        vertices=vertices,
        facets=source.facets,
        aspect_ratio=source.aspect_ratio,
        measure=source.measure,
    )


def _mock_successful_worker(
    command: list[str], **_: object
) -> subprocess.CompletedProcess[str]:
    def argument_path(option: str) -> Path:
        return Path(command[command.index(option) + 1])

    with np.load(argument_path("--input")) as payload:
        centers = np.asarray(payload["centers"], dtype=float)
        quaternions = np.asarray(payload["quaternions"], dtype=float)
    np.savez_compressed(
        argument_path("--result"),
        centers=centers,
        quaternions=quaternions,
        checkpoint_steps=np.asarray([1], dtype=np.int64),
        checkpoint_centers=centers[None, ...],
        checkpoint_quaternions=quaternions[None, ...],
    )
    worker_report = {
        "format_version": 1,
        "reason": "bullet_clear_and_stationary",
        "steps_used": 1,
        "environment": {
            "worker_python": "3.11.0",
            "worker_executable": command[0],
            "pybullet_distribution": "test-double",
            "pybullet_api_version": 1,
            "connection_mode": "DIRECT",
        },
        "final_speed": {
            "maximum_linear_speed": 0.0,
            "maximum_angular_speed": 0.0,
        },
        "final_contact_metrics": {
            "manifold_point_count": 0,
            "body_pair_count": 0,
            "maximum_reported_penetration": 0.0,
        },
        "elapsed_seconds": 0.01,
        "trace": [
            {
                "step": 1,
                "worker_elapsed_seconds": 0.01,
                "maximum_linear_speed": 0.0,
                "maximum_angular_speed": 0.0,
                "manifold_point_count": 0,
                "body_pair_count": 0,
                "maximum_reported_penetration": 0.0,
            }
        ],
    }
    argument_path("--report").write_text(json.dumps(worker_report), encoding="utf-8")
    return subprocess.CompletedProcess(command, 0, "", "")


def test_simulate_population_is_in_memory_and_preserves_existing_body_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker_python = tmp_path / "isolated-python"
    worker_python.write_text("test double", encoding="utf-8")
    monkeypatch.setattr(pybullet_reference.subprocess, "run", _mock_successful_worker)
    source = _placed_tetrahedron()

    result = simulate_population(
        (source,),
        (np.zeros(3), np.full(3, 10.0)),
        PyBulletReferenceSettings(max_steps=1, check_interval=1),
        tolerance=1.0e-10,
        worker_python=worker_python,
    )

    assert isinstance(result, PyBulletPopulationResult)
    assert len(result.particles) == 1
    assert np.array_equal(result.particles[0].center, source.center)
    assert np.allclose(result.particles[0].vertices, source.vertices, atol=1.0e-14)
    assert result.report["success"] is True
    assert result.report["identity_and_shape"]["valid"] is True
    assert result.report["final_metrics"] == {
        "contact_count": 0,
        "particle_contact_count": 0,
        "wall_contact_count": 0,
        "sum_delta_squared": 0.0,
        "maximum_penetration": 0.0,
    }
    assert len(result.trace) == 1
    assert result.trace[0]["step"] == 1
    assert result.trace[0]["containment"] is True
    assert sorted(path.name for path in tmp_path.iterdir()) == ["isolated-python"]


@pytest.mark.parametrize(
    "population,bounds,error",
    [
        ((), (np.zeros(3), np.ones(3)), "cannot be empty"),
        ((_placed_tetrahedron(),), (np.zeros(2), np.ones(2)), "3-D vectors"),
        (
            (_placed_tetrahedron(),),
            (np.ones(3), np.zeros(3)),
            "increasing 3-D vectors",
        ),
    ],
)
def test_simulate_population_validates_population_and_bounds_before_worker(
    tmp_path: Path,
    population: tuple[PlacedParticle, ...],
    bounds: tuple[np.ndarray, np.ndarray],
    error: str,
) -> None:
    worker_python = tmp_path / "isolated-python"
    worker_python.write_text("test double", encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        simulate_population(
            population,
            bounds,
            tolerance=1.0e-10,
            worker_python=worker_python,
        )
