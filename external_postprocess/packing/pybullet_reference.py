"""Relajación PyBullet aislada de referencia para el caso CA2_A2_G1_R01 de puerta A.

Este módulo deliberadamente *no* se registra como motor de empaquetamiento de
producción. Importa PyBullet de forma diferida, lo ejecuta en modo ``DIRECT``,
conserva cada partícula a escala completa y evalúa el resultado con la
implementación SAT convexa independiente. El punto de entrada de línea de
comandos se limita intencionalmente a un caso para impedir que inicie o reanude
por accidente la campaña de 72 casos.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np

from ..campaign_protection import assert_outside_official_campaign
from ..placement import PlacedParticle, contains_shape
from .base import BlueNoiseFireSettings, box_bounds
from .blue_noise import precondition_centers
from .blue_noise_fire import initialize_polyhedra
from .contact import ContactEvaluation, evaluate_contacts


CASE_ID = "CA2_A2_G1_R01"
_EPS = 64.0 * np.finfo(float).eps


@dataclass(frozen=True)
class PyBulletReferenceSettings:
    """Presupuesto numérico de la simulación externa opcional de referencia."""

    max_steps: int = 7_200
    time_step: float = 1.0 / 240.0
    solver_iterations: int = 80
    check_interval: int = 240
    stable_checks: int = 3
    wall_time_limit_seconds: float = 540.0
    linear_damping: float = 0.85
    angular_damping: float = 0.85
    lateral_friction: float = 0.15
    restitution: float = 0.0
    speed_tolerance: float = 1.0e-3
    angular_speed_tolerance: float = 1.0e-3

    def __post_init__(self) -> None:
        integer_fields = ("max_steps", "solver_iterations", "check_interval", "stable_checks")
        for name in integer_fields:
            value = getattr(self, name)
            minimum = 1
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        finite_fields = (
            "time_step",
            "wall_time_limit_seconds",
            "linear_damping",
            "angular_damping",
            "lateral_friction",
            "restitution",
            "speed_tolerance",
            "angular_speed_tolerance",
        )
        for name in finite_fields:
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.time_step <= 0.0 or self.wall_time_limit_seconds <= 0.0:
            raise ValueError("time_step and wall_time_limit_seconds must be positive")
        if not 0.0 <= self.linear_damping <= 1.0 or not 0.0 <= self.angular_damping <= 1.0:
            raise ValueError("damping must be in [0, 1]")
        if self.lateral_friction < 0.0 or self.restitution < 0.0:
            raise ValueError("friction and restitution cannot be negative")
        if self.speed_tolerance < 0.0 or self.angular_speed_tolerance < 0.0:
            raise ValueError("speed tolerances cannot be negative")


@dataclass(frozen=True)
class PyBulletPopulationResult:
    """Resultado en memoria de una relajación poblacional PyBullet aislada.

    La API poblacional reutilizable devuelve datos deliberadamente en lugar de
    escribir artefactos de campaña o de poses. Los archivos de protocolo del
    proceso residen en un directorio temporal y desaparecen antes de devolver
    este valor.
    """

    particles: tuple[PlacedParticle, ...]
    report: dict[str, Any]
    trace: tuple[dict[str, Any], ...]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
        json.dump(_jsonable(value), handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
    temporary.replace(path)


def _matrix_to_xyzw(matrix: np.ndarray) -> tuple[float, float, float, float]:
    """Convierte una matriz de rotación 3D propia al cuaternión xyzw de PyBullet."""

    rotation = np.asarray(matrix, dtype=float)
    if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
        raise ValueError("orientation must be a finite 3x3 matrix")
    # Formulación estable por ramas; el resultado solo se normaliza a w >= 0
    # para que las poses persistidas sean deterministas (q y -q son una rotación).
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = 2.0 * math.sqrt(max(trace + 1.0, 0.0))
        w = 0.25 * scale
        x = (rotation[2, 1] - rotation[1, 2]) / scale
        y = (rotation[0, 2] - rotation[2, 0]) / scale
        z = (rotation[1, 0] - rotation[0, 1]) / scale
    else:
        index = int(np.argmax(np.diag(rotation)))
        if index == 0:
            scale = 2.0 * math.sqrt(max(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2], 0.0))
            x = 0.25 * scale
            y = (rotation[0, 1] + rotation[1, 0]) / scale
            z = (rotation[0, 2] + rotation[2, 0]) / scale
            w = (rotation[2, 1] - rotation[1, 2]) / scale
        elif index == 1:
            scale = 2.0 * math.sqrt(max(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2], 0.0))
            x = (rotation[0, 1] + rotation[1, 0]) / scale
            y = 0.25 * scale
            z = (rotation[1, 2] + rotation[2, 1]) / scale
            w = (rotation[0, 2] - rotation[2, 0]) / scale
        else:
            scale = 2.0 * math.sqrt(max(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1], 0.0))
            x = (rotation[0, 2] + rotation[2, 0]) / scale
            y = (rotation[1, 2] + rotation[2, 1]) / scale
            z = 0.25 * scale
            w = (rotation[1, 0] - rotation[0, 1]) / scale
    quaternion = np.asarray([x, y, z, w], dtype=float)
    norm = float(np.linalg.norm(quaternion))
    if norm <= _EPS:
        raise ValueError("could not convert rotation to a quaternion")
    quaternion /= norm
    if quaternion[3] < 0.0:
        quaternion = -quaternion
    return tuple(float(value) for value in quaternion)


def _xyzw_to_matrix(quaternion: Sequence[float]) -> np.ndarray:
    """Convierte un cuaternión xyzw de PyBullet en matriz para vectores fila."""

    values = np.asarray(quaternion, dtype=float)
    if values.shape != (4,) or not np.all(np.isfinite(values)):
        raise ValueError("quaternion must contain four finite values")
    norm = float(np.linalg.norm(values))
    if norm <= _EPS:
        raise ValueError("quaternion cannot be zero")
    x, y, z, w = values / norm
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _placed_from_pose(source: Any, position: Sequence[float], quaternion: Sequence[float]) -> PlacedParticle:
    """Reconstruye un cuerpo rígido a escala completa desde una pose base de PyBullet."""

    center = np.asarray(position, dtype=float)
    rotation = _xyzw_to_matrix(quaternion)
    local = np.asarray(source.vertices, dtype=float) - np.mean(source.vertices, axis=0)
    vertices = local @ rotation.T + center
    return PlacedParticle(
        particle_id=source.particle_id,
        class_id=source.class_id,
        size_bin=source.size_bin,
        diameter=source.diameter,
        target_measure=source.target_measure,
        elongated=source.elongated,
        target_aspect_ratio=source.target_aspect_ratio,
        center=center,
        orientation=rotation,
        vertices=vertices,
        facets=source.facets,
        aspect_ratio=source.aspect_ratio,
        measure=source.measure,
    )


def _placed_particle_from_pose(
    source: PlacedParticle,
    position: Sequence[float],
    quaternion: Sequence[float],
) -> PlacedParticle:
    """Mueve un cuerpo rígido ya colocado hasta una pose base de PyBullet.

    A diferencia de :func:`_placed_from_pose`, este auxiliar conserva el marco
    local existente del cuerpo. La distinción importa en una API poblacional
    reutilizable: ``PlacedParticle.center`` no tiene que coincidir con el
    centroide aritmético de sus vértices.
    """

    center = np.asarray(position, dtype=float)
    rotation = _xyzw_to_matrix(quaternion)
    vertices = _body_local_vertices(source) @ rotation.T + center
    return PlacedParticle(
        particle_id=source.particle_id,
        class_id=source.class_id,
        size_bin=source.size_bin,
        diameter=source.diameter,
        target_measure=source.target_measure,
        elongated=source.elongated,
        target_aspect_ratio=source.target_aspect_ratio,
        center=center,
        orientation=rotation,
        vertices=vertices,
        facets=source.facets,
        aspect_ratio=source.aspect_ratio,
        measure=source.measure,
    )


def _body_local_vertices(particle: PlacedParticle) -> np.ndarray:
    """Obtiene vértices en el marco corporal de Bullet sin aplicar dos veces la rotación."""

    orientation = np.asarray(particle.orientation, dtype=float)
    if orientation.shape != (3, 3):
        raise ValueError("the PyBullet reference accepts only 3-D particles")
    # Con la convención de vectores fila: mundo = local_cuerpo @ R.T + centro.
    return (particle.vertices - particle.center) @ orientation


def _metrics(evaluation: ContactEvaluation) -> dict[str, Any]:
    return {
        "contact_count": evaluation.contact_count,
        "particle_contact_count": len(evaluation.particle_contacts),
        "wall_contact_count": evaluation.wall_contact_count,
        "sum_delta_squared": 2.0 * evaluation.energy,
        "maximum_penetration": evaluation.maximum_penetration,
    }


def _validated_worker_result(
    result_path: Path,
    report_path: Path,
    particle_count: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Carga y valida estructuralmente la respuesta del proceso aislado."""

    if not result_path.is_file() or not report_path.is_file():
        raise RuntimeError("isolated PyBullet worker did not produce both required results")
    decoded = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(decoded, Mapping):
        raise ValueError("PyBullet worker report must be a JSON object")
    with np.load(result_path) as payload:
        required = (
            "centers",
            "quaternions",
            "checkpoint_steps",
            "checkpoint_centers",
            "checkpoint_quaternions",
        )
        if any(name not in payload for name in required):
            raise ValueError("PyBullet worker result is incomplete")
        result = {name: np.asarray(payload[name]) for name in required}

    centers = np.asarray(result["centers"], dtype=float)
    quaternions = np.asarray(result["quaternions"], dtype=float)
    checkpoint_steps = np.asarray(result["checkpoint_steps"], dtype=np.int64)
    checkpoint_centers = np.asarray(result["checkpoint_centers"], dtype=float)
    checkpoint_quaternions = np.asarray(
        result["checkpoint_quaternions"], dtype=float
    )
    checkpoint_count = len(checkpoint_steps)
    if centers.shape != (particle_count, 3) or quaternions.shape != (
        particle_count,
        4,
    ):
        raise ValueError("PyBullet final pose has the wrong particle count or dimension")
    if checkpoint_centers.shape != (checkpoint_count, particle_count, 3):
        raise ValueError("PyBullet checkpoint centers have an invalid shape")
    if checkpoint_quaternions.shape != (checkpoint_count, particle_count, 4):
        raise ValueError("PyBullet checkpoint quaternions have an invalid shape")
    if (
        checkpoint_count < 1
        or np.any(checkpoint_steps < 1)
        or np.any(np.diff(checkpoint_steps) <= 0)
    ):
        raise ValueError("PyBullet checkpoint steps must be non-empty and increasing")
    numeric = (centers, quaternions, checkpoint_centers, checkpoint_quaternions)
    if not all(np.all(np.isfinite(array)) for array in numeric):
        raise ValueError("PyBullet worker returned non-finite poses")
    if not np.allclose(
        np.linalg.norm(quaternions, axis=1), 1.0, rtol=0.0, atol=1.0e-8
    ) or not np.allclose(
        np.linalg.norm(checkpoint_quaternions, axis=2),
        1.0,
        rtol=0.0,
        atol=1.0e-8,
    ):
        raise ValueError("PyBullet worker returned non-unit quaternions")

    worker_trace = decoded.get("trace")
    if not isinstance(worker_trace, list) or len(worker_trace) != checkpoint_count:
        raise ValueError("PyBullet worker trace and checkpoint arrays are misaligned")
    for expected_step, row in zip(checkpoint_steps, worker_trace):
        if not isinstance(row, Mapping) or int(row.get("step", -1)) != int(
            expected_step
        ):
            raise ValueError("PyBullet worker trace contains an invalid checkpoint step")
    if int(decoded.get("format_version", -1)) != 1:
        raise ValueError("unsupported PyBullet worker report format")
    environment = decoded.get("environment")
    if not isinstance(environment, Mapping) or environment.get("connection_mode") != "DIRECT":
        raise ValueError("PyBullet worker did not attest a DIRECT connection")
    for field in ("final_speed", "final_contact_metrics"):
        if not isinstance(decoded.get(field), Mapping):
            raise ValueError(f"PyBullet worker report has an invalid {field}")

    return dict(decoded), {
        "centers": centers,
        "quaternions": quaternions,
        "checkpoint_steps": checkpoint_steps,
        "checkpoint_centers": checkpoint_centers,
        "checkpoint_quaternions": checkpoint_quaternions,
    }


def _contains_bounds(
    particle: PlacedParticle,
    lower: np.ndarray,
    upper: np.ndarray,
    tolerance: float,
) -> bool:
    vertices = np.asarray(particle.vertices, dtype=float)
    return bool(
        np.all(vertices >= lower - tolerance)
        and np.all(vertices <= upper + tolerance)
    )


def _simulate_population_in_workspace(
    population: Sequence[PlacedParticle],
    lower: Sequence[float],
    upper: Sequence[float],
    settings: PyBulletReferenceSettings,
    *,
    tolerance: float,
    clearance: float,
    worker_python: str | Path | None,
    workspace: Path,
) -> PyBulletPopulationResult:
    """Protocolo de proceso común para los ejecutores en memoria e histórico."""

    initial = tuple(population)
    if not initial:
        raise ValueError("PyBullet population cannot be empty")
    if any(not isinstance(item, PlacedParticle) or item.dimension != 3 for item in initial):
        raise ValueError("PyBullet population must contain only 3-D PlacedParticle values")
    lower_array = np.asarray(lower, dtype=float)
    upper_array = np.asarray(upper, dtype=float)
    if (
        lower_array.shape != (3,)
        or upper_array.shape != (3,)
        or not np.all(np.isfinite(lower_array))
        or not np.all(np.isfinite(upper_array))
        or np.any(upper_array <= lower_array)
    ):
        raise ValueError("PyBullet bounds must be finite increasing 3-D vectors")
    contact_tolerance = float(tolerance)
    contact_clearance = float(clearance)
    if (
        not math.isfinite(contact_tolerance)
        or not math.isfinite(contact_clearance)
        or contact_tolerance < 0.0
        or contact_clearance < 0.0
    ):
        raise ValueError("tolerance and clearance must be finite and nonnegative")

    worker_executable = Path(
        worker_python
        or os.environ.get(
            "PYBULLET_REFERENCE_PYTHON",
            "/home/useche/.venvs/delaunay-pybullet/bin/python",
        )
    )
    if not worker_executable.is_file():
        raise RuntimeError(f"isolated PyBullet interpreter not found: {worker_executable}")

    workspace.mkdir(parents=True, exist_ok=True)
    worker_script = Path(__file__).with_name("pybullet_reference_worker.py")
    input_path = workspace / "worker_input.npz"
    result_path = workspace / "worker_result.npz"
    worker_report_path = workspace / "worker_report.json"
    offsets = [0]
    body_vertices: list[np.ndarray] = []
    for particle in initial:
        vertices = _body_local_vertices(particle)
        body_vertices.append(vertices)
        offsets.append(offsets[-1] + len(vertices))
        rebuilt = vertices @ np.asarray(particle.orientation).T + particle.center
        if not np.allclose(rebuilt, particle.vertices, rtol=0.0, atol=2.0e-12):
            raise RuntimeError("body-frame conversion changed initial geometry")
    np.savez_compressed(
        input_path,
        vertices=np.vstack(body_vertices),
        vertex_offsets=np.asarray(offsets, dtype=np.int64),
        centers=np.asarray([item.center for item in initial]),
        quaternions=np.asarray(
            [_matrix_to_xyzw(np.asarray(item.orientation)) for item in initial]
        ),
        measures=np.asarray([item.measure for item in initial]),
        lower=lower_array,
        upper=upper_array,
    )

    initial_evaluation = evaluate_contacts(
        initial,
        lower_array,
        upper_array,
        tolerance=contact_tolerance,
        clearance=contact_clearance,
    )
    simulation_started = perf_counter()
    completed = subprocess.run(
        [
            str(worker_executable),
            str(worker_script),
            "--input",
            str(input_path),
            "--result",
            str(result_path),
            "--report",
            str(worker_report_path),
            "--settings",
            json.dumps(asdict(settings), sort_keys=True),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=settings.wall_time_limit_seconds + 60.0,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "isolated PyBullet worker failed: "
            + (completed.stderr.strip() or completed.stdout.strip())[-4000:]
        )
    worker_report, worker_result = _validated_worker_result(
        result_path, worker_report_path, len(initial)
    )
    final = tuple(
        _placed_particle_from_pose(source, position, quaternion)
        for source, position, quaternion in zip(
            initial, worker_result["centers"], worker_result["quaternions"]
        )
    )
    worker_trace = worker_report["trace"]
    trace: list[dict[str, Any]] = []
    for ordinal, step in enumerate(worker_result["checkpoint_steps"]):
        checkpoint = tuple(
            _placed_particle_from_pose(source, position, quaternion)
            for source, position, quaternion in zip(
                initial,
                worker_result["checkpoint_centers"][ordinal],
                worker_result["checkpoint_quaternions"][ordinal],
            )
        )
        evaluation = evaluate_contacts(
            checkpoint,
            lower_array,
            upper_array,
            tolerance=contact_tolerance,
            clearance=contact_clearance,
        )
        trace.append(
            {
                "timestamp": _utc_now(),
                "step": int(step),
                **_metrics(evaluation),
                **dict(worker_trace[ordinal]),
                "containment": all(
                    _contains_bounds(
                        item, lower_array, upper_array, contact_tolerance
                    )
                    for item in checkpoint
                ),
            }
        )

    final_evaluation = evaluate_contacts(
        final,
        lower_array,
        upper_array,
        tolerance=contact_tolerance,
        clearance=contact_clearance,
    )
    final_containment = all(
        _contains_bounds(item, lower_array, upper_array, contact_tolerance)
        for item in final
    )
    from ..packing_benchmark import _validate_particle_preservation

    preservation = _validate_particle_preservation(initial, final)
    simulation_seconds = perf_counter() - simulation_started
    report = {
        "format_version": 1,
        "reference_only": True,
        "production_backend_registered": False,
        "success": bool(
            final_evaluation.contact_count == 0
            and final_containment
            and preservation["valid"]
        ),
        "reason": str(worker_report["reason"]),
        "environment": {
            "controller_python": platform.python_version(),
            "controller_executable": sys.executable,
            **dict(worker_report["environment"]),
        },
        "settings": asdict(settings),
        "particle_count": len(final),
        "identity_and_shape": preservation,
        "containment": final_containment,
        "initial_metrics": _metrics(initial_evaluation),
        "final_metrics": _metrics(final_evaluation),
        "pybullet_final_metrics": dict(worker_report["final_contact_metrics"]),
        "final_speed": dict(worker_report["final_speed"]),
        "steps_used": int(worker_report["steps_used"]),
        "timings": {"simulation_and_validation_seconds": simulation_seconds},
        "trace": trace,
    }
    return PyBulletPopulationResult(final, report, tuple(trace))


def simulate_population(
    population: Sequence[PlacedParticle],
    bounds: tuple[Sequence[float], Sequence[float]],
    settings: PyBulletReferenceSettings | None = None,
    *,
    tolerance: float,
    clearance: float = 0.0,
    worker_python: str | Path | None = None,
) -> PyBulletPopulationResult:
    """Relaja una población inicializada mediante el proceso PyBullet aislado.

    Esta función no gestiona configuración, selección de casos, campañas,
    reanudación ni exportación. Todos los archivos de intercambio son
    temporales. El llamador recibe en memoria las partículas finales a escala
    completa, el informe evaluado independientemente y la traza de control.
    """

    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        raise ValueError("bounds must be a (lower, upper) pair")
    numerical = settings or PyBulletReferenceSettings()
    with tempfile.TemporaryDirectory(prefix="pybullet-population-") as temporary:
        return _simulate_population_in_workspace(
            population,
            bounds[0],
            bounds[1],
            numerical,
            tolerance=tolerance,
            clearance=clearance,
            worker_python=worker_python,
            workspace=Path(temporary),
        )


def _initial_population(
    reconstructed: Any,
    solver_settings: BlueNoiseFireSettings,
    placement_seed: int,
) -> tuple[tuple[PlacedParticle, ...], dict[str, Any]]:
    """Reproduce exactamente el reinicio cero de la inicialización FIRE de investigación."""

    root = np.random.SeedSequence(int(placement_seed))
    restart = root.spawn(reconstructed.settings.max_restarts + 1)[0]
    blue_sequence, orientation_sequence = restart.spawn(2)
    blue_seed = int(blue_sequence.generate_state(1, dtype=np.uint64)[0])
    lower, upper = box_bounds(reconstructed.box, 3)
    blue = precondition_centers(
        reconstructed.particles,
        reconstructed.box,
        blue_seed,
        solver_settings.blue_noise,
    )
    population = initialize_polyhedra(
        reconstructed.particles,
        blue.centers,
        lower,
        upper,
        np.random.default_rng(orientation_sequence),
        tolerance=reconstructed.settings.tolerance,
    )
    return population, {
        "restart_index": 0,
        "placement_seed": int(placement_seed),
        "restart_seed_words": [int(value) for value in restart.generate_state(4)],
        "blue_noise_seed": blue_seed,
        "blue_noise": blue.report,
    }


def run_reference(
    config_path: str | Path,
    options_path: str | Path,
    output_directory: str | Path,
    settings: PyBulletReferenceSettings | None = None,
    *,
    worker_python: str | Path | None = None,
    case_id: str = CASE_ID,
) -> dict[str, Any]:
    """Ejecuta un caso explícito de investigación y persiste una salida auditable.

    La interfaz pública nunca expone ``case_id`` y permanece limitada a la
    puerta A. Las puertas superiores pueden llamar esta función explícitamente,
    caso por caso, desde un ejecutor separado que no puede reanudar la campaña.
    """
    from ..campaign import derive_subseed
    from ..packing_benchmark import _validate_particle_preservation, reconstruct_case

    numerical = settings or PyBulletReferenceSettings()
    output = assert_outside_official_campaign(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    requested_case = str(case_id)
    reconstructed = reconstruct_case(config_path, requested_case)
    if reconstructed.case.case_id != requested_case or reconstructed.config.dimension != 3:
        raise RuntimeError(f"reference runner requires explicit 3-D case {requested_case}")
    decoded = json.loads(Path(options_path).read_text(encoding="utf-8"))
    if not isinstance(decoded, Mapping):
        raise ValueError("solver options must be a JSON object")
    solver_settings = BlueNoiseFireSettings.from_mapping(decoded)
    phase_started = perf_counter()
    placement_seed = derive_subseed(reconstructed.case.seed, "placement")
    initial, initialization = _initial_population(
        reconstructed, solver_settings, placement_seed
    )
    initialization_seconds = perf_counter() - phase_started
    lower, upper = box_bounds(reconstructed.box, 3)
    initial_evaluation = evaluate_contacts(
        initial,
        lower,
        upper,
        tolerance=reconstructed.settings.tolerance,
        clearance=reconstructed.settings.clearance,
    )

    # El núcleo reutilizable controla todo el protocolo del proceso aislado.
    # Este ejecutor usa su directorio de salida como espacio del protocolo para
    # conservar los tres artefactos históricos de auditoría. La API pública en
    # memoria usa el mismo núcleo con un espacio temporal.
    simulation = _simulate_population_in_workspace(
        initial,
        lower,
        upper,
        numerical,
        tolerance=reconstructed.settings.tolerance,
        clearance=reconstructed.settings.clearance,
        worker_python=worker_python,
        workspace=output,
    )
    final = simulation.particles
    trace = list(simulation.trace)
    final_evaluation = evaluate_contacts(
        final,
        lower,
        upper,
        tolerance=reconstructed.settings.tolerance,
        clearance=reconstructed.settings.clearance,
    )
    final_containment = all(
        contains_shape(item, reconstructed.box, reconstructed.settings.tolerance)
        for item in final
    )
    preservation = _validate_particle_preservation(reconstructed.particles, final)
    speed = dict(simulation.report["final_speed"])
    bullet_metrics = dict(simulation.report["pybullet_final_metrics"])
    reason = str(simulation.report["reason"])
    steps_used = int(simulation.report["steps_used"])
    simulation_seconds = float(
        simulation.report["timings"]["simulation_and_validation_seconds"]
    )

    handoff_contact_count = max(
        0,
        int(math.ceil(len(final) * solver_settings.fire.switch_contact_fraction)),
    )
    handoff_sum_squared = max(
        reconstructed.settings.tolerance**2,
        (2.0 * initial_evaluation.energy)
        * solver_settings.fire.switch_energy_fraction,
    )
    handoff_maximum = max(
        reconstructed.settings.tolerance,
        initial_evaluation.maximum_penetration
        * solver_settings.fire.switch_max_penetration_fraction,
    )
    final_metrics = _metrics(final_evaluation)
    handoff_checks = {
        "contacts": final_evaluation.contact_count <= handoff_contact_count,
        "sum_delta_squared": final_metrics["sum_delta_squared"] <= handoff_sum_squared,
        "maximum_penetration": final_evaluation.maximum_penetration <= handoff_maximum,
    }
    handoff_checks["joint"] = all(handoff_checks.values())
    report = {
        "format_version": 1,
        "reference_only": True,
        "production_backend_registered": False,
        "case_id": requested_case,
        "success": bool(
            final_evaluation.contact_count == 0
            and final_containment
            and preservation["valid"]
        ),
        "reason": reason,
        "environment": {
            **simulation.report["environment"],
            "platform": platform.platform(),
        },
        "settings": asdict(numerical),
        "initialization": initialization,
        "particle_count": len(final),
        "identity_and_shape": preservation,
        "containment": final_containment,
        "initial_metrics": _metrics(initial_evaluation),
        "final_metrics": final_metrics,
        "pybullet_final_metrics": bullet_metrics,
        "final_speed": speed,
        "handoff_thresholds": {
            "contacts": handoff_contact_count,
            "sum_delta_squared": handoff_sum_squared,
            "maximum_penetration": handoff_maximum,
        },
        "handoff_checks": handoff_checks,
        "steps_used": steps_used,
        "timings": {
            "initialization_seconds": initialization_seconds,
            "simulation_and_validation_seconds": simulation_seconds,
            "total_seconds": perf_counter() - started,
        },
        "trace": trace,
    }
    _atomic_json(output / "report.json", report)
    with (output / "trace.jsonl").open("w", encoding="utf-8") as handle:
        for row in trace:
            handle.write(json.dumps(_jsonable(row), sort_keys=True) + "\n")
    np.savez_compressed(
        output / "final_poses.npz",
        particle_ids=np.asarray([str(item.particle_id) for item in final]),
        centers=np.asarray([item.center for item in final]),
        orientations=np.asarray([item.orientation for item in final]),
    )
    return report


def _parser() -> argparse.ArgumentParser:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description=f"PyBullet DIRECT reference for {CASE_ID} only"
    )
    parser.add_argument(
        "--config",
        default=str(repository / "examples" / "external_campaign_3d_w100.json"),
    )
    parser.add_argument(
        "--options",
        default=str(repository / "examples" / "blue_noise_fire_research.json"),
    )
    parser.add_argument(
        "--output",
        default=str(
            repository
            / "output"
            / "packing_research"
            / CASE_ID
            / "pybullet_reference"
        ),
    )
    parser.add_argument("--max-steps", type=int, default=PyBulletReferenceSettings.max_steps)
    parser.add_argument(
        "--wall-time-seconds",
        type=float,
        default=PyBulletReferenceSettings.wall_time_limit_seconds,
    )
    parser.add_argument("--check-interval", type=int, default=PyBulletReferenceSettings.check_interval)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    settings = PyBulletReferenceSettings(
        max_steps=arguments.max_steps,
        wall_time_limit_seconds=arguments.wall_time_seconds,
        check_interval=arguments.check_interval,
    )
    report = run_reference(
        arguments.config,
        arguments.options,
        arguments.output,
        settings,
    )
    print(json.dumps(_jsonable(report), indent=2, sort_keys=True))
    # No alcanzar la referencia es un resultado medido, no un error de
    # ejecución. Las salidas distintas de cero se reservan para fallos de
    # instalación, configuración o ejecución.
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "CASE_ID",
    "PyBulletPopulationResult",
    "PyBulletReferenceSettings",
    "run_reference",
    "simulate_population",
]
