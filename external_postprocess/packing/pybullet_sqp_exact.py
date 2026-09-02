"""Backend exacto con inicialización certificada y terminación SQP opcional.

La inicialización construye primero una pose separada y la certifica con el SAT
del controlador. Una pose que ya satisface el contrato no se entrega a PyBullet:
la dinámica de contacto no puede mejorar cero y, en redes densas irregulares,
puede convertirlo en miles de penetraciones que luego exigen un terminador caro.
La aceptación sigue siendo de cierre seguro mediante métricas exactamente nulas,
SAT independiente de todos los pares y preservación de cada partícula.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import math
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np

from ..placement import (
    PlacementError,
    PlacementResult,
    PlacementSettings,
    PlacedParticle,
)
from ..shape_generation import ConvexParticle
from .base import BlueNoiseSettings, box_bounds
from .contact import evaluate_contacts
from .diagnostics import json_safe
from .exact_finish import independent_validate_exact
from .optimization_finish import SqpFinishSettings
from .irregular_slot_packing import (
    IrregularSlotPackingError,
    certified_slot_portfolio_problems,
    pack_irregular_slots,
)
from .pybullet_reference import (
    PyBulletReferenceSettings,
)
from .scale_relaxation import RELAXED_UNIFORM_SCALE
from .sqp_exact_finish import (
    FULL_SCALE_FIRST,
    PREFER_RELAXED_0999,
    TERMINAL_SCALE_POLICIES,
    finish_sqp_exact,
    relaxation_attempt_history_valid,
    relaxation_evidence_valid,
    sqp_worker_provenance_valid,
)


BACKEND_FORMAT_VERSION = 1
BACKEND_ALGORITHM_VERSION = "pybullet_sqp_exact/7"
_CERTIFIED_SLOT_INITIALIZERS = {
    "deterministic_global_layers_maxrect": (
        "certified_zero_contact_global_layers_maxrect"
    ),
    "deterministic_terminal_layer_exact_continuation": (
        "certified_zero_contact_terminal_layer_exact_continuation"
    ),
}


class _CertifiedInitializerFailure(ValueError):
    """Fallo rápido que conserva el diagnóstico certificable original."""

    def __init__(self, message: str, capacity_report: Mapping[str, Any]):
        super().__init__(message)
        self.capacity_report = dict(capacity_report)


def _strict_dataclass(
    cls: type,
    value: Any,
    name: str,
    *,
    defaults: Mapping[str, Any] | None = None,
) -> Any:
    """Construye una configuración anidada sin aceptar claves desconocidas."""

    if isinstance(value, cls):
        return value
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping or {cls.__name__}")
    allowed = {item.name for item in fields(cls)}
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"unknown {name} settings: {', '.join(unknown)}")
    merged = dict(defaults or {})
    merged.update(value)
    return cls(**merged)


@dataclass(frozen=True)
class IsolatedWorkerSettings:
    """Rutas explícitas a los intérpretes de los dos entornos opcionales."""

    pybullet_python: str
    sqp_python: str

    def __post_init__(self) -> None:
        for name in ("pybullet_python", "sqp_python"):
            value = getattr(self, name)
            if isinstance(value, Path):
                text = str(value)
            elif isinstance(value, str):
                text = value
            else:
                raise TypeError(f"workers.{name} must be a filesystem path")
            if not text.strip():
                raise ValueError(f"workers.{name} cannot be empty")
            object.__setattr__(self, name, text)


@dataclass(frozen=True)
class PyBulletSqpExactSettings:
    """Configuración anidada estricta para el adaptador de producción.

    Las rutas de procesos no tienen valores predeterminados deliberadamente.
    Las secciones numéricas conservan los valores validados, incluida la entrega
    exacta de SQP al alcanzar dieciséis contactos.
    """

    workers: IsolatedWorkerSettings
    blue_noise: BlueNoiseSettings = BlueNoiseSettings()
    pybullet: PyBulletReferenceSettings = PyBulletReferenceSettings()
    sqp: SqpFinishSettings = SqpFinishSettings(handoff_contact_count=16)
    terminal_scale_policy: str = FULL_SCALE_FIRST

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "workers",
            _strict_dataclass(IsolatedWorkerSettings, self.workers, "workers"),
        )
        object.__setattr__(
            self,
            "blue_noise",
            _strict_dataclass(BlueNoiseSettings, self.blue_noise, "blue_noise"),
        )
        object.__setattr__(
            self,
            "pybullet",
            _strict_dataclass(
                PyBulletReferenceSettings, self.pybullet, "pybullet"
            ),
        )
        if (
            not isinstance(self.terminal_scale_policy, str)
            or self.terminal_scale_policy not in TERMINAL_SCALE_POLICIES
        ):
            raise ValueError(
                "terminal_scale_policy must be one of: "
                + ", ".join(sorted(TERMINAL_SCALE_POLICIES))
            )
        object.__setattr__(
            self,
            "sqp",
            _strict_dataclass(
                SqpFinishSettings,
                self.sqp,
                "sqp",
                defaults={"handoff_contact_count": 16},
            ),
        )

    @classmethod
    def from_mapping(
        cls, values: Mapping[str, Any] | None
    ) -> "PyBulletSqpExactSettings":
        if values is None:
            values = {}
        if not isinstance(values, Mapping):
            raise TypeError("pybullet_sqp_exact settings must be a mapping")
        allowed = {item.name for item in fields(cls)}
        unknown = sorted(set(values) - allowed)
        if unknown:
            raise ValueError(
                "unknown PyBulletSqpExactSettings: " + ", ".join(unknown)
            )
        if "workers" not in values:
            raise ValueError(
                "pybullet_sqp_exact requires explicit workers.pybullet_python "
                "and workers.sqp_python"
            )
        return cls(**dict(values))


def _metrics(evaluation: Any) -> dict[str, Any]:
    return {
        "contact_count": int(evaluation.contact_count),
        "wall_contact_count": int(evaluation.wall_contact_count),
        "sum_delta_squared": float(2.0 * evaluation.energy),
        "maximum_penetration": float(evaluation.maximum_penetration),
    }


def _exact_zero(metrics: Mapping[str, Any]) -> bool:
    required = (
        "contact_count",
        "wall_contact_count",
        "sum_delta_squared",
        "maximum_penetration",
    )
    return all(
        isinstance(metrics.get(name), (int, float))
        and not isinstance(metrics.get(name), bool)
        and math.isfinite(float(metrics[name]))
        and float(metrics[name]) == 0.0
        for name in required
    )


def _worker_paths(settings: PyBulletSqpExactSettings) -> dict[str, str]:
    root = Path(__file__).resolve().parent
    return {
    # No se aplica Path.resolve() a lanzadores de entornos virtuales. Su
    # ``bin/python`` suele enlazar al intérprete base y ejecutar el destino
    # resuelto omitiría silenciosamente los paquetes PyBullet/OSQP del entorno.
    # abspath normaliza la ruta sin desreferenciarla.
        "pybullet_python": os.path.abspath(
            os.path.expanduser(settings.workers.pybullet_python)
        ),
        "sqp_python": os.path.abspath(
            os.path.expanduser(settings.workers.sqp_python)
        ),
        "pybullet_worker_script": str(
            (root / "pybullet_reference_worker.py").resolve()
        ),
        "sqp_worker_script": str(
            (root / "optimization_finish_worker.py").resolve()
        ),
    }


def _solver_versions(value: Any) -> list[str]:
    """Recopila versiones QP aisladas persistidas sin asumir una sola ruta SQP."""

    versions: set[str] = set()
    if isinstance(value, Mapping):
        candidate = value.get("solver_version")
        if isinstance(candidate, str) and candidate:
            versions.add(candidate)
        for nested in value.values():
            versions.update(_solver_versions(nested))
    elif isinstance(value, (list, tuple)):
        for nested in value:
            versions.update(_solver_versions(nested))
    return sorted(versions)


def _solver_worker_values(value: Any, field: str) -> list[str]:
    values: set[str] = set()
    if isinstance(value, Mapping):
        candidate = value.get(field)
        if isinstance(candidate, str) and candidate:
            values.add(candidate)
        for nested in value.values():
            values.update(_solver_worker_values(nested, field))
    elif isinstance(value, (list, tuple)):
        for nested in value:
            values.update(_solver_worker_values(nested, field))
    return sorted(values)


def _single_solver_worker_value(value: Any, field: str) -> str | None:
    values = _solver_worker_values(value, field)
    return values[0] if len(values) == 1 else None


def _relaxation_evidence_valid(relaxation: Any) -> bool:
    return relaxation_evidence_valid(relaxation)


def _scale_evidence_valid(
    finish: Any, *, expected_policy: str | None = None
) -> bool:
    """Contrasta la escala declarada por el terminador y sus evidencias de relajación."""

    report = finish.report
    if not isinstance(report, Mapping):
        return False
    scale = finish.final_uniform_scale
    if scale not in (1.0, RELAXED_UNIFORM_SCALE):
        return False
    if report.get("final_uniform_scale") != scale:
        return False
    policy = report.get("terminal_scale_policy")
    if not isinstance(policy, str) or policy not in TERMINAL_SCALE_POLICIES or (
        expected_policy is not None and policy != expected_policy
    ):
        return False
    full_scale_solver_attempted = report.get("full_scale_solver_attempted")
    full_scale_solver_succeeded = report.get("full_scale_solver_succeeded")
    if not isinstance(full_scale_solver_attempted, bool) or not isinstance(
        full_scale_solver_succeeded, bool
    ):
        return False
    if full_scale_solver_succeeded is not (scale == 1.0):
        return False
    if not relaxation_attempt_history_valid(report):
        return False
    if not sqp_worker_provenance_valid(report):
        return False
    relaxation = report.get("uniform_scale_relaxation")
    if scale == 1.0:
        return bool(
            full_scale_solver_attempted
            and full_scale_solver_succeeded
            and relaxation is None
            and isinstance(report.get("sqp"), Mapping)
        )
    attempts = report["uniform_scale_relaxation_attempts"]
    if (
        full_scale_solver_succeeded
        or not _relaxation_evidence_valid(relaxation)
        or attempts[-1].get("evidence") != relaxation
    ):
        return False
    if full_scale_solver_attempted:
        return isinstance(report.get("sqp"), Mapping)
    return bool(
        policy == PREFER_RELAXED_0999
        and report.get("sqp") is None
        and report.get("exact_handoff") is None
        and report.get("post_exact_sqp") is None
        and report.get("final_exact") is None
    )


def _placed_from_slot(
    particles: Sequence[ConvexParticle],
    slot_result: Any,
) -> tuple[PlacedParticle, ...]:
    source_by_id = {particle.particle_id: particle for particle in particles}
    placed: list[PlacedParticle] = []
    for placement in slot_result.placements:
        particle = source_by_id[placement.particle_id]
        vertices = (
            particle.vertices @ placement.orientation.T + placement.translation
        )
        placed.append(
            PlacedParticle(
                particle_id=particle.particle_id,
                class_id=particle.class_id,
                size_bin=particle.size_bin,
                diameter=particle.diameter,
                target_measure=particle.target_measure,
                elongated=particle.elongated,
                target_aspect_ratio=particle.target_aspect_ratio,
                center=np.mean(vertices, axis=0),
                orientation=placement.orientation,
                vertices=vertices,
                facets=particle.facets,
                aspect_ratio=particle.aspect_ratio,
                measure=particle.measure,
            )
        )
    return tuple(placed)


def _initial_separated_state(
    particles: tuple[ConvexParticle, ...],
    box: Any,
    seed: int,
    placement: PlacementSettings,
    numerical: PyBulletSqpExactSettings,
) -> tuple[tuple[PlacedParticle, ...], dict[str, Any]]:
    """Construye un estado inicial certificado sin contactos ni paredes.

    El portafolio aprobado intenta una vez capas/MaxRects y, únicamente ante su
    agotamiento estructural certificado, revierte la capa terminal y continúa
    una vez sobre el espacio residual exacto. Conserva las demás capas y nunca
    deriva a reinicios globales, física, tanteos ni cambios de geometría.
    """

    lower, upper = box_bounds(box, 3)
    try:
        slots = pack_irregular_slots(
            particles,
            box,
            int(seed),
            separation=float(placement.clearance),
            tolerance=float(placement.tolerance),
            orientation_candidates=24,
        )
    except IrregularSlotPackingError as error:
        raise _CertifiedInitializerFailure(
            "certified deterministic slot initialization failed fast: "
            f"{error}",
            error.report,
        ) from error
    population = _placed_from_slot(particles, slots)
    strategy_report: Mapping[str, Any] = slots.report
    strategy = strategy_report.get("strategy")
    pipeline_initializer = _CERTIFIED_SLOT_INITIALIZERS.get(strategy)
    if pipeline_initializer is None:
        raise ValueError(f"unapproved certified slot strategy: {strategy!r}")
    certificate_initialization = {
        "strategy": strategy,
        "placement_seed": int(seed),
        "executed_restart_count": 0,
        "structural_attempt_count": strategy_report.get(
            "structural_attempt_count"
        ),
        "sat_separated_growth": None,
        "slot_capacity_gate": strategy_report,
    }
    certificate_problems = certified_slot_portfolio_problems(
        certificate_initialization,
        particle_count=len(particles),
        seed=int(seed),
        box_lower=lower,
        box_upper=upper,
        separation=float(placement.clearance),
        tolerance=float(placement.tolerance),
    )
    if certificate_problems:
        raise ValueError(
            "invalid certified structural portfolio report: "
            + "; ".join(certificate_problems)
        )

    evaluation = evaluate_contacts(
        population,
        lower,
        upper,
        tolerance=placement.tolerance,
        clearance=placement.clearance,
    )
    metrics = _metrics(evaluation)
    if not _exact_zero(metrics):
        raise ValueError(
            "initialization returned a state without an exact zero-contact "
            f"certificate: {metrics}"
        )
    return population, {
        "strategy": strategy,
        "pipeline_initializer": pipeline_initializer,
        "placement_seed": int(seed),
        "requested_max_restarts": int(placement.max_restarts),
        "executed_restart_count": 0,
        "structural_attempt_count": int(
            strategy_report["structural_attempt_count"]
        ),
        "slot_capacity_gate": strategy_report,
        "sat_separated_growth": None,
        "blue_noise_settings_retained_for_compatibility": asdict(
            numerical.blue_noise
        ),
        "initial_metrics": metrics,
        "initial_state_exactly_separated": True,
    }


class PyBulletSqpExactBackend:
    """Motor validado de empaquetamiento tridimensional para producción."""

    name = "pybullet_sqp_exact"
    version = BACKEND_ALGORITHM_VERSION

    def __init__(
        self,
        settings: PyBulletSqpExactSettings | Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> None:
        if isinstance(settings, PyBulletSqpExactSettings):
            if overrides:
                values = asdict(settings)
                values.update(overrides)
                self.settings = PyBulletSqpExactSettings.from_mapping(values)
            else:
                self.settings = settings
            return
        values = dict(settings or {})
        values.update(overrides)
        self.settings = PyBulletSqpExactSettings.from_mapping(values)

    def solve(
        self,
        particles: Sequence[ConvexParticle],
        box: Any,
        seed: int,
        settings: PlacementSettings | None = None,
    ) -> PlacementResult:
        placement = settings or PlacementSettings()
        items = tuple(particles)
        started = perf_counter()
        if not items or any(getattr(item, "dimension", None) != 3 for item in items):
            report = {
                "format_version": BACKEND_FORMAT_VERSION,
                "algorithm_version": BACKEND_ALGORITHM_VERSION,
                "success": False,
                "backend": self.name,
                "production_backend_registered": True,
                "dimension": None if not items else getattr(items[0], "dimension", None),
                "particle_count": len(items),
                "requested_count": len(items),
                "seed": int(seed),
                "reason": "invalid_input_dimension",
                "error": {
                    "type": "ValueError",
                    "message": "pybullet_sqp_exact requires a non-empty population of only 3-D particles",
                },
                "backend_settings": asdict(self.settings),
                "paths": _worker_paths(self.settings),
                "final_uniform_scale": None,
                "full_scale_solver_attempted": None,
                "full_scale_solver_succeeded": None,
                "sqp_worker_executed": None,
                "pybullet_worker_executed": None,
                "terminal_scale_policy": self.settings.terminal_scale_policy,
                "contact_count": None,
                "wall_contact_count": None,
                "sum_delta_squared": None,
                "maximum_penetration": None,
                "independent_validation": None,
                "identity_and_shape": None,
                "uniform_scale_relaxation": None,
                "timings": {"total": perf_counter() - started},
                "trace": [],
                "versions": {
                    "controller_python": platform.python_version(),
                    "controller_executable": None,
                    "numpy": np.__version__,
                    "pybullet_distribution": None,
                    "pybullet_api_version": None,
                    "osqp": [],
                    "sqp_worker_python": None,
                    "sqp_worker_executable": None,
                    "sqp_numpy": None,
                },
            }
            raise PlacementError(report["error"]["message"], report)
        try:
            lower, upper = box_bounds(box, 3)
        except Exception as error:
            report = {
                "format_version": BACKEND_FORMAT_VERSION,
                "algorithm_version": BACKEND_ALGORITHM_VERSION,
                "success": False,
                "backend": self.name,
                "production_backend_registered": True,
                "dimension": 3,
                "particle_count": len(items),
                "requested_count": len(items),
                "seed": int(seed),
                "reason": "invalid_box",
                "error": {"type": type(error).__name__, "message": str(error)},
                "backend_settings": asdict(self.settings),
                "paths": _worker_paths(self.settings),
                "final_uniform_scale": None,
                "full_scale_solver_attempted": None,
                "full_scale_solver_succeeded": None,
                "sqp_worker_executed": None,
                "pybullet_worker_executed": None,
                "terminal_scale_policy": self.settings.terminal_scale_policy,
                "contact_count": None,
                "wall_contact_count": None,
                "sum_delta_squared": None,
                "maximum_penetration": None,
                "independent_validation": None,
                "identity_and_shape": None,
                "uniform_scale_relaxation": None,
                "timings": {"total": perf_counter() - started},
                "trace": [],
                "versions": {
                    "controller_python": platform.python_version(),
                    "controller_executable": None,
                    "numpy": np.__version__,
                    "pybullet_distribution": None,
                    "pybullet_api_version": None,
                    "osqp": [],
                    "sqp_worker_python": None,
                    "sqp_worker_executable": None,
                    "sqp_numpy": None,
                },
            }
            raise PlacementError(f"pybullet_sqp_exact received an invalid box: {error}", report) from error
        phase = "initialization"
        timings = {
            "initialization": 0.0,
            "pybullet": 0.0,
            "sqp_exact": 0.0,
            "independent_validation": 0.0,
            "total": 0.0,
        }
        trace: list[dict[str, Any]] = []
        initialization: dict[str, Any] | None = None
        simulation_report: Mapping[str, Any] | None = None
        finish_report: Mapping[str, Any] | None = None
        final_uniform_scale: float | None = None
        final_metrics: dict[str, Any] | None = None
        validation_report: Mapping[str, Any] | None = None
        preservation: Mapping[str, Any] | None = None
        paths = _worker_paths(self.settings)

        def common_report(success: bool) -> dict[str, Any]:
            return {
                "format_version": BACKEND_FORMAT_VERSION,
                "algorithm_version": BACKEND_ALGORITHM_VERSION,
                "success": success,
                "backend": self.name,
                "production_backend_registered": True,
                "dimension": 3,
                "particle_count": len(items),
                "requested_count": len(items),
                "seed": int(seed),
                "restart_index": 0,
                "restarts_used": 0,
                "max_restarts": int(placement.max_restarts),
                "box_lower": lower.tolist(),
                "box_upper": upper.tolist(),
                "clearance": float(placement.clearance),
                "tolerance": float(placement.tolerance),
                "backend_settings": asdict(self.settings),
                "paths": paths,
                "pipeline": {
                    "initializer": (
                        initialization.get("pipeline_initializer")
                        if isinstance(initialization, Mapping)
                        else None
                    ),
                    "solver_kernels": [
                        "pybullet_reference.simulate_population",
                        "sqp_exact_finish.finish_sqp_exact",
                    ],
                    "executed_solver_kernels": (
                        []
                        if finish_report is None
                        else ["sqp_exact_finish.finish_sqp_exact"]
                    ),
                    "approved_uniform_scales": [1.0, RELAXED_UNIFORM_SCALE],
                    "terminal_scale_policy": self.settings.terminal_scale_policy,
                    "terminal_contact_policy": "exact_zero",
                    "independent_pair_enumeration": "all_combinations",
                },
                "initialization": initialization,
                "pybullet": simulation_report,
                "sqp_exact": finish_report,
                "identity_and_shape": preservation,
                "independent_validation": validation_report,
                "final_uniform_scale": final_uniform_scale,
                "full_scale_solver_attempted": (
                    None
                    if finish_report is None
                    else finish_report.get("full_scale_solver_attempted")
                ),
                "full_scale_solver_succeeded": (
                    None
                    if finish_report is None
                    else finish_report.get("full_scale_solver_succeeded")
                ),
                "sqp_worker_executed": (
                    None
                    if finish_report is None
                    else finish_report.get("sqp_worker_executed")
                ),
                "pybullet_worker_executed": (
                    None
                    if simulation_report is None
                    else simulation_report.get("worker_executed")
                ),
                "terminal_scale_policy": (
                    self.settings.terminal_scale_policy
                    if finish_report is None
                    else finish_report.get("terminal_scale_policy")
                ),
                "uniform_scale_relaxation": (
                    None
                    if finish_report is None
                    else finish_report.get("uniform_scale_relaxation")
                ),
                "contact_count": (
                    None if final_metrics is None else final_metrics["contact_count"]
                ),
                "wall_contact_count": (
                    None
                    if final_metrics is None
                    else final_metrics["wall_contact_count"]
                ),
                "sum_delta_squared": (
                    None
                    if final_metrics is None
                    else final_metrics["sum_delta_squared"]
                ),
                "maximum_penetration": (
                    None
                    if final_metrics is None
                    else final_metrics["maximum_penetration"]
                ),
                "metrics": final_metrics,
                "timings": timings,
                "trace": trace,
                "versions": {
                    "controller_python": platform.python_version(),
                    "controller_executable": None,
                    "numpy": np.__version__,
                    "pybullet_distribution": None,
                    "pybullet_api_version": None,
                    "osqp": [],
                    "sqp_worker_python": None,
                    "sqp_worker_executable": None,
                    "sqp_numpy": None,
                },
            }

        try:
            phase_started = perf_counter()
            initial, initialization = _initial_separated_state(
                items, box, int(seed), placement, self.settings
            )
            timings["initialization"] = perf_counter() - phase_started
            initial_evaluation = evaluate_contacts(
                initial,
                lower,
                upper,
                tolerance=placement.tolerance,
                clearance=placement.clearance,
            )
            initial_metrics = _metrics(initial_evaluation)
            trace.append(
                {
                    "phase": "certified_zero_contact_initialization",
                    "step": 0,
                    **initial_metrics,
                }
            )

            phase = "pybullet_skip"
            phase_started = perf_counter()
            simulation_particles = initial
            simulation_report = {
                "format_version": 1,
                "success": True,
                "reason": "skipped_certified_zero_contact_initialization",
                "skipped": True,
                "worker_executed": False,
                "settings": asdict(self.settings.pybullet),
                "particle_count": len(initial),
                "initial_metrics": initial_metrics,
                "final_metrics": initial_metrics,
                "environment": {
                    "controller_executable": sys.executable,
                    "pybullet_distribution": None,
                    "pybullet_api_version": None,
                },
            }
            timings["pybullet"] = perf_counter() - phase_started
            trace.append(
                {
                    "phase": "pybullet_skipped",
                    "step": 0,
                    "reason": simulation_report["reason"],
                    **initial_metrics,
                }
            )

            phase = "sqp_exact"
            phase_started = perf_counter()
            finish = finish_sqp_exact(
                simulation_particles,
                lower,
                upper,
                tolerance=placement.tolerance,
                clearance=placement.clearance,
                worker_python=paths["sqp_python"],
                settings=self.settings.sqp,
                terminal_scale_policy=self.settings.terminal_scale_policy,
            )
            timings["sqp_exact"] = perf_counter() - phase_started
            finish_report = finish.report
            final_uniform_scale = float(finish.final_uniform_scale)
            trace.extend(dict(json_safe(row)) for row in finish.trace)

            phase = "independent_validation"
            phase_started = perf_counter()
            final_evaluation = evaluate_contacts(
                finish.particles,
                lower,
                upper,
                tolerance=placement.tolerance,
                clearance=placement.clearance,
            )
            final_metrics = _metrics(final_evaluation)
            validation = independent_validate_exact(
                finish.particles,
                lower,
                upper,
                tolerance=placement.tolerance,
                clearance=placement.clearance,
            )
            validation_report = validation.report
            from ..packing_benchmark import _validate_particle_preservation

            preservation = _validate_particle_preservation(
                items,
                finish.particles,
                expected_uniform_scale=final_uniform_scale,
            )
            timings["independent_validation"] = perf_counter() - phase_started
            trace.append(
                {
                    "phase": "production_acceptance",
                    "step": 0,
                    **final_metrics,
                    "finish_success": bool(finish.success),
                    "independent_sat_valid": bool(validation.valid),
                    "identity_and_shape_valid": bool(preservation["valid"]),
                    "final_uniform_scale": final_uniform_scale,
                }
            )
            terminal_success = bool(
                finish.success
                and _scale_evidence_valid(
                    finish,
                    expected_policy=self.settings.terminal_scale_policy,
                )
                and _exact_zero(final_metrics)
                and validation.valid
                and preservation["valid"]
            )
            timings["total"] = perf_counter() - started
            report = common_report(terminal_success)
            report.update(
                {
                    "placed_count": len(finish.particles),
                    "reason": (
                        "resolved_and_independently_validated"
                        if terminal_success
                        else "terminal_acceptance_failed"
                    ),
                    "initial_scale": 1.0,
                    "final_scale": final_uniform_scale,
                    "initial_contacts": initial_metrics["contact_count"],
                    "final_contacts": final_metrics["contact_count"],
                    "contact_count": final_metrics["contact_count"],
                    "sum_delta": 0.0 if terminal_success else None,
                    "sum_delta_squared": final_metrics["sum_delta_squared"],
                    "max_delta": final_metrics["maximum_penetration"],
                    "maximum_penetration": final_metrics["maximum_penetration"],
                    "wall_violations": final_metrics["wall_contact_count"],
                    "wall_contact_count": final_metrics["wall_contact_count"],
                    "accepted_order": [
                        item.particle_id for item in finish.particles
                    ],
                    "versions": {
                        "controller_python": platform.python_version(),
                        "controller_executable": simulation_report.get(
                            "environment", {}
                        ).get("controller_executable"),
                        "numpy": np.__version__,
                        "pybullet_distribution": simulation_report.get(
                            "environment", {}
                        ).get("pybullet_distribution"),
                        "pybullet_api_version": simulation_report.get(
                            "environment", {}
                        ).get("pybullet_api_version"),
                        "osqp": _solver_versions(finish.report),
                        "sqp_worker_python": _single_solver_worker_value(
                            finish.report, "worker_python"
                        ),
                        "sqp_worker_executable": _single_solver_worker_value(
                            finish.report, "worker_executable"
                        ),
                        "sqp_numpy": _single_solver_worker_value(
                            finish.report, "numpy"
                        ),
                    },
                }
            )
            if not terminal_success:
                report.update(
                    {
                        "reason": "terminal_acceptance_failed",
                        "failed_checks": {
                            "finish_success": bool(finish.success),
                            "approved_uniform_scale": final_uniform_scale
                            in (1.0, RELAXED_UNIFORM_SCALE),
                            "scale_evidence": _scale_evidence_valid(
                                finish,
                                expected_policy=self.settings.terminal_scale_policy,
                            ),
                            "terminal_metrics_exact_zero": _exact_zero(
                                final_metrics
                            ),
                            "independent_sat": bool(validation.valid),
                            "identity_and_shape": bool(preservation["valid"]),
                        },
                    }
                )
                raise PlacementError(
                    "pybullet_sqp_exact failed terminal acceptance", report
                )
            return PlacementResult(tuple(finish.particles), report)
        except PlacementError:
            raise
        except Exception as error:
            timings["total"] = perf_counter() - started
            capacity_failure: Mapping[str, Any] | None = None
            if isinstance(error, _CertifiedInitializerFailure):
                capacity_failure = error.capacity_report
                failed_strategy = capacity_failure.get(
                    "selected_strategy", capacity_failure.get("strategy")
                )
                initialization = {
                    "strategy": failed_strategy,
                    "pipeline_initializer": _CERTIFIED_SLOT_INITIALIZERS.get(
                        failed_strategy
                    ),
                    "placement_seed": int(seed),
                    "requested_max_restarts": int(placement.max_restarts),
                    "executed_restart_count": 0,
                    "structural_attempt_count": capacity_failure.get(
                        "structural_attempt_count"
                    ),
                    "slot_capacity_gate": dict(capacity_failure),
                    "sat_separated_growth": None,
                    "initial_metrics": None,
                    "initial_state_exactly_separated": False,
                }
            report = common_report(False)
            report.update(
                {
                    "placed_count": 0,
                    "reason": "backend_phase_failed",
                    "failed_phase": phase,
                    "error": {
                        "type": type(error).__name__,
                        "message": str(error),
                    },
                }
            )
            if capacity_failure is not None:
                report["initializer_capacity_failure"] = dict(capacity_failure)
            raise PlacementError(
                f"pybullet_sqp_exact failed during {phase}: {error}", report
            ) from error


__all__ = [
    "BACKEND_ALGORITHM_VERSION",
    "BACKEND_FORMAT_VERSION",
    "IsolatedWorkerSettings",
    "PyBulletSqpExactBackend",
    "PyBulletSqpExactSettings",
]
