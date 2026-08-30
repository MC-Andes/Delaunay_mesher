"""Flujo final SQP/exacto reutilizable para una población ya colocada.

El flujo ignora deliberadamente los casos de campaña, archivos de configuración,
datos de poses congeladas, directorios de salida y exportadores. Solo opera sobre
geometría explícita y devuelve en memoria todas las evidencias del solucionador,
para que un ejecutor de referencia o adaptador de producción aplique su propia
política de persistencia y validación.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..placement import PlacedParticle
from .base import ExactFinishSettings, RotationSettings
from .contact import evaluate_contacts
from .exact_finish import finish_exact
from .optimization_finish import SqpFinishSettings, finish_sqp
from .rotations import deterministic_rotation_search
from .scale_relaxation import RELAXED_UNIFORM_SCALE, relax_uniform_scale


MAX_ALTERNATING_CYCLES = 10
RESIDUAL_ROTATION_CONTACT_LIMIT = 16
RESIDUAL_ROTATION_SETTINGS = RotationSettings(
    candidate_count=12,
    initial_angle=0.08,
    minimum_angle=0.0025,
)


@dataclass(frozen=True)
class SqpExactFinishResult:
    """Resultado en memoria del flujo final reutilizable de empaquetamiento."""

    particles: tuple[PlacedParticle, ...]
    success: bool
    final_uniform_scale: float
    report: Mapping[str, Any]
    trace: tuple[Mapping[str, Any], ...]


def _metrics(evaluation: Any) -> dict[str, Any]:
    return {
        "contact_count": evaluation.contact_count,
        "wall_contact_count": evaluation.wall_contact_count,
        "sum_delta_squared": 2.0 * evaluation.energy,
        "maximum_penetration": evaluation.maximum_penetration,
    }


def residual_rotation_escape(
    particles: Sequence[PlacedParticle],
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    tolerance: float,
    clearance: float,
    settings: RotationSettings = RESIDUAL_ROTATION_SETTINGS,
) -> tuple[tuple[PlacedParticle, ...], list[dict[str, Any]]]:
    """Prueba rotaciones deterministas que reduzcan la energía de la red residual."""

    population = tuple(particles)
    reports: list[dict[str, Any]] = []
    angle = settings.initial_angle
    while angle + 64.0 * np.finfo(float).eps >= settings.minimum_angle:
        before = evaluate_contacts(
            population,
            lower,
            upper,
            tolerance=tolerance,
            clearance=clearance,
        )
        if before.contact_count == 0:
            break
        result = deterministic_rotation_search(
            population,
            before,
            lower,
            upper,
            angle=angle,
            tolerance=tolerance,
            clearance=clearance,
            stiffness=1.0,
            settings=settings,
        )
        population = result.particles
        after = evaluate_contacts(
            population,
            lower,
            upper,
            tolerance=tolerance,
            clearance=clearance,
        )
        reports.append(
            {
                **result.report,
                "before_metrics": _metrics(before),
                "after_metrics": _metrics(after),
            }
        )
        if after.contact_count == 0:
            break
        angle *= 0.5
    return population, reports


def finish_sqp_exact(
    particles: Sequence[PlacedParticle],
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    tolerance: float,
    clearance: float,
    worker_python: str | Path,
    settings: SqpFinishSettings | None = None,
) -> SqpExactFinishResult:
    """Agota la secuencia final validada del solucionador sobre geometría explícita.

    Siempre se agota primero la secuencia SQP/exacta a escala completa. La
    relajación uniforme ``0.999`` aprobada solo se intenta como último recurso;
    :func:`relax_uniform_scale` la acepta únicamente con métricas de contacto
    exactamente nulas y una validación SAT independiente de todos los pares.
    """

    population = tuple(particles)
    lower_bound = np.asarray(lower, dtype=float)
    upper_bound = np.asarray(upper, dtype=float)
    options = settings or SqpFinishSettings(handoff_contact_count=16)
    initial_evaluation = evaluate_contacts(
        population,
        lower_bound,
        upper_bound,
        tolerance=tolerance,
        clearance=clearance,
    )
    result = finish_sqp(
        population,
        lower_bound,
        upper_bound,
        tolerance=tolerance,
        clearance=clearance,
        settings=options,
        worker_python=worker_python,
    )
    final_particles = result.particles
    exact_result = None
    post_exact_sqp = None
    final_exact_result = None
    residual_rotation_reports: list[dict[str, Any]] = []
    residual_rotation_exact = None
    uniform_scale_relaxation = None
    continuation_results: list[tuple[int, str, Any]] = []

    if not result.success:
    # El QP global y el proyector por pares eliminan partes complementarias de
    # una red densa de contactos, por lo que se alternan bajo un límite determinista.
        exact_result = finish_exact(
            final_particles,
            lower_bound,
            upper_bound,
            tolerance=tolerance,
            clearance=clearance,
            settings=ExactFinishSettings(max_sweeps=128),
        )
        final_particles = exact_result.particles
        if not exact_result.success:
            post_exact_sqp = finish_sqp(
                final_particles,
                lower_bound,
                upper_bound,
                tolerance=tolerance,
                clearance=clearance,
                settings=replace(
                    options,
                    max_iterations=max(12, options.max_iterations),
                    handoff_contact_count=0,
                ),
                worker_python=worker_python,
            )
            final_particles = post_exact_sqp.particles
            if not post_exact_sqp.success:
                final_exact_result = finish_exact(
                    final_particles,
                    lower_bound,
                    upper_bound,
                    tolerance=tolerance,
                    clearance=clearance,
                    settings=ExactFinishSettings(max_sweeps=128),
                )
                final_particles = final_exact_result.particles
                if not final_exact_result.success:
                    final_exact_contacts = int(
                        final_exact_result.report["final_contacts"]
                    )
                    if final_exact_contacts <= RESIDUAL_ROTATION_CONTACT_LIMIT:
                        final_particles, residual_rotation_reports = (
                            residual_rotation_escape(
                                final_particles,
                                lower_bound,
                                upper_bound,
                                tolerance=tolerance,
                                clearance=clearance,
                            )
                        )
                        if residual_rotation_reports and any(
                            stage["accepted_count"] > 0
                            for stage in residual_rotation_reports
                        ):
                            residual_rotation_exact = finish_exact(
                                final_particles,
                                lower_bound,
                                upper_bound,
                                tolerance=tolerance,
                                clearance=clearance,
                                settings=ExactFinishSettings(max_sweeps=128),
                            )
                            final_particles = residual_rotation_exact.particles
                    for cycle in (
                        range(3, MAX_ALTERNATING_CYCLES + 1)
                        if residual_rotation_exact is None
                        or not residual_rotation_exact.success
                        else ()
                    ):
                        continuation_sqp = finish_sqp(
                            final_particles,
                            lower_bound,
                            upper_bound,
                            tolerance=tolerance,
                            clearance=clearance,
                            settings=replace(
                                options,
                                max_iterations=max(12, options.max_iterations),
                                handoff_contact_count=0,
                            ),
                            worker_python=worker_python,
                        )
                        continuation_results.append(
                            (cycle, "sqp", continuation_sqp)
                        )
                        final_particles = continuation_sqp.particles
                        if continuation_sqp.success:
                            break
                        continuation_exact = finish_exact(
                            final_particles,
                            lower_bound,
                            upper_bound,
                            tolerance=tolerance,
                            clearance=clearance,
                            settings=ExactFinishSettings(max_sweeps=128),
                        )
                        continuation_results.append(
                            (cycle, "exact", continuation_exact)
                        )
                        final_particles = continuation_exact.particles
                        if continuation_exact.success:
                            break

    if exact_result is None:
        terminal_success = result.success
    elif post_exact_sqp is None:
        terminal_success = exact_result.success
    elif final_exact_result is None:
        terminal_success = post_exact_sqp.success
    else:
        terminal_success = final_exact_result.success
    if residual_rotation_exact is not None:
        terminal_success = residual_rotation_exact.success
    if continuation_results:
        terminal_success = continuation_results[-1][2].success
    if not terminal_success:
        uniform_scale_relaxation = relax_uniform_scale(
            final_particles,
            lower_bound,
            upper_bound,
            tolerance=tolerance,
            clearance=clearance,
            scale=RELAXED_UNIFORM_SCALE,
        )
        if uniform_scale_relaxation.success:
            final_particles = uniform_scale_relaxation.particles
            terminal_success = True

    final_uniform_scale = (
        RELAXED_UNIFORM_SCALE
        if uniform_scale_relaxation is not None
        and uniform_scale_relaxation.success
        else 1.0
    )
    report = {
        "initial_metrics_recomputed": _metrics(initial_evaluation),
        "sqp": result.report,
        "exact_handoff": None if exact_result is None else exact_result.report,
        "post_exact_sqp": None if post_exact_sqp is None else post_exact_sqp.report,
        "final_exact": (
            None if final_exact_result is None else final_exact_result.report
        ),
        "continuation_stages": [
            {"cycle": cycle, "kind": kind, "report": stage.report}
            for cycle, kind, stage in continuation_results
        ],
        "residual_rotation_escape": {
            "attempted": bool(residual_rotation_reports),
            "contact_limit": RESIDUAL_ROTATION_CONTACT_LIMIT,
            "settings": asdict(RESIDUAL_ROTATION_SETTINGS),
            "stages": residual_rotation_reports,
            "exact_validation": (
                None
                if residual_rotation_exact is None
                else residual_rotation_exact.report
            ),
        },
        "uniform_scale_relaxation": (
            None
            if uniform_scale_relaxation is None
            else uniform_scale_relaxation.report
        ),
        "final_uniform_scale": final_uniform_scale,
        "full_scale_solver_succeeded": final_uniform_scale == 1.0,
        "settings": asdict(options),
        "maximum_alternating_cycles": MAX_ALTERNATING_CYCLES,
    }

    trace: list[Mapping[str, Any]] = list(result.trace.as_list())
    for stage in (
        exact_result,
        post_exact_sqp,
        final_exact_result,
        residual_rotation_exact,
    ):
        if stage is not None:
            trace.extend(stage.trace.as_list())
    for _, _, stage in continuation_results:
        trace.extend(stage.trace.as_list())
    if uniform_scale_relaxation is not None:
        trace.append(
            {
                "phase": "uniform_scale_relaxation",
                "step": 0,
                "accepted": uniform_scale_relaxation.success,
                "uniform_scale": RELAXED_UNIFORM_SCALE,
                "measure_scale": RELAXED_UNIFORM_SCALE**3,
                **uniform_scale_relaxation.report["final_metrics"],
            }
        )

    return SqpExactFinishResult(
        particles=tuple(final_particles),
        success=bool(terminal_success),
        final_uniform_scale=final_uniform_scale,
        report=report,
        trace=tuple(trace),
    )


__all__ = [
    "MAX_ALTERNATING_CYCLES",
    "RESIDUAL_ROTATION_CONTACT_LIMIT",
    "RESIDUAL_ROTATION_SETTINGS",
    "SqpExactFinishResult",
    "finish_sqp_exact",
    "residual_rotation_escape",
]
