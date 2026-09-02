"""Flujo final SQP/exacto reutilizable para una población ya colocada.

El flujo ignora deliberadamente los casos de campaña, archivos de configuración,
datos de poses congeladas, directorios de salida y exportadores. Solo opera sobre
geometría explícita y devuelve en memoria todas las evidencias del solucionador,
para que un ejecutor de referencia o adaptador de producción aplique su propia
política de persistencia y validación.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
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
EXACT_HANDOFF_CONTACT_LIMIT = 16
FULL_SCALE_FIRST = "full_scale_first"
PREFER_RELAXED_0999 = "prefer_relaxed_0.999"
TERMINAL_SCALE_POLICIES = frozenset((FULL_SCALE_FIRST, PREFER_RELAXED_0999))
BEFORE_FULL_SCALE_SQP = "before_full_scale_sqp"
AFTER_FULL_SCALE_EXHAUSTION = "after_full_scale_solver_exhaustion"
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


def _validated_relaxation_evidence(result: Any) -> bool:
    """Comprueba de nuevo toda la evidencia antes de aceptar la escala relajada."""

    report = getattr(result, "report", None)
    if getattr(result, "success", None) is not True or not isinstance(
        report, Mapping
    ):
        return False
    return relaxation_evidence_valid(report)


def relaxation_evidence_valid(report: Any) -> bool:
    """Valida la evidencia persistida de una relajación terminal aceptada."""

    if not isinstance(report, Mapping):
        return False
    metrics = report.get("final_metrics")
    independent = report.get("independent_validation")
    audit = report.get("uniform_scale_audit")
    required_metrics = {
        "contact_count",
        "wall_contact_count",
        "sum_delta_squared",
        "maximum_penetration",
    }
    return bool(
        report.get("attempted") is True
        and report.get("success") is True
        and report.get("uniform_scale") == RELAXED_UNIFORM_SCALE
        and isinstance(metrics, Mapping)
        and set(metrics) == required_metrics
        and all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            and float(value) == 0.0
            for value in metrics.values()
        )
        and isinstance(independent, Mapping)
        and independent.get("valid") is True
        and isinstance(audit, Mapping)
        and audit.get("valid") is True
    )


def _relaxation_attempt_evidence_valid(
    evidence: Any, *, accepted: bool
) -> bool:
    """Exige evidencia completa tanto para intentos aceptados como fallidos."""

    if not isinstance(evidence, Mapping):
        return False
    metrics = evidence.get("final_metrics")
    independent = evidence.get("independent_validation")
    audit = evidence.get("uniform_scale_audit")
    required_metrics = {
        "contact_count",
        "wall_contact_count",
        "sum_delta_squared",
        "maximum_penetration",
    }
    if (
        evidence.get("attempted") is not True
        or evidence.get("success") is not accepted
        or evidence.get("uniform_scale") != RELAXED_UNIFORM_SCALE
        or not isinstance(metrics, Mapping)
        or set(metrics) != required_metrics
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in metrics.values()
        )
        or not isinstance(independent, Mapping)
        or not isinstance(independent.get("valid"), bool)
        or not isinstance(audit, Mapping)
        or not isinstance(audit.get("valid"), bool)
    ):
        return False
    return relaxation_evidence_valid(evidence) is accepted


def relaxation_attempt_history_valid(report: Any) -> bool:
    """Valida orden, resultado y evidencia de todos los intentos ``0.999``."""

    if not isinstance(report, Mapping):
        return False
    policy = report.get("terminal_scale_policy")
    attempted = report.get("full_scale_solver_attempted")
    scale = report.get("final_uniform_scale")
    attempts = report.get("uniform_scale_relaxation_attempts")
    if (
        policy not in TERMINAL_SCALE_POLICIES
        or not isinstance(attempted, bool)
        or scale not in (1.0, RELAXED_UNIFORM_SCALE)
        or not isinstance(attempts, list)
    ):
        return False
    if policy == FULL_SCALE_FIRST:
        expected_orders = (
            [] if scale == 1.0 else [AFTER_FULL_SCALE_EXHAUSTION]
        )
    elif not attempted:
        expected_orders = [BEFORE_FULL_SCALE_SQP]
    elif scale == 1.0:
        initial_metrics = report.get("initial_metrics_recomputed")
        initially_separated = bool(
            isinstance(initial_metrics, Mapping)
            and initial_metrics.get("contact_count") == 0
            and initial_metrics.get("wall_contact_count") == 0
            and initial_metrics.get("sum_delta_squared") == 0.0
            and initial_metrics.get("maximum_penetration") == 0.0
        )
        expected_orders = [] if initially_separated else [BEFORE_FULL_SCALE_SQP]
    else:
        expected_orders = [
            BEFORE_FULL_SCALE_SQP,
            AFTER_FULL_SCALE_EXHAUSTION,
        ]
    if len(attempts) != len(expected_orders):
        return False
    terminal_relaxation = report.get("uniform_scale_relaxation")
    for index, (attempt, expected_order) in enumerate(
        zip(attempts, expected_orders)
    ):
        accepted = bool(
            scale == RELAXED_UNIFORM_SCALE and index == len(attempts) - 1
        )
        if (
            not isinstance(attempt, Mapping)
            or set(attempt) != {"attempt_order", "accepted", "evidence"}
            or attempt.get("attempt_order") != expected_order
            or attempt.get("accepted") is not accepted
            or not _relaxation_attempt_evidence_valid(
                attempt.get("evidence"), accepted=accepted
            )
            or (accepted and attempt.get("evidence") != terminal_relaxation)
        ):
            return False
    return True


def _sqp_stage_reports(report: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    stages: list[Mapping[str, Any]] = []
    for name in ("sqp", "post_exact_sqp"):
        stage = report.get(name)
        if isinstance(stage, Mapping):
            stages.append(stage)
    continuations = report.get("continuation_stages")
    if isinstance(continuations, list):
        for entry in continuations:
            if (
                isinstance(entry, Mapping)
                and entry.get("kind") == "sqp"
                and isinstance(entry.get("report"), Mapping)
            ):
                stages.append(entry["report"])
    return tuple(stages)


def _sqp_worker_observed(report: Mapping[str, Any]) -> bool:
    return any(
        isinstance(stage.get("solver_reports"), list)
        and bool(stage["solver_reports"])
        for stage in _sqp_stage_reports(report)
    )


def _exact_zero_metric_mapping(value: Any) -> bool:
    required_metrics = {
        "contact_count",
        "wall_contact_count",
        "sum_delta_squared",
        "maximum_penetration",
    }
    return bool(
        isinstance(value, Mapping)
        and set(value) == required_metrics
        and all(
            isinstance(metric, (int, float))
            and not isinstance(metric, bool)
            and math.isfinite(float(metric))
            and float(metric) == 0.0
            for metric in value.values()
        )
    )


def sqp_worker_provenance_valid(report: Any) -> bool:
    """Distingue ejecutar el flujo a escala completa de invocar el worker QP."""

    if not isinstance(report, Mapping):
        return False
    attempted = report.get("full_scale_solver_attempted")
    executed = report.get("sqp_worker_executed")
    if not isinstance(attempted, bool) or not isinstance(executed, bool):
        return False
    observed = _sqp_worker_observed(report)
    if observed is not executed:
        return False
    if not attempted:
        return bool(
            not executed
            and report.get("sqp") is None
            and report.get("exact_handoff") is None
            and report.get("post_exact_sqp") is None
            and report.get("final_exact") is None
            and report.get("continuation_stages") == []
        )
    if executed:
        return True

    # La única ruta completa sin worker es el cortocircuito honesto en el que
    # la población ya llegó separada desde PyBullet. Ninguna etapa posterior
    # puede aparecer en ese caso.
    sqp = report.get("sqp")
    if not isinstance(sqp, Mapping):
        return False
    return bool(
        sqp.get("success") is True
        and sqp.get("reason") == "already_separated"
        and sqp.get("iterations") == 0
        and sqp.get("solver_reports") == []
        and _exact_zero_metric_mapping(sqp.get("initial_metrics"))
        and _exact_zero_metric_mapping(sqp.get("final_metrics"))
        and report.get("exact_handoff") is None
        and report.get("post_exact_sqp") is None
        and report.get("final_exact") is None
        and report.get("continuation_stages") == []
    )


def _relaxation_attempt(result: Any, attempt_order: str) -> dict[str, Any]:
    """Conserva la evidencia original y si satisfizo el contrato de aceptación."""

    report = getattr(result, "report", None)
    return {
        "attempt_order": attempt_order,
        "accepted": _validated_relaxation_evidence(result),
        "evidence": report if isinstance(report, Mapping) else None,
    }


def _relaxation_trace(result: Any, attempt_order: str) -> dict[str, Any]:
    report = getattr(result, "report", None)
    metrics = report.get("final_metrics") if isinstance(report, Mapping) else None
    return {
        "phase": "uniform_scale_relaxation",
        "step": 0,
        "accepted": _validated_relaxation_evidence(result),
        "attempt_order": attempt_order,
        "uniform_scale": RELAXED_UNIFORM_SCALE,
        "measure_scale": RELAXED_UNIFORM_SCALE**3,
        **(dict(metrics) if isinstance(metrics, Mapping) else {}),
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
    terminal_scale_policy: str = FULL_SCALE_FIRST,
) -> SqpExactFinishResult:
    """Agota la secuencia final validada del solucionador sobre geometría explícita.

    La política predeterminada agota primero la secuencia SQP/exacta a escala
    completa. El perfil irregular puede solicitar que se pruebe antes la única
    relajación uniforme ``0.999`` aprobada. En ambos órdenes,
    :func:`relax_uniform_scale` solo la acepta con métricas de contacto
    exactamente nulas, auditoría de semejanza y una validación SAT independiente
    de todos los pares. Si el intento temprano falla, se conserva íntegro el
    flujo histórico a escala completa y su último recurso ``0.999``.
    """

    if (
        not isinstance(terminal_scale_policy, str)
        or terminal_scale_policy not in TERMINAL_SCALE_POLICIES
    ):
        raise ValueError(
            "terminal_scale_policy must be one of: "
            + ", ".join(sorted(TERMINAL_SCALE_POLICIES))
        )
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
    relaxation_attempts: list[dict[str, Any]] = []
    relaxation_traces: list[dict[str, Any]] = []
    if (
        terminal_scale_policy == PREFER_RELAXED_0999
        and initial_evaluation.contact_count > 0
    ):
        early_relaxation = relax_uniform_scale(
            population,
            lower_bound,
            upper_bound,
            tolerance=tolerance,
            clearance=clearance,
            scale=RELAXED_UNIFORM_SCALE,
        )
        relaxation_attempts.append(
            _relaxation_attempt(early_relaxation, BEFORE_FULL_SCALE_SQP)
        )
        relaxation_traces.append(
            _relaxation_trace(early_relaxation, BEFORE_FULL_SCALE_SQP)
        )
        if _validated_relaxation_evidence(early_relaxation):
            report = {
                "initial_metrics_recomputed": _metrics(initial_evaluation),
                "sqp": None,
                "exact_handoff": None,
                "post_exact_sqp": None,
                "final_exact": None,
                "continuation_stages": [],
                "residual_rotation_escape": {
                    "attempted": False,
                    "contact_limit": RESIDUAL_ROTATION_CONTACT_LIMIT,
                    "settings": asdict(RESIDUAL_ROTATION_SETTINGS),
                    "stages": [],
                    "exact_validation": None,
                },
                "uniform_scale_relaxation": early_relaxation.report,
                "uniform_scale_relaxation_attempts": relaxation_attempts,
                "final_uniform_scale": RELAXED_UNIFORM_SCALE,
                "full_scale_solver_attempted": False,
                "full_scale_solver_succeeded": False,
                "sqp_worker_executed": False,
                "terminal_scale_policy": terminal_scale_policy,
                "settings": asdict(options),
                "maximum_alternating_cycles": MAX_ALTERNATING_CYCLES,
                "exact_handoff_contact_limit": EXACT_HANDOFF_CONTACT_LIMIT,
                "dense_exact_handoff_skipped": False,
            }
            return SqpExactFinishResult(
                particles=tuple(early_relaxation.particles),
                success=True,
                final_uniform_scale=RELAXED_UNIFORM_SCALE,
                report=report,
                trace=tuple(relaxation_traces),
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

    sqp_final_metrics = result.report.get("final_metrics")
    sqp_residual_contacts = (
        int(sqp_final_metrics["contact_count"])
        if isinstance(sqp_final_metrics, Mapping)
        and isinstance(sqp_final_metrics.get("contact_count"), int)
        and not isinstance(sqp_final_metrics.get("contact_count"), bool)
        else None
    )
    if (
        not result.success
        and sqp_residual_contacts is not None
        and sqp_residual_contacts <= EXACT_HANDOFF_CONTACT_LIMIT
    ):
        # El proyector por parejas es un terminador local. En una red densa una
        # separación secuencial crea otros contactos antes de que el barrido
        # pueda controlarlos; el checkpoint extremo demostró aumentos repetidos
        # de cientos de contactos. Solo se alterna dentro de su dominio local.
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
    full_scale_solver_succeeded = bool(terminal_success)
    if not full_scale_solver_succeeded:
        uniform_scale_relaxation = relax_uniform_scale(
            final_particles,
            lower_bound,
            upper_bound,
            tolerance=tolerance,
            clearance=clearance,
            scale=RELAXED_UNIFORM_SCALE,
        )
        relaxation_attempts.append(
            _relaxation_attempt(
                uniform_scale_relaxation, AFTER_FULL_SCALE_EXHAUSTION
            )
        )
        relaxation_traces.append(
            _relaxation_trace(
                uniform_scale_relaxation, AFTER_FULL_SCALE_EXHAUSTION
            )
        )
        if _validated_relaxation_evidence(uniform_scale_relaxation):
            final_particles = uniform_scale_relaxation.particles
            terminal_success = True

    final_uniform_scale = (
        RELAXED_UNIFORM_SCALE
        if uniform_scale_relaxation is not None
        and _validated_relaxation_evidence(uniform_scale_relaxation)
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
        "uniform_scale_relaxation_attempts": relaxation_attempts,
        "final_uniform_scale": final_uniform_scale,
        "full_scale_solver_attempted": True,
        "full_scale_solver_succeeded": full_scale_solver_succeeded,
        "sqp_worker_executed": any(
            isinstance(stage.get("solver_reports"), list)
            and bool(stage["solver_reports"])
            for stage in (
                result.report,
                *(
                    ()
                    if post_exact_sqp is None
                    else (post_exact_sqp.report,)
                ),
                *(
                    stage.report
                    for _, kind, stage in continuation_results
                    if kind == "sqp"
                ),
            )
        ),
        "terminal_scale_policy": terminal_scale_policy,
        "settings": asdict(options),
        "maximum_alternating_cycles": MAX_ALTERNATING_CYCLES,
        "exact_handoff_contact_limit": EXACT_HANDOFF_CONTACT_LIMIT,
        "dense_exact_handoff_skipped": bool(
            not result.success
            and sqp_residual_contacts is not None
            and sqp_residual_contacts > EXACT_HANDOFF_CONTACT_LIMIT
        ),
    }

    trace: list[Mapping[str, Any]] = []
    if (
        relaxation_traces
        and relaxation_traces[0]["attempt_order"] == BEFORE_FULL_SCALE_SQP
    ):
        trace.append(relaxation_traces[0])
    trace.extend(result.trace.as_list())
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
        trace.extend(relaxation_traces[-1:])

    return SqpExactFinishResult(
        particles=tuple(final_particles),
        success=bool(terminal_success),
        final_uniform_scale=final_uniform_scale,
        report=report,
        trace=tuple(trace),
    )


__all__ = [
    "AFTER_FULL_SCALE_EXHAUSTION",
    "BEFORE_FULL_SCALE_SQP",
    "EXACT_HANDOFF_CONTACT_LIMIT",
    "FULL_SCALE_FIRST",
    "MAX_ALTERNATING_CYCLES",
    "PREFER_RELAXED_0999",
    "RESIDUAL_ROTATION_CONTACT_LIMIT",
    "RESIDUAL_ROTATION_SETTINGS",
    "SqpExactFinishResult",
    "TERMINAL_SCALE_POLICIES",
    "finish_sqp_exact",
    "relaxation_attempt_history_valid",
    "relaxation_evidence_valid",
    "residual_rotation_escape",
    "sqp_worker_provenance_valid",
]
