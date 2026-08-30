"""Implementación NumPy de la minimización FIRE traslacional y angular."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Any, Sequence

import numpy as np

from ..placement import PlacedParticle
from .base import FireSettings, RotationSettings
from .contact import ContactEvaluation, evaluate_contacts, translate_within_box
from .diagnostics import (
    DiagnosticTrace,
    StepMetrics,
    assess_joint_progress,
    json_safe,
)
from .rotations import deterministic_rotation_search, rotate_particle


_EPS = 64.0 * np.finfo(float).eps


@dataclass(eq=False)
class FireState:
    velocities: np.ndarray
    dt: float
    alpha: float
    positive_steps: int = 0
    resets: int = 0
    last_power: float = 0.0
    angular_velocities: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.velocities = np.asarray(self.velocities, dtype=float)
        if self.velocities.ndim != 2 or not np.all(np.isfinite(self.velocities)):
            raise ValueError("FIRE velocities must be a finite matrix")
        if self.angular_velocities is None:
            angular_dimension = 3 if self.velocities.shape[1] == 3 else 1
            self.angular_velocities = np.zeros(
                (self.velocities.shape[0], angular_dimension), dtype=float
            )
        else:
            self.angular_velocities = np.asarray(self.angular_velocities, dtype=float)
        if (
            self.angular_velocities.ndim != 2
            or self.angular_velocities.shape[0] != self.velocities.shape[0]
            or self.angular_velocities.shape[1]
            != (3 if self.velocities.shape[1] == 3 else 1)
            or not np.all(np.isfinite(self.angular_velocities))
        ):
            raise ValueError("FIRE angular velocities must be a compatible finite matrix")
        if self.dt <= 0.0 or not 0.0 < self.alpha <= 1.0:
            raise ValueError("invalid FIRE dt/alpha")

    @property
    def linear_velocities(self) -> np.ndarray:
        """Alias explícito conservado junto al nombre histórico ``velocities``."""

        return self.velocities


@dataclass(frozen=True)
class FireResult:
    particles: tuple[PlacedParticle, ...]
    evaluation: ContactEvaluation
    trace: DiagnosticTrace
    steps_used: int
    converged: bool
    reason: str
    resets: int
    accepted_rotations: int
    report: dict[str, Any]


def numerical_mobility(
    particles: Sequence[PlacedParticle], ratio_limit: float
) -> np.ndarray:
    """Movilidad inversa al volumen, normalizada respecto a la mediana poblacional."""

    if not particles:
        return np.empty(0)
    dimension = particles[0].dimension
    masses = np.asarray([max(float(item.diameter), _EPS) ** dimension for item in particles])
    mobility = np.median(masses) / masses
    bound = np.sqrt(ratio_limit)
    return np.clip(mobility, 1.0 / bound, bound)


def numerical_characteristic_lengths(
    particles: Sequence[PlacedParticle],
) -> np.ndarray:
    """Obtiene la escala del radio de giro usada por la mezcla FIRE generalizada."""

    return np.asarray(
        [max(float(item.diameter) / np.sqrt(10.0), _EPS) for item in particles],
        dtype=float,
    )


def numerical_angular_mobility(
    particles: Sequence[PlacedParticle], ratio_limit: float
) -> np.ndarray:
    """Inercia numérica inversa, normalizada respecto a la mediana poblacional.

    La inercia de densidad uniforme escala como la masa por la longitud al
    cuadrado. El sustituto escalar es isótropo deliberadamente: proporciona a
    FIRE un precondicionador estable sin asumir que un solo testigo SAT permite
    reconstruir un tensor de inercia completo.
    """

    if not particles:
        return np.empty(0)
    lengths = numerical_characteristic_lengths(particles)
    # Ambos precondicionadores se derivan de una movilidad traslacional acotada
    # para mantener exacta la relación de inercia numérica mu_r = mu_t / l^2.
    return numerical_mobility(particles, ratio_limit) / lengths**2


def update_fire_velocities(
    state: FireState,
    forces: np.ndarray,
    mobility: np.ndarray,
    settings: FireSettings,
    torques: np.ndarray | None = None,
    angular_mobility: np.ndarray | None = None,
    characteristic_lengths: np.ndarray | None = None,
) -> float:
    """Avanza y mezcla conjuntamente las velocidades generalizadas lineales y angulares."""

    force_values = np.asarray(forces, dtype=float)
    linear_mobility = np.asarray(mobility, dtype=float)
    if force_values.shape != state.velocities.shape:
        raise ValueError("FIRE forces must match linear velocities")
    if linear_mobility.shape != (len(state.velocities),) or np.any(
        linear_mobility <= 0.0
    ):
        raise ValueError("FIRE mobility must have one value per particle")
    if torques is None:
        torque_values = np.zeros_like(state.angular_velocities)
    else:
        torque_values = np.asarray(torques, dtype=float)
        if torque_values.ndim == 1 and state.angular_velocities.shape[1] == 1:
            torque_values = torque_values[:, None]
    if torque_values.shape != state.angular_velocities.shape:
        raise ValueError("FIRE torques must match angular velocities")
    if angular_mobility is None:
        angular_mobility_values = np.ones(len(state.velocities), dtype=float)
    else:
        angular_mobility_values = np.asarray(angular_mobility, dtype=float)
    if angular_mobility_values.shape != (len(state.velocities),) or np.any(
        angular_mobility_values <= 0.0
    ):
        raise ValueError("FIRE angular mobility must have one value per particle")
    if characteristic_lengths is None:
        length_values = np.ones(len(state.velocities), dtype=float)
    else:
        length_values = np.asarray(characteristic_lengths, dtype=float)
    if length_values.shape != (len(state.velocities),) or np.any(length_values <= 0.0):
        raise ValueError("FIRE characteristic lengths must be positive per particle")
    if not all(
        np.all(np.isfinite(value))
        for value in (
            force_values,
            linear_mobility,
            torque_values,
            angular_mobility_values,
            length_values,
        )
    ):
        raise ValueError("FIRE generalized forces and mobilities must be finite")

    linear_root_mobility = np.sqrt(linear_mobility)[:, None]
    angular_root_mobility = np.sqrt(angular_mobility_values)[:, None]
    linear_generalized_velocity = state.velocities / linear_root_mobility
    angular_generalized_velocity = (
        state.angular_velocities / angular_root_mobility
    )
    linear_generalized_force = force_values * linear_root_mobility
    angular_generalized_force = torque_values * angular_root_mobility
    linear_generalized_velocity += state.dt * linear_generalized_force
    angular_generalized_velocity += state.dt * angular_generalized_force
    state.velocities[:] = linear_generalized_velocity * linear_root_mobility
    state.angular_velocities[:] = (
        angular_generalized_velocity * angular_root_mobility
    )
    power = float(
        np.sum(state.velocities * force_values)
        + np.sum(state.angular_velocities * torque_values)
    )
    state.last_power = power
    if power > 0.0:
        state.positive_steps += 1
        velocity_norm = float(
            np.sqrt(
                np.sum(linear_generalized_velocity**2)
                + np.sum(angular_generalized_velocity**2)
            )
        )
        generalized_force_norm = float(
            np.sqrt(
                np.sum(linear_generalized_force**2)
                + np.sum(angular_generalized_force**2)
            )
        )
        if velocity_norm > _EPS and generalized_force_norm > _EPS:
            scale = velocity_norm / generalized_force_norm
            linear_generalized_velocity = (
                (1.0 - state.alpha) * linear_generalized_velocity
                + state.alpha * scale * linear_generalized_force
            )
            angular_generalized_velocity = (
                (1.0 - state.alpha) * angular_generalized_velocity
                + state.alpha * scale * angular_generalized_force
            )
            state.velocities[:] = linear_generalized_velocity * linear_root_mobility
            state.angular_velocities[:] = (
                angular_generalized_velocity * angular_root_mobility
            )
        if state.positive_steps > settings.positive_steps_before_growth:
            state.dt = min(state.dt * settings.f_inc, settings.dt_max)
            state.alpha *= settings.f_alpha
    else:
        state.positive_steps = 0
        state.dt = max(
            state.dt * settings.f_dec,
            settings.dt_initial * settings.dt_min_fraction,
        )
        state.alpha = settings.alpha_initial
        state.velocities.fill(0.0)
        state.angular_velocities.fill(0.0)
        state.resets += 1
    return power


def _wall_violation(
    particle: PlacedParticle, lower: np.ndarray, upper: np.ndarray
) -> float:
    minimum = np.min(particle.vertices, axis=0)
    maximum = np.max(particle.vertices, axis=0)
    return max(
        0.0,
        float(np.max(lower - minimum)),
        float(np.max(maximum - upper)),
    )


def rotate_within_box(
    particle: PlacedParticle,
    rotation_vector: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    max_rotation: float,
    tolerance: float = 0.0,
) -> tuple[PlacedParticle, np.ndarray]:
    """Aplica una rotación rígida acotada y la limita antes de cruzar una pared."""

    requested = np.asarray(rotation_vector, dtype=float)
    expected_shape = (3,) if particle.dimension == 3 else (1,)
    if requested.shape == () and particle.dimension == 2:
        requested = requested.reshape(1)
    if requested.shape != expected_shape or not np.all(np.isfinite(requested)):
        raise ValueError("rotation vector has the wrong dimension or is non-finite")
    norm = float(np.linalg.norm(requested))
    if not np.isfinite(max_rotation) or max_rotation <= 0.0:
        raise ValueError("max_rotation must be finite and positive")
    if norm <= _EPS:
        return particle, np.zeros_like(requested)
    bounded = requested * min(1.0, max_rotation / norm)
    bounded_angle = float(np.linalg.norm(bounded))
    axis = bounded / bounded_angle if particle.dimension == 3 else None

    def candidate(fraction: float) -> PlacedParticle:
        signed_angle = bounded_angle * fraction
        if particle.dimension == 2:
            signed_angle = float(bounded[0] * fraction)
        return rotate_particle(particle, axis, signed_angle)

    initial_violation = _wall_violation(particle, lower, upper)
    allowed_violation = max(initial_violation, tolerance) + tolerance
    full = candidate(1.0)
    if _wall_violation(full, lower, upper) <= allowed_violation:
        return full, bounded

    low, high = 0.0, 1.0
    best = particle
    for _ in range(32):
        midpoint = 0.5 * (low + high)
        trial = candidate(midpoint)
        if _wall_violation(trial, lower, upper) <= allowed_violation:
            low = midpoint
            best = trial
        else:
            high = midpoint
    if low <= _EPS:
        return particle, np.zeros_like(bounded)
    return best, bounded * low


def _evaluation_torques(
    evaluation: ContactEvaluation, shape: tuple[int, int]
) -> np.ndarray:
    """Lee evaluaciones con torque durante la transición del código de contacto."""

    values = np.asarray(getattr(evaluation, "torques", np.zeros(shape)), dtype=float)
    if values.ndim == 1 and shape[1] == 1:
        values = values[:, None]
    if values.shape != shape:
        return np.zeros(shape, dtype=float)
    return values


def _handoff_reached(
    evaluation: ContactEvaluation,
    contact_limit: int,
    energy_limit: float,
    penetration_limit: float,
) -> bool:
    return (
        evaluation.contact_count <= contact_limit
        and evaluation.energy <= energy_limit
        and evaluation.maximum_penetration <= penetration_limit
    )


def _metrics(
    step: int,
    evaluation: ContactEvaluation,
    state: FireState,
    accepted_rotations: int,
    stiffness: float,
) -> StepMetrics:
    return StepMetrics(
        phase="fire",
        step=step,
        contact_count=evaluation.contact_count,
        wall_contacts=evaluation.wall_contact_count,
        energy=evaluation.energy,
        maximum_penetration=evaluation.maximum_penetration,
        maximum_force=evaluation.maximum_force,
        maximum_torque=float(getattr(evaluation, "maximum_torque", 0.0)),
        dt=state.dt,
        alpha=state.alpha,
        power=state.last_power,
        fire_resets=state.resets,
        accepted_rotations=accepted_rotations,
        metadata={
            "sum_squared_penetration": 2.0 * evaluation.energy / stiffness,
            "maximum_angular_speed": (
                float(np.max(np.linalg.norm(state.angular_velocities, axis=1)))
                if len(state.angular_velocities)
                else 0.0
            )
        },
    )


def run_fire(
    particles: Sequence[PlacedParticle],
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    tolerance: float,
    clearance: float = 0.0,
    settings: FireSettings | None = None,
    rotation_settings: RotationSettings | None = None,
) -> FireResult:
    """Minimiza los contactos SAT y de pared blandos mediante movimientos simultáneos."""

    options = settings or FireSettings()
    rotations = rotation_settings or RotationSettings()
    population = list(particles)
    dimension = population[0].dimension if population else len(lower)
    state = FireState(
        np.zeros((len(population), dimension), dtype=float),
        options.dt_initial,
        options.alpha_initial,
        angular_velocities=np.zeros(
            (len(population), 3 if dimension == 3 else 1), dtype=float
        ),
    )
    joint_mobility_ratio = min(
        options.mobility_ratio_limit, options.angular_mobility_ratio_limit
    )
    mobility = numerical_mobility(population, joint_mobility_ratio)
    characteristic_lengths = numerical_characteristic_lengths(population)
    angular_mobility = mobility / characteristic_lengths**2
    evaluation = evaluate_contacts(
        population,
        lower,
        upper,
        tolerance=tolerance,
        clearance=clearance,
        stiffness=options.stiffness,
    )
    trace = DiagnosticTrace([_metrics(0, evaluation, state, 0, options.stiffness)])
    handoff_count = max(0, int(ceil(len(population) * options.switch_contact_fraction)))
    handoff_energy = max(
        0.5 * options.stiffness * tolerance**2,
        evaluation.energy * options.switch_energy_fraction,
    )
    handoff_penetration = max(
        tolerance,
        evaluation.maximum_penetration * options.switch_max_penetration_fraction,
    )
    if _handoff_reached(
        evaluation, handoff_count, handoff_energy, handoff_penetration
    ):
        reason = "exact_handoff_threshold"
        return FireResult(
            tuple(population),
            evaluation,
            trace,
            0,
            True,
            reason,
            0,
            0,
            {
                "reason": reason,
                "steps_used": 0,
                "handoff_contact_count": handoff_count,
                "handoff_energy": handoff_energy,
                "handoff_sum_squared_penetration": (
                    2.0 * handoff_energy / options.stiffness
                ),
                "handoff_maximum_penetration": handoff_penetration,
                "initial_energy": evaluation.energy,
                "final_energy": evaluation.energy,
                "initial_contact_count": evaluation.contact_count,
                "initial_sum_squared_penetration": (
                    2.0 * evaluation.energy / options.stiffness
                ),
                "initial_maximum_penetration": evaluation.maximum_penetration,
                "final_contact_count": evaluation.contact_count,
                "final_sum_squared_penetration": (
                    2.0 * evaluation.energy / options.stiffness
                ),
                "final_maximum_penetration": evaluation.maximum_penetration,
                "handoff_checks": {
                    "contacts": evaluation.contact_count <= handoff_count,
                    "sum_squared_penetration": evaluation.energy <= handoff_energy,
                    "maximum_penetration": (
                        evaluation.maximum_penetration <= handoff_penetration
                    ),
                    "joint": True,
                },
                "contact_count_history": [evaluation.contact_count],
                "energy_history": [evaluation.energy],
                "sum_squared_penetration_history": [
                    2.0 * evaluation.energy / options.stiffness
                ],
                "maximum_penetration_history": [evaluation.maximum_penetration],
                "joint_progress_reason": "exact_handoff_threshold",
            },
        )

    initial_metric = (
        evaluation.contact_count,
        evaluation.energy,
        evaluation.maximum_penetration,
    )
    plateau_history = [initial_metric]
    metric_history = [initial_metric]
    joint_assessments: list[dict[str, Any]] = []
    joint_progress_reason = "insufficient_history"
    accepted_rotations = 0
    angular_steps = 0
    rotation_attempts = 0
    rotation_angle = rotations.initial_angle
    reason = "step_budget_exhausted"
    steps_used = 0
    for step in range(1, options.max_steps + 1):
        steps_used = step
        torques = _evaluation_torques(evaluation, state.angular_velocities.shape)
        update_fire_velocities(
            state,
            evaluation.forces,
            mobility,
            options,
            torques,
            angular_mobility,
            characteristic_lengths,
        )
        displacement = state.dt * state.velocities
        norms = np.linalg.norm(displacement, axis=1)
        limits = options.max_displacement_fraction * np.asarray(
            [float(item.diameter) for item in population]
        )
        scales = np.minimum(1.0, limits / np.maximum(norms, _EPS))
        displacement *= scales[:, None]
        for index, particle in enumerate(population):
            population[index], applied = translate_within_box(
                particle, displacement[index], lower, upper
            )
            # Se proyecta el momento sobre el desplazamiento realmente aplicado
            # tras imponer el límite del paso y la restricción de pared.
            state.velocities[index] = applied / state.dt

        rotation_vectors = state.dt * state.angular_velocities
        for index, particle in enumerate(population):
            population[index], applied_rotation = rotate_within_box(
                particle,
                rotation_vectors[index],
                lower,
                upper,
                max_rotation=options.max_rotation_per_step,
                tolerance=tolerance,
            )
            if float(np.linalg.norm(applied_rotation)) > _EPS:
                angular_steps += 1
            state.angular_velocities[index] = applied_rotation / state.dt

        evaluation = evaluate_contacts(
            population,
            lower,
            upper,
            tolerance=tolerance,
            clearance=clearance,
            stiffness=options.stiffness,
        )
        current_metric = (
            evaluation.contact_count,
            evaluation.energy,
            evaluation.maximum_penetration,
        )
        plateau_history.append(current_metric)
        rotated_this_step = 0
        assessment = assess_joint_progress(
            plateau_history,
            window=rotations.plateau_window,
            relative_improvement=rotations.plateau_relative_improvement,
        )
        if assessment.reason != "insufficient_history":
            joint_progress_reason = assessment.reason
        if assessment.plateau and evaluation.contact_count:
            joint_assessments.append(
                {"step": step, **json_safe(assessment)}
            )
            search = deterministic_rotation_search(
                population,
                evaluation,
                lower,
                upper,
                angle=rotation_angle,
                tolerance=tolerance,
                clearance=clearance,
                stiffness=options.stiffness,
                settings=rotations,
            )
            rotation_attempts += search.attempted_count
            if search.accepted_count:
                population = list(search.particles)
                accepted_rotations += search.accepted_count
                rotated_this_step = search.accepted_count
                state.velocities.fill(0.0)
                state.angular_velocities.fill(0.0)
                state.dt = options.dt_initial
                state.alpha = options.alpha_initial
                state.positive_steps = 0
                state.resets += 1
                evaluation = evaluate_contacts(
                    population,
                    lower,
                    upper,
                    tolerance=tolerance,
                    clearance=clearance,
                    stiffness=options.stiffness,
                )
                plateau_history = [
                    (
                        evaluation.contact_count,
                        evaluation.energy,
                        evaluation.maximum_penetration,
                    )
                ]
                rotation_angle = rotations.initial_angle
            else:
                rotation_angle = max(rotations.minimum_angle, 0.5 * rotation_angle)
                plateau_history = plateau_history[-rotations.plateau_window + 1 :]

        metric_history.append(
            (
                evaluation.contact_count,
                evaluation.energy,
                evaluation.maximum_penetration,
            )
        )

        if (
            step % options.trace_interval == 0
            or rotated_this_step
            or _handoff_reached(
                evaluation, handoff_count, handoff_energy, handoff_penetration
            )
            or step == options.max_steps
        ):
            trace.append(
                _metrics(
                    step,
                    evaluation,
                    state,
                    accepted_rotations,
                    options.stiffness,
                )
            )
        if _handoff_reached(
            evaluation, handoff_count, handoff_energy, handoff_penetration
        ):
            reason = "exact_handoff_threshold"
            break
        if (
            not np.isfinite(evaluation.energy)
            or not np.all(np.isfinite(state.velocities))
            or not np.all(np.isfinite(state.angular_velocities))
        ):
            reason = "non_finite_state"
            break

    converged = _handoff_reached(
        evaluation, handoff_count, handoff_energy, handoff_penetration
    )
    report = {
        "reason": reason,
        "steps_used": steps_used,
        "handoff_contact_count": handoff_count,
        "handoff_energy": handoff_energy,
        "handoff_sum_squared_penetration": 2.0 * handoff_energy / options.stiffness,
        "handoff_maximum_penetration": handoff_penetration,
        "initial_energy": trace.records[0].energy,
        "initial_contact_count": metric_history[0][0],
        "initial_sum_squared_penetration": (
            2.0 * metric_history[0][1] / options.stiffness
        ),
        "initial_maximum_penetration": metric_history[0][2],
        "final_energy": evaluation.energy,
        "final_contact_count": evaluation.contact_count,
        "final_sum_squared_penetration": (
            2.0 * evaluation.energy / options.stiffness
        ),
        "final_maximum_penetration": evaluation.maximum_penetration,
        "maximum_penetration": evaluation.maximum_penetration,
        "maximum_torque": float(getattr(evaluation, "maximum_torque", 0.0)),
        "fire_resets": state.resets,
        "accepted_rotations": accepted_rotations,
        "angular_steps": angular_steps,
        "applied_particle_rotations": angular_steps,
        "rotation_attempts": rotation_attempts,
        "final_rotation_angle": rotation_angle,
        "contact_count_history": [item[0] for item in metric_history],
        "energy_history": [item[1] for item in metric_history],
        "sum_squared_penetration_history": [
            2.0 * item[1] / options.stiffness for item in metric_history
        ],
        "maximum_penetration_history": [item[2] for item in metric_history],
        "joint_progress_reason": joint_progress_reason,
        "joint_assessments": joint_assessments,
        "handoff_checks": {
            "contacts": evaluation.contact_count <= handoff_count,
            "sum_squared_penetration": evaluation.energy <= handoff_energy,
            "maximum_penetration": (
                evaluation.maximum_penetration <= handoff_penetration
            ),
            "joint": converged,
        },
        "trace": trace.as_list(),
    }
    return FireResult(
        tuple(population),
        evaluation,
        trace,
        steps_used,
        converged,
        reason,
        state.resets,
        accepted_rotations,
        report,
    )


__all__ = [
    "FireResult",
    "FireState",
    "numerical_characteristic_lengths",
    "numerical_angular_mobility",
    "numerical_mobility",
    "rotate_within_box",
    "run_fire",
    "update_fire_velocities",
]
