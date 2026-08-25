"""Planificacion determinista de objetivos y estado de continuacion Laguerre.

Este modulo no conoce la CLI ni ejecuta Neper.  Mantiene aisladas las
invariantes matematicas del solver de contenedores para que la orquestacion
pueda reanudarse y probarse sin herramientas externas.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Mapping, Optional, Sequence, Tuple


class ContainerSolverError(ValueError):
    """La configuracion de objetivos o continuacion no es admisible."""


@dataclass(frozen=True)
class ContainerTargetPlan:
    """Objetivos estricto y balanceado para una continuacion homotopica."""

    strict_targets: Tuple[float, ...]
    balanced_targets: Tuple[float, ...]
    gamma: float
    tau: float
    maximum_nominal_scale: float


@dataclass(frozen=True)
class ContinuationStage:
    """Registro estable de una etapa intentada por el pipeline."""

    stage_id: int
    lambda_value: float
    delta_lambda: float
    target_file: str
    source_tessellation: Optional[str]
    seed: int
    admissible: bool
    failure_reason: Optional[str]


@dataclass(frozen=True)
class ContinuationProgress:
    """Estado minimo necesario para decidir el siguiente valor de lambda."""

    lambda_value: float
    delta_lambda: float

    def accepted(self, *, maximum_step: float = 0.20) -> "ContinuationProgress":
        _validate_step(maximum_step, "maximum_step")
        trial = min(1.0, self.lambda_value + self.delta_lambda)
        return ContinuationProgress(
            lambda_value=trial,
            delta_lambda=min(self.delta_lambda * 1.5, maximum_step),
        )

    def rejected(self) -> "ContinuationProgress":
        return ContinuationProgress(
            lambda_value=self.lambda_value,
            delta_lambda=self.delta_lambda / 2.0,
        )

    def next_lambda(self) -> float:
        return min(1.0, self.lambda_value + self.delta_lambda)


def _positive_finite_tuple(
    values: Sequence[float], name: str
) -> Tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if not result:
        raise ContainerSolverError(f"{name} no puede estar vacio")
    if not all(math.isfinite(value) and value > 0.0 for value in result):
        raise ContainerSolverError(
            f"{name} debe contener solo valores finitos y positivos"
        )
    return result


def _validate_step(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ContainerSolverError(f"{name} debe ser finito y positivo")


def build_container_target_plan(
    particle_measures: Sequence[float],
    strict_targets: Sequence[float],
    *,
    domain_measure: float,
    spatial_dimension: int,
    maximum_nominal_scale: float = 0.95,
) -> ContainerTargetPlan:
    """Construye ``max(gamma * P_i, tau)`` mediante biseccion determinista.

    ``gamma = 1 / maximum_nominal_scale**D`` fija la holgura de las
    particulas que quedan por encima del piso comun ``tau``.  Tanto el extremo
    balanceado como el estricto suman exactamente la medida del dominio dentro
    de precision de punto flotante.
    """

    particles = _positive_finite_tuple(particle_measures, "particle_measures")
    strict = _positive_finite_tuple(strict_targets, "strict_targets")
    if len(particles) != len(strict):
        raise ContainerSolverError(
            "particle_measures y strict_targets deben tener la misma longitud"
        )
    if spatial_dimension not in (2, 3):
        raise ContainerSolverError("spatial_dimension debe ser 2 o 3")
    if not math.isfinite(domain_measure) or domain_measure <= 0.0:
        raise ContainerSolverError("domain_measure debe ser finita y positiva")
    if not math.isfinite(maximum_nominal_scale) or not (
        0.0 < maximum_nominal_scale < 1.0
    ):
        raise ContainerSolverError(
            "maximum_nominal_scale debe pertenecer al intervalo (0, 1)"
        )
    if not math.isclose(
        math.fsum(strict), domain_measure, rel_tol=1.0e-12, abs_tol=1.0e-15
    ):
        raise ContainerSolverError(
            "los objetivos estrictos no suman la medida del dominio"
        )
    if not all(target > particle for target, particle in zip(strict, particles)):
        raise ContainerSolverError(
            "cada objetivo estricto debe ser mayor que su particula"
        )

    gamma = 1.0 / maximum_nominal_scale**spatial_dimension
    lower = tuple(gamma * particle for particle in particles)
    lower_sum = math.fsum(lower)
    if lower_sum > domain_measure and not math.isclose(
        lower_sum, domain_measure, rel_tol=1.0e-12, abs_tol=1.0e-15
    ):
        raise ContainerSolverError(
            "maximum_nominal_scale exige mas medida que el dominio; "
            "aumente el factor maximo balanceado"
        )

    if math.isclose(
        lower_sum, domain_measure, rel_tol=1.0e-15, abs_tol=1.0e-18
    ):
        tau = min(lower)
        balanced = lower
    else:
        low = 0.0
        high = domain_measure
        for _ in range(256):
            middle = (low + high) / 2.0
            total = math.fsum(max(value, middle) for value in lower)
            if total < domain_measure:
                low = middle
            else:
                high = middle
        tau = (low + high) / 2.0
        balanced_list = [max(value, tau) for value in lower]
        # La correccion, del orden de unos pocos ulps, conserva la forma de
        # water-filling y hace estable la suma serializada.
        residual = domain_measure - math.fsum(balanced_list)
        floor_indices = [
            index
            for index, value in enumerate(lower)
            if value <= tau
        ]
        correction_index = floor_indices[0] if floor_indices else 0
        balanced_list[correction_index] += residual
        balanced = tuple(balanced_list)

    if not all(value > particle for value, particle in zip(balanced, particles)):
        raise ContainerSolverError(
            "la inicializacion balanceada no conserva contencion nominal"
        )
    if not math.isclose(
        math.fsum(balanced), domain_measure, rel_tol=1.0e-12, abs_tol=1.0e-15
    ):
        raise ContainerSolverError(
            "la inicializacion balanceada no suma la medida del dominio"
        )
    return ContainerTargetPlan(
        strict_targets=strict,
        balanced_targets=balanced,
        gamma=gamma,
        tau=tau,
        maximum_nominal_scale=maximum_nominal_scale,
    )


def interpolate_container_targets(
    target_plan: ContainerTargetPlan, lambda_value: float
) -> Tuple[float, ...]:
    """Interpola objetivos preservando exactamente los extremos 0 y 1."""

    if not math.isfinite(lambda_value) or not 0.0 <= lambda_value <= 1.0:
        raise ContainerSolverError("lambda_value debe pertenecer a [0, 1]")
    if lambda_value == 0.0:
        return target_plan.balanced_targets
    if lambda_value == 1.0:
        return target_plan.strict_targets
    return tuple(
        (1.0 - lambda_value) * balanced + lambda_value * strict
        for balanced, strict in zip(
            target_plan.balanced_targets, target_plan.strict_targets
        )
    )


def targets_in_neper_entity_order(
    logical_targets: Sequence[float],
    neper_entity_to_particle: Mapping[int, int],
) -> Tuple[float, ...]:
    """Convierte objetivos por ``particle_id`` al orden interno de Neper."""

    targets = _positive_finite_tuple(logical_targets, "logical_targets")
    expected_entities = set(range(1, len(targets) + 1))
    entities = set(int(value) for value in neper_entity_to_particle)
    if entities != expected_entities:
        raise ContainerSolverError(
            "el mapa de entidades Neper debe cubrir exactamente 1..N"
        )
    particles = tuple(
        int(neper_entity_to_particle[entity_id])
        for entity_id in range(1, len(targets) + 1)
    )
    if set(particles) != expected_entities:
        raise ContainerSolverError(
            "el mapa de entidades Neper debe ser una permutacion de particle_id"
        )
    return tuple(targets[particle_id - 1] for particle_id in particles)


def write_target_file(path: Path, targets: Sequence[float]) -> None:
    """Escribe un objetivo por entidad, con precision suficiente para Neper."""

    values = _positive_finite_tuple(targets, "targets")
    path.write_text(
        "".join(f"{value:.17g}\n" for value in values), encoding="utf-8"
    )


__all__ = [
    "ContainerSolverError",
    "ContainerTargetPlan",
    "ContinuationProgress",
    "ContinuationStage",
    "build_container_target_plan",
    "interpolate_container_targets",
    "targets_in_neper_entity_order",
    "write_target_file",
]
