"""Proyección SAT exacta, reinserción local acotada y aceptación independiente."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Sequence

import numpy as np

from ..placement import (
    PlacedParticle,
    _penetration_axis as _placement_penetration_axis,
    _project_pair_apart as _placement_project_pair_apart,
    sat_overlap,
)
from ..shape_generation import polygon_area, polyhedron_volume
from .base import ExactFinishSettings
from .blue_noise import halton_point
from .contact import (
    ContactEvaluation,
    candidate_pairs,
    clamp_particle_to_box,
    evaluate_contacts,
    local_energy_for_candidate,
    translate_particle,
)
from .diagnostics import DiagnosticTrace, StepMetrics


@dataclass(frozen=True)
class IndependentValidation:
    valid: bool
    overlap_pairs: tuple[tuple[int, int], ...]
    outside_indices: tuple[int, ...]
    non_finite_indices: tuple[int, ...]
    report: dict[str, Any]


@dataclass(frozen=True)
class ExactFinishResult:
    particles: tuple[PlacedParticle, ...]
    success: bool
    sweeps_used: int
    validation: IndependentValidation
    trace: DiagnosticTrace
    report: dict[str, Any]


def independent_validate_exact(
    particles: Sequence[PlacedParticle],
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    tolerance: float,
    clearance: float = 0.0,
) -> IndependentValidation:
    """Reconstruye los ejes SAT desde los vértices y valida cada puerta de aceptación."""

    outside: list[int] = []
    non_finite: list[int] = []
    invalid_orientation: list[int] = []
    inconsistent_measure: list[int] = []
    for index, particle in enumerate(particles):
        vertices = np.asarray(particle.vertices, dtype=float)
        center = np.asarray(particle.center, dtype=float)
        orientation = np.asarray(particle.orientation, dtype=float)
        if (
            not np.all(np.isfinite(vertices))
            or center.shape != (particle.dimension,)
            or not np.all(np.isfinite(center))
            or not np.all(np.isfinite(orientation))
        ):
            non_finite.append(index)
        if particle.dimension == 3:
            if (
                orientation.shape != (3, 3)
                or not np.allclose(
                    orientation.T @ orientation,
                    np.eye(3),
                    rtol=1.0e-10,
                    atol=1.0e-10,
                )
                or not np.isclose(np.linalg.det(orientation), 1.0, rtol=1.0e-10, atol=1.0e-10)
            ):
                invalid_orientation.append(index)
        elif orientation.shape != ():
            invalid_orientation.append(index)
        try:
            actual_measure = (
                polygon_area(vertices)
                if particle.dimension == 2
                else polyhedron_volume(vertices, particle.facets)
            )
        except (TypeError, ValueError, FloatingPointError):
            actual_measure = float("nan")
        stored_measure = float(particle.measure)
        if (
            not np.isfinite(actual_measure)
            or not np.isfinite(stored_measure)
            or actual_measure <= 0.0
            or not np.isclose(
                actual_measure,
                stored_measure,
                rtol=1.0e-9,
                atol=max(tolerance, 1.0e-12),
            )
        ):
            inconsistent_measure.append(index)
        if np.any(vertices < lower + clearance - tolerance) or np.any(
            vertices > upper - clearance + tolerance
        ):
            outside.append(index)

    minimums = np.asarray([np.min(particle.vertices, axis=0) for particle in particles])
    maximums = np.asarray([np.max(particle.vertices, axis=0) for particle in particles])
    # Se reconstruye una sola vez una caché SAT exclusiva para validación a
    # partir de vértices y caras. Es independiente de las cachés transformadas
    # por el solucionador y evita reconstruir los mismos datos por cada par.
    rebuilt: list[PlacedParticle | None] = []
    invalid = set(non_finite)
    for index, particle in enumerate(particles):
        if index in invalid:
            rebuilt.append(None)
            continue
        rebuilt.append(
            PlacedParticle(
                particle_id=particle.particle_id,
                class_id=particle.class_id,
                size_bin=particle.size_bin,
                diameter=particle.diameter,
                target_measure=particle.target_measure,
                elongated=particle.elongated,
                target_aspect_ratio=particle.target_aspect_ratio,
                center=particle.center,
                orientation=particle.orientation,
                vertices=particle.vertices,
                facets=particle.facets,
                aspect_ratio=particle.aspect_ratio,
                measure=particle.measure,
            )
        )

    overlap_pairs: list[tuple[int, int]] = []
    # La enumeración permanece deliberadamente separada de la fase amplia.
    for first, second in combinations(range(len(particles)), 2):
        if first in invalid or second in invalid:
            continue
        if np.any(maximums[first] + clearance + tolerance < minimums[second]):
            continue
        if np.any(maximums[second] + clearance + tolerance < minimums[first]):
            continue
        if sat_overlap(
            rebuilt[first],
            rebuilt[second],
            tolerance=tolerance,
            clearance=clearance,
        ):
            overlap_pairs.append((first, second))
    report = {
        "valid": not overlap_pairs
        and not outside
        and not non_finite
        and not invalid_orientation
        and not inconsistent_measure,
        "particle_count": len(particles),
        "overlap_count": len(overlap_pairs),
        "overlap_pairs": overlap_pairs,
        "outside_count": len(outside),
        "outside_indices": outside,
        "non_finite_indices": non_finite,
        "invalid_orientation_indices": invalid_orientation,
        "inconsistent_measure_indices": inconsistent_measure,
        "independent_sat_rebuild": True,
        "independent_sat_cache_rebuilt_from_raw": True,
        "independent_pair_enumeration": "all_combinations",
    }
    return IndependentValidation(
        bool(report["valid"]),
        tuple(overlap_pairs),
        tuple(outside),
        tuple(non_finite),
        report,
    )


def validation_from_known_contacts(
    particles: Sequence[PlacedParticle], evaluation: ContactEvaluation
) -> IndependentValidation:
    """Devuelve un resultado inválido explícito sin recorrer todos los pares."""

    if evaluation.contact_count == 0:
        raise ValueError("known-contact validation requires at least one contact")
    overlap_pairs = tuple(
        sorted(
            {
                (contact.first, int(contact.second))
                for contact in evaluation.particle_contacts
                if contact.second is not None
            }
        )
    )
    outside = tuple(
        sorted({contact.first for contact in evaluation.contacts if contact.second is None})
    )
    report = {
        "valid": False,
        "particle_count": len(particles),
        "overlap_count": len(overlap_pairs),
        "overlap_pairs": list(overlap_pairs),
        "outside_count": len(outside),
        "outside_indices": list(outside),
        "non_finite_indices": [],
        "invalid_orientation_indices": [],
        "inconsistent_measure_indices": [],
        "independent_sat_rebuild": False,
        "skip_reason": "known residual contacts make terminal acceptance impossible",
    }
    return IndependentValidation(False, overlap_pairs, outside, (), report)


def _local_reinsert(
    particles: Sequence[PlacedParticle],
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    sweep: int,
    tolerance: float,
    clearance: float,
    settings: ExactFinishSettings,
) -> tuple[list[PlacedParticle], dict[str, Any]]:
    population = list(particles)
    evaluation = evaluate_contacts(
        population,
        lower,
        upper,
        tolerance=tolerance,
        clearance=clearance,
    )
    involved = sorted(
        {
            endpoint
            for contact in evaluation.particle_contacts
            for endpoint in (contact.first, int(contact.second))
        },
        key=lambda index: (-float(evaluation.local_energy[index]), index),
    )
    if not involved or len(evaluation.particle_contacts) > settings.max_local_contacts:
        return population, {
            "attempted": False,
            "accepted": False,
            "reason": "contact_network_too_large_or_empty",
        }
    aabb_minimums = np.asarray(
        [np.min(particle.vertices, axis=0) for particle in population], dtype=float
    )
    aabb_maximums = np.asarray(
        [np.max(particle.vertices, axis=0) for particle in population], dtype=float
    )
    attempts = 0
    for index in involved:
        current = population[index]
        local_min = np.min(current.vertices - current.center, axis=0)
        local_max = np.max(current.vertices - current.center, axis=0)
        feasible_lower = lower + clearance - local_min
        feasible_upper = upper - clearance - local_max
        if np.any(feasible_upper < feasible_lower):
            continue
        radius = settings.reinsertion_radius_diameters * float(current.diameter)
        for candidate_number in range(1, settings.reinsertion_candidates + 1):
            attempts += 1
            unit = halton_point(
                sweep * max(1, settings.reinsertion_candidates) + candidate_number,
                current.dimension,
            )
            offset = (2.0 * unit - 1.0) * radius
            proposed_center = np.minimum(
                np.maximum(current.center + offset, feasible_lower), feasible_upper
            )
            candidate = translate_particle(current, proposed_center - current.center)
            energy, count, maximum = local_energy_for_candidate(
                index,
                candidate,
                population,
                lower,
                upper,
                tolerance=tolerance,
                clearance=clearance,
                aabb_minimums=aabb_minimums,
                aabb_maximums=aabb_maximums,
            )
            if count == 0 and energy == 0.0 and maximum == 0.0:
                population[index] = candidate
                return population, {
                    "attempted": True,
                    "accepted": True,
                    "particle_index": index,
                    "particle_id": current.particle_id,
                    "attempts": attempts,
                    "candidate_number": candidate_number,
                }
    return population, {
        "attempted": True,
        "accepted": False,
        "attempts": attempts,
        "involved_indices": involved,
        "reason": "candidate_budget_exhausted",
    }


def finish_exact(
    particles: Sequence[PlacedParticle],
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    tolerance: float,
    clearance: float = 0.0,
    settings: ExactFinishSettings | None = None,
) -> ExactFinishResult:
    """Resuelve contactos residuales y exige después la aceptación SAT independiente."""

    options = settings or ExactFinishSettings()
    population: list[PlacedParticle] = []
    for particle in particles:
        contained, _ = clamp_particle_to_box(particle, lower + clearance, upper - clearance)
        population.append(contained)
    evaluation = evaluate_contacts(
        population,
        lower,
        upper,
        tolerance=tolerance,
        clearance=clearance,
    )
    trace = DiagnosticTrace(
        [
            StepMetrics(
                phase="exact_finish",
                step=0,
                contact_count=evaluation.contact_count,
                wall_contacts=evaluation.wall_contact_count,
                energy=evaluation.energy,
                maximum_penetration=evaluation.maximum_penetration,
                maximum_force=evaluation.maximum_force,
            )
        ]
    )
    best_plateau_evaluation = evaluation
    last_progress_sweep = 0
    reinsertion_reports: list[dict[str, Any]] = []
    sweeps_used = 0
    reason = "already_separated" if evaluation.contact_count == 0 else "sweep_budget_exhausted"
    for sweep in range(1, options.max_sweeps + 1):
        if evaluation.contact_count == 0:
            break
        sweeps_used = sweep
        pairs = list(candidate_pairs(population, tolerance, clearance))
        if sweep % 2 == 0:
            pairs.reverse()
        for first_index, second_index in pairs:
            first = population[first_index]
            second = population[second_index]
            penetration = _placement_penetration_axis(first, second, tolerance, clearance)
            if penetration is None:
                continue
            axis, depth = penetration
            distance = depth * (1.0 + options.projection_overshoot) + tolerance
            moved_first, moved_second, _ = _placement_project_pair_apart(
                first,
                second,
                axis,
                distance,
                lower + clearance,
                upper - clearance,
            )
            population[first_index] = moved_first
            population[second_index] = moved_second

        evaluation = evaluate_contacts(
            population,
            lower,
            upper,
            tolerance=tolerance,
            clearance=clearance,
        )
        energy_tolerance = max(
            tolerance**2,
            128.0
            * np.finfo(float).eps
            * max(1.0, abs(best_plateau_evaluation.energy), abs(evaluation.energy)),
        )
        penetration_tolerance = max(
            tolerance,
            128.0
            * np.finfo(float).eps
            * max(
                1.0,
                abs(best_plateau_evaluation.maximum_penetration),
                abs(evaluation.maximum_penetration),
            ),
        )
        count_improved = evaluation.contact_count < best_plateau_evaluation.contact_count
        count_preserved = evaluation.contact_count == best_plateau_evaluation.contact_count
        energy_improved = evaluation.energy < (
            best_plateau_evaluation.energy - energy_tolerance
        )
        energy_not_worse = evaluation.energy <= (
            best_plateau_evaluation.energy + energy_tolerance
        )
        penetration_improved = evaluation.maximum_penetration < (
            best_plateau_evaluation.maximum_penetration - penetration_tolerance
        )
        if count_improved or (
            count_preserved
            and (energy_improved or (energy_not_worse and penetration_improved))
        ):
            best_plateau_evaluation = evaluation
            last_progress_sweep = sweep
        plateau = sweep - last_progress_sweep >= options.plateau_window
        plateau_stalled = False
        if plateau and len(evaluation.particle_contacts) <= options.max_local_contacts:
            population, reinsertion = _local_reinsert(
                population,
                lower,
                upper,
                sweep=sweep,
                tolerance=tolerance,
                clearance=clearance,
                settings=options,
            )
            reinsertion_reports.append(reinsertion)
            if reinsertion.get("accepted"):
                evaluation = evaluate_contacts(
                    population,
                    lower,
                    upper,
                    tolerance=tolerance,
                    clearance=clearance,
                )
                best_plateau_evaluation = evaluation
                last_progress_sweep = sweep
            else:
                plateau_stalled = True
        elif plateau:
            # Con demasiados contactos no se intenta reinserción local. Seguir
            # hasta max_sweeps repetía exactamente el mismo proyector aunque la
            # ventana ya demostraba que no había reducido el residual. Se cede
            # el control al siguiente SQP del alternador sin aceptar la pose.
            plateau_stalled = True
        if (
            sweep % options.trace_interval == 0
            or evaluation.contact_count == 0
            or sweep == options.max_sweeps
            or plateau_stalled
        ):
            trace.append(
                StepMetrics(
                    phase="exact_finish",
                    step=sweep,
                    contact_count=evaluation.contact_count,
                    wall_contacts=evaluation.wall_contact_count,
                    energy=evaluation.energy,
                    maximum_penetration=evaluation.maximum_penetration,
                    maximum_force=evaluation.maximum_force,
                    metadata={"reinsertion_count": len(reinsertion_reports)},
                )
            )
        if evaluation.contact_count == 0:
            reason = "resolved"
            break
        if plateau_stalled:
            reason = "contact_plateau"
            break

    validation = (
        independent_validate_exact(
            population,
            lower,
            upper,
            tolerance=tolerance,
            clearance=clearance,
        )
        if evaluation.contact_count == 0
        else validation_from_known_contacts(population, evaluation)
    )
    success = evaluation.contact_count == 0 and validation.valid
    if evaluation.contact_count == 0 and not validation.valid:
        reason = "independent_validation_failed"
    report = {
        "success": success,
        "reason": reason,
        "sweeps_used": sweeps_used,
        "initial_contacts": trace.records[0].contact_count,
        "final_contacts": evaluation.contact_count,
        "final_energy": evaluation.energy,
        "sum_delta": float(sum(contact.depth for contact in evaluation.contacts)),
        "sum_delta_squared": float(sum(contact.depth**2 for contact in evaluation.contacts)),
        "maximum_penetration": evaluation.maximum_penetration,
        "wall_violations": evaluation.wall_contact_count,
        "reinsertions": reinsertion_reports,
        "validation": validation.report,
        "trace": trace.as_list(),
    }
    return ExactFinishResult(tuple(population), success, sweeps_used, validation, trace, report)


__all__ = [
    "ExactFinishResult",
    "IndependentValidation",
    "finish_exact",
    "independent_validate_exact",
    "validation_from_known_contacts",
]
