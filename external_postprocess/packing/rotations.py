"""Rotaciones locales deterministas para escapar de mesetas traslacionales."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from ..placement import PlacedParticle
from .base import RotationSettings
from .contact import ContactEvaluation, local_energy_for_candidate


_EPS = 64.0 * np.finfo(float).eps


@dataclass(frozen=True)
class RotationSearchResult:
    particles: tuple[PlacedParticle, ...]
    accepted_count: int
    attempted_count: int
    accepted_indices: tuple[int, ...]
    energy_before: float
    energy_after: float
    angle: float
    report: dict[str, Any]


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    direction = np.asarray(axis, dtype=float)
    norm = float(np.linalg.norm(direction))
    if norm <= _EPS:
        raise ValueError("rotation axis cannot be zero")
    x, y, z = direction / norm
    cosine, sine = float(np.cos(angle)), float(np.sin(angle))
    one_minus = 1.0 - cosine
    return np.array(
        [
            [cosine + x * x * one_minus, x * y * one_minus - z * sine, x * z * one_minus + y * sine],
            [y * x * one_minus + z * sine, cosine + y * y * one_minus, y * z * one_minus - x * sine],
            [z * x * one_minus - y * sine, z * y * one_minus + x * sine, cosine + z * z * one_minus],
        ],
        dtype=float,
    )


def rotate_particle(
    particle: PlacedParticle, axis: np.ndarray | None, angle: float
) -> PlacedParticle:
    """Rota rígidamente respecto al centro almacenado y conserva volumen y forma."""

    if particle.dimension == 2:
        cosine, sine = float(np.cos(angle)), float(np.sin(angle))
        rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=float)
        orientation: float | np.ndarray = float(particle.orientation) + angle
    elif particle.dimension == 3:
        if axis is None:
            raise ValueError("3-D rotation requires an axis")
        rotation = _rodrigues(axis, angle)
        orientation_value = rotation @ np.asarray(particle.orientation, dtype=float)
        # Rodrigues conserva analíticamente la ortogonalidad. Solo se calcula
        # una SVD cuando el redondeo acumulado es medible; hacerlo para cada
        # partícula en cada paso FIRE dominaría el costo de ejecuciones 3D reales.
        drift = float(
            np.linalg.norm(orientation_value.T @ orientation_value - np.eye(3))
        )
        if drift > 1.0e-10 or np.linalg.det(orientation_value) <= 0.0:
            left, _, right = np.linalg.svd(orientation_value)
            orientation = left @ right
            if np.linalg.det(orientation) < 0.0:
                left[:, -1] *= -1.0
                orientation = left @ right
        else:
            orientation = orientation_value
    else:
        raise ValueError("rotation supports only 2-D and 3-D particles")
    vertices = (particle.vertices - particle.center) @ rotation.T + particle.center
    sat_center = (
        (particle._sat_center - particle.center) @ rotation.T + particle.center
    )
    sat_face_axes = particle._sat_face_axes @ rotation.T
    sat_edge_vectors = particle._sat_edge_vectors @ rotation.T
    return PlacedParticle(
        particle_id=particle.particle_id,
        class_id=particle.class_id,
        size_bin=particle.size_bin,
        diameter=particle.diameter,
        target_measure=particle.target_measure,
        elongated=particle.elongated,
        target_aspect_ratio=particle.target_aspect_ratio,
        center=particle.center,
        orientation=orientation,
        vertices=vertices,
        facets=particle.facets,
        aspect_ratio=particle.aspect_ratio,
        measure=particle.measure,
        _sat_center=sat_center,
        _sat_radius=particle._sat_radius,
        _sat_face_axes=sat_face_axes,
        _sat_edge_vectors=sat_edge_vectors,
    )


def _distinct_axes(particle: PlacedParticle) -> tuple[np.ndarray | None, ...]:
    if particle.dimension == 2:
        return (None,)
    candidates = [*np.eye(3)]
    orientation = np.asarray(particle.orientation, dtype=float)
    candidates.extend(orientation[:, axis] for axis in range(3))
    unique: list[np.ndarray] = []
    for candidate in candidates:
        direction = np.array(candidate, dtype=float, copy=True)
        direction /= np.linalg.norm(direction)
        if any(abs(float(np.dot(direction, existing))) >= 1.0 - 1.0e-12 for existing in unique):
            continue
        unique.append(direction)
    return tuple(unique)


def plateau_detected(
    energy_history: Sequence[float], settings: RotationSettings
) -> bool:
    if len(energy_history) < settings.plateau_window:
        return False
    first = float(energy_history[-settings.plateau_window])
    last = float(energy_history[-1])
    if first <= _EPS:
        return last >= first
    improvement = (first - last) / first
    return improvement < settings.plateau_relative_improvement


def deterministic_rotation_search(
    particles: Sequence[PlacedParticle],
    evaluation: ContactEvaluation,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    angle: float,
    tolerance: float,
    clearance: float,
    stiffness: float,
    settings: RotationSettings,
) -> RotationSearchResult:
    """Prueba rotaciones positivas y negativas en ejes globales y corporales de partículas energéticas."""

    population = list(particles)
    ranked = sorted(
        range(len(population)),
        key=lambda index: (-float(evaluation.local_energy[index]), index),
    )[: settings.candidate_count]
    accepted: list[int] = []
    attempts = 0
    energy_before = float(evaluation.energy)
    running_energy = energy_before
    for index in ranked:
        current = population[index]
        current_energy, _, _ = local_energy_for_candidate(
            index,
            current,
            population,
            lower,
            upper,
            tolerance=tolerance,
            clearance=clearance,
            stiffness=stiffness,
        )
        best = current
        best_energy = current_energy
        for axis in _distinct_axes(current):
            for signed_angle in (angle, -angle):
                attempts += 1
                candidate = rotate_particle(current, axis, signed_angle)
                if np.any(candidate.vertices < lower - tolerance) or np.any(
                    candidate.vertices > upper + tolerance
                ):
                    continue
                candidate_energy, _, _ = local_energy_for_candidate(
                    index,
                    candidate,
                    population,
                    lower,
                    upper,
                    tolerance=tolerance,
                    clearance=clearance,
                    stiffness=stiffness,
                )
                if candidate_energy < best_energy - settings.energy_tolerance:
                    best = candidate
                    best_energy = candidate_energy
        if best is not current:
            population[index] = best
            accepted.append(index)
            running_energy += best_energy - current_energy
    report = {
        "ranked_indices": ranked,
        "accepted_indices": accepted,
        "attempted_count": attempts,
        "accepted_count": len(accepted),
        "angle": float(angle),
        "estimated_energy_before": energy_before,
        "estimated_energy_after": max(0.0, running_energy),
    }
    return RotationSearchResult(
        tuple(population),
        len(accepted),
        attempts,
        tuple(accepted),
        energy_before,
        max(0.0, float(running_energy)),
        float(angle),
        report,
    )


__all__ = [
    "RotationSearchResult",
    "deterministic_rotation_search",
    "plateau_detected",
    "rotate_particle",
]
