"""Preacondicionamiento determinista de ruido azul con esferas equivalentes."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any, Sequence

import numpy as np

from .base import BlueNoiseSettings, box_bounds


_EPS = 64.0 * np.finfo(float).eps
_PRIMES = (2, 3, 5)


@dataclass(frozen=True, eq=False)
class BlueNoiseResult:
    centers: np.ndarray
    report: dict[str, Any]

    def __post_init__(self) -> None:
        centers = np.array(self.centers, dtype=float, copy=True)
        if centers.ndim != 2 or not np.all(np.isfinite(centers)):
            raise ValueError("blue-noise centers must be a finite matrix")
        centers.setflags(write=False)
        object.__setattr__(self, "centers", centers)


def _radical_inverse(index: int, base: int) -> float:
    value = 0.0
    denominator = 1.0
    while index:
        index, digit = divmod(index, base)
        denominator *= base
        value += digit / denominator
    return value


def halton_point(index: int, dimension: int) -> np.ndarray:
    """Devuelve un punto determinista de baja discrepancia en el cubo unitario."""

    if index < 1 or dimension not in (2, 3):
        raise ValueError("Halton index must be positive and dimension 2 or 3")
    return np.asarray(
        [_radical_inverse(index, _PRIMES[axis]) for axis in range(dimension)],
        dtype=float,
    )


def _stable_particle_order(particles: Sequence[Any]) -> list[int]:
    def token(value: Any) -> tuple[str, str]:
        return type(value).__name__, repr(value)

    return sorted(
        range(len(particles)),
        key=lambda index: (
            -float(particles[index].diameter),
            token(getattr(particles[index], "particle_id", index)),
            index,
        ),
    )


def _initial_centers(
    particles: Sequence[Any],
    lower: np.ndarray,
    upper: np.ndarray,
    radii: np.ndarray,
    rng: np.random.Generator,
    candidate_count: int,
) -> tuple[np.ndarray, list[int]]:
    dimension = len(lower)
    order = _stable_particle_order(particles)
    centers = np.zeros((len(particles), dimension), dtype=float)
    shift = rng.random(dimension)
    sequence_offset = int(rng.integers(1, 2**31 - 1))
    placed: list[int] = []
    cursor = 0
    for particle_index in order:
        radius = radii[particle_index]
        available = upper - lower - 2.0 * radius
        if np.any(available < 0.0):
            raise ValueError(
                f"equivalent sphere for particle {getattr(particles[particle_index], 'particle_id', particle_index)!r} "
                "does not fit in the domain"
            )
        best_center: np.ndarray | None = None
        best_score = -float("inf")
        for _ in range(candidate_count):
            cursor += 1
            unit = np.mod(halton_point(sequence_offset + cursor, dimension) + shift, 1.0)
            candidate = lower + radius + unit * available
            if placed:
                existing = centers[np.asarray(placed, dtype=int)]
                distances = np.linalg.norm(existing - candidate, axis=1)
                scale = radii[np.asarray(placed, dtype=int)] + radius
                score = float(np.min((distances - scale) / np.maximum(scale, _EPS)))
            else:
                # Se prefiere el centro para la primera esfera, que es la mayor.
                score = -float(np.linalg.norm(candidate - 0.5 * (lower + upper)))
            if score > best_score:
                best_score = score
                best_center = candidate
        assert best_center is not None
        centers[particle_index] = best_center
        placed.append(particle_index)
    return centers, order


def _sphere_candidate_pairs(
    centers: np.ndarray, radii: np.ndarray
) -> tuple[tuple[int, int], ...]:
    if len(centers) < 2:
        return ()
    dimension = centers.shape[1]
    cell_size = max(2.0 * float(np.max(radii)), 1.0e-12)
    buckets: dict[tuple[int, ...], list[int]] = {}
    pairs: list[tuple[int, int]] = []
    offsets = tuple(product((-1, 0, 1), repeat=dimension))
    for index, center in enumerate(centers):
        key = tuple(np.floor(center / cell_size).astype(int))
        for offset in offsets:
            neighbor = tuple(key[axis] + offset[axis] for axis in range(dimension))
            for other in buckets.get(neighbor, ()):
                if float(np.linalg.norm(center - centers[other])) < radii[index] + radii[other]:
                    pairs.append((other, index))
        buckets.setdefault(key, []).append(index)
    pairs.sort()
    return tuple(pairs)


def sphere_penalty(
    centers: np.ndarray,
    radii: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    tolerance: float = 0.0,
) -> tuple[float, int, float, np.ndarray]:
    """Calcula la energía cuadrática esfera-pared y las fuerzas repulsivas simultáneas."""

    count, dimension = centers.shape
    forces = np.zeros((count, dimension), dtype=float)
    energy = 0.0
    contacts = 0
    maximum = 0.0
    for first, second in _sphere_candidate_pairs(centers, radii + tolerance):
        delta = centers[second] - centers[first]
        distance = float(np.linalg.norm(delta))
        depth = float(radii[first] + radii[second] - distance)
        if depth <= tolerance:
            continue
        if distance <= _EPS:
            axis = np.zeros(dimension)
            axis[(first + second) % dimension] = 1.0
            if (first + second) % 2:
                axis = -axis
        else:
            axis = delta / distance
        forces[first] -= depth * axis
        forces[second] += depth * axis
        energy += 0.5 * depth**2
        contacts += 1
        maximum = max(maximum, depth)
    for index in range(count):
        for axis in range(dimension):
            low_depth = float(lower[axis] + radii[index] - centers[index, axis])
            if low_depth > tolerance:
                forces[index, axis] += low_depth
                energy += 0.5 * low_depth**2
                contacts += 1
                maximum = max(maximum, low_depth)
            high_depth = float(centers[index, axis] + radii[index] - upper[axis])
            if high_depth > tolerance:
                forces[index, axis] -= high_depth
                energy += 0.5 * high_depth**2
                contacts += 1
                maximum = max(maximum, high_depth)
    return float(energy), contacts, float(maximum), forces


def _relax_spheres(
    centers: np.ndarray,
    radii: np.ndarray,
    target_radii: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    sweeps: int,
    settings: BlueNoiseSettings,
) -> tuple[np.ndarray, int, float, float]:
    values = np.array(centers, copy=True)
    volumes = np.maximum(target_radii, _EPS) ** values.shape[1]
    mobility = np.median(volumes) / volumes
    mobility = np.clip(mobility, 0.04, 25.0)
    used = 0
    energy = 0.0
    maximum = 0.0
    for sweep in range(1, sweeps + 1):
        energy, contacts, maximum, forces = sphere_penalty(
            values,
            radii,
            lower,
            upper,
            tolerance=settings.overlap_tolerance,
        )
        used = sweep
        if contacts == 0:
            break
        displacement = 0.72 * mobility[:, None] * forces
        norms = np.linalg.norm(displacement, axis=1)
        limits = settings.max_displacement_fraction * np.maximum(2.0 * target_radii, _EPS)
        scale = np.minimum(1.0, limits / np.maximum(norms, _EPS))
        values += displacement * scale[:, None]
        values = np.minimum(np.maximum(values, lower + radii[:, None]), upper - radii[:, None])
    energy, contacts, maximum, _ = sphere_penalty(
        values, radii, lower, upper, tolerance=settings.overlap_tolerance
    )
    return values, used, float(energy), float(maximum)


def _uniformity(centers: np.ndarray, target_radii: np.ndarray) -> dict[str, float | None]:
    if len(centers) < 2:
        return {
            "minimum_normalized_nearest_distance": None,
            "mean_normalized_nearest_distance": None,
        }
    nearest = np.full(len(centers), np.inf)
    for first in range(len(centers) - 1):
        distances = np.linalg.norm(centers[first + 1 :] - centers[first], axis=1)
        scales = target_radii[first + 1 :] + target_radii[first]
        normalized = distances / np.maximum(scales, _EPS)
        nearest[first] = min(nearest[first], float(np.min(normalized)))
        nearest[first + 1 :] = np.minimum(nearest[first + 1 :], normalized)
    return {
        "minimum_normalized_nearest_distance": float(np.min(nearest)),
        "mean_normalized_nearest_distance": float(np.mean(nearest)),
    }


def precondition_centers(
    particles: Sequence[Any],
    box: Any,
    seed: int,
    settings: BlueNoiseSettings | None = None,
) -> BlueNoiseResult:
    """Distribuye centros de esferas equivalentes mediante candidatos y crecimiento de ruido azul."""

    options = settings or BlueNoiseSettings()
    items = tuple(particles)
    if not items:
        return BlueNoiseResult(np.empty((0, 3)), {"success": True, "particle_count": 0})
    dimension = int(items[0].dimension)
    if dimension not in (2, 3) or any(int(item.dimension) != dimension for item in items):
        raise ValueError("blue-noise particles must share dimension 2 or 3")
    lower, upper = box_bounds(box, dimension)
    target_radii = 0.5 * np.asarray([float(item.diameter) for item in items])
    if np.any(target_radii <= 0.0) or not np.all(np.isfinite(target_radii)):
        raise ValueError("particle diameters must be finite and positive")
    if np.any(2.0 * target_radii[:, None] > upper - lower):
        raise ValueError("at least one equivalent sphere does not fit in the domain")

    rng = np.random.default_rng(int(seed))
    initial_radii = target_radii * options.initial_radius_scale
    centers, order = _initial_centers(
        items, lower, upper, initial_radii, rng, options.candidate_count
    )
    total_sweeps = 0
    stage_summaries: list[dict[str, Any]] = []
    for stage, scale in enumerate(
        np.linspace(options.initial_radius_scale, 1.0, options.growth_steps + 1)[1:],
        start=1,
    ):
        radii = target_radii * float(scale)
        centers, used, energy, maximum = _relax_spheres(
            centers,
            radii,
            target_radii,
            lower,
            upper,
            options.relaxation_steps_per_growth,
            options,
        )
        total_sweeps += used
        stage_summaries.append(
            {
                "stage": stage,
                "radius_scale": float(scale),
                "sweeps": used,
                "energy": energy,
                "maximum_penetration": maximum,
            }
        )
    centers, used, final_energy, maximum = _relax_spheres(
        centers,
        target_radii,
        target_radii,
        lower,
        upper,
        options.final_relaxation_steps,
        options,
    )
    total_sweeps += used
    final_energy, final_contacts, maximum, _ = sphere_penalty(
        centers,
        target_radii,
        lower,
        upper,
        tolerance=options.overlap_tolerance,
    )
    report: dict[str, Any] = {
        "success": final_contacts == 0,
        "particle_count": len(items),
        "dimension": dimension,
        "seed": int(seed),
        "placement_order": [getattr(items[index], "particle_id", index) for index in order],
        "initial_radius_scale": options.initial_radius_scale,
        "final_radius_scale": 1.0,
        "total_sweeps": total_sweeps,
        "final_contacts": final_contacts,
        "final_energy": final_energy,
        "maximum_penetration": maximum,
        "uniformity": _uniformity(centers, target_radii),
        "stages": stage_summaries,
    }
    return BlueNoiseResult(centers, report)


__all__ = [
    "BlueNoiseResult",
    "halton_point",
    "precondition_centers",
    "sphere_penalty",
]
