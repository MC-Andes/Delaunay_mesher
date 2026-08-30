"""Motor integral de empaquetamiento mediante esfera equivalente, FIRE y SAT exacto."""

from __future__ import annotations

from dataclasses import asdict
from math import pi
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np

from ..placement import PlacementError, PlacementResult, PlacementSettings, PlacedParticle
from ..shape_generation import ConvexParticle
from .base import BlueNoiseFireSettings, box_bounds
from .blue_noise import precondition_centers
from .exact_finish import finish_exact
from .fire import run_fire


def _random_rotation_3d(rng: np.random.Generator) -> np.ndarray:
    quaternion = rng.normal(size=4)
    norm = float(np.linalg.norm(quaternion))
    if norm == 0.0:
        quaternion = np.array([1.0, 0.0, 0.0, 0.0])
    else:
        quaternion /= norm
    w, x, y, z = quaternion
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def initialize_polyhedra(
    particles: Sequence[ConvexParticle],
    centers: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    rng: np.random.Generator,
    *,
    tolerance: float,
) -> tuple[PlacedParticle, ...]:
    """Aplica orientaciones deterministas y corrige centros para respetar las paredes."""

    if len(particles) != len(centers):
        raise ValueError("one blue-noise center is required per particle")
    placed: list[PlacedParticle] = []
    for particle, requested_center in zip(particles, centers):
        local = particle.vertices - np.mean(particle.vertices, axis=0)
        if particle.dimension == 2:
            orientation: float | np.ndarray = float(rng.uniform(0.0, 2.0 * pi))
            cosine, sine = np.cos(orientation), np.sin(orientation)
            rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=float)
        else:
            rotation = _random_rotation_3d(rng)
            orientation = rotation
        rotated = local @ rotation.T
        local_minimum = np.min(rotated, axis=0)
        local_maximum = np.max(rotated, axis=0)
        center_lower = lower - local_minimum
        center_upper = upper - local_maximum
        if np.any(center_lower > center_upper + tolerance):
            raise ValueError(f"particle {particle.particle_id!r} cannot fit inside the domain")
        center = np.minimum(np.maximum(requested_center, center_lower), center_upper)
        vertices = rotated + center
        placed.append(
            PlacedParticle(
                particle_id=particle.particle_id,
                class_id=particle.class_id,
                size_bin=particle.size_bin,
                diameter=particle.diameter,
                target_measure=particle.target_measure,
                elongated=particle.elongated,
                target_aspect_ratio=particle.target_aspect_ratio,
                center=center,
                orientation=orientation,
                vertices=vertices,
                facets=particle.facets,
                aspect_ratio=particle.aspect_ratio,
                measure=particle.measure,
            )
        )
    return tuple(placed)


class BlueNoiseFireBackend:
    """Motor global NumPy sin eliminar partículas ni aplicar escalado permanente."""

    name = "blue_noise_fire"

    def __init__(
        self,
        settings: BlueNoiseFireSettings | Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> None:
        if isinstance(settings, BlueNoiseFireSettings):
            if overrides:
                values = asdict(settings)
                values.update(overrides)
                self.settings = BlueNoiseFireSettings.from_mapping(values)
            else:
                self.settings = settings
        else:
            values = dict(settings or {})
            values.update(overrides)
            self.settings = BlueNoiseFireSettings.from_mapping(values)

    def solve(
        self,
        particles: Sequence[ConvexParticle],
        box: Any,
        seed: int,
        settings: PlacementSettings | None = None,
    ) -> PlacementResult:
        placement = settings or PlacementSettings()
        items = tuple(particles)
        if not items:
            return PlacementResult(
                (),
                {
                    "success": True,
                    "backend": self.name,
                    "particle_count": 0,
                    "dimension": None,
                    "seed": int(seed),
                    "restart_summaries": [],
                },
            )
        dimension = items[0].dimension
        if dimension not in (2, 3) or any(item.dimension != dimension for item in items):
            raise ValueError("all particles must share dimension 2 or 3")
        lower, upper = box_bounds(box, dimension)
        root_seed = np.random.SeedSequence(int(seed))
        restart_sequences = root_seed.spawn(placement.max_restarts + 1)
        restart_summaries: list[dict[str, Any]] = []
        best_particles: tuple[PlacedParticle, ...] = ()
        best_contacts = float("inf")
        best_joint_key: tuple[float, ...] | None = None
        best_metrics: dict[str, Any] = {}
        best_trace: list[dict[str, Any]] = []
        aggregate_timings = {
            "blue_noise": 0.0,
            "fire": 0.0,
            "exact_finish": 0.0,
            "total": 0.0,
        }

        for restart, sequence in enumerate(restart_sequences):
            blue_sequence, orientation_sequence = sequence.spawn(2)
            blue_seed = int(blue_sequence.generate_state(1, dtype=np.uint64)[0])
            orientation_rng = np.random.default_rng(orientation_sequence)
            summary: dict[str, Any] = {
                "restart_index": restart,
                "seed_words": [int(value) for value in sequence.generate_state(4)],
                "blue_noise_seed": blue_seed,
            }
            phase_timings = {
                "blue_noise": 0.0,
                "fire": 0.0,
                "exact_finish": 0.0,
                "total": 0.0,
            }
            try:
                phase_started = perf_counter()
                blue = precondition_centers(
                    items, box, blue_seed, self.settings.blue_noise
                )
                population = initialize_polyhedra(
                    items,
                    blue.centers,
                    lower,
                    upper,
                    orientation_rng,
                    tolerance=placement.tolerance,
                )
                phase_timings["blue_noise"] = perf_counter() - phase_started
                phase_started = perf_counter()
                fire = run_fire(
                    population,
                    lower,
                    upper,
                    tolerance=placement.tolerance,
                    clearance=placement.clearance,
                    settings=self.settings.fire,
                    rotation_settings=self.settings.rotations,
                )
                phase_timings["fire"] = perf_counter() - phase_started
                metrics = {
                    "initial_scale": 1.0,
                    "restarts": restart,
                    "initial_contacts": fire.trace.records[0].contact_count,
                    "final_contacts": fire.evaluation.contact_count,
                    "sum_delta": float(
                        sum(contact.depth for contact in fire.evaluation.contacts)
                    ),
                    "sum_delta_squared": float(
                        sum(contact.depth**2 for contact in fire.evaluation.contacts)
                    ),
                    "max_delta": fire.evaluation.maximum_penetration,
                    "wall_violations": fire.evaluation.wall_contact_count,
                    "accepted_rotations": fire.accepted_rotations,
                }
                final_particles = fire.particles
                solver_trace = fire.trace.as_list()
                if fire.converged:
                    phase_started = perf_counter()
                    exact = finish_exact(
                        fire.particles,
                        lower,
                        upper,
                        tolerance=placement.tolerance,
                        clearance=placement.clearance,
                        settings=self.settings.exact_finish,
                    )
                    phase_timings["exact_finish"] = perf_counter() - phase_started
                    exact_report = exact.report
                    final_particles = exact.particles
                    solver_trace += exact.trace.as_list()
                    metrics.update(
                        {
                            "final_contacts": int(exact.report["final_contacts"]),
                            "sum_delta": float(exact.report["sum_delta"]),
                            "sum_delta_squared": float(
                                exact.report["sum_delta_squared"]
                            ),
                            "max_delta": float(exact.report["maximum_penetration"]),
                            "wall_violations": int(exact.report["wall_violations"]),
                        }
                    )
                    success = exact.success
                else:
                    exact_report = {
                        "success": False,
                        "skipped": True,
                        "reason": "fire_handoff_threshold_not_reached",
                        "handoff_contact_count": fire.report[
                            "handoff_contact_count"
                        ],
                        "initial_contacts": fire.evaluation.contact_count,
                        "final_contacts": fire.evaluation.contact_count,
                    }
                    success = False
                phase_timings["total"] = sum(
                    phase_timings[name]
                    for name in ("blue_noise", "fire", "exact_finish")
                )
                for name in aggregate_timings:
                    aggregate_timings[name] += phase_timings[name]
                summary.update(
                    {
                        "blue_noise": blue.report,
                        "fire": fire.report,
                        "exact_finish": exact_report,
                        "metrics": metrics,
                        "timings": phase_timings,
                        "success": success,
                    }
                )
                final_contacts = int(metrics["final_contacts"])
                contact_limit = max(1, int(fire.report["handoff_contact_count"]))
                sum_squared_limit = max(
                    float(fire.report["handoff_sum_squared_penetration"]),
                    np.finfo(float).tiny,
                )
                penetration_limit = max(
                    float(fire.report["handoff_maximum_penetration"]),
                    np.finfo(float).tiny,
                )
                joint_ratios = (
                    final_contacts / contact_limit,
                    float(metrics["sum_delta_squared"]) / sum_squared_limit,
                    float(metrics["max_delta"]) / penetration_limit,
                )
                joint_key = (
                    max(joint_ratios),
                    sum(joint_ratios),
                    *joint_ratios,
                )
                summary["joint_handoff_ratios"] = {
                    "contacts": joint_ratios[0],
                    "sum_squared_penetration": joint_ratios[1],
                    "maximum_penetration": joint_ratios[2],
                }
                if best_joint_key is None or joint_key < best_joint_key:
                    best_joint_key = joint_key
                    best_contacts = final_contacts
                    best_particles = final_particles
                    best_metrics = dict(metrics)
                    best_trace = solver_trace
                restart_summaries.append(summary)
                if success:
                    metrics["final_scale"] = 1.0
                    report = {
                        "success": True,
                        "backend": self.name,
                        "backend_settings": asdict(self.settings),
                        "dimension": dimension,
                        "particle_count": len(items),
                        "requested_count": len(items),
                        "placed_count": len(exact.particles),
                        "box_lower": lower.tolist(),
                        "box_upper": upper.tolist(),
                        "seed": int(seed),
                        "restarts_used": restart,
                        "max_restarts": placement.max_restarts,
                        "clearance": placement.clearance,
                        "tolerance": placement.tolerance,
                        **metrics,
                        "metrics": metrics,
                        "timings": aggregate_timings,
                        "trace": solver_trace,
                        "placement_order": blue.report["placement_order"],
                        "accepted_order": [
                            item.particle_id for item in final_particles
                        ],
                        "restart_summaries": restart_summaries,
                        "blue_noise": blue.report,
                        "fire": fire.report,
                        "exact_finish": exact_report,
                    }
                    return PlacementResult(final_particles, report)
            except (ValueError, FloatingPointError) as error:
                phase_timings["total"] = sum(
                    phase_timings[name]
                    for name in ("blue_noise", "fire", "exact_finish")
                )
                for name in aggregate_timings:
                    aggregate_timings[name] += phase_timings[name]
                summary.update(
                    {
                        "success": False,
                        "reason": "invalid_or_non_finite_state",
                        "error": str(error),
                        "timings": phase_timings,
                    }
                )
                restart_summaries.append(summary)

        failure_metrics = {
            **best_metrics,
            "restarts": max(0, len(restart_summaries) - 1),
        }
        report = {
            "success": False,
            "backend": self.name,
            "backend_settings": asdict(self.settings),
            "dimension": dimension,
            "particle_count": len(items),
            "requested_count": len(items),
            "placed_count": len(best_particles),
            "best_residual_contacts": None if not np.isfinite(best_contacts) else int(best_contacts),
            "best_joint_handoff_key": (
                None if best_joint_key is None else list(best_joint_key)
            ),
            "box_lower": lower.tolist(),
            "box_upper": upper.tolist(),
            "seed": int(seed),
            "max_restarts": placement.max_restarts,
            "initial_scale": 1.0,
            "best_attempt_scale": 1.0,
            "clearance": placement.clearance,
            "tolerance": placement.tolerance,
            **failure_metrics,
            "metrics": failure_metrics,
            "trace": best_trace,
            "restart_summaries": restart_summaries,
            "timings": aggregate_timings,
            "reason": "packing_budget_exhausted",
        }
        raise PlacementError(
            f"{self.name} could not produce an independently valid packing after "
            f"{placement.max_restarts + 1} deterministic attempt(s)",
            report,
        )


__all__ = ["BlueNoiseFireBackend", "initialize_polyhedra"]
