"""Relajación auditada de escala uniforme para una pose final de empaquetamiento.

El contrato normal permanece rígido y a escala completa. Este módulo ofrece una
única excepción explícita y de cierre seguro: conserva cada centro, orientación,
identidad y cara mientras escala uniformemente la geometría lineal y sus
metadatos de medida derivados. Un resultado relajado solo se acepta si las
métricas exactas de contacto son cero y aprueba el validador SAT independiente.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from ..placement import PlacedParticle
from .contact import ContactEvaluation, evaluate_contacts
from .exact_finish import IndependentValidation, independent_validate_exact


RELAXED_UNIFORM_SCALE = 0.999
_LINEAR_RTOL = 2.0e-13
_LINEAR_ATOL = 2.0e-12
_MEASURE_RTOL = 3.0e-13


@dataclass(frozen=True)
class UniformScaleRelaxationResult:
    particles: tuple[PlacedParticle, ...]
    success: bool
    evaluation: ContactEvaluation
    validation: IndependentValidation
    audit: dict[str, Any]
    report: dict[str, Any]


def _validated_scale(scale: float) -> float:
    value = float(scale)
    if not math.isfinite(value) or not 0.0 < value <= 1.0:
        raise ValueError("uniform packing scale must be finite and in (0, 1]")
    return value


def scale_particles_uniformly(
    particles: Sequence[PlacedParticle], scale: float
) -> tuple[PlacedParticle, ...]:
    """Escala cada forma rígida respecto a su centro y mantiene metadatos coherentes."""

    factor = _validated_scale(scale)
    result: list[PlacedParticle] = []
    for particle in particles:
        dimension = int(particle.dimension)
        measure_factor = factor**dimension
        center = np.asarray(particle.center, dtype=float)
        local = np.asarray(particle.vertices, dtype=float) - center
        result.append(
            PlacedParticle(
                particle_id=particle.particle_id,
                class_id=particle.class_id,
                size_bin=particle.size_bin,
                diameter=float(particle.diameter) * factor,
                target_measure=float(particle.target_measure) * measure_factor,
                elongated=particle.elongated,
                target_aspect_ratio=particle.target_aspect_ratio,
                center=center,
                orientation=particle.orientation,
                vertices=center + factor * local,
                facets=particle.facets,
                aspect_ratio=particle.aspect_ratio,
                measure=float(particle.measure) * measure_factor,
            )
        )
    return tuple(result)


def audit_uniform_scale(
    source: Sequence[PlacedParticle],
    scaled: Sequence[PlacedParticle],
    *,
    expected_scale: float,
) -> dict[str, Any]:
    """Audita identidades, poses, topología, metadatos y una escala uniforme."""

    factor = _validated_scale(expected_scale)
    invalid: list[int] = []
    maximum_vertex_error = 0.0
    maximum_diameter_ratio_error = 0.0
    maximum_target_ratio_error = 0.0
    maximum_measure_ratio_error = 0.0
    if len(source) != len(scaled):
        return {
            "valid": False,
            "audit_type": "relaxed_uniform_scale",
            "expected_scale": factor,
            "expected_measure_scale": None,
            "particle_count": len(scaled),
            "expected_particle_count": len(source),
            "invalid_indices": list(range(max(len(source), len(scaled)))),
            "reason": "particle_count_mismatch",
        }

    for index, (before, after) in enumerate(zip(source, scaled)):
        dimension = int(before.dimension)
        measure_factor = factor**dimension
        before_center = np.asarray(before.center, dtype=float)
        after_center = np.asarray(after.center, dtype=float)
        before_local = np.asarray(before.vertices, dtype=float) - before_center
        after_local = np.asarray(after.vertices, dtype=float) - after_center
        if before_local.shape != after_local.shape:
            invalid.append(index)
            continue
        vertex_error = float(np.max(np.abs(after_local - factor * before_local)))
        maximum_vertex_error = max(maximum_vertex_error, vertex_error)
        diameter_ratio = float(after.diameter) / float(before.diameter)
        target_ratio = float(after.target_measure) / float(before.target_measure)
        measure_ratio = float(after.measure) / float(before.measure)
        maximum_diameter_ratio_error = max(
            maximum_diameter_ratio_error, abs(diameter_ratio - factor)
        )
        maximum_target_ratio_error = max(
            maximum_target_ratio_error, abs(target_ratio - measure_factor)
        )
        maximum_measure_ratio_error = max(
            maximum_measure_ratio_error, abs(measure_ratio - measure_factor)
        )
        static_fields_match = all(
            getattr(before, name) == getattr(after, name)
            for name in (
                "particle_id",
                "class_id",
                "size_bin",
                "elongated",
                "target_aspect_ratio",
                "aspect_ratio",
            )
        )
        valid = bool(
            static_fields_match
            and tuple(tuple(face) for face in before.facets)
            == tuple(tuple(face) for face in after.facets)
            and np.allclose(
                before_center,
                after_center,
                rtol=0.0,
                atol=_LINEAR_ATOL,
            )
            and np.allclose(
                np.asarray(before.orientation, dtype=float),
                np.asarray(after.orientation, dtype=float),
                rtol=_LINEAR_RTOL,
                atol=_LINEAR_ATOL,
            )
            and np.allclose(
                after_local,
                factor * before_local,
                rtol=_LINEAR_RTOL,
                atol=_LINEAR_ATOL,
            )
            and math.isclose(
                diameter_ratio,
                factor,
                rel_tol=_MEASURE_RTOL,
                abs_tol=_MEASURE_RTOL,
            )
            and math.isclose(
                target_ratio,
                measure_factor,
                rel_tol=_MEASURE_RTOL,
                abs_tol=_MEASURE_RTOL,
            )
            and math.isclose(
                measure_ratio,
                measure_factor,
                rel_tol=_MEASURE_RTOL,
                abs_tol=_MEASURE_RTOL,
            )
        )
        if not valid:
            invalid.append(index)

    dimension = int(source[0].dimension) if source else 3
    return {
        "valid": not invalid,
        "audit_type": "relaxed_uniform_scale",
        "expected_scale": factor,
        "expected_measure_scale": factor**dimension,
        "particle_count": len(scaled),
        "valid_particles": len(scaled) - len(invalid),
        "invalid_indices": invalid,
        "identity_pose_facets_and_uniform_scale_valid": not invalid,
        "maximum_centered_vertex_error": maximum_vertex_error,
        "maximum_diameter_ratio_error": maximum_diameter_ratio_error,
        "maximum_target_measure_ratio_error": maximum_target_ratio_error,
        "maximum_measure_ratio_error": maximum_measure_ratio_error,
        "linear_relative_tolerance": _LINEAR_RTOL,
        "linear_absolute_tolerance": _LINEAR_ATOL,
        "measure_relative_tolerance": _MEASURE_RTOL,
    }


def audit_uniform_similarity_after_solver(
    source: Sequence[PlacedParticle],
    solved: Sequence[PlacedParticle],
    *,
    expected_scale: float = RELAXED_UNIFORM_SCALE,
) -> dict[str, Any]:
    """Audita semejanza uniforme permitiendo nuevas poses rígidas.

    A diferencia de :func:`audit_uniform_scale`, esta comprobación se aplica
    después de un solver: centros y orientaciones pueden cambiar, pero no la
    identidad, topología, escala ni las distancias internas de cada partícula.
    """

    factor = _validated_scale(expected_scale)
    if len(source) != len(solved):
        return {
            "valid": False,
            "audit_type": "uniform_similarity_after_solver",
            "expected_scale": factor,
            "particle_count": len(solved),
            "expected_particle_count": len(source),
            "invalid_indices": list(range(max(len(source), len(solved)))),
            "reason": "particle_count_mismatch",
        }

    invalid: list[int] = []
    invalid_reasons: dict[str, list[str]] = {}
    maximum_gram_error = 0.0
    maximum_metadata_error = 0.0
    for index, (before, after) in enumerate(zip(source, solved)):
        reasons: list[str] = []
        before_vertices = np.asarray(before.vertices, dtype=float)
        after_vertices = np.asarray(after.vertices, dtype=float)
        before_center = np.asarray(before.center, dtype=float)
        after_center = np.asarray(after.center, dtype=float)
        after_orientation = np.asarray(after.orientation, dtype=float)
        if (
            before_vertices.shape != after_vertices.shape
            or before_center.shape != after_center.shape
        ):
            reasons.append("vertex_or_center_shape")
        elif not all(
            np.all(np.isfinite(value))
            for value in (
                before_vertices,
                after_vertices,
                before_center,
                after_center,
                after_orientation,
            )
        ):
            reasons.append("non_finite_geometry")
        else:
            dimension = int(before_vertices.shape[1])
            before_local = before_vertices - np.mean(before_vertices, axis=0)
            after_local = after_vertices - np.mean(after_vertices, axis=0)
            expected_gram = factor**2 * (before_local @ before_local.T)
            actual_gram = after_local @ after_local.T
            gram_error = float(np.max(np.abs(actual_gram - expected_gram), initial=0.0))
            maximum_gram_error = max(maximum_gram_error, gram_error)
            length_scale = max(1.0, float(before.diameter))
            if not np.allclose(
                actual_gram,
                expected_gram,
                rtol=2.0e-10,
                atol=2.0e-10 * length_scale**2,
            ):
                reasons.append("shape_or_scale")
            if dimension == 3 and (
                after_orientation.shape != (3, 3)
                or not np.allclose(
                    after_orientation.T @ after_orientation,
                    np.eye(3),
                    rtol=1.0e-10,
                    atol=1.0e-10,
                )
                or not np.isclose(
                    np.linalg.det(after_orientation),
                    1.0,
                    rtol=1.0e-10,
                    atol=1.0e-10,
                )
            ):
                reasons.append("invalid_orientation")
            elif dimension == 2 and after_orientation.shape != ():
                reasons.append("invalid_orientation")

            measure_factor = factor**dimension
            for field, expected_factor in (
                ("diameter", factor),
                ("target_measure", measure_factor),
                ("measure", measure_factor),
            ):
                before_value = float(getattr(before, field))
                after_value = float(getattr(after, field))
                expected_value = before_value * expected_factor
                error = abs(after_value - expected_value)
                maximum_metadata_error = max(maximum_metadata_error, error)
                if not math.isfinite(after_value) or not math.isclose(
                    after_value,
                    expected_value,
                    rel_tol=2.0e-12,
                    abs_tol=2.0e-12 * max(1.0, abs(before_value)),
                ):
                    reasons.append(field)

        static_fields_match = all(
            getattr(before, name) == getattr(after, name)
            for name in (
                "particle_id",
                "class_id",
                "size_bin",
                "elongated",
                "target_aspect_ratio",
                "aspect_ratio",
            )
        )
        if not static_fields_match:
            reasons.append("identity_or_classification")
        if tuple(tuple(face) for face in before.facets) != tuple(
            tuple(face) for face in after.facets
        ):
            reasons.append("facets")
        if reasons:
            invalid.append(index)
            invalid_reasons[str(index)] = sorted(set(reasons))

    return {
        "valid": not invalid,
        "audit_type": "uniform_similarity_after_solver",
        "expected_scale": factor,
        "expected_measure_scale": factor ** (int(source[0].dimension) if source else 3),
        "particle_count": len(solved),
        "expected_particle_count": len(source),
        "invalid_indices": invalid,
        "invalid_reasons": invalid_reasons,
        "maximum_centered_gram_error": maximum_gram_error,
        "maximum_metadata_error": maximum_metadata_error,
        "poses_may_change": True,
    }


def relax_uniform_scale(
    particles: Sequence[PlacedParticle],
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    tolerance: float,
    clearance: float = 0.0,
    scale: float = RELAXED_UNIFORM_SCALE,
) -> UniformScaleRelaxationResult:
    """Aplica y valida independientemente la relajación final explícita."""

    factor = _validated_scale(scale)
    if factor != RELAXED_UNIFORM_SCALE:
        raise ValueError(
            f"terminal scale relaxation permits only {RELAXED_UNIFORM_SCALE}"
        )
    source = tuple(particles)
    scaled = scale_particles_uniformly(source, factor)
    evaluation = evaluate_contacts(
        scaled,
        lower,
        upper,
        tolerance=tolerance,
        clearance=clearance,
    )
    validation = independent_validate_exact(
        scaled,
        lower,
        upper,
        tolerance=tolerance,
        clearance=clearance,
    )
    audit = audit_uniform_scale(source, scaled, expected_scale=factor)
    metrics = {
        "contact_count": evaluation.contact_count,
        "wall_contact_count": evaluation.wall_contact_count,
        "sum_delta_squared": 2.0 * evaluation.energy,
        "maximum_penetration": evaluation.maximum_penetration,
    }
    exact_zero = all(float(value) == 0.0 for value in metrics.values())
    success = bool(exact_zero and validation.valid and audit["valid"])
    report = {
        "attempted": True,
        "success": success,
        "reason": "relaxed_uniform_scale_validated" if success else "relaxed_uniform_scale_failed",
        "acceptance_policy": (
            f"uniform linear scale {factor} is explicitly allowed; all terminal "
            "contact metrics must remain exactly zero"
        ),
        "uniform_scale": factor,
        "measure_scale": factor ** (int(source[0].dimension) if source else 3),
        "final_metrics": metrics,
        "independent_validation": validation.report,
        "uniform_scale_audit": audit,
    }
    return UniformScaleRelaxationResult(
        scaled,
        success,
        evaluation,
        validation,
        audit,
        report,
    )


__all__ = [
    "RELAXED_UNIFORM_SCALE",
    "UniformScaleRelaxationResult",
    "audit_uniform_scale",
    "audit_uniform_similarity_after_solver",
    "relax_uniform_scale",
    "scale_particles_uniformly",
]
