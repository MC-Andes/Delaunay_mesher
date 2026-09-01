"""Motores intercambiables para el empaquetamiento de agregados.

``solve_packing`` es el punto de integración estable. Conserva el contrato
existente de ``PlacementResult`` y permite proporcionar por separado la
configuración específica de cada motor y la configuración común
``PlacementSettings``.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..placement import PlacementResult, PlacementSettings
from ..shape_generation import ConvexParticle
from .base import (
    BlueNoiseFireSettings,
    BlueNoiseSettings,
    ExactFinishSettings,
    FireSettings,
    PackingBackend,
    RotationSettings,
)
from .blue_noise import BlueNoiseResult, precondition_centers
from .blue_noise_fire import BlueNoiseFireBackend, initialize_polyhedra
from .contact import Contact, ContactEvaluation, evaluate_contacts
from .diagnostics import (
    DiagnosticTrace,
    JointProgressAssessment,
    StepMetrics,
    assess_joint_progress,
    joint_plateau_detected,
    write_trace_csv,
    write_trace_json,
)
from .exact_finish import (
    ExactFinishResult,
    IndependentValidation,
    finish_exact,
    independent_validate_exact,
)
from .fire import FireResult, FireState, run_fire, update_fire_velocities
from .legacy import LegacyGrowthBackend
from .irregular_slot_packing_2d import IrregularSlot2DBackend
from .optimization_finish import (
    ContactQpProblem,
    GuardConstraint,
    QpSolution,
    SqpFinishResult,
    SqpFinishSettings,
    apply_rigid_increment,
    assemble_contact_qp,
    finish_sqp,
)
from .pybullet_sqp_exact import (
    IsolatedWorkerSettings,
    PyBulletSqpExactBackend,
    PyBulletSqpExactSettings,
)
from .rotations import (
    RotationSearchResult,
    deterministic_rotation_search,
    plateau_detected,
    rotate_particle,
)


_BACKENDS = {
    LegacyGrowthBackend.name: LegacyGrowthBackend,
    IrregularSlot2DBackend.name: IrregularSlot2DBackend,
    BlueNoiseFireBackend.name: BlueNoiseFireBackend,
    PyBulletSqpExactBackend.name: PyBulletSqpExactBackend,
}
_ALIASES = {
    "legacy": "legacy_growth",
    "fire": "blue_noise_fire",
    "blue_noise": "blue_noise_fire",
}


def available_backends() -> tuple[str, ...]:
    return tuple(_BACKENDS)


def get_backend(name: str, **overrides: Any) -> PackingBackend:
    """Construye el motor indicado o informa cuáles nombres están disponibles."""

    normalized = _ALIASES.get(str(name).strip().lower(), str(name).strip().lower())
    try:
        backend_type = _BACKENDS[normalized]
    except KeyError as error:
        choices = ", ".join(available_backends())
        raise ValueError(f"unknown packing backend {name!r}; expected one of: {choices}") from error
    return backend_type(**overrides)


def solve_packing(
    particles: Sequence[ConvexParticle],
    box: Any,
    seed: int,
    settings: PlacementSettings | None = None,
    *,
    backend: str = "blue_noise_fire",
    backend_settings: Mapping[str, Any] | None = None,
) -> PlacementResult:
    """Crea y ejecuta un motor mediante el contrato común de colocación."""

    solver = get_backend(backend, **dict(backend_settings or {}))
    return solver.solve(particles, box, int(seed), settings or PlacementSettings())


__all__ = [
    "BlueNoiseFireBackend",
    "BlueNoiseFireSettings",
    "BlueNoiseResult",
    "BlueNoiseSettings",
    "Contact",
    "ContactEvaluation",
    "ContactQpProblem",
    "GuardConstraint",
    "DiagnosticTrace",
    "ExactFinishResult",
    "ExactFinishSettings",
    "FireResult",
    "FireSettings",
    "FireState",
    "IndependentValidation",
    "JointProgressAssessment",
    "IsolatedWorkerSettings",
    "LegacyGrowthBackend",
    "IrregularSlot2DBackend",
    "PackingBackend",
    "PyBulletSqpExactBackend",
    "PyBulletSqpExactSettings",
    "QpSolution",
    "RotationSearchResult",
    "RotationSettings",
    "SqpFinishResult",
    "SqpFinishSettings",
    "StepMetrics",
    "available_backends",
    "assess_joint_progress",
    "apply_rigid_increment",
    "assemble_contact_qp",
    "deterministic_rotation_search",
    "evaluate_contacts",
    "finish_exact",
    "finish_sqp",
    "get_backend",
    "independent_validate_exact",
    "initialize_polyhedra",
    "joint_plateau_detected",
    "plateau_detected",
    "precondition_centers",
    "rotate_particle",
    "run_fire",
    "solve_packing",
    "update_fire_velocities",
    "write_trace_csv",
    "write_trace_json",
]
