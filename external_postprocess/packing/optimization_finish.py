"""Pulido convexo secuencial de contactos residuales entre poliedros rígidos.

La implementación es independiente del solucionador. El controlador ensambla
solo arreglos COO numéricos y puede importar de manera diferida un solucionador
QP opcional o enviar los arreglos a un intérprete de Python aislado. Aquí no se
registra ningún motor de campaña: este módulo es un posprocesador experimental
cuyo resultado solo se acepta después de la validación SAT independiente.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from ..placement import PlacedParticle
from .contact import ContactEvaluation, evaluate_contacts, translate_particle
from .diagnostics import DiagnosticTrace, StepMetrics, json_safe
from .exact_finish import (
    IndependentValidation,
    independent_validate_exact,
    validation_from_known_contacts,
)
from .rotations import rotate_particle


_EPS = 64.0 * np.finfo(float).eps
_ContactKey = tuple[int, Optional[int], str, Optional[int]]


def _finite(value: Any, name: str, *, minimum: float | None = None) -> float:
    result = float(value)
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        qualifier = "finite" if minimum is None else f"finite and >= {minimum}"
        raise ValueError(f"{name} must be {qualifier}")
    return result


def _integer(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return result


@dataclass(frozen=True)
class SqpFinishSettings:
    """Controles numéricos del pulidor SQP opcional de contactos rígidos."""

    max_iterations: int = 60
    max_line_search_steps: int = 14
    max_stalled_iterations: int = 8
    handoff_contact_count: int = 0
    max_translation_fraction: float = 0.025
    max_rotation_radians: float = 0.025
    minimum_trust_scale: float = 1.0e-4
    trust_shrink: float = 0.5
    trust_growth: float = 1.25
    trust_shrink_step_fraction: float = 1.0 / 64.0
    separation_margin_tolerances: float = 1.0e4
    translation_weight: float = 1.0
    rotation_weight: float = 1.0
    # Los términos objetivo se normalizan con la mediana del diámetro. Estos
    # valores hacen que una holgura milimétrica sea mucho más costosa que los
    # pequeños incrementos rígidos de puerta A, sin deteriorar la escala ADMM.
    slack_l1_weight: float = 10.0
    slack_l2_weight: float = 1.0
    regression_tolerance: float = 0.02
    required_relative_improvement: float = 1.0e-7
    solver_max_iterations: int = 50_000
    # La búsqueda lineal SAT no lineal y la validación exacta final conservan la
    # autoridad geométrica. Exigir 1e-9 al QP auxiliar agotaba 50 000 iteraciones
    # de OSQP en puerta B pese a un residuo dos órdenes menor que el margen de
    # separación 1e-5; se usa por ello una tolerancia todavía conservadora.
    solver_absolute_tolerance: float = 1.0e-7
    solver_relative_tolerance: float = 1.0e-7
    solver_timeout_seconds: float = 120.0
    trace_interval: int = 1

    def __post_init__(self) -> None:
        for name, minimum in (
            ("max_iterations", 0),
            ("max_line_search_steps", 1),
            ("max_stalled_iterations", 1),
            ("handoff_contact_count", 0),
            ("solver_max_iterations", 1),
            ("trace_interval", 1),
        ):
            object.__setattr__(self, name, _integer(getattr(self, name), name, minimum))
        values = {
            name: _finite(getattr(self, name), name, minimum=minimum)
            for name, minimum in (
                ("max_translation_fraction", 0.0),
                ("max_rotation_radians", 0.0),
                ("minimum_trust_scale", 0.0),
                ("trust_shrink_step_fraction", 0.0),
                ("separation_margin_tolerances", 1.0),
                ("translation_weight", _EPS),
                ("rotation_weight", _EPS),
                ("slack_l1_weight", 0.0),
                ("slack_l2_weight", 0.0),
                ("regression_tolerance", 0.0),
                ("required_relative_improvement", 0.0),
                ("solver_absolute_tolerance", _EPS),
                ("solver_relative_tolerance", _EPS),
                ("solver_timeout_seconds", _EPS),
            )
        }
        trust_shrink = _finite(self.trust_shrink, "trust_shrink")
        trust_growth = _finite(self.trust_growth, "trust_growth")
        if values["max_translation_fraction"] <= 0.0:
            raise ValueError("max_translation_fraction must be positive")
        if not 0.0 < values["max_rotation_radians"] <= math.pi:
            raise ValueError("max_rotation_radians must be in (0, pi]")
        if not 0.0 < values["minimum_trust_scale"] <= 1.0:
            raise ValueError("minimum_trust_scale must be in (0, 1]")
        if not 0.0 < values["trust_shrink_step_fraction"] < 1.0:
            raise ValueError("trust_shrink_step_fraction must be in (0, 1)")
        if not 0.0 < trust_shrink < 1.0 or trust_growth < 1.0:
            raise ValueError("trust_shrink/trust_growth are invalid")
        if values["regression_tolerance"] >= 1.0:
            raise ValueError("regression_tolerance must be in [0, 1)")
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "trust_shrink", trust_shrink)
        object.__setattr__(self, "trust_growth", trust_growth)


@dataclass(frozen=True, eq=False)
class ContactQpProblem:
    """Problema QP convexo disperso representado sin importar SciPy.

    La forma matemática es ``min 0.5*x'Px + q'x``, sujeta a
    ``lower <= A*x <= upper``. ``P`` es diagonal y ``A`` se almacena en formato
    COO para que un proceso aislado la convierta al CSC del solucionador.
    """

    quadratic_diagonal: np.ndarray
    linear: np.ndarray
    row_indices: np.ndarray
    column_indices: np.ndarray
    values: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    rigid_dof_count: int
    slack_count: int
    contact_rows: int
    guard_rows: int
    length_scale: float
    separation_margin: float

    def __post_init__(self) -> None:
        arrays = {
            "quadratic_diagonal": np.asarray(self.quadratic_diagonal, dtype=float),
            "linear": np.asarray(self.linear, dtype=float),
            "row_indices": np.asarray(self.row_indices, dtype=np.int64),
            "column_indices": np.asarray(self.column_indices, dtype=np.int64),
            "values": np.asarray(self.values, dtype=float),
            "lower": np.asarray(self.lower, dtype=float),
            "upper": np.asarray(self.upper, dtype=float),
        }
        variable_count = len(arrays["quadratic_diagonal"])
        row_count = len(arrays["lower"])
        if arrays["linear"].shape != (variable_count,):
            raise ValueError("QP objective arrays have inconsistent shapes")
        if arrays["upper"].shape != (row_count,):
            raise ValueError("QP bound arrays have inconsistent shapes")
        if not (
            arrays["row_indices"].shape == arrays["column_indices"].shape == arrays["values"].shape
        ):
            raise ValueError("QP COO arrays have inconsistent shapes")
        if variable_count != int(self.rigid_dof_count) + int(self.slack_count):
            raise ValueError("QP variable count does not match rigid/slack counts")
        if int(self.contact_rows) + int(self.guard_rows) != int(self.slack_count):
            raise ValueError("one slack variable is required per contact/guard row")
        if np.any(arrays["quadratic_diagonal"] <= 0.0):
            raise ValueError("QP diagonal must be positive")
        if np.any(arrays["lower"] > arrays["upper"]):
            raise ValueError("QP lower bounds cannot exceed upper bounds")
        if len(arrays["row_indices"]) and (
            np.min(arrays["row_indices"]) < 0
            or np.max(arrays["row_indices"]) >= row_count
            or np.min(arrays["column_indices"]) < 0
            or np.max(arrays["column_indices"]) >= variable_count
        ):
            raise ValueError("QP COO index is out of range")
        finite_arrays = (
            arrays["quadratic_diagonal"],
            arrays["linear"],
            arrays["values"],
        )
        if not all(np.all(np.isfinite(item)) for item in finite_arrays):
            raise ValueError("QP contains non-finite coefficients")
        if np.any(np.isnan(arrays["lower"])) or np.any(np.isnan(arrays["upper"])):
            raise ValueError("QP bounds contain NaN")
        for name, array in arrays.items():
            copy = np.array(array, copy=True)
            copy.setflags(write=False)
            object.__setattr__(self, name, copy)
        object.__setattr__(self, "rigid_dof_count", int(self.rigid_dof_count))
        object.__setattr__(self, "slack_count", int(self.slack_count))
        object.__setattr__(self, "contact_rows", int(self.contact_rows))
        object.__setattr__(self, "guard_rows", int(self.guard_rows))
        object.__setattr__(self, "length_scale", float(self.length_scale))
        object.__setattr__(self, "separation_margin", float(self.separation_margin))

    @property
    def variable_count(self) -> int:
        return len(self.linear)

    @property
    def row_count(self) -> int:
        return len(self.lower)


@dataclass(frozen=True, eq=False)
class QpSolution:
    vector: np.ndarray
    status: str
    success: bool
    iterations: int
    objective: float
    maximum_primal_violation: float
    solve_seconds: float
    solver: str
    report: Mapping[str, Any]

    def __post_init__(self) -> None:
        vector = np.asarray(self.vector, dtype=float)
        if vector.ndim != 1 or not np.all(np.isfinite(vector)):
            raise ValueError("QP solution vector must be one-dimensional and finite")
        vector = np.array(vector, copy=True)
        vector.setflags(write=False)
        object.__setattr__(self, "vector", vector)


@dataclass(frozen=True)
class SqpFinishResult:
    particles: tuple[PlacedParticle, ...]
    success: bool
    iterations: int
    validation: IndependentValidation
    trace: DiagnosticTrace
    report: Mapping[str, Any]


@dataclass(frozen=True, eq=False)
class GuardConstraint:
    """Plano de corte descubierto cuando un intento rechazado crea un contacto."""

    first: int
    second: int | None
    axis: np.ndarray
    kind: str

    def __post_init__(self) -> None:
        axis = np.asarray(self.axis, dtype=float)
        norm = float(np.linalg.norm(axis))
        if axis.shape != (3,) or not np.all(np.isfinite(axis)) or norm <= _EPS:
            raise ValueError("guard axis must be a finite non-zero 3-D vector")
        normalized = np.array(axis / norm, copy=True)
        normalized.setflags(write=False)
        object.__setattr__(self, "first", int(self.first))
        object.__setattr__(self, "second", None if self.second is None else int(self.second))
        object.__setattr__(self, "axis", normalized)
        object.__setattr__(self, "kind", str(self.kind))

    @property
    def key(self) -> _ContactKey:
        return _constraint_key(self.first, self.second, self.axis, self.kind)


def _constraint_key(
    first: int,
    second: int | None,
    axis: np.ndarray,
    kind: str,
) -> _ContactKey:
    """Identifica una pareja o una pared sin colisionar ejes distintos.

    Una partícula puede tocar simultáneamente, por ejemplo, las paredes
    inferiores de ``x`` e ``y``. ``(first, None, "wall_lower")`` las confundía
    y descartaba silenciosamente una de las dos restricciones.
    """

    wall_coordinate = (
        int(np.argmax(np.abs(np.asarray(axis, dtype=float)))) if second is None else None
    )
    return (int(first), None if second is None else int(second), str(kind), wall_coordinate)


def _append_coefficient(
    rows: list[int], columns: list[int], values: list[float], row: int, column: int, value: float
) -> None:
    if abs(value) > _EPS:
        rows.append(row)
        columns.append(column)
        values.append(float(value))


def _support_centroid(
    particle: PlacedParticle,
    axis: np.ndarray,
    *,
    maximum: bool,
    tolerance: float,
) -> tuple[np.ndarray, float]:
    projections = np.asarray(particle.vertices) @ axis
    extreme = float(np.max(projections) if maximum else np.min(projections))
    scale = max(1.0, float(np.max(np.linalg.norm(particle.vertices, axis=1))))
    band = max(float(tolerance), 32.0 * _EPS * scale)
    selected = (
        particle.vertices[projections >= extreme - band]
        if maximum
        else particle.vertices[projections <= extreme + band]
    )
    return np.mean(selected, axis=0), extreme


def _append_rigid_contact_row(
    rows: list[int],
    columns: list[int],
    values: list[float],
    *,
    row: int,
    first: int,
    second: int | None,
    normal: np.ndarray,
    point_first: np.ndarray,
    point_second: np.ndarray | None,
    particles: Sequence[PlacedParticle],
) -> None:
    first_base = 6 * first
    first_lever = np.asarray(point_first) - particles[first].center
    if second is None:
        translation = normal
        rotation = np.cross(first_lever, normal)
        for component in range(3):
            _append_coefficient(
                rows, columns, values, row, first_base + component, translation[component]
            )
            _append_coefficient(
                rows, columns, values, row, first_base + 3 + component, rotation[component]
            )
        return
    second_base = 6 * second
    if point_second is None:
        raise ValueError("particle-particle constraint requires two witness points")
    second_lever = np.asarray(point_second) - particles[second].center
    first_rotation = -np.cross(first_lever, normal)
    second_rotation = np.cross(second_lever, normal)
    for component in range(3):
        _append_coefficient(rows, columns, values, row, first_base + component, -normal[component])
        _append_coefficient(
            rows, columns, values, row, first_base + 3 + component, first_rotation[component]
        )
        _append_coefficient(rows, columns, values, row, second_base + component, normal[component])
        _append_coefficient(
            rows, columns, values, row, second_base + 3 + component, second_rotation[component]
        )


def _linearize_guard(
    guard: GuardConstraint,
    particles: Sequence[PlacedParticle],
    *,
    lower: np.ndarray | None,
    upper: np.ndarray | None,
    tolerance: float,
    clearance: float,
    margin: float,
) -> tuple[np.ndarray, np.ndarray | None, float]:
    normal = guard.axis
    first = particles[guard.first]
    if guard.second is not None:
        second = particles[guard.second]
        point_first, maximum_first = _support_centroid(
            first, normal, maximum=True, tolerance=tolerance
        )
        point_second, minimum_second = _support_centroid(
            second, normal, maximum=False, tolerance=tolerance
        )
        signed_gap = minimum_second - maximum_first - clearance
        return point_first, point_second, margin - signed_gap
    if lower is None or upper is None:
        raise ValueError("wall guards require lower and upper box bounds")
    if guard.kind == "wall_lower":
        coordinate = int(np.argmax(normal))
        point_first, minimum = _support_centroid(first, normal, maximum=False, tolerance=tolerance)
        signed_gap = minimum - (float(lower[coordinate]) + clearance)
    elif guard.kind == "wall_upper":
        coordinate = int(np.argmin(normal))
        point_first, support_inward = _support_centroid(
            first, normal, maximum=False, tolerance=tolerance
        )
        # Para normal=-e, min(v·normal)=-max(v_e).
        signed_gap = support_inward - (-(float(upper[coordinate]) - clearance))
    else:
        raise ValueError(f"unsupported wall guard kind: {guard.kind}")
    return point_first, None, margin - signed_gap


def _current_pair_separating_axis(
    first: PlacedParticle,
    second: PlacedParticle,
    *,
    tolerance: float,
    clearance: float,
) -> np.ndarray | None:
    """Obtiene un eje SAT que separa la pose aceptada actual.

    El MTV de una pose candidata penetrada no tiene por qué separar la pose
    desde la cual se construye el QP. Una guarda dura solo es válida si su eje
    se deriva de esta última pose y, por tanto, admite el incremento rígido cero.
    """

    def separated_axis(candidate_axes: np.ndarray) -> np.ndarray | None:
        if not candidate_axes.size:
            return None
        norms = np.linalg.norm(candidate_axes, axis=1)
        usable = norms > max(_EPS, tolerance * 1.0e-3)
        axes = candidate_axes[usable] / norms[usable, None]
        if not len(axes):
            return None
        first_projection = np.einsum("ij,kj->ik", first.vertices, axes, optimize=False)
        second_projection = np.einsum("ij,kj->ik", second.vertices, axes, optimize=False)
        forward = np.min(second_projection, axis=0) - np.max(first_projection, axis=0) - clearance
        reverse = np.min(first_projection, axis=0) - np.max(second_projection, axis=0) - clearance
        gaps = np.maximum(forward, reverse)
        best = int(np.argmax(gaps))
        if float(gaps[best]) < -tolerance:
            return None
        return np.array(axes[best] if forward[best] >= reverse[best] else -axes[best], copy=True)

    face_axes = np.vstack((first._sat_face_axes, second._sat_face_axes))
    axis = separated_axis(face_axes)
    if axis is not None:
        return axis
    edge_axes = np.cross(
        first._sat_edge_vectors[:, None, :],
        second._sat_edge_vectors[None, :, :],
    ).reshape(-1, 3)
    return separated_axis(edge_axes)


def _guard_for_current_pose(
    observed: GuardConstraint,
    particles: Sequence[PlacedParticle],
    *,
    lower: np.ndarray,
    upper: np.ndarray,
    tolerance: float,
    clearance: float,
) -> GuardConstraint | None:
    """Relineariza un contacto observado y conserva solo un corte base-factible."""

    if observed.second is None:
        guard = observed
    else:
        axis = _current_pair_separating_axis(
            particles[observed.first],
            particles[observed.second],
            tolerance=tolerance,
            clearance=clearance,
        )
        if axis is None:
            return None
        guard = GuardConstraint(observed.first, observed.second, axis, observed.kind)
    _, _, right_hand_side = _linearize_guard(
        guard,
        particles,
        lower=lower,
        upper=upper,
        tolerance=tolerance,
        clearance=clearance,
        margin=-tolerance,
    )
    involved = [particles[guard.first]]
    if guard.second is not None:
        involved.append(particles[guard.second])
    coordinate_scale = max(
        1.0,
        *(float(np.max(np.abs(particle.vertices))) for particle in involved),
    )
    numerical_tolerance = 128.0 * _EPS * coordinate_scale
    if right_hand_side > numerical_tolerance:
        return None
    return guard


def assemble_contact_qp(
    particles: Sequence[PlacedParticle],
    evaluation: ContactEvaluation,
    *,
    tolerance: float,
    clearance: float = 0.0,
    settings: SqpFinishSettings | None = None,
    trust_scale: float = 1.0,
    allow_rotations: bool = True,
    guards: Sequence[GuardConstraint] = (),
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
) -> ContactQpProblem:
    """Linealiza todos los contactos actuales entre partículas y paredes en un QP disperso."""

    options = settings or SqpFinishSettings()
    if not particles or any(particle.dimension != 3 for particle in particles):
        raise ValueError("the SQP contact polisher currently requires 3-D particles")
    if not isinstance(allow_rotations, bool):
        raise ValueError("allow_rotations must be boolean")
    trust = _finite(trust_scale, "trust_scale", minimum=options.minimum_trust_scale)
    lower_bounds = None if lower is None else np.asarray(lower, dtype=float)
    upper_bounds = None if upper is None else np.asarray(upper, dtype=float)
    if (lower_bounds is None) != (upper_bounds is None):
        raise ValueError("lower and upper bounds must be provided together")
    if lower_bounds is not None and (
        lower_bounds.shape != (3,)
        or upper_bounds.shape != (3,)
        or np.any(upper_bounds <= lower_bounds)
    ):
        raise ValueError("SQP box bounds must be ordered 3-D vectors")
    count = len(particles)
    rigid_dofs = 6 * count
    contacts = tuple(evaluation.contacts)
    active_keys = {
        _constraint_key(contact.first, contact.second, contact.axis, contact.kind)
        for contact in contacts
    }
    active_guards = tuple(guard for guard in guards if guard.key not in active_keys)
    slack_count = len(contacts) + len(active_guards)
    variable_count = rigid_dofs + slack_count
    diameters = np.asarray([float(particle.diameter) for particle in particles])
    if np.any(~np.isfinite(diameters)) or np.any(diameters <= 0.0):
        raise ValueError("particle diameters must be finite and positive")
    length_scale = float(np.median(diameters))
    margin = max(
        float(tolerance) * options.separation_margin_tolerances,
        length_scale * 1.0e-12,
    )

    diagonal = np.empty(variable_count, dtype=float)
    for index, diameter in enumerate(diameters):
        base = 6 * index
        diagonal[base : base + 3] = options.translation_weight / diameter**2
        diagonal[base + 3 : base + 6] = options.rotation_weight
    if slack_count:
        diagonal[rigid_dofs:] = options.slack_l2_weight / length_scale**2 + _EPS
    linear = np.zeros(variable_count, dtype=float)
    if slack_count:
        linear[rigid_dofs:] = options.slack_l1_weight / length_scale

    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    lower: list[float] = []
    upper: list[float] = []

    # Desigualdades de contacto: J*incremento + holgura >= penetración + margen.
    constraint_index = 0
    for contact in contacts:
        row = len(lower)
        normal = np.asarray(contact.axis, dtype=float)
        first = int(contact.first)
        second = None if contact.second is None else int(contact.second)
        _append_rigid_contact_row(
            rows,
            columns,
            values,
            row=row,
            first=first,
            second=second,
            normal=normal,
            point_first=np.asarray(contact.point_first),
            point_second=None if second is None else np.asarray(contact.point_second),
            particles=particles,
        )
        _append_coefficient(rows, columns, values, row, rigid_dofs + constraint_index, 1.0)
        lower.append(float(contact.depth) + margin)
        upper.append(np.inf)
        constraint_index += 1

    # Planos de corte para contactos observados solo en intentos no lineales
    # rechazados. Su lado derecho usa la separación de soporte actual con signo,
    # para que un vecino separado pueda moverse en la corrección global sin
    # convertirse en una nueva superposición.
    for guard in active_guards:
        row = len(lower)
        point_first, point_second, right_hand_side = _linearize_guard(
            guard,
            particles,
            lower=lower_bounds,
            upper=upper_bounds,
            tolerance=tolerance,
            clearance=clearance,
            # Una guarda representa una configuración actualmente aceptable.
            # Debe preservar el umbral SAT existente, no forzar el margen
            # positivo reservado para resolver penetraciones activas.
            margin=-float(tolerance),
        )
        _append_rigid_contact_row(
            rows,
            columns,
            values,
            row=row,
            first=guard.first,
            second=guard.second,
            normal=guard.axis,
            point_first=point_first,
            point_second=point_second,
            particles=particles,
        )
        _append_coefficient(rows, columns, values, row, rigid_dofs + constraint_index, 1.0)
        lower.append(float(right_hand_side))
        upper.append(np.inf)
        constraint_index += 1

    # Las holguras de contactos activos no son negativas. Hacen factible cada
    # subproblema convexo, pero nunca constituyen un criterio de aceptación. Las
    # variables reservadas para guards se fijan a cero: el estado actual ya
    # satisface esas restricciones y permitir holgura anularía el plano de corte.
    for slack_index in range(slack_count):
        row = len(lower)
        _append_coefficient(rows, columns, values, row, rigid_dofs + slack_index, 1.0)
        lower.append(0.0)
        upper.append(np.inf if slack_index < len(contacts) else 0.0)

    # Región de confianza determinista por componentes para incrementos rígidos.
    for particle_index, diameter in enumerate(diameters):
        base = 6 * particle_index
        translation_limit = options.max_translation_fraction * diameter * trust
        rotation_limit = options.max_rotation_radians * trust
        for local_index in range(6):
            row = len(lower)
            _append_coefficient(rows, columns, values, row, base + local_index, 1.0)
            limit = (
                translation_limit if local_index < 3 else rotation_limit if allow_rotations else 0.0
            )
            lower.append(-limit)
            upper.append(limit)

    return ContactQpProblem(
        quadratic_diagonal=diagonal,
        linear=linear,
        row_indices=np.asarray(rows, dtype=np.int64),
        column_indices=np.asarray(columns, dtype=np.int64),
        values=np.asarray(values, dtype=float),
        lower=np.asarray(lower, dtype=float),
        upper=np.asarray(upper, dtype=float),
        rigid_dof_count=rigid_dofs,
        slack_count=slack_count,
        contact_rows=len(contacts),
        guard_rows=len(active_guards),
        length_scale=length_scale,
        separation_margin=margin,
    )


def _constraint_violation(problem: ContactQpProblem, vector: np.ndarray) -> float:
    accumulated = np.zeros(problem.row_count, dtype=float)
    np.add.at(
        accumulated,
        problem.row_indices,
        problem.values * vector[problem.column_indices],
    )
    below = np.maximum(problem.lower - accumulated, 0.0)
    above = np.maximum(accumulated - problem.upper, 0.0)
    return float(max(np.max(below, initial=0.0), np.max(above, initial=0.0)))


def _acceptable_qp_status(status: str, violation: float, allowed: float) -> bool:
    """Acepta una dirección primal factible aunque ADMM alcance su límite."""

    normalized = str(status).strip().lower()
    return bool(
        math.isfinite(violation)
        and violation <= allowed
        and normalized in {"solved", "solved inaccurate", "maximum iterations reached"}
    )


def solve_contact_qp_osqp(
    problem: ContactQpProblem,
    *,
    settings: SqpFinishSettings | None = None,
) -> QpSolution:
    """Resuelve un QP ensamblado mediante importaciones diferidas de OSQP/SciPy."""

    options = settings or SqpFinishSettings()
    try:
        import osqp  # type: ignore
        import scipy.sparse as sparse  # type: ignore
    except (ImportError, ModuleNotFoundError) as exc:  # pragma: no cover - environment specific
        raise RuntimeError(
            "OSQP and SciPy are required only in the isolated QP environment"
        ) from exc
    matrix = sparse.coo_matrix(
        (problem.values, (problem.row_indices, problem.column_indices)),
        shape=(problem.row_count, problem.variable_count),
    ).tocsc()
    quadratic = sparse.diags(problem.quadratic_diagonal, format="csc")
    solver = osqp.OSQP()
    setup = {
        "P": quadratic,
        "q": problem.linear,
        "A": matrix,
        "l": problem.lower,
        "u": problem.upper,
        "verbose": False,
        "eps_abs": options.solver_absolute_tolerance,
        "eps_rel": options.solver_relative_tolerance,
        "max_iter": options.solver_max_iterations,
        "polishing": True,
        "warm_starting": True,
    }
    try:
        solver.setup(**setup)
    except TypeError:  # Compatibilidad con OSQP < 1.0 en procesos antiguos reproducibles.
        setup["polish"] = setup.pop("polishing")
        setup["warm_start"] = setup.pop("warm_starting")
        solver.setup(**setup)
    result = solver.solve()
    status = str(result.info.status).strip().lower()
    raw = None if result.x is None else np.asarray(result.x, dtype=float)
    finite = raw is not None and raw.shape == (problem.variable_count,) and np.all(np.isfinite(raw))
    vector = raw if finite else np.zeros(problem.variable_count, dtype=float)
    violation = _constraint_violation(problem, vector)
    # Este QP solo produce una dirección candidata. Su residuo primal se mantiene
    # por debajo de un cuarto del margen de separación solicitado; después, la
    # búsqueda lineal SAT no lineal decide qué fracción es geométricamente útil.
    # En puerta B se alcanzó repetidamente 1.1e-6--2.1e-6 en el límite ADMM con
    # margen 1e-5, por lo que un umbral fijo 10*eps descartaba descensos seguros.
    allowed_violation = max(
        10.0 * options.solver_absolute_tolerance,
        0.25 * problem.separation_margin,
        1.0e-10,
    )
    success = bool(finite) and _acceptable_qp_status(status, violation, allowed_violation)
    accepted_approximate = bool(success and status == "maximum iterations reached")
    solve_seconds = float(getattr(result.info, "run_time", 0.0))
    report = {
        "status": status,
        "status_val": int(getattr(result.info, "status_val", 0)),
        "iterations": int(getattr(result.info, "iter", 0)),
        "objective": float(getattr(result.info, "obj_val", math.nan)),
        "maximum_primal_violation": violation,
        "allowed_primal_violation": allowed_violation,
        "accepted_primal_feasible_approximate": accepted_approximate,
        "solve_seconds": solve_seconds,
        "solver_version": str(getattr(osqp, "__version__", "unknown")),
    }
    return QpSolution(
        vector,
        status,
        success,
        report["iterations"],
        report["objective"],
        violation,
        solve_seconds,
        "osqp",
        report,
    )


def _save_problem(path: Path, problem: ContactQpProblem) -> None:
    np.savez_compressed(
        path,
        quadratic_diagonal=problem.quadratic_diagonal,
        linear=problem.linear,
        row_indices=problem.row_indices,
        column_indices=problem.column_indices,
        values=problem.values,
        lower=problem.lower,
        upper=problem.upper,
        rigid_dof_count=np.asarray(problem.rigid_dof_count, dtype=np.int64),
        slack_count=np.asarray(problem.slack_count, dtype=np.int64),
        contact_rows=np.asarray(problem.contact_rows, dtype=np.int64),
        guard_rows=np.asarray(problem.guard_rows, dtype=np.int64),
        length_scale=np.asarray(problem.length_scale, dtype=float),
        separation_margin=np.asarray(problem.separation_margin, dtype=float),
    )


def load_contact_qp(path: str | Path) -> ContactQpProblem:
    """Carga el formato numérico de intercambio usado por el proceso aislado."""

    with np.load(path) as payload:
        return ContactQpProblem(
            quadratic_diagonal=payload["quadratic_diagonal"],
            linear=payload["linear"],
            row_indices=payload["row_indices"],
            column_indices=payload["column_indices"],
            values=payload["values"],
            lower=payload["lower"],
            upper=payload["upper"],
            rigid_dof_count=int(payload["rigid_dof_count"]),
            slack_count=int(payload["slack_count"]),
            contact_rows=int(payload["contact_rows"]),
            guard_rows=int(payload["guard_rows"]),
            length_scale=float(payload["length_scale"]),
            separation_margin=float(payload["separation_margin"]),
        )


def solve_contact_qp_isolated(
    problem: ContactQpProblem,
    worker_python: str | Path,
    *,
    settings: SqpFinishSettings | None = None,
) -> QpSolution:
    """Resuelve un QP en otro intérprete mediante intercambio exclusivo NPZ/JSON."""

    options = settings or SqpFinishSettings()
    executable = Path(worker_python)
    if not executable.is_file():
        raise RuntimeError(f"isolated QP interpreter not found: {executable}")
    worker = Path(__file__).with_name("optimization_finish_worker.py")
    with tempfile.TemporaryDirectory(prefix="packing-sqp-") as directory:
        root = Path(directory)
        problem_path = root / "problem.npz"
        result_path = root / "result.npz"
        report_path = root / "report.json"
        settings_path = root / "settings.json"
        _save_problem(problem_path, problem)
        settings_path.write_text(
            json.dumps(json_safe(asdict(options)), sort_keys=True) + "\n",
            encoding="utf-8",
        )
        completed = subprocess.run(
            [
                str(executable),
                str(worker),
                "--problem",
                str(problem_path),
                "--result",
                str(result_path),
                "--report",
                str(report_path),
                "--settings",
                str(settings_path),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=options.solver_timeout_seconds,
        )
        if completed.returncode != 0:
            detail = (completed.stderr.strip() or completed.stdout.strip())[-4000:]
            raise RuntimeError(f"isolated QP worker failed: {detail}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        with np.load(result_path) as payload:
            vector = np.asarray(payload["vector"], dtype=float)
        return QpSolution(
            vector=vector,
            status=str(report["status"]),
            success=bool(report["success"]),
            iterations=int(report["iterations"]),
            objective=float(report["objective"]),
            maximum_primal_violation=float(report["maximum_primal_violation"]),
            solve_seconds=float(report["solve_seconds"]),
            solver=str(report["solver"]),
            report=report,
        )


def apply_rigid_increment(
    particles: Sequence[PlacedParticle],
    rigid_vector: np.ndarray,
    *,
    step_fraction: float = 1.0,
) -> tuple[PlacedParticle, ...]:
    """Aplica un paso rígido en coordenadas exponenciales sin cambiar las formas."""

    vector = np.asarray(rigid_vector, dtype=float)
    if vector.shape != (6 * len(particles),) or not np.all(np.isfinite(vector)):
        raise ValueError("rigid increment has the wrong shape or is non-finite")
    fraction = _finite(step_fraction, "step_fraction", minimum=0.0)
    result: list[PlacedParticle] = []
    for index, particle in enumerate(particles):
        block = fraction * vector[6 * index : 6 * index + 6]
        translation = block[:3]
        rotation_vector = block[3:]
        angle = float(np.linalg.norm(rotation_vector))
        updated = particle
        if angle > _EPS:
            updated = rotate_particle(updated, rotation_vector / angle, angle)
        if float(np.linalg.norm(translation)) > _EPS:
            updated = translate_particle(updated, translation)
        result.append(updated)
    return tuple(result)


def _joint_merit(evaluation: ContactEvaluation, baseline: ContactEvaluation) -> float:
    """Devuelve un escalar diagnóstico; la aceptación usa un filtro lexicográfico.

    Mezclar el conteo de contactos con profundidad y energía permitía que una
    reducción de penetración compensara la creación de cientos de contactos.
    El escalar se conserva para observar progreso, pero ya no tiene autoridad
    para aceptar una regresión del conjunto de contactos.
    """

    contact_scale = max(1, baseline.contact_count)
    energy_scale = max(baseline.energy, _EPS)
    penetration_scale = max(baseline.maximum_penetration, math.sqrt(_EPS))
    return float(
        0.25 * evaluation.contact_count / contact_scale
        + 0.50 * evaluation.energy / energy_scale
        + 0.25 * evaluation.maximum_penetration / penetration_scale
    )


def _accept_trial(
    current: ContactEvaluation,
    trial: ContactEvaluation,
    baseline: ContactEvaluation,
    settings: SqpFinishSettings,
) -> tuple[bool, float, float]:
    current_merit = _joint_merit(current, baseline)
    trial_merit = _joint_merit(trial, baseline)
    regression = settings.regression_tolerance
    energy_regressed = trial.energy > current.energy * (1.0 + regression) + _EPS
    depth_regressed = (
        trial.maximum_penetration > current.maximum_penetration * (1.0 + regression) + _EPS
    )
    exact = trial.contact_count == 0
    contact_count_improved = trial.contact_count < current.contact_count
    contact_count_preserved = trial.contact_count == current.contact_count
    required = settings.required_relative_improvement * max(current_merit, _EPS)
    secondary_metrics_improved = trial_merit <= current_merit - required
    accepted = exact or (
        not energy_regressed
        and not depth_regressed
        and (contact_count_improved or (contact_count_preserved and secondary_metrics_improved))
    )
    return bool(accepted), current_merit, trial_merit


def _line_search_fractions(settings: SqpFinishSettings) -> tuple[float, ...]:
    """Fracciones útiles antes de ceder el control a la región de confianza.

    Probar fracciones menores que ``trust_shrink_step_fraction`` repetía una
    evaluación SAT completa para aplicar un movimiento que el propio
    controlador ya consideraba señal de que debía reducir el siguiente QP.
    """

    fractions: list[float] = []
    for line_step in range(settings.max_line_search_steps):
        fraction = 0.5**line_step
        if fraction + _EPS < settings.trust_shrink_step_fraction:
            break
        fractions.append(fraction)
    return tuple(fractions)


def _accepted_fraction_requires_trust_shrink(fraction: float, settings: SqpFinishSettings) -> bool:
    """Indica que el siguiente retroceso quedaría bajo el umbral útil."""

    last_available_fraction = _line_search_fractions(settings)[-1]
    return bool(
        fraction < 0.5
        and (
            fraction <= settings.trust_shrink_step_fraction + _EPS
            or 0.5 * fraction + _EPS < settings.trust_shrink_step_fraction
            or fraction <= last_available_fraction + _EPS
        )
    )


def _candidate_guards(
    evaluation: ContactEvaluation,
    current_contact_keys: set[_ContactKey],
    particles: Sequence[PlacedParticle],
    *,
    lower: np.ndarray,
    upper: np.ndarray,
    tolerance: float,
    clearance: float,
) -> dict[_ContactKey, GuardConstraint]:
    """Extrae contactos nuevos y los relineariza en la pose actual válida."""

    result: dict[_ContactKey, GuardConstraint] = {}
    for contact in evaluation.contacts:
        key = _constraint_key(contact.first, contact.second, contact.axis, contact.kind)
        if key in current_contact_keys:
            continue
        guard = _guard_for_current_pose(
            GuardConstraint(contact.first, contact.second, contact.axis, contact.kind),
            particles,
            lower=lower,
            upper=upper,
            tolerance=tolerance,
            clearance=clearance,
        )
        if guard is not None:
            result[guard.key] = guard
    return result


def finish_sqp(
    particles: Sequence[PlacedParticle],
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    tolerance: float,
    clearance: float = 0.0,
    settings: SqpFinishSettings | None = None,
    worker_python: str | Path | None = None,
) -> SqpFinishResult:
    """Pule los contactos residuales y solo acepta un estado válido de forma independiente."""

    options = settings or SqpFinishSettings()
    population = tuple(particles)
    initial_contact_started = time.perf_counter()
    evaluation = evaluate_contacts(
        population, lower, upper, tolerance=tolerance, clearance=clearance
    )
    initial_contact_seconds = time.perf_counter() - initial_contact_started
    baseline = evaluation
    trace = DiagnosticTrace(
        [
            StepMetrics(
                phase="sqp_finish",
                step=0,
                contact_count=evaluation.contact_count,
                wall_contacts=evaluation.wall_contact_count,
                energy=evaluation.energy,
                maximum_penetration=evaluation.maximum_penetration,
                maximum_force=evaluation.maximum_force,
                maximum_torque=evaluation.maximum_torque,
                metadata={
                    "accepted": True,
                    "joint_merit": _joint_merit(evaluation, baseline),
                },
            )
        ]
    )
    trust_scale = 1.0
    stalled = 0
    iterations_used = 0
    reason = "already_separated" if evaluation.contact_count == 0 else "iteration_budget_exhausted"
    solver_reports: list[dict[str, Any]] = []
    maximum_slack = 0.0
    guards_by_key: dict[_ContactKey, GuardConstraint] = {}
    line_search_evaluations_total = 0
    line_search_contact_seconds = 0.0
    line_search_wall_seconds = 0.0
    qp_assembly_seconds = 0.0
    solver_wall_seconds = 0.0

    for iteration in range(1, options.max_iterations + 1):
        if evaluation.contact_count == 0:
            break
        iterations_used = iteration
        rotations_enabled = not guards_by_key
        assembly_started = time.perf_counter()
        problem = assemble_contact_qp(
            population,
            evaluation,
            tolerance=tolerance,
            clearance=clearance,
            settings=options,
            trust_scale=trust_scale,
            allow_rotations=rotations_enabled,
            guards=tuple(guards_by_key.values()),
            lower=lower,
            upper=upper,
        )
        iteration_assembly_seconds = time.perf_counter() - assembly_started
        qp_assembly_seconds += iteration_assembly_seconds
        solver_started = time.perf_counter()
        solution = (
            solve_contact_qp_isolated(problem, worker_python, settings=options)
            if worker_python is not None
            else solve_contact_qp_osqp(problem, settings=options)
        )
        iteration_solver_wall_seconds = time.perf_counter() - solver_started
        solver_wall_seconds += iteration_solver_wall_seconds
        solution_report = dict(solution.report)
        solution_report.update(
            {
                "outer_iteration": iteration,
                "variable_count": problem.variable_count,
                "constraint_count": problem.row_count,
                "contact_rows": problem.contact_rows,
                "guard_rows": problem.guard_rows,
                "guard_pool_size": len(guards_by_key),
                "trust_scale": trust_scale,
                "separation_margin": problem.separation_margin,
                "rotations_enabled": rotations_enabled,
                "assembly_seconds": iteration_assembly_seconds,
                "solver_wall_seconds": iteration_solver_wall_seconds,
            }
        )
        solver_reports.append(solution_report)
        if not solution.success:
            reason = "qp_solver_failed"
            break
        rigid = solution.vector[: problem.rigid_dof_count]
        slacks = solution.vector[problem.rigid_dof_count :]
        maximum_slack = float(np.max(slacks, initial=0.0))
        accepted = False
        accepted_fraction = 0.0
        trial_evaluation = evaluation
        trial_merit = _joint_merit(evaluation, baseline)
        current_contact_keys = {
            _constraint_key(contact.first, contact.second, contact.axis, contact.kind)
            for contact in evaluation.contacts
        }
        new_guards = 0
        refreshed_guards = 0
        observed_candidate_guard_keys: set[_ContactKey] = set()
        iteration_contact_seconds = 0.0
        iteration_line_search_evaluations = 0
        selected_guard_fraction = 0.0
        discarded_candidate_guards = 0
        cleared_guards = 0
        line_search_trials: list[dict[str, Any]] = []
        line_search_started = time.perf_counter()
        fractions = _line_search_fractions(options)

        def evaluate_fraction(fraction: float):
            nonlocal iteration_contact_seconds
            nonlocal iteration_line_search_evaluations
            nonlocal line_search_contact_seconds
            nonlocal line_search_evaluations_total
            trial_population = apply_rigid_increment(population, rigid, step_fraction=fraction)
            contact_started = time.perf_counter()
            candidate_evaluation = evaluate_contacts(
                trial_population,
                lower,
                upper,
                tolerance=tolerance,
                clearance=clearance,
            )
            contact_seconds = time.perf_counter() - contact_started
            iteration_contact_seconds += contact_seconds
            line_search_contact_seconds += contact_seconds
            iteration_line_search_evaluations += 1
            line_search_evaluations_total += 1
            candidate_guards = _candidate_guards(
                candidate_evaluation,
                current_contact_keys,
                population,
                lower=lower,
                upper=upper,
                tolerance=tolerance,
                clearance=clearance,
            )
            observed_candidate_guard_keys.update(candidate_guards)
            accept, _, candidate_merit = _accept_trial(
                evaluation, candidate_evaluation, baseline, options
            )
            candidate_contact_keys = {
                _constraint_key(contact.first, contact.second, contact.axis, contact.kind)
                for contact in candidate_evaluation.contacts
            }
            protected_guard_violations = candidate_contact_keys.intersection(guards_by_key)
            if protected_guard_violations:
                # La factibilidad lineal del QP admite un residuo numérico. La
                # comprobación geométrica posterior debe conservar, sin
                # excepción, todas las separaciones que motivaron este episodio
                # de cortes antes de poder limpiar el pool.
                accept = False
            line_search_trials.append(
                {
                    "fraction": fraction,
                    "contact_count": candidate_evaluation.contact_count,
                    "wall_contact_count": candidate_evaluation.wall_contact_count,
                    "sum_delta_squared": 2.0 * candidate_evaluation.energy,
                    "maximum_penetration": candidate_evaluation.maximum_penetration,
                    "new_contact_keys": len(candidate_guards),
                    "protected_guard_violations": len(protected_guard_violations),
                    "accepted_by_filter": accept,
                    "contact_evaluation_seconds": contact_seconds,
                }
            )
            return (
                trial_population,
                candidate_evaluation,
                candidate_guards,
                accept,
                candidate_merit,
            )

        boundary_fraction = fractions[-1]
        selected_guards: dict[_ContactKey, GuardConstraint] = {}
        if rotations_enabled:
            # Con rotaciones, el contacto a lo largo de la fracción no es
            # monótono: cambiar el soporte puede hacer que 1/64 choque aunque
            # el endpoint completo sea válido. Se conserva el backtracking
            # descendente y solo se comprometen los guards de la frontera si
            # ninguna fracción resulta aceptable.
            boundary_guards: dict[_ContactKey, GuardConstraint] = {}
            for fraction in fractions:
                candidate = evaluate_fraction(fraction)
                (
                    candidate_population,
                    candidate_evaluation,
                    candidate_guards,
                    candidate_accept,
                    candidate_merit,
                ) = candidate
                if fraction == boundary_fraction:
                    boundary_guards = candidate_guards
                if candidate_accept:
                    population = candidate_population
                    trial_evaluation = candidate_evaluation
                    trial_merit = candidate_merit
                    accepted_fraction = fraction
                    accepted = True
                    break
            if not accepted and boundary_guards:
                selected_guard_fraction = boundary_fraction
                selected_guards = boundary_guards
        else:
            # Durante la generación traslacional de cortes se prueba primero la
            # frontera causal. Si descubre otra pareja, se relinealiza antes de
            # gastar evaluaciones en pasos mayores; si no, se buscan endpoints
            # aceptables en orden descendente.
            boundary = evaluate_fraction(boundary_fraction)
            (
                boundary_population,
                boundary_evaluation,
                boundary_guards,
                boundary_accept,
                boundary_merit,
            ) = boundary
            if not boundary_accept and boundary_guards:
                selected_guard_fraction = boundary_fraction
                selected_guards = boundary_guards
            else:
                for fraction in fractions[:-1]:
                    candidate = evaluate_fraction(fraction)
                    (
                        candidate_population,
                        candidate_evaluation,
                        _,
                        candidate_accept,
                        candidate_merit,
                    ) = candidate
                    if candidate_accept:
                        population = candidate_population
                        trial_evaluation = candidate_evaluation
                        trial_merit = candidate_merit
                        accepted_fraction = fraction
                        accepted = True
                        break
                if not accepted and boundary_accept:
                    population = boundary_population
                    trial_evaluation = boundary_evaluation
                    trial_merit = boundary_merit
                    accepted_fraction = boundary_fraction
                    accepted = True
        iteration_line_search_seconds = time.perf_counter() - line_search_started
        line_search_wall_seconds += iteration_line_search_seconds
        if accepted:
            evaluation = trial_evaluation
            stalled = 0
            # Los contactos del estado aceptado serán filas activas del próximo
            # QP. Los guards solo sirven durante un episodio rechazado; retener
            # los observados en otros candidatos acopla pares transitorios.
            cleared_guards = len(guards_by_key)
            guards_by_key.clear()
            discarded_candidate_guards = len(observed_candidate_guard_keys)
            if accepted_fraction >= 0.5:
                trust_scale = min(1.0, trust_scale * options.trust_growth)
            elif _accepted_fraction_requires_trust_shrink(accepted_fraction, options):
                # Aceptar repetidamente una fracción mínima de retroceso indica
                # que el paso convexo excede su radio útil de linealización. Se
                # reduce el próximo QP en vez de aplicar fracciones cada vez
                # menores de una dirección excesiva.
                trust_scale = max(
                    options.minimum_trust_scale,
                    trust_scale * options.trust_shrink,
                )
        else:
            # El probe frontera aporta las restricciones no lineales realmente
            # inminentes. Se mantienen como planos duros y se actualiza su eje
            # desde la violación finita más reciente.
            if selected_guards:
                for key, guard in selected_guards.items():
                    if key in guards_by_key:
                        refreshed_guards += 1
                    else:
                        new_guards += 1
                    guards_by_key[key] = guard
                discarded_candidate_guards = len(
                    observed_candidate_guard_keys.difference(selected_guards)
                )
            # Descubrir una restricción no constituye progreso geométrico y no
            # reinicia el límite. Mientras el working set cambie se conserva el
            # radio para resolver de nuevo la misma región; si no cambia, se
            # reduce el radio porque la dirección está genuinamente estancada.
            if new_guards > 0:
                # Un working set que todavía crece no es una meseta: el QP de
                # la próxima ronda será distinto. El presupuesto exterior de
                # iteraciones sigue acotando la complejidad total.
                stalled = 0
            else:
                stalled += 1
            if not selected_guards or new_guards == 0:
                next_trust_scale = trust_scale * options.trust_shrink
                trust_scale = max(options.minimum_trust_scale, next_trust_scale)
                if next_trust_scale < options.minimum_trust_scale:
                    reason = "minimum_trust_region_reached"
            if (
                stalled >= options.max_stalled_iterations
                and reason != "minimum_trust_region_reached"
            ):
                reason = "joint_metrics_stalled"
        if iteration % options.trace_interval == 0 or not accepted or evaluation.contact_count == 0:
            trace.append(
                StepMetrics(
                    phase="sqp_finish",
                    step=iteration,
                    contact_count=evaluation.contact_count,
                    wall_contacts=evaluation.wall_contact_count,
                    energy=evaluation.energy,
                    maximum_penetration=evaluation.maximum_penetration,
                    maximum_force=evaluation.maximum_force,
                    maximum_torque=evaluation.maximum_torque,
                    metadata={
                        "accepted": accepted,
                        "accepted_step_fraction": accepted_fraction,
                        "joint_merit": trial_merit,
                        "trust_scale": trust_scale,
                        "maximum_slack": maximum_slack,
                        "guard_pool_size": len(guards_by_key),
                        "new_guards": new_guards,
                        "refreshed_guards": refreshed_guards,
                        "cleared_guards": cleared_guards,
                        "observed_candidate_guards": len(observed_candidate_guard_keys),
                        "discarded_candidate_guards": discarded_candidate_guards,
                        "selected_guard_fraction": selected_guard_fraction,
                        "line_search_evaluations": iteration_line_search_evaluations,
                        "line_search_trials": line_search_trials,
                        "contact_evaluation_seconds": iteration_contact_seconds,
                        "line_search_wall_seconds": iteration_line_search_seconds,
                        "qp_assembly_seconds": iteration_assembly_seconds,
                        "solver_wall_seconds": iteration_solver_wall_seconds,
                        "rotations_enabled": rotations_enabled,
                        "stalled_iterations": stalled,
                        "solver_status": solution.status,
                        "solver_iterations": solution.iterations,
                        "solver_seconds": solution.solve_seconds,
                        "solver_primal_violation": solution.maximum_primal_violation,
                    },
                )
            )
        if evaluation.contact_count == 0:
            reason = "resolved"
            break
        if (
            options.handoff_contact_count > 0
            and evaluation.contact_count <= options.handoff_contact_count
        ):
            reason = "exact_handoff_ready"
            break
        if reason in {"minimum_trust_region_reached", "joint_metrics_stalled"}:
            break

    validation_started = time.perf_counter()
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
    validation_seconds = time.perf_counter() - validation_started
    success = evaluation.contact_count == 0 and validation.valid
    if evaluation.contact_count == 0 and not validation.valid:
        reason = "independent_validation_failed"
    report = {
        "success": success,
        "reason": reason,
        "iterations": iterations_used,
        "initial_metrics": {
            "contact_count": baseline.contact_count,
            "wall_contact_count": baseline.wall_contact_count,
            "sum_delta_squared": 2.0 * baseline.energy,
            "maximum_penetration": baseline.maximum_penetration,
        },
        "final_metrics": {
            "contact_count": evaluation.contact_count,
            "wall_contact_count": evaluation.wall_contact_count,
            "sum_delta_squared": 2.0 * evaluation.energy,
            "maximum_penetration": evaluation.maximum_penetration,
        },
        "maximum_last_qp_slack": maximum_slack,
        "guard_pool_size": len(guards_by_key),
        "initial_contact_evaluation_seconds": initial_contact_seconds,
        "line_search_evaluations": line_search_evaluations_total,
        "line_search_contact_evaluation_seconds": line_search_contact_seconds,
        "line_search_wall_seconds": line_search_wall_seconds,
        "qp_assembly_seconds": qp_assembly_seconds,
        "solver_wall_seconds": solver_wall_seconds,
        "validation_seconds": validation_seconds,
        "validation": validation.report,
        "settings": asdict(options),
        "solver_reports": solver_reports,
        "trace": trace.as_list(),
    }
    return SqpFinishResult(tuple(population), success, iterations_used, validation, trace, report)


__all__ = [
    "ContactQpProblem",
    "GuardConstraint",
    "QpSolution",
    "SqpFinishResult",
    "SqpFinishSettings",
    "apply_rigid_increment",
    "assemble_contact_qp",
    "finish_sqp",
    "load_contact_qp",
    "solve_contact_qp_isolated",
    "solve_contact_qp_osqp",
]
