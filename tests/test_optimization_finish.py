from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

import external_postprocess.packing.optimization_finish as optimization_finish
from external_postprocess.packing.contact import evaluate_contacts
from external_postprocess.packing.optimization_finish import (
    GuardConstraint,
    QpSolution,
    SqpFinishSettings,
    apply_rigid_increment,
    assemble_contact_qp,
    finish_sqp,
    load_contact_qp,
)
from external_postprocess.placement import PlacedParticle


_FACETS = (
    (0, 4, 6, 2),
    (1, 3, 7, 5),
    (0, 1, 5, 4),
    (2, 6, 7, 3),
    (0, 2, 3, 1),
    (4, 5, 7, 6),
)


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    direction = np.asarray(axis, dtype=float)
    direction /= np.linalg.norm(direction)
    x, y, z = direction
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return (
        np.eye(3)
        + math.sin(angle) * cross
        + (1.0 - math.cos(angle)) * (cross @ cross)
    )


def _box(
    particle_id: int,
    center: tuple[float, float, float],
    half_extents: tuple[float, float, float] = (0.4, 0.4, 0.4),
    *,
    orientation: np.ndarray | None = None,
) -> PlacedParticle:
    half = np.asarray(half_extents, dtype=float)
    local = np.asarray(
        [
            (x, y, z)
            for x in (-half[0], half[0])
            for y in (-half[1], half[1])
            for z in (-half[2], half[2])
        ],
        dtype=float,
    )
    rotation = (
        np.eye(3) if orientation is None else np.asarray(orientation, dtype=float)
    )
    center_array = np.asarray(center, dtype=float)
    vertices = local @ rotation.T + center_array
    measure = float(8.0 * np.prod(half))
    return PlacedParticle(
        particle_id=particle_id,
        class_id="test",
        size_bin="test",
        diameter=float(np.cbrt(6.0 * measure / np.pi)),
        target_measure=measure,
        elongated=False,
        target_aspect_ratio=None,
        center=center_array,
        orientation=rotation,
        vertices=vertices,
        facets=_FACETS,
        aspect_ratio=float(max(half) / min(half)),
        measure=measure,
    )


def _dense_constraint_matrix(problem) -> np.ndarray:
    matrix = np.zeros((problem.row_count, problem.variable_count), dtype=float)
    np.add.at(matrix, (problem.row_indices, problem.column_indices), problem.values)
    return matrix


def _moved_material_point(
    original: PlacedParticle, updated: PlacedParticle, point: np.ndarray
) -> np.ndarray:
    world_increment = updated.orientation @ original.orientation.T
    return updated.center + world_increment @ (np.asarray(point) - original.center)


def test_pair_contact_qp_row_has_escape_signs_witness_moments_and_slack():
    particles = (
        _box(1, (2.0, 2.0, 2.0)),
        _box(2, (2.5, 2.2, 2.1)),
    )
    evaluation = evaluate_contacts(
        particles, np.zeros(3), np.full(3, 5.0), tolerance=1.0e-12
    )
    assert evaluation.contact_count == 1
    contact = evaluation.contacts[0]

    settings = SqpFinishSettings(
        max_translation_fraction=0.2,
        max_rotation_radians=0.1,
        translation_weight=2.0,
        rotation_weight=3.0,
    )
    problem = assemble_contact_qp(
        particles, evaluation, tolerance=1.0e-12, settings=settings
    )
    matrix = _dense_constraint_matrix(problem)
    row = matrix[0]
    normal = contact.axis
    first_lever = contact.point_first - particles[0].center
    second_lever = contact.point_second - particles[1].center

    assert problem.rigid_dof_count == 12
    assert problem.slack_count == problem.contact_rows == 1
    assert problem.variable_count == 13
    assert problem.row_count == 14  # Contacto, holgura no negativa y 12 filas de confianza.
    np.testing.assert_allclose(row[0:3], -normal)
    np.testing.assert_allclose(row[3:6], -np.cross(first_lever, normal))
    np.testing.assert_allclose(row[6:9], normal)
    np.testing.assert_allclose(row[9:12], np.cross(second_lever, normal))
    assert row[12] == pytest.approx(1.0)
    assert problem.lower[0] == pytest.approx(
        contact.depth + problem.separation_margin
    )
    assert np.isposinf(problem.upper[0])
    assert problem.lower[1] == 0.0
    assert np.isposinf(problem.upper[1])

    for index, particle in enumerate(particles):
        base = 6 * index
        np.testing.assert_allclose(
            problem.quadratic_diagonal[base : base + 3],
            settings.translation_weight / particle.diameter**2,
        )
        np.testing.assert_allclose(
            problem.quadratic_diagonal[base + 3 : base + 6],
            settings.rotation_weight,
        )
        trust_rows = matrix[2 + base : 2 + base + 6]
        np.testing.assert_array_equal(
            trust_rows, np.eye(6, problem.variable_count, k=base)
        )
        np.testing.assert_allclose(
            problem.lower[2 + base : 2 + base + 3],
            -settings.max_translation_fraction * particle.diameter,
        )
        np.testing.assert_allclose(
            problem.upper[2 + base : 2 + base + 3],
            settings.max_translation_fraction * particle.diameter,
        )
        np.testing.assert_allclose(
            problem.lower[2 + base + 3 : 2 + base + 6],
            -settings.max_rotation_radians,
        )
        np.testing.assert_allclose(
            problem.upper[2 + base + 3 : 2 + base + 6],
            settings.max_rotation_radians,
        )


@pytest.mark.parametrize(
    ("geometric_center", "stored_center", "expected_kind", "expected_axis"),
    [
        (
            (0.2, 2.0, 2.0),
            (0.2, 1.7, 2.2),
            "wall_lower",
            (1.0, 0.0, 0.0),
        ),
        (
            (4.8, 2.0, 2.0),
            (4.8, 1.7, 2.2),
            "wall_upper",
            (-1.0, 0.0, 0.0),
        ),
    ],
)
def test_wall_contact_qp_row_uses_inward_axis_and_body_witness_moment(
    geometric_center, stored_center, expected_kind, expected_axis
):
    # El centro físico de rotación se desplaza deliberadamente del centroide
    # geométrico para que un signo de rotación erróneo no produzca momento cero.
    particle = replace(
        _box(1, geometric_center), center=np.asarray(stored_center, dtype=float)
    )
    evaluation = evaluate_contacts(
        (particle,), np.zeros(3), np.full(3, 5.0), tolerance=1.0e-12
    )
    assert evaluation.contact_count == evaluation.wall_contact_count == 1
    contact = evaluation.contacts[0]
    assert contact.kind == expected_kind
    np.testing.assert_allclose(contact.axis, expected_axis)

    problem = assemble_contact_qp((particle,), evaluation, tolerance=1.0e-12)
    row = _dense_constraint_matrix(problem)[0]
    lever = contact.point_first - particle.center
    np.testing.assert_allclose(row[:3], contact.axis)
    np.testing.assert_allclose(row[3:6], np.cross(lever, contact.axis))
    assert row[6] == pytest.approx(1.0)


def test_contact_row_matches_rigid_witness_gap_jacobian_by_finite_difference():
    particles = (
        _box(1, (0.0, 0.0, 0.0), (0.45, 0.32, 0.23)),
        _box(2, (0.55, 0.13, 0.07), (0.4, 0.29, 0.2)),
    )
    bounds = (np.full(3, -5.0), np.full(3, 5.0))
    evaluation = evaluate_contacts(particles, *bounds, tolerance=1.0e-12)
    assert evaluation.contact_count == 1
    contact = evaluation.contacts[0]
    expected = _dense_constraint_matrix(
        assemble_contact_qp(particles, evaluation, tolerance=1.0e-12)
    )[0, :12]

    def witness_separation_motion(vector: np.ndarray) -> float:
        moved = apply_rigid_increment(particles, vector)
        first_point = _moved_material_point(
            particles[0], moved[0], contact.point_first
        )
        second_point = _moved_material_point(
            particles[1], moved[1], contact.point_second
        )
        original_difference = contact.point_second - contact.point_first
        moved_difference = second_point - first_point
        return float(contact.axis @ (moved_difference - original_difference))

    step = 2.0e-7
    finite_difference = np.empty(12, dtype=float)
    for column in range(12):
        direction = np.zeros(12)
        direction[column] = step
        finite_difference[column] = (
            witness_separation_motion(direction)
            - witness_separation_motion(-direction)
        ) / (2.0 * step)

    np.testing.assert_allclose(
        finite_difference, expected, atol=2.0e-10, rtol=2.0e-9
    )


def test_separated_pair_guard_has_signed_gap_rhs_escape_signs_and_slack():
    first = replace(
        _box(1, (1.0, 2.0, 2.0)), center=np.array([1.0, 1.8, 2.1])
    )
    second = replace(
        _box(2, (2.0, 2.2, 2.1)), center=np.array([2.0, 2.35, 1.9])
    )
    particles = (first, second)
    bounds = (np.zeros(3), np.full(3, 5.0))
    evaluation = evaluate_contacts(particles, *bounds, tolerance=1.0e-12)
    assert evaluation.contact_count == 0
    guard = GuardConstraint(0, 1, np.array([2.0, 0.0, 0.0]), "particle")
    clearance = 0.05

    problem = assemble_contact_qp(
        particles,
        evaluation,
        tolerance=1.0e-12,
        clearance=clearance,
        guards=(guard,),
        lower=bounds[0],
        upper=bounds[1],
    )
    row = _dense_constraint_matrix(problem)[0]
    normal = guard.axis
    first_projection = first.vertices @ normal
    second_projection = second.vertices @ normal
    point_first = np.mean(
        first.vertices[np.isclose(first_projection, np.max(first_projection))], axis=0
    )
    point_second = np.mean(
        second.vertices[np.isclose(second_projection, np.min(second_projection))],
        axis=0,
    )
    signed_gap = (
        float(np.min(second_projection))
        - float(np.max(first_projection))
        - clearance
    )

    assert guard.key == (0, 1, "particle")
    np.testing.assert_allclose(guard.axis, [1.0, 0.0, 0.0])
    assert not guard.axis.flags.writeable
    assert problem.contact_rows == 0
    assert problem.guard_rows == problem.slack_count == 1
    assert problem.row_count == 14  # guard, non-negative slack, 12 trust rows
    np.testing.assert_allclose(row[0:3], -normal)
    np.testing.assert_allclose(
        row[3:6], -np.cross(point_first - first.center, normal)
    )
    np.testing.assert_allclose(row[6:9], normal)
    np.testing.assert_allclose(
        row[9:12], np.cross(point_second - second.center, normal)
    )
    assert row[12] == pytest.approx(1.0)
    assert problem.lower[0] == pytest.approx(
        problem.separation_margin - signed_gap
    )
    assert problem.lower[0] < 0.0
    assert np.isposinf(problem.upper[0])


@pytest.mark.parametrize(
    ("center", "stored_center", "kind", "axis", "expected_gap"),
    [
        (
            (1.0, 2.0, 2.0),
            (1.0, 1.7, 2.2),
            "wall_lower",
            (1.0, 0.0, 0.0),
            0.5,
        ),
        (
            (4.0, 2.0, 2.0),
            (4.0, 1.7, 2.2),
            "wall_upper",
            (-1.0, 0.0, 0.0),
            0.5,
        ),
    ],
)
def test_separated_wall_guards_have_inward_sign_and_clearance_rhs(
    center, stored_center, kind, axis, expected_gap
):
    particle = replace(
        _box(1, center), center=np.asarray(stored_center, dtype=float)
    )
    lower = np.zeros(3)
    upper = np.full(3, 5.0)
    clearance = 0.1
    evaluation = evaluate_contacts(
        (particle,),
        lower,
        upper,
        tolerance=1.0e-12,
        clearance=clearance,
    )
    assert evaluation.contact_count == 0
    guard = GuardConstraint(0, None, np.asarray(axis), kind)

    problem = assemble_contact_qp(
        (particle,),
        evaluation,
        tolerance=1.0e-12,
        clearance=clearance,
        guards=(guard,),
        lower=lower,
        upper=upper,
    )
    row = _dense_constraint_matrix(problem)[0]
    projections = particle.vertices @ guard.axis
    point = np.mean(
        particle.vertices[np.isclose(projections, np.min(projections))], axis=0
    )

    assert problem.contact_rows == 0
    assert problem.guard_rows == problem.slack_count == 1
    np.testing.assert_allclose(row[:3], guard.axis)
    np.testing.assert_allclose(
        row[3:6], np.cross(point - particle.center, guard.axis)
    )
    assert row[6] == pytest.approx(1.0)
    assert problem.lower[0] == pytest.approx(
        problem.separation_margin - expected_gap
    )
    assert problem.lower[0] < 0.0


def test_guard_problem_npz_round_trip_preserves_cutting_plane_metadata(tmp_path):
    particles = (
        _box(1, (1.0, 2.0, 2.0)),
        _box(2, (2.0, 2.0, 2.0)),
    )
    bounds = (np.zeros(3), np.full(3, 5.0))
    evaluation = evaluate_contacts(particles, *bounds, tolerance=1.0e-12)
    guard = GuardConstraint(0, 1, np.array([1.0, 0.0, 0.0]), "particle")
    problem = assemble_contact_qp(
        particles,
        evaluation,
        tolerance=1.0e-12,
        guards=(guard,),
        lower=bounds[0],
        upper=bounds[1],
    )
    path = tmp_path / "guard_problem.npz"

    optimization_finish._save_problem(path, problem)
    restored = load_contact_qp(path)

    for attribute in (
        "quadratic_diagonal",
        "linear",
        "row_indices",
        "column_indices",
        "values",
        "lower",
        "upper",
    ):
        np.testing.assert_array_equal(
            getattr(restored, attribute), getattr(problem, attribute)
        )
        assert not getattr(restored, attribute).flags.writeable
    assert restored.rigid_dof_count == problem.rigid_dof_count
    assert restored.slack_count == problem.slack_count
    assert restored.contact_rows == problem.contact_rows == 0
    assert restored.guard_rows == problem.guard_rows == 1
    assert restored.length_scale == problem.length_scale
    assert restored.separation_margin == problem.separation_margin


def test_apply_rigid_increment_uses_world_left_rotation_and_preserves_shape():
    initial_rotation = _rotation(np.array([0.0, 0.0, 1.0]), 0.37)
    particle = _box(
        7,
        (1.2, -0.4, 2.1),
        (0.5, 0.3, 0.2),
        orientation=initial_rotation,
    )
    original_center = particle.center.copy()
    original_vertices = particle.vertices.copy()
    original_sat_center = particle._sat_center.copy()
    original_face_axes = particle._sat_face_axes.copy()
    original_edges = particle._sat_edge_vectors.copy()
    increment = np.array([0.3, -0.2, 0.1, 0.12, -0.08, 0.05])
    fraction = 0.4

    (updated,) = apply_rigid_increment((particle,), increment, step_fraction=fraction)
    translation = fraction * increment[:3]
    rotation_vector = fraction * increment[3:]
    angle = np.linalg.norm(rotation_vector)
    world_rotation = _rotation(rotation_vector, angle)

    np.testing.assert_allclose(
        updated.center, original_center + translation, atol=2.0e-14
    )
    np.testing.assert_allclose(
        updated.orientation, world_rotation @ initial_rotation, atol=2.0e-14
    )
    np.testing.assert_allclose(
        updated.vertices,
        (original_vertices - original_center) @ world_rotation.T
        + original_center
        + translation,
        atol=2.0e-14,
    )
    np.testing.assert_allclose(
        updated._sat_center,
        (original_sat_center - original_center) @ world_rotation.T
        + original_center
        + translation,
        atol=2.0e-14,
    )
    np.testing.assert_allclose(
        updated._sat_face_axes, original_face_axes @ world_rotation.T, atol=2.0e-14
    )
    np.testing.assert_allclose(
        updated._sat_edge_vectors, original_edges @ world_rotation.T, atol=2.0e-14
    )
    np.testing.assert_allclose(
        updated.orientation.T @ updated.orientation, np.eye(3), atol=2.0e-14
    )
    assert np.linalg.det(updated.orientation) == pytest.approx(1.0, abs=2.0e-14)
    assert updated.particle_id == particle.particle_id
    assert updated.facets == particle.facets
    assert updated.measure == particle.measure
    np.testing.assert_array_equal(particle.center, original_center)
    np.testing.assert_array_equal(particle.vertices, original_vertices)


def test_finish_sqp_is_a_solver_free_noop_for_an_already_valid_population():
    particle = _box(1, (2.0, 2.0, 2.0))

    result = finish_sqp(
        (particle,),
        np.zeros(3),
        np.full(3, 5.0),
        tolerance=1.0e-12,
    )

    assert result.success
    assert result.iterations == 0
    assert result.validation.valid
    assert result.report["reason"] == "already_separated"
    assert result.report["initial_metrics"] == result.report["final_metrics"]
    assert len(result.trace.records) == 1
    assert result.particles[0] is particle


def test_qp_status_accepts_only_primal_feasible_terminal_directions():
    acceptable = optimization_finish._acceptable_qp_status

    assert acceptable("solved", 1.0e-10, 1.0e-8)
    assert acceptable("solved inaccurate", 1.0e-9, 1.0e-8)
    assert acceptable("maximum iterations reached", 5.0e-7, 1.0e-6)
    assert acceptable("maximum iterations reached", 2.1e-6, 2.5e-6)
    assert not acceptable("maximum iterations reached", 2.0e-6, 1.0e-6)
    assert not acceptable("primal infeasible", 0.0, 1.0e-6)
    assert not acceptable("maximum iterations reached", math.nan, 1.0e-6)


def test_finish_sqp_can_use_a_simulated_qp_backend(monkeypatch):
    particles = (
        _box(1, (2.0, 2.0, 2.0)),
        _box(2, (2.5, 2.0, 2.0)),
    )
    original_centers = tuple(particle.center.copy() for particle in particles)
    calls = []

    def fake_solve(problem, *, settings=None):
        calls.append(problem)
        vector = np.zeros(problem.variable_count)
        vector[0] = -0.16
        vector[6] = 0.16
        objective = float(
            0.5 * np.dot(problem.quadratic_diagonal * vector, vector)
            + np.dot(problem.linear, vector)
        )
        return QpSolution(
            vector=vector,
            status="solved",
            success=True,
            iterations=1,
            objective=objective,
            maximum_primal_violation=0.0,
            solve_seconds=0.0,
            solver="fake",
            report={"status": "solved", "solver": "fake"},
        )

    monkeypatch.setattr(optimization_finish, "solve_contact_qp_osqp", fake_solve)
    result = finish_sqp(
        particles,
        np.zeros(3),
        np.full(3, 5.0),
        tolerance=1.0e-12,
        settings=SqpFinishSettings(
            max_iterations=1,
            max_translation_fraction=0.5,
        ),
    )

    assert len(calls) == 1
    assert calls[0].contact_rows == 1
    assert result.success
    assert result.validation.valid
    assert result.report["reason"] == "resolved"
    assert result.report["final_metrics"]["contact_count"] == 0
    assert result.report["solver_reports"][0]["solver"] == "fake"
    for particle, original_center in zip(particles, original_centers):
        np.testing.assert_array_equal(particle.center, original_center)


def test_finish_sqp_adds_cutting_plane_after_rejected_new_contact(monkeypatch):
    # Las partículas 0 y 1 se superponen inicialmente 0.3, mientras que 1 y 2
    # tienen una separación de 0.01. El primer QP simulado resuelve 0/1 empujando
    # la partícula 1 contra la 2 y crea un contacto sustituto más profundo que el
    # filtro no lineal rechaza. El siguiente QP debe incluir la guarda aprendida 1/2.
    particles = (
        _box(1, (1.0, 2.0, 2.0)),
        _box(2, (1.5, 2.0, 2.0)),
        _box(3, (2.31, 2.0, 2.0)),
    )
    calls = []

    def fake_solve(problem, *, settings=None):
        calls.append(problem)
        vector = np.zeros(problem.variable_count)
        if len(calls) == 1:
            assert problem.contact_rows == 1
            assert problem.guard_rows == 0
            vector[6] = 0.35  # Crea un contacto 1/2 con profundidad 0.34.
        else:
            assert problem.contact_rows == 1
            assert problem.guard_rows == 1
            vector[0] = -0.31  # Resuelve 0/1 sin acercarse a la partícula 2.
        return QpSolution(
            vector=vector,
            status="solved",
            success=True,
            iterations=1,
            objective=0.0,
            maximum_primal_violation=0.0,
            solve_seconds=0.0,
            solver="fake-cutting-plane",
            report={"status": "solved", "solver": "fake-cutting-plane"},
        )

    monkeypatch.setattr(optimization_finish, "solve_contact_qp_osqp", fake_solve)
    result = finish_sqp(
        particles,
        np.zeros(3),
        np.full(3, 5.0),
        tolerance=1.0e-12,
        settings=SqpFinishSettings(
            max_iterations=2,
            max_line_search_steps=1,
            # Aprender un plano de corte debe reiniciar el detector de estancamiento;
            # con límite uno, el comportamiento anterior se detenía antes del QP enriquecido.
            max_stalled_iterations=1,
            max_translation_fraction=0.8,
        ),
    )

    assert len(calls) == 2
    assert [problem.guard_rows for problem in calls] == [0, 1]
    assert calls[1].slack_count == 2  # Un contacto activo y una guarda.
    assert result.success
    assert result.validation.valid
    assert result.report["reason"] == "resolved"
    assert result.report["guard_pool_size"] == 1
    assert [item["guard_rows"] for item in result.report["solver_reports"]] == [
        0,
        1,
    ]
    first_iteration = result.trace.records[1]
    assert not first_iteration.metadata["accepted"]
    assert first_iteration.metadata["new_guards"] == 1
    assert first_iteration.metadata["guard_pool_size"] == 1
    assert first_iteration.metadata["trust_scale"] == pytest.approx(1.0)
    assert result.trace.records[-1].metadata["accepted"]
    assert result.report["final_metrics"]["contact_count"] == 0


def test_finish_sqp_shrinks_trust_after_accepted_tiny_line_step(monkeypatch):
    # El filtro no lineal solo acepta el séptimo candidato (1/64). Una fracción
    # aceptada tan pequeña debe reducir el siguiente radio de confianza convexo.
    particles = (
        _box(1, (1.0, 2.0, 2.0)),
        _box(2, (1.5, 2.0, 2.0)),
    )
    acceptance_calls = []

    def fake_solve(problem, *, settings=None):
        vector = np.zeros(problem.variable_count)
        vector[6] = 0.35
        return QpSolution(
            vector=vector,
            status="solved",
            success=True,
            iterations=1,
            objective=0.0,
            maximum_primal_violation=0.0,
            solve_seconds=0.0,
            solver="fake-small-step",
            report={"status": "solved", "solver": "fake-small-step"},
        )

    def fake_accept(current, trial, baseline, settings):
        acceptance_calls.append(trial)
        return len(acceptance_calls) == 7, 1.0, 0.9

    monkeypatch.setattr(optimization_finish, "solve_contact_qp_osqp", fake_solve)
    monkeypatch.setattr(optimization_finish, "_accept_trial", fake_accept)
    result = finish_sqp(
        particles,
        np.zeros(3),
        np.full(3, 5.0),
        tolerance=1.0e-12,
        settings=SqpFinishSettings(
            max_iterations=1,
            max_translation_fraction=0.8,
        ),
    )

    step = result.trace.records[1]
    assert step.metadata["accepted"]
    assert step.metadata["accepted_step_fraction"] == pytest.approx(1.0 / 64.0)
    assert step.metadata["trust_scale"] == pytest.approx(0.5)
    assert result.report["final_metrics"]["contact_count"] == 1
    assert not result.validation.valid
    assert not result.validation.report["independent_sat_rebuild"]
    assert "known residual contacts" in result.validation.report["skip_reason"]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"max_iterations": True}, "max_iterations must be an integer"),
        (
            {"max_line_search_steps": 0},
            "max_line_search_steps must be an integer",
        ),
        (
            {"max_stalled_iterations": 0},
            "max_stalled_iterations must be an integer",
        ),
        ({"solver_max_iterations": 0}, "solver_max_iterations must be an integer"),
        ({"trace_interval": False}, "trace_interval must be an integer"),
        (
            {"max_translation_fraction": 0.0},
            "max_translation_fraction must be positive",
        ),
        (
            {"max_rotation_radians": math.pi + 1.0e-6},
            "max_rotation_radians must be",
        ),
        ({"minimum_trust_scale": 0.0}, "minimum_trust_scale must be"),
        ({"minimum_trust_scale": 1.1}, "minimum_trust_scale must be"),
        ({"trust_shrink": 1.0}, "trust_shrink/trust_growth are invalid"),
        ({"trust_growth": 0.9}, "trust_shrink/trust_growth are invalid"),
        (
            {"trust_shrink_step_fraction": 0.0},
            "trust_shrink_step_fraction must be",
        ),
        (
            {"separation_margin_tolerances": 0.9},
            "separation_margin_tolerances must be",
        ),
        ({"translation_weight": 0.0}, "translation_weight must be"),
        ({"rotation_weight": float("nan")}, "rotation_weight must be"),
        ({"regression_tolerance": 1.0}, "regression_tolerance must be"),
        (
            {"solver_timeout_seconds": float("inf")},
            "solver_timeout_seconds must be",
        ),
    ],
)
def test_sqp_finish_settings_reject_invalid_values(overrides, message):
    with pytest.raises(ValueError, match=message):
        SqpFinishSettings(**overrides)


def test_assembly_and_rigid_increment_reject_invalid_dimensions_and_trust():
    particle = _box(1, (2.0, 2.0, 2.0))
    evaluation = evaluate_contacts(
        (particle,), np.zeros(3), np.full(3, 5.0), tolerance=1.0e-12
    )

    with pytest.raises(ValueError, match="wrong shape or is non-finite"):
        apply_rigid_increment((particle,), np.zeros(5))
    with pytest.raises(ValueError, match="wrong shape or is non-finite"):
        apply_rigid_increment((particle,), np.full(6, np.nan))
    with pytest.raises(ValueError, match="step_fraction must be finite"):
        apply_rigid_increment((particle,), np.zeros(6), step_fraction=-1.0)
    with pytest.raises(ValueError, match="trust_scale must be finite"):
        assemble_contact_qp(
            (particle,), evaluation, tolerance=1.0e-12, trust_scale=1.0e-5
        )
    with pytest.raises(ValueError, match="requires 3-D particles"):
        assemble_contact_qp((), evaluation, tolerance=1.0e-12)
