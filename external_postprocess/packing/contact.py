"""Contactos SAT convexos, penalizaciones de pared, fuerzas, torques y traslaciones.

La fase estrecha delega deliberadamente en la implementación SAT probada de
``external_postprocess.placement``. Las únicas funciones privadas utilizadas
son la consulta de penetración mínima y su fase amplia AABB determinista;
concentrar esa dependencia aquí facilita una futura migración a una API SAT
pública.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..placement import (
    PlacedParticle,
    _aabb_candidate_pairs as _placement_candidate_pairs,
    _penetration_axis as _placement_penetration_axis,
)


_EPS = 64.0 * np.finfo(float).eps


@dataclass(frozen=True, eq=False)
class Contact:
    first: int
    second: int | None
    axis: np.ndarray
    depth: float
    point: np.ndarray | None = None
    kind: str = "particle"
    point_first: np.ndarray | None = None
    point_second: np.ndarray | None = None

    def __post_init__(self) -> None:
        axis = np.array(self.axis, dtype=float, copy=True)
        norm = float(np.linalg.norm(axis))
        if norm <= _EPS or not np.all(np.isfinite(axis)):
            raise ValueError("contact axis must be finite and non-zero")
        if not np.isfinite(self.depth) or self.depth <= 0.0:
            raise ValueError("contact depth must be finite and positive")
        # ``point`` era el atributo público original para ubicar el contacto.
        # Se mantiene como argumento de construcción y se exponen además los
        # dos testigos de cada cuerpo necesarios para obtener momentos físicos.
        if self.point_first is None:
            if self.point is None:
                raise ValueError("contact requires at least one witness point")
            point_first = np.array(self.point, dtype=float, copy=True)
        else:
            point_first = np.array(self.point_first, dtype=float, copy=True)
        point_second = np.array(
            point_first if self.point_second is None else self.point_second,
            dtype=float,
            copy=True,
        )
        point = np.array(
            0.5 * (point_first + point_second) if self.point is None else self.point,
            dtype=float,
            copy=True,
        )
        if (
            point.shape != axis.shape
            or point_first.shape != axis.shape
            or point_second.shape != axis.shape
            or not np.all(np.isfinite(point))
            or not np.all(np.isfinite(point_first))
            or not np.all(np.isfinite(point_second))
        ):
            raise ValueError("contact witness points must be finite and match the axis")
        axis /= norm
        for array in (axis, point, point_first, point_second):
            array.setflags(write=False)
        object.__setattr__(self, "axis", axis)
        object.__setattr__(self, "point", point)
        object.__setattr__(self, "point_first", point_first)
        object.__setattr__(self, "point_second", point_second)


@dataclass(frozen=True, eq=False)
class ContactEvaluation:
    contacts: tuple[Contact, ...]
    forces: np.ndarray
    local_energy: np.ndarray
    energy: float
    maximum_penetration: float
    maximum_force: float
    wall_contact_count: int
    torques: np.ndarray | None = None
    maximum_torque: float = 0.0

    def __post_init__(self) -> None:
        forces = np.array(self.forces, dtype=float, copy=True)
        local = np.array(self.local_energy, dtype=float, copy=True)
        torque_dimension = 3 if forces.ndim == 2 and forces.shape[1] == 3 else 1
        torques = np.array(
            np.zeros((len(forces), torque_dimension), dtype=float)
            if self.torques is None
            else self.torques,
            dtype=float,
            copy=True,
        )
        if torques.shape != (len(forces), torque_dimension):
            raise ValueError("contact torques have the wrong shape")
        if (
            not np.all(np.isfinite(forces))
            or not np.all(np.isfinite(local))
            or not np.all(np.isfinite(torques))
            or not np.isfinite(self.maximum_torque)
            or self.maximum_torque < 0.0
        ):
            raise ValueError("contact evaluation contains non-finite values")
        forces.setflags(write=False)
        local.setflags(write=False)
        torques.setflags(write=False)
        object.__setattr__(self, "forces", forces)
        object.__setattr__(self, "local_energy", local)
        object.__setattr__(self, "torques", torques)

    @property
    def contact_count(self) -> int:
        return len(self.contacts)

    @property
    def particle_contacts(self) -> tuple[Contact, ...]:
        return tuple(item for item in self.contacts if item.second is not None)


def translate_particle(particle: PlacedParticle, displacement: np.ndarray) -> PlacedParticle:
    """Traslada una partícula y conserva las direcciones SAT reutilizables."""

    delta = np.asarray(displacement, dtype=float)
    if delta.shape != (particle.dimension,) or not np.all(np.isfinite(delta)):
        raise ValueError("translation has the wrong dimension or is non-finite")
    return PlacedParticle(
        particle_id=particle.particle_id,
        class_id=particle.class_id,
        size_bin=particle.size_bin,
        diameter=particle.diameter,
        target_measure=particle.target_measure,
        elongated=particle.elongated,
        target_aspect_ratio=particle.target_aspect_ratio,
        center=particle.center + delta,
        orientation=particle.orientation,
        vertices=particle.vertices + delta,
        facets=particle.facets,
        aspect_ratio=particle.aspect_ratio,
        measure=particle.measure,
        _sat_center=particle._sat_center + delta,
        _sat_radius=particle._sat_radius,
        _sat_face_axes=particle._sat_face_axes,
        _sat_edge_vectors=particle._sat_edge_vectors,
    )


def translate_within_box(
    particle: PlacedParticle,
    displacement: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> tuple[PlacedParticle, np.ndarray]:
    """Traslada en la dirección solicitada hasta encontrar la primera pared."""

    requested = np.asarray(displacement, dtype=float)
    if requested.shape != (particle.dimension,) or not np.all(np.isfinite(requested)):
        raise ValueError("translation has the wrong dimension or is non-finite")
    minimum = np.min(particle.vertices, axis=0)
    maximum = np.max(particle.vertices, axis=0)
    fraction = 1.0
    for axis, component in enumerate(requested):
        if component > _EPS:
            fraction = min(
                fraction,
                max(0.0, float((upper[axis] - maximum[axis]) / component)),
            )
        elif component < -_EPS:
            fraction = min(
                fraction,
                max(0.0, float((lower[axis] - minimum[axis]) / component)),
            )
    applied = requested * min(1.0, fraction)
    return translate_particle(particle, applied), applied


def clamp_particle_to_box(
    particle: PlacedParticle, lower: np.ndarray, upper: np.ndarray
) -> tuple[PlacedParticle, np.ndarray]:
    """Aplica la traslación única por componentes que garantiza la contención."""

    minimum = np.min(particle.vertices, axis=0)
    maximum = np.max(particle.vertices, axis=0)
    if np.any(maximum - minimum > upper - lower + _EPS):
        raise ValueError(f"particle {particle.particle_id!r} cannot fit inside the box")
    displacement = np.zeros(particle.dimension, dtype=float)
    displacement += np.maximum(lower - minimum, 0.0)
    displaced_maximum = maximum + displacement
    displacement -= np.maximum(displaced_maximum - upper, 0.0)
    return translate_particle(particle, displacement), displacement


def candidate_pairs(
    particles: Sequence[PlacedParticle], tolerance: float, clearance: float = 0.0
) -> tuple[tuple[int, int], ...]:
    """Obtiene pares AABB conservadores y deterministas de la fase amplia histórica."""

    return tuple(_placement_candidate_pairs(particles, tolerance, clearance))


def _deduplicate_points(points: Sequence[np.ndarray], tolerance: float) -> np.ndarray:
    """Devuelve puntos distintos numéricamente y ordenados lexicográficamente."""

    if not points:
        return np.empty((0, 2), dtype=float)
    ordered = sorted(
        (np.asarray(point, dtype=float) for point in points),
        key=lambda point: tuple(float(value) for value in point),
    )
    unique: list[np.ndarray] = []
    for point in ordered:
        if not unique or float(np.linalg.norm(point - unique[-1])) > tolerance:
            unique.append(point)
    return np.asarray(unique, dtype=float)


def _cross_2d(first: np.ndarray, second: np.ndarray) -> float:
    return float(first[0] * second[1] - first[1] * second[0])


def _convex_hull_2d(points: np.ndarray, tolerance: float) -> np.ndarray:
    """Devuelve una envolvente antihoraria formada solo por vértices extremos."""

    values = _deduplicate_points(tuple(points), tolerance)
    if len(values) <= 2:
        return values

    def half(sequence: np.ndarray) -> list[np.ndarray]:
        result: list[np.ndarray] = []
        for point in sequence:
            while len(result) >= 2:
                turn = _cross_2d(result[-1] - result[-2], point - result[-1])
                scale = max(
                    1.0,
                    float(np.linalg.norm(result[-1] - result[-2])),
                    float(np.linalg.norm(point - result[-1])),
                )
                if turn > tolerance * scale:
                    break
                result.pop()
            result.append(point)
        return result

    lower = half(values)
    upper = half(values[::-1])
    return np.asarray(lower[:-1] + upper[:-1], dtype=float)


def _point_on_segment(
    point: np.ndarray, start: np.ndarray, end: np.ndarray, tolerance: float
) -> bool:
    edge = end - start
    length_squared = float(np.dot(edge, edge))
    if length_squared <= tolerance**2:
        return bool(np.linalg.norm(point - start) <= tolerance)
    parameter = float(np.dot(point - start, edge) / length_squared)
    parameter_tolerance = tolerance / np.sqrt(length_squared)
    if parameter < -parameter_tolerance or parameter > 1.0 + parameter_tolerance:
        return False
    closest = start + np.clip(parameter, 0.0, 1.0) * edge
    return bool(np.linalg.norm(point - closest) <= tolerance)


def _point_in_hull(point: np.ndarray, hull: np.ndarray, tolerance: float) -> bool:
    if len(hull) == 0:
        return False
    if len(hull) == 1:
        return bool(np.linalg.norm(point - hull[0]) <= tolerance)
    if len(hull) == 2:
        return _point_on_segment(point, hull[0], hull[1], tolerance)
    return all(
        _cross_2d(edge, point - hull[index])
        >= -tolerance * max(float(np.linalg.norm(edge)), tolerance)
        for index in range(len(hull))
        for edge in (hull[(index + 1) % len(hull)] - hull[index],)
    )


def _hull_edges(hull: np.ndarray) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    if len(hull) <= 1:
        return ()
    if len(hull) == 2:
        return ((hull[0], hull[1]),)
    return tuple(
        (hull[index], hull[(index + 1) % len(hull)])
        for index in range(len(hull))
    )


def _segment_intersections(
    first_start: np.ndarray,
    first_end: np.ndarray,
    second_start: np.ndarray,
    second_end: np.ndarray,
    tolerance: float,
) -> list[np.ndarray]:
    """Devuelve el punto o los extremos de la intersección de segmentos 2D."""

    first_direction = first_end - first_start
    second_direction = second_end - second_start
    difference = second_start - first_start
    denominator = _cross_2d(first_direction, second_direction)
    scale = max(
        1.0,
        float(np.linalg.norm(first_direction)),
        float(np.linalg.norm(second_direction)),
    )
    if abs(denominator) > tolerance * scale:
        first_parameter = _cross_2d(difference, second_direction) / denominator
        second_parameter = _cross_2d(difference, first_direction) / denominator
        first_parameter_tolerance = tolerance / max(
            float(np.linalg.norm(first_direction)), tolerance
        )
        second_parameter_tolerance = tolerance / max(
            float(np.linalg.norm(second_direction)), tolerance
        )
        if (
            -first_parameter_tolerance
            <= first_parameter
            <= 1.0 + first_parameter_tolerance
            and -second_parameter_tolerance
            <= second_parameter
            <= 1.0 + second_parameter_tolerance
        ):
            return [
                first_start
                + np.clip(first_parameter, 0.0, 1.0) * first_direction
            ]
        return []
    if abs(_cross_2d(difference, first_direction)) > tolerance * scale:
        return []
    candidates = []
    for point, start, end in (
        (first_start, second_start, second_end),
        (first_end, second_start, second_end),
        (second_start, first_start, first_end),
        (second_end, first_start, first_end),
    ):
        if _point_on_segment(point, start, end, tolerance):
            candidates.append(point)
    return list(_deduplicate_points(candidates, tolerance))


def _hull_centroid(hull: np.ndarray, tolerance: float) -> np.ndarray:
    if len(hull) == 1:
        return np.array(hull[0], copy=True)
    if len(hull) == 2:
        return 0.5 * (hull[0] + hull[1])
    doubled_area = 0.0
    weighted = np.zeros(2, dtype=float)
    for index, start in enumerate(hull):
        end = hull[(index + 1) % len(hull)]
        cross = _cross_2d(start, end)
        doubled_area += cross
        weighted += (start + end) * cross
    if abs(doubled_area) <= tolerance**2:
        return np.mean(hull, axis=0)
    return weighted / (3.0 * doubled_area)


def _closest_point_on_segment(
    point: np.ndarray, start: np.ndarray, end: np.ndarray
) -> np.ndarray:
    edge = end - start
    length_squared = float(np.dot(edge, edge))
    if length_squared <= _EPS**2:
        return np.array(start, copy=True)
    parameter = float(np.dot(point - start, edge) / length_squared)
    return start + np.clip(parameter, 0.0, 1.0) * edge


def _closest_points_between_hulls(
    first: np.ndarray, second: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Obtiene los puntos de frontera deterministas más cercanos entre dos envolventes."""

    candidates: list[tuple[np.ndarray, np.ndarray]] = []
    if len(second) == 1:
        candidates.extend((point, second[0]) for point in first)
    else:
        for point in first:
            for start, end in _hull_edges(second):
                candidates.append((point, _closest_point_on_segment(point, start, end)))
    if len(first) == 1:
        candidates.extend((first[0], point) for point in second)
    else:
        for point in second:
            for start, end in _hull_edges(first):
                candidates.append((_closest_point_on_segment(point, start, end), point))
    if not candidates:
        raise ValueError("support feature hulls must not be empty")
    return min(
        candidates,
        key=lambda pair: (
            float(np.dot(pair[0] - pair[1], pair[0] - pair[1])),
            *(float(value) for value in pair[0]),
            *(float(value) for value in pair[1]),
        ),
    )


def _common_points_in_hulls(
    first: np.ndarray, second: np.ndarray, tolerance: float
) -> tuple[np.ndarray, np.ndarray]:
    """Elige puntos coincidentes del múltiple o rasgos válidos más cercanos."""

    candidates: list[np.ndarray] = []
    candidates.extend(point for point in first if _point_in_hull(point, second, tolerance))
    candidates.extend(point for point in second if _point_in_hull(point, first, tolerance))
    for first_start, first_end in _hull_edges(first):
        for second_start, second_end in _hull_edges(second):
            candidates.extend(
                _segment_intersections(
                    first_start,
                    first_end,
                    second_start,
                    second_end,
                    tolerance,
                )
            )
    if candidates:
        intersection = _convex_hull_2d(np.asarray(candidates), tolerance)
        centroid = _hull_centroid(intersection, tolerance)
        return centroid, np.array(centroid, copy=True)

    # Los rasgos de soporte SAT exactos se intersecan tangencialmente. El
    # redondeo y los rasgos casi degenerados pueden dejar un espacio
    # microscópico; se conserva un testigo en cada rasgo real en vez de crear
    # un punto medio fuera de ambas superficies.
    closest_first, closest_second = _closest_points_between_hulls(first, second)
    if float(np.linalg.norm(closest_first - closest_second)) > tolerance:
        raise ValueError("SAT support features do not overlap in the tangent plane")
    return closest_first, closest_second


def _tangent_basis(axis: np.ndarray) -> np.ndarray:
    """Devuelve columnas ortonormales que abarcan el plano normal a ``axis``."""

    if len(axis) == 2:
        return np.asarray([[-axis[1]], [axis[0]]], dtype=float)
    reference = np.zeros(3, dtype=float)
    reference[int(np.argmin(np.abs(axis)))] = 1.0
    first = reference - float(np.dot(reference, axis)) * axis
    first /= np.linalg.norm(first)
    second = np.cross(axis, first)
    return np.column_stack((first, second))


def _support_feature(
    vertices: np.ndarray,
    axis: np.ndarray,
    *,
    maximum: bool,
    tolerance: float,
) -> tuple[np.ndarray, float]:
    projections = vertices @ axis
    extreme = float(np.max(projections) if maximum else np.min(projections))
    scale = max(1.0, float(np.max(np.linalg.norm(vertices, axis=1))))
    feature_tolerance = max(16.0 * _EPS * scale, tolerance)
    if maximum:
        selected = vertices[projections >= extreme - feature_tolerance]
    else:
        selected = vertices[projections <= extreme + feature_tolerance]
    return selected, extreme


def _pair_witness_points(
    first: PlacedParticle,
    second: PlacedParticle,
    axis: np.ndarray,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Obtiene testigos de los rasgos de soporte con una coordenada tangencial común."""

    feature_first, normal_first = _support_feature(
        first.vertices, axis, maximum=True, tolerance=tolerance
    )
    feature_second, normal_second = _support_feature(
        second.vertices, axis, maximum=False, tolerance=tolerance
    )
    basis = _tangent_basis(axis)
    tangent_first = feature_first @ basis
    tangent_second = feature_second @ basis
    feature_tolerance = max(
        32.0 * _EPS,
        tolerance,
        32.0
        * _EPS
        * max(
            1.0,
            float(np.max(np.abs(tangent_first))),
            float(np.max(np.abs(tangent_second))),
        ),
    )
    if first.dimension == 2:
        first_lower = float(np.min(tangent_first))
        first_upper = float(np.max(tangent_first))
        second_lower = float(np.min(tangent_second))
        second_upper = float(np.max(tangent_second))
        lower = max(first_lower, second_lower)
        upper = min(first_upper, second_upper)
        if lower <= upper + feature_tolerance:
            common = (lower + upper) * 0.5
            tangent_first_witness = np.asarray(
                [np.clip(common, first_lower, first_upper)], dtype=float
            )
            tangent_second_witness = np.asarray(
                [np.clip(common, second_lower, second_upper)], dtype=float
            )
        else:
            raise ValueError(
                "SAT support features do not overlap in the tangent direction"
            )
    else:
        hull_first = _convex_hull_2d(tangent_first, feature_tolerance)
        hull_second = _convex_hull_2d(tangent_second, feature_tolerance)
        tangent_first_witness, tangent_second_witness = _common_points_in_hulls(
            hull_first, hull_second, feature_tolerance
        )
    point_first = basis @ tangent_first_witness + normal_first * axis
    point_second = basis @ tangent_second_witness + normal_second * axis
    return point_first, point_second


def _wall_surface_centroid(
    particle: PlacedParticle,
    coordinate: int,
    *,
    maximum: bool,
    tolerance: float,
) -> np.ndarray:
    """Calcula el centroide geométrico del rasgo de soporte orientado a la pared."""

    axis = np.zeros(particle.dimension, dtype=float)
    axis[coordinate] = 1.0
    feature, normal_coordinate = _support_feature(
        particle.vertices, axis, maximum=maximum, tolerance=tolerance
    )
    basis = _tangent_basis(axis)
    projected = feature @ basis
    feature_tolerance = max(
        tolerance,
        32.0 * _EPS * max(1.0, float(np.max(np.abs(projected)))),
    )
    if particle.dimension == 2:
        tangent = np.asarray(
            [0.5 * (float(np.min(projected)) + float(np.max(projected)))],
            dtype=float,
        )
    else:
        tangent = _hull_centroid(
            _convex_hull_2d(projected, feature_tolerance), feature_tolerance
        )
    return basis @ tangent + normal_coordinate * axis


def _contact_moment(lever: np.ndarray, force: np.ndarray) -> np.ndarray:
    """Calcula un momento 3D o el momento escalar perpendicular al plano en 2D."""

    if len(lever) == 3:
        return np.cross(lever, force)
    return np.asarray([lever[0] * force[1] - lever[1] * force[0]], dtype=float)


def pair_contact(
    first_index: int,
    second_index: int,
    particles: Sequence[PlacedParticle],
    *,
    tolerance: float,
    clearance: float = 0.0,
) -> Contact | None:
    first = particles[first_index]
    second = particles[second_index]
    penetration = _placement_penetration_axis(first, second, tolerance, clearance)
    if penetration is None:
        return None
    axis, depth = penetration
    point_first, point_second = _pair_witness_points(
        first, second, axis, tolerance
    )
    return Contact(
        first_index,
        second_index,
        axis,
        depth,
        point=0.5 * (point_first + point_second),
        kind="particle",
        point_first=point_first,
        point_second=point_second,
    )


def _wall_contacts(
    index: int,
    particle: PlacedParticle,
    lower: np.ndarray,
    upper: np.ndarray,
    tolerance: float,
    clearance: float,
) -> list[Contact]:
    contacts: list[Contact] = []
    minimum = np.min(particle.vertices, axis=0)
    maximum = np.max(particle.vertices, axis=0)
    dimension = particle.dimension
    for coordinate in range(dimension):
        low_depth = float(lower[coordinate] + clearance - minimum[coordinate])
        if low_depth > tolerance:
            axis = np.zeros(dimension)
            axis[coordinate] = 1.0
            point_first = _wall_surface_centroid(
                particle, coordinate, maximum=False, tolerance=tolerance
            )
            point_second = np.array(point_first, copy=True)
            point_second[coordinate] = lower[coordinate] + clearance
            contacts.append(
                Contact(
                    index,
                    None,
                    axis,
                    low_depth,
                    point=0.5 * (point_first + point_second),
                    kind="wall_lower",
                    point_first=point_first,
                    point_second=point_second,
                )
            )
        high_depth = float(maximum[coordinate] - (upper[coordinate] - clearance))
        if high_depth > tolerance:
            axis = np.zeros(dimension)
            axis[coordinate] = -1.0
            point_first = _wall_surface_centroid(
                particle, coordinate, maximum=True, tolerance=tolerance
            )
            point_second = np.array(point_first, copy=True)
            point_second[coordinate] = upper[coordinate] - clearance
            contacts.append(
                Contact(
                    index,
                    None,
                    axis,
                    high_depth,
                    point=0.5 * (point_first + point_second),
                    kind="wall_upper",
                    point_first=point_first,
                    point_second=point_second,
                )
            )
    return contacts


def evaluate_contacts(
    particles: Sequence[PlacedParticle],
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    tolerance: float,
    clearance: float = 0.0,
    stiffness: float = 1.0,
) -> ContactEvaluation:
    """Evalúa todas las penalizaciones SAT y de pared en un estado inmutable.

    En 3D, ``torques`` tiene forma ``(N, 3)``. En 2D tiene forma ``(N, 1)`` y
    su único componente es el momento escalar con signo perpendicular al plano.
    """

    if tolerance < 0.0 or clearance < 0.0 or stiffness <= 0.0:
        raise ValueError("invalid contact tolerance, clearance, or stiffness")
    count = len(particles)
    dimension = particles[0].dimension if particles else len(lower)
    forces = np.zeros((count, dimension), dtype=float)
    torque_dimension = 3 if dimension == 3 else 1
    torques = np.zeros((count, torque_dimension), dtype=float)
    local_energy = np.zeros(count, dtype=float)
    contacts: list[Contact] = []
    total_energy = 0.0
    maximum_penetration = 0.0
    wall_count = 0

    for first, second in candidate_pairs(particles, tolerance, clearance):
        contact = pair_contact(
            first,
            second,
            particles,
            tolerance=tolerance,
            clearance=clearance,
        )
        if contact is None:
            continue
        value = 0.5 * stiffness * contact.depth**2
        force = stiffness * contact.depth * contact.axis
        force_first = -force
        force_second = force
        forces[first] += force_first
        forces[second] += force_second
        torques[first] += _contact_moment(
            contact.point_first - particles[first].center, force_first
        )
        torques[second] += _contact_moment(
            contact.point_second - particles[second].center, force_second
        )
        local_energy[first] += 0.5 * value
        local_energy[second] += 0.5 * value
        total_energy += value
        maximum_penetration = max(maximum_penetration, contact.depth)
        contacts.append(contact)

    for index, particle in enumerate(particles):
        for contact in _wall_contacts(
            index, particle, lower, upper, tolerance, clearance
        ):
            value = 0.5 * stiffness * contact.depth**2
            force = stiffness * contact.depth * contact.axis
            forces[index] += force
            torques[index] += _contact_moment(
                contact.point_first - particle.center, force
            )
            local_energy[index] += value
            total_energy += value
            maximum_penetration = max(maximum_penetration, contact.depth)
            wall_count += 1
            contacts.append(contact)

    maximum_force = (
        float(np.max(np.linalg.norm(forces, axis=1))) if len(forces) else 0.0
    )
    maximum_torque = (
        float(np.max(np.linalg.norm(torques, axis=1))) if len(torques) else 0.0
    )
    return ContactEvaluation(
        tuple(contacts),
        forces,
        local_energy,
        float(total_energy),
        float(maximum_penetration),
        maximum_force,
        wall_count,
        torques,
        maximum_torque,
    )


def local_energy_for_candidate(
    index: int,
    candidate: PlacedParticle,
    particles: Sequence[PlacedParticle],
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    tolerance: float,
    clearance: float = 0.0,
    stiffness: float = 1.0,
    aabb_minimums: np.ndarray | None = None,
    aabb_maximums: np.ndarray | None = None,
) -> tuple[float, int, float]:
    """Calcula energía, contactos y profundidad local sin modificar la población.

    Los límites opcionales sirven como caché para evaluar repetidamente
    candidatos frente a la misma población. La prueba AABB es conservadora;
    SAT sigue siendo la autoridad para cada par que la supera.
    """

    if (aabb_minimums is None) != (aabb_maximums is None):
        raise ValueError("both AABB bound arrays must be supplied together")
    if aabb_minimums is None:
        minimums = np.asarray(
            [np.min(particle.vertices, axis=0) for particle in particles],
            dtype=float,
        )
        maximums = np.asarray(
            [np.max(particle.vertices, axis=0) for particle in particles],
            dtype=float,
        )
    else:
        minimums = np.asarray(aabb_minimums, dtype=float)
        maximums = np.asarray(aabb_maximums, dtype=float)
    expected_shape = (len(particles), candidate.dimension)
    if minimums.shape != expected_shape or maximums.shape != expected_shape:
        raise ValueError("AABB bound arrays do not match the population")
    if not np.all(np.isfinite(minimums)) or not np.all(np.isfinite(maximums)):
        raise ValueError("AABB bound arrays must be finite")
    if np.any(maximums < minimums):
        raise ValueError("AABB maximums cannot be below their minimums")

    padding = clearance + tolerance
    candidate_minimum = np.min(candidate.vertices, axis=0) - padding
    candidate_maximum = np.max(candidate.vertices, axis=0) + padding

    total = 0.0
    count = 0
    maximum = 0.0
    possible = np.all(maximums >= candidate_minimum, axis=1) & np.all(
        minimums <= candidate_maximum, axis=1
    )
    possible[index] = False
    for other_index in np.flatnonzero(possible):
        other = particles[int(other_index)]
        penetration = _placement_penetration_axis(candidate, other, tolerance, clearance)
        if penetration is None:
            continue
        depth = penetration[1]
        total += 0.5 * stiffness * depth**2
        count += 1
        maximum = max(maximum, depth)
    for contact in _wall_contacts(index, candidate, lower, upper, tolerance, clearance):
        total += 0.5 * stiffness * contact.depth**2
        count += 1
        maximum = max(maximum, contact.depth)
    return float(total), count, float(maximum)


__all__ = [
    "Contact",
    "ContactEvaluation",
    "candidate_pairs",
    "clamp_particle_to_box",
    "evaluate_contacts",
    "local_energy_for_candidate",
    "pair_contact",
    "translate_particle",
    "translate_within_box",
]
