"""Puertas auditables para validar geometrías y archivos externos generados."""

from __future__ import annotations

import csv
from dataclasses import asdict, is_dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .shape_generation import (
    measure_aspect_ratio,
    minimum_parallel_separation_degrees,
    radial_symmetry_break_index,
    shape_irregularity_index,
)


class ValidationError(ValueError):
    """Indica que un caso generado no satisface una puerta de aceptación."""


def _value(item: object, name: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(name, default)
    return getattr(item, name, default)


def _vertices(item: object) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(value) for value in point) for point in _value(item, "vertices", ()))


def _facets(item: object) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(index) for index in face) for face in _value(item, "facets", _value(item, "faces", ())))


def polygon_signed_area(vertices: Sequence[Sequence[float]]) -> float:
    return 0.5 * math.fsum(
        vertices[index][0] * vertices[(index + 1) % len(vertices)][1]
        - vertices[(index + 1) % len(vertices)][0] * vertices[index][1]
        for index in range(len(vertices))
    )


def polyhedron_signed_volume(vertices: Sequence[Sequence[float]], facets: Sequence[Sequence[int]]) -> float:
    """Devuelve el volumen de caras poligonales sin depender de su orientación."""

    if not vertices:
        return 0.0
    center = np.mean(np.asarray(vertices, dtype=float), axis=0)
    volume = 0.0
    for face in facets:
        if len(face) < 3:
            continue
        face_points = np.asarray([vertices[index] for index in face], dtype=float)
        face_center = np.mean(face_points, axis=0)
        normal = np.cross(face_points[1] - face_points[0], face_points[2] - face_points[0])
        ordered = tuple(face)
        if float(np.dot(normal, face_center - center)) < 0.0:
            ordered = tuple(reversed(ordered))
        first = np.asarray(vertices[ordered[0]], dtype=float)
        for index in range(1, len(ordered) - 1):
            second = np.asarray(vertices[ordered[index]], dtype=float)
            third = np.asarray(vertices[ordered[index + 1]], dtype=float)
            volume += float(np.dot(first, np.cross(second, third))) / 6.0
    return volume


def _minimum_edge(vertices: Sequence[Sequence[float]], facets: Sequence[Sequence[int]]) -> float:
    if facets:
        edges = {
            tuple(sorted((face[index], face[(index + 1) % len(face)])))
            for face in facets
            for index in range(len(face))
        }
    else:
        edges = {(index, (index + 1) % len(vertices)) for index in range(len(vertices))}
    return min(
        math.dist(vertices[first], vertices[second]) for first, second in edges
    ) if edges else 0.0


def _minimum_face_area(
    vertices: Sequence[Sequence[float]], facets: Sequence[Sequence[int]]
) -> float | None:
    if not facets:
        return None
    minimum = math.inf
    for face in facets:
        anchor = np.asarray(vertices[face[0]], dtype=float)
        area = 0.0
        for index in range(1, len(face) - 1):
            second = np.asarray(vertices[face[index]], dtype=float)
            third = np.asarray(vertices[face[index + 1]], dtype=float)
            area += 0.5 * float(np.linalg.norm(np.cross(second - anchor, third - anchor)))
        minimum = min(minimum, area)
    return minimum if math.isfinite(minimum) else None


def _simple_convex_polygon(vertices: Sequence[Sequence[float]], tolerance: float) -> bool:
    turns: list[float] = []
    for index in range(len(vertices)):
        a = vertices[index]
        b = vertices[(index + 1) % len(vertices)]
        c = vertices[(index + 2) % len(vertices)]
        turn = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if abs(turn) > tolerance:
            turns.append(turn)
    return bool(turns) and (all(value > 0.0 for value in turns) or all(value < 0.0 for value in turns))


def _closed_polyhedron(facets: Sequence[Sequence[int]]) -> bool:
    incidence: dict[tuple[int, int], list[int]] = {}
    for face in facets:
        for index, first in enumerate(face):
            second = face[(index + 1) % len(face)]
            edge = tuple(sorted((first, second)))
            incidence.setdefault(edge, []).append(1 if first < second else -1)
    return bool(incidence) and all(
        len(directions) == 2 and sum(directions) == 0
        for directions in incidence.values()
    )


def shape_fingerprint(
    vertices: Sequence[Sequence[float]],
    facets: Sequence[Sequence[int]] = (),
    *,
    quantization_digits: int = 10,
) -> str:
    """Huella geométrica invariante ante traslación, rotación y escala uniforme.

    La huella combina todas las distancias entre vértices, aristas, áreas de
    cara y la valencia de cada cara. La cuantización absorbe únicamente el ruido
    de punto flotante producido por transformaciones rígidas; no convierte
    geometrías visualmente distintas en una misma plantilla.
    """

    points = np.asarray(vertices, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] not in (2, 3)
        or len(points) < points.shape[1] + 1
        or not np.all(np.isfinite(points))
    ):
        raise ValueError("shape fingerprint requires finite full-dimensional vertices")
    if (
        isinstance(quantization_digits, bool)
        or not isinstance(quantization_digits, int)
        or not 6 <= quantization_digits <= 14
    ):
        raise ValueError("quantization_digits must be an integer in [6, 14]")
    centered = points - np.mean(points, axis=0)
    pairwise = np.linalg.norm(
        centered[:, None, :] - centered[None, :, :], axis=2
    )[np.triu_indices(len(points), 1)]
    scale = float(np.sqrt(np.mean(np.square(pairwise))))
    if not math.isfinite(scale) or scale <= np.finfo(float).eps:
        raise ValueError("shape fingerprint is undefined for a degenerate shape")

    if points.shape[1] == 2:
        edges = tuple((index, (index + 1) % len(points)) for index in range(len(points)))
        face_sizes = [len(points)]
        face_areas = [abs(polygon_signed_area(points))]
    else:
        normalized_facets = tuple(tuple(int(index) for index in face) for face in facets)
        if not normalized_facets:
            raise ValueError("3-D shape fingerprint requires facets")
        edges = tuple(
            sorted(
                {
                    tuple(sorted((first, face[(index + 1) % len(face)])))
                    for face in normalized_facets
                    for index, first in enumerate(face)
                }
            )
        )
        face_sizes = sorted(len(face) for face in normalized_facets)
        face_areas = []
        for face in normalized_facets:
            face_points = points[np.asarray(face, dtype=int)]
            area = 0.0
            for index in range(1, len(face_points) - 1):
                area += 0.5 * float(
                    np.linalg.norm(
                        np.cross(
                            face_points[index] - face_points[0],
                            face_points[index + 1] - face_points[0],
                        )
                    )
                )
            face_areas.append(area)

    factor = 10**quantization_digits

    def quantized(values: Sequence[float], denominator: float) -> list[int]:
        normalized = np.sort(np.asarray(values, dtype=float) / denominator)
        if not np.all(np.isfinite(normalized)):
            raise ValueError("shape fingerprint contains a non-finite feature")
        return [int(value) for value in np.rint(normalized * factor)]

    edge_lengths = [float(np.linalg.norm(points[first] - points[second])) for first, second in edges]
    payload = {
        "dimension": int(points.shape[1]),
        "vertex_count": len(points),
        "face_vertex_counts": face_sizes,
        "pair_distances": quantized(pairwise, scale),
        "edge_lengths": quantized(edge_lengths, scale),
        "face_areas": quantized(face_areas, scale * scale),
    }
    encoded = json.dumps(
        payload, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def validate_shape_diversity(
    particles: Sequence[object],
    *,
    minimum_unique_fraction: float = 0.99,
    maximum_fingerprint_multiplicity: int = 2,
    require_face_count_diversity: bool = True,
    require_irregularity_diversity: bool = True,
) -> dict[str, Any]:
    """Comprueba que una población no reutiliza una plantilla geométrica."""

    if (
        not math.isfinite(minimum_unique_fraction)
        or not 0.0 <= minimum_unique_fraction <= 1.0
    ):
        raise ValueError("minimum_unique_fraction must be in [0, 1]")
    if (
        isinstance(maximum_fingerprint_multiplicity, bool)
        or not isinstance(maximum_fingerprint_multiplicity, int)
        or maximum_fingerprint_multiplicity < 1
    ):
        raise ValueError("maximum_fingerprint_multiplicity must be positive")
    if not isinstance(require_face_count_diversity, bool) or not isinstance(
        require_irregularity_diversity, bool
    ):
        raise ValueError("diversity requirements must be boolean")

    fingerprints: list[str] = []
    face_counts: list[int] = []
    irregularities: list[float] = []
    for particle in particles:
        vertices = _vertices(particle)
        facets = _facets(particle)
        fingerprints.append(shape_fingerprint(vertices, facets))
        face_counts.append(len(vertices) if len(vertices[0]) == 2 else len(facets))
        irregularities.append(
            shape_irregularity_index(np.asarray(vertices, dtype=float), facets)
        )

    counts: dict[str, int] = {}
    for fingerprint in fingerprints:
        counts[fingerprint] = counts.get(fingerprint, 0) + 1
    particle_count = len(fingerprints)
    unique_count = len(counts)
    unique_fraction = unique_count / particle_count if particle_count else 1.0
    maximum_multiplicity = max(counts.values(), default=0)
    distinct_face_counts = sorted(set(face_counts))
    distinct_irregularity_count = len(
        {round(value, 12) for value in irregularities}
    )
    population_diversity_applicable = particle_count >= 2
    problems: list[str] = []
    if unique_fraction + 1.0e-15 < minimum_unique_fraction:
        problems.append(
            f"fracción de huellas únicas {unique_fraction:.8g} < {minimum_unique_fraction:.8g}"
        )
    if maximum_multiplicity > maximum_fingerprint_multiplicity:
        problems.append(
            "una plantilla aparece "
            f"{maximum_multiplicity} veces > {maximum_fingerprint_multiplicity}"
        )
    if (
        require_face_count_diversity
        and population_diversity_applicable
        and len(distinct_face_counts) < 2
    ):
        problems.append("la población reutiliza un único conteo de caras/lados")
    if (
        require_irregularity_diversity
        and population_diversity_applicable
        and distinct_irregularity_count < 2
    ):
        problems.append("la irregularidad es constante en toda la población")

    repeated = sorted(
        (
            {"fingerprint_sha256": fingerprint, "multiplicity": multiplicity}
            for fingerprint, multiplicity in counts.items()
            if multiplicity > 1
        ),
        key=lambda item: (-item["multiplicity"], item["fingerprint_sha256"]),
    )
    return {
        "valid": not problems,
        "particle_count": particle_count,
        "unique_fingerprint_count": unique_count,
        "unique_fingerprint_fraction": unique_fraction,
        "required_minimum_unique_fraction": minimum_unique_fraction,
        "maximum_fingerprint_multiplicity": maximum_multiplicity,
        "allowed_maximum_fingerprint_multiplicity": maximum_fingerprint_multiplicity,
        "distinct_face_counts": distinct_face_counts,
        "face_count_diversity_required": require_face_count_diversity,
        "distinct_irregularity_count": distinct_irregularity_count,
        "irregularity_diversity_required": require_irregularity_diversity,
        "repeated_fingerprints": repeated,
        "problems": problems,
    }


def _aabb_candidate_pairs(
    particles: Sequence[object], tolerance: float
):
    """Produce solo pares cuyas cajas alineadas pueden solaparse."""

    records = []
    for index, particle in enumerate(particles):
        vertices = np.asarray(_vertices(particle), dtype=float)
        records.append((index, np.min(vertices, axis=0), np.max(vertices, axis=0)))
    records.sort(key=lambda item: (float(item[1][0]), item[0]))
    active: list[tuple[int, np.ndarray, np.ndarray]] = []
    for current in records:
        current_index, current_minimum, current_maximum = current
        active = [
            item
            for item in active
            if item[2][0] >= current_minimum[0] - tolerance
        ]
        for other_index, other_minimum, other_maximum in active:
            if np.all(other_maximum + tolerance >= current_minimum) and np.all(
                current_maximum + tolerance >= other_minimum
            ):
                first, second = sorted((other_index, current_index))
                yield particles[first], particles[second], first, second
        active.append(current)


def validate_geometry(
    particles: Sequence[object],
    domain: Sequence[float],
    *,
    expected_fraction: float | None = None,
    expected_elongated_fraction: float | None = None,
    maximum_aspect_ratio: float | None = None,
    face_count_range: tuple[int, int] | None = None,
    measure_tolerance: float = 1.0e-8,
    overlap_tolerance: float = 1.0e-10,
    minimum_feature_size: float = 0.0,
    minimum_irregularity: float = 0.0,
    minimum_parallel_angle_degrees: float = 0.0,
    minimum_radial_separation_ratio: float = 0.0,
    minimum_unique_shape_fraction: float | None = None,
    maximum_shape_fingerprint_multiplicity: int | None = None,
    require_face_count_diversity: bool = False,
    require_irregularity_diversity: bool = False,
) -> dict[str, Any]:
    """Valida medidas, formas, contención, solape y clases de aspecto."""

    dimension = len(domain)
    if dimension not in (2, 3) or any(not math.isfinite(v) or v <= 0.0 for v in domain):
        raise ValidationError("El dominio debe tener dos o tres longitudes finitas positivas")
    domain_measure = math.prod(domain)
    if maximum_aspect_ratio is not None and (
        not math.isfinite(maximum_aspect_ratio) or maximum_aspect_ratio < 1.0
    ):
        raise ValidationError("maximum_aspect_ratio debe ser finito y al menos 1")
    if face_count_range is not None and (
        len(face_count_range) != 2
        or any(isinstance(value, bool) or not isinstance(value, int) for value in face_count_range)
        or face_count_range[0] < 3
        or face_count_range[1] < face_count_range[0]
    ):
        raise ValidationError("face_count_range debe contener dos enteros ordenados")
    if not math.isfinite(minimum_irregularity) or minimum_irregularity < 0.0:
        raise ValidationError("minimum_irregularity debe ser finito y no negativo")
    if (
        not math.isfinite(minimum_parallel_angle_degrees)
        or not 0.0 <= minimum_parallel_angle_degrees < 90.0
    ):
        raise ValidationError(
            "minimum_parallel_angle_degrees debe estar en [0, 90)"
        )
    if (
        not math.isfinite(minimum_radial_separation_ratio)
        or minimum_radial_separation_ratio < 0.0
    ):
        raise ValidationError(
            "minimum_radial_separation_ratio debe ser finito y no negativo"
        )
    problems: list[str] = []
    measures: list[float] = []
    aspect_ratios: list[float] = []
    face_counts: list[int] = []
    minimum_edges: list[float] = []
    minimum_face_areas: list[float] = []
    irregularities: list[float] = []
    parallel_angles: list[float] = []
    radial_separations: list[float] = []
    for ordinal, particle in enumerate(particles, start=1):
        particle_id = int(_value(particle, "particle_id", ordinal))
        vertices = _vertices(particle)
        facets = _facets(particle)
        face_count = len(vertices) if dimension == 2 else len(facets)
        face_counts.append(face_count)
        if face_count_range is not None and not (
            face_count_range[0] <= face_count <= face_count_range[1]
        ):
            problems.append(
                f"particle {particle_id}: tiene {face_count} caras/lados fuera de "
                f"[{face_count_range[0]}, {face_count_range[1]}]"
            )
        if len(vertices) < dimension + 1 or any(len(point) != dimension for point in vertices):
            problems.append(f"particle {particle_id}: conectividad {dimension}D invalida")
            continue
        if any(not math.isfinite(value) for point in vertices for value in point):
            problems.append(f"particle {particle_id}: coordenada no finita")
        try:
            irregularity = shape_irregularity_index(
                np.asarray(vertices, dtype=float), facets
            )
            parallel_angle = minimum_parallel_separation_degrees(
                np.asarray(vertices, dtype=float), facets
            )
            radial_separation = radial_symmetry_break_index(
                np.asarray(vertices, dtype=float)
            )
        except ValueError as exc:
            problems.append(
                f"particle {particle_id}: diagnóstico de irregularidad inválido ({exc})"
            )
        else:
            irregularities.append(irregularity)
            parallel_angles.append(parallel_angle)
            radial_separations.append(radial_separation)
            if irregularity + overlap_tolerance < minimum_irregularity:
                problems.append(
                    f"particle {particle_id}: irregularidad {irregularity:.8g} < "
                    f"{minimum_irregularity:.8g}"
                )
            if parallel_angle + overlap_tolerance < minimum_parallel_angle_degrees:
                problems.append(
                    f"particle {particle_id}: separación angular mínima "
                    f"{parallel_angle:.8g}° < {minimum_parallel_angle_degrees:.8g}°"
                )
            if (
                radial_separation + overlap_tolerance
                < minimum_radial_separation_ratio
            ):
                problems.append(
                    f"particle {particle_id}: separación radial mínima "
                    f"{radial_separation:.8g} < "
                    f"{minimum_radial_separation_ratio:.8g}"
                )
        for point in vertices:
            if any(value < -overlap_tolerance or value > domain[axis] + overlap_tolerance for axis, value in enumerate(point)):
                problems.append(f"particle {particle_id}: sale del dominio")
                break
        if dimension == 2:
            signed = polygon_signed_area(vertices)
            measure = abs(signed)
            if signed <= 0.0:
                problems.append(f"particle {particle_id}: contorno no antihorario")
            if not _simple_convex_polygon(vertices, overlap_tolerance):
                problems.append(f"particle {particle_id}: poligono no convexo o degenerado")
        else:
            if not facets or not _closed_polyhedron(facets):
                problems.append(f"particle {particle_id}: superficie no cerrada")
            center = np.mean(np.asarray(vertices, dtype=float), axis=0)
            convex = True
            for face_number, face in enumerate(facets, start=1):
                points = np.asarray([vertices[index] for index in face], dtype=float)
                area_vector = np.zeros(3, dtype=float)
                for index, point in enumerate(points):
                    area_vector += np.cross(point, points[(index + 1) % len(points)])
                norm = float(np.linalg.norm(area_vector))
                if norm <= overlap_tolerance * overlap_tolerance:
                    convex = False
                    problems.append(f"particle {particle_id}: cara {face_number} degenerada")
                    continue
                normal = area_vector / norm
                face_center = np.mean(points, axis=0)
                outward_projection = float(np.dot(normal, face_center - center))
                if outward_projection <= overlap_tolerance * max(1.0, norm):
                    problems.append(
                        f"particle {particle_id}: cara {face_number} no está orientada hacia afuera"
                    )
                    normal = -normal
                anchor = points[0]
                distances = (np.asarray(vertices, dtype=float) - anchor) @ normal
                scale = max(1.0, float(np.max(np.linalg.norm(np.asarray(vertices) - center, axis=1))))
                if float(np.max(distances)) > overlap_tolerance * scale:
                    convex = False
                    problems.append(
                        f"particle {particle_id}: no es convexo en la cara {face_number}"
                    )
                if float(np.max(np.abs((points - anchor) @ normal))) > overlap_tolerance * scale:
                    problems.append(f"particle {particle_id}: cara {face_number} no plana")
                projected = np.delete(points, int(np.argmax(np.abs(normal))), axis=1)
                if not _simple_convex_polygon(projected, overlap_tolerance * scale):
                    convex = False
                    problems.append(
                        f"particle {particle_id}: cara {face_number} no es un polígono convexo simple"
                    )
            measure = abs(polyhedron_signed_volume(vertices, facets))
            if measure <= overlap_tolerance:
                problems.append(f"particle {particle_id}: volumen degenerado")
        target = float(_value(particle, "target_measure", _value(particle, "measure", measure)))
        if not math.isclose(measure, target, rel_tol=measure_tolerance, abs_tol=measure_tolerance * domain_measure):
            problems.append(
                f"particle {particle_id}: medida {measure:.17g} != objetivo {target:.17g}"
            )
        declared_aspect = float(_value(particle, "aspect_ratio", float("nan")))
        try:
            aspect = measure_aspect_ratio(np.asarray(vertices, dtype=float))
        except ValueError as exc:
            problems.append(f"particle {particle_id}: L/D geométrico inválido ({exc})")
            aspect = float("inf")
        if not math.isfinite(declared_aspect) or not math.isclose(
            declared_aspect,
            aspect,
            rel_tol=max(measure_tolerance, 2.0e-12),
            abs_tol=max(measure_tolerance, 2.0e-12),
        ):
            problems.append(
                f"particle {particle_id}: L/D declarado {declared_aspect:.8g} "
                f"difiere del geométrico {aspect:.8g}"
            )
        aspect_ratios.append(aspect)
        elongated = bool(_value(particle, "elongated", False))
        if elongated and not aspect > 3.0:
            problems.append(f"particle {particle_id}: marcada alargada pero L/D={aspect:.8g}")
        if not elongated and aspect > 3.0 + measure_tolerance:
            problems.append(f"particle {particle_id}: no alargada pero L/D={aspect:.8g}")
        if (
            maximum_aspect_ratio is not None
            and aspect > maximum_aspect_ratio + measure_tolerance
        ):
            problems.append(
                f"particle {particle_id}: L/D={aspect:.8g} excede el máximo "
                f"redondeado {maximum_aspect_ratio:.8g}"
            )
        edge = _minimum_edge(vertices, facets)
        minimum_edges.append(edge)
        if edge + overlap_tolerance < minimum_feature_size:
            problems.append(
                f"particle {particle_id}: microarista {edge:.8g} < {minimum_feature_size:.8g}"
            )
        face_area = _minimum_face_area(vertices, facets)
        if face_area is not None:
            minimum_face_areas.append(face_area)
            face_diameter = math.sqrt(4.0 * face_area / math.pi)
            if face_diameter + overlap_tolerance < minimum_feature_size:
                problems.append(
                    f"particle {particle_id}: microcara de diámetro equivalente "
                    f"{face_diameter:.8g} < {minimum_feature_size:.8g}"
                )
        measures.append(measure)

    # SAT es parte obligatoria del certificado. Un fallo interno debe propagarse
    # y cerrar la puerta en lugar de convertir una población no auditada en válida.
    from .placement import sat_overlap

    for first, second, first_index, second_index in _aabb_candidate_pairs(
        particles, overlap_tolerance
    ):
        if sat_overlap(first, second, tolerance=overlap_tolerance):
            problems.append(
                f"particles {_value(first, 'particle_id', first_index + 1)} y "
                f"{_value(second, 'particle_id', second_index + 1)} se solapan"
            )

    diversity = validate_shape_diversity(
        particles,
        minimum_unique_fraction=(
            0.0
            if minimum_unique_shape_fraction is None
            else minimum_unique_shape_fraction
        ),
        maximum_fingerprint_multiplicity=(
            max(1, len(particles))
            if maximum_shape_fingerprint_multiplicity is None
            else maximum_shape_fingerprint_multiplicity
        ),
        require_face_count_diversity=require_face_count_diversity,
        require_irregularity_diversity=require_irregularity_diversity,
    )
    if diversity["valid"] is not True:
        problems.extend(f"diversidad: {problem}" for problem in diversity["problems"])

    total_measure = math.fsum(measures)
    fraction = total_measure / domain_measure
    if expected_fraction is not None and not math.isclose(
        fraction, expected_fraction, rel_tol=measure_tolerance, abs_tol=measure_tolerance
    ):
        problems.append(
            f"fraccion de agregado {fraction:.17g} != objetivo {expected_fraction:.17g}"
        )
    elongated_count = sum(bool(_value(item, "elongated", False)) for item in particles)
    elongated_fraction = elongated_count / len(particles) if particles else 0.0
    if expected_elongated_fraction is not None and particles:
        discrete_tolerance = 0.5 / len(particles) + measure_tolerance
        if abs(elongated_fraction - expected_elongated_fraction) > discrete_tolerance:
            problems.append(
                f"fraccion alargada {elongated_fraction:.17g} fuera de tolerancia discreta"
            )
    report = {
        "valid": not problems,
        "dimension": dimension,
        "particle_count": len(particles),
        "domain_measure": domain_measure,
        "aggregate_measure": total_measure,
        "aggregate_fraction": fraction,
        "expected_aggregate_fraction": expected_fraction,
        "elongated_count": elongated_count,
        "elongated_fraction": elongated_fraction,
        "expected_elongated_fraction": expected_elongated_fraction,
        "maximum_aspect_ratio": max(aspect_ratios, default=None),
        "allowed_maximum_aspect_ratio": maximum_aspect_ratio,
        "minimum_particle_face_count": min(face_counts, default=None),
        "maximum_particle_face_count": max(face_counts, default=None),
        "allowed_face_count_range": face_count_range,
        "minimum_shape_irregularity": min(irregularities, default=None),
        "mean_shape_irregularity": (
            math.fsum(irregularities) / len(irregularities)
            if irregularities
            else None
        ),
        "required_minimum_irregularity": minimum_irregularity,
        "minimum_parallel_separation_degrees": min(parallel_angles, default=None),
        "required_minimum_parallel_angle_degrees": (
            minimum_parallel_angle_degrees
        ),
        "minimum_radial_separation_ratio": min(
            radial_separations, default=None
        ),
        "required_minimum_radial_separation_ratio": (
            minimum_radial_separation_ratio
        ),
        "shape_diversity": diversity,
        "minimum_edge_length": min(minimum_edges, default=None),
        "minimum_face_area": min(minimum_face_areas, default=None),
        "minimum_face_equivalent_diameter": (
            math.sqrt(4.0 * min(minimum_face_areas) / math.pi)
            if minimum_face_areas
            else None
        ),
        "problems": problems,
    }
    if problems:
        raise ValidationError("; ".join(problems[:8]))
    return report


def validate_topology(topology: object, domain: Sequence[float], *, tolerance: float = 1.0e-9) -> dict[str, Any]:
    """Valida identificadores consecutivos y referencias mediante tipado estructural."""

    problems: list[str] = []
    nodes = tuple(_value(topology, "nodes", ()))
    edges = tuple(_value(topology, "edges", ()))
    faces = tuple(_value(topology, "faces", ()))
    elements = tuple(_value(topology, "elements", ()))

    def entity_id(entity: object) -> int:
        for name in ("id", "node_id", "edge_id", "face_id", "element_id"):
            identifier = _value(entity, name)
            if identifier is not None:
                return int(identifier)
        return 0

    for label, entities in (("node", nodes), ("edge", edges), ("face", faces), ("element", elements)):
        ids = [entity_id(entity) for entity in entities]
        if ids and ids != list(range(1, len(ids) + 1)):
            problems.append(f"IDs de {label} no son consecutivos 1..N")
        if len(ids) != len(set(ids)):
            problems.append(f"IDs de {label} duplicados")
    node_ids = {entity_id(item) for item in nodes}
    for edge in edges:
        referenced = _value(
            edge,
            "node_ids",
            _value(edge, "nodes", (_value(edge, "node_1"), _value(edge, "node_2"))),
        )
        if any(int(value) not in node_ids for value in referenced):
            problems.append(f"arista {entity_id(edge)} referencia nodo inexistente")
    edge_ids = {entity_id(item) for item in edges}
    for face in faces:
        referenced = _value(face, "edge_ids", _value(face, "edges", ()))
        if referenced and any(abs(int(value)) not in edge_ids for value in referenced):
            problems.append(f"cara {entity_id(face)} referencia arista inexistente")
    face_ids = {entity_id(item) for item in faces}
    for element in elements:
        referenced_faces = _value(element, "face_ids", _value(element, "faces", ()))
        if referenced_faces and any(abs(int(value)) not in face_ids for value in referenced_faces):
            problems.append(f"elemento {entity_id(element)} referencia cara inexistente")
        referenced_nodes = _value(element, "node_ids", ())
        loops = _value(element, "loops", _value(element, "node_loops", ()))
        flattened = tuple(referenced_nodes) + tuple(value for loop in loops for value in loop)
        if flattened and any(int(value) not in node_ids for value in flattened):
            problems.append(f"elemento {entity_id(element)} referencia nodo inexistente")
    coordinates = [tuple(_value(node, "coordinates", _value(node, "point", ()))) for node in nodes]
    if len(coordinates) != len(set(coordinates)):
        problems.append("la topologia contiene nodos geometricos duplicados")
    reconstructed_measures: list[float] = []
    if len(domain) == 2:
        for element in elements:
            loops = tuple(_value(element, "node_loops", _value(element, "loops", ())))
            if not loops:
                continue
            measure = math.fsum(
                polygon_signed_area([coordinates[int(node_id) - 1] for node_id in loop])
                for loop in loops
            )
            reconstructed_measures.append(measure)
            if measure <= tolerance * tolerance:
                problems.append(f"elemento {entity_id(element)} tiene área no positiva")
    else:
        for element in elements:
            references = tuple(_value(element, "faces", _value(element, "face_ids", ())))
            if not references:
                continue
            volume = 0.0
            for reference in references:
                face = faces[abs(int(reference)) - 1]
                cycle = tuple(_value(face, "nodes", _value(face, "node_ids", ())))
                if int(reference) < 0:
                    cycle = tuple(reversed(cycle))
                points = [coordinates[int(node_id) - 1] for node_id in cycle]
                anchor = np.asarray(points[0], dtype=float)
                for index in range(1, len(points) - 1):
                    second = np.asarray(points[index], dtype=float)
                    third = np.asarray(points[index + 1], dtype=float)
                    volume += float(np.dot(anchor, np.cross(second, third))) / 6.0
            reconstructed_measures.append(volume)
            if volume <= tolerance**3:
                problems.append(f"elemento {entity_id(element)} tiene volumen no positivo")
    reconstructed_measure = math.fsum(reconstructed_measures)
    expected_measure = math.prod(domain)
    reconstruction_error = abs(reconstructed_measure - expected_measure)
    if reconstructed_measures and reconstruction_error > max(
        tolerance ** len(domain), expected_measure * 1.0e-9
    ):
        problems.append(
            f"la topología reconstruye {reconstructed_measure:.17g}, no el dominio {expected_measure:.17g}"
        )
    report = {
        "valid": not problems,
        "dimension": len(domain),
        "node_count": len(nodes),
        "edge_count": len(edges),
        "face_count": len(faces),
        "element_count": len(elements),
        "domain_measure": expected_measure,
        "reconstructed_measure": reconstructed_measure,
        "reconstruction_absolute_error": reconstruction_error,
        "tolerance": tolerance,
        "problems": problems,
    }
    if problems:
        raise ValidationError("; ".join(problems[:8]))
    return report


def validate_output_files(
    outdir: Path | str,
    dimension: int,
    materials: object | None = None,
) -> dict[str, Any]:
    """Comprueba el contrato de texto y la descripción explícita de la matriz.

    Si se proporciona ``materials``, cada fila de elemento se clasifica por su
    firma ``E, nu`` y se exige al menos una fila de matriz.
    """

    directory = Path(outdir)
    expected = ["Input_nodos.txt", "input_elements.txt"]
    if dimension == 3:
        expected.extend(("Input_caras.txt", "Input_aristas.txt"))
    problems: list[str] = []
    counts: dict[str, int] = {}
    parsed_rows: dict[str, list[list[str]]] = {}
    for filename in expected:
        path = directory / filename
        if not path.is_file():
            problems.append(f"falta {filename}")
            continue
        try:
            with path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.reader(handle, strict=True))
        except (OSError, UnicodeError, csv.Error) as exc:
            problems.append(f"{filename} no es CSV UTF-8 valido: {exc}")
            continue
        counts[filename] = len(rows)
        parsed_rows[filename] = rows
        if not rows:
            problems.append(f"{filename} esta vacio")
        for line_number, row in enumerate(rows, start=1):
            if not row or any(value == "" for value in row):
                problems.append(f"{filename}:{line_number} contiene campos vacios")
            for value in row:
                try:
                    parsed = float(value)
                except ValueError:
                    problems.append(f"{filename}:{line_number} contiene {value!r} no numerico")
                    break
                if not math.isfinite(parsed):
                    problems.append(f"{filename}:{line_number} contiene NaN/Inf")
                    break
    phase_counts: dict[str, int] | None = None
    if materials is not None and "input_elements.txt" in parsed_rows:
        from .topology import coerce_materials

        pair = coerce_materials(materials)
        signatures = {
            (float(material.E), float(material.nu)): material.name
            for material in pair
        }
        phase_counts = {"matrix": 0, "aggregate": 0}
        for line_number, row in enumerate(
            parsed_rows["input_elements.txt"], start=1
        ):
            if len(row) < 3:
                problems.append(
                    f"input_elements.txt:{line_number} no declara element_id,E,nu"
                )
                continue
            try:
                signature = (float(row[1]), float(row[2]))
            except ValueError:
                continue
            phase = signatures.get(signature)
            if phase is None:
                problems.append(
                    f"input_elements.txt:{line_number} no coincide con material matrix ni aggregate"
                )
            else:
                phase_counts[phase] += 1
        if phase_counts["matrix"] < 1:
            problems.append(
                "input_elements.txt no contiene un elemento explícito de matriz"
            )
    report = {
        "valid": not problems,
        "dimension": dimension,
        "row_counts": counts,
        "element_phase_counts": phase_counts,
        "matrix_explicitly_described": (
            phase_counts is not None and phase_counts["matrix"] >= 1
        ),
        "problems": problems,
    }
    if problems:
        raise ValidationError("; ".join(problems[:8]))
    return report


def write_json(path: Path | str, value: object) -> Path:
    """Escribe informes JSON y clases de datos deterministas en UTF-8."""

    def convert(item: object) -> object:
        if is_dataclass(item):
            return {key: convert(value) for key, value in asdict(item).items()}
        if isinstance(item, Mapping):
            return {str(key): convert(value) for key, value in item.items()}
        if isinstance(item, (tuple, list)):
            return [convert(value) for value in item]
        if isinstance(item, Path):
            return str(item)
        if isinstance(item, np.generic):
            return item.item()
        return item

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(convert(value), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return output
