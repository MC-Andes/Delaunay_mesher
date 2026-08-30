"""Construye inclusiones redondeadas sin solape dentro de celdas ``.tess`` de Neper.

La teselación de Neper se usa solo como colección de contenedores convexos
disjuntos. Cada inclusión solicitada se asigna a un contenedor con capacidad
redondeada suficiente, se transforma hacia una covarianza isotrópica de vértices
y se escala a su volumen objetivo exacto. El espacio restante constituye una
única fase de matriz; no se exportan fronteras artificiales entre celdas.

El módulo no exige un intervalo de número de caras. Una transformación afín
conserva las facetas de la celda original y hace cumplir el límite de relación
de aspecto de la nube de vértices, invariante ante rotaciones.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from neper_topology import NeperTopology, load_tessellation

from .placement import PlacedParticle
from .shape_generation import measure_aspect_ratio, polyhedron_volume


_EPS = 128.0 * np.finfo(float).eps


class NeperCellShrinkError(ValueError):
    """Indica que la teselación no puede contener las inclusiones solicitadas."""


@dataclass(frozen=True)
class RoundedCellTemplate:
    """Transformación redondeada que conserva volumen y capacidad útil de una celda."""

    cell_id: int
    center: np.ndarray
    vertices: np.ndarray
    facets: tuple[tuple[int, ...], ...]
    transform: np.ndarray
    source_measure: float
    source_aspect_ratio: float
    rounded_aspect_ratio: float
    maximum_scale: float
    rounded_capacity: float
    rounding_strength: float

    def __post_init__(self) -> None:
        for name in ("center", "vertices", "transform"):
            value = np.array(getattr(self, name), dtype=float, copy=True)
            value.setflags(write=False)
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class NeperCellAssignment:
    particle_id: int
    container_id: int
    target_measure: float
    rounded_capacity: float
    particle_scale: float
    source_aspect_ratio: float
    final_aspect_ratio: float
    source_face_count: int


@dataclass(frozen=True)
class NeperCellShrinkResult:
    particles: tuple[PlacedParticle, ...]
    assignments: tuple[NeperCellAssignment, ...]
    report: Mapping[str, Any]


def _value(item: object, name: str) -> Any:
    if isinstance(item, Mapping):
        return item[name]
    return getattr(item, name)


def _box_lengths(box: object) -> tuple[float, float, float]:
    if isinstance(box, Mapping):
        raw = tuple(box[name] for name in ("Lx", "Ly", "Lz"))
    elif all(hasattr(box, name) for name in ("Lx", "Ly", "Lz")):
        raw = tuple(getattr(box, name) for name in ("Lx", "Ly", "Lz"))
    else:
        try:
            raw = tuple(box)  # type: ignore[arg-type]
        except TypeError as exc:
            raise NeperCellShrinkError("box must provide Lx, Ly and Lz") from exc
    if len(raw) != 3:
        raise NeperCellShrinkError("Neper cell shrinking requires three box lengths")
    lengths = tuple(float(value) for value in raw)
    if any(not math.isfinite(value) or value <= 0.0 for value in lengths):
        raise NeperCellShrinkError("box lengths must be finite and positive")
    return lengths  # type: ignore[return-value]


def _outward_halfspaces(
    vertices: np.ndarray,
    facets: Sequence[Sequence[int]],
    center: np.ndarray,
) -> tuple[tuple[np.ndarray, float], ...]:
    planes: list[tuple[np.ndarray, float]] = []
    for face_number, facet in enumerate(facets, start=1):
        points = vertices[np.asarray(facet, dtype=int)]
        area_vector = np.zeros(3, dtype=float)
        for index, point in enumerate(points):
            area_vector += np.cross(point, points[(index + 1) % len(points)])
        norm = float(np.linalg.norm(area_vector))
        if norm <= _EPS:
            raise NeperCellShrinkError(f"cell facet {face_number} is degenerate")
        normal = area_vector / norm
        face_center = np.mean(points, axis=0)
        if float(np.dot(normal, face_center - center)) < 0.0:
            normal = -normal
        offset = float(np.dot(normal, points[0]))
        scale = max(1.0, float(np.max(np.linalg.norm(vertices - center, axis=1))))
        if float(np.max((vertices - points[0]) @ normal)) > 1.0e-8 * scale:
            raise NeperCellShrinkError("cell is not convex or has an invalid facet")
        planes.append((normal, offset))
    return tuple(planes)


def _rounding_transform(
    vertices: np.ndarray, maximum_aspect_ratio: float
) -> tuple[np.ndarray, float, float, float]:
    source_ratio = measure_aspect_ratio(vertices)
    if source_ratio <= maximum_aspect_ratio * (1.0 + 1.0e-12):
        return np.eye(3), source_ratio, source_ratio, 0.0
    centered = vertices - np.mean(vertices, axis=0)
    covariance = centered.T @ centered / float(len(vertices))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if float(eigenvalues[0]) <= _EPS * max(float(eigenvalues[-1]), 1.0):
        raise NeperCellShrinkError("cell aspect ratio is undefined")
    strength = 1.0 - math.log(maximum_aspect_ratio) / math.log(source_ratio)
    strength = min(1.0, max(0.0, strength))
    geometric_mean = float(np.prod(eigenvalues) ** (1.0 / 3.0))
    multipliers = (geometric_mean / eigenvalues) ** (0.5 * strength)
    transform = eigenvectors @ np.diag(multipliers) @ eigenvectors.T
    determinant = float(np.linalg.det(transform))
    if not math.isclose(determinant, 1.0, rel_tol=1.0e-10, abs_tol=1.0e-12):
        transform /= determinant ** (1.0 / 3.0)
    rounded = centered @ transform.T
    rounded_ratio = measure_aspect_ratio(rounded)
    return transform, source_ratio, rounded_ratio, strength


def _rounded_template(
    topology: NeperTopology,
    cell_id: int,
    *,
    maximum_aspect_ratio: float,
    containment_margin: float,
) -> RoundedCellTemplate:
    data = topology.to_convex_cell_data(cell_id)
    vertices = np.asarray(data.vertices, dtype=float)
    facets = tuple(tuple(int(index) for index in facet) for facet in data.facets)
    center = np.asarray(topology.cells[cell_id].centroid, dtype=float)[:3]
    source_measure = polyhedron_volume(vertices, facets)
    if source_measure <= 0.0:
        raise NeperCellShrinkError(f"cell {cell_id} has non-positive volume")
    transform, source_ratio, rounded_ratio, strength = _rounding_transform(
        vertices, maximum_aspect_ratio
    )
    relative = vertices - center
    transformed = relative @ transform.T
    maximum_scale = math.inf
    for normal, offset in _outward_halfspaces(vertices, facets, center):
        extent = float(np.max(transformed @ normal))
        if extent <= _EPS:
            continue
        gap = offset - float(np.dot(normal, center))
        maximum_scale = min(maximum_scale, gap / extent)
    if not math.isfinite(maximum_scale) or maximum_scale <= 0.0:
        raise NeperCellShrinkError(f"cell {cell_id} has no rounded interior capacity")
    maximum_scale = min(1.0, maximum_scale) * (1.0 - containment_margin)
    rounded_capacity = source_measure * maximum_scale**3
    return RoundedCellTemplate(
        cell_id=cell_id,
        center=center,
        vertices=vertices,
        facets=facets,
        transform=transform,
        source_measure=source_measure,
        source_aspect_ratio=source_ratio,
        rounded_aspect_ratio=rounded_ratio,
        maximum_scale=maximum_scale,
        rounded_capacity=rounded_capacity,
        rounding_strength=strength,
    )


def _validate_tessellation_domain(
    topology: NeperTopology,
    box: tuple[float, float, float],
    tolerance: float,
) -> dict[str, float]:
    if topology.dimension != 3:
        raise NeperCellShrinkError("the source .tess must be three-dimensional")
    if not topology.valid:
        invalid = [cell_id for cell_id, cell in topology.cells.items() if not cell.valid]
        raise NeperCellShrinkError(f"the source .tess has invalid cells: {invalid[:8]}")
    coordinates = np.asarray(
        [vertex.coordinates for vertex in topology.vertices.values()], dtype=float
    )
    minimum = np.min(coordinates, axis=0)
    maximum = np.max(coordinates, axis=0)
    absolute_tolerance = tolerance * max(box)
    if np.any(np.abs(minimum[:3]) > absolute_tolerance) or np.any(
        np.abs(maximum[:3] - np.asarray(box)) > absolute_tolerance
    ):
        raise NeperCellShrinkError(
            "the .tess domain bounds do not match the configured 3-D box"
        )
    tess_measure = math.fsum(float(cell.measure) for cell in topology.cells.values())
    box_measure = math.prod(box)
    relative_error = abs(tess_measure - box_measure) / box_measure
    if relative_error > max(1.0e-7, tolerance * 10.0):
        raise NeperCellShrinkError(
            f"tessellation cells sum to {tess_measure:.17g}, not {box_measure:.17g}"
        )
    return {
        "tessellation_measure": tess_measure,
        "box_measure": box_measure,
        "relative_measure_error": relative_error,
    }


def build_neper_cell_shrink_particles(
    topology: NeperTopology,
    inclusions: Sequence[object],
    box: object,
    *,
    maximum_aspect_ratio: float = 1.35,
    containment_margin: float = 1.0e-6,
    tolerance: float = 1.0e-8,
) -> NeperCellShrinkResult:
    """Asigna y encoge inclusiones dentro de una teselación de Neper analizada."""

    lengths = _box_lengths(box)
    if not inclusions:
        raise NeperCellShrinkError("at least one inclusion is required")
    if len(topology.cells) != len(inclusions):
        raise NeperCellShrinkError(
            f"the .tess has {len(topology.cells)} cells for {len(inclusions)} inclusions"
        )
    if not math.isfinite(maximum_aspect_ratio) or maximum_aspect_ratio < 1.0:
        raise NeperCellShrinkError("maximum_aspect_ratio must be finite and at least 1")
    if not math.isfinite(containment_margin) or not 0.0 < containment_margin < 0.1:
        raise NeperCellShrinkError("containment_margin must belong to (0, 0.1)")
    domain_report = _validate_tessellation_domain(topology, lengths, tolerance)
    templates = tuple(
        _rounded_template(
            topology,
            cell_id,
            maximum_aspect_ratio=maximum_aspect_ratio,
            containment_margin=containment_margin,
        )
        for cell_id in sorted(topology.cells)
    )
    ordered_templates = sorted(
        templates, key=lambda item: (-item.rounded_capacity, item.cell_id)
    )
    ordered_inclusions = sorted(
        inclusions,
        key=lambda item: (-float(_value(item, "target_measure")), int(_value(item, "particle_id"))),
    )
    elongated_ids = [
        int(_value(item, "particle_id"))
        for item in ordered_inclusions
        if bool(_value(item, "elongated"))
    ]
    if elongated_ids:
        raise NeperCellShrinkError(
            f"neper-cell-shrink requires non-elongated inclusions; got {elongated_ids[:8]}"
        )
    assignments: list[NeperCellAssignment] = []
    particles: list[PlacedParticle] = []
    for inclusion, template in zip(ordered_inclusions, ordered_templates):
        target_measure = float(_value(inclusion, "target_measure"))
        particle_id = int(_value(inclusion, "particle_id"))
        if not math.isfinite(target_measure) or target_measure <= 0.0:
            raise NeperCellShrinkError(f"particle {particle_id} has invalid target volume")
        if target_measure > template.rounded_capacity * (1.0 + tolerance):
            raise NeperCellShrinkError(
                f"particle {particle_id} requires {target_measure:.17g} but the best "
                f"remaining rounded cell capacity is {template.rounded_capacity:.17g}"
            )
        scale = (target_measure / template.source_measure) ** (1.0 / 3.0)
        vertices = template.center + scale * (
            (template.vertices - template.center) @ template.transform.T
        )
        measured = polyhedron_volume(vertices, template.facets)
        if not math.isclose(
            measured, target_measure, rel_tol=2.0e-10, abs_tol=2.0e-12 * math.prod(lengths)
        ):
            raise NeperCellShrinkError(
                f"particle {particle_id} volume {measured:.17g} != {target_measure:.17g}"
            )
        aspect_ratio = measure_aspect_ratio(vertices)
        if aspect_ratio > maximum_aspect_ratio * (1.0 + 1.0e-10):
            raise NeperCellShrinkError(
                f"particle {particle_id} aspect ratio {aspect_ratio:.17g} exceeds "
                f"{maximum_aspect_ratio:.17g}"
            )
        containment_tolerance = tolerance * max(lengths)
        for normal, offset in _outward_halfspaces(
            template.vertices, template.facets, template.center
        ):
            violation = float(np.max(vertices @ normal)) - offset
            if violation > containment_tolerance:
                raise NeperCellShrinkError(
                    f"particle {particle_id} leaves source cell {template.cell_id} "
                    f"by {violation:.17g}"
                )
        particle = PlacedParticle(
            particle_id=particle_id,
            class_id=int(_value(inclusion, "class_id")),
            size_bin=str(_value(inclusion, "size_bin")),
            diameter=float(_value(inclusion, "diameter")),
            target_measure=target_measure,
            elongated=bool(_value(inclusion, "elongated")),
            target_aspect_ratio=_value(inclusion, "target_aspect_ratio"),
            center=template.center,
            orientation=np.eye(3),
            vertices=vertices,
            facets=template.facets,
            aspect_ratio=aspect_ratio,
            measure=measured,
        )
        particles.append(particle)
        assignments.append(
            NeperCellAssignment(
                particle_id=particle_id,
                container_id=template.cell_id,
                target_measure=target_measure,
                rounded_capacity=template.rounded_capacity,
                particle_scale=scale,
                source_aspect_ratio=template.source_aspect_ratio,
                final_aspect_ratio=aspect_ratio,
                source_face_count=len(template.facets),
            )
        )
    particles.sort(key=lambda item: int(item.particle_id))
    assignments.sort(key=lambda item: item.particle_id)
    total_measure = math.fsum(item.target_measure for item in particles)
    report = {
        "valid": True,
        "strategy": "neper_cell_shrink",
        "dimension": 3,
        "cell_count": len(templates),
        "particle_count": len(particles),
        "box": list(lengths),
        "box_measure": math.prod(lengths),
        "aggregate_measure": total_measure,
        "aggregate_fraction": total_measure / math.prod(lengths),
        "matrix_measure": math.prod(lengths) - total_measure,
        "maximum_aspect_ratio": max(item.aspect_ratio for item in particles),
        "allowed_maximum_aspect_ratio": maximum_aspect_ratio,
        "minimum_source_face_count": min(len(item.facets) for item in templates),
        "maximum_source_face_count": max(len(item.facets) for item in templates),
        "containment_margin": containment_margin,
        "rounded_capacity_utilization": max(
            item.target_measure / assignment.rounded_capacity
            for item, assignment in zip(particles, assignments)
        ),
        "source_domain": domain_report,
        "assignments": [assignment.__dict__ for assignment in assignments],
    }
    return NeperCellShrinkResult(tuple(particles), tuple(assignments), report)


def load_neper_cell_shrink_particles(
    tessellation: str | Path,
    inclusions: Sequence[object],
    box: object,
    **kwargs: Any,
) -> NeperCellShrinkResult:
    """Carga un archivo de Neper y crea inclusiones redondeadas desde una copia."""

    path = Path(tessellation)
    topology = load_tessellation(path, tolerance=1.0e-9)
    return build_neper_cell_shrink_particles(topology, inclusions, box, **kwargs)


__all__ = [
    "NeperCellAssignment",
    "NeperCellShrinkError",
    "NeperCellShrinkResult",
    "RoundedCellTemplate",
    "build_neper_cell_shrink_particles",
    "load_neper_cell_shrink_particles",
]
