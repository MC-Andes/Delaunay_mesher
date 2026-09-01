"""Puerta geométrica reproducible para poliedros convexos irregulares.

La puerta es deliberadamente independiente del empaquetamiento. Genera cada
poliedro con una subsemilla ligada a su identificador, reaudita el contrato
geométrico sin confiar en los metadatos almacenados y exige diversidad global.
No contiene plantillas regulares ni rutas alternativas de emergencia.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

from .campaign import derive_subseed
from .preview import write_png
from .shape_generation import (
    ConvexParticle,
    ShapeGenerationError,
    generate_shape,
    measure_aspect_ratio,
    minimum_parallel_separation_degrees,
    oriented_bounding_box_ratio,
    polyhedron_signed_volume,
    radial_symmetry_break_index,
    shape_irregularity_index,
)


FORMAT_VERSION = 1
SEED_NAMESPACE = "irregular_shape"
FACE_COUNT_RANGE = (5, 10)
RADIAL_JITTER = 0.28
MINIMUM_IRREGULARITY = 0.12
MINIMUM_PARALLEL_ANGLE_DEGREES = 4.0
MINIMUM_RADIAL_SEPARATION_RATIO = 0.002
MAXIMUM_ASPECT_RATIO = 1.35
MINIMUM_FEATURE_SIZE = 1.0e-6
MAX_REGENERATION_ATTEMPTS = 256
MINIMUM_UNIQUE_FINGERPRINT_FRACTION = 0.99
MAXIMUM_FINGERPRINT_MULTIPLICITY = 2
MINIMUM_DISTINCT_FACE_COUNTS = 2
MINIMUM_DISTINCT_IRREGULARITY_FRACTION = 0.90
FINGERPRINT_DECIMALS = 10
GEOMETRY_TOLERANCE = 1.0e-9
POLYHEDRON_STRATEGY = "compact_chamfered_cube"
MAXIMUM_MEAN_ORIENTED_BOX_RATIO = 1.55
MAXIMUM_PARTICLE_ORIENTED_BOX_RATIO = 2.0


class IrregularGeometryGateError(RuntimeError):
    """Indica que una población no aprobó la puerta geométrica."""

    def __init__(self, message: str, *, report: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.report = dict(report) if report is not None else None


@dataclass(frozen=True)
class IrregularGeometryGateSettings:
    """Parámetros operacionales; el contrato geométrico permanece sellado."""

    count: int = 1000
    seed: int = 20260831
    montage_count: int = 50

    def __post_init__(self) -> None:
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count < 2:
            raise ValueError("count must be an integer of at least two")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        if (
            isinstance(self.montage_count, bool)
            or not isinstance(self.montage_count, int)
            or not 1 <= self.montage_count <= 50
        ):
            raise ValueError("montage_count must be an integer in [1, 50]")


@dataclass(frozen=True)
class IrregularGeometryGateResult:
    """Resultado verificable de una ejecución aprobada."""

    particles: tuple[ConvexParticle, ...]
    report: Mapping[str, Any]
    report_path: Path | None
    montage_path: Path | None


def _contract() -> dict[str, Any]:
    return {
        "dimension": 3,
        "face_count_range": list(FACE_COUNT_RANGE),
        "radial_jitter": RADIAL_JITTER,
        "minimum_irregularity": MINIMUM_IRREGULARITY,
        "minimum_parallel_angle_degrees": MINIMUM_PARALLEL_ANGLE_DEGREES,
        "minimum_radial_separation_ratio": MINIMUM_RADIAL_SEPARATION_RATIO,
        "maximum_aspect_ratio": MAXIMUM_ASPECT_RATIO,
        "minimum_feature_size": MINIMUM_FEATURE_SIZE,
        "max_regeneration_attempts": MAX_REGENERATION_ATTEMPTS,
        "minimum_unique_fingerprint_fraction": MINIMUM_UNIQUE_FINGERPRINT_FRACTION,
        "maximum_fingerprint_multiplicity": MAXIMUM_FINGERPRINT_MULTIPLICITY,
        "minimum_distinct_face_counts": MINIMUM_DISTINCT_FACE_COUNTS,
        "minimum_distinct_irregularity_fraction": (
            MINIMUM_DISTINCT_IRREGULARITY_FRACTION
        ),
        "fingerprint_decimals": FINGERPRINT_DECIMALS,
        "polyhedron_strategy": POLYHEDRON_STRATEGY,
        "generated_face_count_range": [6, 10],
        "maximum_mean_oriented_bounding_box_ratio": (
            MAXIMUM_MEAN_ORIENTED_BOX_RATIO
        ),
        "maximum_particle_oriented_bounding_box_ratio": (
            MAXIMUM_PARTICLE_ORIENTED_BOX_RATIO
        ),
    }


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _edge_indices(facets: Sequence[Sequence[int]]) -> tuple[tuple[int, int], ...]:
    return tuple(
        sorted(
            {
                tuple(sorted((int(first), int(face[(index + 1) % len(face)]))))
                for face in facets
                for index, first in enumerate(face)
            }
        )
    )


def _face_area(points: np.ndarray) -> float:
    anchor = points[0]
    return math.fsum(
        0.5
        * float(
            np.linalg.norm(
                np.cross(points[index] - anchor, points[index + 1] - anchor)
            )
        )
        for index in range(1, len(points) - 1)
    )


def _normalized(values: Sequence[float], *, label: str) -> list[float]:
    samples = np.asarray(values, dtype=float)
    if samples.size == 0 or not np.all(np.isfinite(samples)) or np.any(samples <= 0.0):
        raise IrregularGeometryGateError(f"cannot fingerprint invalid {label}")
    scale = float(np.mean(samples))
    return [float(value) for value in np.round(np.sort(samples / scale), FINGERPRINT_DECIMALS)]


def shape_fingerprint(particle: object) -> str:
    """Devuelve una huella invariante ante traslación, rotación y escala."""

    vertices = np.asarray(getattr(particle, "vertices"), dtype=float)
    facets = tuple(tuple(int(index) for index in face) for face in getattr(particle, "facets"))
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4 or not facets:
        raise IrregularGeometryGateError("shape fingerprint requires a faceted 3-D particle")
    pair_distances = [
        float(np.linalg.norm(vertices[second] - vertices[first]))
        for first in range(len(vertices) - 1)
        for second in range(first + 1, len(vertices))
    ]
    edges = _edge_indices(facets)
    edge_lengths = [
        float(np.linalg.norm(vertices[second] - vertices[first]))
        for first, second in edges
    ]
    face_areas = [_face_area(vertices[np.asarray(face, dtype=int)]) for face in facets]
    payload = {
        "vertex_count": len(vertices),
        "face_vertex_counts": sorted(len(face) for face in facets),
        "pair_distances": _normalized(pair_distances, label="pair distances"),
        "edge_lengths": _normalized(edge_lengths, label="edge lengths"),
        "face_areas": _normalized(face_areas, label="face areas"),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


def audit_particle_geometry(particle: object) -> dict[str, Any]:
    """Reaudita una forma sin confiar en su medida ni L/D almacenados."""

    particle_id = int(getattr(particle, "particle_id"))
    vertices = np.asarray(getattr(particle, "vertices"), dtype=float)
    facets = tuple(tuple(int(index) for index in face) for face in getattr(particle, "facets"))
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4:
        raise IrregularGeometryGateError(f"particle {particle_id}: invalid 3-D vertices")
    if not np.all(np.isfinite(vertices)):
        raise IrregularGeometryGateError(f"particle {particle_id}: non-finite coordinates")
    if not FACE_COUNT_RANGE[0] <= len(facets) <= FACE_COUNT_RANGE[1]:
        raise IrregularGeometryGateError(
            f"particle {particle_id}: face count {len(facets)} is outside {FACE_COUNT_RANGE}"
        )

    directed: Counter[tuple[int, int]] = Counter()
    used_vertices: set[int] = set()
    for face_number, face in enumerate(facets, start=1):
        if len(face) < 3 or len(face) != len(set(face)):
            raise IrregularGeometryGateError(
                f"particle {particle_id}: invalid face {face_number}"
            )
        if any(index < 0 or index >= len(vertices) for index in face):
            raise IrregularGeometryGateError(
                f"particle {particle_id}: out-of-range index in face {face_number}"
            )
        used_vertices.update(face)
        for index, first in enumerate(face):
            directed[(first, face[(index + 1) % len(face)])] += 1
    if used_vertices != set(range(len(vertices))):
        raise IrregularGeometryGateError(f"particle {particle_id}: unused vertex")
    undirected = Counter(
        tuple(sorted(edge)) for edge, multiplicity in directed.items() for _ in range(multiplicity)
    )
    if any(count != 2 for count in undirected.values()) or any(
        count != 1 or directed[(second, first)] != 1
        for (first, second), count in directed.items()
    ):
        raise IrregularGeometryGateError(
            f"particle {particle_id}: surface is not a consistently oriented closed manifold"
        )

    center = np.mean(vertices, axis=0)
    scale = max(float(np.max(np.linalg.norm(vertices - center, axis=1))), 1.0)
    minimum_face_area = math.inf
    for face_number, face in enumerate(facets, start=1):
        points = vertices[np.asarray(face, dtype=int)]
        area_vector = np.sum(np.cross(points, np.roll(points, -1, axis=0)), axis=0)
        norm = float(np.linalg.norm(area_vector))
        if norm <= GEOMETRY_TOLERANCE * scale * scale:
            raise IrregularGeometryGateError(
                f"particle {particle_id}: degenerate face {face_number}"
            )
        normal = area_vector / norm
        face_center = np.mean(points, axis=0)
        if float(np.dot(normal, face_center - center)) <= GEOMETRY_TOLERANCE * scale:
            raise IrregularGeometryGateError(
                f"particle {particle_id}: face {face_number} is not outward oriented"
            )
        plane_distances = (points - points[0]) @ normal
        if float(np.max(np.abs(plane_distances))) > GEOMETRY_TOLERANCE * scale:
            raise IrregularGeometryGateError(
                f"particle {particle_id}: face {face_number} is not planar"
            )
        support_distances = (vertices - points[0]) @ normal
        if float(np.max(support_distances)) > GEOMETRY_TOLERANCE * scale:
            raise IrregularGeometryGateError(
                f"particle {particle_id}: face {face_number} is not convex supporting"
            )
        turns = [
            float(
                np.dot(
                    np.cross(
                        points[(index + 1) % len(points)] - points[index],
                        points[(index + 2) % len(points)]
                        - points[(index + 1) % len(points)],
                    ),
                    normal,
                )
            )
            for index in range(len(points))
        ]
        if any(turn <= GEOMETRY_TOLERANCE * scale * scale for turn in turns):
            raise IrregularGeometryGateError(
                f"particle {particle_id}: face {face_number} is not strictly convex"
            )
        minimum_face_area = min(minimum_face_area, _face_area(points))

    edges = _edge_indices(facets)
    minimum_edge = min(
        float(np.linalg.norm(vertices[second] - vertices[first]))
        for first, second in edges
    )
    minimum_face_diameter = math.sqrt(4.0 * minimum_face_area / math.pi)
    if min(minimum_edge, minimum_face_diameter) < MINIMUM_FEATURE_SIZE:
        raise IrregularGeometryGateError(
            f"particle {particle_id}: feature smaller than {MINIMUM_FEATURE_SIZE}"
        )

    volume = polyhedron_signed_volume(vertices, facets)
    target_measure = float(getattr(particle, "target_measure"))
    if not math.isfinite(volume) or volume <= 0.0:
        raise IrregularGeometryGateError(f"particle {particle_id}: non-positive volume")
    if not math.isfinite(target_measure) or not math.isclose(
        volume, target_measure, rel_tol=1.0e-11, abs_tol=1.0e-12
    ):
        raise IrregularGeometryGateError(
            f"particle {particle_id}: volume {volume:.17g} differs from target"
        )

    aspect_ratio = measure_aspect_ratio(vertices)
    if not math.isfinite(aspect_ratio) or aspect_ratio > MAXIMUM_ASPECT_RATIO + 1.0e-12:
        raise IrregularGeometryGateError(
            f"particle {particle_id}: L/D {aspect_ratio:.17g} exceeds {MAXIMUM_ASPECT_RATIO}"
        )
    stored_aspect = float(getattr(particle, "aspect_ratio"))
    if not math.isfinite(stored_aspect) or not math.isclose(
        stored_aspect, aspect_ratio, rel_tol=1.0e-11, abs_tol=1.0e-12
    ):
        raise IrregularGeometryGateError(f"particle {particle_id}: stale L/D metadata")

    irregularity = shape_irregularity_index(vertices, facets)
    parallel_angle = minimum_parallel_separation_degrees(vertices, facets)
    radial_separation = radial_symmetry_break_index(vertices)
    oriented_box_ratio = oriented_bounding_box_ratio(vertices, facets)
    if irregularity < MINIMUM_IRREGULARITY:
        raise IrregularGeometryGateError(
            f"particle {particle_id}: irregularity {irregularity:.17g} is too small"
        )
    if parallel_angle < MINIMUM_PARALLEL_ANGLE_DEGREES:
        raise IrregularGeometryGateError(
            f"particle {particle_id}: parallel separation {parallel_angle:.17g} is too small"
        )
    if radial_separation < MINIMUM_RADIAL_SEPARATION_RATIO:
        raise IrregularGeometryGateError(
            f"particle {particle_id}: radial separation {radial_separation:.17g} is too small"
        )
    if oriented_box_ratio > MAXIMUM_PARTICLE_ORIENTED_BOX_RATIO:
        raise IrregularGeometryGateError(
            f"particle {particle_id}: oriented box ratio {oriented_box_ratio:.17g} "
            f"exceeds {MAXIMUM_PARTICLE_ORIENTED_BOX_RATIO}"
        )
    return {
        "particle_id": particle_id,
        "vertex_count": len(vertices),
        "face_count": len(facets),
        "volume": volume,
        "aspect_ratio": aspect_ratio,
        "minimum_edge_length": minimum_edge,
        "minimum_face_area": minimum_face_area,
        "minimum_face_equivalent_diameter": minimum_face_diameter,
        "shape_irregularity": irregularity,
        "minimum_parallel_separation_degrees": parallel_angle,
        "minimum_radial_separation_ratio": radial_separation,
        "oriented_bounding_box_ratio": oriented_box_ratio,
        "fingerprint_sha256": shape_fingerprint(particle),
    }


def audit_geometry_population(particles: Sequence[object]) -> dict[str, Any]:
    """Exige el contrato individual y la diversidad de una población completa."""

    if len(particles) < 2:
        raise IrregularGeometryGateError("geometry gate requires at least two particles")
    records = [audit_particle_geometry(particle) for particle in particles]
    particle_ids = [record["particle_id"] for record in records]
    if len(particle_ids) != len(set(particle_ids)):
        raise IrregularGeometryGateError("particle identifiers are not unique")

    fingerprints = Counter(record["fingerprint_sha256"] for record in records)
    unique_fraction = len(fingerprints) / len(records)
    maximum_multiplicity = max(fingerprints.values())
    face_histogram = Counter(record["face_count"] for record in records)
    quantized_irregularities = {
        round(float(record["shape_irregularity"]), FINGERPRINT_DECIMALS)
        for record in records
    }
    distinct_irregularity_fraction = len(quantized_irregularities) / len(records)
    problems: list[str] = []
    if unique_fraction < MINIMUM_UNIQUE_FINGERPRINT_FRACTION:
        problems.append(
            f"unique fingerprint fraction {unique_fraction:.8g} < "
            f"{MINIMUM_UNIQUE_FINGERPRINT_FRACTION}"
        )
    if maximum_multiplicity > MAXIMUM_FINGERPRINT_MULTIPLICITY:
        problems.append(
            f"fingerprint multiplicity {maximum_multiplicity} > "
            f"{MAXIMUM_FINGERPRINT_MULTIPLICITY}"
        )
    if len(face_histogram) < MINIMUM_DISTINCT_FACE_COUNTS:
        problems.append(
            f"only {len(face_histogram)} distinct face counts were generated"
        )
    if distinct_irregularity_fraction < MINIMUM_DISTINCT_IRREGULARITY_FRACTION:
        problems.append(
            f"distinct irregularity fraction {distinct_irregularity_fraction:.8g} < "
            f"{MINIMUM_DISTINCT_IRREGULARITY_FRACTION}"
        )
    mean_oriented_box_ratio = math.fsum(
        float(record["oriented_bounding_box_ratio"]) for record in records
    ) / len(records)
    maximum_oriented_box_ratio = max(
        float(record["oriented_bounding_box_ratio"]) for record in records
    )
    if mean_oriented_box_ratio > MAXIMUM_MEAN_ORIENTED_BOX_RATIO:
        problems.append(
            f"mean oriented box ratio {mean_oriented_box_ratio:.8g} > "
            f"{MAXIMUM_MEAN_ORIENTED_BOX_RATIO}"
        )
    if maximum_oriented_box_ratio > MAXIMUM_PARTICLE_ORIENTED_BOX_RATIO:
        problems.append(
            f"maximum oriented box ratio {maximum_oriented_box_ratio:.8g} > "
            f"{MAXIMUM_PARTICLE_ORIENTED_BOX_RATIO}"
        )
    if problems:
        failure = {
            "valid": False,
            "particle_count": len(records),
            "problems": problems,
            "records": records,
        }
        raise IrregularGeometryGateError("; ".join(problems), report=failure)

    metric_names = (
        "vertex_count",
        "face_count",
        "volume",
        "aspect_ratio",
        "minimum_edge_length",
        "minimum_face_area",
        "minimum_face_equivalent_diameter",
        "shape_irregularity",
        "minimum_parallel_separation_degrees",
        "minimum_radial_separation_ratio",
        "oriented_bounding_box_ratio",
    )
    extrema = {
        name: {
            "minimum": min(float(record[name]) for record in records),
            "maximum": max(float(record[name]) for record in records),
        }
        for name in metric_names
    }
    return {
        "valid": True,
        "particle_count": len(records),
        "individual_contract": {"valid": True, "extrema": extrema},
        "diversity": {
            "valid": True,
            "unique_fingerprint_count": len(fingerprints),
            "unique_fingerprint_fraction": unique_fraction,
            "maximum_fingerprint_multiplicity": maximum_multiplicity,
            "duplicate_fingerprints": {
                fingerprint: count
                for fingerprint, count in sorted(fingerprints.items())
                if count > 1
            },
            "face_count_histogram": {
                str(key): face_histogram[key] for key in sorted(face_histogram)
            },
            "distinct_face_count": len(face_histogram),
            "distinct_irregularity_count": len(quantized_irregularities),
            "distinct_irregularity_fraction": distinct_irregularity_fraction,
            "mean_oriented_bounding_box_ratio": mean_oriented_box_ratio,
            "maximum_oriented_bounding_box_ratio": maximum_oriented_box_ratio,
        },
        "records": records,
    }


def _generate_population(
    settings: IrregularGeometryGateSettings,
) -> tuple[tuple[ConvexParticle, ...], list[int]]:
    particles: list[ConvexParticle] = []
    subseeds: list[int] = []
    minimum_face_area = math.pi * MINIMUM_FEATURE_SIZE**2 / 4.0
    for particle_id in range(1, settings.count + 1):
        subseed = derive_subseed(settings.seed, SEED_NAMESPACE, particle_id)
        sample = {
            "particle_id": particle_id,
            "class_id": "geometry_gate",
            "size_bin": "unit_volume",
            "diameter": (6.0 / math.pi) ** (1.0 / 3.0),
            "target_measure": 1.0,
            "elongated": False,
        }
        try:
            particle = generate_shape(
                sample,
                3,
                subseed,
                face_count_range=FACE_COUNT_RANGE,
                radial_jitter=RADIAL_JITTER,
                regular_aspect_range=(1.0, MAXIMUM_ASPECT_RATIO),
                min_feature_size=MINIMUM_FEATURE_SIZE,
                min_face_area=minimum_face_area,
                minimum_irregularity=MINIMUM_IRREGULARITY,
                minimum_parallel_angle_degrees=MINIMUM_PARALLEL_ANGLE_DEGREES,
                minimum_radial_separation_ratio=MINIMUM_RADIAL_SEPARATION_RATIO,
                max_regeneration_attempts=MAX_REGENERATION_ATTEMPTS,
                polyhedron_strategy=POLYHEDRON_STRATEGY,
            )
        except ShapeGenerationError as exc:
            raise IrregularGeometryGateError(
                f"particle {particle_id}: irregular generation failed after "
                f"{MAX_REGENERATION_ATTEMPTS} attempts; no fallback was used"
            ) from exc
        particles.append(particle)
        subseeds.append(subseed)
    return tuple(particles), subseeds


def _montage_particles(
    particles: Sequence[ConvexParticle], limit: int
) -> tuple[tuple[SimpleNamespace, ...], tuple[float, float]]:
    selected = particles[:limit]
    columns = min(10, len(selected))
    rows = math.ceil(len(selected) / columns)
    cell = 4.0
    projected_faces: list[SimpleNamespace] = []
    for index, particle in enumerate(selected):
        points = np.asarray(particle.vertices, dtype=float)
        raw = np.column_stack(
            (
                points[:, 0] - 0.72 * points[:, 2],
                points[:, 1] + 0.38 * points[:, 0] + 0.38 * points[:, 2],
            )
        )
        center = np.mean(raw, axis=0)
        raw -= center
        extent = max(float(np.ptp(raw[:, 0])), float(np.ptp(raw[:, 1])), 1.0e-12)
        raw *= 2.8 / extent
        column = index % columns
        row = index // columns
        raw += np.array((2.0 + cell * column, 2.0 + cell * (rows - row - 1)))
        # Cada cara se dibuja como un polígono 2D independiente. Así el montaje
        # conserva aristas internas visibles sin depender de Matplotlib ni Pillow.
        for face in particle.facets:
            projected_faces.append(
                SimpleNamespace(vertices=raw[np.asarray(face, dtype=int)], facets=())
            )
    return tuple(projected_faces), (columns * cell, rows * cell)


def _write_montage_atomic(
    path: Path,
    particles: Sequence[ConvexParticle],
    limit: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    montage, domain = _montage_particles(particles, limit)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=f".{path.name}.") as directory:
        rendered = write_png(directory, montage, domain, maximum_side=1000)
        os.replace(rendered, path)


def run_irregular_geometry_gate(
    *,
    settings: IrregularGeometryGateSettings | None = None,
    report_path: Path | str | None = None,
    montage_path: Path | str | None = None,
) -> IrregularGeometryGateResult:
    """Genera, audita y persiste una puerta geométrica completa.

    Ante cualquier fallo se escribe, si fue solicitado, un informe atómico con
    ``valid=false`` y se propaga :class:`IrregularGeometryGateError`.
    """

    resolved = settings or IrregularGeometryGateSettings()
    destination = Path(report_path) if report_path is not None else None
    montage_destination = Path(montage_path) if montage_path is not None else None
    base = {
        "format_version": FORMAT_VERSION,
        "gate": "irregular_polyhedron_geometry",
        "contract": _contract(),
        "generation": {
            "requested_count": resolved.count,
            "seed": resolved.seed,
            "subseed_derivation": {
                "function": "external_postprocess.campaign.derive_subseed",
                "namespace": SEED_NAMESPACE,
                "index": "particle_id",
            },
            "regular_fallback_allowed": False,
        },
    }
    particles: tuple[ConvexParticle, ...] = ()
    try:
        particles, subseeds = _generate_population(resolved)
        audit = audit_geometry_population(particles)
        report = {
            **base,
            "valid": True,
            "generation": {
                **base["generation"],
                "generated_count": len(particles),
                "subseeds": subseeds,
            },
            "audit": audit,
            "montage": {
                "requested": montage_destination is not None,
                "particle_count": (
                    min(len(particles), resolved.montage_count)
                    if montage_destination is not None
                    else 0
                ),
                "path": str(montage_destination) if montage_destination is not None else None,
            },
        }
        if montage_destination is not None:
            _write_montage_atomic(
                montage_destination, particles, resolved.montage_count
            )
        if destination is not None:
            _atomic_json(destination, report)
        return IrregularGeometryGateResult(
            particles=particles,
            report=report,
            report_path=destination,
            montage_path=montage_destination,
        )
    except (IrregularGeometryGateError, OSError, ValueError) as exc:
        detail = exc.report if isinstance(exc, IrregularGeometryGateError) else None
        failure = {
            **base,
            "valid": False,
            "failure": {
                "type": type(exc).__name__,
                "message": str(exc),
                "detail": detail,
            },
        }
        if destination is not None:
            _atomic_json(destination, failure)
        if isinstance(exc, IrregularGeometryGateError):
            raise IrregularGeometryGateError(str(exc), report=failure) from exc
        raise IrregularGeometryGateError(str(exc), report=failure) from exc


__all__ = [
    "IrregularGeometryGateError",
    "IrregularGeometryGateResult",
    "IrregularGeometryGateSettings",
    "audit_geometry_population",
    "audit_particle_geometry",
    "run_irregular_geometry_gate",
    "shape_fingerprint",
]
