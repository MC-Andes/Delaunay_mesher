"""Puerta reproducible de 1.000 polígonos irregulares bidimensionales."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

from .campaign import derive_subseed
from .irregular_campaign_2d import (
    GEOMETRY_GATE_MONTAGE_RELATIVE as GEOMETRY_GATE_2D_MONTAGE_RELATIVE,
    GEOMETRY_GATE_REPORT_RELATIVE as GEOMETRY_GATE_2D_REPORT_RELATIVE,
)
from .preview import write_png
from .shape_generation import (
    ConvexParticle,
    ShapeGenerationError,
    generate_shape,
    measure_aspect_ratio,
    minimum_parallel_separation_degrees,
    oriented_bounding_box_ratio,
    polygon_centroid,
    polygon_signed_area,
    radial_symmetry_break_index,
    shape_irregularity_index,
)
from .validation import validate_shape_diversity


FORMAT_VERSION = 1
SEED_NAMESPACE = "irregular_shape"
SIDE_COUNT_RANGE = (5, 10)
RADIAL_JITTER = 0.28
MINIMUM_IRREGULARITY = 0.12
MINIMUM_PARALLEL_ANGLE_DEGREES = 4.0
MINIMUM_RADIAL_SEPARATION_RATIO = 0.002
MAXIMUM_ASPECT_RATIO = 1.35
MINIMUM_FEATURE_SIZE = 1.0e-6
MAX_REGENERATION_ATTEMPTS = 256
GEOMETRY_GATE_2D_COUNT = 1000
GEOMETRY_GATE_2D_SEED = 20260831
GEOMETRY_GATE_2D_MONTAGE_COUNT = 50
MAXIMUM_MEAN_ORIENTED_BOUNDING_BOX_RATIO = 1.40
MAXIMUM_ORIENTED_BOUNDING_BOX_RATIO = 1.75


class IrregularGeometryGate2DError(RuntimeError):
    def __init__(self, message: str, *, report: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.report = dict(report) if report is not None else None


@dataclass(frozen=True)
class IrregularGeometryGate2DSettings:
    count: int = GEOMETRY_GATE_2D_COUNT
    seed: int = GEOMETRY_GATE_2D_SEED
    montage_count: int = GEOMETRY_GATE_2D_MONTAGE_COUNT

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
class IrregularGeometryGate2DResult:
    particles: tuple[ConvexParticle, ...]
    report: Mapping[str, Any]
    report_path: Path | None
    montage_path: Path | None


def _contract() -> dict[str, Any]:
    return {
        "dimension": 2,
        "side_count_range": list(SIDE_COUNT_RANGE),
        "radial_jitter": RADIAL_JITTER,
        "minimum_irregularity": MINIMUM_IRREGULARITY,
        "minimum_parallel_angle_degrees": MINIMUM_PARALLEL_ANGLE_DEGREES,
        "minimum_radial_separation_ratio": MINIMUM_RADIAL_SEPARATION_RATIO,
        "maximum_aspect_ratio": MAXIMUM_ASPECT_RATIO,
        "minimum_feature_size": MINIMUM_FEATURE_SIZE,
        "max_regeneration_attempts": MAX_REGENERATION_ATTEMPTS,
        "minimum_unique_fingerprint_fraction": 0.99,
        "maximum_fingerprint_multiplicity": 2,
        "montage_particle_count": GEOMETRY_GATE_2D_MONTAGE_COUNT,
        "maximum_mean_oriented_bounding_box_ratio": (MAXIMUM_MEAN_ORIENTED_BOUNDING_BOX_RATIO),
        "maximum_oriented_bounding_box_ratio": (MAXIMUM_ORIENTED_BOUNDING_BOX_RATIO),
    }


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    if path.is_symlink():
        raise IrregularGeometryGate2DError("geometry report must not be a symlink")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _audit_particle(particle: ConvexParticle) -> dict[str, Any]:
    vertices = np.asarray(particle.vertices, dtype=float)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 2
        or not SIDE_COUNT_RANGE[0] <= len(vertices) <= SIDE_COUNT_RANGE[1]
    ):
        raise IrregularGeometryGate2DError(
            f"particle {particle.particle_id}: invalid side count or coordinates"
        )
    if not np.all(np.isfinite(vertices)):
        raise IrregularGeometryGate2DError(
            f"particle {particle.particle_id}: non-finite coordinates"
        )
    if particle.facets:
        raise IrregularGeometryGate2DError(
            f"particle {particle.particle_id}: 2-D facets must be empty"
        )
    edges = np.roll(vertices, -1, axis=0) - vertices
    lengths = np.linalg.norm(edges, axis=1)
    following_edges = np.roll(edges, -1, axis=0)
    turns = edges[:, 0] * following_edges[:, 1] - edges[:, 1] * following_edges[:, 0]
    if np.any(lengths < MINIMUM_FEATURE_SIZE) or np.any(turns <= 0.0):
        raise IrregularGeometryGate2DError(
            f"particle {particle.particle_id}: polygon is not strictly convex"
        )
    area = polygon_signed_area(vertices)
    if area <= 0.0 or not math.isclose(
        area, particle.target_measure, rel_tol=1.0e-11, abs_tol=1.0e-12
    ):
        raise IrregularGeometryGate2DError(f"particle {particle.particle_id}: area/target mismatch")
    if not math.isclose(area, particle.measure, rel_tol=1.0e-11, abs_tol=1.0e-12):
        raise IrregularGeometryGate2DError(
            f"particle {particle.particle_id}: stored measure is stale"
        )
    aspect = measure_aspect_ratio(vertices)
    if not math.isclose(aspect, particle.aspect_ratio, rel_tol=1.0e-11, abs_tol=1.0e-12):
        raise IrregularGeometryGate2DError(
            f"particle {particle.particle_id}: stored aspect ratio is stale"
        )
    irregularity = shape_irregularity_index(vertices)
    parallel = minimum_parallel_separation_degrees(vertices)
    radial = radial_symmetry_break_index(vertices)
    oriented_box = oriented_bounding_box_ratio(vertices)
    oriented_box_area = oriented_box * area
    oriented_box_excess = oriented_box_area - area
    area_centroid = polygon_centroid(vertices)
    area_centroid_norm = float(np.linalg.norm(area_centroid))
    vertex_centroid_norm = float(np.linalg.norm(np.mean(vertices, axis=0)))
    coordinate_scale = max(float(np.max(np.linalg.norm(vertices, axis=1))), 1.0)
    if vertex_centroid_norm > 1.0e-10 * coordinate_scale:
        raise IrregularGeometryGate2DError(
            f"particle {particle.particle_id}: polygon is not locally centered"
        )
    if (
        aspect > MAXIMUM_ASPECT_RATIO + 1.0e-12
        or irregularity < MINIMUM_IRREGULARITY
        or parallel < MINIMUM_PARALLEL_ANGLE_DEGREES
        or radial < MINIMUM_RADIAL_SEPARATION_RATIO
    ):
        raise IrregularGeometryGate2DError(
            f"particle {particle.particle_id}: sealed geometric threshold failed"
        )
    return {
        "particle_id": int(particle.particle_id),
        "side_count": len(vertices),
        "area": area,
        "aspect_ratio": aspect,
        "minimum_edge_length": float(np.min(lengths)),
        "shape_irregularity": irregularity,
        "minimum_parallel_separation_degrees": parallel,
        "minimum_radial_separation_ratio": radial,
        "oriented_bounding_box_ratio": oriented_box,
        "oriented_bounding_box_area": oriented_box_area,
        "oriented_bounding_box_excess_area": oriented_box_excess,
        "ccw": True,
        "strictly_convex": True,
        "facets_empty": True,
        "vertex_centered": True,
        "vertex_centroid_norm": vertex_centroid_norm,
        "area_centroid_norm": area_centroid_norm,
    }


def audit_geometry_population_2d(
    particles: Sequence[ConvexParticle],
) -> dict[str, Any]:
    if not particles:
        raise IrregularGeometryGate2DError("geometry population is empty")
    records = [_audit_particle(particle) for particle in particles]
    diversity = validate_shape_diversity(
        particles,
        minimum_unique_fraction=0.99,
        maximum_fingerprint_multiplicity=2,
        require_face_count_diversity=True,
        require_irregularity_diversity=True,
    )
    if not diversity["valid"]:
        raise IrregularGeometryGate2DError("geometry diversity failed", report=diversity)
    metric_names = (
        "side_count",
        "area",
        "aspect_ratio",
        "minimum_edge_length",
        "shape_irregularity",
        "minimum_parallel_separation_degrees",
        "minimum_radial_separation_ratio",
        "oriented_bounding_box_ratio",
        "oriented_bounding_box_area",
        "oriented_bounding_box_excess_area",
        "vertex_centroid_norm",
        "area_centroid_norm",
    )
    extrema = {
        name: {
            "minimum": min(float(record[name]) for record in records),
            "maximum": max(float(record[name]) for record in records),
        }
        for name in metric_names
    }
    mean_oriented_box_ratio = float(
        np.mean([record["oriented_bounding_box_ratio"] for record in records])
    )
    maximum_oriented_box_ratio = extrema["oriented_bounding_box_ratio"]["maximum"]
    if (
        mean_oriented_box_ratio > MAXIMUM_MEAN_ORIENTED_BOUNDING_BOX_RATIO
        or maximum_oriented_box_ratio > MAXIMUM_ORIENTED_BOUNDING_BOX_RATIO
    ):
        raise IrregularGeometryGate2DError("oriented bounding-box capacity contract failed")
    side_histogram = {
        str(side_count): sum(record["side_count"] == side_count for record in records)
        for side_count in range(SIDE_COUNT_RANGE[0], SIDE_COUNT_RANGE[1] + 1)
    }
    all_side_counts_present = all(side_histogram[str(value)] > 0 for value in range(5, 11))
    if len(records) >= GEOMETRY_GATE_2D_COUNT and not all_side_counts_present:
        raise IrregularGeometryGate2DError(
            "the 1,000-shape gate does not cover every side count from 5 to 10"
        )
    return {
        "valid": True,
        "particle_count": len(records),
        "individual_contract": {"valid": True, "extrema": extrema},
        "diversity": {
            **diversity,
            "distinct_side_count": len(diversity["distinct_face_counts"]),
            "distinct_irregularity_fraction": diversity["distinct_irregularity_count"]
            / len(records),
            "side_count_histogram": side_histogram,
            "all_side_counts_present": all_side_counts_present,
            "mean_oriented_bounding_box_ratio": mean_oriented_box_ratio,
            "maximum_oriented_bounding_box_ratio": maximum_oriented_box_ratio,
        },
        "records": records,
    }


def _generate_population(
    settings: IrregularGeometryGate2DSettings,
) -> tuple[tuple[ConvexParticle, ...], list[int]]:
    particles: list[ConvexParticle] = []
    subseeds: list[int] = []
    for particle_id in range(1, settings.count + 1):
        subseed = derive_subseed(settings.seed, SEED_NAMESPACE, particle_id)
        sample = {
            "particle_id": particle_id,
            "class_id": "geometry_gate_2d",
            "size_bin": "unit_area",
            "diameter": math.sqrt(4.0 / math.pi),
            "target_measure": 1.0,
            "elongated": False,
        }
        try:
            particle = generate_shape(
                sample,
                2,
                subseed,
                face_count_range=SIDE_COUNT_RANGE,
                radial_jitter=RADIAL_JITTER,
                regular_aspect_range=(1.0, MAXIMUM_ASPECT_RATIO),
                min_feature_size=MINIMUM_FEATURE_SIZE,
                minimum_irregularity=MINIMUM_IRREGULARITY,
                minimum_parallel_angle_degrees=MINIMUM_PARALLEL_ANGLE_DEGREES,
                minimum_radial_separation_ratio=MINIMUM_RADIAL_SEPARATION_RATIO,
                max_regeneration_attempts=MAX_REGENERATION_ATTEMPTS,
            )
        except ShapeGenerationError as exc:
            raise IrregularGeometryGate2DError(
                f"particle {particle_id}: generation failed without fallback"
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
    result: list[SimpleNamespace] = []
    for index, particle in enumerate(selected):
        points = np.array(particle.vertices, copy=True)
        points -= np.mean(points, axis=0)
        extent = max(float(np.ptp(points[:, 0])), float(np.ptp(points[:, 1])), 1.0e-12)
        points *= 2.8 / extent
        column = index % columns
        row = index // columns
        points += np.array((2.0 + cell * column, 2.0 + cell * (rows - row - 1)))
        result.append(SimpleNamespace(vertices=points, facets=(), particle_id=index + 1))
    return tuple(result), (columns * cell, rows * cell)


def _write_montage(path: Path, particles: Sequence[ConvexParticle], limit: int) -> None:
    if path.is_symlink():
        raise IrregularGeometryGate2DError("geometry montage must not be a symlink")
    path.parent.mkdir(parents=True, exist_ok=True)
    montage, domain = _montage_particles(particles, limit)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=f".{path.name}.") as directory:
        rendered = write_png(directory, montage, domain, maximum_side=1000)
        os.replace(rendered, path)


def run_irregular_geometry_gate_2d(
    *,
    settings: IrregularGeometryGate2DSettings | None = None,
    report_path: Path | str | None = None,
    montage_path: Path | str | None = None,
) -> IrregularGeometryGate2DResult:
    resolved = settings or IrregularGeometryGate2DSettings()
    destination = Path(report_path) if report_path is not None else None
    montage_destination = Path(montage_path) if montage_path is not None else None
    base = {
        "format_version": FORMAT_VERSION,
        "gate": "irregular_polygon_geometry_2d",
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
    try:
        particles, subseeds = _generate_population(resolved)
        audit = audit_geometry_population_2d(particles)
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
                "particle_count": min(len(particles), resolved.montage_count)
                if montage_destination is not None
                else 0,
                "path": str(montage_destination) if montage_destination is not None else None,
            },
        }
        if montage_destination is not None:
            _write_montage(montage_destination, particles, resolved.montage_count)
        if destination is not None:
            _atomic_json(destination, report)
        return IrregularGeometryGate2DResult(particles, report, destination, montage_destination)
    except (IrregularGeometryGate2DError, OSError, ValueError) as exc:
        failure = {
            **base,
            "valid": False,
            "failure": {"type": type(exc).__name__, "message": str(exc)},
        }
        if destination is not None:
            _atomic_json(destination, failure)
        raise IrregularGeometryGate2DError(str(exc), report=failure) from exc


__all__ = [
    "GEOMETRY_GATE_2D_COUNT",
    "GEOMETRY_GATE_2D_MONTAGE_COUNT",
    "GEOMETRY_GATE_2D_MONTAGE_RELATIVE",
    "GEOMETRY_GATE_2D_REPORT_RELATIVE",
    "GEOMETRY_GATE_2D_SEED",
    "MAXIMUM_ASPECT_RATIO",
    "MAXIMUM_MEAN_ORIENTED_BOUNDING_BOX_RATIO",
    "MAXIMUM_ORIENTED_BOUNDING_BOX_RATIO",
    "MINIMUM_FEATURE_SIZE",
    "MINIMUM_IRREGULARITY",
    "MINIMUM_PARALLEL_ANGLE_DEGREES",
    "MINIMUM_RADIAL_SEPARATION_RATIO",
    "RADIAL_JITTER",
    "SEED_NAMESPACE",
    "SIDE_COUNT_RANGE",
    "IrregularGeometryGate2DError",
    "IrregularGeometryGate2DResult",
    "IrregularGeometryGate2DSettings",
    "audit_geometry_population_2d",
    "run_irregular_geometry_gate_2d",
]
