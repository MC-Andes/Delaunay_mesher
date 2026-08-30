"""Comprobaciones independientes de homogeneidad espacial para partículas 3D."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np


class SpatialDistributionError(ValueError):
    """Indica que no se pueden analizar los centros o medidas de las partículas."""


def _value(item: object, name: str) -> Any:
    if isinstance(item, Mapping):
        return item[name]
    return getattr(item, name)


def _box_lengths(box: object) -> tuple[float, float, float]:
    if isinstance(box, Mapping):
        values = tuple(float(box[name]) for name in ("Lx", "Ly", "Lz"))
    elif all(hasattr(box, name) for name in ("Lx", "Ly", "Lz")):
        values = tuple(float(getattr(box, name)) for name in ("Lx", "Ly", "Lz"))
    else:
        values = tuple(float(value) for value in box)  # type: ignore[arg-type]
    if len(values) != 3 or any(not math.isfinite(value) or value <= 0 for value in values):
        raise SpatialDistributionError("box must contain three positive lengths")
    return values  # type: ignore[return-value]


def _average_ranks(values: np.ndarray) -> np.ndarray:
    _unique, inverse, counts = np.unique(
        values, return_inverse=True, return_counts=True
    )
    starts = np.cumsum(np.concatenate(([0], counts[:-1])))
    return (starts + (counts - 1.0) / 2.0)[inverse]


def _correlation(first: np.ndarray, second: np.ndarray) -> float:
    if len(first) < 2 or min(float(np.std(first)), float(np.std(second))) <= 1.0e-15:
        return 0.0
    return float(np.corrcoef(first, second)[0, 1])


def analyze_spatial_distribution(
    particles: Sequence[object], box: object
) -> dict[str, Any]:
    """Mide homogeneidad y dependencia tamaño-posición sin confiar en metadatos."""

    if len(particles) < 16:
        raise SpatialDistributionError("at least 16 particles are required")
    lengths = _box_lengths(box)
    centers = np.asarray([_value(item, "center") for item in particles], dtype=float)
    measures = np.asarray(
        [float(_value(item, "measure")) for item in particles], dtype=float
    )
    if centers.shape != (len(particles), 3) or not np.all(np.isfinite(centers)):
        raise SpatialDistributionError("particle centers must be finite 3-D points")
    if np.any(~np.isfinite(measures)) or np.any(measures <= 0.0):
        raise SpatialDistributionError("particle measures must be finite and positive")

    normalized = centers / np.asarray(lengths)
    if np.any(normalized < 0.0) or np.any(normalized > 1.0):
        raise SpatialDistributionError("particle center lies outside the box")
    size_ranks = _average_ranks(measures)
    axis_correlations = [
        abs(_correlation(size_ranks, _average_ranks(normalized[:, axis])))
        for axis in range(3)
    ]
    radial = np.linalg.norm(normalized - 0.5, axis=1)
    radial_correlation = abs(
        _correlation(size_ranks, _average_ranks(radial))
    )

    grid = np.asarray((2, 4, 2), dtype=int)
    coordinates = np.minimum((normalized * grid).astype(int), grid - 1)
    cell_ids = (
        coordinates[:, 0]
        + grid[0] * coordinates[:, 1]
        + grid[0] * grid[1] * coordinates[:, 2]
    )
    cell_count = int(np.prod(grid))
    counts = np.bincount(cell_ids, minlength=cell_count).astype(float)
    volumes = np.bincount(cell_ids, weights=measures, minlength=cell_count)
    volume_cv = float(np.std(volumes) / np.mean(volumes))
    random_volume_cv = math.sqrt(
        (cell_count - 1.0) * float(np.sum(measures**2))
    ) / float(np.sum(measures))

    size_order = np.argsort(measures, kind="stable")
    quartiles = np.empty(len(size_order), dtype=int)
    quartiles[size_order] = np.minimum(
        3, (4 * np.arange(len(size_order), dtype=int)) // len(size_order)
    )
    octants = (
        (normalized[:, 0] >= 0.5).astype(int)
        + 2 * (normalized[:, 1] >= 0.5).astype(int)
        + 4 * (normalized[:, 2] >= 0.5).astype(int)
    )
    observed = np.zeros((4, 8), dtype=float)
    np.add.at(observed, (quartiles, octants), 1.0)
    expected = np.outer(np.sum(observed, axis=1), np.sum(observed, axis=0))
    expected /= len(size_order)
    valid_expected = expected > 0.0
    chi_squared = float(
        np.sum(
            ((observed[valid_expected] - expected[valid_expected]) ** 2)
            / expected[valid_expected]
        )
    )
    phi_squared = chi_squared / len(size_order)
    corrected_phi_squared = max(
        0.0, phi_squared - 21.0 / (len(size_order) - 1.0)
    )
    corrected_rows = 4.0 - 9.0 / (len(size_order) - 1.0)
    corrected_columns = 8.0 - 49.0 / (len(size_order) - 1.0)
    cramers_v = math.sqrt(
        corrected_phi_squared
        / min(corrected_rows - 1.0, corrected_columns - 1.0)
    )

    return {
        "particle_count": len(particles),
        "box": list(lengths),
        "maximum_absolute_size_axis_spearman": max(axis_correlations),
        "absolute_size_axis_spearman": axis_correlations,
        "absolute_size_radial_spearman": radial_correlation,
        "size_quartile_octant_bias_corrected_cramers_v": cramers_v,
        "grid": [2, 4, 2],
        "grid_particle_counts": [int(value) for value in counts],
        "grid_occupied_fraction": float(np.count_nonzero(counts) / cell_count),
        "grid_particle_count_cv": float(np.std(counts) / np.mean(counts)),
        "grid_particle_volume_cv": volume_cv,
        "grid_random_volume_cv": random_volume_cv,
        "grid_normalized_volume_cv": volume_cv / random_volume_cv,
        "normalized_center_mean": [float(value) for value in np.mean(normalized, axis=0)],
        "maximum_center_mean_deviation": float(
            np.max(np.abs(np.mean(normalized, axis=0) - 0.5))
        ),
    }


def validate_spatial_distribution(
    particles: Sequence[object],
    box: object,
    *,
    maximum_axis_spearman: float = 0.15,
    maximum_radial_spearman: float = 0.30,
    maximum_cramers_v: float = 0.22,
    maximum_normalized_volume_cv: float = 1.60,
    maximum_center_mean_deviation: float = 0.06,
    minimum_grid_occupied_fraction: float = 0.75,
) -> dict[str, Any]:
    """Aplica puertas explícitas de homogeneidad espacial y contra la segregación."""

    if len(particles) < 16:
        return {
            "valid": True,
            "statistically_applicable": False,
            "skip_reason": "at least 16 particles are required for spatial statistics",
            "particle_count": len(particles),
            "maximum_absolute_size_axis_spearman": 0.0,
            "absolute_size_axis_spearman": [0.0, 0.0, 0.0],
            "absolute_size_radial_spearman": 0.0,
            "size_quartile_octant_bias_corrected_cramers_v": 0.0,
            "grid_normalized_volume_cv": 0.0,
            "maximum_center_mean_deviation": 0.0,
            "grid_occupied_fraction": 1.0,
            "checks": {},
            "thresholds": {},
        }
    report = analyze_spatial_distribution(particles, box)
    checks = {
        "size_axis_spearman": report["maximum_absolute_size_axis_spearman"]
        <= maximum_axis_spearman,
        "size_radial_spearman": report["absolute_size_radial_spearman"]
        <= maximum_radial_spearman,
        "size_quartile_octant_independence": report[
            "size_quartile_octant_bias_corrected_cramers_v"
        ]
        <= maximum_cramers_v,
        "normalized_voxel_volume_dispersion": report["grid_normalized_volume_cv"]
        <= maximum_normalized_volume_cv,
        "center_cloud_is_centered": report["maximum_center_mean_deviation"]
        <= maximum_center_mean_deviation,
        "voxel_coverage": report["grid_occupied_fraction"]
        >= minimum_grid_occupied_fraction,
    }
    report.update(
        {
            "valid": all(checks.values()),
            "statistically_applicable": True,
            "checks": checks,
            "thresholds": {
                "maximum_axis_spearman": maximum_axis_spearman,
                "maximum_radial_spearman": maximum_radial_spearman,
                "maximum_cramers_v": maximum_cramers_v,
                "maximum_normalized_volume_cv": maximum_normalized_volume_cv,
                "maximum_center_mean_deviation": maximum_center_mean_deviation,
                "minimum_grid_occupied_fraction": minimum_grid_occupied_fraction,
            },
        }
    )
    return report


__all__ = [
    "SpatialDistributionError",
    "analyze_spatial_distribution",
    "validate_spatial_distribution",
]
