"""Caracterización reproducible de campañas 2D/3D y comparación 3D cerrada.

El lector no confía en un listado proporcionado por la línea de comandos. Los
72 identificadores esperados se derivan de la configuración resuelta y se
contrastan, en orden, con el manifiesto, el resumen CSV y el árbol ``cases``.
Las campañas históricas que no persistieron diagnósticos de forma o espaciales
se caracterizan reconstruyendo sus polígonos o poliedros mediante el lector TXT
estricto correspondiente a su dimensión.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np

from .campaign import CaseSpec, expand_campaign
from .config import CampaignConfig, load_config
from .irregular_campaign_2d import (
    EXPECTED_CASE_COUNT as EXPECTED_CASE_COUNT_PER_DIMENSION,
    PAIRED_TOTAL_CASE_COUNT,
    namespaced_case_id as namespaced_2d_case_id,
)
from .roundtrip import read_2d, read_3d
from .shape_generation import (
    minimum_parallel_separation_degrees,
    polygon_area,
    polyhedron_volume,
    radial_symmetry_break_index,
    shape_irregularity_index,
)
from .spatial_validation import validate_spatial_distribution
from .validation import validate_shape_diversity


class CampaignCharacterizationError(ValueError):
    """Indica evidencia ausente, ambigua o internamente inconsistente."""


SPATIAL_THRESHOLDS: dict[str, tuple[str, float]] = {
    "maximum_absolute_size_axis_spearman": ("maximum", 0.15),
    "absolute_size_radial_spearman": ("maximum", 0.30),
    "size_quartile_octant_bias_corrected_cramers_v": ("maximum", 0.22),
    "grid_normalized_volume_cv": ("maximum", 1.60),
    "maximum_center_mean_deviation": ("maximum", 0.06),
    "grid_occupied_fraction": ("minimum", 0.75),
}

_CONFIG_IDENTITY_KEYS = (
    "boundary_conditions",
    "box",
    "coarse_aggregate",
    "decisions",
    "dimension",
    "elongated_particles",
    "gradations",
    "master_seed",
    "materials",
    "replicates",
    "sampling_policy",
    "sampling_tolerance",
    "scenarios",
    "topology_profile",
    "units",
)

_PAIRED_SHARED_KEYS = (
    "master_seed",
    "units",
    "materials",
    "coarse_aggregate",
    "elongated_particles",
    "gradations",
    "scenarios",
    "replicates",
    "sampling_policy",
    "sampling_tolerance",
    "topology_profile",
    "shape_generation",
)

_SUMMARY_REQUIRED_FIELDS = {
    "case_id",
    "status",
    "seed",
    "particle_count",
    "requested_aggregate_fraction",
    "realized_aggregate_fraction",
}


def _regular_file(path: Path) -> Path:
    if path.is_symlink() or not path.is_file():
        raise CampaignCharacterizationError(
            f"required artifact is not a regular file: {path}"
        )
    return path


def _read_json(path: Path) -> dict[str, Any]:
    try:
        decoded = json.loads(_regular_file(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CampaignCharacterizationError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(decoded, dict):
        raise CampaignCharacterizationError(f"JSON root must be an object: {path}")
    return decoded


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool):
        raise CampaignCharacterizationError(f"{label} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise CampaignCharacterizationError(f"{label} must be a finite number") from exc
    if not math.isfinite(result):
        raise CampaignCharacterizationError(f"{label} must be finite")
    return result


def _optional_finite(value: object, label: str) -> float | None:
    if value is None or value == "":
        return None
    return _finite(value, label)


def _integer(value: object, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool):
        raise CampaignCharacterizationError(f"{label} must be an integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise CampaignCharacterizationError(f"{label} must be an integer") from exc
    if str(value).strip() not in {str(result), f"+{result}"} and not isinstance(value, int):
        raise CampaignCharacterizationError(f"{label} must be an integer")
    if result < minimum:
        raise CampaignCharacterizationError(f"{label} must be >= {minimum}")
    return result


def _canonical_digest(value: object) -> str:
    encoded = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _case_identity(case: CaseSpec) -> dict[str, object]:
    return {
        "case_id": case.case_id,
        "scenario_id": case.scenario_id,
        "coarse_aggregate_code": case.coarse_aggregate_code,
        "elongated_code": case.elongated_code,
        "gradation_code": case.gradation_code,
        "replicate": case.replicate,
        "seed": case.seed,
    }


def _load_expected_campaign(
    root: Path, expected_dimension: int | None = None,
) -> tuple[dict[str, Any], tuple[CaseSpec, ...], dict[str, Any], int, str]:
    manifest = _read_json(root / "campaign_manifest.json")
    config_path = root / "audit" / "resolved_campaign_config.json"
    cli_fields = {
        "format_version",
        "generator",
        "selected_case_count",
        "selected_case_ids",
        "successful_case_count",
        "failed_case_count",
        "resolved_config",
    }
    cli_schema = cli_fields <= set(manifest)
    historical_schema = config_path.is_file() and not config_path.is_symlink()
    if cli_schema == historical_schema:
        raise CampaignCharacterizationError(
            "campaign must match exactly one manifest schema: historical or generate-campaign CLI"
        )
    if cli_schema:
        if config_path.exists():
            raise CampaignCharacterizationError(
                "generate-campaign CLI schema forbids a competing root resolved config"
            )
        raw_config = manifest.get("resolved_config")
        if not isinstance(raw_config, Mapping):
            raise CampaignCharacterizationError(
                "generate-campaign manifest resolved_config must be an object"
            )
        config_document = dict(raw_config)
        try:
            config = CampaignConfig.from_mapping(config_document)
        except Exception as exc:
            raise CampaignCharacterizationError(
                f"manifest resolved configuration is invalid: {exc}"
            ) from exc
        schema = "generate_campaign_cli_v1"
    else:
        if not historical_schema:
            raise CampaignCharacterizationError(
                "historical schema requires audit/resolved_campaign_config.json"
            )
        if set(manifest) & cli_fields:
            raise CampaignCharacterizationError(
                "historical manifest contains partial generate-campaign CLI fields"
            )
        config_document = _read_json(config_path)
        try:
            config = load_config(config_path)
        except Exception as exc:
            raise CampaignCharacterizationError(
                f"resolved campaign configuration is invalid: {exc}"
            ) from exc
        schema = "historical_root_audit_v1"
    try:
        cases = expand_campaign(config)
    except Exception as exc:
        raise CampaignCharacterizationError(
            f"resolved campaign configuration is invalid: {exc}"
        ) from exc
    if config.dimension not in (2, 3) or len(cases) != 72:
        raise CampaignCharacterizationError(
            "characterization requires a canonical 72-case 2-D or 3-D campaign"
        )
    if expected_dimension is not None and config.dimension != expected_dimension:
        raise CampaignCharacterizationError(
            f"expected a {expected_dimension}-D campaign, got {config.dimension}-D"
        )
    raw_cases = manifest.get("cases")
    if not isinstance(raw_cases, list):
        raise CampaignCharacterizationError("campaign manifest cases must be a list")
    expected_rows = [_case_identity(case) for case in cases]
    if manifest.get("case_count") != 72 or len(raw_cases) != 72:
        raise CampaignCharacterizationError("campaign manifest must contain exactly 72 cases")
    for index, (actual, expected) in enumerate(zip(raw_cases, expected_rows)):
        if not isinstance(actual, Mapping):
            raise CampaignCharacterizationError(f"manifest case {index} must be an object")
        for key, value in expected.items():
            if actual.get(key) != value:
                raise CampaignCharacterizationError(
                    f"manifest {key} differs for expected case {expected['case_id']}"
                )
    if cli_schema:
        expected_ids = [case.case_id for case in cases]
        if (
            manifest.get("format_version") != 1
            or manifest.get("generator") != "external_postprocess"
            or manifest.get("selected_case_count") != 72
            or manifest.get("selected_case_ids") != expected_ids
            or manifest.get("successful_case_count") != 72
            or manifest.get("failed_case_count") != 0
            or _canonical_digest(manifest.get("resolved_config"))
            != _canonical_digest(config.to_dict())
        ):
            raise CampaignCharacterizationError(
                "generate-campaign manifest is incomplete or internally inconsistent"
            )
    return config_document, cases, manifest, config.dimension, schema


def _read_summary(
    path: Path, expected_ids: Sequence[str]
) -> dict[str, dict[str, str]]:
    try:
        handle = _regular_file(path).open("r", encoding="utf-8", newline="")
    except OSError as exc:
        raise CampaignCharacterizationError(f"cannot read summary {path}: {exc}") from exc
    with handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        if not _SUMMARY_REQUIRED_FIELDS <= fields:
            missing = sorted(_SUMMARY_REQUIRED_FIELDS - fields)
            raise CampaignCharacterizationError(
                f"campaign summary is missing required fields: {missing}"
            )
        rows = [dict(row) for row in reader]
    identifiers = [row.get("case_id", "") for row in rows]
    if identifiers != list(expected_ids):
        raise CampaignCharacterizationError(
            "campaign summary case IDs/order differ from the exact expected campaign"
        )
    if len(set(identifiers)) != len(identifiers):
        raise CampaignCharacterizationError("campaign summary contains duplicate case IDs")
    for row in rows:
        if row.get("status") != "ok":
            raise CampaignCharacterizationError(
                f"campaign summary case is not successful: {row.get('case_id')}"
            )
    return {row["case_id"]: row for row in rows}


def _validate_case_tree(root: Path, expected_ids: Sequence[str]) -> None:
    cases_root = root / "cases"
    if cases_root.is_symlink() or not cases_root.is_dir():
        raise CampaignCharacterizationError("campaign cases root must be a directory")
    entries: list[str] = []
    for entry in cases_root.iterdir():
        if entry.is_symlink() or not entry.is_dir():
            raise CampaignCharacterizationError(f"unsafe entry in cases tree: {entry}")
        entries.append(entry.name)
    if set(entries) != set(expected_ids) or len(entries) != len(expected_ids):
        missing = sorted(set(expected_ids) - set(entries))
        unexpected = sorted(set(entries) - set(expected_ids))
        raise CampaignCharacterizationError(
            f"case directory set differs; missing={missing}, unexpected={unexpected}"
        )


def _read_sample(path: Path, case_id: str) -> dict[str, Any]:
    try:
        handle = _regular_file(path).open("r", encoding="utf-8", newline="")
    except OSError as exc:
        raise CampaignCharacterizationError(f"cannot read sample {path}: {exc}") from exc
    with handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        measure_field = next(
            (
                name
                for name in ("target_measure", "target_volume_mm3", "target_volume")
                if name in fields
            ),
            None,
        )
        required = {"particle_id", "class_id", "size_bin", "diameter_mm", "elongated"}
        if not required <= fields or measure_field is None:
            raise CampaignCharacterizationError(
                f"sampled inclusions have an unsupported schema in {case_id}"
            )
        normalized: list[dict[str, Any]] = []
        for ordinal, row in enumerate(reader, start=1):
            particle_id = _integer(
                row.get("particle_id"), f"sample particle_id in {case_id}", minimum=1
            )
            normalized.append(
                {
                    "particle_id": particle_id,
                    "class_id": str(row.get("class_id", "")),
                    "size_bin": str(row.get("size_bin", "")),
                    "diameter": _finite(
                        row.get("diameter_mm"), f"sample diameter in {case_id}"
                    ),
                    "target_measure": _finite(
                        row.get(measure_field), f"sample target measure in {case_id}"
                    ),
                    "elongated": _integer(
                        row.get("elongated"),
                        f"sample elongated flag in {case_id}",
                    ),
                    "ordinal": ordinal,
                }
            )
    identifiers = [row["particle_id"] for row in normalized]
    if identifiers != list(range(1, len(normalized) + 1)):
        raise CampaignCharacterizationError(
            f"sample particle IDs must be consecutive and ordered in {case_id}"
        )
    fingerprint_payload = [
        {
            key: value
            for key, value in row.items()
            if key != "ordinal"
        }
        for row in normalized
    ]
    return {
        "count": len(normalized),
        "target_measure_sum": math.fsum(row["target_measure"] for row in normalized),
        "identity_sha256": _canonical_digest(fingerprint_payload),
        "records": fingerprint_payload,
    }


def _validate_resolved_case_config(
    document: Mapping[str, Any],
    campaign_config: Mapping[str, Any],
    case: CaseSpec,
) -> None:
    allowed_extra = {"case", "sample_report"}
    extra = set(document) - set(campaign_config)
    if not extra <= allowed_extra:
        raise CampaignCharacterizationError(
            f"resolved config contains unexpected fields in {case.case_id}: {sorted(extra)}"
        )
    for key, value in campaign_config.items():
        if document.get(key) != value:
            raise CampaignCharacterizationError(
                f"resolved config field {key} differs in {case.case_id}"
            )
    embedded = document.get("case")
    if embedded is not None:
        if not isinstance(embedded, Mapping):
            raise CampaignCharacterizationError(
                f"resolved case identity must be an object in {case.case_id}"
            )
        for key, value in _case_identity(case).items():
            if embedded.get(key) != value:
                raise CampaignCharacterizationError(
                    f"resolved case identity {key} differs in {case.case_id}"
                )
    sample_report = document.get("sample_report")
    if isinstance(sample_report, Mapping) and sample_report.get("case_id") not in (
        None,
        case.case_id,
    ):
        raise CampaignCharacterizationError(
            f"resolved sample report case identity differs in {case.case_id}"
        )


def _coalesced_number(
    values: Sequence[object], label: str, *, required: bool = True
) -> float | None:
    present = [_finite(value, label) for value in values if value not in (None, "")]
    if not present:
        if required:
            raise CampaignCharacterizationError(f"missing {label}")
        return None
    first = present[0]
    if any(not math.isclose(first, value, rel_tol=1.0e-12, abs_tol=1.0e-12) for value in present[1:]):
        raise CampaignCharacterizationError(f"inconsistent {label}: {present}")
    return first


def _coalesced_integer(
    values: Sequence[object], label: str, *, required: bool = True
) -> int | None:
    present = [_integer(value, label) for value in values if value not in (None, "")]
    if not present:
        if required:
            raise CampaignCharacterizationError(f"missing {label}")
        return None
    if len(set(present)) != 1:
        raise CampaignCharacterizationError(f"inconsistent {label}: {present}")
    return present[0]


def _topology_particle_records(
    case_root: Path, dimension: int
) -> tuple[list[dict[str, Any]], tuple[float, ...]]:
    try:
        topology = (read_2d(case_root) if dimension == 2 else read_3d(case_root)).topology
    except Exception as exc:
        raise CampaignCharacterizationError(
            f"cannot reconstruct strict {dimension}-D TXT topology in "
            f"{case_root.name}: {exc}"
        ) from exc
    records: list[dict[str, Any]] = []
    for element in topology.elements:
        if element.phase != "aggregate":
            continue
        if dimension == 2:
            if len(element.node_loops) != 1:
                raise CampaignCharacterizationError(
                    f"2-D aggregate must have one contour in {case_root.name}"
                )
            cycle = element.node_loops[0]
            vertices = np.asarray(
                [topology.nodes[node_id - 1].coordinates for node_id in cycle],
                dtype=float,
            )
            records.append(
                {
                    "center": np.mean(vertices, axis=0),
                    "measure": polygon_area(vertices),
                    "vertices": vertices,
                    "facets": (),
                }
            )
            continue
        oriented_cycles: list[tuple[int, ...]] = []
        for reference in element.faces:
            cycle = topology.faces[abs(reference) - 1].nodes
            if reference < 0:
                cycle = tuple(reversed(cycle))
            oriented_cycles.append(tuple(cycle))
        node_ids = sorted({node for cycle in oriented_cycles for node in cycle})
        local = {node_id: index for index, node_id in enumerate(node_ids)}
        vertices = np.asarray(
            [topology.nodes[node_id - 1].coordinates for node_id in node_ids],
            dtype=float,
        )
        facets = tuple(tuple(local[node_id] for node_id in cycle) for cycle in oriented_cycles)
        measure = polyhedron_volume(vertices, facets)
        records.append(
            {
                "center": np.mean(vertices, axis=0),
                "measure": measure,
                "vertices": vertices,
                "facets": facets,
            }
        )
    if not records:
        raise CampaignCharacterizationError(
            f"TXT topology contains no aggregate particles in {case_root.name}"
        )
    return records, tuple(float(value) for value in topology.box)


def _derived_shape_report(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    irregularities = [
        shape_irregularity_index(record["vertices"], record["facets"])
        for record in records
    ]
    parallel = [
        minimum_parallel_separation_degrees(record["vertices"], record["facets"])
        for record in records
    ]
    radial = [radial_symmetry_break_index(record["vertices"]) for record in records]
    face_counts = [
        len(record["facets"]) if record["facets"] else len(record["vertices"])
        for record in records
    ]
    diversity = validate_shape_diversity(
        records,
        minimum_unique_fraction=0.99,
        maximum_fingerprint_multiplicity=2,
        require_face_count_diversity=True,
        require_irregularity_diversity=True,
    )
    return {
        "minimum_shape_irregularity": min(irregularities),
        "mean_shape_irregularity": statistics.fmean(irregularities),
        "minimum_parallel_separation_degrees": min(parallel),
        "minimum_radial_separation_ratio": min(radial),
        "minimum_particle_face_count": min(face_counts),
        "maximum_particle_face_count": max(face_counts),
        "shape_diversity": diversity,
        "source": "txt_roundtrip",
    }


def _shape_characterization(
    geometry: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Any]:
    required = (
        "minimum_shape_irregularity",
        "mean_shape_irregularity",
        "minimum_parallel_separation_degrees",
        "minimum_radial_separation_ratio",
    )
    diversity = geometry.get("shape_diversity")
    if all(geometry.get(name) is not None for name in required) and isinstance(
        diversity, Mapping
    ):
        source: Mapping[str, Any] = geometry
        source_name = "validation_report"
    else:
        if records is None:
            raise CampaignCharacterizationError(
                "shape diagnostics are absent and TXT reconstruction was not available"
            )
        source = _derived_shape_report(records)
        diversity = source["shape_diversity"]
        source_name = "txt_roundtrip"
    if not isinstance(diversity, Mapping):
        raise CampaignCharacterizationError("shape diversity report must be an object")
    return {
        "source": source_name,
        "maximum_aspect_ratio": _optional_finite(
            geometry.get("maximum_aspect_ratio"), "maximum aspect ratio"
        ),
        "minimum_face_count": _coalesced_integer(
            [
                geometry.get("minimum_particle_face_count"),
                source.get("minimum_particle_face_count"),
            ],
            "minimum face count",
            required=False,
        ),
        "maximum_face_count": _coalesced_integer(
            [
                geometry.get("maximum_particle_face_count"),
                source.get("maximum_particle_face_count"),
            ],
            "maximum face count",
            required=False,
        ),
        "minimum_irregularity": _finite(
            source.get("minimum_shape_irregularity"), "minimum shape irregularity"
        ),
        "mean_irregularity": _finite(
            source.get("mean_shape_irregularity"), "mean shape irregularity"
        ),
        "minimum_parallel_separation_degrees": _finite(
            source.get("minimum_parallel_separation_degrees"),
            "minimum parallel separation",
        ),
        "minimum_radial_separation_ratio": _finite(
            source.get("minimum_radial_separation_ratio"),
            "minimum radial separation",
        ),
        "diversity": {
            "valid": diversity.get("valid"),
            "unique_fingerprint_count": _coalesced_integer(
                [diversity.get("unique_fingerprint_count")],
                "unique fingerprint count",
                required=False,
            ),
            "unique_fingerprint_fraction": _optional_finite(
                diversity.get("unique_fingerprint_fraction"),
                "unique fingerprint fraction",
            ),
            "maximum_fingerprint_multiplicity": _coalesced_integer(
                [diversity.get("maximum_fingerprint_multiplicity")],
                "maximum fingerprint multiplicity",
                required=False,
            ),
            "distinct_face_counts": diversity.get("distinct_face_counts"),
            "distinct_irregularity_count": _coalesced_integer(
                [diversity.get("distinct_irregularity_count")],
                "distinct irregularity count",
                required=False,
            ),
        },
    }


def _average_ranks(values: np.ndarray) -> np.ndarray:
    _unique, inverse, counts = np.unique(
        values, return_inverse=True, return_counts=True
    )
    starts = np.cumsum(np.concatenate(([0], counts[:-1])))
    return (starts + (counts - 1.0) / 2.0)[inverse]


def _rank_correlation(first: np.ndarray, second: np.ndarray) -> float:
    if len(first) < 2 or min(float(np.std(first)), float(np.std(second))) <= 1.0e-15:
        return 0.0
    return float(np.corrcoef(first, second)[0, 1])


def _analyze_spatial_distribution_2d(
    records: Sequence[Mapping[str, Any]], box: Sequence[float]
) -> dict[str, Any]:
    """Métricas descriptivas 2D análogas, sin inventar una puerta de aprobación."""

    if len(box) != 2 or any(not math.isfinite(value) or value <= 0.0 for value in box):
        raise CampaignCharacterizationError("2-D spatial box must have two lengths")
    if len(records) < 16:
        return {
            "valid": True,
            "statistically_applicable": False,
            "particle_count": len(records),
            "maximum_absolute_size_axis_spearman": 0.0,
            "absolute_size_radial_spearman": 0.0,
            "size_quartile_octant_bias_corrected_cramers_v": 0.0,
            "grid_normalized_volume_cv": 0.0,
            "maximum_center_mean_deviation": 0.0,
            "grid_occupied_fraction": 1.0,
            "region_partition": "quadrants",
        }
    centers = np.asarray([record["center"] for record in records], dtype=float)
    measures = np.asarray([record["measure"] for record in records], dtype=float)
    if centers.shape != (len(records), 2) or not np.all(np.isfinite(centers)):
        raise CampaignCharacterizationError("2-D particle centers are invalid")
    if np.any(~np.isfinite(measures)) or np.any(measures <= 0.0):
        raise CampaignCharacterizationError("2-D particle measures are invalid")
    normalized = centers / np.asarray(box, dtype=float)
    if np.any(normalized < 0.0) or np.any(normalized > 1.0):
        raise CampaignCharacterizationError("2-D particle center lies outside the box")
    size_ranks = _average_ranks(measures)
    axis_correlations = [
        abs(_rank_correlation(size_ranks, _average_ranks(normalized[:, axis])))
        for axis in range(2)
    ]
    radial = np.linalg.norm(normalized - 0.5, axis=1)
    radial_correlation = abs(
        _rank_correlation(size_ranks, _average_ranks(radial))
    )

    grid = np.asarray((2, 4), dtype=int)
    coordinates = np.minimum((normalized * grid).astype(int), grid - 1)
    cell_ids = coordinates[:, 0] + grid[0] * coordinates[:, 1]
    cell_count = int(np.prod(grid))
    counts = np.bincount(cell_ids, minlength=cell_count).astype(float)
    cell_measures = np.bincount(cell_ids, weights=measures, minlength=cell_count)
    measure_cv = float(np.std(cell_measures) / np.mean(cell_measures))
    random_measure_cv = math.sqrt(
        (cell_count - 1.0) * float(np.sum(measures**2))
    ) / float(np.sum(measures))

    size_order = np.argsort(measures, kind="stable")
    quartiles = np.empty(len(size_order), dtype=int)
    quartiles[size_order] = np.minimum(
        3, (4 * np.arange(len(size_order), dtype=int)) // len(size_order)
    )
    quadrants = (
        (normalized[:, 0] >= 0.5).astype(int)
        + 2 * (normalized[:, 1] >= 0.5).astype(int)
    )
    observed = np.zeros((4, 4), dtype=float)
    np.add.at(observed, (quartiles, quadrants), 1.0)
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
    correction = 9.0 / (len(size_order) - 1.0)
    corrected_phi_squared = max(0.0, phi_squared - correction)
    corrected_dimension = 4.0 - 9.0 / (len(size_order) - 1.0)
    denominator = max(corrected_dimension - 1.0, np.finfo(float).tiny)
    cramers_v = math.sqrt(corrected_phi_squared / denominator)
    center_mean = np.mean(normalized, axis=0)
    return {
        "valid": True,
        "statistically_applicable": True,
        "particle_count": len(records),
        "maximum_absolute_size_axis_spearman": max(axis_correlations),
        "absolute_size_axis_spearman": axis_correlations,
        "absolute_size_radial_spearman": radial_correlation,
        "size_quartile_octant_bias_corrected_cramers_v": cramers_v,
        "grid_normalized_volume_cv": measure_cv / random_measure_cv,
        "maximum_center_mean_deviation": float(np.max(np.abs(center_mean - 0.5))),
        "grid_occupied_fraction": float(np.count_nonzero(counts) / cell_count),
        "region_partition": "quadrants",
        "grid": [2, 4],
    }


def _spatial_characterization(
    validation: Mapping[str, Any],
    case_root: Path,
    records: Sequence[Mapping[str, Any]] | None,
    box: Sequence[float] | None,
    dimension: int,
) -> dict[str, Any]:
    persisted_path = case_root / "audit" / "spatial_distribution_report.json"
    if persisted_path.is_file() and not persisted_path.is_symlink():
        source = _read_json(persisted_path)
        source_name = "spatial_distribution_report"
    elif isinstance(validation.get("spatial_distribution"), Mapping):
        source = dict(validation["spatial_distribution"])
        source_name = "validation_report"
    else:
        if records is None or box is None:
            raise CampaignCharacterizationError(
                f"spatial evidence is absent in {case_root.name}"
            )
        source = (
            _analyze_spatial_distribution_2d(records, box)
            if dimension == 2
            else validate_spatial_distribution(records, box)
        )
        source_name = "txt_roundtrip"
    metrics: dict[str, Any] = {"source": source_name, "valid": source.get("valid")}
    for name in SPATIAL_THRESHOLDS:
        metrics[name] = _finite(source.get(name), f"spatial {name} in {case_root.name}")
    checks = _spatial_absolute_checks(metrics) if dimension == 3 else {}
    metrics["threshold_checks"] = checks
    metrics["threshold_profile"] = (
        "official_3d" if dimension == 3 else "descriptive_2d_no_approval_threshold"
    )
    metrics["region_partition"] = source.get(
        "region_partition", "octants" if dimension == 3 else "quadrants"
    )
    metrics["valid"] = bool(source.get("valid", True)) and all(checks.values())
    return metrics


def _spatial_absolute_checks(spatial: Mapping[str, Any]) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    for name, (direction, threshold) in SPATIAL_THRESHOLDS.items():
        value = _finite(spatial.get(name), f"spatial {name}")
        checks[name] = value <= threshold if direction == "maximum" else value >= threshold
    return checks


def _time_characterization(
    row: Mapping[str, Any], placement: Mapping[str, Any], case_id: str
) -> dict[str, Any]:
    components: dict[str, float] = {}
    raw = placement.get("timings")
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            if value not in (None, ""):
                components[str(key)] = _finite(value, f"timing {key} in {case_id}")
    summary_elapsed = _optional_finite(
        row.get("elapsed_seconds"), f"summary elapsed seconds in {case_id}"
    )
    placement_total = components.get("total")
    total = summary_elapsed if summary_elapsed is not None else placement_total
    return {
        "total": total,
        "summary_elapsed": summary_elapsed,
        "placement_total": placement_total,
        "components": components,
    }


def _optional_case_summary(case_root: Path, case: CaseSpec) -> dict[str, Any]:
    path = case_root / "summary.json"
    if not path.exists():
        return {}
    document = _read_json(path)
    if document.get("case_id") != case.case_id:
        raise CampaignCharacterizationError(
            f"legacy case summary identity differs in {case.case_id}"
        )
    return document


def _characterize_case(
    root: Path,
    campaign_config: Mapping[str, Any],
    case: CaseSpec,
    row: Mapping[str, Any],
    dimension: int,
) -> dict[str, Any]:
    case_root = root / "cases" / case.case_id
    audit = case_root / "audit"
    resolved = _read_json(audit / "resolved_config.json")
    _validate_resolved_case_config(resolved, campaign_config, case)
    validation = _read_json(audit / "validation_report.json")
    placement = _read_json(audit / "placement_report.json")
    legacy_summary = _optional_case_summary(case_root, case)
    geometry = validation.get("geometry")
    if not isinstance(geometry, Mapping):
        raise CampaignCharacterizationError(
            f"validation geometry is missing in {case.case_id}"
        )
    sample = _read_sample(audit / "sampled_inclusions.csv", case.case_id)

    row_seed = _coalesced_integer(
        [row.get("seed"), legacy_summary.get("seed"), case.seed],
        f"seed in {case.case_id}",
    )
    if row_seed != case.seed:
        raise CampaignCharacterizationError(f"summary seed differs in {case.case_id}")
    particle_count = _coalesced_integer(
        [
            row.get("particle_count"),
            legacy_summary.get("particle_count"),
            geometry.get("particle_count"),
            placement.get("particle_count"),
            sample["count"],
        ],
        f"particle count in {case.case_id}",
    )
    requested = _coalesced_number(
        [
            row.get("requested_aggregate_fraction"),
            legacy_summary.get("requested_aggregate_fraction"),
            campaign_config["coarse_aggregate"][case.coarse_aggregate_code],
        ],
        f"requested aggregate fraction in {case.case_id}",
    )
    realized = _coalesced_number(
        [
            row.get("realized_aggregate_fraction"),
            legacy_summary.get("realized_aggregate_fraction"),
            geometry.get("aggregate_fraction"),
        ],
        f"realized aggregate fraction in {case.case_id}",
    )
    aggregate_measure = _finite(
        geometry.get("aggregate_measure"), f"aggregate measure in {case.case_id}"
    )
    domain_measure = _finite(
        geometry.get("domain_measure"), f"domain measure in {case.case_id}"
    )
    if not math.isclose(
        aggregate_measure / domain_measure,
        float(realized),
        rel_tol=1.0e-10,
        abs_tol=1.0e-12,
    ):
        raise CampaignCharacterizationError(
            f"aggregate measure/fraction are inconsistent in {case.case_id}"
        )

    needs_shape_fallback = not (
        geometry.get("minimum_shape_irregularity") is not None
        and geometry.get("mean_shape_irregularity") is not None
        and geometry.get("minimum_parallel_separation_degrees") is not None
        and geometry.get("minimum_radial_separation_ratio") is not None
        and isinstance(geometry.get("shape_diversity"), Mapping)
    )
    has_spatial = (
        (audit / "spatial_distribution_report.json").is_file()
        or isinstance(validation.get("spatial_distribution"), Mapping)
    )
    records: list[dict[str, Any]] | None = None
    topology_box: tuple[float, ...] | None = None
    if needs_shape_fallback or not has_spatial:
        records, topology_box = _topology_particle_records(case_root, dimension)
        if len(records) != particle_count:
            raise CampaignCharacterizationError(
                f"TXT aggregate count differs in {case.case_id}"
            )

    contacts = {
        "contact_count": _coalesced_integer(
            [row.get("contact_count"), placement.get("contact_count")],
            f"contact count in {case.case_id}",
            required=False,
        ),
        "wall_contact_count": _coalesced_integer(
            [row.get("wall_contact_count"), placement.get("wall_contact_count")],
            f"wall contact count in {case.case_id}",
            required=False,
        ),
        "sum_delta_squared": _coalesced_number(
            [row.get("sum_delta_squared"), placement.get("sum_delta_squared")],
            f"sum delta squared in {case.case_id}",
            required=False,
        ),
        "maximum_penetration": _coalesced_number(
            [row.get("maximum_penetration"), placement.get("maximum_penetration")],
            f"maximum penetration in {case.case_id}",
            required=False,
        ),
    }
    placement_valid = placement.get("valid") is True or placement.get("success") is True
    identity_report = placement.get("identity_and_shape")
    identity_and_shape_valid = (
        identity_report.get("valid")
        if isinstance(identity_report, Mapping)
        else None
    )
    final_uniform_scale = _coalesced_number(
        [row.get("final_uniform_scale"), placement.get("final_uniform_scale")],
        f"final uniform scale in {case.case_id}",
        required=False,
    )
    spatial = _spatial_characterization(
        validation, case_root, records, topology_box, dimension
    )
    shape = _shape_characterization(geometry, records)
    validation_valid = validation.get("valid") is True and geometry.get("valid") is True
    artifact_valid = validation_valid and placement_valid and spatial["valid"] is True
    return {
        "case_id": case.case_id,
        "dimension": dimension,
        "seed": case.seed,
        "artifact_valid": artifact_valid,
        "validation_valid": validation_valid,
        "placement_valid": placement_valid,
        "identity_and_shape_valid": identity_and_shape_valid,
        "final_uniform_scale": final_uniform_scale,
        "fractions": {
            "requested": requested,
            "realized": realized,
            "signed_error": float(realized) - float(requested),
            "absolute_error": abs(float(realized) - float(requested)),
            "aggregate_measure": aggregate_measure,
            "domain_measure": domain_measure,
        },
        "timings_seconds": _time_characterization(row, placement, case.case_id),
        "particles": {
            "count": particle_count,
            "sample_target_measure_sum": sample["target_measure_sum"],
            "sample_identity_sha256": sample["identity_sha256"],
        },
        "contacts": contacts,
        "shape": shape,
        "spatial": spatial,
    }


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _stats(values: Sequence[float | int | None]) -> dict[str, Any]:
    present = [float(value) for value in values if value is not None]
    if not present:
        return {"count": 0, "sum": None, "min": None, "max": None, "mean": None,
                "median": None, "p05": None, "p95": None}
    return {
        "count": len(present),
        "sum": math.fsum(present),
        "min": min(present),
        "max": max(present),
        "mean": statistics.fmean(present),
        "median": statistics.median(present),
        "p05": _quantile(present, 0.05),
        "p95": _quantile(present, 0.95),
    }


def _aggregate_characterization(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def values(section: str, name: str) -> list[Any]:
        return [case[section].get(name) for case in cases]

    timing_components = sorted(
        {
            name
            for case in cases
            for name in case["timings_seconds"]["components"]
        }
    )
    return {
        "case_count": len(cases),
        "valid_case_count": sum(case["artifact_valid"] is True for case in cases),
        "fractions": {
            name: _stats(values("fractions", name))
            for name in ("requested", "realized", "signed_error", "absolute_error")
        },
        "timings_seconds": {
            "total": _stats(
                [case["timings_seconds"]["total"] for case in cases]
            ),
            "components": {
                name: _stats(
                    [case["timings_seconds"]["components"].get(name) for case in cases]
                )
                for name in timing_components
            },
        },
        "particles": {
            "count": _stats(values("particles", "count")),
            "sample_target_measure_sum": _stats(
                values("particles", "sample_target_measure_sum")
            ),
        },
        "contacts": {
            name: _stats(values("contacts", name))
            for name in (
                "contact_count",
                "wall_contact_count",
                "sum_delta_squared",
                "maximum_penetration",
            )
        },
        "shape": {
            name: _stats(values("shape", name))
            for name in (
                "maximum_aspect_ratio",
                "minimum_face_count",
                "maximum_face_count",
                "minimum_irregularity",
                "mean_irregularity",
                "minimum_parallel_separation_degrees",
                "minimum_radial_separation_ratio",
            )
        },
        "diversity": {
            name: _stats(
                [case["shape"]["diversity"].get(name) for case in cases]
            )
            for name in (
                "unique_fingerprint_count",
                "unique_fingerprint_fraction",
                "maximum_fingerprint_multiplicity",
                "distinct_irregularity_count",
            )
        },
        "spatial": {
            name: _stats(values("spatial", name)) for name in SPATIAL_THRESHOLDS
        },
    }


def characterize_campaign(
    campaign_root: Path | str, *, expected_dimension: int | None = None
) -> dict[str, Any]:
    """Lee y caracteriza una campaña dimensional completa sin modificarla."""

    root = Path(campaign_root).resolve()
    if root.is_symlink() or not root.is_dir():
        raise CampaignCharacterizationError(f"campaign root is not a directory: {root}")
    (
        config_document,
        expected_cases,
        manifest,
        dimension,
        artifact_schema,
    ) = _load_expected_campaign(root, expected_dimension)
    expected_ids = tuple(case.case_id for case in expected_cases)
    summary = _read_summary(root / "campaign_summary.csv", expected_ids)
    _validate_case_tree(root, expected_ids)
    characterized = [
        _characterize_case(
            root, config_document, case, summary[case.case_id], dimension
        )
        for case in expected_cases
    ]
    identity_payload = {
        key: config_document.get(key) for key in _CONFIG_IDENTITY_KEYS
    }
    paired_identity_payload = {
        key: config_document.get(key) for key in _PAIRED_SHARED_KEYS
    }
    paired_shape_generation = dict(
        paired_identity_payload.get("shape_generation") or {}
    )
    paired_shape_generation.pop("polyhedron_strategy", None)
    paired_identity_payload["shape_generation"] = paired_shape_generation
    result = {
        "schema_version": 1,
        "mode": "characterize",
        "campaign_root": str(root),
        "dimension": dimension,
        "artifact_schema": artifact_schema,
        "valid": all(case["artifact_valid"] is True for case in characterized),
        "expected_case_count": 72,
        "case_ids": list(expected_ids),
        "campaign_identity_sha256": _canonical_digest(identity_payload),
        "paired_shared_contract_sha256": _canonical_digest(
            paired_identity_payload
        ),
        "manifest_sha256": _canonical_digest(manifest),
        "cases": characterized,
    }
    result["aggregates"] = _aggregate_characterization(characterized)
    return result


def characterize_campaign_pair(
    campaign_2d_root: Path | str | None,
    campaign_3d_root: Path | str | None,
) -> dict[str, Any]:
    """Caracteriza el par y solo aprueba una matriz completa de 72+72 casos."""

    if campaign_2d_root is None:
        raise CampaignCharacterizationError(
            "the 2-D campaign root is required; 3-D alone cannot satisfy 144 cases"
        )
    if campaign_3d_root is None:
        raise CampaignCharacterizationError(
            "the 3-D campaign root is required; 2-D alone cannot satisfy 144 cases"
        )
    campaign_2d = characterize_campaign(campaign_2d_root, expected_dimension=2)
    campaign_3d = characterize_campaign(campaign_3d_root, expected_dimension=3)
    failures: list[str] = []
    if (
        campaign_2d["paired_shared_contract_sha256"]
        != campaign_3d["paired_shared_contract_sha256"]
    ):
        failures.append("shared 2-D/3-D campaign contract differs")
    if campaign_2d["case_ids"] != campaign_3d["case_ids"]:
        failures.append("paired 2-D/3-D case ID sequences differ")
    paired_cases: list[dict[str, Any]] = []
    for case_2d, case_3d in zip(campaign_2d["cases"], campaign_3d["cases"]):
        exact_zero_2d = all(
            case_2d["contacts"].get(name) == 0
            for name in (
                "contact_count",
                "wall_contact_count",
                "sum_delta_squared",
                "maximum_penetration",
            )
        )
        exact_zero_3d = all(
            case_3d["contacts"].get(name) == 0
            for name in (
                "contact_count",
                "wall_contact_count",
                "sum_delta_squared",
                "maximum_penetration",
            )
        )
        checks = {
            "case_id": case_2d["case_id"] == case_3d["case_id"],
            "seed": case_2d["seed"] == case_3d["seed"],
            "requested_fraction": math.isclose(
                float(case_2d["fractions"]["requested"]),
                float(case_3d["fractions"]["requested"]),
                rel_tol=0.0,
                abs_tol=1.0e-15,
            ),
            "both_artifacts_valid": (
                case_2d["artifact_valid"] is True
                and case_3d["artifact_valid"] is True
            ),
            "2d_exact_zero_contacts": exact_zero_2d,
            "3d_exact_zero_contacts": exact_zero_3d,
        }
        case_id = str(case_2d["case_id"])
        case_failures = [name for name, passed in checks.items() if not passed]
        failures.extend(
            f"{case_id}: paired check failed: {name}" for name in case_failures
        )
        paired_cases.append(
            {
                "case_id": case_id,
                "global_keys": [
                    namespaced_2d_case_id(case_id),
                    f"3d:{case_id}",
                ],
                "valid": not case_failures,
                "checks": checks,
                "particle_count": {
                    "2d": case_2d["particles"]["count"],
                    "3d": case_3d["particles"]["count"],
                },
                "realized_aggregate_fraction": {
                    "2d": case_2d["fractions"]["realized"],
                    "3d": case_3d["fractions"]["realized"],
                },
                "elapsed_seconds": {
                    "2d": case_2d["timings_seconds"]["total"],
                    "3d": case_3d["timings_seconds"]["total"],
                },
            }
        )
    observed_2d = len(campaign_2d["cases"])
    observed_3d = len(campaign_3d["cases"])
    dimensions_present = [
        dimension
        for dimension, observed in (("2d", observed_2d), ("3d", observed_3d))
        if observed == EXPECTED_CASE_COUNT_PER_DIMENSION
    ]
    missing_dimensions = [
        dimension for dimension in ("2d", "3d") if dimension not in dimensions_present
    ]
    global_keys = [
        key for paired in paired_cases for key in paired["global_keys"]
    ]
    total_count = observed_2d + observed_3d
    completion = {
        "required_dimensions": ["2d", "3d"],
        "dimensions_present": dimensions_present,
        "missing_dimensions": missing_dimensions,
        "expected_case_count_by_dimension": {
            "2d": EXPECTED_CASE_COUNT_PER_DIMENSION,
            "3d": EXPECTED_CASE_COUNT_PER_DIMENSION,
        },
        "observed_case_count_by_dimension": {
            "2d": observed_2d,
            "3d": observed_3d,
        },
        "expected_total_case_count": PAIRED_TOTAL_CASE_COUNT,
        "observed_total_case_count": total_count,
        "global_key_count": len(global_keys),
        "global_keys_are_unique": len(set(global_keys)) == PAIRED_TOTAL_CASE_COUNT,
    }
    completion["complete"] = bool(
        not missing_dimensions
        and total_count == PAIRED_TOTAL_CASE_COUNT
        and len(set(global_keys)) == PAIRED_TOTAL_CASE_COUNT
        and len(paired_cases) == EXPECTED_CASE_COUNT_PER_DIMENSION
    )
    if completion["complete"] is not True:
        failures.append("paired completion contract requires exactly 72 2-D + 72 3-D cases")
    return {
        "schema_version": 1,
        "mode": "characterize_pair_2d_3d",
        "valid": not failures,
        "completion_contract": completion,
        "shared_contract_sha256": campaign_2d[
            "paired_shared_contract_sha256"
        ],
        "campaign_2d": campaign_2d,
        "campaign_3d": campaign_3d,
        "paired_cases": paired_cases,
        "failures": failures,
    }


def _relative_difference(first: float, second: float) -> float:
    return abs(second - first) / max(abs(first), np.finfo(float).tiny)


def _spatial_utilization(value: float, direction: str, threshold: float) -> float:
    if direction == "maximum":
        return value / threshold
    return max(0.0, (1.0 - value) / (1.0 - threshold))


def _campaign_spatial_regression(
    baseline_cases: Sequence[Mapping[str, Any]],
    candidate_cases: Sequence[Mapping[str, Any]],
    allowed_regression: float,
) -> tuple[dict[str, Any], list[str]]:
    report: dict[str, Any] = {}
    failures: list[str] = []
    for name, (direction, threshold) in SPATIAL_THRESHOLDS.items():
        baseline_values = [float(case["spatial"][name]) for case in baseline_cases]
        candidate_values = [float(case["spatial"][name]) for case in candidate_cases]
        baseline_utilization = [
            _spatial_utilization(value, direction, threshold) for value in baseline_values
        ]
        candidate_utilization = [
            _spatial_utilization(value, direction, threshold) for value in candidate_values
        ]
        baseline_mean = statistics.fmean(baseline_utilization)
        candidate_mean = statistics.fmean(candidate_utilization)
        baseline_worst = max(baseline_utilization)
        candidate_worst = max(candidate_utilization)
        mean_passed = candidate_mean <= baseline_mean + allowed_regression + 1.0e-12
        worst_passed = candidate_worst <= baseline_worst + allowed_regression + 1.0e-12
        report[name] = {
            "direction": direction,
            "threshold": threshold,
            "baseline_mean_threshold_utilization": baseline_mean,
            "candidate_mean_threshold_utilization": candidate_mean,
            "baseline_worst_threshold_utilization": baseline_worst,
            "candidate_worst_threshold_utilization": candidate_worst,
            "allowed_regression": allowed_regression,
            "mean_passed": mean_passed,
            "worst_passed": worst_passed,
            "passed": mean_passed and worst_passed,
        }
        if not (mean_passed and worst_passed):
            failures.append(f"campaign spatial threshold utilization regressed for {name}")
    return report, failures


def compare_campaigns(
    baseline_root: Path | str,
    candidate_root: Path | str,
    *,
    maximum_relative_volume_drift: float = 0.005,
    maximum_spatial_threshold_regression: float = 0.05,
) -> dict[str, Any]:
    """Compara v2-v3 y devuelve un informe que cierra ante regresiones."""

    if (
        not math.isfinite(maximum_relative_volume_drift)
        or maximum_relative_volume_drift < 0.0
        or not math.isfinite(maximum_spatial_threshold_regression)
        or maximum_spatial_threshold_regression < 0.0
    ):
        raise ValueError("comparison tolerances must be finite and non-negative")
    baseline = characterize_campaign(baseline_root, expected_dimension=3)
    candidate = characterize_campaign(candidate_root, expected_dimension=3)
    failures: list[str] = []
    if baseline["case_ids"] != candidate["case_ids"]:
        failures.append("candidate case identities differ from baseline")
    if baseline["campaign_identity_sha256"] != candidate["campaign_identity_sha256"]:
        failures.append("candidate campaign configuration identity differs from baseline")

    case_comparisons: list[dict[str, Any]] = []
    for first, second in zip(baseline["cases"], candidate["cases"]):
        case_failures: list[str] = []
        identity_checks = {
            "case_id": first["case_id"] == second["case_id"],
            "seed": first["seed"] == second["seed"],
            "particle_count": first["particles"]["count"]
            == second["particles"]["count"],
            "sample_population": first["particles"]["sample_identity_sha256"]
            == second["particles"]["sample_identity_sha256"],
            "placement_identity_and_shape": second["identity_and_shape_valid"] is True,
        }
        for name, passed in identity_checks.items():
            if not passed:
                case_failures.append(f"identity check failed: {name}")

        baseline_measure = float(first["fractions"]["aggregate_measure"])
        candidate_measure = float(second["fractions"]["aggregate_measure"])
        baseline_fraction = float(first["fractions"]["realized"])
        candidate_fraction = float(second["fractions"]["realized"])
        volume_checks = {
            "requested_fraction": math.isclose(
                float(first["fractions"]["requested"]),
                float(second["fractions"]["requested"]),
                rel_tol=0.0,
                abs_tol=1.0e-15,
            ),
            "domain_measure": math.isclose(
                float(first["fractions"]["domain_measure"]),
                float(second["fractions"]["domain_measure"]),
                rel_tol=1.0e-12,
                abs_tol=1.0e-12,
            ),
            "sample_target_measure": math.isclose(
                float(first["particles"]["sample_target_measure_sum"]),
                float(second["particles"]["sample_target_measure_sum"]),
                rel_tol=1.0e-12,
                abs_tol=1.0e-12,
            ),
            "realized_fraction_drift": _relative_difference(
                baseline_fraction, candidate_fraction
            )
            <= maximum_relative_volume_drift,
            "aggregate_measure_drift": _relative_difference(
                baseline_measure, candidate_measure
            )
            <= maximum_relative_volume_drift,
        }
        for name, passed in volume_checks.items():
            if not passed:
                case_failures.append(f"volume check failed: {name}")

        contact_checks = {
            name: second["contacts"][name] == 0
            for name in (
                "contact_count",
                "wall_contact_count",
                "sum_delta_squared",
                "maximum_penetration",
            )
        }
        for name, passed in contact_checks.items():
            if not passed:
                case_failures.append(f"terminal contact check failed: {name}")
        spatial_checks = _spatial_absolute_checks(second["spatial"])
        if second["spatial"]["valid"] is not True:
            case_failures.append("candidate spatial report is invalid")
        for name, passed in spatial_checks.items():
            if not passed:
                case_failures.append(f"candidate spatial threshold failed: {name}")
        if second["validation_valid"] is not True or second["placement_valid"] is not True:
            case_failures.append("candidate validation or placement is invalid")
        diversity_valid = second["shape"]["diversity"].get("valid")
        if diversity_valid is not True:
            case_failures.append("candidate shape diversity is invalid")

        case_comparisons.append(
            {
                "case_id": first["case_id"],
                "valid": not case_failures,
                "identity_checks": identity_checks,
                "volume_checks": volume_checks,
                "volume_relative_drift": {
                    "realized_fraction": _relative_difference(
                        baseline_fraction, candidate_fraction
                    ),
                    "aggregate_measure": _relative_difference(
                        baseline_measure, candidate_measure
                    ),
                },
                "contact_checks": contact_checks,
                "spatial_threshold_checks": spatial_checks,
                "failures": case_failures,
            }
        )
        failures.extend(f"{first['case_id']}: {failure}" for failure in case_failures)

    spatial_regression, spatial_failures = _campaign_spatial_regression(
        baseline["cases"],
        candidate["cases"],
        maximum_spatial_threshold_regression,
    )
    failures.extend(spatial_failures)
    result = {
        "schema_version": 1,
        "mode": "compare",
        "valid": not failures,
        "thresholds": {
            "maximum_relative_volume_drift": maximum_relative_volume_drift,
            "maximum_spatial_threshold_regression": (
                maximum_spatial_threshold_regression
            ),
            "absolute_spatial_thresholds": {
                name: {"direction": direction, "value": value}
                for name, (direction, value) in SPATIAL_THRESHOLDS.items()
            },
        },
        "baseline": baseline,
        "candidate": candidate,
        "case_comparisons": case_comparisons,
        "campaign_spatial_regression": spatial_regression,
        "failures": failures,
    }
    return result


def write_atomic_json(path: Path | str, document: Mapping[str, Any]) -> None:
    """Persiste JSON mediante fsync y reemplazo atómico en el directorio destino."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        raise CampaignCharacterizationError(
            f"refusing to replace a symbolic-link output: {destination}"
        )
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(document, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


__all__ = [
    "CampaignCharacterizationError",
    "SPATIAL_THRESHOLDS",
    "characterize_campaign",
    "characterize_campaign_pair",
    "compare_campaigns",
    "write_atomic_json",
]
