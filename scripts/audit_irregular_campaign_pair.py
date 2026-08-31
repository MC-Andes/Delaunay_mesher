#!/usr/bin/env python3
"""Audita la paridad y, opcionalmente, las dos campañas irregulares completas."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from external_postprocess.campaign import expand_campaign  # noqa: E402
from external_postprocess.config import load_config  # noqa: E402


DEFAULT_CONFIG_2D = REPOSITORY / "examples/external_campaign_irregular_2d.json"
DEFAULT_CONFIG_3D = REPOSITORY / "examples/external_campaign_irregular_3d_w100.json"
SHARED_KEYS = (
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


class IrregularCampaignAuditError(ValueError):
    """Indica una divergencia del contrato emparejado o de sus resultados."""


def _sha256(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise IrregularCampaignAuditError(f"archivo regular requerido no disponible: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> Mapping[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise IrregularCampaignAuditError(f"JSON requerido no disponible: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise IrregularCampaignAuditError(f"JSON raíz no es objeto: {path}")
    return value


def _shared_contract(config: Any) -> dict[str, Any]:
    resolved = config.to_dict()
    return {key: resolved[key] for key in SHARED_KEYS}


def _summary(root: Path, expected_ids: Sequence[str]) -> dict[str, dict[str, str]]:
    path = root / "campaign_summary.csv"
    if path.is_symlink() or not path.is_file():
        raise IrregularCampaignAuditError(f"resumen requerido no disponible: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    indexed = {row.get("case_id", ""): row for row in rows}
    if len(rows) != 72 or len(indexed) != 72 or set(indexed) != set(expected_ids):
        raise IrregularCampaignAuditError(
            f"{root} no contiene exactamente los 72 casos esperados"
        )
    failed = sorted(case_id for case_id, row in indexed.items() if row.get("status") != "ok")
    if failed:
        raise IrregularCampaignAuditError(f"casos fallidos en {root}: {failed[:8]}")
    return indexed


def _audit_campaign(
    root: Path,
    expected_ids: Sequence[str],
    config: Any,
    *,
    exact_contacts: bool,
) -> dict[str, Any]:
    rows = _summary(root, expected_ids)
    minimum_irregularity = float(config.shape_generation["minimum_irregularity"])
    minimum_angle = float(config.shape_generation["minimum_parallel_angle_degrees"])
    face_lower, face_upper = config.shape_generation["face_count_range"]
    observed_irregularities: list[float] = []
    observed_angles: list[float] = []
    for case_id in expected_ids:
        report = _read_json(root / "cases" / case_id / "audit/validation_report.json")
        geometry = report.get("geometry")
        if report.get("valid") is not True or not isinstance(geometry, Mapping):
            raise IrregularCampaignAuditError(f"validación inválida en {case_id}")
        irregularity = float(geometry.get("minimum_shape_irregularity", -1.0))
        angle = float(geometry.get("minimum_parallel_separation_degrees", -1.0))
        if irregularity < minimum_irregularity or angle < minimum_angle:
            raise IrregularCampaignAuditError(
                f"calidad irregular insuficiente en {case_id}: {irregularity}, {angle}°"
            )
        if (
            int(geometry.get("minimum_particle_face_count", -1)) < face_lower
            or int(geometry.get("maximum_particle_face_count", face_upper + 1)) > face_upper
        ):
            raise IrregularCampaignAuditError(f"conteo de caras fuera de rango en {case_id}")
        observed_irregularities.append(irregularity)
        observed_angles.append(angle)
        if exact_contacts:
            row = rows[case_id]
            if row.get("placement_backend") != "pybullet_sqp_exact" or any(
                float(row.get(field, "nan")) != 0.0
                for field in (
                    "contact_count",
                    "wall_contact_count",
                    "sum_delta_squared",
                    "maximum_penetration",
                )
            ):
                raise IrregularCampaignAuditError(
                    f"métricas terminales 3D no nulas en {case_id}"
                )
    return {
        "root": str(root),
        "successful_case_count": len(rows),
        "minimum_shape_irregularity": min(observed_irregularities),
        "minimum_parallel_separation_degrees": min(observed_angles),
        "summary_sha256": _sha256(root / "campaign_summary.csv"),
    }


def audit_pair(
    config_2d_path: Path,
    config_3d_path: Path,
    *,
    campaign_2d: Path | None = None,
    campaign_3d: Path | None = None,
) -> dict[str, Any]:
    config_2d = load_config(config_2d_path)
    config_3d = load_config(config_3d_path)
    if config_2d.dimension != 2 or config_3d.dimension != 3:
        raise IrregularCampaignAuditError("las configuraciones deben ser 2D y 3D")
    if _shared_contract(config_2d) != _shared_contract(config_3d):
        raise IrregularCampaignAuditError("los contratos compartidos 2D/3D difieren")
    cases_2d = tuple(expand_campaign(config_2d))
    cases_3d = tuple(expand_campaign(config_3d))
    identities_2d = tuple((case.case_id, case.seed) for case in cases_2d)
    identities_3d = tuple((case.case_id, case.seed) for case in cases_3d)
    if len(cases_2d) != 72 or identities_2d != identities_3d:
        raise IrregularCampaignAuditError("las expansiones emparejadas no coinciden")
    result: dict[str, Any] = {
        "audit": "irregular_2d_3d_campaign_pair",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "valid": True,
        "case_count_per_dimension": 72,
        "total_case_count": 144,
        "config_2d": {"path": str(config_2d_path), "sha256": _sha256(config_2d_path)},
        "config_3d": {"path": str(config_3d_path), "sha256": _sha256(config_3d_path)},
        "shared_shape_generation": config_2d.to_dict()["shape_generation"],
    }
    if (campaign_2d is None) != (campaign_3d is None):
        raise IrregularCampaignAuditError(
            "deben proporcionarse ambas raíces de campaña o ninguna"
        )
    if campaign_2d is not None and campaign_3d is not None:
        expected_ids = tuple(case.case_id for case in cases_2d)
        audit_2d = _audit_campaign(
            campaign_2d, expected_ids, config_2d, exact_contacts=False
        )
        audit_3d = _audit_campaign(
            campaign_3d, expected_ids, config_3d, exact_contacts=True
        )
        summary_2d = _summary(campaign_2d, expected_ids)
        summary_3d = _summary(campaign_3d, expected_ids)
        for case_id in expected_ids:
            if summary_2d[case_id]["requested_aggregate_fraction"] != summary_3d[case_id][
                "requested_aggregate_fraction"
            ]:
                raise IrregularCampaignAuditError(
                    f"objetivo de agregado 2D/3D difiere en {case_id}"
                )
        result["campaign_2d"] = audit_2d
        result["campaign_3d"] = audit_3d
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-2d", type=Path, default=DEFAULT_CONFIG_2D)
    parser.add_argument("--config-3d", type=Path, default=DEFAULT_CONFIG_3D)
    parser.add_argument("--campaign-2d", type=Path)
    parser.add_argument("--campaign-3d", type=Path)
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = audit_pair(
            args.config_2d,
            args.config_3d,
            campaign_2d=args.campaign_2d,
            campaign_3d=args.campaign_3d,
        )
    except (IrregularCampaignAuditError, ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"AUDIT FAILED: {exc}", file=sys.stderr)
        return 1
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
