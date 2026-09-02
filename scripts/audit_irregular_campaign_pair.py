#!/usr/bin/env python3
"""Audita la paridad y, opcionalmente, las dos campañas irregulares completas."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from external_postprocess.campaign import expand_campaign  # noqa: E402
from external_postprocess.cli import (  # noqa: E402
    _validate_pybullet_sqp_exact_report,
)
from external_postprocess.config import load_config  # noqa: E402
from external_postprocess.irregular_campaign import (  # noqa: E402
    AUTHORIZATION_RELATIVE as AUTHORIZATION_3D_RELATIVE,
    OFFICIAL_CAMPAIGN_RELATIVE as OFFICIAL_CAMPAIGN_3D_RELATIVE,
    PRODUCTION_CONFIG_RELATIVE as PRODUCTION_CONFIG_3D_RELATIVE,
    PRODUCTION_CONFIG_SHA256 as PRODUCTION_CONFIG_3D_SHA256,
)
from external_postprocess.irregular_campaign_2d import (  # noqa: E402
    AUTHORIZATION_RELATIVE as AUTHORIZATION_2D_RELATIVE,
    OFFICIAL_CAMPAIGN_RELATIVE as OFFICIAL_CAMPAIGN_2D_RELATIVE,
    PRODUCTION_CONFIG_RELATIVE as PRODUCTION_CONFIG_2D_RELATIVE,
    PRODUCTION_CONFIG_SHA256 as PRODUCTION_CONFIG_2D_SHA256,
)
from external_postprocess.irregular_gate_2d_authorization import (  # noqa: E402
    BACKEND as BACKEND_2D,
    IrregularGate2DAuthorizationError,
    validate_irregular_gate_2d_authorization,
    verify_irregular_authorized_campaign_results_2d,
)
from external_postprocess.irregular_gate_e_authorization import (  # noqa: E402
    BACKEND as BACKEND_3D,
    IrregularGateEAuthorizationError,
    _verify_completion_files,
    validate_irregular_gate_e_authorization,
    verify_irregular_authorized_campaign_results,
)
from external_postprocess.packing.scale_relaxation import (  # noqa: E402
    RELAXED_UNIFORM_SCALE,
)


DEFAULT_CONFIG_2D = REPOSITORY / "examples/external_campaign_irregular_2d.json"
DEFAULT_CONFIG_3D = (
    REPOSITORY
    / "examples/external_campaign_irregular_3d_w100_pybullet_sqp_exact.json"
)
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
    def strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise IrregularCampaignAuditError(f"clave JSON duplicada en {path}: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> None:
        raise IrregularCampaignAuditError(f"número JSON no finito en {path}: {value}")

    value = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=strict_object,
        parse_constant=reject_constant,
    )
    if not isinstance(value, Mapping):
        raise IrregularCampaignAuditError(f"JSON raíz no es objeto: {path}")
    return value


def _finite(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise IrregularCampaignAuditError(f"{label} no es numérico")
    try:
        result = float(value)
    except ValueError as exc:
        raise IrregularCampaignAuditError(f"{label} no es numérico") from exc
    if not math.isfinite(result):
        raise IrregularCampaignAuditError(f"{label} no es finito")
    return result


def _verify_completion(case_root: Path, row: Mapping[str, str]) -> None:
    completion = _read_json(case_root / "audit/completion_record.json")
    if completion.get("row") != row:
        raise IrregularCampaignAuditError(
            f"registro de terminación difiere del resumen en {case_root.name}"
        )
    try:
        _verify_completion_files(case_root, completion)
    except IrregularGateEAuthorizationError as exc:
        raise IrregularCampaignAuditError(
            f"árbol de terminación inválido en {case_root.name}: {exc}"
        ) from exc


def _validate_manifest(
    root: Path,
    config: Any,
    expected_ids: Sequence[str],
    *,
    authorization_sha256: str,
    authorization_provenance: str,
) -> str:
    path = root / "campaign_manifest.json"
    manifest = _read_json(path)
    if (
        manifest.get("selected_case_count") != 72
        or manifest.get("successful_case_count") != 72
        or manifest.get("failed_case_count") != 0
        or manifest.get("selected_case_ids") != list(expected_ids)
        or manifest.get("resolved_config")
        != _json_normalized(config.to_dict())
    ):
        raise IrregularCampaignAuditError(f"manifiesto incompleto o divergente: {root}")
    gate = manifest.get("gate_e_execution")
    if (
        not isinstance(gate, Mapping)
        or gate.get("mode") != "authorized_campaign"
        or gate.get("campaign_execution_allowed") is not True
        or gate.get("authorization_file_sha256") != authorization_sha256
        or gate.get("protected_case_ids") != []
        or gate.get("provenance") != authorization_provenance
    ):
        raise IrregularCampaignAuditError(
            f"{root} no demuestra la autorización irregular exacta"
        )
    return _sha256(path)


def _shared_contract(config: Any) -> dict[str, Any]:
    resolved = config.to_dict()
    contract = {key: resolved[key] for key in SHARED_KEYS}
    shape_generation = dict(contract["shape_generation"])
    shape_generation.pop("polyhedron_strategy", None)
    contract["shape_generation"] = shape_generation
    return contract


def _json_normalized(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True))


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
    expected_backend: str,
    authorization_sha256: str,
    authorization_provenance: str,
) -> dict[str, Any]:
    rows = _summary(root, expected_ids)
    minimum_irregularity = float(config.shape_generation["minimum_irregularity"])
    minimum_angle = float(config.shape_generation["minimum_parallel_angle_degrees"])
    minimum_radial = float(
        config.shape_generation["minimum_radial_separation_ratio"]
    )
    face_lower, face_upper = config.shape_generation["face_count_range"]
    observed_irregularities: list[float] = []
    observed_angles: list[float] = []
    observed_radial: list[float] = []
    observed_unique_fractions: list[float] = []
    observed_maximum_multiplicities: list[int] = []
    cases = {case.case_id: case for case in expand_campaign(config)}
    for case_id in expected_ids:
        row = rows[case_id]
        case = cases[case_id]
        requested = _finite(
            row.get("requested_aggregate_fraction"),
            label=f"fracción solicitada {case_id}",
        )
        realized = _finite(
            row.get("realized_aggregate_fraction"),
            label=f"fracción realizada {case_id}",
        )
        expected_fraction = float(
            config.coarse_aggregate[case.coarse_aggregate_code]
        )
        if requested != expected_fraction or abs(realized - requested) > config.sampling_tolerance:
            raise IrregularCampaignAuditError(
                f"fracción solicitada/realizada inválida en {case_id}: "
                f"{requested}, {realized}"
            )
        case_root = root / "cases" / case_id
        _verify_completion(case_root, row)
        resolved = _read_json(case_root / "audit/resolved_config.json")
        for key, expected in _json_normalized(config.to_dict()).items():
            if resolved.get(key) != expected:
                raise IrregularCampaignAuditError(
                    f"configuración resuelta divergente en {case_id}: {key}"
                )
        resolved_case = resolved.get("case")
        if not isinstance(resolved_case, Mapping) or resolved_case.get("seed") != case.seed:
            raise IrregularCampaignAuditError(
                f"identidad/semilla resuelta divergente en {case_id}"
            )
        report = _read_json(root / "cases" / case_id / "audit/validation_report.json")
        geometry = report.get("geometry")
        if report.get("valid") is not True or not isinstance(geometry, Mapping):
            raise IrregularCampaignAuditError(f"validación inválida en {case_id}")
        irregularity = _finite(
            geometry.get("minimum_shape_irregularity"),
            label=f"irregularidad {case_id}",
        )
        angle = _finite(
            geometry.get("minimum_parallel_separation_degrees"),
            label=f"separación angular {case_id}",
        )
        radial = _finite(
            geometry.get("minimum_radial_separation_ratio"),
            label=f"separación radial {case_id}",
        )
        if (
            irregularity < minimum_irregularity
            or angle < minimum_angle
            or radial < minimum_radial
        ):
            raise IrregularCampaignAuditError(
                f"calidad irregular insuficiente en {case_id}: "
                f"{irregularity}, {angle}°, {radial}"
            )
        if (
            int(geometry.get("minimum_particle_face_count", -1)) < face_lower
            or int(geometry.get("maximum_particle_face_count", face_upper + 1)) > face_upper
        ):
            raise IrregularCampaignAuditError(f"conteo de caras fuera de rango en {case_id}")
        diversity = geometry.get("shape_diversity")
        if not isinstance(diversity, Mapping) or diversity.get("valid") is not True:
            raise IrregularCampaignAuditError(
                f"validación de diversidad ausente o fallida en {case_id}"
            )
        unique_fraction = _finite(
            diversity.get("unique_fingerprint_fraction"),
            label=f"fracción de huellas únicas {case_id}",
        )
        maximum_multiplicity = diversity.get("maximum_fingerprint_multiplicity")
        distinct_face_counts = diversity.get("distinct_face_counts")
        distinct_irregularity_count = diversity.get("distinct_irregularity_count")
        if (
            unique_fraction < 0.99
            or isinstance(maximum_multiplicity, bool)
            or not isinstance(maximum_multiplicity, int)
            or maximum_multiplicity > 2
            or not isinstance(distinct_face_counts, list)
            or len(distinct_face_counts) < 2
            or isinstance(distinct_irregularity_count, bool)
            or not isinstance(distinct_irregularity_count, int)
            or distinct_irregularity_count < 2
        ):
            raise IrregularCampaignAuditError(
                f"diversidad geométrica insuficiente en {case_id}"
            )
        observed_irregularities.append(irregularity)
        observed_angles.append(angle)
        observed_radial.append(radial)
        observed_unique_fractions.append(unique_fraction)
        observed_maximum_multiplicities.append(maximum_multiplicity)
        placement = _read_json(case_root / "audit/placement_report.json")
        if expected_backend == BACKEND_3D:
            try:
                _validate_pybullet_sqp_exact_report(placement)
            except ValueError as exc:
                raise IrregularCampaignAuditError(
                    f"evidencia terminal 3D inválida en {case_id}: {exc}"
                ) from exc
            scale = _finite(
                row.get("final_uniform_scale"), label=f"escala final {case_id}"
            )
            if scale not in (1.0, RELAXED_UNIFORM_SCALE) or placement.get(
                "final_uniform_scale"
            ) != scale:
                raise IrregularCampaignAuditError(
                    f"escala terminal 3D inválida en {case_id}"
                )
        if (
            row.get("placement_backend") != expected_backend
            or placement.get("backend") != expected_backend
            or any(
                _finite(row.get(field), label=f"{field} {case_id}") != 0.0
                or _finite(
                    placement.get(field),
                    label=f"placement.{field} {case_id}",
                )
                != 0.0
                for field in (
                    "contact_count",
                    "wall_contact_count",
                    "sum_delta_squared",
                    "maximum_penetration",
                )
            )
        ):
            raise IrregularCampaignAuditError(
                f"backend o métricas terminales no válidos en {case_id}"
            )
    manifest_sha256 = _validate_manifest(
        root,
        config,
        expected_ids,
        authorization_sha256=authorization_sha256,
        authorization_provenance=authorization_provenance,
    )
    return {
        "root": str(root),
        "successful_case_count": len(rows),
        "minimum_shape_irregularity": min(observed_irregularities),
        "minimum_parallel_separation_degrees": min(observed_angles),
        "minimum_radial_separation_ratio": min(observed_radial),
        "minimum_unique_shape_fingerprint_fraction": min(observed_unique_fractions),
        "maximum_shape_fingerprint_multiplicity": max(
            observed_maximum_multiplicities
        ),
        "summary_sha256": _sha256(root / "campaign_summary.csv"),
        "manifest_sha256": manifest_sha256,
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
        if _sha256(config_2d_path) != PRODUCTION_CONFIG_2D_SHA256:
            raise IrregularCampaignAuditError(
                "la campaña 2D completa requiere la configuración exacta sellada"
            )
        if _sha256(config_3d_path) != PRODUCTION_CONFIG_3D_SHA256:
            raise IrregularCampaignAuditError(
                "la campaña 3D completa requiere la configuración exacta sellada"
            )
        repository_2d = config_2d_path.resolve().parents[1]
        repository_3d = config_3d_path.resolve().parents[1]
        if repository_2d != repository_3d:
            raise IrregularCampaignAuditError(
                "las configuraciones productivas no pertenecen al mismo repositorio"
            )
        try:
            authorization_2d = validate_irregular_gate_2d_authorization(
                authorization_path=AUTHORIZATION_2D_RELATIVE.as_posix(),
                repository_root=repository_2d,
                production_config=PRODUCTION_CONFIG_2D_RELATIVE.as_posix(),
                campaign_outdir=OFFICIAL_CAMPAIGN_2D_RELATIVE.as_posix(),
                backend=BACKEND_2D,
            )
            authorization_3d = validate_irregular_gate_e_authorization(
                authorization_path=AUTHORIZATION_3D_RELATIVE.as_posix(),
                repository_root=repository_3d,
                production_config=PRODUCTION_CONFIG_3D_RELATIVE.as_posix(),
                campaign_outdir=OFFICIAL_CAMPAIGN_3D_RELATIVE.as_posix(),
                backend=BACKEND_3D,
            )
        except (IrregularGate2DAuthorizationError, IrregularGateEAuthorizationError) as exc:
            raise IrregularCampaignAuditError(
                f"la autorización productiva emparejada no es válida: {exc}"
            ) from exc
        authorization_2d["mode"] = "authorized_campaign"
        authorization_3d["mode"] = "authorized_campaign"
        expected_ids = tuple(case.case_id for case in cases_2d)
        audit_2d = _audit_campaign(
            campaign_2d,
            expected_ids,
            config_2d,
            expected_backend=BACKEND_2D,
            authorization_sha256=authorization_2d["authorization_file_sha256"],
            authorization_provenance="irregular_2d_gate_authorized_production",
        )
        audit_3d = _audit_campaign(
            campaign_3d,
            expected_ids,
            config_3d,
            expected_backend=BACKEND_3D,
            authorization_sha256=authorization_3d["authorization_file_sha256"],
            authorization_provenance="irregular_gate_a_authorized_production",
        )
        verify_irregular_authorized_campaign_results_2d(
            authorization=authorization_2d,
            repository_root=repository_2d,
            campaign_outdir=campaign_2d,
        )
        verify_irregular_authorized_campaign_results(
            authorization=authorization_3d,
            repository_root=repository_3d,
            campaign_outdir=campaign_3d,
        )
        summary_2d = _summary(campaign_2d, expected_ids)
        summary_3d = _summary(campaign_3d, expected_ids)
        for case_id in expected_ids:
            requested_2d = _finite(
                summary_2d[case_id]["requested_aggregate_fraction"],
                label=f"objetivo 2D {case_id}",
            )
            requested_3d = _finite(
                summary_3d[case_id]["requested_aggregate_fraction"],
                label=f"objetivo 3D {case_id}",
            )
            if requested_2d != requested_3d:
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
