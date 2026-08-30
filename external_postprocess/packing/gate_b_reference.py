"""Ejecutor aislado de los seis casos de la puerta B de validación.

Este módulo solo acepta los seis casos declarados por la puerta B. Escribe en
un directorio de investigación explícito y no contiene ninguna ruta hacia
``generate-campaign`` ni ``--resume``.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
from time import perf_counter
from typing import Any, Mapping, Sequence

from ..campaign_protection import assert_outside_official_campaign
from .diagnostics import json_safe
from .optimization_finish import SqpFinishSettings
from .pybullet_reference import PyBulletReferenceSettings, run_reference
from .sqp_reference import run_sqp_case_reference


GATE_B_CASES = (
    "CA2_A2_G1_R01",
    "CA2_A2_G4_R01",
    "CA3_A2_G1_R01",
    "CA3_A2_G4_R01",
    "CA4_A2_G1_R01",
    "CA4_A2_G4_R01",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
        json.dump(json_safe(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
    temporary.replace(path)


def run_gate_b_case(
    config_path: str | Path,
    options_path: str | Path,
    case_id: str,
    output_directory: str | Path,
    *,
    pybullet_python: str | Path,
    qp_python: str | Path,
    pybullet_settings: PyBulletReferenceSettings | None = None,
    sqp_settings: SqpFinishSettings | None = None,
) -> dict[str, Any]:
    """Ejecuta PyBullet, SQP, acabado exacto y validación total para un caso de puerta B."""

    return _run_isolated_case(
        config_path,
        options_path,
        case_id,
        output_directory,
        pybullet_python=pybullet_python,
        qp_python=qp_python,
        allowed_cases=GATE_B_CASES,
        gate="B",
        runner_name="Gate-B",
        pybullet_settings=pybullet_settings,
        sqp_settings=sqp_settings,
    )


def _run_isolated_case(
    config_path: str | Path,
    options_path: str | Path,
    case_id: str,
    output_directory: str | Path,
    *,
    pybullet_python: str | Path,
    qp_python: str | Path,
    allowed_cases: Sequence[str],
    gate: str,
    runner_name: str,
    pybullet_settings: PyBulletReferenceSettings | None = None,
    sqp_settings: SqpFinishSettings | None = None,
) -> dict[str, Any]:
    """Núcleo común para ejecutores aislados con lista blanca explícita.

    Este auxiliar privado exige deliberadamente que el llamador proporcione
    una lista cerrada de casos. El punto de entrada público de la puerta B
    conserva su contrato original de seis casos; no se incorpora ninguna
    función de campaña ni de reanudación.
    """

    requested_case = str(case_id)
    whitelist = tuple(str(value) for value in allowed_cases)
    if requested_case not in whitelist:
        allowed = ", ".join(whitelist)
        raise ValueError(f"{runner_name} runner only accepts: {allowed}")
    output = assert_outside_official_campaign(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    bullet_options = pybullet_settings or PyBulletReferenceSettings()
    polish_options = sqp_settings or SqpFinishSettings(
        max_iterations=60, handoff_contact_count=16
    )
    bullet = run_reference(
        config_path,
        options_path,
        output / "pybullet",
        bullet_options,
        worker_python=pybullet_python,
        case_id=requested_case,
    )
    polish = run_sqp_case_reference(
        config_path,
        requested_case,
        output / "pybullet" / "final_poses.npz",
        output / "sqp_exact",
        worker_python=qp_python,
        settings=polish_options,
    )
    report = {
        "format_version": 1,
        "timestamp": _utc_now(),
        "gate": str(gate),
        "case_id": requested_case,
        "reference_only": True,
        "campaign_execution_allowed": False,
        "success": bool(polish["success"]),
        "pybullet": bullet,
        "sqp_exact": polish,
        "settings": {
            "pybullet": asdict(bullet_options),
            "sqp": asdict(polish_options),
        },
        "total_seconds": perf_counter() - started,
    }
    _atomic_json(output / "gate_report.json", report)
    return report


def _parser() -> argparse.ArgumentParser:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Run one isolated Gate-B case")
    parser.add_argument("--case", required=True, choices=GATE_B_CASES, dest="case_id")
    parser.add_argument(
        "--config",
        default=str(repository / "examples" / "external_campaign_3d_w100.json"),
    )
    parser.add_argument(
        "--options",
        default=str(repository / "examples" / "blue_noise_fire_research.json"),
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--pybullet-python",
        default="/home/useche/.venvs/delaunay-pybullet/bin/python",
    )
    parser.add_argument(
        "--qp-python", default="/home/useche/.venvs/delaunay-sqp/bin/python"
    )
    parser.add_argument("--max-pybullet-steps", type=int, default=7_200)
    parser.add_argument("--max-sqp-iterations", type=int, default=60)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    report = run_gate_b_case(
        arguments.config,
        arguments.options,
        arguments.case_id,
        arguments.output,
        pybullet_python=arguments.pybullet_python,
        qp_python=arguments.qp_python,
        pybullet_settings=PyBulletReferenceSettings(
            max_steps=arguments.max_pybullet_steps
        ),
        sqp_settings=SqpFinishSettings(
            max_iterations=arguments.max_sqp_iterations,
            handoff_contact_count=16,
        ),
    )
    print(json.dumps(json_safe(report), indent=2, sort_keys=True))
    return 0 if report["success"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = ["GATE_B_CASES", "run_gate_b_case"]
