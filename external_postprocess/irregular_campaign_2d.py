"""Identidad sellable de la campaña irregular bidimensional de 72 casos."""

from __future__ import annotations

from pathlib import PurePosixPath


CAMPAIGN_DIMENSION = 2
EXPECTED_CASE_COUNT = 72
PAIRED_TOTAL_CASE_COUNT = 144
REPORT_CASE_NAMESPACE = "2d"
PRODUCTION_CONFIG_RELATIVE = PurePosixPath(
    "examples/external_campaign_irregular_2d.json"
)
PRODUCTION_CONFIG_SHA256 = (
    "78e2101695776b11761493dd5513b9cdada89ec6e22795c372bf8590672f0015"
)
OFFICIAL_CAMPAIGN_RELATIVE = PurePosixPath(
    "output/external_campaign_2d_randomized_v3_irregular"
)
GATE_ROOT_RELATIVE = PurePosixPath("output/packing_research/irregular_2d")
CANARY_ROOT_RELATIVE = GATE_ROOT_RELATIVE / "gate_a/authorization_canaries"
GEOMETRY_GATE_REPORT_RELATIVE = (
    GATE_ROOT_RELATIVE / "gate_geometry/geometry_gate_report.json"
)
GEOMETRY_GATE_MONTAGE_RELATIVE = (
    GATE_ROOT_RELATIVE / "gate_geometry/geometry_gate_montage.png"
)
AUTHORIZATION_RELATIVE = GATE_ROOT_RELATIVE / "gate_e/gate_e_authorization.json"
LAUNCHER_RELATIVE = PurePosixPath("scripts/run_irregular_campaign_2d_server.sh")
PROGRESSIVE_LAUNCHER_RELATIVE = PurePosixPath(
    "scripts/run_irregular_progressive_gates_2d.sh"
)
GEOMETRY_GATE_RUNNER_RELATIVE = PurePosixPath(
    "scripts/run_irregular_geometry_gate_2d.py"
)
EXPECTED_GATE_A_RUNS = (
    "CA1_A2_G1_R01_run01",
    "CA2_A2_G2_R01_run01",
    "CA3_A2_G3_R02_run01",
    "CA4_A1_G1_R02_run01",
    "CA4_A2_G4_R01_run01",
    "CA4_A3_G4_R03_run01",
)


def namespaced_case_id(case_id: str) -> str:
    """Devuelve la clave global sin alterar el ``case_id`` interno del caso."""

    if not isinstance(case_id, str) or not case_id:
        raise ValueError("case_id must be a non-empty string")
    return f"{REPORT_CASE_NAMESPACE}:{case_id}"


__all__ = [
    "CAMPAIGN_DIMENSION",
    "AUTHORIZATION_RELATIVE",
    "CANARY_ROOT_RELATIVE",
    "EXPECTED_CASE_COUNT",
    "EXPECTED_GATE_A_RUNS",
    "GATE_ROOT_RELATIVE",
    "GEOMETRY_GATE_MONTAGE_RELATIVE",
    "GEOMETRY_GATE_REPORT_RELATIVE",
    "GEOMETRY_GATE_RUNNER_RELATIVE",
    "LAUNCHER_RELATIVE",
    "OFFICIAL_CAMPAIGN_RELATIVE",
    "PAIRED_TOTAL_CASE_COUNT",
    "PRODUCTION_CONFIG_RELATIVE",
    "PRODUCTION_CONFIG_SHA256",
    "PROGRESSIVE_LAUNCHER_RELATIVE",
    "REPORT_CASE_NAMESPACE",
    "namespaced_case_id",
]
