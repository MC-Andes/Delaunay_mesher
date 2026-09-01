"""Identidad inmutable de la nueva campaña irregular emparejada."""

from __future__ import annotations

from pathlib import PurePosixPath


PRODUCTION_CONFIG_RELATIVE = PurePosixPath(
    "examples/external_campaign_irregular_3d_w100_pybullet_sqp_exact.json"
)
PRODUCTION_CONFIG_SHA256 = (
    "1d9f7da634aab56f5aad0cb83e54b76be43b2fb702705181b6adefd5688c0a33"
)
OFFICIAL_CAMPAIGN_RELATIVE = PurePosixPath(
    "output/external_campaign_3d_w100_randomized_v3_irregular"
)
CANARY_ROOT_RELATIVE = PurePosixPath(
    "output/packing_research/irregular/gate_a/authorization_canaries"
)
GEOMETRY_GATE_REPORT_RELATIVE = PurePosixPath(
    "output/packing_research/irregular/gate_geometry/geometry_gate_report.json"
)
GEOMETRY_GATE_MONTAGE_RELATIVE = PurePosixPath(
    "output/packing_research/irregular/gate_geometry/geometry_gate_montage.png"
)
GATE_E_ROOT_RELATIVE = PurePosixPath(
    "output/packing_research/irregular/gate_e"
)
AUTHORIZATION_RELATIVE = GATE_E_ROOT_RELATIVE / "gate_e_authorization.json"
LAUNCHER_RELATIVE = PurePosixPath(
    "scripts/run_irregular_campaign_3d_server.sh"
)
EXPECTED_GATE_A_RUNS = (
    "CA1_A2_G1_R01_run01",
    "CA2_A2_G2_R01_run01",
    "CA3_A2_G3_R02_run01",
    "CA4_A1_G1_R02_run01",
    "CA4_A1_G4_R02_run01",
    "CA4_A2_G1_R01_run01",
    "CA4_A2_G4_R01_run01",
    "CA4_A3_G2_R02_run01",
    "CA4_A3_G4_R03_run01",
)


__all__ = [
    "AUTHORIZATION_RELATIVE",
    "CANARY_ROOT_RELATIVE",
    "EXPECTED_GATE_A_RUNS",
    "GEOMETRY_GATE_MONTAGE_RELATIVE",
    "GEOMETRY_GATE_REPORT_RELATIVE",
    "GATE_E_ROOT_RELATIVE",
    "LAUNCHER_RELATIVE",
    "OFFICIAL_CAMPAIGN_RELATIVE",
    "PRODUCTION_CONFIG_RELATIVE",
    "PRODUCTION_CONFIG_SHA256",
]
