"""Identidad inmutable de la nueva campaña irregular emparejada."""

from __future__ import annotations

from pathlib import PurePosixPath


PRODUCTION_CONFIG_RELATIVE = PurePosixPath(
    "examples/external_campaign_irregular_3d_w100_pybullet_sqp_exact.json"
)
PRODUCTION_CONFIG_SHA256 = (
    "15352354c70f7faff7b54a968209bdd2669a325f1c399789f7a54a335c2e9519"
)
OFFICIAL_CAMPAIGN_RELATIVE = PurePosixPath(
    "output/external_campaign_irregular_3d_w100"
)
CANARY_ROOT_RELATIVE = PurePosixPath(
    "output/packing_research/irregular/gate_a/authorization_canaries"
)
GATE_E_ROOT_RELATIVE = PurePosixPath(
    "output/packing_research/irregular/gate_e"
)
AUTHORIZATION_RELATIVE = GATE_E_ROOT_RELATIVE / "gate_e_authorization.json"
LAUNCHER_RELATIVE = PurePosixPath(
    "scripts/run_irregular_campaign_3d_server.sh"
)
EXPECTED_GATE_A_RUNS = (
    "CA2_A2_G1_R01_run01",
    "CA4_A3_G4_R03_run01",
)


__all__ = [
    "AUTHORIZATION_RELATIVE",
    "CANARY_ROOT_RELATIVE",
    "EXPECTED_GATE_A_RUNS",
    "GATE_E_ROOT_RELATIVE",
    "LAUNCHER_RELATIVE",
    "OFFICIAL_CAMPAIGN_RELATIVE",
    "PRODUCTION_CONFIG_RELATIVE",
    "PRODUCTION_CONFIG_SHA256",
]
