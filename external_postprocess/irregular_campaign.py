"""Identidad inmutable de la nueva campaña irregular emparejada."""

from __future__ import annotations

from pathlib import PurePosixPath


PRODUCTION_CONFIG_RELATIVE = PurePosixPath(
    "examples/external_campaign_irregular_3d_w100_pybullet_sqp_exact.json"
)
PRODUCTION_CONFIG_SHA256 = (
    "3ba39c4bf12c4061bd614d98f91b31257a2dfb8f2ae14f54492837d831322118"
)
OFFICIAL_CAMPAIGN_RELATIVE = PurePosixPath(
    "output/external_campaign_irregular_3d_w100"
)
CANARY_ROOT_RELATIVE = PurePosixPath(
    "output/packing_research/irregular/gate_a/cli_canaries"
)


__all__ = [
    "CANARY_ROOT_RELATIVE",
    "OFFICIAL_CAMPAIGN_RELATIVE",
    "PRODUCTION_CONFIG_RELATIVE",
    "PRODUCTION_CONFIG_SHA256",
]
