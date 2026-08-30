"""Package-independent output guard for isolated solver workers.

The PyBullet and Chrono workers intentionally run in dependency-specific
interpreters and must not import :mod:`external_postprocess` just to protect an
output path.  Importing the package would also import controller-only config
types.  This small module can therefore be imported either as a package module
in tests or directly from the worker script directory in an isolated process.
"""

from __future__ import annotations

from pathlib import Path


if __package__:
    # Package imports use the public exception type expected by callers/tests.
    from external_postprocess.campaign_protection import CampaignProtectionError
else:  # pragma: no cover - exercised by the isolated worker interpreters
    class CampaignProtectionError(ValueError):
        """Standalone equivalent used without importing the controller package."""


OFFICIAL_CAMPAIGN_RELATIVE = Path("output/external_campaign_3d_w100")


def assert_outside_official_campaign(output_path: str | Path) -> Path:
    """Resolve a worker output only when it is outside the official campaign."""

    repository = Path(__file__).resolve().parents[2]
    official = (repository / OFFICIAL_CAMPAIGN_RELATIVE).resolve(strict=False)
    candidate = Path(output_path).expanduser().resolve(strict=False)
    if candidate == official or official in candidate.parents:
        raise CampaignProtectionError(
            f"research output is forbidden in the official campaign tree: {candidate}"
        )
    return candidate


__all__ = ["CampaignProtectionError", "assert_outside_official_campaign"]
