#!/usr/bin/env python3
"""Caracteriza campañas 2D/3D, exige el par 144 o compara v2-v3 3D."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from external_postprocess.campaign_characterization import (  # noqa: E402
    CampaignCharacterizationError,
    characterize_campaign,
    characterize_campaign_pair,
    compare_campaigns,
    write_atomic_json,
)
from external_postprocess.irregular_campaign import (  # noqa: E402
    OFFICIAL_CAMPAIGN_RELATIVE as OFFICIAL_CAMPAIGN_3D,
)
from external_postprocess.irregular_campaign_2d import (  # noqa: E402
    OFFICIAL_CAMPAIGN_RELATIVE as OFFICIAL_CAMPAIGN_2D,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Caracteriza los 72 casos exactos de una campaña 2D/3D, exige "
            "la matriz 144 emparejada o compara una referencia 3D v2-v3."
        )
    )
    commands = parser.add_subparsers(dest="mode", required=True)

    characterize = commands.add_parser(
        "characterize", help="producir métricas por caso y agregadas"
    )
    characterize.add_argument("--campaign", type=Path, required=True)
    characterize.add_argument("--output", type=Path, required=True)

    compare = commands.add_parser(
        "compare", help="comparar v2-v3 y cerrar ante regresiones"
    )
    compare.add_argument("--baseline", type=Path, required=True)
    compare.add_argument("--candidate", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument(
        "--maximum-relative-volume-drift",
        type=float,
        default=0.005,
        help="deriva relativa máxima de volumen/fracción (por defecto 0.005)",
    )
    compare.add_argument(
        "--maximum-spatial-threshold-regression",
        type=float,
        default=0.05,
        help=(
            "aumento máximo de utilización media/peor de cada umbral espacial "
            "respecto de v2 (por defecto 0.05)"
        ),
    )

    pair = commands.add_parser(
        "pair", help="caracterizar y exigir la matriz completa de 72 casos 2D + 72 casos 3D"
    )
    pair.add_argument(
        "--campaign-2d",
        type=Path,
        default=ROOT / OFFICIAL_CAMPAIGN_2D,
        help=f"raíz 2D (por defecto {OFFICIAL_CAMPAIGN_2D})",
    )
    pair.add_argument(
        "--campaign-3d",
        type=Path,
        default=ROOT / OFFICIAL_CAMPAIGN_3D,
        help=f"raíz 3D (por defecto {OFFICIAL_CAMPAIGN_3D})",
    )
    pair.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        if arguments.mode == "characterize":
            report = characterize_campaign(arguments.campaign)
        elif arguments.mode == "compare":
            report = compare_campaigns(
                arguments.baseline,
                arguments.candidate,
                maximum_relative_volume_drift=(
                    arguments.maximum_relative_volume_drift
                ),
                maximum_spatial_threshold_regression=(
                    arguments.maximum_spatial_threshold_regression
                ),
            )
        else:
            report = characterize_campaign_pair(
                arguments.campaign_2d, arguments.campaign_3d
            )
        write_atomic_json(arguments.output, report)
    except (CampaignCharacterizationError, OSError, ValueError) as exc:
        print(f"characterization failed: {exc}", file=sys.stderr)
        return 2
    if report.get("valid") is not True:
        print(
            f"characterization comparison rejected; inspect {arguments.output}",
            file=sys.stderr,
        )
        return 1
    print(arguments.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
