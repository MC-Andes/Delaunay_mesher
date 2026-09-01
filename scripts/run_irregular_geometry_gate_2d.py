#!/usr/bin/env python3
"""Ejecuta la puerta geométrica progresiva de polígonos irregulares 2D."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from external_postprocess.irregular_geometry_gate_2d import (  # noqa: E402
    GEOMETRY_GATE_2D_COUNT,
    GEOMETRY_GATE_2D_MONTAGE_COUNT,
    GEOMETRY_GATE_2D_SEED,
    IrregularGeometryGate2DError,
    IrregularGeometryGate2DSettings,
    run_irregular_geometry_gate_2d,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the sealed 2-D irregular geometry gate")
    parser.add_argument("--count", type=int, default=GEOMETRY_GATE_2D_COUNT)
    parser.add_argument("--seed", type=int, default=GEOMETRY_GATE_2D_SEED)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--montage", type=Path, required=True)
    parser.add_argument("--montage-count", type=int, default=GEOMETRY_GATE_2D_MONTAGE_COUNT)
    args = parser.parse_args(argv)
    try:
        result = run_irregular_geometry_gate_2d(
            settings=IrregularGeometryGate2DSettings(
                count=args.count,
                seed=args.seed,
                montage_count=args.montage_count,
            ),
            report_path=args.report,
            montage_path=args.montage,
        )
    except (IrregularGeometryGate2DError, ValueError) as exc:
        print(f"irregular-geometry-gate-2d: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "valid": True,
                "particle_count": result.report["audit"]["particle_count"],
                "report": str(result.report_path),
                "montage": str(result.montage_path),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
