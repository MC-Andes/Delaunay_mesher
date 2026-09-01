#!/usr/bin/env python3
"""Ejecuta la puerta progresiva de poliedros irregulares."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from external_postprocess.irregular_geometry_gate import (  # noqa: E402
    IrregularGeometryGateError,
    IrregularGeometryGateSettings,
    run_irregular_geometry_gate,
)


DEFAULT_REPORT = (
    REPOSITORY
    / "output/packing_research/irregular/gate_geometry/geometry_gate_report.json"
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate and independently audit the progressive irregular-polyhedron "
            "geometry gate"
        )
    )
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260831)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--montage",
        type=Path,
        help="optional PNG path; no image is produced when omitted",
    )
    parser.add_argument("--montage-count", type=int, default=50)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        result = run_irregular_geometry_gate(
            settings=IrregularGeometryGateSettings(
                count=args.count,
                seed=args.seed,
                montage_count=args.montage_count,
            ),
            report_path=args.report,
            montage_path=args.montage,
        )
    except (IrregularGeometryGateError, ValueError) as exc:
        print(f"irregular-geometry-gate: {exc}", file=sys.stderr)
        return 1
    summary = {
        "valid": True,
        "particle_count": result.report["audit"]["particle_count"],
        "unique_fingerprint_fraction": result.report["audit"]["diversity"][
            "unique_fingerprint_fraction"
        ],
        "report": str(result.report_path),
        "montage": str(result.montage_path) if result.montage_path is not None else None,
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
