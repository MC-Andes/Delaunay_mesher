"""Proceso OSQP aislado y mínimo para :mod:`optimization_finish`.

El proceso solo recibe arreglos numéricos y configuración del solucionador. No
puede importar ni iniciar el ejecutor de campañas.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import sys
from typing import Sequence

import numpy as np

# Ejecutar este archivo por ruta absoluta establece ``sys.path[0]`` en el
# directorio de empaquetamiento, no en la raíz. Se añade explícitamente la raíz
# resuelta para que el intérprete aislado importe esta copia sin instalarla.
_REPOSITORY = Path(__file__).resolve().parents[2]
if str(_REPOSITORY) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY))

from external_postprocess.packing.optimization_finish import (
    SqpFinishSettings,
    load_contact_qp,
    solve_contact_qp_osqp,
)
if __package__:
    from .worker_path_guard import assert_outside_official_campaign
else:  # pragma: no cover - el intérprete aislado ejecuta este archivo
    from worker_path_guard import assert_outside_official_campaign


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Isolated rigid-contact QP worker")
    parser.add_argument("--problem", required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--settings", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    result = assert_outside_official_campaign(arguments.result)
    destination = assert_outside_official_campaign(arguments.report)
    decoded = json.loads(Path(arguments.settings).read_text(encoding="utf-8"))
    settings = SqpFinishSettings(**decoded)
    problem = load_contact_qp(arguments.problem)
    solution = solve_contact_qp_osqp(problem, settings=settings)
    result.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(result, vector=solution.vector)
    report = {
        **dict(solution.report),
        "success": solution.success,
        "solver": solution.solver,
        "python": platform.python_version(),
        "worker_python": platform.python_version(),
        "worker_executable": sys.executable,
        "numpy": np.__version__,
        "settings": asdict(settings),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
