"""Genera teselaciones 3D rectangulares de Neper para encoger sus celdas."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import subprocess
from typing import Mapping, Sequence

from .campaign_protection import assert_outside_official_campaign


class NeperContainerGenerationError(RuntimeError):
    pass


@dataclass(frozen=True)
class BalancedContainerPlan:
    particle_measures: tuple[float, ...]
    targets: tuple[float, ...]
    domain_measure: float
    gamma: float
    tau: float
    maximum_nominal_scale: float


@dataclass(frozen=True)
class NeperGenerationResult:
    tessellation: Path
    geometry: Path | None
    statistics: Path | None
    log: Path
    target_file: Path
    id_file: Path
    command: tuple[str, ...]
    plan: BalancedContainerPlan


def _measure(item: object) -> float:
    if isinstance(item, Mapping):
        value = item["target_measure"]
    else:
        value = getattr(item, "target_measure")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise NeperContainerGenerationError(
            "particle target measures must be finite and positive"
        )
    return result


def _box(box: object) -> tuple[float, float, float]:
    if isinstance(box, Mapping):
        raw = tuple(box[name] for name in ("Lx", "Ly", "Lz"))
    elif all(hasattr(box, name) for name in ("Lx", "Ly", "Lz")):
        raw = tuple(getattr(box, name) for name in ("Lx", "Ly", "Lz"))
    else:
        try:
            raw = tuple(box)  # type: ignore[arg-type]
        except TypeError as exc:
            raise NeperContainerGenerationError("box must contain Lx, Ly and Lz") from exc
    if len(raw) != 3:
        raise NeperContainerGenerationError("box must contain exactly three lengths")
    result = tuple(float(value) for value in raw)
    if any(not math.isfinite(value) or value <= 0.0 for value in result):
        raise NeperContainerGenerationError("box lengths must be finite and positive")
    return result  # type: ignore[return-value]


def build_balanced_container_plan(
    inclusions: Sequence[object],
    box: object,
    *,
    maximum_nominal_scale: float = 0.90,
) -> BalancedContainerPlan:
    """Distribuye objetivos por llenado de agua reservando espacio para cada partícula."""

    if not inclusions:
        raise NeperContainerGenerationError("at least one inclusion is required")
    if not math.isfinite(maximum_nominal_scale) or not (
        0.0 < maximum_nominal_scale < 1.0
    ):
        raise NeperContainerGenerationError(
            "maximum_nominal_scale must belong to (0, 1)"
        )
    lengths = _box(box)
    domain_measure = math.prod(lengths)
    particles = tuple(_measure(item) for item in inclusions)
    gamma = 1.0 / maximum_nominal_scale**3
    lower = tuple(gamma * value for value in particles)
    if math.fsum(lower) >= domain_measure:
        raise NeperContainerGenerationError(
            "the requested maximum scale leaves no volume for balanced containers"
        )
    low, high = 0.0, domain_measure
    for _ in range(256):
        middle = (low + high) / 2.0
        total = math.fsum(max(value, middle) for value in lower)
        if total < domain_measure:
            low = middle
        else:
            high = middle
    tau = (low + high) / 2.0
    targets = [max(value, tau) for value in lower]
    residual = domain_measure - math.fsum(targets)
    correction_index = min(
        range(len(targets)), key=lambda index: (targets[index], index)
    )
    targets[correction_index] += residual
    if not all(target > particle for target, particle in zip(targets, particles)):
        raise NeperContainerGenerationError(
            "balanced targets do not strictly contain every particle"
        )
    if not math.isclose(
        math.fsum(targets), domain_measure, rel_tol=1.0e-13, abs_tol=1.0e-9
    ):
        raise NeperContainerGenerationError("balanced targets do not sum to the box")
    return BalancedContainerPlan(
        particle_measures=particles,
        targets=tuple(targets),
        domain_measure=domain_measure,
        gamma=gamma,
        tau=tau,
        maximum_nominal_scale=maximum_nominal_scale,
    )


def build_neper_container_command(
    neper: str | Path,
    *,
    cell_count: int,
    box: object,
    seed: int,
    target_file: Path,
    id_file: Path,
    output_base: str = "container_tessellation",
    maximum_iterations: int = 5000,
    objective_tolerance: float = 1.0e-3,
) -> tuple[str, ...]:
    lengths = _box(box)
    if cell_count < 1:
        raise NeperContainerGenerationError("cell_count must be positive")
    if maximum_iterations < 1:
        raise NeperContainerGenerationError("maximum_iterations must be positive")
    if not math.isfinite(objective_tolerance) or objective_tolerance <= 0.0:
        raise NeperContainerGenerationError("objective_tolerance must be positive")
    if not output_base or Path(output_base).name != output_base:
        raise NeperContainerGenerationError("output_base must be a simple file stem")
    domain = "cube(" + ",".join(format(value, ".17g") for value in lengths) + ")"
    return (
        str(neper),
        "--rcfile",
        "none",
        "-T",
        "-dim",
        "3",
        "-n",
        str(cell_count),
        "-id",
        str(int(seed)),
        "-domain",
        domain,
        "-morpho",
        f"size:file({target_file.name})",
        "-morphooptiini",
        f"coo:packing,weight:radeq,id:file({id_file.name})",
        "-morphooptidof",
        "x,y,z,w",
        "-morphooptialgo",
        "subplex",
        "-morphooptialgomaxiter",
        str(maximum_iterations),
        "-morphooptistop",
        f"val<{objective_tolerance:.17g}||iter>={maximum_iterations}",
        "-reg",
        "0",
        "-statcell",
        "id,vol,facenb,x,y,z,sphericity",
        "-format",
        "tess,geo",
        "-o",
        output_base,
    )


def generate_neper_container_tessellation(
    inclusions: Sequence[object],
    box: object,
    seed: int,
    workdir: str | Path,
    *,
    neper: str | Path = "neper",
    maximum_nominal_scale: float = 0.90,
    maximum_iterations: int = 5000,
    objective_tolerance: float = 1.0e-3,
    timeout_seconds: float | None = None,
) -> NeperGenerationResult:
    """Ejecuta Neper en un directorio aislado y devuelve la TESS de origen."""

    directory = assert_outside_official_campaign(workdir)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise NeperContainerGenerationError(
            f"Neper generation directory must be empty: {directory}"
        )
    executable = Path(neper).expanduser()
    if executable.parent == Path(".") and not executable.is_absolute():
        found = shutil.which(str(neper))
        if found is None:
            raise NeperContainerGenerationError(f"Neper executable not found: {neper}")
        executable = Path(found).resolve()
    elif not executable.is_file():
        raise NeperContainerGenerationError(f"Neper executable not found: {executable}")
    else:
        executable = executable.resolve()
    plan = build_balanced_container_plan(
        inclusions, box, maximum_nominal_scale=maximum_nominal_scale
    )
    ranked = sorted(enumerate(plan.targets, start=1), key=lambda item: (-item[1], item[0]))
    target_file = directory / "balanced_container_targets.txt"
    id_file = directory / "balanced_container_ids.txt"
    target_file.write_text(
        "".join(f"{target:.17g}\n" for _, target in ranked), encoding="utf-8"
    )
    id_file.write_text(
        "".join(f"{index}\n" for index, _ in ranked), encoding="utf-8"
    )
    command = build_neper_container_command(
        executable,
        cell_count=len(inclusions),
        box=box,
        seed=seed,
        target_file=target_file,
        id_file=id_file,
        maximum_iterations=maximum_iterations,
        objective_tolerance=objective_tolerance,
    )
    log = directory / "container_tessellation.log"
    try:
        completed = subprocess.run(
            command,
            cwd=directory,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise NeperContainerGenerationError(f"Neper execution failed: {exc}") from exc
    log.write_text(completed.stdout or "", encoding="utf-8")
    tessellation = directory / "container_tessellation.tess"
    if completed.returncode != 0 or not tessellation.is_file():
        raise NeperContainerGenerationError(
            f"Neper did not generate a tessellation; see {log}"
        )
    report = {
        "command": list(command),
        "returncode": completed.returncode,
        "cell_count": len(inclusions),
        "box": list(_box(box)),
        "seed": int(seed),
        "maximum_iterations": maximum_iterations,
        "objective_tolerance": objective_tolerance,
        "maximum_nominal_scale": maximum_nominal_scale,
        "gamma": plan.gamma,
        "tau": plan.tau,
        "domain_measure": plan.domain_measure,
    }
    (directory / "container_generation_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    geometry = directory / "container_tessellation.geo"
    statistics = directory / "container_tessellation.stcell"
    return NeperGenerationResult(
        tessellation=tessellation,
        geometry=geometry if geometry.is_file() else None,
        statistics=statistics if statistics.is_file() else None,
        log=log,
        target_file=target_file,
        id_file=id_file,
        command=command,
        plan=plan,
    )


__all__ = [
    "BalancedContainerPlan",
    "NeperContainerGenerationError",
    "NeperGenerationResult",
    "build_balanced_container_plan",
    "build_neper_container_command",
    "generate_neper_container_tessellation",
]
