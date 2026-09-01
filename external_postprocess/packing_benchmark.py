"""Ejecutor aislado y auditable de pruebas comparativas de empaquetamiento.

Este módulo reconstruye un caso sin llamar a ``generate_campaign_command``.
La prueba lee la configuración y semillas canónicas, pero escribe únicamente
bajo el directorio explícito de salida de investigación.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass, is_dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from .campaign import CaseSpec, derive_subseed, expand_campaign
from .config import CampaignConfig, SamplingPolicy, load_config
from .placement import PlacementSettings
from .size_sampling import SampleResult, sample_case


REPORT_FILENAME = "report.json"
TRACE_FILENAME = "trace.jsonl"
REPORT_FORMAT_VERSION = 1
PRODUCTION_SOURCE_BUNDLE_FORMAT_VERSION = 1
PRODUCTION_SOURCE_SCOPE = (
    "external_postprocess_python_requirements_and_production_config"
)
VALIDATION_EXPORT_BUNDLE_FORMAT_VERSION = 1
VALIDATION_EXPORT_SCOPE = "post_validation_exports"
VALIDATION_EXPORT_FILENAMES = (
    "Input_aristas.txt",
    "Input_caras.txt",
    "Input_nodos.txt",
    "input_elements.txt",
)


class PackingBenchmarkError(RuntimeError):
    """Error controlado de la prueba que debe quedar representado en el informe."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def production_source_bundle(
    repository_root: str | Path,
    config_path: str | Path,
) -> dict[str, Any]:
    """Calcula en ejecución el hash completo del código y configuración productivos."""

    repository = Path(repository_root).resolve(strict=True)
    config = Path(config_path)
    if not config.is_absolute():
        config = repository / config
    if config.is_symlink():
        raise PackingBenchmarkError("production config is not a regular file")
    config = config.resolve(strict=True)
    if config == repository or repository not in config.parents:
        raise PackingBenchmarkError("production config escapes the repository")
    if not config.is_file():
        raise PackingBenchmarkError("production config is not a regular file")
    requirements = repository / "requirements.txt"
    if requirements.is_symlink() or not requirements.is_file():
        raise PackingBenchmarkError("requirements.txt is not a regular file")
    source_root = repository / "external_postprocess"
    if source_root.is_symlink() or not source_root.is_dir():
        raise PackingBenchmarkError("external_postprocess source root is invalid")

    candidates = [config, requirements, *source_root.rglob("*.py")]
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in candidates:
        if path.is_symlink() or not path.is_file():
            raise PackingBenchmarkError(
                f"production source is not a regular file: {path}"
            )
        resolved = path.resolve(strict=True)
        if repository not in resolved.parents:
            raise PackingBenchmarkError(f"production source escapes repository: {path}")
        relative = resolved.relative_to(repository).as_posix()
        if relative in seen:
            continue
        seen.add(relative)
        entries.append(
            {
                "path": relative,
                "size_bytes": resolved.stat().st_size,
                "sha256": _sha256_file(resolved),
            }
        )
    entries.sort(key=lambda item: item["path"])
    payload = {
        "format_version": PRODUCTION_SOURCE_BUNDLE_FORMAT_VERSION,
        "hash_algorithm": "sha256",
        "scope": PRODUCTION_SOURCE_SCOPE,
        "config_path": config.relative_to(repository).as_posix(),
        "config_sha256": _sha256_file(config),
        "file_count": len(entries),
        "files": entries,
    }
    payload["bundle_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return payload


def validation_export_bundle(
    run_root: str | Path,
    validation: Mapping[str, Any],
) -> dict[str, Any]:
    """Identifica las cuatro exportaciones 3D validadas sin confiar en sus rutas."""

    raw_run_root = Path(run_root)
    if raw_run_root.is_symlink() or not raw_run_root.is_dir():
        raise PackingBenchmarkError("benchmark run root is not a regular directory")
    resolved_run_root = raw_run_root.resolve(strict=True)
    artifacts = validation.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise PackingBenchmarkError("validation export manifest is missing")
    expected = set(VALIDATION_EXPORT_FILENAMES)
    if set(artifacts) != expected:
        raise PackingBenchmarkError("validation export key whitelist is not exact")

    raw_validation_root = raw_run_root / "validation"
    if raw_validation_root.is_symlink() or not raw_validation_root.is_dir():
        raise PackingBenchmarkError("validation export directory is invalid")
    validation_root = raw_validation_root.resolve(strict=True)
    if validation_root.parent != resolved_run_root:
        raise PackingBenchmarkError("validation export directory escapes run root")

    hashes: dict[str, str] = {}
    sizes: dict[str, int] = {}
    for name in VALIDATION_EXPORT_FILENAMES:
        declared = artifacts[name]
        if not isinstance(declared, str) or declared != name or Path(declared).name != name:
            raise PackingBenchmarkError(f"unsafe validation export path for {name}")
        raw_path = raw_validation_root / declared
        if raw_path.is_symlink() or not raw_path.is_file():
            raise PackingBenchmarkError(f"validation export is not a regular file: {name}")
        path = raw_path.resolve(strict=True)
        if path.parent != validation_root:
            raise PackingBenchmarkError(f"validation export escapes directory: {name}")
        sizes[name] = path.stat().st_size
        hashes[name] = _sha256_file(path)

    payload: dict[str, Any] = {
        "format_version": VALIDATION_EXPORT_BUNDLE_FORMAT_VERSION,
        "hash_algorithm": "sha256",
        "scope": VALIDATION_EXPORT_SCOPE,
        "file_count": len(VALIDATION_EXPORT_FILENAMES),
        "sha256_by_name": hashes,
        "size_bytes_by_name": sizes,
    }
    payload["bundle_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return payload


def _reject_official_campaign_outdir(
    *, repository_root: Path, outdir: str | Path
) -> None:
    repository = repository_root.resolve(strict=True)
    candidate = Path(outdir).expanduser().resolve(strict=False)
    officials = (
        (repository / "output" / "external_campaign_3d_w100").resolve(
            strict=False
        ),
        (repository / "output" / "external_campaign_3d_w100_randomized_v2").resolve(
            strict=False
        ),
        (
            repository / "output" / "external_campaign_irregular_3d_w100"
        ).resolve(strict=False),
        (
            repository
            / "output"
            / "external_campaign_3d_w100_randomized_v3_irregular"
        ).resolve(strict=False),
        (
            repository
            / "output"
            / "external_campaign_2d_randomized_v3_irregular"
        ).resolve(strict=False),
    )
    if any(candidate == official or official in candidate.parents for official in officials):
        raise PackingBenchmarkError(
            "packing_benchmark cannot write in the official campaign tree"
        )


def _approved_production_outdir(
    *,
    repository_root: Path,
    config_path: str | Path,
    case_id: str,
    outdir: str | Path,
) -> Path:
    """Resuelve la ubicación nueva del canario de Puerta E o falla antes de escribir."""

    from .gate_e_authorization import (
        PRODUCTION_CONFIG_RELATIVE,
        PRODUCTION_CONFIG_SHA256,
    )
    from .packing.gate_e_summary import GATE_E_RUNS, RUN_TO_CASE

    repository = repository_root.resolve(strict=True)
    lexical_config = Path(
        os.path.abspath(os.path.expanduser(os.fspath(config_path)))
    )
    expected_config = repository.joinpath(*PRODUCTION_CONFIG_RELATIVE.parts)
    if lexical_config != expected_config or lexical_config.is_symlink():
        raise PackingBenchmarkError(
            f"pybullet_sqp_exact requires the exact production config {expected_config}"
        )
    if (
        not lexical_config.is_file()
        or hashlib.sha256(lexical_config.read_bytes()).hexdigest()
        != PRODUCTION_CONFIG_SHA256
    ):
        raise PackingBenchmarkError("production config SHA-256 is not approved")

    lexical = Path(os.path.abspath(os.path.expanduser(os.fspath(outdir))))
    approved_root = (
        repository / "output" / "packing_research" / "gate_e" / "canaries"
    )
    if lexical.parent != approved_root:
        raise PackingBenchmarkError(
            "pybullet_sqp_exact benchmark outdir must be one direct child of "
            f"{approved_root}"
        )
    run_id = lexical.name
    if run_id not in GATE_E_RUNS or RUN_TO_CASE[run_id] != case_id:
        raise PackingBenchmarkError(
            "pybullet_sqp_exact benchmark outdir is not the approved run for this case"
        )
    current = approved_root
    while current != repository:
        if current.is_symlink():
            raise PackingBenchmarkError(
                f"symlink is forbidden in production canary path: {current}"
            )
        current = current.parent
    if current != repository or repository.is_symlink():
        raise PackingBenchmarkError("production canary path escapes the repository")

    resolved = lexical.resolve(strict=False)
    if resolved.parent != approved_root.resolve(strict=False):
        raise PackingBenchmarkError("production canary path changes after resolution")
    official = (repository / "output" / "external_campaign_3d_w100").resolve(
        strict=False
    )
    if (
        resolved == official
        or official in resolved.parents
        or resolved in official.parents
    ):
        raise PackingBenchmarkError(
            "production canary path overlaps the official campaign"
        )
    if resolved.exists() or lexical.is_symlink():
        raise PackingBenchmarkError(
            f"production canary outdir must be fresh and absent: {lexical}"
        )
    return resolved


class PackingBenchmarkTimeout(TimeoutError):
    """Indica que se agotó el tiempo de reloj configurado."""


class PackingBenchmarkInterrupted(KeyboardInterrupt):
    """Indica que el proceso recibió una solicitud de terminación durante la prueba."""


@dataclass(frozen=True)
class ReconstructedCase:
    """Entradas deterministas exactas entregadas al backend de empaquetamiento."""

    config: CampaignConfig
    case: CaseSpec
    sample: SampleResult
    particles: tuple[Any, ...]
    box: tuple[float, ...]
    settings: PlacementSettings


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    """Reemplaza un JSON atómicamente para que una interrupción no lo invalide."""

    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            json.dump(_jsonable(value), handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


class _TraceWriter:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._handle = path.open("a", encoding="utf-8")

    def write(self, event: str, **fields: Any) -> None:
        row = {"timestamp": _utc_now(), "event": event, **fields}
        self._handle.write(json.dumps(_jsonable(row), sort_keys=True) + "\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


def _git_metadata(root: Path) -> dict[str, Any]:
    def git(*arguments: str) -> str:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        return completed.stdout.strip()

    try:
        top_level = Path(git("rev-parse", "--show-toplevel"))
        commit = git("rev-parse", "HEAD")
        status = git("status", "--porcelain", "--untracked-files=normal")
        return {
            "available": True,
            "root": str(top_level),
            "commit": commit,
            "dirty": bool(status),
        }
    except (FileNotFoundError, OSError, subprocess.SubprocessError) as exc:
        return {
            "available": False,
            "root": None,
            "commit": None,
            "dirty": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _environment_metadata(repository_root: Path) -> dict[str, Any]:
    return {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "numpy_version": np.__version__,
        "pid": os.getpid(),
        "cpu_count": os.cpu_count(),
        "git": _git_metadata(repository_root),
    }


def _box_lengths(config: CampaignConfig) -> tuple[float, ...]:
    if config.dimension == 2:
        return (config.box.Lx, config.box.Ly)
    if config.box.Lz is None:
        raise PackingBenchmarkError("A 3D packing benchmark requires box.Lz")
    return (config.box.Lx, config.box.Ly, config.box.Lz)


def _placement_settings(config: CampaignConfig) -> PlacementSettings:
    raw = config.placement
    return PlacementSettings(
        max_attempts_per_particle=int(raw.get("max_attempts_per_particle", 2_000)),
        max_restarts=int(raw.get("max_restarts", 8)),
        clearance=float(raw.get("clearance", 0.0)),
        tolerance=float(raw.get("tolerance", 1.0e-10)),
        relaxation_steps=int(raw.get("relaxation_steps", 600)),
    )


def reconstruct_case(config_path: str | Path, case_id: str) -> ReconstructedCase:
    """Reconstruye exactamente la muestra y formas usadas por la CLI.

    Se importa aquí el auxiliar privado en vez de duplicar la política de formas.
    Así las entradas siguen a ``generate_case`` sin invocar escritores de campaña.
    """

    config = load_config(config_path)
    matches = [case for case in expand_campaign(config) if case.case_id == case_id]
    if not matches:
        available = ", ".join(case.case_id for case in expand_campaign(config))
        raise PackingBenchmarkError(
            f"Unknown case {case_id!r}; configured cases are: {available}"
        )
    case = matches[0]
    sample = sample_case(config, case)
    # La importación diferida evita cargar exportadores al inspeccionar el módulo
    # y garantiza la misma política de formas que la campaña real.
    from .cli import _generation_lengths, _make_shapes

    particles = tuple(_make_shapes(config, case, sample))
    return ReconstructedCase(
        config=config,
        case=case,
        sample=sample,
        particles=particles,
        box=tuple(_generation_lengths(config)),
        settings=_placement_settings(config),
    )


def _load_solver() -> Any:
    """Resuelve el despachador estable solo al ejecutar una prueba."""

    try:
        from .packing import solve_packing
    except (ImportError, ModuleNotFoundError) as exc:
        raise PackingBenchmarkError(
            "Packing backends are unavailable; expected "
            "external_postprocess.packing.solve_packing"
        ) from exc
    return solve_packing


def _configured_backend_overrides(
    config: CampaignConfig,
    backend_name: str,
    command_line_overrides: Mapping[str, Any],
) -> dict[str, Any]:
    raw = config.placement
    resolved: dict[str, Any] = {}
    if backend_name == "blue_noise_fire":
        for section in ("blue_noise", "fire", "rotations", "exact_finish"):
            value = raw.get(section)
            if isinstance(value, Mapping):
                resolved[section] = dict(value)
    elif backend_name == "pybullet_sqp_exact":
        value = raw.get("pybullet_sqp_exact")
        if isinstance(value, Mapping):
            resolved.update(dict(value))
    resolved.update(command_line_overrides)
    return resolved


def _parse_json_object(value: str | None) -> dict[str, Any]:
    if value is None:
        return {}
    try:
        candidate_path = Path(value)
        raw = (
            candidate_path.read_text(encoding="utf-8")
            if candidate_path.is_file()
            else value
        )
        decoded = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise PackingBenchmarkError(f"Invalid --backend-options JSON: {exc}") from exc
    if not isinstance(decoded, dict):
        raise PackingBenchmarkError("--backend-options must decode to a JSON object")
    return decoded


def _parameter_hash(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        _jsonable(value), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _maximum_rss_mib() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # macOS informa bytes; Linux y el servidor objetivo informan KiB.
    if sys.platform == "darwin":
        return value / (1024.0 * 1024.0)
    return value / 1024.0


def _particle_hash(particles: Sequence[Any]) -> str:
    """Calcula el hash de centros y orientaciones con codificación documentada."""

    digest = hashlib.sha256()
    ordered = sorted(
        particles,
        key=lambda particle: str(getattr(particle, "particle_id", "")),
    )
    for ordinal, particle in enumerate(ordered):
        identity = str(getattr(particle, "particle_id", ordinal)).encode("utf-8")
        digest.update(len(identity).to_bytes(8, "little"))
        digest.update(identity)
        for attribute in ("center", "orientation"):
            value = np.asarray(getattr(particle, attribute, ()), dtype="<f8")
            digest.update(value.ndim.to_bytes(1, "little"))
            digest.update(len(value.shape).to_bytes(1, "little"))
            for extent in value.shape:
                digest.update(int(extent).to_bytes(8, "little"))
            digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def _result_particles(result: Any) -> tuple[Any, ...]:
    particles = getattr(result, "particles", None)
    if particles is None:
        particles = getattr(result, "placed_particles", None)
    if particles is None:
        raise PackingBenchmarkError(
            "Backend result must expose particles or placed_particles"
        )
    return tuple(particles)


def _result_report(result: Any) -> dict[str, Any]:
    raw = getattr(result, "report", {})
    if not isinstance(raw, Mapping):
        raise PackingBenchmarkError("Backend result.report must be a mapping")
    return dict(raw)


def _particle_identity_key(particle: Any, ordinal: int) -> tuple[str, str]:
    value = getattr(particle, "particle_id", ordinal)
    return type(value).__name__, repr(value)


def _validate_particle_preservation(
    expected: Sequence[Any],
    actual: Sequence[Any],
    *,
    expected_uniform_scale: float = 1.0,
) -> dict[str, Any]:
    """Exige copias semejantes uno a uno en una escala declarada explícitamente.

    El valor predeterminado conserva el contrato rígido a escala completa. Toda
    otra escala uniforme requiere aceptación explícita; siguen siendo obligatorios
    identidades, facetas, clases de aspecto y metadatos de medida ajustados.
    """

    uniform_scale = float(expected_uniform_scale)
    if not math.isfinite(uniform_scale) or not 0.0 < uniform_scale <= 1.0:
        raise PackingBenchmarkError(
            "expected_uniform_scale must be finite and in (0, 1]"
        )

    if len(actual) != len(expected):
        raise PackingBenchmarkError(
            f"Backend returned {len(actual)} particles; expected exactly {len(expected)}"
        )
    expected_map: dict[tuple[str, str], Any] = {}
    actual_map: dict[tuple[str, str], Any] = {}
    for collection, destination, label in (
        (expected, expected_map, "input"),
        (actual, actual_map, "output"),
    ):
        for ordinal, particle in enumerate(collection):
            key = _particle_identity_key(particle, ordinal)
            if key in destination:
                raise PackingBenchmarkError(
                    f"Duplicate particle id in {label}: {key[1]}"
                )
            destination[key] = particle
    if set(actual_map) != set(expected_map):
        missing = sorted(set(expected_map) - set(actual_map))
        unexpected = sorted(set(actual_map) - set(expected_map))
        raise PackingBenchmarkError(
            "Backend changed particle identities; "
            f"missing={[value for _, value in missing]}, "
            f"unexpected={[value for _, value in unexpected]}"
        )

    checked_fields = (
        "class_id",
        "size_bin",
        "elongated",
        "target_aspect_ratio",
    )
    for key in sorted(expected_map):
        source = expected_map[key]
        result = actual_map[key]
        for field in checked_fields:
            left = getattr(source, field, None)
            right = getattr(result, field, None)
            if isinstance(left, (float, np.floating)) or isinstance(
                right, (float, np.floating)
            ):
                if left is None or right is None or not math.isclose(
                    float(left), float(right), rel_tol=1.0e-12, abs_tol=1.0e-12
                ):
                    raise PackingBenchmarkError(
                        f"Particle {key[1]} changed {field}: {left!r} -> {right!r}"
                    )
            elif left != right:
                raise PackingBenchmarkError(
                    f"Particle {key[1]} changed {field}: {left!r} -> {right!r}"
                )
        if tuple(tuple(face) for face in getattr(source, "facets", ())) != tuple(
            tuple(face) for face in getattr(result, "facets", ())
        ):
            raise PackingBenchmarkError(
                f"Particle {key[1]} changed facet connectivity"
            )
        source_vertices = np.asarray(getattr(source, "vertices"), dtype=float)
        result_vertices = np.asarray(getattr(result, "vertices"), dtype=float)
        if source_vertices.shape != result_vertices.shape:
            raise PackingBenchmarkError(
                f"Particle {key[1]} changed vertex count or dimension"
            )
        source_local = source_vertices - np.mean(source_vertices, axis=0)
        result_local = result_vertices - np.mean(result_vertices, axis=0)
        scale = max(1.0, float(getattr(source, "diameter", 1.0)))
        dimension = int(source_vertices.shape[1])
        measure_scale = uniform_scale**dimension
        for field, expected_factor in (
            ("diameter", uniform_scale),
            ("target_measure", measure_scale),
            ("measure", measure_scale),
        ):
            left = float(getattr(source, field))
            right = float(getattr(result, field))
            if not math.isclose(
                right,
                left * expected_factor,
                rel_tol=2.0e-12,
                abs_tol=2.0e-12 * max(1.0, abs(left)),
            ):
                raise PackingBenchmarkError(
                    f"Particle {key[1]} changed {field} inconsistently with "
                    f"uniform scale {uniform_scale}: {left!r} -> {right!r}"
                )
        if not np.allclose(
            (uniform_scale**2) * (source_local @ source_local.T),
            result_local @ result_local.T,
            rtol=2.0e-10,
            atol=2.0e-10 * scale * scale,
        ):
            raise PackingBenchmarkError(
                f"Particle {key[1]} changed shape or scale"
            )
    return {
        "valid": True,
        "expected_particle_count": len(expected),
        "returned_particle_count": len(actual),
        "identities_preserved": True,
        "rigid_shapes_preserved": uniform_scale == 1.0,
        "similar_shapes_preserved": True,
        "uniform_scale": uniform_scale,
        "measure_scale": uniform_scale ** (
            int(np.asarray(getattr(expected[0], "vertices")).shape[1])
            if expected
            else 3
        ),
    }


_METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "initial_scale": ("initial_scale", "scale_initial"),
    "final_scale": (
        "final_scale",
        "final_uniform_scale",
        "scale_final",
        "scale",
    ),
    "initial_contacts": ("initial_contacts", "contacts_initial"),
    "final_contacts": ("final_contacts", "contacts_final", "contact_count"),
    "overlap_sum": ("overlap_sum", "sum_delta", "sum_penetration"),
    "overlap_squared_sum": (
        "overlap_squared_sum",
        "sum_delta_squared",
        "energy",
    ),
    "maximum_overlap": ("maximum_overlap", "max_delta", "max_penetration"),
    "wall_violations": ("wall_violations", "wall_violation_count"),
    "accepted_rotations": ("accepted_rotations", "rotations_accepted"),
    "accepted_moves": ("accepted_moves", "moves_accepted"),
    "restarts": ("restarts", "restart_count"),
}


def _validated_backend_uniform_scale(
    raw: Mapping[str, Any], backend_name: str
) -> float:
    """Resuelve las dos escalas aceptadas y verifica la evidencia de relajación.

    Los backends a escala completa anteriores al campo explícito conservan el
    valor heredado uno. El backend productivo siempre debe declarar su escala.
    Una relajación solo se acepta con evidencia de cero exacto, SAT y auditoría
    de escala; después se repite la validación geométrica independiente.
    """

    from .packing.scale_relaxation import RELAXED_UNIFORM_SCALE

    explicit = "final_uniform_scale" in raw
    if backend_name == "pybullet_sqp_exact" and not explicit:
        raise PackingBenchmarkError(
            "pybullet_sqp_exact must declare final_uniform_scale"
        )
    value = raw.get("final_uniform_scale", raw.get("final_scale", 1.0))
    try:
        scale = float(value)
    except (TypeError, ValueError) as exc:
        raise PackingBenchmarkError("Backend final scale is not numeric") from exc
    if not math.isfinite(scale) or scale not in (1.0, RELAXED_UNIFORM_SCALE):
        raise PackingBenchmarkError(
            f"Backend final scale must be 1.0 or {RELAXED_UNIFORM_SCALE}"
        )
    if scale == 1.0:
        return scale

    relaxation = raw.get("uniform_scale_relaxation")
    if not isinstance(relaxation, Mapping):
        raise PackingBenchmarkError("Relaxed backend result has no scale evidence")
    metrics = relaxation.get("final_metrics")
    required_metrics = (
        "contact_count",
        "wall_contact_count",
        "sum_delta_squared",
        "maximum_penetration",
    )
    independent = relaxation.get("independent_validation")
    audit = relaxation.get("uniform_scale_audit")
    evidence_valid = bool(
        relaxation.get("success") is True
        and relaxation.get("uniform_scale") == RELAXED_UNIFORM_SCALE
        and isinstance(metrics, Mapping)
        and set(metrics) == set(required_metrics)
        and all(
            isinstance(metrics[name], (int, float))
            and not isinstance(metrics[name], bool)
            and math.isfinite(float(metrics[name]))
            and float(metrics[name]) == 0.0
            for name in required_metrics
        )
        and isinstance(independent, Mapping)
        and independent.get("valid") is True
        and isinstance(audit, Mapping)
        and audit.get("valid") is True
    )
    if not evidence_valid:
        raise PackingBenchmarkError("Relaxed backend scale evidence is invalid")
    return scale


def _extract_backend_metrics(raw: Mapping[str, Any]) -> dict[str, Any]:
    sources = [raw]
    for key in ("metrics", "diagnostics", "final"):
        nested = raw.get(key)
        if isinstance(nested, Mapping):
            sources.append(nested)
    resolved: dict[str, Any] = {}
    for canonical, aliases in _METRIC_ALIASES.items():
        value = None
        for source in sources:
            for alias in aliases:
                if alias in source:
                    value = source[alias]
                    break
            if value is not None:
                break
        resolved[canonical] = _jsonable(value)
    return resolved


def _extract_backend_timings(raw: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    timings = raw.get("timings", raw.get("phase_times", {}))
    if isinstance(timings, Mapping):
        result.update({str(key): _jsonable(value) for key, value in timings.items()})
    for phase in (
        "seeding",
        "broadphase",
        "narrowphase",
        "fire",
        "rotations",
        "exact_finish",
    ):
        for key in (phase, f"{phase}_seconds", f"time_{phase}"):
            if key in raw:
                result.setdefault(phase, _jsonable(raw[key]))
                break
    return result


def _append_solver_trace(trace: _TraceWriter, raw: Mapping[str, Any]) -> int:
    """Copia iteraciones del backend al registro durable de eventos de la prueba."""

    rows = raw.get("trace", raw.get("steps", ()))
    if isinstance(rows, Mapping) or isinstance(rows, (str, bytes)):
        return 0
    try:
        iterator = iter(rows)
    except TypeError:
        return 0
    count = 0
    for row in iterator:
        if isinstance(row, Mapping):
            fields = dict(row)
            solver_event = fields.pop("event", None)
            if solver_event is not None:
                fields["solver_event"] = solver_event
            trace.write("solver_iteration", **fields)
            count += 1
    return count


def _post_validate(
    reconstructed: ReconstructedCase,
    particles: Sequence[Any],
    outdir: Path,
    *,
    expected_uniform_scale: float = 1.0,
) -> dict[str, Any]:
    """Ejecuta comprobaciones independientes de geometría, SAT, topología y retorno."""

    from .cli import _export_and_roundtrip
    from .shape_generation import section_particles
    from .topology import build_topology
    from .validation import validate_geometry, validate_topology

    preservation = _validate_particle_preservation(
        reconstructed.particles,
        particles,
        expected_uniform_scale=expected_uniform_scale,
    )
    expected_measure = math.fsum(
        float(getattr(particle, "target_measure"))
        for particle in reconstructed.particles
    ) * expected_uniform_scale**reconstructed.config.dimension
    expected_fraction = expected_measure / math.prod(reconstructed.box)
    packing_geometry = validate_geometry(
        particles,
        reconstructed.box,
        expected_fraction=expected_fraction,
        expected_elongated_fraction=(
            None
            if reconstructed.config.sampling_policy
            is SamplingPolicy.STEREOLOGICAL_SECTION
            else reconstructed.sample.report.target_elongated_fraction
        ),
        maximum_aspect_ratio=(
            None
            if reconstructed.config.sampling_policy
            is SamplingPolicy.STEREOLOGICAL_SECTION
            else float(
                reconstructed.config.shape_generation[
                    "regular_aspect_ratio_range"
                ][1]
            )
        ),
        face_count_range=(
            None
            if reconstructed.config.sampling_policy
            is SamplingPolicy.STEREOLOGICAL_SECTION
            or "face_count_range"
            not in reconstructed.config.shape_generation
            else tuple(
                reconstructed.config.shape_generation["face_count_range"]
            )
        ),
        minimum_feature_size=float(
            reconstructed.config.shape_generation["minimum_feature_size"]
        ),
        overlap_tolerance=reconstructed.settings.tolerance,
    )
    exported_particles = tuple(particles)
    exported_geometry = packing_geometry
    if (
        reconstructed.config.sampling_policy
        is SamplingPolicy.STEREOLOGICAL_SECTION
    ):
        assert reconstructed.config.box.Lz is not None
        exported_particles = tuple(
            section_particles(
                particles,
                reconstructed.config.box.Lz / 2.0,
                tolerance=reconstructed.settings.tolerance,
            )
        )
        if not exported_particles:
            raise PackingBenchmarkError(
                "Stereological benchmark section does not intersect any particle"
            )
        exported_measure = math.fsum(
            float(getattr(particle, "target_measure"))
            for particle in exported_particles
        )
        output_box = _box_lengths(reconstructed.config)
        exported_geometry = validate_geometry(
            exported_particles,
            output_box,
            expected_fraction=exported_measure / math.prod(output_box),
            expected_elongated_fraction=None,
            minimum_feature_size=float(
                reconstructed.config.shape_generation["minimum_feature_size"]
            ),
            overlap_tolerance=reconstructed.settings.tolerance,
        )
    topology = build_topology(
        reconstructed.config.dimension,
        reconstructed.config.box,
        exported_particles,
        reconstructed.config.materials,
        reconstructed.config.topology_profile.value,
    )
    topology_report = validate_topology(topology, reconstructed.box)
    validation_dir = outdir / "validation"
    files, roundtrip, file_report = _export_and_roundtrip(
        topology,
        exported_particles,
        validation_dir,
        reconstructed.config.materials,
        reconstructed.config.boundary_conditions,
        previews=False,
    )
    return {
        "valid": True,
        "particle_preservation": preservation,
        "sat_and_containment": packing_geometry,
        "exported_geometry": exported_geometry,
        "topology": topology_report,
        "roundtrip": roundtrip,
        "files": file_report,
        "artifacts": files,
    }


@contextmanager
def _phase(trace: _TraceWriter, timings: dict[str, float], name: str) -> Iterator[None]:
    started = time.perf_counter()
    trace.write("phase_started", phase=name)
    try:
        yield
    except BaseException:
        timings[name] = time.perf_counter() - started
        trace.write("phase_failed", phase=name, duration_seconds=timings[name])
        raise
    else:
        timings[name] = time.perf_counter() - started
        trace.write("phase_finished", phase=name, duration_seconds=timings[name])


@contextmanager
def _time_limit(seconds: float | None) -> Iterator[None]:
    """Instala un límite de reloj interrumpible cuando POSIX lo permite.

    Los backends también cooperan manteniendo acotadas sus iteraciones. En POSIX,
    ``setitimer`` interrumpe Python y gran parte del trabajo NumPy. La alternativa
    revisa el límite entre fases y no puede anticipar una llamada nativa no cooperativa.
    """

    if seconds is None:
        yield
        return
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise PackingBenchmarkError("--max-seconds must be finite and positive")
    if not hasattr(signal, "SIGALRM") or not hasattr(signal, "setitimer"):
        started = time.monotonic()
        yield
        if time.monotonic() - started >= seconds:
            raise PackingBenchmarkTimeout(
                f"Benchmark exceeded its {seconds:.6g} second limit"
            )
        return

    def timeout_handler(signum: int, frame: Any) -> None:
        del signum, frame
        raise PackingBenchmarkTimeout(
            f"Benchmark exceeded its {seconds:.6g} second limit"
        )

    def termination_handler(signum: int, frame: Any) -> None:
        del frame
        raise PackingBenchmarkInterrupted(
            f"Benchmark received termination signal {signum}"
        )

    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_termination = (
        signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
    )
    signal.signal(signal.SIGALRM, timeout_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, termination_handler)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, *previous_timer)
        signal.signal(signal.SIGALRM, previous_handler)
        if hasattr(signal, "SIGTERM") and previous_termination is not None:
            signal.signal(signal.SIGTERM, previous_termination)


def _exception_record(exc: BaseException) -> dict[str, Any]:
    return {
        "type": type(exc).__name__,
        "message": str(exc),
        "traceback": "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__)
        ),
    }


def _new_report(
    *,
    config_path: Path,
    case_id: str,
    backend_name: str,
    outdir: Path,
    repository_root: Path,
    max_seconds: float | None,
) -> dict[str, Any]:
    return {
        "format_version": REPORT_FORMAT_VERSION,
        "status": "running",
        "started_at": _utc_now(),
        "finished_at": None,
        "duration_seconds": None,
        "config_path": str(config_path),
        "case_id": case_id,
        "backend": {"name": backend_name},
        "outdir": str(outdir),
        "max_seconds": max_seconds,
        "environment": _environment_metadata(repository_root),
        "case": None,
        "timings": {},
        "metrics": {},
        "validation": None,
        "backend_report": None,
        "production_source_bundle": None,
        "production_source_bundle_end_sha256": None,
        "production_source_bundle_stable": None,
        "validation_export_bundle": None,
        "error": None,
        "artifacts": {"trace": TRACE_FILENAME, "report": REPORT_FILENAME},
    }


def run_benchmark(
    *,
    config_path: str | Path,
    case_id: str,
    backend_name: str,
    outdir: str | Path,
    max_seconds: float | None = None,
    backend_overrides: Mapping[str, Any] | None = None,
    max_restarts_override: int | None = None,
) -> tuple[int, dict[str, Any]]:
    """Ejecuta un backend y caso, y siempre finaliza ``report.json``.

    Los códigos de salida son 0 para éxito, 1 para fallo controlado, 124 para
    tiempo agotado y 130 para interrupción. Las excepciones se convierten en un
    informe para comparar experimentos fallidos sin analizar stderr.
    """

    repository_root = Path(__file__).resolve().parents[1]
    _reject_official_campaign_outdir(
        repository_root=repository_root, outdir=outdir
    )
    if backend_name == "pybullet_sqp_exact":
        resolved_outdir = _approved_production_outdir(
            repository_root=repository_root,
            config_path=config_path,
            case_id=case_id,
            outdir=outdir,
        )
    else:
        resolved_outdir = Path(outdir).resolve()
    resolved_config = Path(config_path).resolve()
    if backend_name == "pybullet_sqp_exact":
        try:
            resolved_outdir.mkdir(parents=False, exist_ok=False)
        except FileExistsError as exc:
            raise PackingBenchmarkError(
                f"production canary outdir was claimed concurrently: {resolved_outdir}"
            ) from exc
        except FileNotFoundError as exc:
            raise PackingBenchmarkError(
                "production canary parent directory must exist before execution"
            ) from exc
    else:
        resolved_outdir.mkdir(parents=True, exist_ok=True)
    report_path = resolved_outdir / REPORT_FILENAME
    trace_path = resolved_outdir / TRACE_FILENAME
        # Una traza nueva evita mezclar ejecuciones y deja cada evento de esta
        # invocación durable y legible de forma incremental.
    trace_path.write_text("", encoding="utf-8")
    trace = _TraceWriter(trace_path)
    started = time.perf_counter()
    timings: dict[str, float] = {}
    report = _new_report(
        config_path=resolved_config,
        case_id=case_id,
        backend_name=backend_name,
        outdir=resolved_outdir,
        repository_root=repository_root,
        max_seconds=max_seconds,
    )
    _atomic_write_json(report_path, report)
    trace.write(
        "benchmark_started",
        case_id=case_id,
        backend=backend_name,
        max_seconds=max_seconds,
    )
    exit_code = 1
    try:
        with _time_limit(max_seconds):
            if backend_name == "pybullet_sqp_exact":
                with _phase(trace, timings, "production_source_provenance"):
                    report["production_source_bundle"] = production_source_bundle(
                        repository_root, resolved_config
                    )
                report["timings"] = timings
                _atomic_write_json(report_path, report)
            with _phase(trace, timings, "case_reconstruction"):
                reconstructed = reconstruct_case(resolved_config, case_id)
                if max_restarts_override is not None:
                    if (
                        isinstance(max_restarts_override, bool)
                        or max_restarts_override < 0
                    ):
                        raise PackingBenchmarkError(
                            "max_restarts_override must be a non-negative integer"
                        )
                    reconstructed = replace(
                        reconstructed,
                        settings=replace(
                            reconstructed.settings,
                            max_restarts=int(max_restarts_override),
                        ),
                    )
            shape_measure = math.fsum(
                float(getattr(particle, "target_measure"))
                for particle in reconstructed.particles
            )
            subseeds = {
                namespace: derive_subseed(reconstructed.case.seed, namespace)
                for namespace in (
                    "size_sampling",
                    "shape_generation",
                    "placement",
                    "packing_benchmark",
                )
            }
            report["case"] = {
                **reconstructed.case.to_dict(),
                "dimension": reconstructed.config.dimension,
                "packing_dimension": int(
                    np.asarray(reconstructed.particles[0].vertices).shape[1]
                ),
                "box": reconstructed.box,
                "subseeds": subseeds,
                "particle_count": len(reconstructed.particles),
                "requested_aggregate_fraction": reconstructed.config.coarse_aggregate[
                    reconstructed.case.coarse_aggregate_code
                ],
                "sampled_aggregate_fraction": shape_measure
                / math.prod(reconstructed.box),
                "sampling_report": reconstructed.sample.report,
            }
            overrides = _configured_backend_overrides(
                reconstructed.config,
                backend_name,
                backend_overrides or {},
            )
            with _phase(trace, timings, "backend_initialization"):
                solve_packing = _load_solver()
            backend_parameters = {
                "placement_settings": reconstructed.settings,
                "overrides": overrides,
            }
            report["backend"] = {
                "name": backend_name,
                "dispatcher": f"{solve_packing.__module__}.{solve_packing.__qualname__}",
                "version": getattr(solve_packing, "version", None),
                "parameters": backend_parameters,
                "parameter_hash": _parameter_hash(backend_parameters),
                "seed": subseeds["placement"],
            }
            # Persiste la identidad reconstruida antes del cálculo costoso; una
            # terminación abrupta todavía deja datos útiles.
            report["timings"] = timings
            _atomic_write_json(report_path, report)
            with _phase(trace, timings, "backend_solve"):
                result = solve_packing(
                    reconstructed.particles,
                    reconstructed.box,
                    subseeds["placement"],
                    reconstructed.settings,
                    backend=backend_name,
                    backend_settings=overrides or None,
                )
            particles = _result_particles(result)
            raw_backend_report = _result_report(result)
            report["backend_report"] = raw_backend_report
            if raw_backend_report.get("success") is not True:
                raise PackingBenchmarkError(
                    "Backend returned a result without success=true"
                )
            final_uniform_scale = _validated_backend_uniform_scale(
                raw_backend_report, backend_name
            )
            solver_trace_count = _append_solver_trace(trace, raw_backend_report)
            report["metrics"] = {
                **_extract_backend_metrics(raw_backend_report),
                "final_uniform_scale": final_uniform_scale,
                "particle_count": len(particles),
                "final_pose_sha256": _particle_hash(particles),
                "maximum_resident_memory_mib": _maximum_rss_mib(),
                "solver_trace_record_count": solver_trace_count,
            }
            timings.update(
                {
                    f"backend.{name}": value
                    for name, value in _extract_backend_timings(
                        raw_backend_report
                    ).items()
                }
            )
            with _phase(trace, timings, "independent_validation"):
                report["validation"] = _post_validate(
                    reconstructed,
                    particles,
                    resolved_outdir,
                    expected_uniform_scale=final_uniform_scale,
                )
            if backend_name == "pybullet_sqp_exact":
                report["validation_export_bundle"] = validation_export_bundle(
                    resolved_outdir, report["validation"]
                )
            report["metrics"]["realized_aggregate_fraction"] = report[
                "validation"
            ]["sat_and_containment"].get("aggregate_fraction")
            if backend_name == "pybullet_sqp_exact":
            # Sella las exportaciones mientras el informe sigue activo para
            # conservar evidencia antes del registro final en ``finally``.
                report["timings"] = timings
                _atomic_write_json(report_path, report)
        report["status"] = "ok"
        exit_code = 0
    except PackingBenchmarkTimeout as exc:
        report["status"] = "timeout"
        report["error"] = _exception_record(exc)
        exit_code = 124
        trace.write("benchmark_timeout", error=report["error"])
    except (PackingBenchmarkInterrupted, KeyboardInterrupt) as exc:
        report["status"] = "interrupted"
        report["error"] = _exception_record(exc)
        exit_code = 130
        trace.write("benchmark_interrupted", error=report["error"])
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = _exception_record(exc)
        failure_report = getattr(exc, "report", None)
        if isinstance(failure_report, Mapping):
            report["backend_report"] = dict(failure_report)
            report["metrics"].update(_extract_backend_metrics(failure_report))
            report["metrics"]["solver_trace_record_count"] = _append_solver_trace(
                trace, failure_report
            )
            timings.update(
                {
                    f"backend.{name}": value
                    for name, value in _extract_backend_timings(
                        failure_report
                    ).items()
                }
            )
        exit_code = 1
        trace.write("benchmark_failed", error=report["error"])
    finally:
        if backend_name == "pybullet_sqp_exact":
            initial_bundle = report.get("production_source_bundle")
            try:
                final_bundle = production_source_bundle(
                    repository_root, resolved_config
                )
                report["production_source_bundle_end_sha256"] = final_bundle[
                    "bundle_sha256"
                ]
                stable = bool(
                    isinstance(initial_bundle, Mapping)
                    and initial_bundle == final_bundle
                )
            except BaseException as provenance_error:
                stable = False
                report["production_source_bundle_end_sha256"] = None
                report["source_provenance_error"] = _exception_record(
                    provenance_error
                )
            report["production_source_bundle_stable"] = stable
            if not stable:
                report["status"] = "failed"
                report["error"] = {
                    "type": "PackingBenchmarkError",
                    "message": (
                        "production source bundle changed or became unreadable "
                        "during benchmark execution"
                    ),
                    "traceback": "",
                }
                exit_code = 1
        report["finished_at"] = _utc_now()
        report["duration_seconds"] = time.perf_counter() - started
        report["timings"] = timings
        report.setdefault("metrics", {})["maximum_resident_memory_mib"] = (
            _maximum_rss_mib()
        )
        trace.write(
            "benchmark_finished",
            status=report["status"],
            duration_seconds=report["duration_seconds"],
            exit_code=exit_code,
        )
        trace.close()
        _atomic_write_json(report_path, report)
    return exit_code, report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m external_postprocess.packing_benchmark",
        description="Execute one deterministic packing case outside the campaign output.",
    )
    parser.add_argument("--config", required=True, help="Campaign JSON configuration")
    parser.add_argument("--case", required=True, dest="case_id", help="Canonical case id")
    parser.add_argument("--backend", required=True, dest="backend_name")
    parser.add_argument("--outdir", required=True, help="Isolated research output directory")
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="Maximum wall-clock time for reconstruction, solve and validation",
    )
    parser.add_argument(
        "--backend-options",
        default=None,
        help="JSON object or path to a JSON object overriding backend construction",
    )
    parser.add_argument(
        "--max-restarts",
        type=int,
        default=None,
        help="Research-only override for the common placement restart count",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        options = _parse_json_object(args.backend_options)
    except PackingBenchmarkError as exc:
        # Si el análisis falla tras identificar una salida, lo encamina por
        # run_benchmark para mantener la misma garantía de informe.
        options = {"__benchmark_option_error__": str(exc)}
    if "__benchmark_option_error__" in options:
        try:
            _reject_official_campaign_outdir(
                repository_root=Path(__file__).resolve().parents[1],
                outdir=args.outdir,
            )
        except PackingBenchmarkError as exc:
            print(f"packing benchmark rejected: {exc}", file=sys.stderr)
            return 2
        if args.backend_name == "pybullet_sqp_exact":
            try:
                outdir = _approved_production_outdir(
                    repository_root=Path(__file__).resolve().parents[1],
                    config_path=args.config,
                    case_id=args.case_id,
                    outdir=args.outdir,
                )
            except PackingBenchmarkError as exc:
                print(f"packing benchmark rejected: {exc}", file=sys.stderr)
                return 2
        else:
            outdir = Path(args.outdir).resolve()
        outdir.mkdir(parents=True, exist_ok=True)
        # ``run_benchmark`` would otherwise start expensive reconstruction.
        report = _new_report(
            config_path=Path(args.config).resolve(),
            case_id=args.case_id,
            backend_name=args.backend_name,
            outdir=outdir,
            repository_root=Path(__file__).resolve().parents[1],
            max_seconds=args.max_seconds,
        )
        report["status"] = "failed"
        report["finished_at"] = _utc_now()
        report["duration_seconds"] = 0.0
        report["error"] = {
            "type": "PackingBenchmarkError",
            "message": options["__benchmark_option_error__"],
            "traceback": "",
        }
        _atomic_write_json(outdir / REPORT_FILENAME, report)
        return 1
    try:
        code, report = run_benchmark(
            config_path=args.config,
            case_id=args.case_id,
            backend_name=args.backend_name,
            outdir=args.outdir,
            max_seconds=args.max_seconds,
            backend_overrides=options,
            max_restarts_override=args.max_restarts,
        )
    except PackingBenchmarkError as exc:
        print(f"packing benchmark rejected: {exc}", file=sys.stderr)
        return 2
    if code != 0:
        error = report.get("error") or {}
        print(
            f"packing benchmark {report['status']}: {error.get('message', '')}",
            file=sys.stderr,
        )
    return code


if __name__ == "__main__":  # pragma: no cover - exercised through ``main`` tests
    raise SystemExit(main())


__all__ = [
    "PackingBenchmarkError",
    "PackingBenchmarkInterrupted",
    "PackingBenchmarkTimeout",
    "ReconstructedCase",
    "build_parser",
    "main",
    "production_source_bundle",
    "reconstruct_case",
    "run_benchmark",
    "validation_export_bundle",
]
