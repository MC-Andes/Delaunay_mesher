"""Inventario de integridad de solo lectura para casos de campaña terminados.

Las funciones de este módulo son independientes del ejecutor de campañas. Se
pueden usar como precondición de una reanudación sin conceder al código del
inventario permiso para crear, eliminar o reescribir artefactos de los casos.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import tempfile
from typing import Any, Iterable, Mapping


FORMAT_VERSION = 1
HASH_ALGORITHM = "sha256"
SUMMARY_NAME = "campaign_summary.csv"
OFFICIAL_CAMPAIGN_RELATIVE = Path("output/external_campaign_3d_w100")
PROTECTED_CAMPAIGN_RELATIVES = (
    OFFICIAL_CAMPAIGN_RELATIVE,
    Path("output/external_campaign_3d_w100_randomized_v2"),
    Path("output/external_campaign_irregular_3d_w100"),
    Path("output/external_campaign_3d_w100_randomized_v3_irregular"),
    Path("output/external_campaign_2d_randomized_v3_irregular"),
)


class CampaignProtectionError(ValueError):
    """Indica que una solicitud de inventario o una ruta protegida es insegura."""


def _strict_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CampaignProtectionError(
                f"duplicate key in campaign inventory JSON: {key}"
            )
        result[key] = value
    return result


def assert_outside_official_campaign(
    output_path: str | Path,
    *,
    repository_root: str | Path | None = None,
) -> Path:
    """Resuelve una salida de investigación solo si no puede tocar la campaña."""

    repository = (
        Path(__file__).resolve().parents[1]
        if repository_root is None
        else Path(repository_root).expanduser().resolve(strict=True)
    )
    lexical = Path(output_path).expanduser()
    candidate = lexical.resolve(strict=False)
    overlaps = any(
        candidate == official or official in candidate.parents
        for official in (
            (repository / relative).resolve(strict=False)
            for relative in PROTECTED_CAMPAIGN_RELATIVES
        )
    )
    if overlaps:
        raise CampaignProtectionError(
            f"research output is forbidden in the official campaign tree: {candidate}"
        )
    return candidate


def _normalise_case_ids(case_ids: Iterable[str]) -> tuple[str, ...]:
    if isinstance(case_ids, (str, bytes)):
        raise CampaignProtectionError("case_ids must be an iterable of identifiers")
    resolved: list[str] = []
    for case_id in case_ids:
        if (
            not isinstance(case_id, str)
            or not case_id
            or case_id in {".", ".."}
            or "/" in case_id
            or "\\" in case_id
        ):
            raise CampaignProtectionError(
                f"unsafe campaign case identifier: {case_id!r}"
            )
        resolved.append(case_id)
    if not resolved:
        raise CampaignProtectionError("at least one case_id is required")
    if len(set(resolved)) != len(resolved):
        raise CampaignProtectionError("case_ids must be unique")
    return tuple(sorted(resolved))


def _campaign_root(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_symlink():
        raise CampaignProtectionError(f"campaign root must not be a symlink: {candidate}")
    try:
        root = candidate.resolve(strict=True)
    except OSError as exc:
        raise CampaignProtectionError(f"campaign root is unavailable: {candidate}") from exc
    if not root.is_dir():
        raise CampaignProtectionError(f"campaign root is not a directory: {root}")
    return root


def _assert_within(root: Path, path: Path) -> None:
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise CampaignProtectionError(
            f"protected path resolves outside campaign root: {path}"
        ) from exc


def _resolved_nonsymlink(root: Path, path: Path) -> Path:
    if path.is_symlink():
        raise CampaignProtectionError(f"symlinks are forbidden in protected data: {path}")
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise CampaignProtectionError(f"protected path is unavailable: {path}") from exc
    _assert_within(root, resolved)
    return resolved


def _sha256_regular_file(root: Path, path: Path) -> dict[str, Any]:
    resolved = _resolved_nonsymlink(root, path)
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(resolved, flags)
    except OSError as exc:
        raise CampaignProtectionError(f"cannot open protected file: {path}") from exc
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise CampaignProtectionError(
                f"protected entries must be regular files or directories: {path}"
            )
        digest = hashlib.sha256()
        while True:
            block = os.read(descriptor, 1024 * 1024)
            if not block:
                break
            digest.update(block)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    stable_fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
    if any(getattr(before, name) != getattr(after, name) for name in stable_fields):
        raise CampaignProtectionError(f"protected file changed while hashing: {path}")
    return {"size": before.st_size, "sha256": digest.hexdigest()}


def _scan_case(root: Path, case_id: str) -> dict[str, Any]:
    case_path = root / "cases" / case_id
    resolved_case = _resolved_nonsymlink(root, case_path)
    if not resolved_case.is_dir():
        raise CampaignProtectionError(f"campaign case is not a directory: {case_path}")

    directories: list[str] = []
    files: list[dict[str, Any]] = []

    def visit(directory: Path) -> None:
        try:
            children = sorted(directory.iterdir(), key=lambda item: item.name)
        except OSError as exc:
            raise CampaignProtectionError(
                f"cannot inspect protected directory: {directory}"
            ) from exc
        for child in children:
            resolved_child = _resolved_nonsymlink(root, child)
            relative = resolved_child.relative_to(resolved_case).as_posix()
            if resolved_child.is_dir():
                directories.append(relative)
                visit(resolved_child)
            elif resolved_child.is_file():
                files.append(
                    {"path": relative, **_sha256_regular_file(root, resolved_child)}
                )
            else:
                raise CampaignProtectionError(
                    "protected entries must be regular files or directories: "
                    f"{child}"
                )

    visit(resolved_case)
    return {
        "directories": sorted(directories),
        "files": sorted(files, key=lambda item: item["path"]),
    }


def _summary_inventory(root: Path) -> dict[str, Any] | None:
    path = root / SUMMARY_NAME
    if path.is_symlink():
        raise CampaignProtectionError(f"symlinks are forbidden in protected data: {path}")
    if not path.exists():
        return None
    if not path.is_file():
        raise CampaignProtectionError(f"campaign summary is not a regular file: {path}")
    return {"path": SUMMARY_NAME, **_sha256_regular_file(root, path)}


def build_campaign_inventory(
    campaign_root: str | Path,
    case_ids: Iterable[str],
) -> dict[str, Any]:
    """Construye en memoria un inventario SHA-256 sin alterar la campaña."""

    root = _campaign_root(campaign_root)
    exact_ids = _normalise_case_ids(case_ids)
    cases_root = root / "cases"
    _resolved_nonsymlink(root, cases_root)
    if not cases_root.is_dir():
        raise CampaignProtectionError(f"campaign cases path is not a directory: {cases_root}")
    cases = {case_id: _scan_case(root, case_id) for case_id in exact_ids}
    return {
        "format_version": FORMAT_VERSION,
        "hash_algorithm": HASH_ALGORITHM,
        "case_ids": list(exact_ids),
        "cases": cases,
        "campaign_summary_csv": _summary_inventory(root),
    }


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    if path.is_symlink():
        raise CampaignProtectionError(f"inventory destination must not be a symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    parent = path.parent.resolve(strict=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        try:
            directory_descriptor = os.open(parent, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    except BaseException:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise


def create_campaign_inventory(
    campaign_root: str | Path,
    case_ids: Iterable[str],
    inventory_path: str | Path,
) -> dict[str, Any]:
    """Crea atómicamente un inventario para exactamente ``case_ids``.

    El destino debe estar fuera de la raíz de la campaña; de este modo, crear
    el inventario nunca puede reemplazar el resumen global ni otro artefacto.
    """

    root = _campaign_root(campaign_root)
    destination = Path(inventory_path).expanduser().absolute()
    if destination.is_symlink():
        raise CampaignProtectionError(
            f"inventory destination must not be a symlink: {destination}"
        )
    effective_destination = destination.parent.resolve(strict=False) / destination.name
    try:
        effective_destination.relative_to(root)
    except ValueError:
        pass
    else:
        raise CampaignProtectionError(
            "inventory destination must not be inside the campaign root"
        )
    inventory = build_campaign_inventory(root, case_ids)
    _atomic_write_json(destination, inventory)
    return inventory


def _manifest_relative_path(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise CampaignProtectionError(f"invalid {label} in campaign inventory")
    pure = PurePosixPath(value)
    if (
        pure.is_absolute()
        or pure.as_posix() != value
        or any(part in {"", ".", ".."} for part in pure.parts)
    ):
        raise CampaignProtectionError(f"unsafe {label} in campaign inventory: {value!r}")
    return value


def _read_inventory(path: str | Path) -> tuple[dict[str, Any], str]:
    inventory_path = Path(path).expanduser()
    if inventory_path.is_symlink():
        raise CampaignProtectionError(
            f"campaign inventory must not be a symlink: {inventory_path}"
        )
    try:
        raw = inventory_path.read_bytes()
        payload = json.loads(raw, object_pairs_hook=_strict_json_object)
    except (OSError, json.JSONDecodeError) as exc:
        raise CampaignProtectionError(
            f"cannot read campaign inventory: {inventory_path}"
        ) from exc
    if not isinstance(payload, dict):
        raise CampaignProtectionError("campaign inventory must contain a JSON object")
    return payload, hashlib.sha256(raw).hexdigest()


def _validate_inventory(
    payload: Mapping[str, Any], exact_ids: tuple[str, ...]
) -> dict[str, Any]:
    if payload.get("format_version") != FORMAT_VERSION:
        raise CampaignProtectionError("unsupported campaign inventory format_version")
    if payload.get("hash_algorithm") != HASH_ALGORITHM:
        raise CampaignProtectionError("unsupported campaign inventory hash_algorithm")
    manifest_ids = _normalise_case_ids(payload.get("case_ids", ()))
    if manifest_ids != exact_ids:
        raise CampaignProtectionError(
            "campaign inventory case_ids do not match the exact requested list"
        )
    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, dict) or set(raw_cases) != set(exact_ids):
        raise CampaignProtectionError("campaign inventory cases do not match case_ids")

    cases: dict[str, Any] = {}
    for case_id in exact_ids:
        raw_case = raw_cases[case_id]
        if not isinstance(raw_case, dict):
            raise CampaignProtectionError(f"invalid inventory entry for {case_id}")
        raw_directories = raw_case.get("directories")
        raw_files = raw_case.get("files")
        if not isinstance(raw_directories, list) or not isinstance(raw_files, list):
            raise CampaignProtectionError(f"invalid inventory tree for {case_id}")
        directories = [
            _manifest_relative_path(value, label="directory path")
            for value in raw_directories
        ]
        if len(set(directories)) != len(directories):
            raise CampaignProtectionError(f"duplicate inventory directory in {case_id}")
        files: dict[str, dict[str, Any]] = {}
        for raw_file in raw_files:
            if not isinstance(raw_file, dict):
                raise CampaignProtectionError(f"invalid inventory file in {case_id}")
            relative = _manifest_relative_path(raw_file.get("path"), label="file path")
            size = raw_file.get("size")
            digest = raw_file.get("sha256")
            if (
                isinstance(size, bool)
                or not isinstance(size, int)
                or size < 0
                or not isinstance(digest, str)
                or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
            ):
                raise CampaignProtectionError(
                    f"invalid inventory file metadata in {case_id}: {relative}"
                )
            if relative in files:
                raise CampaignProtectionError(f"duplicate inventory file in {case_id}")
            files[relative] = {"size": size, "sha256": digest}
        cases[case_id] = {"directories": set(directories), "files": files}

    raw_summary = payload.get("campaign_summary_csv")
    summary: dict[str, Any] | None
    if raw_summary is None:
        summary = None
    elif isinstance(raw_summary, dict):
        path = _manifest_relative_path(raw_summary.get("path"), label="summary path")
        size = raw_summary.get("size")
        digest = raw_summary.get("sha256")
        if (
            path != SUMMARY_NAME
            or isinstance(size, bool)
            or not isinstance(size, int)
            or size < 0
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise CampaignProtectionError("invalid campaign_summary_csv inventory")
        summary = {"path": path, "size": size, "sha256": digest}
    else:
        raise CampaignProtectionError("invalid campaign_summary_csv inventory")
    return {"cases": cases, "summary": summary}


def verify_campaign_inventory(
    campaign_root: str | Path,
    case_ids: Iterable[str],
    inventory_path: str | Path,
    *,
    verify_summary: bool = True,
) -> dict[str, Any]:
    """Verifica que los casos protegidos aún coincidan con un inventario atómico.

    Las rutas faltantes, modificadas y adicionales se devuelven como rutas POSIX
    relativas a la raíz. Las rutas inseguras y los enlaces simbólicos producen
    :class:`CampaignProtectionError`. Los demás directorios de casos quedan
    deliberadamente fuera del conjunto protegido y no se informan como extras.

    ``verify_summary=False`` se reserva para el interbloqueo de reanudación: el
    CSV global cambia al terminar casos nuevos, mientras que cada archivo bajo
    los casos protegidos debe permanecer idéntico byte a byte. La creación del
    inventario y la autorización de Puerta E usan siempre el modo estricto.
    """

    root = _campaign_root(campaign_root)
    exact_ids = _normalise_case_ids(case_ids)
    payload, inventory_sha256 = _read_inventory(inventory_path)
    expected = _validate_inventory(payload, exact_ids)
    missing: list[str] = []
    changed: list[str] = []
    extra: list[str] = []

    cases_root = root / "cases"
    if cases_root.is_symlink():
        raise CampaignProtectionError(
            f"symlinks are forbidden in protected data: {cases_root}"
        )
    for case_id in exact_ids:
        prefix = f"cases/{case_id}"
        case_path = cases_root / case_id
        if case_path.is_symlink():
            raise CampaignProtectionError(
                f"symlinks are forbidden in protected data: {case_path}"
            )
        if not case_path.exists():
            missing.append(prefix)
            continue
        current = _scan_case(root, case_id)
        current_directories = set(current["directories"])
        current_files = {item["path"]: item for item in current["files"]}
        expected_case = expected["cases"][case_id]
        for relative in expected_case["directories"] - current_directories:
            missing.append(f"{prefix}/{relative}")
        for relative in current_directories - expected_case["directories"]:
            extra.append(f"{prefix}/{relative}")
        for relative, metadata in expected_case["files"].items():
            actual = current_files.get(relative)
            full_path = f"{prefix}/{relative}"
            if actual is None:
                missing.append(full_path)
            elif (
                actual["size"] != metadata["size"]
                or actual["sha256"] != metadata["sha256"]
            ):
                changed.append(full_path)
        for relative in current_files.keys() - expected_case["files"].keys():
            extra.append(f"{prefix}/{relative}")

    if verify_summary:
        expected_summary = expected["summary"]
        actual_summary = _summary_inventory(root)
        if expected_summary is None and actual_summary is not None:
            extra.append(SUMMARY_NAME)
        elif expected_summary is not None and actual_summary is None:
            missing.append(SUMMARY_NAME)
        elif expected_summary is not None and actual_summary is not None:
            if (
                actual_summary["size"] != expected_summary["size"]
                or actual_summary["sha256"] != expected_summary["sha256"]
            ):
                changed.append(SUMMARY_NAME)

    result = {
        "format_version": FORMAT_VERSION,
        "valid": not missing and not changed and not extra,
        "case_ids": list(exact_ids),
        "inventory_sha256": inventory_sha256,
        "missing": sorted(missing),
        "changed": sorted(changed),
        "extra": sorted(extra),
    }
    return result


__all__ = [
    "CampaignProtectionError",
    "FORMAT_VERSION",
    "HASH_ALGORITHM",
    "SUMMARY_NAME",
    "assert_outside_official_campaign",
    "build_campaign_inventory",
    "create_campaign_inventory",
    "verify_campaign_inventory",
]
