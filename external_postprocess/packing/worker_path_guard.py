"""Protección de salida independiente del paquete para procesos aislados.

Los procesos PyBullet y Chrono se ejecutan deliberadamente en intérpretes con
dependencias específicas y no deben importar :mod:`external_postprocess` solo
para proteger una ruta de salida. Importar el paquete también cargaría tipos de
configuración exclusivos del controlador. Por eso este pequeño módulo puede
importarse como parte del paquete en pruebas o directamente desde el directorio
de procesos en una ejecución aislada.
"""

from __future__ import annotations

from pathlib import Path


if __package__:
    # Las importaciones del paquete usan la excepción pública esperada por llamadas y pruebas.
    from external_postprocess.campaign_protection import CampaignProtectionError
else:  # pragma: no cover - ejercitado por los intérpretes aislados
    class CampaignProtectionError(ValueError):
        """Equivalente autónomo usado sin importar el paquete del controlador."""


OFFICIAL_CAMPAIGN_RELATIVE = Path("output/external_campaign_3d_w100")


def assert_outside_official_campaign(output_path: str | Path) -> Path:
    """Resuelve una salida del proceso solo si está fuera de la campaña oficial."""

    repository = Path(__file__).resolve().parents[2]
    official = (repository / OFFICIAL_CAMPAIGN_RELATIVE).resolve(strict=False)
    candidate = Path(output_path).expanduser().resolve(strict=False)
    if candidate == official or official in candidate.parents:
        raise CampaignProtectionError(
            f"research output is forbidden in the official campaign tree: {candidate}"
        )
    return candidate


__all__ = ["CampaignProtectionError", "assert_outside_official_campaign"]
