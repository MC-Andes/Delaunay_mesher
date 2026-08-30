"""Expansión determinista de la campaña canónica de 72 casos."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Iterable

from .config import CampaignConfig, ConfigError


@dataclass(frozen=True)
class CaseSpec:
    scenario_id: str
    coarse_aggregate_code: str
    elongated_code: str
    gradation_code: str
    replicate: int
    case_id: str
    seed: int

    @property
    def ca_code(self) -> str:
        return self.coarse_aggregate_code

    @property
    def a_code(self) -> str:
        return self.elongated_code

    @property
    def g_code(self) -> str:
        return self.gradation_code

    @property
    def replicate_id(self) -> str:
        return f"R{self.replicate:02d}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "scenario_id": self.scenario_id,
            "coarse_aggregate_code": self.coarse_aggregate_code,
            "elongated_code": self.elongated_code,
            "gradation_code": self.gradation_code,
            "replicate": self.replicate,
            "seed": self.seed,
        }


CampaignCase = CaseSpec


def derive_case_seed(
    master_seed: int,
    coarse_aggregate_code: str,
    elongated_code: str,
    gradation_code: str,
    replicate: int,
) -> int:
    """Deriva con SHA-256 una semilla estable de 64 bits sin signo para el caso.

    La codificación JSON proporciona a la tupla una representación en bytes
    inequívoca e independiente de la versión. En particular, no depende de la
    implementación con sal de ``hash()`` de Python.
    """

    if isinstance(master_seed, bool) or not isinstance(master_seed, int):
        raise ConfigError("master_seed must be an integer")
    for name, value in (
        ("coarse_aggregate_code", coarse_aggregate_code),
        ("elongated_code", elongated_code),
        ("gradation_code", gradation_code),
    ):
        if not isinstance(value, str) or not value:
            raise ConfigError(f"{name} must be a non-empty string")
    if isinstance(replicate, bool) or not isinstance(replicate, int) or replicate < 1:
        raise ConfigError("replicate must be a positive integer")
    encoded = json.dumps(
        [
            master_seed,
            coarse_aggregate_code,
            elongated_code,
            gradation_code,
            replicate,
        ],
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("ascii")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big", signed=False)


derive_seed = derive_case_seed


def derive_subseed(seed: int, namespace: str, index: int = 0) -> int:
    """Crea flujos aleatorios deterministas e independientes dentro de un caso."""

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ConfigError("seed must be an integer")
    if not isinstance(namespace, str) or not namespace:
        raise ConfigError("namespace must be a non-empty string")
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ConfigError("subseed index must be a non-negative integer")
    encoded = json.dumps(
        [seed, namespace, index], ensure_ascii=True, separators=(",", ":")
    ).encode("ascii")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big", signed=False)


def expand_campaign(config: CampaignConfig) -> tuple[CaseSpec, ...]:
    """Expand S1--S6 x G1--G4 x R01--R03 in canonical order."""

    cases: list[CaseSpec] = []
    for scenario in config.scenarios:
        for gradation_code in config.gradations:
            for replicate in range(1, config.replicates + 1):
                case_id = (
                    f"{scenario.coarse_aggregate_code}_{scenario.elongated_code}_"
                    f"{gradation_code}_R{replicate:02d}"
                )
                cases.append(
                    CaseSpec(
                        scenario_id=scenario.scenario_id,
                        coarse_aggregate_code=scenario.coarse_aggregate_code,
                        elongated_code=scenario.elongated_code,
                        gradation_code=gradation_code,
                        replicate=replicate,
                        case_id=case_id,
                        seed=derive_case_seed(
                            config.master_seed,
                            scenario.coarse_aggregate_code,
                            scenario.elongated_code,
                            gradation_code,
                            replicate,
                        ),
                    )
                )
    _validate_expansion(cases)
    return tuple(cases)


generate_campaign = expand_campaign


def campaign_manifest(config: CampaignConfig) -> dict[str, Any]:
    """Devuelve un manifiesto de campaña auditable y serializable como JSON."""

    cases = expand_campaign(config)
    return {
        "dimension": config.dimension,
        "master_seed": config.master_seed,
        "case_count": len(cases),
        "configuration_count": len(config.scenarios) * len(config.gradations),
        "sampling_policy": config.sampling_policy.value,
        "sampling_tolerance": config.sampling_tolerance,
        "cases": [case.to_dict() for case in cases],
    }


build_campaign_manifest = campaign_manifest


def _validate_expansion(cases: Iterable[CaseSpec]) -> None:
    resolved = tuple(cases)
    if len(resolved) != 72:
        raise ConfigError(f"campaign must expand to exactly 72 cases, got {len(resolved)}")
    case_ids = {case.case_id for case in resolved}
    if len(case_ids) != len(resolved):
        raise ConfigError("campaign case identifiers are not unique")
    seeds = {case.seed for case in resolved}
    if len(seeds) != len(resolved):
        raise ConfigError("derived campaign seeds are not unique")


__all__ = [
    "CampaignCase",
    "CaseSpec",
    "build_campaign_manifest",
    "campaign_manifest",
    "derive_case_seed",
    "derive_seed",
    "derive_subseed",
    "expand_campaign",
    "generate_campaign",
]
