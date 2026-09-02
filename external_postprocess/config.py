"""Configuración validada de la campaña externa de partículas y matriz.

La configuración de este módulo es independiente del flujo habitual de
``neper_delaunay``. Los valores expuestos por :class:`CampaignConfig` están
completamente resueltos: las tablas omitidas usan G1--G4/S1--S6 canónicas y
las tablas proporcionadas por el llamador deben respetar el contrato previsto.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence


class ConfigError(ValueError):
    """Indica que la configuración de una campaña externa es inválida."""


ExternalPostprocessConfigError = ConfigError


class SamplingPolicy(str, Enum):
    STRICT_MEASURE = "strict_measure"
    BEST_DISCRETE = "best_discrete"
    STEREOLOGICAL_SECTION = "stereological_section"


class TopologyProfile(str, Enum):
    SINGLE_MATRIX = "single_matrix"
    CONFORMING_PARTITION = "conforming_partition"


def _finite_float(value: Any, context: str) -> float:
    if isinstance(value, bool):
        raise ConfigError(f"{context} must be a finite number")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{context} must be a finite number") from exc
    if not math.isfinite(numeric):
        raise ConfigError(f"{context} must be a finite number")
    return numeric


def _positive_float(value: Any, context: str) -> float:
    numeric = _finite_float(value, context)
    if numeric <= 0.0:
        raise ConfigError(f"{context} must be strictly positive")
    return numeric


def _compact_number(value: float) -> str:
    return format(value, ".15g")


def _freeze_json(value: Any) -> Any:
    """Inmoviliza recursivamente un árbol de configuración compatible con JSON."""

    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze_json(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)
    return value


def _thaw_json(value: Any) -> Any:
    """Devuelve una copia serializable como JSON de un árbol inmovilizado."""

    if isinstance(value, Mapping):
        return {str(key): _thaw_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw_json(item) for item in value]
    return value


@dataclass(frozen=True)
class SizeBin:
    minimum_diameter: float
    maximum_diameter: float
    fraction: float

    def __post_init__(self) -> None:
        minimum = _positive_float(self.minimum_diameter, "minimum_diameter")
        maximum = _positive_float(self.maximum_diameter, "maximum_diameter")
        fraction = _positive_float(self.fraction, "fraction")
        if minimum >= maximum:
            raise ConfigError("minimum_diameter must be smaller than maximum_diameter")
        if fraction > 1.0:
            raise ConfigError("size-bin fraction must be no greater than 1")
        object.__setattr__(self, "minimum_diameter", minimum)
        object.__setattr__(self, "maximum_diameter", maximum)
        object.__setattr__(self, "fraction", fraction)

    @property
    def label(self) -> str:
        return f"{_compact_number(self.minimum_diameter)}-{_compact_number(self.maximum_diameter)}"

    @property
    def diameter_range(self) -> tuple[float, float]:
        return self.minimum_diameter, self.maximum_diameter

    @property
    def d_min(self) -> float:
        return self.minimum_diameter

    @property
    def d_max(self) -> float:
        return self.maximum_diameter


CANONICAL_COARSE_AGGREGATE = MappingProxyType(
    {"CA1": 0.30, "CA2": 0.40, "CA3": 0.50, "CA4": 0.60}
)
CANONICAL_ELONGATED_FRACTIONS = MappingProxyType(
    {"A1": 0.10, "A2": 0.20, "A3": 0.30}
)
NO_ELONGATED_FRACTIONS = MappingProxyType(
    {"A1": 0.0, "A2": 0.0, "A3": 0.0}
)
CANONICAL_GRADATIONS = MappingProxyType(
    {
        "G1": (
            SizeBin(50.0, 63.0, 0.05),
            SizeBin(25.0, 50.0, 0.40),
            SizeBin(12.5, 25.0, 0.35),
            SizeBin(4.75, 12.5, 0.20),
        ),
        "G2": (
            SizeBin(37.5, 50.0, 0.05),
            SizeBin(19.0, 37.5, 0.40),
            SizeBin(9.5, 19.0, 0.35),
            SizeBin(4.75, 9.5, 0.20),
        ),
        "G3": (
            SizeBin(25.0, 37.5, 0.05),
            SizeBin(19.0, 25.0, 0.35),
            SizeBin(12.5, 19.0, 0.35),
            SizeBin(9.5, 12.5, 0.18),
            SizeBin(4.75, 9.5, 0.07),
        ),
        "G4": (
            SizeBin(19.0, 25.0, 0.05),
            SizeBin(12.5, 19.0, 0.55),
            SizeBin(9.5, 12.5, 0.23),
            SizeBin(4.75, 9.5, 0.17),
        ),
    }
)


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    coarse_aggregate_code: str
    elongated_code: str


CANONICAL_SCENARIOS = (
    Scenario("S1", "CA1", "A2"),
    Scenario("S2", "CA2", "A2"),
    Scenario("S3", "CA3", "A2"),
    Scenario("S4", "CA4", "A2"),
    Scenario("S5", "CA4", "A1"),
    Scenario("S6", "CA4", "A3"),
)

# Alias sencillos para llamadores que no necesitan distinguir datos canónicos.
DEFAULT_COARSE_AGGREGATE = CANONICAL_COARSE_AGGREGATE
DEFAULT_ELONGATED_FRACTIONS = NO_ELONGATED_FRACTIONS
DEFAULT_GRADATIONS = CANONICAL_GRADATIONS
DEFAULT_SCENARIOS = CANONICAL_SCENARIOS


@dataclass(frozen=True)
class Units:
    length: str = "mm"
    force: str = "N"
    stress: str = "MPa"

    def __post_init__(self) -> None:
# El contrato de archivos externos usa N-mm-MPa. Admitir otro sistema de salida
# sin convertir también la geometría y las cargas sería inseguro.
        if (self.length, self.force, self.stress) != ("mm", "N", "MPa"):
            raise ConfigError("output units must be exactly N-mm-MPa")


@dataclass(frozen=True)
class Box:
    Lx: float
    Ly: float
    Lz: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "Lx", _positive_float(self.Lx, "box.Lx"))
        object.__setattr__(self, "Ly", _positive_float(self.Ly, "box.Ly"))
        if self.Lz is not None:
            object.__setattr__(self, "Lz", _positive_float(self.Lz, "box.Lz"))

    def measure(self, dimension: int) -> float:
        if dimension == 2:
            return self.Lx * self.Ly
        if dimension == 3:
            if self.Lz is None:
                raise ConfigError("box.Lz is required for a 3D campaign")
            return self.Lx * self.Ly * self.Lz
        raise ConfigError("dimension must be exactly 2 or 3")


_STRESS_TO_PA = MappingProxyType(
    {"Pa": 1.0, "kPa": 1.0e3, "MPa": 1.0e6, "GPa": 1.0e9}
)


def convert_elastic_modulus(
    value: float, from_unit: str, to_unit: str = "MPa"
) -> float:
    """Convierte un módulo elástico entre Pa, kPa, MPa y GPa."""

    numeric = _positive_float(value, "elastic modulus")
    if from_unit not in _STRESS_TO_PA:
        raise ConfigError(f"unsupported stress unit {from_unit!r}")
    if to_unit not in _STRESS_TO_PA:
        raise ConfigError(f"unsupported stress unit {to_unit!r}")
    return numeric * _STRESS_TO_PA[from_unit] / _STRESS_TO_PA[to_unit]


@dataclass(frozen=True)
class Material:
    E: float
    nu: float
    source_E: float | None = None
    source_unit: str = "MPa"

    def __post_init__(self) -> None:
        elastic_modulus = _positive_float(self.E, "material.E")
        poisson = _finite_float(self.nu, "material.nu")
        if not (-1.0 < poisson < 0.5):
            raise ConfigError("material.nu must be physically admissible (-1 < nu < 0.5)")
        source = elastic_modulus if self.source_E is None else _positive_float(
            self.source_E, "material.source_E"
        )
        if self.source_unit not in _STRESS_TO_PA:
            raise ConfigError(f"unsupported stress unit {self.source_unit!r}")
        object.__setattr__(self, "E", elastic_modulus)
        object.__setattr__(self, "nu", poisson)
        object.__setattr__(self, "source_E", source)

    @property
    def E_mpa(self) -> float:
        return self.E


@dataclass(frozen=True)
class Materials:
    matrix: Material
    aggregate: Material


@dataclass(frozen=True)
class ElongatedParticles:
    enabled: bool = False
    definition: str = "L_over_D"
    threshold: float = 3.0
    aspect_ratio_range: tuple[float, float] = (3.05, 4.0)
    basis: str = "particle_count"
    fractions: Mapping[str, float] = field(
        default_factory=lambda: NO_ELONGATED_FRACTIONS
    )

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ConfigError("elongated_particles.enabled must be boolean")
        if self.definition != "L_over_D":
            raise ConfigError("elongated definition must be 'L_over_D'")
        threshold = _positive_float(self.threshold, "elongated threshold")
        if self.basis != "particle_count":
            raise ConfigError("elongated basis must be 'particle_count'")
        if len(self.aspect_ratio_range) != 2:
            raise ConfigError("aspect_ratio_range must contain exactly two values")
        lower = _positive_float(self.aspect_ratio_range[0], "aspect ratio lower bound")
        upper = _positive_float(self.aspect_ratio_range[1], "aspect ratio upper bound")
        if lower <= threshold or upper < lower:
            raise ConfigError(
                "aspect_ratio_range must be ordered and strictly above the elongated threshold"
            )
        fractions = _validated_canonical_fractions(
            self.fractions,
            (
                CANONICAL_ELONGATED_FRACTIONS
                if self.enabled
                else NO_ELONGATED_FRACTIONS
            ),
            "elongated particle fractions",
        )
        object.__setattr__(self, "threshold", threshold)
        object.__setattr__(self, "aspect_ratio_range", (lower, upper))
        object.__setattr__(self, "fractions", fractions)


@dataclass(frozen=True)
class BoundaryValue:
    value: float = 0.0
    type: int = 2

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _finite_float(self.value, "boundary value"))
        if (
            isinstance(self.type, bool)
            or not isinstance(self.type, int)
            or self.type not in (1, 2)
        ):
            raise ConfigError("boundary condition type must be 1 (essential) or 2 (natural)")


@dataclass(frozen=True)
class BoundaryConditions:
    default: Mapping[str, BoundaryValue]
    regions: tuple[Mapping[str, Any], ...] = ()
    natural_mode: str = "nodal"

    def __post_init__(self) -> None:
        mode = "nodal" if self.natural_mode in ("nodal", "nodal_force", "force") else self.natural_mode
        if mode not in ("nodal", "traction"):
            raise ConfigError("boundary_conditions.natural_mode must be 'nodal' or 'traction'")
        object.__setattr__(self, "default", MappingProxyType(dict(self.default)))
        frozen_regions = tuple(MappingProxyType(dict(region)) for region in self.regions)
        object.__setattr__(self, "regions", frozen_regions)
        object.__setattr__(self, "natural_mode", mode)


@dataclass(frozen=True)
class CampaignConfig:
    dimension: int
    master_seed: int
    units: Units
    box: Box
    materials: Materials
    coarse_aggregate: Mapping[str, float]
    elongated_particles: ElongatedParticles
    gradations: Mapping[str, tuple[SizeBin, ...]]
    scenarios: tuple[Scenario, ...]
    replicates: int
    sampling_policy: SamplingPolicy
    sampling_tolerance: float | None
    boundary_conditions: BoundaryConditions
    topology_profile: TopologyProfile = TopologyProfile.SINGLE_MATRIX
    shape_generation: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType(
            {
                "face_count_range": (5, 10),
                "minimum_feature_size": 1.0e-6,
                "radial_jitter": 0.08,
                "regular_aspect_ratio_range": (1.0, 1.35),
            }
        )
    )
    placement: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType(
            {
                "backend": "legacy_growth",
                "max_attempts_per_particle": 2000,
                "max_restarts": 20,
                "clearance": 0.0,
                "tolerance": 1.0e-9,
                "relaxation_steps": 200,
            }
        )
    )
    decisions: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def __post_init__(self) -> None:
        if (
            isinstance(self.dimension, bool)
            or not isinstance(self.dimension, int)
            or self.dimension not in (2, 3)
        ):
            raise ConfigError("dimension must be exactly 2 or 3")
        if isinstance(self.master_seed, bool) or not isinstance(self.master_seed, int):
            raise ConfigError("master_seed must be an integer")
        if (
            isinstance(self.replicates, bool)
            or not isinstance(self.replicates, int)
            or self.replicates != 3
        ):
            raise ConfigError("replicates must be exactly 3 for the 72-case campaign")
        if self.box.Lx != 100.0 or self.box.Ly != 200.0:
            raise ConfigError(
                "the canonical campaign control section must be exactly box.Lx=100 mm and box.Ly=200 mm"
            )
        coarse = _validated_canonical_fractions(
            self.coarse_aggregate,
            CANONICAL_COARSE_AGGREGATE,
            "coarse aggregate fractions",
        )
        gradations = _validated_gradations(self.gradations)
        scenarios = tuple(self.scenarios)
        if scenarios != CANONICAL_SCENARIOS:
            raise ConfigError("scenarios must match the canonical S1-S6 campaign table")

        try:
            policy = SamplingPolicy(self.sampling_policy)
        except (TypeError, ValueError) as exc:
            choices = ", ".join(item.value for item in SamplingPolicy)
            raise ConfigError(f"sampling_policy must be one of: {choices}") from exc
        if self.dimension == 3 and self.box.Lz is None:
            raise ConfigError("box.Lz is required for a 3D campaign")
        if self.dimension == 3 and policy is SamplingPolicy.STEREOLOGICAL_SECTION:
            raise ConfigError(
                "stereological_section is a 2D output derived from 3D; set dimension=2 and provide box.Lz"
            )
        if self.dimension == 2:
            if policy is SamplingPolicy.STEREOLOGICAL_SECTION and self.box.Lz is None:
                raise ConfigError(
                    "stereological_section requires box.Lz for the generating 3D specimen"
                )
            if policy is not SamplingPolicy.STEREOLOGICAL_SECTION and self.box.Lz is not None:
                raise ConfigError("box.Lz is not valid for a direct 2D campaign")
        tolerance = self.sampling_tolerance
        if policy is SamplingPolicy.BEST_DISCRETE and tolerance is None:
            raise ConfigError("best_discrete requires an explicit sampling_tolerance")
        if tolerance is not None:
            tolerance = _finite_float(tolerance, "sampling_tolerance")
            if tolerance < 0.0 or tolerance > 1.0:
                raise ConfigError("sampling_tolerance must be between 0 and 1")

        try:
            topology_profile = TopologyProfile(self.topology_profile)
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                "topology_profile must be 'single_matrix' or 'conforming_partition'"
            ) from exc

        expected_axes = {"x", "y"} if self.dimension == 2 else {"x", "y", "z"}
        if set(self.boundary_conditions.default) != expected_axes:
            raise ConfigError(
                "boundary_conditions.default must define exactly "
                + ", ".join(sorted(expected_axes))
            )
        if (
            self.materials.matrix.E == self.materials.aggregate.E
            and self.materials.matrix.nu == self.materials.aggregate.nu
        ):
            raise ConfigError(
                "matrix and aggregate material signatures (E, nu) must differ because the external format has no separate phase field"
            )
        _validate_boundary_regions(
            self.boundary_conditions.regions,
            self.dimension,
        )
        shape_generation = _validated_shape_generation(self.shape_generation)
        placement = _validated_placement(self.placement)
        if (
            placement["backend"] == "pybullet_sqp_exact"
            and self.dimension != 3
        ):
            raise ConfigError(
                "placement.backend='pybullet_sqp_exact' is supported only for dimension=3"
            )
        if placement["backend"] == "irregular_slot_2d" and self.dimension != 2:
            raise ConfigError(
                "placement.backend='irregular_slot_2d' is supported only for dimension=2"
            )
        if (
            shape_generation.get("polyhedron_strategy")
            == "compact_chamfered_cube"
            and self.dimension != 3
        ):
            raise ConfigError(
                "shape_generation.polyhedron_strategy='compact_chamfered_cube' "
                "is supported only for dimension=3"
            )
        decisions = _resolved_decisions(self, self.decisions)

        object.__setattr__(self, "coarse_aggregate", coarse)
        object.__setattr__(self, "gradations", gradations)
        object.__setattr__(self, "scenarios", scenarios)
        object.__setattr__(self, "sampling_policy", policy)
        object.__setattr__(self, "sampling_tolerance", tolerance)
        object.__setattr__(self, "topology_profile", topology_profile)
        object.__setattr__(self, "shape_generation", shape_generation)
        object.__setattr__(self, "placement", placement)
        object.__setattr__(self, "decisions", decisions)

    @classmethod
    def default(
        cls,
        *,
        dimension: int = 2,
        master_seed: int = 20260824,
        sampling_policy: SamplingPolicy | str = SamplingPolicy.STRICT_MEASURE,
        sampling_tolerance: float | None = None,
        Lz: float | None = None,
    ) -> "CampaignConfig":
        if dimension == 3 and Lz is None:
            raise ConfigError("Lz must be supplied when building a default 3D config")
        axes = ("x", "y") if dimension == 2 else ("x", "y", "z")
        return cls(
            dimension=dimension,
            master_seed=master_seed,
            units=Units(),
            box=Box(100.0, 200.0, Lz),
            materials=Materials(
                matrix=Material(35000.0, 0.16, 35.0, "GPa"),
                aggregate=Material(162000.0, 0.17, 162.0, "GPa"),
            ),
            coarse_aggregate=CANONICAL_COARSE_AGGREGATE,
            elongated_particles=ElongatedParticles(),
            gradations=CANONICAL_GRADATIONS,
            scenarios=CANONICAL_SCENARIOS,
            replicates=3,
            sampling_policy=SamplingPolicy(sampling_policy),
            sampling_tolerance=sampling_tolerance,
            boundary_conditions=BoundaryConditions(
                default={axis: BoundaryValue() for axis in axes}
            ),
        )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "CampaignConfig":
        return campaign_config_from_mapping(raw)

    @classmethod
    def from_json(cls, path: str | Path) -> "CampaignConfig":
        return load_config(path)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "master_seed": self.master_seed,
            "units": {
                "length": self.units.length,
                "force": self.units.force,
                "stress": self.units.stress,
            },
            "box": {
                "Lx": self.box.Lx,
                "Ly": self.box.Ly,
                **({"Lz": self.box.Lz} if self.box.Lz is not None else {}),
            },
            "materials": {
                name: {
                    "E": material.E,
                    "nu": material.nu,
                    "E_unit": self.units.stress,
                    "source_E": material.source_E,
                    "source_unit": material.source_unit,
                }
                for name, material in (
                    ("matrix", self.materials.matrix),
                    ("aggregate", self.materials.aggregate),
                )
            },
            "coarse_aggregate": dict(self.coarse_aggregate),
            "elongated_particles": {
                "enabled": self.elongated_particles.enabled,
                "definition": self.elongated_particles.definition,
                "threshold": self.elongated_particles.threshold,
                "aspect_ratio_range": list(
                    self.elongated_particles.aspect_ratio_range
                ),
                "basis": self.elongated_particles.basis,
                **dict(self.elongated_particles.fractions),
            },
            "gradations": {
                code: [
                    {
                        "minimum_diameter": size_bin.minimum_diameter,
                        "maximum_diameter": size_bin.maximum_diameter,
                        "fraction": size_bin.fraction,
                    }
                    for size_bin in bins
                ]
                for code, bins in self.gradations.items()
            },
            "scenarios": [
                {
                    "scenario_id": item.scenario_id,
                    "coarse_aggregate": item.coarse_aggregate_code,
                    "elongated_particles": item.elongated_code,
                }
                for item in self.scenarios
            ],
            "replicates": self.replicates,
            "sampling_policy": self.sampling_policy.value,
            "sampling_tolerance": self.sampling_tolerance,
            "topology_profile": self.topology_profile.value,
            "boundary_conditions": {
                "natural_mode": self.boundary_conditions.natural_mode,
                "default": {
                    axis: {"value": value.value, "type": value.type}
                    for axis, value in self.boundary_conditions.default.items()
                },
                "regions": [dict(region) for region in self.boundary_conditions.regions],
            },
            "shape_generation": dict(self.shape_generation),
            "placement": _thaw_json(self.placement),
            "decisions": dict(self.decisions),
        }


def load_config(path: str | Path) -> CampaignConfig:
    """Carga y valida estrictamente una configuración de campaña JSON UTF-8."""

    config_path = Path(path)
    try:
        contents = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read configuration {config_path}: {exc}") from exc
    try:
        raw = json.loads(contents)
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"invalid JSON in {config_path} at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc
    if not isinstance(raw, Mapping):
        raise ConfigError("configuration root must be a JSON object")
    return campaign_config_from_mapping(raw)


load_campaign_config = load_config


def campaign_config_from_mapping(raw: Mapping[str, Any]) -> CampaignConfig:
    allowed = {
        "dimension",
        "master_seed",
        "units",
        "box",
        "materials",
        "coarse_aggregate",
        "elongated_particles",
        "gradations",
        "scenarios",
        "replicates",
        "sampling_policy",
        "gradation_policy",
        "size_sampling_policy",
        "sampling_tolerance",
        "gradation_tolerance",
        "best_discrete_tolerance",
        "topology_profile",
        "boundary_conditions",
        "shape_generation",
        "placement",
        "decisions",
    }
    _reject_unknown(raw, allowed, "configuration")
    dimension = _required_int(raw, "dimension")
    master_seed = _required_int(raw, "master_seed")

    units_raw = _mapping(raw.get("units"), "units")
    _reject_unknown(units_raw, {"length", "force", "stress"}, "units")
    units = Units(
        length=_required_string(units_raw, "length"),
        force=_required_string(units_raw, "force"),
        stress=_required_string(units_raw, "stress"),
    )

    box_raw = _mapping(raw.get("box"), "box")
    _reject_unknown(box_raw, {"Lx", "Ly", "Lz"}, "box")
    box = Box(
        _required_number(box_raw, "Lx"),
        _required_number(box_raw, "Ly"),
        _optional_number(box_raw, "Lz"),
    )

    materials_raw = _mapping(raw.get("materials"), "materials")
    _reject_unknown(materials_raw, {"matrix", "aggregate"}, "materials")
    materials = Materials(
        matrix=_material_from_mapping(
            _mapping(materials_raw.get("matrix"), "materials.matrix"),
            units.stress,
            "materials.matrix",
        ),
        aggregate=_material_from_mapping(
            _mapping(materials_raw.get("aggregate"), "materials.aggregate"),
            units.stress,
            "materials.aggregate",
        ),
    )

    coarse_raw = raw.get("coarse_aggregate", CANONICAL_COARSE_AGGREGATE)
    coarse = _mapping(coarse_raw, "coarse_aggregate")

    elongated_raw = _mapping(
        raw.get("elongated_particles", {}), "elongated_particles"
    )
    elongated_allowed = {
        "enabled",
        "definition",
        "threshold",
        "aspect_ratio_range",
        "basis",
        *CANONICAL_ELONGATED_FRACTIONS.keys(),
        "fractions",
    }
    _reject_unknown(elongated_raw, elongated_allowed, "elongated_particles")
    enabled_value = elongated_raw.get("enabled")
    if enabled_value is None:
        has_explicit_fractions = "fractions" in elongated_raw or any(
            code in elongated_raw for code in CANONICAL_ELONGATED_FRACTIONS
        )
        enabled_value = has_explicit_fractions
    if not isinstance(enabled_value, bool):
        raise ConfigError("elongated_particles.enabled must be boolean")
    default_fractions = (
        CANONICAL_ELONGATED_FRACTIONS
        if enabled_value
        else NO_ELONGATED_FRACTIONS
    )
    fraction_source = elongated_raw.get("fractions")
    if fraction_source is None:
        fraction_source = {
            code: elongated_raw.get(code, value)
            for code, value in default_fractions.items()
        }
    aspect = elongated_raw.get("aspect_ratio_range", (3.05, 4.0))
    if not isinstance(aspect, Sequence) or isinstance(aspect, (str, bytes)):
        raise ConfigError("elongated_particles.aspect_ratio_range must be an array")
    elongated = ElongatedParticles(
        enabled=enabled_value,
        definition=elongated_raw.get("definition", "L_over_D"),
        threshold=elongated_raw.get("threshold", 3.0),
        aspect_ratio_range=tuple(aspect),
        basis=elongated_raw.get("basis", "particle_count"),
        fractions=_mapping(fraction_source, "elongated particle fractions"),
    )

    gradations = _parse_gradations(raw.get("gradations", CANONICAL_GRADATIONS))
    scenarios = _parse_scenarios(raw.get("scenarios", CANONICAL_SCENARIOS))

    policy_keys = [
        key
        for key in ("sampling_policy", "gradation_policy", "size_sampling_policy")
        if key in raw
    ]
    if len(policy_keys) != 1:
        raise ConfigError(
            "define exactly one explicit sampling policy using sampling_policy"
        )
    policy = raw[policy_keys[0]]

    tolerance_keys = [
        key
        for key in (
            "sampling_tolerance",
            "gradation_tolerance",
            "best_discrete_tolerance",
        )
        if key in raw
    ]
    if len(tolerance_keys) > 1:
        raise ConfigError("define at most one sampling tolerance")
    tolerance = raw[tolerance_keys[0]] if tolerance_keys else None

    boundary_raw = _mapping(
        raw.get("boundary_conditions", {}), "boundary_conditions"
    )
    _reject_unknown(
        boundary_raw,
        {"default", "regions", "natural_mode", "natural_kind"},
        "boundary_conditions",
    )
    axes = ("x", "y") if dimension == 2 else ("x", "y", "z")
    default_raw = boundary_raw.get(
        "default", {axis: {"value": 0.0, "type": 2} for axis in axes}
    )
    default_mapping = _mapping(default_raw, "boundary_conditions.default")
    default: dict[str, BoundaryValue] = {}
    for axis, value in default_mapping.items():
        item = _mapping(value, f"boundary_conditions.default.{axis}")
        _reject_unknown(item, {"value", "type"}, f"boundary_conditions.default.{axis}")
        default[axis] = BoundaryValue(
            value=_required_number(item, "value"), type=_required_int(item, "type")
        )
    regions_raw = boundary_raw.get("regions", ())
    if not isinstance(regions_raw, Sequence) or isinstance(regions_raw, (str, bytes)):
        raise ConfigError("boundary_conditions.regions must be an array")
    regions = tuple(
        _mapping(item, f"boundary_conditions.regions[{index}]")
        for index, item in enumerate(regions_raw)
    )

    shape_generation = _mapping(
        raw.get(
            "shape_generation",
            {
                "face_count_range": (5, 10),
                "minimum_feature_size": 1.0e-6,
                "radial_jitter": 0.08,
                "regular_aspect_ratio_range": (1.0, 1.35),
            },
        ),
        "shape_generation",
    )
    placement = _mapping(
        raw.get(
            "placement",
            {
                "max_attempts_per_particle": 2000,
                "max_restarts": 20,
                "clearance": 0.0,
                "tolerance": 1.0e-9,
                "relaxation_steps": 200,
            },
        ),
        "placement",
    )
    decisions = _mapping(raw.get("decisions", {}), "decisions")

    natural_mode_keys = [
        key for key in ("natural_mode", "natural_kind") if key in boundary_raw
    ]
    if len(natural_mode_keys) > 1:
        raise ConfigError("define only boundary_conditions.natural_mode")
    natural_mode = (
        boundary_raw[natural_mode_keys[0]] if natural_mode_keys else "nodal"
    )

    return CampaignConfig(
        dimension=dimension,
        master_seed=master_seed,
        units=units,
        box=box,
        materials=materials,
        coarse_aggregate=coarse,
        elongated_particles=elongated,
        gradations=gradations,
        scenarios=scenarios,
        replicates=raw.get("replicates", 3),
        sampling_policy=policy,
        sampling_tolerance=tolerance,
        topology_profile=raw.get("topology_profile", "single_matrix"),
        boundary_conditions=BoundaryConditions(
            default=default,
            regions=regions,
            natural_mode=natural_mode,
        ),
        shape_generation=shape_generation,
        placement=placement,
        decisions=decisions,
    )


def _material_from_mapping(
    raw: Mapping[str, Any], output_unit: str, context: str
) -> Material:
    _reject_unknown(
        raw, {"E", "nu", "E_unit", "source_E", "source_unit"}, context
    )
    source_value = raw.get("source_E", raw.get("E"))
    source_unit = raw.get("source_unit", raw.get("E_unit", output_unit))
    if not isinstance(source_unit, str):
        raise ConfigError(f"{context}.E_unit must be a string")
    converted = convert_elastic_modulus(source_value, source_unit, output_unit)
    if "source_E" in raw and "E" in raw:
        explicit_output = _required_number(raw, "E")
        if not math.isclose(explicit_output, converted, rel_tol=1.0e-12, abs_tol=0.0):
            raise ConfigError(f"{context}.E is inconsistent with source_E/source_unit")
    return Material(
        E=converted,
        nu=_required_number(raw, "nu"),
        source_E=source_value,
        source_unit=source_unit,
    )


def _parse_gradations(value: Any) -> Mapping[str, tuple[SizeBin, ...]]:
    if value is CANONICAL_GRADATIONS:
        return value
    raw = _mapping(value, "gradations")
    result: dict[str, tuple[SizeBin, ...]] = {}
    for code, rows in raw.items():
        if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
            raise ConfigError(f"gradations.{code} must be an array")
        parsed: list[SizeBin] = []
        for index, row in enumerate(rows):
            context = f"gradations.{code}[{index}]"
            if isinstance(row, SizeBin):
                parsed.append(row)
                continue
            item = _mapping(row, context)
            aliases = {
                "minimum_diameter",
                "maximum_diameter",
                "d_min",
                "d_max",
                "range",
                "fraction",
                "percentage",
                "percent",
            }
            _reject_unknown(item, aliases, context)
            if "range" in item:
                diameter_range = item["range"]
                if not isinstance(diameter_range, Sequence) or len(diameter_range) != 2:
                    raise ConfigError(f"{context}.range must contain two values")
                minimum, maximum = diameter_range
            else:
                minimum = item.get("minimum_diameter", item.get("d_min"))
                maximum = item.get("maximum_diameter", item.get("d_max"))
            fraction = item.get("fraction")
            if fraction is None:
                percentage = item.get("percentage", item.get("percent"))
                fraction = _finite_float(percentage, f"{context}.percentage") / 100.0
            parsed.append(SizeBin(minimum, maximum, fraction))
        result[str(code)] = tuple(parsed)
    return result


def _parse_scenarios(value: Any) -> tuple[Scenario, ...]:
    if value is CANONICAL_SCENARIOS:
        return value
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ConfigError("scenarios must be an array")
    result: list[Scenario] = []
    for index, row in enumerate(value):
        if isinstance(row, Scenario):
            result.append(row)
            continue
        context = f"scenarios[{index}]"
        item = _mapping(row, context)
        _reject_unknown(
            item,
            {
                "scenario_id",
                "id",
                "coarse_aggregate",
                "coarse_aggregate_code",
                "elongated_particles",
                "elongated_code",
            },
            context,
        )
        result.append(
            Scenario(
                scenario_id=item.get("scenario_id", item.get("id")),
                coarse_aggregate_code=item.get(
                    "coarse_aggregate", item.get("coarse_aggregate_code")
                ),
                elongated_code=item.get(
                    "elongated_particles", item.get("elongated_code")
                ),
            )
        )
    return tuple(result)


def _validated_gradations(
    value: Mapping[str, tuple[SizeBin, ...]],
) -> Mapping[str, tuple[SizeBin, ...]]:
    if set(value) != set(CANONICAL_GRADATIONS):
        raise ConfigError("gradations must define exactly G1, G2, G3 and G4")
    resolved: dict[str, tuple[SizeBin, ...]] = {}
    for code in CANONICAL_GRADATIONS:
        bins = tuple(value[code])
        if not math.isclose(
            math.fsum(item.fraction for item in bins),
            1.0,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ConfigError(f"gradation {code} fractions must sum exactly to 1")
        canonical = CANONICAL_GRADATIONS[code]
        if len(bins) != len(canonical) or any(
            not (
                math.isclose(item.minimum_diameter, expected.minimum_diameter)
                and math.isclose(item.maximum_diameter, expected.maximum_diameter)
                and math.isclose(item.fraction, expected.fraction, abs_tol=1.0e-12)
            )
            for item, expected in zip(bins, canonical)
        ):
            raise ConfigError(f"gradation {code} does not match the canonical table")
        resolved[code] = bins
    return MappingProxyType(resolved)


def _validated_canonical_fractions(
    value: Mapping[str, Any], canonical: Mapping[str, float], context: str
) -> Mapping[str, float]:
    if set(value) != set(canonical):
        raise ConfigError(f"{context} must define exactly {', '.join(canonical)}")
    resolved: dict[str, float] = {}
    for code, expected in canonical.items():
        actual = _finite_float(value[code], f"{context}.{code}")
        if not 0.0 <= actual < 1.0:
            raise ConfigError(f"{context}.{code} must be between 0 inclusive and 1 exclusive")
        if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1.0e-12):
            raise ConfigError(f"{context}.{code} must equal canonical value {expected}")
        resolved[code] = actual
    return MappingProxyType(resolved)


def _validated_shape_generation(
    value: Mapping[str, Any],
) -> Mapping[str, Any]:
    required = {"minimum_feature_size", "radial_jitter"}
    allowed = required | {
        "vertex_count",
        "face_count_range",
        "minimum_irregularity",
        "minimum_parallel_angle_degrees",
        "minimum_radial_separation_ratio",
        "regular_aspect_ratio_range",
        "polyhedron_strategy",
    }
    _reject_unknown(value, allowed, "shape_generation")
    if not required <= set(value):
        raise ConfigError(
            "shape_generation must define minimum_feature_size and radial_jitter"
        )
    selectors = {"vertex_count", "face_count_range"} & set(value)
    if len(selectors) != 1:
        raise ConfigError(
            "shape_generation must define exactly one of vertex_count or face_count_range"
        )
    vertex_count: int | None = None
    face_count_range: tuple[int, int] | None = None
    if "vertex_count" in value:
        vertex_count = value["vertex_count"]
        if (
            isinstance(vertex_count, bool)
            or not isinstance(vertex_count, int)
            or vertex_count < 4
        ):
            raise ConfigError("shape_generation.vertex_count must be an integer >= 4")
    else:
        raw_face_range = value["face_count_range"]
        if (
            not isinstance(raw_face_range, Sequence)
            or isinstance(raw_face_range, (str, bytes))
            or len(raw_face_range) != 2
            or any(
                isinstance(item, bool) or not isinstance(item, int)
                for item in raw_face_range
            )
        ):
            raise ConfigError(
                "shape_generation.face_count_range must contain two integers"
            )
        face_count_range = (raw_face_range[0], raw_face_range[1])
        if face_count_range[0] < 5 or face_count_range[1] < face_count_range[0]:
            raise ConfigError(
                "shape_generation.face_count_range must be ordered with a minimum of five"
            )
    minimum_feature_size = _positive_float(
        value["minimum_feature_size"], "shape_generation.minimum_feature_size"
    )
    radial_jitter = _finite_float(
        value["radial_jitter"], "shape_generation.radial_jitter"
    )
    if not 0.0 <= radial_jitter < 0.5:
        raise ConfigError("shape_generation.radial_jitter must be in [0, 0.5)")
    aspect_range = value.get("regular_aspect_ratio_range", (1.0, 1.35))
    if (
        not isinstance(aspect_range, Sequence)
        or isinstance(aspect_range, (str, bytes))
        or len(aspect_range) != 2
    ):
        raise ConfigError(
            "shape_generation.regular_aspect_ratio_range must contain two values"
        )
    aspect_lower = _finite_float(
        aspect_range[0], "shape_generation.regular_aspect_ratio_range[0]"
    )
    aspect_upper = _finite_float(
        aspect_range[1], "shape_generation.regular_aspect_ratio_range[1]"
    )
    if aspect_lower < 1.0 or aspect_upper < aspect_lower or aspect_upper > 3.0:
        raise ConfigError(
            "shape_generation.regular_aspect_ratio_range must be ordered within [1, 3]"
        )
    result: dict[str, Any] = {
        "minimum_feature_size": minimum_feature_size,
        "radial_jitter": radial_jitter,
        "regular_aspect_ratio_range": (aspect_lower, aspect_upper),
    }
    if "polyhedron_strategy" in value:
        strategy = value["polyhedron_strategy"]
        if strategy not in ("random_halfspaces", "compact_chamfered_cube"):
            raise ConfigError(
                "shape_generation.polyhedron_strategy must be "
                "random_halfspaces or compact_chamfered_cube"
            )
        result["polyhedron_strategy"] = strategy
    if "minimum_irregularity" in value:
        minimum_irregularity = _finite_float(
            value["minimum_irregularity"],
            "shape_generation.minimum_irregularity",
        )
        if minimum_irregularity < 0.0:
            raise ConfigError(
                "shape_generation.minimum_irregularity must be non-negative"
            )
        result["minimum_irregularity"] = minimum_irregularity
    if "minimum_parallel_angle_degrees" in value:
        minimum_parallel_angle = _finite_float(
            value["minimum_parallel_angle_degrees"],
            "shape_generation.minimum_parallel_angle_degrees",
        )
        if not 0.0 <= minimum_parallel_angle < 90.0:
            raise ConfigError(
                "shape_generation.minimum_parallel_angle_degrees must be in [0, 90)"
            )
        result["minimum_parallel_angle_degrees"] = minimum_parallel_angle
    if "minimum_radial_separation_ratio" in value:
        minimum_radial_separation = _finite_float(
            value["minimum_radial_separation_ratio"],
            "shape_generation.minimum_radial_separation_ratio",
        )
        if minimum_radial_separation < 0.0:
            raise ConfigError(
                "shape_generation.minimum_radial_separation_ratio must be non-negative"
            )
        result["minimum_radial_separation_ratio"] = minimum_radial_separation
    if vertex_count is not None:
        result["vertex_count"] = vertex_count
    else:
        result["face_count_range"] = face_count_range
    return MappingProxyType(result)


def _validated_placement(value: Mapping[str, Any]) -> Mapping[str, Any]:
    allowed = {
        "backend",
        "max_attempts_per_particle",
        "max_restarts",
        "clearance",
        "tolerance",
        "relaxation_steps",
        "blue_noise",
        "fire",
        "rotations",
        "rotation",
        "exact_finish",
        "exact",
        "pybullet_sqp_exact",
    }
    _reject_unknown(value, allowed, "placement")
    required = {
        "max_attempts_per_particle",
        "max_restarts",
        "clearance",
        "tolerance",
        "relaxation_steps",
    }
    if not required.issubset(value):
        raise ConfigError(
            "placement must define max_attempts_per_particle, max_restarts, "
            "clearance, tolerance and relaxation_steps"
        )
    backend = value.get("backend", "legacy_growth")
    if backend not in (
        "legacy_growth",
        "irregular_slot_2d",
        "blue_noise_fire",
        "pybullet_sqp_exact",
    ):
        raise ConfigError(
            "placement.backend must be 'legacy_growth', 'irregular_slot_2d', "
            "'blue_noise_fire' or 'pybullet_sqp_exact'"
        )
    if "rotation" in value and "rotations" in value:
        raise ConfigError("placement must define only one of rotation or rotations")
    if "exact" in value and "exact_finish" in value:
        raise ConfigError("placement must define only one of exact or exact_finish")
    integer_values: dict[str, int] = {}
    for field, minimum in (
        ("max_attempts_per_particle", 1),
        ("max_restarts", 0),
        ("relaxation_steps", 0),
    ):
        item = value[field]
        if isinstance(item, bool) or not isinstance(item, int) or item < minimum:
            raise ConfigError(f"placement.{field} must be an integer >= {minimum}")
        integer_values[field] = item
    clearance = _finite_float(value["clearance"], "placement.clearance")
    if clearance < 0.0:
        raise ConfigError("placement.clearance must be non-negative")
    tolerance = _positive_float(value["tolerance"], "placement.tolerance")
    result: dict[str, Any] = {
        "backend": backend,
        "max_attempts_per_particle": integer_values["max_attempts_per_particle"],
        "max_restarts": integer_values["max_restarts"],
        "clearance": clearance,
        "tolerance": tolerance,
        "relaxation_steps": integer_values["relaxation_steps"],
    }
    advanced_keys = (
        "blue_noise",
        "fire",
        "rotations",
        "rotation",
        "exact_finish",
        "exact",
    )
    advanced = {key: value[key] for key in advanced_keys if key in value}
    exact_pipeline = value.get("pybullet_sqp_exact")
    if backend in ("legacy_growth", "irregular_slot_2d") and exact_pipeline is not None:
        raise ConfigError(
            "placement.pybullet_sqp_exact requires "
            "placement.backend='pybullet_sqp_exact'"
        )
    if backend in ("legacy_growth", "irregular_slot_2d") and advanced:
        raise ConfigError(
            "blue-noise/FIRE settings require placement.backend='blue_noise_fire'"
        )
    if backend == "blue_noise_fire":
        if exact_pipeline is not None:
            raise ConfigError(
                "placement.pybullet_sqp_exact requires "
                "placement.backend='pybullet_sqp_exact'"
            )
        try:
            from .packing.base import BlueNoiseFireSettings

            resolved = asdict(BlueNoiseFireSettings.from_mapping(advanced))
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"invalid blue_noise_fire settings: {exc}") from exc
        result.update(
            {
                key: MappingProxyType(dict(settings))
                for key, settings in resolved.items()
            }
        )
    if backend == "pybullet_sqp_exact":
        if advanced:
            raise ConfigError(
                "placement.backend='pybullet_sqp_exact' cannot be mixed with "
                "blue_noise_fire options; put backend settings exclusively in "
                "placement.pybullet_sqp_exact"
            )
        if exact_pipeline is None:
            raise ConfigError(
                "placement.backend='pybullet_sqp_exact' requires "
                "placement.pybullet_sqp_exact"
            )
        try:
            from .packing.pybullet_sqp_exact import PyBulletSqpExactSettings

            resolved_exact = asdict(
                PyBulletSqpExactSettings.from_mapping(
                    _mapping(exact_pipeline, "placement.pybullet_sqp_exact")
                )
            )
        except ConfigError:
            raise
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"invalid pybullet_sqp_exact settings: {exc}") from exc
        result["pybullet_sqp_exact"] = _freeze_json(resolved_exact)
    return MappingProxyType(result)


def _validate_boundary_regions(
    regions: Sequence[Mapping[str, Any]], dimension: int
) -> None:
    axes = ("x", "y") if dimension == 2 else ("x", "y", "z")
    valid_regions = {
        f"{axis.upper()}{side}" for axis in axes for side in (0, 1)
    }
    allowed = {
        "region", "name", "component", "value", "type", "components", "conditions", *axes
    }
    for index, rule in enumerate(regions):
        context = f"boundary_conditions.regions[{index}]"
        _reject_unknown(rule, allowed, context)
        region = rule.get("region", rule.get("name"))
        if region not in valid_regions:
            raise ConfigError(
                f"{context} must name one of {', '.join(sorted(valid_regions))}"
            )
        nested = rule.get("components", rule.get("conditions"))
        sources: Mapping[str, Any]
        if nested is not None:
            sources = _mapping(nested, f"{context}.components")
            _reject_unknown(sources, set(axes), f"{context}.components")
        else:
            sources = rule
        declared = 0
        component = rule.get("component")
        if component is not None:
            if component not in axes:
                raise ConfigError(f"{context}.component is invalid for {dimension}D")
            BoundaryValue(
                value=_required_number(rule, "value"),
                type=_required_int(rule, "type"),
            )
            declared += 1
        for axis in axes:
            if axis not in sources:
                continue
            item = _mapping(sources[axis], f"{context}.{axis}")
            _reject_unknown(item, {"value", "type"}, f"{context}.{axis}")
            BoundaryValue(
                value=_required_number(item, "value"),
                type=_required_int(item, "type"),
            )
            declared += 1
        if declared == 0:
            raise ConfigError(f"{context} defines no component conditions")


def _resolved_decisions(
    config: CampaignConfig, supplied: Mapping[str, Any]
) -> Mapping[str, Any]:
    allowed = {f"D{index}" for index in range(1, 13)}
    _reject_unknown(supplied, allowed, "decisions")
    defaults: dict[str, Any] = {
        "D1": (
            f"explicit_generation_Lz_mm={config.box.Lz:.17g}"
            if config.dimension == 2
            and SamplingPolicy(config.sampling_policy)
            is SamplingPolicy.STEREOLOGICAL_SECTION
            else (
                "not_applicable_for_2d"
                if config.dimension == 2
                else f"explicit_Lz_mm={config.box.Lz:.17g}"
            )
        ),
        "D2": (
            config.elongated_particles.basis
            if config.elongated_particles.enabled
            else "disabled_no_elongated_particles"
        ),
        "D3": (
            config.elongated_particles.aspect_ratio_range[1]
            if config.elongated_particles.enabled
            else float(
                config.shape_generation.get(
                    "regular_aspect_ratio_range", (1.0, 1.35)
                )[1]
            )
        ),
        "D4": "equivalent_diameter_mm",
        "D5": TopologyProfile(config.topology_profile).value,
        "D6": "node_id_0_loop_separator",
        "D7": "signed_edge_and_face_ids_exported",
        "D8": config.boundary_conditions.natural_mode,
        "D9": (
            "provisional_all_dofs_natural_zero"
            if not config.boundary_conditions.regions
            and all(
                value.type == 2 and value.value == 0.0
                for value in config.boundary_conditions.default.values()
            )
            else "explicit_boundary_conditions_in_config"
        ),
        "D10": "normalize_fourth_rows_to_G4",
        "D11": "72_cases_per_selected_dimension",
        "D12": SamplingPolicy(config.sampling_policy).value,
    }
    for decision, value in supplied.items():
        if value != defaults[decision]:
            raise ConfigError(
                f"decisions.{decision}={value!r} conflicts with the resolved value "
                f"{defaults[decision]!r}"
            )
    return MappingProxyType(defaults)


def _mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{context} must be an object")
    return value


def _reject_unknown(raw: Mapping[str, Any], allowed: set[str], context: str) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ConfigError(f"unknown field(s) in {context}: {', '.join(unknown)}")


def _required_string(raw: Mapping[str, Any], field: str) -> str:
    value = raw.get(field)
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{field} must be a non-empty string")
    return value


def _required_int(raw: Mapping[str, Any], field: str) -> int:
    value = raw.get(field)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{field} must be an integer")
    return value


def _required_number(raw: Mapping[str, Any], field: str) -> float:
    if field not in raw:
        raise ConfigError(f"missing required field {field}")
    return _finite_float(raw[field], field)


def _optional_number(raw: Mapping[str, Any], field: str) -> float | None:
    if field not in raw:
        return None
    return _finite_float(raw[field], field)


__all__ = [
    "BoundaryConditions",
    "BoundaryValue",
    "Box",
    "CANONICAL_COARSE_AGGREGATE",
    "CANONICAL_ELONGATED_FRACTIONS",
    "CANONICAL_GRADATIONS",
    "CANONICAL_SCENARIOS",
    "CampaignConfig",
    "ConfigError",
    "DEFAULT_COARSE_AGGREGATE",
    "DEFAULT_ELONGATED_FRACTIONS",
    "DEFAULT_GRADATIONS",
    "DEFAULT_SCENARIOS",
    "ElongatedParticles",
    "ExternalPostprocessConfigError",
    "Material",
    "Materials",
    "NO_ELONGATED_FRACTIONS",
    "SamplingPolicy",
    "Scenario",
    "SizeBin",
    "TopologyProfile",
    "Units",
    "campaign_config_from_mapping",
    "convert_elastic_modulus",
    "load_campaign_config",
    "load_config",
]
