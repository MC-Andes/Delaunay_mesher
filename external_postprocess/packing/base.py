"""Contratos compartidos y configuración validada para motores de empaquetamiento.

El contrato público utiliza deliberadamente los tipos históricos
``PlacementResult`` y ``PlacementSettings``. La configuración propia de cada
algoritmo reside aquí, de modo que se pueda seleccionar un motor sin cambiar
el flujo de topología y exportación.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
from numbers import Integral, Real
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from ..placement import PlacementResult, PlacementSettings
from ..shape_generation import ConvexParticle


def _integer(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


@dataclass(frozen=True)
class BlueNoiseSettings:
    initial_radius_scale: float = 0.55
    growth_steps: int = 24
    relaxation_steps_per_growth: int = 32
    final_relaxation_steps: int = 160
    candidate_count: int = 32
    max_displacement_fraction: float = 0.18
    overlap_tolerance: float = 1.0e-9

    def __post_init__(self) -> None:
        initial_radius_scale = _finite(self.initial_radius_scale, "initial_radius_scale")
        max_displacement_fraction = _finite(
            self.max_displacement_fraction, "max_displacement_fraction"
        )
        overlap_tolerance = _finite(self.overlap_tolerance, "overlap_tolerance")
        growth_steps = _integer(self.growth_steps, "growth_steps", 1)
        relaxation_steps = _integer(
            self.relaxation_steps_per_growth, "relaxation_steps_per_growth", 0
        )
        final_steps = _integer(
            self.final_relaxation_steps, "final_relaxation_steps", 0
        )
        candidate_count = _integer(self.candidate_count, "candidate_count", 1)
        if not 0.0 < initial_radius_scale <= 1.0:
            raise ValueError("initial_radius_scale must be in (0, 1]")
        if max_displacement_fraction <= 0.0 or overlap_tolerance < 0.0:
            raise ValueError("blue-noise displacement and tolerance must be non-negative")
        object.__setattr__(self, "initial_radius_scale", initial_radius_scale)
        object.__setattr__(self, "growth_steps", growth_steps)
        object.__setattr__(self, "relaxation_steps_per_growth", relaxation_steps)
        object.__setattr__(self, "final_relaxation_steps", final_steps)
        object.__setattr__(self, "candidate_count", candidate_count)
        object.__setattr__(self, "max_displacement_fraction", max_displacement_fraction)
        object.__setattr__(self, "overlap_tolerance", overlap_tolerance)


@dataclass(frozen=True)
class RotationSettings:
    plateau_window: int = 40
    plateau_relative_improvement: float = 0.01
    candidate_count: int = 12
    initial_angle: float = 0.04
    minimum_angle: float = 0.0025
    energy_tolerance: float = 1.0e-14

    def __post_init__(self) -> None:
        plateau_window = _integer(self.plateau_window, "plateau_window", 2)
        candidate_count = _integer(self.candidate_count, "candidate_count", 1)
        improvement = _finite(
            self.plateau_relative_improvement, "plateau_relative_improvement"
        )
        initial_angle = _finite(self.initial_angle, "initial_angle")
        minimum_angle = _finite(self.minimum_angle, "minimum_angle")
        energy_tolerance = _finite(self.energy_tolerance, "energy_tolerance")
        if not 0.0 <= improvement < 1.0:
            raise ValueError("plateau_relative_improvement must be in [0, 1)")
        if initial_angle <= 0.0 or not 0.0 < minimum_angle <= initial_angle:
            raise ValueError("rotation angles must be positive and ordered")
        if energy_tolerance < 0.0:
            raise ValueError("rotation energy_tolerance cannot be negative")
        object.__setattr__(self, "plateau_window", plateau_window)
        object.__setattr__(self, "candidate_count", candidate_count)
        object.__setattr__(self, "plateau_relative_improvement", improvement)
        object.__setattr__(self, "initial_angle", initial_angle)
        object.__setattr__(self, "minimum_angle", minimum_angle)
        object.__setattr__(self, "energy_tolerance", energy_tolerance)


@dataclass(frozen=True)
class FireSettings:
    max_steps: int = 3_000
    dt_initial: float = 0.02
    dt_max: float = 0.25
    dt_min_fraction: float = 0.02
    alpha_initial: float = 0.1
    f_inc: float = 1.1
    f_dec: float = 0.5
    f_alpha: float = 0.99
    positive_steps_before_growth: int = 5
    max_displacement_fraction: float = 0.06
    switch_contact_fraction: float = 0.05
    switch_energy_fraction: float = 0.05
    switch_max_penetration_fraction: float = 0.10
    stiffness: float = 1.0
    mobility_ratio_limit: float = 40.0
    angular_mobility_ratio_limit: float = 40.0
    max_rotation_per_step: float = 0.04
    trace_interval: int = 10

    def __post_init__(self) -> None:
        max_steps = _integer(self.max_steps, "max_steps", 0)
        positive_steps = _integer(
            self.positive_steps_before_growth, "positive_steps_before_growth", 0
        )
        trace_interval = _integer(self.trace_interval, "trace_interval", 1)
        values = {
            name: _finite(getattr(self, name), name)
            for name in (
                "dt_initial",
                "dt_max",
                "dt_min_fraction",
                "alpha_initial",
                "f_inc",
                "f_dec",
                "f_alpha",
                "max_displacement_fraction",
                "switch_contact_fraction",
                "switch_energy_fraction",
                "switch_max_penetration_fraction",
                "stiffness",
                "mobility_ratio_limit",
                "angular_mobility_ratio_limit",
                "max_rotation_per_step",
            )
        }
        if values["dt_initial"] <= 0.0 or values["dt_max"] < values["dt_initial"]:
            raise ValueError("FIRE time steps must be positive and ordered")
        if not 0.0 < values["dt_min_fraction"] <= 1.0:
            raise ValueError("dt_min_fraction must be in (0, 1]")
        if not 0.0 < values["alpha_initial"] <= 1.0:
            raise ValueError("alpha_initial must be in (0, 1]")
        if values["f_inc"] <= 1.0 or not 0.0 < values["f_dec"] < 1.0:
            raise ValueError("FIRE growth/decay factors are invalid")
        if not 0.0 < values["f_alpha"] <= 1.0:
            raise ValueError("f_alpha must be in (0, 1]")
        if values["max_displacement_fraction"] <= 0.0:
            raise ValueError("max_displacement_fraction must be positive")
        if not all(
            0.0 <= values[name] <= 1.0
            for name in (
                "switch_contact_fraction",
                "switch_energy_fraction",
                "switch_max_penetration_fraction",
            )
        ):
            raise ValueError("FIRE switch fractions must be in [0, 1]")
        if (
            values["stiffness"] <= 0.0
            or values["mobility_ratio_limit"] < 1.0
            or values["angular_mobility_ratio_limit"] < 1.0
        ):
            raise ValueError("FIRE stiffness/mobility limit is invalid")
        if not 0.0 < values["max_rotation_per_step"] <= math.pi:
            raise ValueError("max_rotation_per_step must be in (0, pi]")
        object.__setattr__(self, "max_steps", max_steps)
        object.__setattr__(self, "positive_steps_before_growth", positive_steps)
        object.__setattr__(self, "trace_interval", trace_interval)
        for name, value in values.items():
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class ExactFinishSettings:
    max_sweeps: int = 1_000
    plateau_window: int = 24
    projection_overshoot: float = 0.02
    max_local_contacts: int = 16
    reinsertion_candidates: int = 64
    reinsertion_radius_diameters: float = 4.0
    trace_interval: int = 5

    def __post_init__(self) -> None:
        max_sweeps = _integer(self.max_sweeps, "max_sweeps", 0)
        plateau_window = _integer(self.plateau_window, "plateau_window", 2)
        max_local_contacts = _integer(
            self.max_local_contacts, "max_local_contacts", 0
        )
        reinsertion_candidates = _integer(
            self.reinsertion_candidates, "reinsertion_candidates", 0
        )
        trace_interval = _integer(self.trace_interval, "trace_interval", 1)
        projection_overshoot = _finite(
            self.projection_overshoot, "projection_overshoot"
        )
        reinsertion_radius = _finite(
            self.reinsertion_radius_diameters, "reinsertion_radius_diameters"
        )
        if projection_overshoot < 0.0:
            raise ValueError("projection_overshoot cannot be negative")
        if reinsertion_radius <= 0.0:
            raise ValueError("exact-finish radius/trace interval is invalid")
        object.__setattr__(self, "max_sweeps", max_sweeps)
        object.__setattr__(self, "plateau_window", plateau_window)
        object.__setattr__(self, "max_local_contacts", max_local_contacts)
        object.__setattr__(self, "reinsertion_candidates", reinsertion_candidates)
        object.__setattr__(self, "trace_interval", trace_interval)
        object.__setattr__(self, "projection_overshoot", projection_overshoot)
        object.__setattr__(self, "reinsertion_radius_diameters", reinsertion_radius)


def _build_nested(cls: type, value: Any) -> Any:
    if isinstance(value, cls):
        return value
    if isinstance(value, Mapping):
        allowed = {item.name for item in fields(cls)}
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError(f"unknown {cls.__name__} settings: {', '.join(unknown)}")
        return cls(**dict(value))
    raise TypeError(f"expected {cls.__name__} or a mapping")


@dataclass(frozen=True)
class BlueNoiseFireSettings:
    blue_noise: BlueNoiseSettings = BlueNoiseSettings()
    fire: FireSettings = FireSettings()
    rotations: RotationSettings = RotationSettings()
    exact_finish: ExactFinishSettings = ExactFinishSettings()

    def __post_init__(self) -> None:
        object.__setattr__(self, "blue_noise", _build_nested(BlueNoiseSettings, self.blue_noise))
        object.__setattr__(self, "fire", _build_nested(FireSettings, self.fire))
        object.__setattr__(self, "rotations", _build_nested(RotationSettings, self.rotations))
        object.__setattr__(self, "exact_finish", _build_nested(ExactFinishSettings, self.exact_finish))

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None = None) -> "BlueNoiseFireSettings":
        if not values:
            return cls()
        aliases = {"rotation": "rotations", "exact": "exact_finish"}
        normalized: dict[str, Any] = {}
        for key, value in values.items():
            canonical = aliases.get(key, key)
            if canonical in normalized:
                raise ValueError(
                    f"duplicate BlueNoiseFireSettings section: {canonical}"
                )
            normalized[canonical] = value
        allowed = {item.name for item in fields(cls)}
        unknown = sorted(set(normalized) - allowed)
        if unknown:
            raise ValueError(f"unknown BlueNoiseFireSettings: {', '.join(unknown)}")
        return cls(**normalized)


@runtime_checkable
class PackingBackend(Protocol):
    """Interfaz común implementada por todos los motores de empaquetamiento."""

    name: str

    def solve(
        self,
        particles: Sequence[ConvexParticle],
        box: Any,
        seed: int,
        settings: PlacementSettings,
    ) -> PlacementResult:
        ...


def box_bounds(box: Any, dimension: int) -> tuple[np.ndarray, np.ndarray]:
    """Normaliza las representaciones válidas de la caja sin usar API privadas."""

    if isinstance(box, Mapping):
        names = ("Lx", "Ly", "Lz")[:dimension]
        if all(name in box for name in names):
            lower = np.zeros(dimension, dtype=float)
            upper = np.asarray([box[name] for name in names], dtype=float)
        elif "lower" in box and "upper" in box:
            lower = np.asarray(box["lower"], dtype=float)
            upper = np.asarray(box["upper"], dtype=float)
        else:
            raise ValueError("box mapping requires Lx/Ly[/Lz] or lower/upper")
    elif all(hasattr(box, name) for name in ("Lx", "Ly")[:dimension]):
        names = ("Lx", "Ly", "Lz")[:dimension]
        if not all(hasattr(box, name) for name in names):
            raise ValueError("box does not provide all required dimensions")
        lower = np.zeros(dimension, dtype=float)
        upper = np.asarray([getattr(box, name) for name in names], dtype=float)
    else:
        values = np.asarray(box, dtype=float)
        if values.shape == (dimension,):
            lower = np.zeros(dimension, dtype=float)
            upper = values
        elif values.shape == (2, dimension):
            lower, upper = values
        else:
            raise ValueError("box must be lengths or a (lower, upper) pair")
    if lower.shape != (dimension,) or upper.shape != (dimension,):
        raise ValueError("box dimension does not match particle dimension")
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
        raise ValueError("box bounds must be finite")
    if np.any(upper <= lower):
        raise ValueError("box upper bounds must exceed lower bounds")
    return np.array(lower, copy=True), np.array(upper, copy=True)


__all__ = [
    "BlueNoiseFireSettings",
    "BlueNoiseSettings",
    "ExactFinishSettings",
    "FireSettings",
    "PackingBackend",
    "RotationSettings",
    "box_bounds",
]
