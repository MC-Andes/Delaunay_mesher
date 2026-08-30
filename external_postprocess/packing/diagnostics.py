"""Diagnóstico determinista en memoria y en JSON/CSV para los solucionadores."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field, is_dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


def json_safe(value: Any) -> Any:
    """Convierte recursivamente valores NumPy y dataclass en valores JSON estables."""

    if is_dataclass(value):
        return json_safe(asdict(value))
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


@dataclass(frozen=True)
class StepMetrics:
    phase: str
    step: int
    contact_count: int
    energy: float
    maximum_penetration: float
    maximum_force: float = 0.0
    maximum_torque: float = 0.0
    dt: float | None = None
    alpha: float | None = None
    power: float | None = None
    fire_resets: int = 0
    accepted_rotations: int = 0
    wall_contacts: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        numeric = (
            self.energy,
            self.maximum_penetration,
            self.maximum_force,
            self.maximum_torque,
        )
        if self.step < 0 or self.contact_count < 0 or self.wall_contacts < 0:
            raise ValueError("diagnostic counts cannot be negative")
        if not all(np.isfinite(value) and value >= 0.0 for value in numeric):
            raise ValueError("diagnostic magnitudes must be finite and non-negative")

    def as_record(self) -> dict[str, Any]:
        record = {
            "phase": self.phase,
            "step": self.step,
            "contact_count": self.contact_count,
            "wall_contacts": self.wall_contacts,
            "energy": self.energy,
            "maximum_penetration": self.maximum_penetration,
            "maximum_force": self.maximum_force,
            "maximum_torque": self.maximum_torque,
            "dt": self.dt,
            "alpha": self.alpha,
            "power": self.power,
            "fire_resets": self.fire_resets,
            "accepted_rotations": self.accepted_rotations,
        }
        record.update({str(key): json_safe(value) for key, value in self.metadata.items()})
        return record


class DiagnosticTrace:
    """Traza de solo anexado, con serialización estable y resúmenes compactos."""

    def __init__(self, records: Iterable[StepMetrics] = ()) -> None:
        self._records = list(records)

    @property
    def records(self) -> tuple[StepMetrics, ...]:
        return tuple(self._records)

    def append(self, metrics: StepMetrics) -> None:
        if not isinstance(metrics, StepMetrics):
            raise TypeError("DiagnosticTrace accepts StepMetrics values")
        self._records.append(metrics)

    def extend(self, other: "DiagnosticTrace" | Iterable[StepMetrics]) -> None:
        values = other.records if isinstance(other, DiagnosticTrace) else other
        for item in values:
            self.append(item)

    def as_list(self) -> list[dict[str, Any]]:
        return [item.as_record() for item in self._records]

    def summary(self) -> dict[str, Any]:
        if not self._records:
            return {"record_count": 0, "phases": [], "final": None}
        phases = list(dict.fromkeys(item.phase for item in self._records))
        return {
            "record_count": len(self._records),
            "phases": phases,
            "initial": self._records[0].as_record(),
            "final": self._records[-1].as_record(),
            "minimum_energy": min(item.energy for item in self._records),
            "minimum_contact_count": min(item.contact_count for item in self._records),
            "minimum_maximum_penetration": min(
                item.maximum_penetration for item in self._records
            ),
        }


@dataclass(frozen=True)
class JointProgressAssessment:
    """Evalúa los extremos de una ventana de contactos, energía y profundidad."""

    plateau: bool
    improved: bool
    reason: str
    first: tuple[int, float, float]
    last: tuple[int, float, float]
    material_improvements: tuple[str, ...] = ()
    excessive_regressions: tuple[str, ...] = ()


def _joint_metric(value: Any) -> tuple[int, float, float]:
    if isinstance(value, StepMetrics):
        result = (value.contact_count, value.energy, value.maximum_penetration)
    elif isinstance(value, Mapping):
        result = (
            value["contact_count"],
            value["energy"],
            value["maximum_penetration"],
        )
    else:
        try:
            result = tuple(value)
        except TypeError as exc:
            raise TypeError("joint metric must be a StepMetrics, mapping, or triple") from exc
        if len(result) != 3:
            raise ValueError("joint metric must contain contact, energy, and penetration")
    contacts, energy, penetration = result
    if isinstance(contacts, bool) or not isinstance(contacts, (int, np.integer)):
        raise ValueError("joint contact count must be an integer")
    normalized = (int(contacts), float(energy), float(penetration))
    if normalized[0] < 0 or not all(
        math.isfinite(item) and item >= 0.0 for item in normalized[1:]
    ):
        raise ValueError("joint metrics must be finite and non-negative")
    return normalized


def assess_joint_progress(
    history: Sequence[Any],
    *,
    window: int,
    relative_improvement: float,
    regression_tolerance: float | None = None,
) -> JointProgressAssessment:
    """Detecta una meseta sin permitir que una métrica oculte la regresión de otra.

    Una ventana mejora cuando al menos una métrica extrema disminuye de forma
    apreciable y ninguna de las otras dos retrocede más allá de la banda
    relativa configurada. Los cambios del número de contactos son discretos:
    eliminar uno siempre es significativo y añadir uno se tolera como una
    fluctuación numérica transitoria.
    """

    if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 2:
        raise ValueError("window must be an integer >= 2")
    threshold = float(relative_improvement)
    regression = threshold if regression_tolerance is None else float(regression_tolerance)
    if not math.isfinite(threshold) or not 0.0 <= threshold < 1.0:
        raise ValueError("relative_improvement must be in [0, 1)")
    if not math.isfinite(regression) or regression < 0.0:
        raise ValueError("regression_tolerance must be finite and non-negative")
    if len(history) < window:
        empty = (0, 0.0, 0.0)
        return JointProgressAssessment(
            False,
            False,
            "insufficient_history",
            empty,
            empty,
        )

    first = _joint_metric(history[-window])
    last = _joint_metric(history[-1])
    names = ("contact_count", "energy", "maximum_penetration")
    material: list[str] = []
    regressions: list[str] = []

    required_contact_drop = max(1, int(math.ceil(first[0] * threshold)))
    if first[0] - last[0] >= required_contact_drop:
        material.append(names[0])
    allowed_contact_increase = max(1, int(math.ceil(first[0] * regression)))
    if last[0] - first[0] > allowed_contact_increase:
        regressions.append(names[0])

    absolute_floor = 64.0 * np.finfo(float).eps
    for index, name in ((1, names[1]), (2, names[2])):
        start = first[index]
        finish = last[index]
        required_drop = max(absolute_floor, start * threshold)
        if start - finish >= required_drop:
            material.append(name)
        allowed_increase = max(absolute_floor, start * regression)
        if finish - start > allowed_increase:
            regressions.append(name)

    # Crear contactos puede ser inocuo si una superposición profunda se separa
    # en varias mucho menores. Es una fluctuación de diagnóstico, no un bloqueo,
    # cuando alguna métrica continua de penetración mejora de forma apreciable.
    # Una regresión en energía o profundidad máxima sí bloquea, porque indica
    # que el estado de superposición blanda realmente empeoró.
    blocking_regressions = [name for name in regressions if name != names[0]]
    continuous_progress = any(name in material for name in names[1:])
    improved = bool(material) and not blocking_regressions
    if names[0] in regressions and not continuous_progress:
        improved = False
    if blocking_regressions:
        reason = "joint_plateau:excessive_regression:" + ",".join(regressions)
    elif improved:
        reason = "joint_progress:" + ",".join(material)
        if names[0] in regressions:
            reason += ";contact_churn"
    elif regressions:
        reason = "joint_plateau:excessive_regression:" + ",".join(regressions)
    else:
        reason = "joint_plateau:no_material_improvement"
    return JointProgressAssessment(
        plateau=not improved,
        improved=improved,
        reason=reason,
        first=first,
        last=last,
        material_improvements=tuple(material),
        excessive_regressions=tuple(regressions),
    )


def joint_plateau_detected(
    history: Sequence[Any],
    *,
    window: int,
    relative_improvement: float,
    regression_tolerance: float | None = None,
) -> bool:
    """Predicado auxiliar para :func:`assess_joint_progress`."""

    return assess_joint_progress(
        history,
        window=window,
        relative_improvement=relative_improvement,
        regression_tolerance=regression_tolerance,
    ).plateau


def write_trace_json(path: str | Path, trace: DiagnosticTrace, **metadata: Any) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": json_safe(metadata),
        "summary": trace.summary(),
        "steps": trace.as_list(),
    }
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return destination


def write_trace_csv(path: str | Path, trace: DiagnosticTrace) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = trace.as_list()
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                    for key, value in row.items()
                }
            )
    return destination


__all__ = [
    "DiagnosticTrace",
    "JointProgressAssessment",
    "StepMetrics",
    "assess_joint_progress",
    "joint_plateau_detected",
    "json_safe",
    "write_trace_csv",
    "write_trace_json",
]
