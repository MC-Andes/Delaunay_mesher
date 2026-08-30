"""Adaptador compatible con el flujo existente de colocación por crecimiento y proyección."""

from __future__ import annotations

from typing import Any, Sequence

from ..placement import PlacementResult, PlacementSettings, place_shapes
from ..shape_generation import ConvexParticle


class LegacyGrowthBackend:
    name = "legacy_growth"

    def __init__(self, **overrides: Any) -> None:
        if overrides:
            unknown = ", ".join(sorted(overrides))
            raise ValueError(f"legacy_growth has no backend-specific settings: {unknown}")

    def solve(
        self,
        particles: Sequence[ConvexParticle],
        box: Any,
        seed: int,
        settings: PlacementSettings | None = None,
    ) -> PlacementResult:
        result = place_shapes(particles, box, rng=int(seed), settings=settings)
        report = dict(result.report)
        report.setdefault("backend", self.name)
        report.setdefault("seed", int(seed))
        return PlacementResult(result.particles, report)


__all__ = ["LegacyGrowthBackend"]
