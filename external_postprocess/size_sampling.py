"""Muestreo reproducible y acotado de tamaños para la campaña externa."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Hashable, Iterable, Sequence

from .campaign import CaseSpec, derive_case_seed, derive_subseed
from .config import CampaignConfig, SamplingPolicy, SizeBin


class SizeSamplingError(ValueError):
    """Error base del muestreador de tamaños."""


class DiscreteFeasibilityError(SizeSamplingError):
    """Indica que la reproducción discreta exacta del objetivo es imposible."""


class SamplingToleranceError(SizeSamplingError):
    """Indica que la mejor solución discreta supera el error autorizado."""


class StereologicalSectionError(SizeSamplingError):
    """Indica que se pidió una sección estereológica sin geometría 3D."""


@dataclass(frozen=True)
class CountInterval:
    minimum_count: int
    maximum_count: int

    @property
    def feasible(self) -> bool:
        return self.minimum_count <= self.maximum_count

    def __iter__(self):
        yield self.minimum_count
        yield self.maximum_count

    @property
    def n_min(self) -> int:
        return self.minimum_count

    @property
    def n_max(self) -> int:
        return self.maximum_count


@dataclass(frozen=True)
class DiscreteChoice:
    count: int
    achieved_measure: float
    absolute_error: float


@dataclass(frozen=True)
class SizeBinReport:
    class_id: int
    size_bin: str
    minimum_diameter: float
    maximum_diameter: float
    fraction: float
    target_measure: float
    achieved_measure: float
    absolute_error: float
    count: int
    feasible_count_minimum: int
    feasible_count_maximum: int
    exact_discrete_feasible: bool


@dataclass(frozen=True)
class SampledInclusion:
    particle_id: int
    class_id: int
    size_bin: str
    diameter: float
    target_measure: float
    elongated: bool
    target_aspect_ratio: float | None
    placement_order: int

    @property
    def diameter_mm(self) -> float:
        return self.diameter


@dataclass(frozen=True)
class SampleReport:
    case_id: str
    policy: str
    dimension: int
    target_measure: float
    achieved_measure: float
    relative_error: float
    gradation_normalized_absolute_error: float
    target_elongated_fraction: float
    achieved_elongated_fraction: float
    bin_reports: tuple[SizeBinReport, ...]


@dataclass(frozen=True)
class SampleResult:
    inclusions: tuple[SampledInclusion, ...]
    report: SampleReport


def particle_measure_from_diameter(diameter: float, dimension: int) -> float:
    diameter = _positive_float(diameter, "diameter")
    _validate_dimension(dimension)
    if dimension == 2:
        return math.pi * diameter**2 / 4.0
    return math.pi * diameter**3 / 6.0


equivalent_measure = particle_measure_from_diameter


def diameter_from_particle_measure(measure: float, dimension: int) -> float:
    measure = _positive_float(measure, "particle measure")
    _validate_dimension(dimension)
    if dimension == 2:
        return math.sqrt(4.0 * measure / math.pi)
    return (6.0 * measure / math.pi) ** (1.0 / 3.0)


equivalent_diameter_from_measure = diameter_from_particle_measure


def feasible_count_interval(
    target_measure: float,
    minimum_diameter: float,
    maximum_diameter: float,
    dimension: int,
) -> CountInterval:
    """Devuelve el intervalo entero inclusivo para una reproducción exacta."""

    target = _positive_float(target_measure, "target_measure")
    minimum = _positive_float(minimum_diameter, "minimum_diameter")
    maximum = _positive_float(maximum_diameter, "maximum_diameter")
    _validate_dimension(dimension)
    if minimum >= maximum:
        raise SizeSamplingError("minimum_diameter must be smaller than maximum_diameter")
    minimum_measure = particle_measure_from_diameter(minimum, dimension)
    maximum_measure = particle_measure_from_diameter(maximum, dimension)
    return CountInterval(
        _stable_ceil(target / maximum_measure),
        _stable_floor(target / minimum_measure),
    )


def expected_uniform_diameter_measure(
    minimum_diameter: float, maximum_diameter: float, dimension: int
) -> float:
    """Calcula la medida esperada si el diámetro tiene distribución uniforme."""

    minimum = _positive_float(minimum_diameter, "minimum_diameter")
    maximum = _positive_float(maximum_diameter, "maximum_diameter")
    _validate_dimension(dimension)
    if minimum >= maximum:
        raise SizeSamplingError("minimum_diameter must be smaller than maximum_diameter")
    expected_power = (
        maximum ** (dimension + 1) - minimum ** (dimension + 1)
    ) / ((dimension + 1) * (maximum - minimum))
    coefficient = math.pi / (4.0 if dimension == 2 else 6.0)
    return coefficient * expected_power


def choose_exact_count(
    target_measure: float,
    minimum_diameter: float,
    maximum_diameter: float,
    dimension: int,
) -> int:
    interval = feasible_count_interval(
        target_measure, minimum_diameter, maximum_diameter, dimension
    )
    if not interval.feasible:
        raise DiscreteFeasibilityError(
            _infeasible_message(
                target_measure,
                minimum_diameter,
                maximum_diameter,
                dimension,
                interval,
            )
        )
    expected_count = target_measure / expected_uniform_diameter_measure(
        minimum_diameter, maximum_diameter, dimension
    )
    nearest = math.floor(expected_count + 0.5)
    return min(interval.maximum_count, max(interval.minimum_count, nearest))


def best_discrete_choice(
    target_measure: float,
    minimum_diameter: float,
    maximum_diameter: float,
    dimension: int,
) -> DiscreteChoice:
    """Busca la medida más cercana alcanzable con partículas acotadas."""

    target = _positive_float(target_measure, "target_measure")
    minimum = _positive_float(minimum_diameter, "minimum_diameter")
    maximum = _positive_float(maximum_diameter, "maximum_diameter")
    _validate_dimension(dimension)
    if minimum >= maximum:
        raise SizeSamplingError("minimum_diameter must be smaller than maximum_diameter")
    interval = feasible_count_interval(target, minimum, maximum, dimension)
    if interval.feasible:
        return DiscreteChoice(
            choose_exact_count(target, minimum, maximum, dimension), target, 0.0
        )

    minimum_measure = particle_measure_from_diameter(minimum, dimension)
    maximum_measure = particle_measure_from_diameter(maximum, dimension)
    expected_count = target / expected_uniform_diameter_measure(
        minimum, maximum, dimension
    )
    candidates = {0, 1}
    for ratio in (target / minimum_measure, target / maximum_measure):
        base = math.floor(ratio)
        candidates.update(max(0, base + offset) for offset in (-1, 0, 1, 2))
    choices: list[DiscreteChoice] = []
    for count in candidates:
        if count == 0:
            achieved = 0.0
        else:
            achieved = min(
                count * maximum_measure,
                max(count * minimum_measure, target),
            )
        choices.append(DiscreteChoice(count, achieved, abs(achieved - target)))
    return min(
        choices,
        key=lambda item: (
            item.absolute_error,
            0 if item.count > 0 else 1,
            abs(item.count - expected_count),
            item.count,
        ),
    )


def sample_bounded_measures(
    count: int,
    target_measure: float,
    minimum_diameter: float,
    maximum_diameter: float,
    dimension: int,
    seed: int,
) -> tuple[float, ...]:
    """Muestrea medidas acotadas cuya suma reproduce ``target_measure``.

    La capacidad residual se reparte por todo el vector mediante pesos positivos
    aleatorios y llenado de agua limitado. Ninguna partícula se usa como depósito
    especial para el último residuo.
    """

    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise SizeSamplingError("count must be a non-negative integer")
    target = _finite_float(target_measure, "target_measure")
    if target < 0.0:
        raise SizeSamplingError("target_measure must be non-negative")
    _validate_seed(seed)
    minimum_diameter = _positive_float(minimum_diameter, "minimum_diameter")
    maximum_diameter = _positive_float(maximum_diameter, "maximum_diameter")
    if minimum_diameter >= maximum_diameter:
        raise SizeSamplingError("minimum_diameter must be smaller than maximum_diameter")
    minimum_measure = particle_measure_from_diameter(minimum_diameter, dimension)
    maximum_measure = particle_measure_from_diameter(maximum_diameter, dimension)
    if count == 0:
        if not math.isclose(target, 0.0, rel_tol=0.0, abs_tol=1.0e-15):
            raise SizeSamplingError("zero particles can only reproduce zero measure")
        return ()
    lower_total = count * minimum_measure
    upper_total = count * maximum_measure
    scale = max(1.0, abs(target), abs(lower_total), abs(upper_total))
    tolerance = 2.0e-14 * scale
    if target < lower_total - tolerance or target > upper_total + tolerance:
        raise SizeSamplingError(
            f"target_measure {target:.17g} is outside the count-{count} bounded "
            f"interval [{lower_total:.17g}, {upper_total:.17g}]"
        )
    target = min(upper_total, max(lower_total, target))
    rng = random.Random(seed)
    values = [minimum_measure] * count
    capacities = [maximum_measure - minimum_measure] * count
    remaining = target - lower_total
    total_capacity = math.fsum(capacities)
    if remaining <= tolerance:
        return tuple(values)
    if total_capacity - remaining <= tolerance:
        return tuple(maximum_measure for _ in range(count))

    active = list(range(count))
    while active and remaining > tolerance:
        weights = {index: 0.25 + rng.random() for index in active}
        weight_sum = math.fsum(weights.values())
        capped = [
            index
            for index in active
            if remaining * weights[index] / weight_sum >= capacities[index]
        ]
        if not capped:
            for index in active:
                addition = remaining * weights[index] / weight_sum
                values[index] += addition
                capacities[index] -= addition
            remaining = 0.0
            break
        # Asigna en esta pasada toda coordenada saturada y vuelve a sortear pesos
        # para el problema residual más pequeño.
        for index in capped:
            values[index] += capacities[index]
            remaining -= capacities[index]
            capacities[index] = 0.0
        capped_set = set(capped)
        active = [index for index in active if index not in capped_set]

    _correct_roundoff_across_vector(values, target, minimum_measure, maximum_measure)
    if any(
        item < minimum_measure - tolerance or item > maximum_measure + tolerance
        for item in values
    ):
        raise SizeSamplingError("internal bounded sampler error: generated out-of-range measure")
    if not math.isclose(math.fsum(values), target, rel_tol=2.0e-14, abs_tol=1.0e-12):
        raise SizeSamplingError("internal bounded sampler error: measure sum mismatch")
    return tuple(values)


def sample_exact_bin(
    target_measure: float,
    minimum_diameter: float,
    maximum_diameter: float,
    dimension: int,
    seed: int,
) -> tuple[float, ...]:
    count = choose_exact_count(
        target_measure, minimum_diameter, maximum_diameter, dimension
    )
    measures = sample_bounded_measures(
        count,
        target_measure,
        minimum_diameter,
        maximum_diameter,
        dimension,
        seed,
    )
    return tuple(diameter_from_particle_measure(item, dimension) for item in measures)


def stratified_elongated_indices(
    strata: Sequence[Hashable], fraction: float, seed: int
) -> frozenset[int]:
    """Selecciona el conteo global factible más cercano y lo reparte por estratos."""

    requested = _finite_float(fraction, "elongated fraction")
    if not 0.0 <= requested <= 1.0:
        raise SizeSamplingError("elongated fraction must be between 0 and 1")
    _validate_seed(seed)
    count = len(strata)
    if count == 0:
        return frozenset()
    target_count = min(count, math.floor(count * requested + 0.5))
    groups: dict[Hashable, list[int]] = {}
    order: list[Hashable] = []
    for index, stratum in enumerate(strata):
        try:
            hash(stratum)
        except TypeError as exc:
            raise SizeSamplingError("every stratum identifier must be hashable") from exc
        if stratum not in groups:
            groups[stratum] = []
            order.append(stratum)
        groups[stratum].append(index)

    quotas = {key: math.floor(len(groups[key]) * requested) for key in order}
    remainder_order = sorted(
        enumerate(order),
        key=lambda pair: (
            -(len(groups[pair[1]]) * requested - quotas[pair[1]]), pair[0]
        ),
    )
    remaining = target_count - sum(quotas.values())
    while remaining > 0:
        progressed = False
        for _, key in remainder_order:
            if quotas[key] < len(groups[key]):
                quotas[key] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:  # pragma: no cover - defensive invariant
            raise SizeSamplingError("could not apportion elongated-particle quota")

    rng = random.Random(seed)
    selected: set[int] = set()
    for key in order:
        quota = quotas[key]
        if quota:
            selected.update(rng.sample(groups[key], quota))
    return frozenset(selected)


select_elongated_stratified = stratified_elongated_indices


def stratified_elongated_flags(
    strata: Sequence[Hashable], fraction: float, seed: int
) -> tuple[bool, ...]:
    selected = stratified_elongated_indices(strata, fraction, seed)
    return tuple(index in selected for index in range(len(strata)))


def sample_case(config: CampaignConfig, case: CaseSpec) -> SampleResult:
    """Muestrea cada intervalo de tamaños de un caso expandido de campaña."""

    _validate_case_against_config(config, case)
    policy = config.sampling_policy
    sampling_dimension = (
        3 if policy is SamplingPolicy.STEREOLOGICAL_SECTION else config.dimension
    )
    domain_measure = config.box.measure(sampling_dimension)
    target_total = (
        domain_measure * config.coarse_aggregate[case.coarse_aggregate_code]
    )
    bins = config.gradations[case.gradation_code]
    provisional: list[dict[str, object]] = []
    bin_reports: list[SizeBinReport] = []
    for class_id, size_bin in enumerate(bins, start=1):
        target = target_total * size_bin.fraction
        interval = feasible_count_interval(
            target,
            size_bin.minimum_diameter,
            size_bin.maximum_diameter,
            sampling_dimension,
        )
        if policy in (
            SamplingPolicy.STRICT_MEASURE,
            SamplingPolicy.STEREOLOGICAL_SECTION,
        ):
            if not interval.feasible:
                raise DiscreteFeasibilityError(
                    f"case {case.case_id}, bin {size_bin.label}: "
                    + _infeasible_message(
                        target,
                        size_bin.minimum_diameter,
                        size_bin.maximum_diameter,
                        sampling_dimension,
                        interval,
                    )
                )
            count = choose_exact_count(
                target,
                size_bin.minimum_diameter,
                size_bin.maximum_diameter,
                sampling_dimension,
            )
            achieved = target
        else:
            choice = best_discrete_choice(
                target,
                size_bin.minimum_diameter,
                size_bin.maximum_diameter,
                sampling_dimension,
            )
            count = choice.count
            achieved = choice.achieved_measure

        measures = sample_bounded_measures(
            count,
            achieved,
            size_bin.minimum_diameter,
            size_bin.maximum_diameter,
            sampling_dimension,
            derive_subseed(case.seed, "size_bin", class_id),
        )
        for measure in measures:
            provisional.append(
                {
                    "class_id": class_id,
                    "size_bin": size_bin.label,
                    "diameter": diameter_from_particle_measure(
                        measure, sampling_dimension
                    ),
                    "measure": measure,
                }
            )
        bin_reports.append(
            SizeBinReport(
                class_id=class_id,
                size_bin=size_bin.label,
                minimum_diameter=size_bin.minimum_diameter,
                maximum_diameter=size_bin.maximum_diameter,
                fraction=size_bin.fraction,
                target_measure=target,
                achieved_measure=achieved,
                absolute_error=abs(achieved - target),
                count=count,
                feasible_count_minimum=interval.minimum_count,
                feasible_count_maximum=interval.maximum_count,
                exact_discrete_feasible=interval.feasible,
            )
        )

    gradation_error = math.fsum(item.absolute_error for item in bin_reports) / target_total
    if policy is SamplingPolicy.BEST_DISCRETE:
        assert config.sampling_tolerance is not None
        if gradation_error > config.sampling_tolerance + 2.0e-15:
            raise SamplingToleranceError(
                f"case {case.case_id}: best_discrete normalized absolute gradation "
                f"error {gradation_error:.17g} exceeds sampling_tolerance "
                f"{config.sampling_tolerance:.17g}"
            )

    elongated_fraction = (
        config.elongated_particles.fractions[case.elongated_code]
        if config.elongated_particles.enabled
        else 0.0
    )
    selected = stratified_elongated_indices(
        [item["size_bin"] for item in provisional],
        elongated_fraction,
        derive_subseed(case.seed, "elongated_selection"),
    )
    aspect_rng = random.Random(derive_subseed(case.seed, "aspect_ratio"))
    lower_aspect, upper_aspect = config.elongated_particles.aspect_ratio_range
    enriched: list[dict[str, object]] = []
    for index, item in enumerate(provisional):
        elongated = index in selected
        enriched.append(
            {
                **item,
                "elongated": elongated,
                "target_aspect_ratio": (
                    aspect_rng.uniform(lower_aspect, upper_aspect)
                    if elongated
                    else None
                ),
            }
        )
    enriched.sort(
        key=lambda item: (-float(item["diameter"]), int(item["class_id"]))
    )
    inclusions = tuple(
        SampledInclusion(
            particle_id=placement_order,
            class_id=int(item["class_id"]),
            size_bin=str(item["size_bin"]),
            diameter=float(item["diameter"]),
            target_measure=float(item["measure"]),
            elongated=bool(item["elongated"]),
            target_aspect_ratio=(
                None
                if item["target_aspect_ratio"] is None
                else float(item["target_aspect_ratio"])
            ),
            placement_order=placement_order,
        )
        for placement_order, item in enumerate(enriched, start=1)
    )
    achieved_total = math.fsum(item.target_measure for item in inclusions)
    achieved_elongated = (
        math.fsum(1.0 for item in inclusions if item.elongated) / len(inclusions)
        if inclusions
        else 0.0
    )
    return SampleResult(
        inclusions=inclusions,
        report=SampleReport(
            case_id=case.case_id,
            policy=policy.value,
            dimension=sampling_dimension,
            target_measure=target_total,
            achieved_measure=achieved_total,
            relative_error=abs(achieved_total - target_total) / target_total,
            gradation_normalized_absolute_error=gradation_error,
            target_elongated_fraction=elongated_fraction,
            achieved_elongated_fraction=achieved_elongated,
            bin_reports=tuple(bin_reports),
        ),
    )


def _validate_case_against_config(config: CampaignConfig, case: CaseSpec) -> None:
    if case.coarse_aggregate_code not in config.coarse_aggregate:
        raise SizeSamplingError(
            f"unknown coarse aggregate code {case.coarse_aggregate_code!r}"
        )
    if case.elongated_code not in config.elongated_particles.fractions:
        raise SizeSamplingError(f"unknown elongated code {case.elongated_code!r}")
    if case.gradation_code not in config.gradations:
        raise SizeSamplingError(f"unknown gradation code {case.gradation_code!r}")
    matching_scenarios = [
        scenario
        for scenario in config.scenarios
        if scenario.scenario_id == case.scenario_id
        and scenario.coarse_aggregate_code == case.coarse_aggregate_code
        and scenario.elongated_code == case.elongated_code
    ]
    if len(matching_scenarios) != 1:
        raise SizeSamplingError("case scenario/codes do not match the campaign matrix")
    if (
        isinstance(case.replicate, bool)
        or not isinstance(case.replicate, int)
        or case.replicate < 1
        or case.replicate > config.replicates
    ):
        raise SizeSamplingError("case replicate is outside the configured campaign")
    expected_case_id = (
        f"{case.coarse_aggregate_code}_{case.elongated_code}_"
        f"{case.gradation_code}_R{case.replicate:02d}"
    )
    if case.case_id != expected_case_id:
        raise SizeSamplingError(
            f"case_id {case.case_id!r} is inconsistent; expected {expected_case_id!r}"
        )
    expected_seed = derive_case_seed(
        config.master_seed,
        case.coarse_aggregate_code,
        case.elongated_code,
        case.gradation_code,
        case.replicate,
    )
    if case.seed != expected_seed:
        raise SizeSamplingError("case seed is inconsistent with the campaign master seed")


def _correct_roundoff_across_vector(
    values: list[float], target: float, lower: float, upper: float
) -> None:
    residual = target - math.fsum(values)
    if residual == 0.0:
        return
    eligible = [
        index
        for index, value in enumerate(values)
        if (residual > 0.0 and value < upper) or (residual < 0.0 and value > lower)
    ]
    while eligible and residual != 0.0:
        share = residual / len(eligible)
        next_eligible: list[int] = []
        for index in eligible:
            old = values[index]
            values[index] = min(upper, max(lower, old + share))
            residual -= values[index] - old
            if (residual > 0.0 and values[index] < upper) or (
                residual < 0.0 and values[index] > lower
            ):
                next_eligible.append(index)
        if len(next_eligible) == len(eligible) and abs(residual) <= 2.0e-15 * max(1.0, target):
            break
        eligible = next_eligible


def _infeasible_message(
    target_measure: float,
    minimum_diameter: float,
    maximum_diameter: float,
    dimension: int,
    interval: CountInterval,
) -> str:
    minimum_particle = particle_measure_from_diameter(minimum_diameter, dimension)
    return (
        f"strict_measure is discretely infeasible: target measure "
        f"{target_measure:.17g} for diameter range "
        f"[{minimum_diameter:.17g}, {maximum_diameter:.17g}] gives count interval "
        f"[{interval.minimum_count}, {interval.maximum_count}]; one minimum-size "
        f"particle measures {minimum_particle:.17g}. Select best_discrete with an "
        f"explicit tolerance or generate and section 3D geometry."
    )


def _stable_ceil(value: float) -> int:
    nearest = round(value)
    if math.isclose(value, nearest, rel_tol=0.0, abs_tol=2.0e-13 * max(1.0, abs(value))):
        return int(nearest)
    return math.ceil(value)


def _stable_floor(value: float) -> int:
    nearest = round(value)
    if math.isclose(value, nearest, rel_tol=0.0, abs_tol=2.0e-13 * max(1.0, abs(value))):
        return int(nearest)
    return math.floor(value)


def _validate_dimension(dimension: int) -> None:
    if isinstance(dimension, bool) or dimension not in (2, 3):
        raise SizeSamplingError("dimension must be exactly 2 or 3")


def _validate_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise SizeSamplingError("seed must be an integer")


def _finite_float(value: object, context: str) -> float:
    if isinstance(value, bool):
        raise SizeSamplingError(f"{context} must be a finite number")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise SizeSamplingError(f"{context} must be a finite number") from exc
    if not math.isfinite(numeric):
        raise SizeSamplingError(f"{context} must be a finite number")
    return numeric


def _positive_float(value: object, context: str) -> float:
    numeric = _finite_float(value, context)
    if numeric <= 0.0:
        raise SizeSamplingError(f"{context} must be strictly positive")
    return numeric


__all__ = [
    "CountInterval",
    "DiscreteChoice",
    "DiscreteFeasibilityError",
    "SampleReport",
    "SampleResult",
    "SampledInclusion",
    "SamplingToleranceError",
    "SizeBinReport",
    "SizeSamplingError",
    "StereologicalSectionError",
    "best_discrete_choice",
    "choose_exact_count",
    "diameter_from_particle_measure",
    "equivalent_diameter_from_measure",
    "equivalent_measure",
    "expected_uniform_diameter_measure",
    "feasible_count_interval",
    "particle_measure_from_diameter",
    "sample_bounded_measures",
    "sample_case",
    "sample_exact_bin",
    "select_elongated_stratified",
    "stratified_elongated_flags",
    "stratified_elongated_indices",
]
