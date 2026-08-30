"""Planificación pura de granulometría para modelos bidimensionales y tridimensionales.

Este módulo no depende deliberadamente de Neper ni de Gmsh. Valida la entrada
granulométrica, convierte las fracciones solicitadas en cantidades enteras y
deterministas de partículas, calcula el tamaño de la probeta y escribe los
archivos auditables de planificación consumidos por las etapas geométricas.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


GRADATION_HEADER = ("diameter_in", "particle_volume_percent")
DEFAULT_PERCENT_SUM_TOLERANCE = 1.0e-6
LENGTH_UNIT = "in"


class ParticleModelError(ValueError):
    """Clase base de errores controlados del planificador de partículas."""


class GradationCSVError(ParticleModelError):
    """El CSV granulométrico no satisface el contrato estricto de entrada."""


class GradationToleranceError(ParticleModelError):
    """Las cantidades enteras no permiten cumplir la tolerancia granulométrica solicitada."""


def _is_finite_number(value: object) -> bool:
    try:
        return math.isfinite(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class GradationInput:
    """Fila validada de un archivo CSV granulométrico."""

    class_id: int
    diameter_in: float
    particle_volume_percent: float
    requested_fraction: float


@dataclass(frozen=True)
class ParticleSizeClass:
    """Datos solicitados y realizados de una clase de diámetro equivalente."""

    class_id: int
    diameter_in: float
    requested_fraction: float
    particle_measure: float
    continuous_count: float
    integer_count: int
    realized_fraction: float
    absolute_error: float
    relative_error: float


@dataclass(frozen=True)
class ParticleInstance:
    """Partícula y medida ideal de su contenedor de Laguerre."""

    particle_id: int
    class_id: int
    diameter_in: float
    target_particle_measure: float
    target_container_measure: float


@dataclass(frozen=True)
class ParticleModelPlan:
    """Plan determinista completo de entrada para un modelo partícula-matriz."""

    spatial_dimension: int
    particle_count: int
    particle_fraction: float
    length_unit: str
    gradation_classes: Tuple[ParticleSizeClass, ...]
    total_particle_measure: float
    domain_measure: float
    domain_side_length: float
    max_absolute_error: float
    squared_error_sum: float
    count_deviation_sum: float
    gradation_tolerance: float
    gradation_acceptable: bool
    instances: Tuple[ParticleInstance, ...]
    cell_assignments: Tuple[Tuple[int, int], ...]
    container_targets: Tuple[float, ...]
    seed: int
    mixture_seed: int
    neper_seed: int
    shape_seed: int
    percent_sum_tolerance: float
    source_gradation_file: str
    boundary_policy: str = "contained"
    itz_enabled: bool = False

    @property
    def classes(self) -> Tuple[ParticleSizeClass, ...]:
        """Alias breve usado por los componentes geométricos y de informes."""

        return self.gradation_classes

    @property
    def continuous_counts(self) -> Tuple[float, ...]:
        """Cantidades ideales continuas en el orden del archivo granulométrico."""

        return tuple(item.continuous_count for item in self.gradation_classes)

    @property
    def integer_counts(self) -> Tuple[int, ...]:
        """Cantidades enteras refinadas en el orden del archivo granulométrico."""

        return tuple(item.integer_count for item in self.gradation_classes)

    @property
    def class_absolute_errors(self) -> Tuple[float, ...]:
        """Errores absolutos de fracción en el orden del archivo granulométrico."""

        return tuple(item.absolute_error for item in self.gradation_classes)


def _parse_finite_number(value: str, *, path: Path, row: int, field: str) -> float:
    if value == "":
        raise GradationCSVError(
            f"{path}: row {row}: {field} is empty; received {value!r}"
        )
    try:
        parsed = float(value)
    except ValueError as exc:
        raise GradationCSVError(
            f"{path}: row {row}: {field} must be numeric; received {value!r}"
        ) from exc
    if not math.isfinite(parsed):
        raise GradationCSVError(
            f"{path}: row {row}: {field} must be finite; received {value!r}"
        )
    return parsed


def load_gradation_csv(
    path: Path | str,
    *,
    percent_sum_tolerance: float = DEFAULT_PERCENT_SUM_TOLERANCE,
) -> Tuple[GradationInput, ...]:
    """Lee y valida estrictamente un archivo CSV granulométrico.

    Los porcentajes se conservan como fueron introducidos y también se
    normalizan a fracciones. El encabezado y el número de columnas son exactos;
    las filas incorrectas identifican su número de línea y el valor causante.
    """

    csv_path = Path(path)
    if (
        not _is_finite_number(percent_sum_tolerance)
        or percent_sum_tolerance < 0.0
    ):
        raise ParticleModelError(
            "percent_sum_tolerance must be a finite non-negative number; "
            f"received {percent_sum_tolerance!r}"
        )

    try:
        handle = csv_path.open("r", encoding="utf-8", newline="")
    except OSError as exc:
        raise GradationCSVError(f"Cannot read gradation CSV {csv_path}: {exc}") from exc

    rows: List[GradationInput] = []
    seen_diameters: Dict[float, int] = {}
    try:
        with handle:
            reader = csv.reader(handle, strict=True)
            try:
                header = next(reader)
            except StopIteration as exc:
                raise GradationCSVError(
                    f"{csv_path}: file is empty; expected header {GRADATION_HEADER!r}"
                ) from exc
            if tuple(header) != GRADATION_HEADER:
                raise GradationCSVError(
                    f"{csv_path}: invalid header {tuple(header)!r}; expected exactly "
                    f"{GRADATION_HEADER!r}"
                )

            for row_number, values in enumerate(reader, start=2):
                if len(values) != 2:
                    raise GradationCSVError(
                        f"{csv_path}: row {row_number}: expected exactly 2 values "
                        f"{GRADATION_HEADER!r}; received {values!r}"
                    )
                diameter = _parse_finite_number(
                    values[0], path=csv_path, row=row_number, field="diameter_in"
                )
                percentage = _parse_finite_number(
                    values[1],
                    path=csv_path,
                    row=row_number,
                    field="particle_volume_percent",
                )
                if diameter <= 0.0:
                    raise GradationCSVError(
                        f"{csv_path}: row {row_number}: diameter_in must be strictly "
                        f"positive; received {values[0]!r}"
                    )
                if percentage <= 0.0:
                    raise GradationCSVError(
                        f"{csv_path}: row {row_number}: particle_volume_percent must "
                        f"be strictly positive; received {values[1]!r}"
                    )
                if diameter in seen_diameters:
                    raise GradationCSVError(
                        f"{csv_path}: row {row_number}: duplicate diameter_in "
                        f"{values[0]!r}; first declared on row "
                        f"{seen_diameters[diameter]}"
                    )
                seen_diameters[diameter] = row_number
                rows.append(
                    GradationInput(
                        class_id=len(rows) + 1,
                        diameter_in=diameter,
                        particle_volume_percent=percentage,
                        requested_fraction=percentage / 100.0,
                    )
                )
    except UnicodeError as exc:
        raise GradationCSVError(
            f"{csv_path}: file must be valid UTF-8 text: {exc}"
        ) from exc
    except csv.Error as exc:
        raise GradationCSVError(f"{csv_path}: malformed CSV: {exc}") from exc

    if not rows:
        raise GradationCSVError(
            f"{csv_path}: no gradation classes found; at least one data row is required"
        )

    percentage_sum = math.fsum(row.particle_volume_percent for row in rows)
    if not math.isclose(
        percentage_sum,
        100.0,
        rel_tol=0.0,
        abs_tol=percent_sum_tolerance,
    ):
        raise GradationCSVError(
            f"{csv_path}: particle_volume_percent values sum to "
            f"{percentage_sum:.17g}, not 100 (absolute tolerance "
            f"{percent_sum_tolerance:.17g}); values "
            f"{[row.particle_volume_percent for row in rows]!r}"
        )
    return tuple(rows)


def _validate_dimension(spatial_dimension: int) -> None:
    if isinstance(spatial_dimension, bool) or spatial_dimension not in (2, 3):
        raise ParticleModelError(
            "spatial_dimension must be exactly 2 or 3; "
            f"received {spatial_dimension!r}"
        )


def particle_measure_from_diameter(
    diameter_in: float, spatial_dimension: int
) -> float:
    """Calcula el área circular en 2D o el volumen esférico en 3D."""

    _validate_dimension(spatial_dimension)
    if not _is_finite_number(diameter_in) or diameter_in <= 0.0:
        raise ParticleModelError(
            "diameter_in must be finite and strictly positive; "
            f"received {diameter_in!r}"
        )
    if spatial_dimension == 2:
        return math.pi * diameter_in**2 / 4.0
    return math.pi * diameter_in**3 / 6.0


def equivalent_diameter_from_measure(measure: float, spatial_dimension: int) -> float:
    """Invierte :func:`particle_measure_from_diameter`."""

    _validate_dimension(spatial_dimension)
    if not _is_finite_number(measure) or measure <= 0.0:
        raise ParticleModelError(
            "measure must be finite and strictly positive; "
            f"received {measure!r}"
        )
    if spatial_dimension == 2:
        return math.sqrt(4.0 * measure / math.pi)
    return (6.0 * measure / math.pi) ** (1.0 / 3.0)


def derive_seed(seed: int, label: str) -> int:
    """Deriva una semilla estable e independiente de 32 bits desde un entero y una etiqueta."""

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ParticleModelError(f"seed must be an integer; received {seed!r}")
    if not isinstance(label, str) or not label:
        raise ParticleModelError(
            f"seed label must be a non-empty string; received {label!r}"
        )
    payload = f"particle-matrix-v1\0{seed}\0{label}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def _continuous_counts(
    rows: Sequence[GradationInput],
    measures: Sequence[float],
    particle_count: int,
) -> Tuple[float, ...]:
    number_weights = [
        row.requested_fraction / measure for row, measure in zip(rows, measures)
    ]
    weight_sum = math.fsum(number_weights)
    return tuple(particle_count * weight / weight_sum for weight in number_weights)


def _largest_remainder_counts(
    continuous_counts: Sequence[float], particle_count: int
) -> Tuple[int, ...]:
    """Aplica la asignación de Hamilton tras reservar un elemento para cada clase."""

    class_count = len(continuous_counts)
    remaining = particle_count - class_count
    if remaining == 0:
        return (1,) * class_count

    # Los valores menores que uno no pueden ceder su partícula obligatoria. La
    # demanda ideal restante se redistribuye entre las clases que pueden usarla.
    extra_weights = [max(value - 1.0, 0.0) for value in continuous_counts]
    extra_weight_sum = math.fsum(extra_weights)
    if extra_weight_sum <= 0.0:  # Defensa: sum(continuous_counts) > class_count.
        extra_weights = list(continuous_counts)
        extra_weight_sum = math.fsum(extra_weights)
    quotas = [remaining * value / extra_weight_sum for value in extra_weights]
    allocated = [math.floor(value) for value in quotas]
    seats_left = remaining - sum(allocated)
    remainder_order = sorted(
        range(class_count),
        key=lambda index: (-(quotas[index] - allocated[index]), index),
    )
    for index in remainder_order[:seats_left]:
        allocated[index] += 1
    counts = tuple(value + 1 for value in allocated)
    if sum(counts) != particle_count or min(counts) < 1:
        raise ParticleModelError("internal integer-allocation invariant failed")
    return counts


def _allocation_score(
    counts: Sequence[int],
    measures: Sequence[float],
    requested_fractions: Sequence[float],
    continuous_counts: Sequence[float],
) -> Tuple[float, float, float]:
    total_measure = math.fsum(
        count * measure for count, measure in zip(counts, measures)
    )
    realized = [
        count * measure / total_measure for count, measure in zip(counts, measures)
    ]
    errors = [
        abs(actual - requested)
        for actual, requested in zip(realized, requested_fractions)
    ]
    return (
        max(errors),
        math.fsum(error * error for error in errors),
        math.fsum(
            abs(count - continuous)
            for count, continuous in zip(counts, continuous_counts)
        ),
    )


def _refine_counts(
    initial_counts: Sequence[int],
    measures: Sequence[float],
    requested_fractions: Sequence[float],
    continuous_counts: Sequence[float],
) -> Tuple[int, ...]:
    """Encuentra un óptimo local determinista por intercambio unitario del error."""

    counts = list(initial_counts)
    while True:
        current_score = _allocation_score(
            counts, measures, requested_fractions, continuous_counts
        )
        best_key = None
        best_counts = None
        for donor in range(len(counts)):
            if counts[donor] <= 1:
                continue
            for recipient in range(len(counts)):
                if recipient == donor:
                    continue
                candidate = list(counts)
                candidate[donor] -= 1
                candidate[recipient] += 1
                candidate_score = _allocation_score(
                    candidate, measures, requested_fractions, continuous_counts
                )
                if candidate_score >= current_score:
                    continue
                # Los índices hacen deterministas elecciones que serían idénticas.
                candidate_key = (candidate_score, donor, recipient)
                if best_key is None or candidate_key < best_key:
                    best_key = candidate_key
                    best_counts = candidate
        if best_counts is None:
            break
        counts = best_counts
    return tuple(counts)


def _stable_mixture_order(
    counts: Sequence[int], mixture_seed: int
) -> List[int]:
    """Devuelve identificadores de clase mezclados sin depender del hash aleatorio de Python."""

    tagged_instances = []
    for class_id, count in enumerate(counts, start=1):
        for ordinal in range(1, count + 1):
            payload = f"{mixture_seed}\0{class_id}\0{ordinal}".encode("ascii")
            key = hashlib.sha256(payload).digest()
            tagged_instances.append((key, class_id, ordinal))
    tagged_instances.sort()
    return [class_id for _, class_id, _ in tagged_instances]


def build_particle_model_plan(
    gradation_file: Path | str,
    *,
    spatial_dimension: int,
    particle_count: int,
    particle_fraction: float,
    gradation_tolerance: float = 0.01,
    seed: int = 0,
    enforce_tolerance: bool = True,
    percent_sum_tolerance: float = DEFAULT_PERCENT_SUM_TOLERANCE,
) -> ParticleModelPlan:
    """Construye el plan completo de partículas 2D o 3D desde un CSV granulométrico."""

    _validate_dimension(spatial_dimension)
    rows = load_gradation_csv(
        gradation_file, percent_sum_tolerance=percent_sum_tolerance
    )
    if (
        isinstance(particle_count, bool)
        or not isinstance(particle_count, int)
        or particle_count < len(rows)
    ):
        raise ParticleModelError(
            f"particle_count must be an integer >= number of classes "
            f"({len(rows)}); received {particle_count!r}"
        )
    if not _is_finite_number(particle_fraction) or not 0.0 < particle_fraction < 1.0:
        raise ParticleModelError(
            "particle_fraction must be finite and strictly between 0 and 1; "
            f"received {particle_fraction!r}"
        )
    if (
        not _is_finite_number(gradation_tolerance)
        or gradation_tolerance < 0.0
    ):
        raise ParticleModelError(
            "gradation_tolerance must be a finite non-negative fraction; "
            f"received {gradation_tolerance!r}"
        )
    # Se valida antes de derivar las tres semillas de las etapas posteriores.
    mixture_seed = derive_seed(seed, "class-mixture")
    neper_seed = derive_seed(seed, "neper-candidates")
    shape_seed = derive_seed(seed, "particle-shapes")

    measures = tuple(
        particle_measure_from_diameter(row.diameter_in, spatial_dimension)
        for row in rows
    )
    continuous = _continuous_counts(rows, measures, particle_count)
    initial_counts = _largest_remainder_counts(continuous, particle_count)
    requested = tuple(row.requested_fraction for row in rows)
    integer_counts = _refine_counts(
        initial_counts, measures, requested, continuous
    )
    total_particle_measure = math.fsum(
        count * measure for count, measure in zip(integer_counts, measures)
    )
    realized = tuple(
        count * measure / total_particle_measure
        for count, measure in zip(integer_counts, measures)
    )
    errors = tuple(
        abs(actual - target) for actual, target in zip(realized, requested)
    )
    max_error, squared_error, count_deviation = _allocation_score(
        integer_counts, measures, requested, continuous
    )
    acceptable = max_error <= gradation_tolerance

    size_classes = tuple(
        ParticleSizeClass(
            class_id=row.class_id,
            diameter_in=row.diameter_in,
            requested_fraction=row.requested_fraction,
            particle_measure=measure,
            continuous_count=continuous_count,
            integer_count=integer_count,
            realized_fraction=realized_fraction,
            absolute_error=error,
            relative_error=error / row.requested_fraction,
        )
        for row, measure, continuous_count, integer_count, realized_fraction, error
        in zip(rows, measures, continuous, integer_counts, realized, errors)
    )

    if enforce_tolerance and not acceptable:
        raise GradationToleranceError(
            "Integer-particle discretization cannot satisfy the requested "
            f"gradation_tolerance {gradation_tolerance:.17g}: maximum absolute "
            f"fraction error is {max_error:.17g} for particle_count "
            f"{particle_count}. Increase particle_count and try again; diameters "
            "and percentages were not rescaled."
        )

    domain_measure = total_particle_measure / particle_fraction
    domain_side_length = domain_measure ** (1.0 / spatial_dimension)
    class_by_id = {item.class_id: item for item in size_classes}
    mixture = _stable_mixture_order(integer_counts, mixture_seed)
    instances = tuple(
        ParticleInstance(
            particle_id=particle_id,
            class_id=class_id,
            diameter_in=class_by_id[class_id].diameter_in,
            target_particle_measure=class_by_id[class_id].particle_measure,
            target_container_measure=(
                class_by_id[class_id].particle_measure / particle_fraction
            ),
        )
        for particle_id, class_id in enumerate(mixture, start=1)
    )
    # En esta etapa, la partícula i se asigna a la futura celda i de Neper.
    cell_assignments = tuple((item.particle_id, item.particle_id) for item in instances)
    container_targets = tuple(item.target_container_measure for item in instances)

    if len(instances) != particle_count:
        raise ParticleModelError("internal particle-instance count invariant failed")
    if not math.isclose(
        math.fsum(container_targets), domain_measure, rel_tol=1.0e-12, abs_tol=1.0e-15
    ):
        raise ParticleModelError("internal container-target sum invariant failed")

    return ParticleModelPlan(
        spatial_dimension=spatial_dimension,
        particle_count=particle_count,
        particle_fraction=particle_fraction,
        length_unit=LENGTH_UNIT,
        gradation_classes=size_classes,
        total_particle_measure=total_particle_measure,
        domain_measure=domain_measure,
        domain_side_length=domain_side_length,
        max_absolute_error=max_error,
        squared_error_sum=squared_error,
        count_deviation_sum=count_deviation,
        gradation_tolerance=gradation_tolerance,
        gradation_acceptable=acceptable,
        instances=instances,
        cell_assignments=cell_assignments,
        container_targets=container_targets,
        seed=seed,
        mixture_seed=mixture_seed,
        neper_seed=neper_seed,
        shape_seed=shape_seed,
        percent_sum_tolerance=percent_sum_tolerance,
        source_gradation_file=str(Path(gradation_file)),
    )


def particle_plan_to_dict(plan: ParticleModelPlan) -> Dict[str, object]:
    """Convierte el plan en una estructura de auditoría estable y serializable en JSON."""

    result = asdict(plan)
    result["cell_assignments"] = [
        {"particle_id": particle_id, "cell_id": cell_id}
        for particle_id, cell_id in plan.cell_assignments
    ]
    result["integer_counts"] = list(plan.integer_counts)
    result["continuous_counts"] = list(plan.continuous_counts)
    result["derived_seeds"] = {
        "class_mixture": plan.mixture_seed,
        "neper_candidates": plan.neper_seed,
        "particle_shapes": plan.shape_seed,
    }
    result["schema_version"] = 1
    return result


def _write_gradation_input(plan: ParticleModelPlan, path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(GRADATION_HEADER)
        for item in plan.gradation_classes:
            writer.writerow(
                (
                    format(item.diameter_in, ".17g"),
                    format(item.requested_fraction * 100.0, ".17g"),
                )
            )


def _write_gradation_report(plan: ParticleModelPlan, path: Path) -> None:
    header = (
        "class_id",
        "diameter_in",
        "particle_measure",
        "continuous_count",
        "integer_count",
        "requested_fraction",
        "realized_fraction",
        "requested_percent",
        "realized_percent",
        "absolute_error_fraction",
        "absolute_error_percentage_points",
        "relative_error",
        "global_max_absolute_error_fraction",
        "gradation_tolerance_fraction",
        "acceptable",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        for item in plan.gradation_classes:
            writer.writerow(
                (
                    item.class_id,
                    format(item.diameter_in, ".17g"),
                    format(item.particle_measure, ".17g"),
                    format(item.continuous_count, ".17g"),
                    item.integer_count,
                    format(item.requested_fraction, ".17g"),
                    format(item.realized_fraction, ".17g"),
                    format(item.requested_fraction * 100.0, ".17g"),
                    format(item.realized_fraction * 100.0, ".17g"),
                    format(item.absolute_error, ".17g"),
                    format(item.absolute_error * 100.0, ".17g"),
                    format(item.relative_error, ".17g"),
                    format(plan.max_absolute_error, ".17g"),
                    format(plan.gradation_tolerance, ".17g"),
                    str(plan.gradation_acceptable).lower(),
                )
            )


def _write_particle_instances(plan: ParticleModelPlan, path: Path) -> None:
    # Las columnas derivadas de la geometría se incluyen vacías para que etapas
    # posteriores enriquezcan la misma tabla estable en lugar de crear un segundo
    # esquema por partícula.
    header = (
        "particle_id",
        "cell_id",
        "class_id",
        "diameter_in",
        "target_particle_measure",
        "target_container_measure",
        "real_container_measure",
        "centroid",
        "homothetic_factor",
        "final_particle_measure",
        "final_equivalent_diameter_in",
        "absolute_error",
        "relative_error",
        "geometry_entity_id",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        for item in plan.instances:
            writer.writerow(
                (
                    item.particle_id,
                    item.particle_id,
                    item.class_id,
                    format(item.diameter_in, ".17g"),
                    format(item.target_particle_measure, ".17g"),
                    format(item.target_container_measure, ".17g"),
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                )
            )


def write_particle_model_outputs(
    plan: ParticleModelPlan, output_dir: Path | str
) -> Dict[str, Path]:
    """Escribe los cinco artefactos de planificación de la primera etapa y devuelve sus rutas."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    paths = {
        name: destination / name
        for name in (
            "gradation_input.csv",
            "particle_plan.json",
            "gradation_report.csv",
            "particle_instances.csv",
            "particle_container_targets.txt",
        )
    }
    _write_gradation_input(plan, paths["gradation_input.csv"])
    paths["particle_plan.json"].write_text(
        json.dumps(particle_plan_to_dict(plan), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_gradation_report(plan, paths["gradation_report.csv"])
    _write_particle_instances(plan, paths["particle_instances.csv"])
    paths["particle_container_targets.txt"].write_text(
        "".join(format(value, ".17g") + "\n" for value in plan.container_targets),
        encoding="utf-8",
    )
    return paths


__all__ = [
    "DEFAULT_PERCENT_SUM_TOLERANCE",
    "GRADATION_HEADER",
    "GradationCSVError",
    "GradationInput",
    "GradationToleranceError",
    "ParticleInstance",
    "ParticleModelError",
    "ParticleModelPlan",
    "ParticleSizeClass",
    "build_particle_model_plan",
    "derive_seed",
    "equivalent_diameter_from_measure",
    "load_gradation_csv",
    "particle_measure_from_diameter",
    "particle_plan_to_dict",
    "write_particle_model_outputs",
]
