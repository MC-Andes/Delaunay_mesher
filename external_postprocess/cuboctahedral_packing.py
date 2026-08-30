"""Empaquetamiento aleatorio reproducible de cuboctaedros equiaxiales sin solape.

Es la alternativa conservadora cuando la capacidad interior redondeada de las
celdas de Neper es menor que la inclusión solicitada. Un cuboctaedro es el cubo
con truncamiento máximo de esquinas: tiene 14 caras, relación de aspecto unitaria
según la covarianza y ocupa exactamente 5/6 de su caja envolvente alineada con
los ejes. Por tanto, cajas envolventes disjuntas demuestran la ausencia de solape.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import permutations, product
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .campaign import derive_subseed
from .placement import PlacedParticle
from .shape_generation import (
    measure_aspect_ratio,
    polyhedron_signed_volume,
    polyhedron_volume,
)


class CuboctahedralPackingError(ValueError):
    """Indica que las cajas cuboctaédricas solicitadas no se pueden empaquetar."""


@dataclass(frozen=True)
class CuboctahedralSlot:
    particle_id: int
    lower: tuple[float, float, float]
    upper: tuple[float, float, float]
    particle_bounding_side: float
    slot_side: float
    corner: tuple[int, int, int]


@dataclass(frozen=True)
class CuboctahedralPackingResult:
    particles: tuple[PlacedParticle, ...]
    slots: tuple[CuboctahedralSlot, ...]
    report: Mapping[str, Any]


@dataclass(frozen=True)
class _FreeBox:
    lower: tuple[float, float, float]
    upper: tuple[float, float, float]

    @property
    def lengths(self) -> tuple[float, float, float]:
        return tuple(high - low for low, high in zip(self.lower, self.upper))

    @property
    def volume(self) -> float:
        return math.prod(self.lengths)


def _value(item: object, name: str) -> Any:
    if isinstance(item, Mapping):
        return item[name]
    return getattr(item, name)


def _box_lengths(box: object) -> tuple[float, float, float]:
    if isinstance(box, Mapping):
        raw = tuple(box[name] for name in ("Lx", "Ly", "Lz"))
    elif all(hasattr(box, name) for name in ("Lx", "Ly", "Lz")):
        raw = tuple(getattr(box, name) for name in ("Lx", "Ly", "Lz"))
    else:
        try:
            raw = tuple(box)  # type: ignore[arg-type]
        except TypeError as exc:
            raise CuboctahedralPackingError("box must provide Lx, Ly and Lz") from exc
    if len(raw) != 3:
        raise CuboctahedralPackingError("cuboctahedral packing requires three lengths")
    result = tuple(float(value) for value in raw)
    if any(not math.isfinite(value) or value <= 0.0 for value in result):
        raise CuboctahedralPackingError("box lengths must be finite and positive")
    return result  # type: ignore[return-value]


def _build_template() -> tuple[np.ndarray, tuple[tuple[int, ...], ...]]:
    vertices = np.asarray(
        sorted(
            {
                tuple(float(value) for value in point)
                for zero_axis in range(3)
                for signs in product((-1.0, 1.0), repeat=2)
                for point in (
                    tuple(
                        0.0
                        if axis == zero_axis
                        else signs[axis - (axis > zero_axis)]
                        for axis in range(3)
                    ),
                )
            }
        ),
        dtype=float,
    )
    normals = [
        np.asarray(normal, dtype=float)
        for axis in range(3)
        for sign in (-1.0, 1.0)
        for normal in (
            tuple(sign if index == axis else 0.0 for index in range(3)),
        )
    ]
    normals.extend(
        np.asarray(signs, dtype=float) / math.sqrt(3.0)
        for signs in product((-1.0, 1.0), repeat=3)
    )
    facets: list[tuple[int, ...]] = []
    for normal in normals:
        projections = vertices @ normal
        indices = np.flatnonzero(
            np.isclose(projections, float(np.max(projections)), atol=1.0e-12)
        )
        face_center = np.mean(vertices[indices], axis=0)
        first = vertices[int(indices[0])] - face_center
        first /= np.linalg.norm(first)
        second = np.cross(normal, first)
        angles = [
            math.atan2(
                float(np.dot(vertices[int(index)] - face_center, second)),
                float(np.dot(vertices[int(index)] - face_center, first)),
            )
            for index in indices
        ]
        facets.append(
            tuple(int(indices[index]) for index in np.argsort(angles, kind="stable"))
        )
    result = tuple(facets)
    if polyhedron_signed_volume(vertices, result) < 0.0:
        result = tuple(tuple(reversed(face)) for face in result)
    if not math.isclose(polyhedron_volume(vertices, result), 20.0 / 3.0):
        raise RuntimeError("invalid cuboctahedron template")
    return vertices, result


_TEMPLATE_VERTICES, _TEMPLATE_FACETS = _build_template()
_TEMPLATE_VOLUME = 20.0 / 3.0
_BOUNDING_FILL = 5.0 / 6.0


def _split_box(
    free_box: _FreeBox,
    side: float,
    order: tuple[int, int, int],
    tolerance: float,
    corner: tuple[int, int, int] = (0, 0, 0),
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[_FreeBox, ...]]:
    lower = free_box.lower
    upper = free_box.upper
    slot_lower = tuple(
        upper[axis] - side if corner[axis] else lower[axis]
        for axis in range(3)
    )
    slot_upper = tuple(value + side for value in slot_lower)
    children: list[_FreeBox] = []
    processed: set[int] = set()
    for axis in order:
        child_lower = list(lower)
        child_upper = list(upper)
        if corner[axis]:
            child_upper[axis] = slot_lower[axis]
        else:
            child_lower[axis] = slot_upper[axis]
        for previous in processed:
            child_lower[previous] = slot_lower[previous]
            child_upper[previous] = slot_upper[previous]
        processed.add(axis)
        if child_upper[axis] - child_lower[axis] > tolerance:
            children.append(_FreeBox(tuple(child_lower), tuple(child_upper)))
    return slot_lower, slot_upper, tuple(children)


def _select_slot(
    free_boxes: Sequence[_FreeBox],
    side: float,
    tolerance: float,
) -> tuple[int, tuple[int, int, int]] | None:
    candidates: list[tuple[tuple[float, ...], int, tuple[int, int, int]]] = []
    for free_index, free_box in enumerate(free_boxes):
        lengths = free_box.lengths
        if min(lengths) + tolerance < side:
            continue
        waste = free_box.volume - side**3
        for order in permutations(range(3)):
            _, _, children = _split_box(free_box, side, order, tolerance)
            sliver_score = math.fsum(
                (max(child.lengths) / min(child.lengths)) ** 2
                for child in children
            )
            largest_future_cube = max(
                (min(child.lengths) for child in children), default=0.0
            )
            score = (
                waste,
                sliver_score,
                -largest_future_cube,
                float(free_index),
                float(order[0]),
                float(order[1]),
                float(order[2]),
            )
            candidates.append((score, free_index, order))
    if not candidates:
        return None
    best = min(candidates, key=lambda item: item[0])
    return best[1], best[2]


def _correlation(first: np.ndarray, second: np.ndarray) -> float:
    if len(first) < 2 or float(np.std(first)) <= 1.0e-15:
        return 0.0
    if float(np.std(second)) <= 1.0e-15:
        return 0.0
    return float(np.corrcoef(first, second)[0, 1])


def _average_ranks(values: np.ndarray) -> np.ndarray:
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    starts = np.cumsum(np.concatenate(([0], counts[:-1])))
    average = starts + (counts - 1.0) / 2.0
    return average[inverse]


def _layout_score(
    centers: np.ndarray,
    slot_sides: np.ndarray,
    lengths: tuple[float, float, float],
) -> tuple[float, dict[str, float]]:
    """Puntúa el desequilibrio espacial y la dependencia tamaño-posición."""

    normalized = centers / np.asarray(lengths, dtype=float)
    size_ranks = _average_ranks(slot_sides)
    radial = np.linalg.norm(normalized - 0.5, axis=1)
    axis_correlations = [
        abs(
            _correlation(size_ranks, _average_ranks(normalized[:, axis]))
        )
        for axis in range(3)
    ]
    radial_correlation = abs(
        _correlation(size_ranks, _average_ranks(radial))
    )
    maximum_correlation = max((*axis_correlations, radial_correlation))

    grid = np.asarray((2, 4, 2), dtype=int)
    cell_coordinates = np.minimum(
        (normalized * grid).astype(int), grid - 1
    )
    cell_ids = (
        cell_coordinates[:, 0]
        + grid[0] * cell_coordinates[:, 1]
        + grid[0] * grid[1] * cell_coordinates[:, 2]
    )
    cell_count = int(np.prod(grid))
    counts = np.bincount(cell_ids, minlength=cell_count).astype(float)
    volumes = np.bincount(
        cell_ids, weights=slot_sides**3, minlength=cell_count
    )
    count_cv = float(np.std(counts) / np.mean(counts))
    volume_cv = float(np.std(volumes) / np.mean(volumes))
    random_volume_cv = math.sqrt(
        (cell_count - 1.0) * float(np.sum((slot_sides**3) ** 2))
    ) / float(np.sum(slot_sides**3))
    normalized_volume_cv = volume_cv / random_volume_cv
    occupied_fraction = float(np.count_nonzero(counts) / cell_count)
    center_mean_deviation = float(np.max(np.abs(np.mean(normalized, axis=0) - 0.5)))

    # La V de Cramér entre cuartil de tamaño y octante detecta la segregación no
    # lineal que pueden pasar por alto las correlaciones simples por eje.
    order = np.argsort(slot_sides, kind="stable")
    quartiles = np.empty(len(order), dtype=int)
    quartiles[order] = np.minimum(
        3, (4 * np.arange(len(order), dtype=int)) // len(order)
    )
    octants = (
        (normalized[:, 0] >= 0.5).astype(int)
        + 2 * (normalized[:, 1] >= 0.5).astype(int)
        + 4 * (normalized[:, 2] >= 0.5).astype(int)
    )
    observed = np.zeros((4, 8), dtype=float)
    np.add.at(observed, (quartiles, octants), 1.0)
    expected = np.outer(np.sum(observed, axis=1), np.sum(observed, axis=0))
    expected /= len(order)
    valid = expected > 0.0
    chi_squared = float(
        np.sum(((observed[valid] - expected[valid]) ** 2) / expected[valid])
    )
    phi_squared = chi_squared / len(order)
    if len(order) > 16:
        corrected_phi_squared = max(
            0.0, phi_squared - (3.0 * 7.0) / (len(order) - 1.0)
        )
        corrected_rows = 4.0 - 9.0 / (len(order) - 1.0)
        corrected_columns = 8.0 - 49.0 / (len(order) - 1.0)
        cramers_v = math.sqrt(
            corrected_phi_squared
            / min(corrected_rows - 1.0, corrected_columns - 1.0)
        )
    else:
        cramers_v = math.sqrt(phi_squared / 3.0)

    objective = (
        3.0 * maximum_correlation
        + 1.5 * cramers_v
        + 0.8 * normalized_volume_cv
        + 0.35 * count_cv
        + 3.0 * center_mean_deviation
        + (1.0 - occupied_fraction)
    )
    return objective, {
        "objective": objective,
        "maximum_absolute_size_position_correlation": maximum_correlation,
        "maximum_absolute_size_axis_spearman": max(axis_correlations),
        "absolute_size_radial_spearman": radial_correlation,
        "size_octant_cramers_v": cramers_v,
        "grid_2x4x2_slot_volume_cv": volume_cv,
        "grid_2x4x2_random_slot_volume_cv": random_volume_cv,
        "grid_2x4x2_normalized_slot_volume_cv": normalized_volume_cv,
        "grid_2x4x2_particle_count_cv": count_cv,
        "grid_2x4x2_occupied_fraction": occupied_fraction,
        "maximum_center_mean_deviation": center_mean_deviation,
    }


def _jitter_cuboctahedra(
    particles: Sequence[PlacedParticle],
    slots: Sequence[CuboctahedralSlot],
    lengths: tuple[float, float, float],
    *,
    seed: int,
    sweeps: int,
    tolerance: float,
) -> tuple[tuple[PlacedParticle, ...], dict[str, Any]]:
    """Difunde cuboctaedros alineados usando su prueba exacta de Minkowski.

    Los cuboctaedros homotéticos de semilado ``a`` se describen mediante
    ``max(|x|)<=a`` y ``sum(|x|)<=2a``. Su suma de Minkowski conserva estas
    desigualdades con ``a=a1+a2``. Así, cada movimiento de Monte Carlo aceptado
    decide exactamente el no solape y permite cruzar los planos de las cajas
    alineadas usados únicamente durante la inicialización.
    """

    if sweeps < 0:
        raise CuboctahedralPackingError("jitter sweeps cannot be negative")
    ordered_particles = sorted(particles, key=lambda item: int(item.particle_id))
    ordered_slots = sorted(slots, key=lambda item: int(item.particle_id))
    if [int(item.particle_id) for item in ordered_particles] != [
        int(item.particle_id) for item in ordered_slots
    ]:
        raise CuboctahedralPackingError("particle and slot identifiers differ")
    centers = np.asarray([item.center for item in ordered_particles], dtype=float)
    scales = np.asarray(
        [item.particle_bounding_side / 2.0 for item in ordered_slots], dtype=float
    )
    upper = np.asarray(lengths, dtype=float)
    rng = np.random.default_rng(seed)
    accepted = 0
    attempted = 0
    for sweep in range(sweeps):
        amplitude = 0.45 if sweep < sweeps // 2 else 0.22
        for index in rng.permutation(len(centers)):
            attempted += 1
            proposal = centers[index] + rng.normal(0.0, amplitude * scales[index], 3)
            proposal = np.minimum(
                np.maximum(proposal, scales[index]), upper - scales[index]
            )
            distances = np.abs(centers - proposal)
            limits = scales + scales[index]
            overlaps = (
                np.max(distances, axis=1) < limits - tolerance
            ) & (np.sum(distances, axis=1) < 2.0 * limits - tolerance)
            overlaps[index] = False
            if np.any(overlaps):
                continue
            centers[index] = proposal
            accepted += 1

    moved: list[PlacedParticle] = []
    displacements: list[float] = []
    for particle, center in zip(ordered_particles, centers):
        displacement = center - particle.center
        displacements.append(float(np.linalg.norm(displacement)))
        moved.append(
            replace(
                particle,
                center=center,
                vertices=particle.vertices + displacement,
                _sat_center=None,
                _sat_radius=None,
                _sat_face_axes=None,
                _sat_edge_vectors=None,
            )
        )
    internal_planes = [lengths[1] * index / 4.0 for index in range(1, 4)]
    crossing_counts = {
        format(plane, ".12g"): int(
            np.count_nonzero(np.abs(centers[:, 1] - plane) < scales - tolerance)
        )
        for plane in internal_planes
    }
    return tuple(moved), {
        "method": "exact_axis_aligned_cuboctahedron_monte_carlo_diffusion",
        "seed": int(seed),
        "sweeps": sweeps,
        "attempted_moves": attempted,
        "accepted_moves": accepted,
        "acceptance_fraction": accepted / attempted if attempted else 0.0,
        "mean_center_displacement": float(np.mean(displacements)),
        "maximum_center_displacement": max(displacements, default=0.0),
        "former_stratum_plane_crossing_counts": crossing_counts,
        "all_former_stratum_planes_crossed": all(
            value > 0 for value in crossing_counts.values()
        ),
    }


def _event_chain_cuboctahedra(
    particles: Sequence[PlacedParticle],
    slots: Sequence[CuboctahedralSlot],
    lengths: tuple[float, float, float],
    *,
    seed: int,
    chains_per_particle: int,
    tolerance: float,
) -> tuple[tuple[PlacedParticle, ...], dict[str, Any]]:
    """Aplica cadenas de eventos por coordenada sin rechazo a partículas rígidas."""

    ordered_particles = sorted(particles, key=lambda item: int(item.particle_id))
    ordered_slots = sorted(slots, key=lambda item: int(item.particle_id))
    centers = np.asarray([item.center for item in ordered_particles], dtype=float)
    initial_centers = np.array(centers, copy=True)
    scales = np.asarray(
        [item.particle_bounding_side / 2.0 for item in ordered_slots], dtype=float
    )
    upper = np.asarray(lengths, dtype=float)
    rng = np.random.default_rng(seed)
    chain_count = chains_per_particle * len(centers)
    collision_events = 0
    wall_events = 0
    transported_distance = 0.0
    for _ in range(chain_count):
        axis = int(rng.integers(0, 3))
        sign = 1.0 if int(rng.integers(0, 2)) else -1.0
        active = int(rng.integers(0, len(centers)))
        remaining = float(rng.uniform(0.15, 0.45) * upper[axis])
        event_limit = 4 * len(centers)
        for _event in range(event_limit):
            if remaining <= tolerance:
                break
            wall_gap = (
                upper[axis] - scales[active] - centers[active, axis]
                if sign > 0.0
                else centers[active, axis] - scales[active]
            )
            other_axes = [value for value in range(3) if value != axis]
            transverse = np.abs(
                centers[:, other_axes] - centers[active, other_axes]
            )
            limits = scales + scales[active]
            threshold = np.minimum(
                limits, 2.0 * limits - np.sum(transverse, axis=1)
            )
            compatible = (
                (threshold > tolerance)
                & (transverse[:, 0] < limits - tolerance)
                & (transverse[:, 1] < limits - tolerance)
            )
            ahead = sign * (centers[:, axis] - centers[active, axis])
            gaps = ahead - threshold
            candidates = compatible & (ahead > tolerance) & (gaps >= -tolerance)
            candidates[active] = False
            if np.any(candidates):
                masked = np.where(candidates, np.maximum(gaps, 0.0), np.inf)
                hit = int(np.argmin(masked))
                collision_gap = float(masked[hit])
            else:
                hit = -1
                collision_gap = float("inf")
            distance = min(remaining, max(0.0, wall_gap), collision_gap)
            centers[active, axis] += sign * distance
            transported_distance += distance
            remaining -= distance
            if remaining <= tolerance:
                break
            if wall_gap <= collision_gap + tolerance:
                wall_events += 1
                break
            active = hit
            collision_events += 1
        else:
            raise CuboctahedralPackingError("event chain exceeded its safety limit")

    moved: list[PlacedParticle] = []
    for particle, center in zip(ordered_particles, centers):
        displacement = center - particle.center
        moved.append(
            replace(
                particle,
                center=center,
                vertices=particle.vertices + displacement,
                _sat_center=None,
                _sat_radius=None,
                _sat_face_axes=None,
                _sat_edge_vectors=None,
            )
        )
    net = np.linalg.norm(centers - initial_centers, axis=1)
    internal_planes = [lengths[1] * index / 4.0 for index in range(1, 4)]
    crossing_counts = {
        format(plane, ".12g"): int(
            np.count_nonzero(np.abs(centers[:, 1] - plane) < scales - tolerance)
        )
        for plane in internal_planes
    }
    return tuple(moved), {
        "method": "exact_coordinate_event_chain_monte_carlo",
        "seed": int(seed),
        "chain_count": chain_count,
        "collision_events": collision_events,
        "wall_events": wall_events,
        "transported_distance": float(transported_distance),
        "mean_additional_center_displacement": float(np.mean(net)),
        "maximum_additional_center_displacement": float(np.max(net)),
        "former_stratum_plane_crossing_counts": crossing_counts,
        "all_former_stratum_planes_crossed": all(
            value > 0 for value in crossing_counts.values()
        ),
    }


def pack_cuboctahedral_particles(
    inclusions: Sequence[object],
    box: object,
    *,
    clearance: float | None = None,
    tolerance: float = 1.0e-9,
    seed: int = 0,
    layout_candidates: int = 128,
    spatial_stratification: bool = True,
    decorrelation_sweeps: int = 512,
    event_chains_per_particle: int = 4,
) -> CuboctahedralPackingResult:
    """Empaqueta cuboctaedros de volumen exacto en celdas guillotina aleatorias.

    La aleatorización refleja cada división hacia una esquina determinada por
    la semilla. Las dimensiones de las cajas hijas y el árbol canónico no cambian,
    por lo que se conserva la prueba de contención, capacidad y no solape. Se
    puntúan varias disposiciones reflejadas económicas y se elige la menos segregada.
    """

    lengths = _box_lengths(box)
    if not inclusions:
        raise CuboctahedralPackingError("at least one inclusion is required")
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise CuboctahedralPackingError("tolerance must be finite and non-negative")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise CuboctahedralPackingError("seed must be an integer")
    if (
        isinstance(layout_candidates, bool)
        or not isinstance(layout_candidates, int)
        or layout_candidates < 1
    ):
        raise CuboctahedralPackingError("layout_candidates must be a positive integer")
    if (
        isinstance(decorrelation_sweeps, bool)
        or not isinstance(decorrelation_sweeps, int)
        or decorrelation_sweeps < 0
    ):
        raise CuboctahedralPackingError("decorrelation_sweeps must be a non-negative integer")
    if (
        isinstance(event_chains_per_particle, bool)
        or not isinstance(event_chains_per_particle, int)
        or event_chains_per_particle < 0
    ):
        raise CuboctahedralPackingError(
            "event_chains_per_particle must be a non-negative integer"
        )
    if clearance is None:
        clearance = max(lengths) * 1.0e-8
    if not math.isfinite(clearance) or clearance < 0.0:
        raise CuboctahedralPackingError("clearance must be finite and non-negative")
    elongated = [
        int(_value(item, "particle_id"))
        for item in inclusions
        if bool(_value(item, "elongated"))
    ]
    if elongated:
        raise CuboctahedralPackingError(
            f"cuboctahedral packing requires non-elongated inclusions; got {elongated[:8]}"
        )
    ranked: list[tuple[float, float, object]] = []
    for inclusion in inclusions:
        target = float(_value(inclusion, "target_measure"))
        particle_id = int(_value(inclusion, "particle_id"))
        if not math.isfinite(target) or target <= 0.0:
            raise CuboctahedralPackingError(
                f"particle {particle_id} has invalid target volume"
            )
        scale = (target / _TEMPLATE_VOLUME) ** (1.0 / 3.0)
        slot_side = 2.0 * scale + 2.0 * clearance
        ranked.append((slot_side, scale, inclusion))
    ranked.sort(
        key=lambda item: (-item[0], int(_value(item[2], "particle_id")))
    )
    requested_slot_volume = math.fsum(side**3 for side, _, _ in ranked)
    if requested_slot_volume > math.prod(lengths) * (1.0 + tolerance):
        raise CuboctahedralPackingError(
            "cuboctahedral bounding slots exceed the specimen volume"
        )

    # Prefiere los estratos espaciales factibles más finos y equilibrados por clase.
    # G1 recurre a cuatro estratos de 100 x 50 x 100; gradaciones más finas usan 16.
    # Los casos difíciles de G1 usan menos celdas y parten de una mezcla local mejor.
    # La difusión posterior de partículas rígidas borra los planos temporales.
    if spatial_stratification and len(ranked) >= 16:
        rejected_strata: list[dict[str, object]] = []
        for grid in ((2, 4, 2), (2, 2, 2), (1, 4, 1), (1, 2, 1)):
            slab_count = math.prod(grid)
            slab_lengths = tuple(
                lengths[axis] / grid[axis] for axis in range(3)
            )
            if ranked[0][0] > min(slab_lengths) + tolerance:
                rejected_strata.append(
                    {
                        "grid": list(grid),
                        "reason": "largest slot does not fit",
                    }
                )
                continue
            class_totals: dict[int, float] = {}
            for slot_side, _scale, inclusion in ranked:
                class_id = int(_value(inclusion, "class_id"))
                class_totals[class_id] = (
                    class_totals.get(class_id, 0.0) + slot_side**3
                )
            slab_loads = np.zeros(slab_count, dtype=float)
            class_loads = {
                class_id: np.zeros(slab_count, dtype=float)
                for class_id in class_totals
            }
            slab_items: list[list[tuple[float, float, object]]] = [
                [] for _ in range(slab_count)
            ]
            assignment_rng = np.random.default_rng(
                derive_subseed(
                    int(seed), "cuboctahedral_stratified_assignment", slab_count
                )
            )
            for item in ranked:
                slot_side, _scale, inclusion = item
                class_id = int(_value(inclusion, "class_id"))
                candidate_scores = (
                    slab_loads / requested_slot_volume
                    + 0.5 * class_loads[class_id] / class_totals[class_id]
                )
                available = np.flatnonzero(
                    np.isclose(
                        candidate_scores,
                        float(np.min(candidate_scores)),
                        rtol=0.0,
                        atol=1.0e-15,
                    )
                )
                slab_index = int(assignment_rng.choice(available))
                slot_volume = slot_side**3
                slab_items[slab_index].append(item)
                slab_loads[slab_index] += slot_volume
                class_loads[class_id][slab_index] += slot_volume

            packed_slabs: list[CuboctahedralPackingResult] = []
            rejection: str | None = None
            for slab_index, items in enumerate(slab_items):
                try:
                    packed_slabs.append(
                        pack_cuboctahedral_particles(
                            [item[2] for item in items],
                            slab_lengths,
                            clearance=clearance,
                            tolerance=tolerance,
                            seed=derive_subseed(
                                int(seed),
                                "cuboctahedral_stratified_slab",
                                slab_count + slab_index,
                            ),
                            layout_candidates=layout_candidates,
                            spatial_stratification=False,
                            decorrelation_sweeps=0,
                            event_chains_per_particle=0,
                        )
                    )
                except CuboctahedralPackingError as exc:
                    rejection = f"slab {slab_index}: {exc}"
                    break
            if rejection is not None:
                rejected_strata.append(
                    {"grid": list(grid), "reason": rejection}
                )
                continue

            physical_coordinates = tuple(
                product(*(range(count) for count in grid))
            )
            physical_order = np.random.default_rng(
                derive_subseed(
                    int(seed), "cuboctahedral_stratified_permutation", slab_count
                )
            ).permutation(slab_count)
            rotations = (
                (1.0, 1.0, 1.0),
                (-1.0, -1.0, 1.0),
                (-1.0, 1.0, -1.0),
                (1.0, -1.0, -1.0),
            )
            best_rotation_layout: tuple[
                float, tuple[int, ...], dict[str, float]
            ] | None = None
            if slab_count <= 4:
                rotation_candidates = product(
                    range(len(rotations)), repeat=slab_count
                )
            else:
                rotation_rng = np.random.default_rng(
                    derive_subseed(
                        int(seed), "cuboctahedral_stratified_rotations", slab_count
                    )
                )
                rotation_candidates = (
                    tuple(int(value) for value in rotation_rng.integers(0, 4, slab_count))
                    for _ in range(layout_candidates)
                )
            for rotation_indices in rotation_candidates:
                candidate_centers: list[np.ndarray] = []
                candidate_sides: list[float] = []
                for slab_index, packed in enumerate(packed_slabs):
                    signs = np.asarray(rotations[rotation_indices[slab_index]])
                    coordinate = physical_coordinates[
                        int(physical_order[slab_index])
                    ]
                    offset = np.asarray(
                        [
                            coordinate[axis] * slab_lengths[axis]
                            for axis in range(3)
                        ]
                    )
                    slab_center = np.asarray(slab_lengths) / 2.0
                    candidate_centers.extend(
                        slab_center
                        + signs * (particle.center - slab_center)
                        + offset
                        for particle in packed.particles
                    )
                    candidate_sides.extend(slot.slot_side for slot in packed.slots)
                objective, score = _layout_score(
                    np.asarray(candidate_centers),
                    np.asarray(candidate_sides),
                    lengths,
                )
                candidate = (objective, rotation_indices, score)
                if (
                    best_rotation_layout is None
                    or candidate[:2] < best_rotation_layout[:2]
                ):
                    best_rotation_layout = candidate
            assert best_rotation_layout is not None
            _, selected_rotations, spatial_score = best_rotation_layout

            best_permutation_layout: tuple[
                float, tuple[int, ...], dict[str, float]
            ] | None = None
            permutation_candidates = (
                permutations(range(slab_count))
                if slab_count <= 4
                else (tuple(int(value) for value in physical_order),)
            )
            for candidate_order in permutation_candidates:
                candidate_centers = []
                candidate_sides = []
                for slab_index, packed in enumerate(packed_slabs):
                    signs = np.asarray(rotations[selected_rotations[slab_index]])
                    coordinate = physical_coordinates[
                        candidate_order[slab_index]
                    ]
                    offset = np.asarray(
                        [
                            coordinate[axis] * slab_lengths[axis]
                            for axis in range(3)
                        ]
                    )
                    slab_center = np.asarray(slab_lengths) / 2.0
                    candidate_centers.extend(
                        slab_center
                        + signs * (particle.center - slab_center)
                        + offset
                        for particle in packed.particles
                    )
                    candidate_sides.extend(slot.slot_side for slot in packed.slots)
                objective, score = _layout_score(
                    np.asarray(candidate_centers),
                    np.asarray(candidate_sides),
                    lengths,
                )
                candidate = (objective, candidate_order, score)
                if (
                    best_permutation_layout is None
                    or candidate[:2] < best_permutation_layout[:2]
                ):
                    best_permutation_layout = candidate
            assert best_permutation_layout is not None
            _, selected_order, spatial_score = best_permutation_layout
            physical_order = np.asarray(selected_order, dtype=int)

            particles: list[PlacedParticle] = []
            slots: list[CuboctahedralSlot] = []
            for slab_index, packed in enumerate(packed_slabs):
                signs = np.asarray(rotations[selected_rotations[slab_index]])
                rotation = np.diag(signs)
                slab_center = np.asarray(slab_lengths) / 2.0
                coordinate = physical_coordinates[
                    int(physical_order[slab_index])
                ]
                offset = np.asarray(
                    [
                        coordinate[axis] * slab_lengths[axis]
                        for axis in range(3)
                    ]
                )
                particles.extend(
                    replace(
                        particle,
                        center=(
                            slab_center
                            + signs * (particle.center - slab_center)
                            + offset
                        ),
                        vertices=(
                            slab_center
                            + signs * (particle.vertices - slab_center)
                            + offset
                        ),
                        orientation=rotation @ np.asarray(particle.orientation),
                        _sat_center=None,
                        _sat_radius=None,
                        _sat_face_axes=None,
                        _sat_edge_vectors=None,
                    )
                    for particle in packed.particles
                )
                slots.extend(
                    replace(
                        slot,
                        lower=tuple(
                            np.minimum(
                                slab_center
                                + signs * (np.asarray(slot.lower) - slab_center),
                                slab_center
                                + signs * (np.asarray(slot.upper) - slab_center),
                            )
                            + offset
                        ),
                        upper=tuple(
                            np.maximum(
                                slab_center
                                + signs * (np.asarray(slot.lower) - slab_center),
                                slab_center
                                + signs * (np.asarray(slot.upper) - slab_center),
                            )
                            + offset
                        ),
                    )
                    for slot in packed.slots
                )
            particles.sort(key=lambda item: int(item.particle_id))
            slots.sort(key=lambda item: item.particle_id)
            particles_tuple, diffusion_report = _jitter_cuboctahedra(
                particles,
                slots,
                lengths,
                seed=derive_subseed(
                    int(seed), "cuboctahedral_post_stratification_diffusion"
                ),
                sweeps=decorrelation_sweeps,
                tolerance=max(tolerance * max(lengths), 1.0e-13),
            )
            particles_tuple, event_chain_report = _event_chain_cuboctahedra(
                particles_tuple,
                slots,
                lengths,
                seed=derive_subseed(
                    int(seed), "cuboctahedral_event_chain_diffusion"
                ),
                chains_per_particle=event_chains_per_particle,
                tolerance=max(tolerance * max(lengths), 1.0e-13),
            )
            particles = list(particles_tuple)
            _, spatial_score = _layout_score(
                np.asarray([item.center for item in particles]),
                np.asarray([item.slot_side for item in slots]),
                lengths,
            )
            final_centers = np.asarray([item.center for item in particles])
            final_scales = np.asarray(
                [item.particle_bounding_side / 2.0 for item in slots]
            )
            stratum_plane_crossings: dict[str, int] = {}
            for axis, count in enumerate(grid):
                for plane_index in range(1, count):
                    plane = lengths[axis] * plane_index / count
                    stratum_plane_crossings[
                        f"axis_{axis}@{format(plane, '.12g')}"
                    ] = int(
                        np.count_nonzero(
                            np.abs(final_centers[:, axis] - plane)
                            < final_scales - max(tolerance * max(lengths), 1.0e-13)
                        )
                    )
            aggregate_measure = math.fsum(
                item.target_measure for item in particles
            )
            report = {
                "valid": True,
                "strategy": "randomized_stratified_cuboctahedral_guillotine_fallback",
                "spatial_randomization": "adaptive_seeded_class_balanced_strata_then_exact_hard_particle_diffusion",
                "spatial_seed": int(seed),
                "layout_candidate_count_per_stratum": layout_candidates,
                "spatial_score": spatial_score,
                "stratification_grid": list(grid),
                "stratification_class_balanced": True,
                "stratification_is_initialization_only": True,
                "post_stratification_diffusion": diffusion_report,
                "post_stratification_event_chains": event_chain_report,
                "former_stratification_plane_crossing_counts": stratum_plane_crossings,
                "all_former_stratification_planes_crossed": all(
                    value > 0 for value in stratum_plane_crossings.values()
                ),
                "reported_slots_are_initialization_slots_only": True,
                "stratum_particle_counts": [
                    len(item.particles) for item in packed_slabs
                ],
                "stratum_slot_fractions": [
                    float(item.report["bounding_slot_fraction"])
                    for item in packed_slabs
                ],
                "stratum_selected_layout_candidates": [
                    int(item.report["selected_layout_candidate"])
                    for item in packed_slabs
                ],
                "stratum_rigid_rotation_indices": list(selected_rotations),
                "stratum_physical_order": [int(value) for value in physical_order],
                "rejected_finer_stratifications": rejected_strata,
                "canonical_tree_preserved_within_each_stratum": True,
                "dimension": 3,
                "particle_count": len(particles),
                "box": list(lengths),
                "box_measure": math.prod(lengths),
                "aggregate_measure": aggregate_measure,
                "aggregate_fraction": aggregate_measure / math.prod(lengths),
                "matrix_measure": math.prod(lengths) - aggregate_measure,
                "particle_face_count": len(_TEMPLATE_FACETS),
                "maximum_aspect_ratio": max(
                    item.aspect_ratio for item in particles
                ),
                "bounding_cube_fill": _BOUNDING_FILL,
                "bounding_slot_fraction": requested_slot_volume / math.prod(lengths),
                "clearance": clearance,
                "remaining_free_box_count": sum(
                    int(item.report["remaining_free_box_count"])
                    for item in packed_slabs
                ),
                "slots": [slot.__dict__ for slot in slots],
            }
            return CuboctahedralPackingResult(tuple(particles), tuple(slots), report)

    split_tolerance = max(tolerance * max(lengths), 1.0e-13)
    canonical_boxes: list[_FreeBox] = [_FreeBox((0.0, 0.0, 0.0), lengths)]
    plan: list[tuple[int, tuple[int, int, int], float, float, object]] = []
    for ordinal, (slot_side, scale, inclusion) in enumerate(ranked, start=1):
        selected = _select_slot(canonical_boxes, slot_side, split_tolerance)
        particle_id = int(_value(inclusion, "particle_id"))
        if selected is None:
            raise CuboctahedralPackingError(
                f"particle {particle_id} cannot be packed at rank {ordinal}; "
                f"slot side {slot_side:.17g}"
            )
        free_index, order = selected
        container = canonical_boxes.pop(free_index)
        _, _, children = _split_box(
            container, slot_side, order, split_tolerance
        )
        canonical_boxes.extend(children)
        plan.append((free_index, order, slot_side, scale, inclusion))

    slot_sides = np.asarray([item[2] for item in plan], dtype=float)
    best_layout: tuple[
        float,
        int,
        dict[str, float],
        list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[int, int, int]]],
        int,
    ] | None = None
    for candidate_index in range(layout_candidates):
        rng = np.random.default_rng(
            derive_subseed(int(seed), "cuboctahedral_reflected_layout", candidate_index)
        )
        free_boxes: list[_FreeBox] = [_FreeBox((0.0, 0.0, 0.0), lengths)]
        layout: list[
            tuple[
                tuple[float, float, float],
                tuple[float, float, float],
                tuple[int, int, int],
            ]
        ] = []
        centers: list[np.ndarray] = []
        for free_index, order, slot_side, _scale, _inclusion in plan:
            container = free_boxes.pop(free_index)
            corner = tuple(int(value) for value in rng.integers(0, 2, size=3))
            slot_lower, slot_upper, children = _split_box(
                container, slot_side, order, split_tolerance, corner
            )
            free_boxes.extend(children)
            layout.append((slot_lower, slot_upper, corner))
            centers.append(
                (np.asarray(slot_lower) + np.asarray(slot_upper)) / 2.0
            )
        objective, score = _layout_score(
            np.asarray(centers), slot_sides, lengths
        )
        candidate = (
            objective,
            candidate_index,
            score,
            layout,
            len(free_boxes),
        )
        if best_layout is None or candidate[:2] < best_layout[:2]:
            best_layout = candidate

    assert best_layout is not None
    _, selected_layout_index, spatial_score, layout, remaining_free_boxes = best_layout
    particles: list[PlacedParticle] = []
    slots: list[CuboctahedralSlot] = []
    for plan_item, layout_item in zip(plan, layout):
        _free_index, _order, slot_side, scale, inclusion = plan_item
        slot_lower, slot_upper, corner = layout_item
        particle_id = int(_value(inclusion, "particle_id"))
        center = (np.asarray(slot_lower) + np.asarray(slot_upper)) / 2.0
        vertices = center + scale * _TEMPLATE_VERTICES
        measured = polyhedron_volume(vertices, _TEMPLATE_FACETS)
        target = float(_value(inclusion, "target_measure"))
        if not math.isclose(
            measured,
            target,
            rel_tol=2.0e-10,
            abs_tol=2.0e-12 * math.prod(lengths),
        ):
            raise CuboctahedralPackingError(
                f"particle {particle_id} volume {measured:.17g} != {target:.17g}"
            )
        particle = PlacedParticle(
            particle_id=particle_id,
            class_id=int(_value(inclusion, "class_id")),
            size_bin=str(_value(inclusion, "size_bin")),
            diameter=float(_value(inclusion, "diameter")),
            target_measure=target,
            elongated=False,
            target_aspect_ratio=_value(inclusion, "target_aspect_ratio"),
            center=center,
            orientation=np.eye(3),
            vertices=vertices,
            facets=_TEMPLATE_FACETS,
            aspect_ratio=measure_aspect_ratio(vertices),
            measure=measured,
        )
        particles.append(particle)
        slots.append(
            CuboctahedralSlot(
                particle_id=particle_id,
                lower=slot_lower,
                upper=slot_upper,
                particle_bounding_side=2.0 * scale,
                slot_side=slot_side,
                corner=corner,
            )
        )
    particles.sort(key=lambda item: int(item.particle_id))
    slots.sort(key=lambda item: item.particle_id)
    aggregate_measure = math.fsum(item.target_measure for item in particles)
    report = {
        "valid": True,
        "strategy": "randomized_cuboctahedral_guillotine_fallback",
        "spatial_randomization": "best_of_seeded_isomorphic_corner_reflections",
        "spatial_seed": int(seed),
        "layout_candidate_count": layout_candidates,
        "selected_layout_candidate": selected_layout_index,
        "spatial_score": spatial_score,
        "canonical_tree_preserved": True,
        "dimension": 3,
        "particle_count": len(particles),
        "box": list(lengths),
        "box_measure": math.prod(lengths),
        "aggregate_measure": aggregate_measure,
        "aggregate_fraction": aggregate_measure / math.prod(lengths),
        "matrix_measure": math.prod(lengths) - aggregate_measure,
        "particle_face_count": len(_TEMPLATE_FACETS),
        "maximum_aspect_ratio": max(item.aspect_ratio for item in particles),
        "bounding_cube_fill": _BOUNDING_FILL,
        "bounding_slot_fraction": requested_slot_volume / math.prod(lengths),
        "clearance": clearance,
        "remaining_free_box_count": remaining_free_boxes,
        "slots": [slot.__dict__ for slot in slots],
    }
    return CuboctahedralPackingResult(tuple(particles), tuple(slots), report)


__all__ = [
    "CuboctahedralPackingError",
    "CuboctahedralPackingResult",
    "CuboctahedralSlot",
    "pack_cuboctahedral_particles",
]
