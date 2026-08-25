"""Topologia y geometria de teselaciones Neper ``.tess``.

El lector cubre las teselaciones lineales 2D y 3D que Neper 5 escribe para
Voronoi/Laguerre en formato TESS 3.5.  Neper representa una celda 2D mediante
una entidad ``**face`` y una celda 3D mediante ``**polyhedron``.  El modulo
conserva las orientaciones firmadas de aristas y caras y expone una sola
representacion para ambas dimensiones.

Las celdas de Voronoi/Laguerre son convexas.  La comprobacion tridimensional
de que el centroide esta dentro de la celda usa esa propiedad (semiespacios de
las caras); no pretende validar poliedros generales no convexos ni caras
curvas.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
from types import MappingProxyType
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple, Union

import numpy as np


Point = Tuple[float, float, float]
BBox = Tuple[Point, Point]


class TessellationParseError(ValueError):
    """Un archivo TESS no satisface el subconjunto lineal soportado."""


@dataclass(frozen=True)
class Vertex:
    """Vertice TESS; las coordenadas siempre se guardan como XYZ."""

    id: int
    coordinates: Point
    boundary_names: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Edge:
    """Arista con la orientacion global escrita por Neper."""

    id: int
    vertex_ids: Tuple[int, int]
    boundary_names: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Seed:
    """Semilla Laguerre escrita por Neper en orden interno estable."""

    id: int
    coordinates: Point
    weight: float


@dataclass(frozen=True)
class FaceGeometry:
    area: float
    centroid: Point
    normal: Point
    bbox: BBox
    min_edge_length: float
    closed: bool
    degenerate: bool
    planarity_error: float
    problems: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Face:
    """Cara orientada.

    ``edge_ids`` conserva el signo del TESS.  Un identificador negativo usa
    la arista global en sentido inverso.  ``vertex_ids`` contiene el orden que
    Neper escribe en la cabecera de la cara.
    """

    id: int
    vertex_ids: Tuple[int, ...]
    edge_ids: Tuple[int, ...]
    plane_equation: Tuple[float, ...]
    geometry: FaceGeometry
    boundary_names: Tuple[str, ...] = ()

    @property
    def area(self) -> float:
        return self.geometry.area

    @property
    def centroid(self) -> Point:
        return self.geometry.centroid

    @property
    def normal(self) -> Point:
        return self.geometry.normal

    @property
    def bbox(self) -> BBox:
        return self.geometry.bbox

    @property
    def min_edge_length(self) -> float:
        return self.geometry.min_edge_length

    @property
    def closed(self) -> bool:
        return self.geometry.closed

    @property
    def degenerate(self) -> bool:
        return self.geometry.degenerate


@dataclass(frozen=True)
class CellGeometry:
    """Metricas geometricas y validaciones de una celda."""

    dimension: int
    measure: float
    signed_measure: float
    centroid: Point
    bbox: BBox
    min_edge_length: float
    min_face_area: Union[float, None]
    orientation: int
    closed: bool
    degenerate: bool
    centroid_inside: bool
    problems: Tuple[str, ...] = ()

    @property
    def area(self) -> Union[float, None]:
        return self.measure if self.dimension == 2 else None

    @property
    def volume(self) -> Union[float, None]:
        return self.measure if self.dimension == 3 else None

    @property
    def valid(self) -> bool:
        return self.closed and not self.degenerate and self.centroid_inside


@dataclass(frozen=True)
class Cell:
    """Relacion entre una celda y sus entidades topologicas."""

    id: int
    neper_entity_id: int
    vertex_ids: Tuple[int, ...]
    edge_ids: Tuple[int, ...]
    face_ids: Tuple[int, ...]
    geometry: CellGeometry
    boundary_names: Tuple[str, ...] = ()

    @property
    def logical_cell_id(self) -> int:
        return self.id

    @property
    def measure(self) -> float:
        return self.geometry.measure

    @property
    def signed_measure(self) -> float:
        return self.geometry.signed_measure

    @property
    def area(self) -> Union[float, None]:
        return self.geometry.area

    @property
    def volume(self) -> Union[float, None]:
        return self.geometry.volume

    @property
    def centroid(self) -> Point:
        return self.geometry.centroid

    @property
    def bbox(self) -> BBox:
        return self.geometry.bbox

    @property
    def min_edge_length(self) -> float:
        return self.geometry.min_edge_length

    @property
    def min_face_area(self) -> Union[float, None]:
        return self.geometry.min_face_area

    @property
    def orientation(self) -> int:
        return self.geometry.orientation

    @property
    def closed(self) -> bool:
        return self.geometry.closed

    @property
    def degenerate(self) -> bool:
        return self.geometry.degenerate

    @property
    def centroid_inside(self) -> bool:
        return self.geometry.centroid_inside

    @property
    def valid(self) -> bool:
        return self.geometry.valid

    @property
    def problems(self) -> Tuple[str, ...]:
        return self.geometry.problems


@dataclass(frozen=True)
class Boundary:
    """Asociacion de una entidad del dominio con entidades de teselacion."""

    name: str
    dimension: int
    domain_entity_id: Union[int, None]
    entity_ids: Tuple[int, ...]


@dataclass(frozen=True)
class ConvexCellData:
    """Adaptador sin dependencias para ``particle_geometry.ConvexCell``.

    En 2D ``vertices`` contiene XY en orden ciclico y ``facets`` queda vacio.
    En 3D contiene XYZ y caras orientadas mediante indices locales base cero.
    """

    cell_id: int
    vertices: Tuple[Tuple[float, ...], ...]
    facets: Tuple[Tuple[int, ...], ...]


@dataclass(frozen=True)
class NeperTopology:
    """Representacion estructurada comun de una teselacion 2D/3D."""

    dimension: int
    vertices: Mapping[int, Vertex]
    seeds: Mapping[int, Seed]
    edges: Mapping[int, Edge]
    faces: Mapping[int, Face]
    cells: Mapping[int, Cell]
    boundaries: Mapping[str, Boundary]
    edge_cells: Mapping[int, Tuple[int, ...]]
    face_cells: Mapping[int, Tuple[int, ...]]
    particle_to_neper_entity: Mapping[int, int]
    neper_entity_to_particle: Mapping[int, int]
    source: str = "<string>"
    tolerance: float = 1e-12

    @property
    def boundary(self) -> Mapping[str, Boundary]:
        """Alias singular para consumidores que modelan una sola frontera."""

        return self.boundaries

    @property
    def polygons(self) -> Mapping[int, Cell]:
        return self.cells if self.dimension == 2 else MappingProxyType({})

    @property
    def polyhedra(self) -> Mapping[int, Cell]:
        return self.cells if self.dimension == 3 else MappingProxyType({})

    @property
    def valid(self) -> bool:
        return bool(self.cells) and all(cell.valid for cell in self.cells.values())

    @property
    def logical_cell_id_to_neper_entity_id(self) -> Mapping[int, int]:
        return self.particle_to_neper_entity

    @property
    def neper_entity_id_to_logical_cell_id(self) -> Mapping[int, int]:
        return self.neper_entity_to_particle

    @property
    def cell_ids_in_neper_entity_order(self) -> Tuple[int, ...]:
        return tuple(
            self.neper_entity_to_particle[value]
            for value in range(1, len(self.cells) + 1)
        )

    def neper_entity_id(self, particle_id: int) -> int:
        """Devuelve la posicion interna asociada a una etiqueta fisica."""

        try:
            return self.particle_to_neper_entity[particle_id]
        except KeyError as exc:
            raise KeyError(f"No existe la celda logica {particle_id}") from exc

    def particle_id(self, neper_entity_id: int) -> int:
        """Devuelve la etiqueta fisica asociada a una entidad interna."""

        try:
            return self.neper_entity_to_particle[neper_entity_id]
        except KeyError as exc:
            raise KeyError(f"No existe la entidad Neper {neper_entity_id}") from exc

    def cell_geometry(
        self, cell_id: int, tolerance: Union[float, None] = None
    ) -> CellGeometry:
        """Devuelve las metricas, recalculandolas si cambia la tolerancia."""

        try:
            cell = self.cells[cell_id]
        except KeyError as exc:
            raise KeyError(f"No existe la celda {cell_id}") from exc
        if tolerance is None or tolerance == self.tolerance:
            return cell.geometry
        _validate_tolerance(tolerance)
        raw_faces = cell.face_ids
        recalculated_faces = dict(self.faces)
        for signed_face_id in raw_faces:
            face = self.faces[abs(signed_face_id)]
            raw_face = _RawFace(
                face.id,
                face.vertex_ids,
                face.edge_ids,
                face.plane_equation,
            )
            recalculated_faces[face.id] = replace(
                face,
                geometry=_face_geometry(
                    raw_face, self.vertices, self.edges, tolerance
                ),
            )
        return _cell_geometry(
            self.dimension,
            raw_faces,
            self.vertices,
            self.edges,
            recalculated_faces,
            tolerance,
        )

    def analyze_cells(
        self, tolerance: Union[float, None] = None
    ) -> Mapping[int, CellGeometry]:
        return MappingProxyType(
            {
                cell_id: self.cell_geometry(cell_id, tolerance)
                for cell_id in self.cells
            }
        )

    def cell_points(self, cell_id: int) -> np.ndarray:
        """Coordenadas XYZ de los vertices unicos de una celda."""

        cell = self.cells[cell_id]
        return np.asarray(
            [self.vertices[vertex_id].coordinates for vertex_id in cell.vertex_ids],
            dtype=float,
        )

    def oriented_face_vertex_ids(
        self, signed_face_id: int
    ) -> Tuple[int, ...]:
        """Orden de vertices tras aplicar el signo de una cara de celda."""

        face = self.faces[abs(signed_face_id)]
        loop, closed, _ = _face_vertex_loop(face, self.edges)
        if not closed:
            loop = face.vertex_ids
        return tuple(reversed(loop)) if signed_face_id < 0 else loop

    def to_convex_cell_data(self, cell_id: int) -> ConvexCellData:
        """Adapta una celda al protocolo consumido por ``particle_geometry``."""

        try:
            cell = self.cells[cell_id]
        except KeyError as exc:
            raise KeyError(f"No existe la celda {cell_id}") from exc
        if self.dimension == 2:
            loop = self.oriented_face_vertex_ids(cell.face_ids[0])
            points = tuple(
                self.vertices[vertex_id].coordinates[:2] for vertex_id in loop
            )
            return ConvexCellData(cell_id, points, ())

        ordered_vertex_ids = cell.vertex_ids
        local_index = {
            vertex_id: index for index, vertex_id in enumerate(ordered_vertex_ids)
        }
        points = tuple(
            self.vertices[vertex_id].coordinates for vertex_id in ordered_vertex_ids
        )
        facets = tuple(
            tuple(local_index[vertex_id] for vertex_id in self.oriented_face_vertex_ids(face_id))
            for face_id in cell.face_ids
        )
        return ConvexCellData(cell_id, points, facets)


@dataclass(frozen=True)
class _RawFace:
    id: int
    vertex_ids: Tuple[int, ...]
    edge_ids: Tuple[int, ...]
    plane_equation: Tuple[float, ...]


def _validate_tolerance(tolerance: float) -> None:
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance debe ser finita y estrictamente positiva")


def _fail(source: str, message: str, line_number: Union[int, None] = None) -> None:
    where = f"{source}:{line_number}" if line_number is not None else source
    raise TessellationParseError(f"{where}: {message}")


def _next_nonempty(lines: Sequence[str], cursor: int, source: str) -> int:
    while cursor < len(lines) and not lines[cursor].strip():
        cursor += 1
    if cursor >= len(lines):
        _fail(source, "fin inesperado del archivo")
    return cursor


def _section(lines: Sequence[str], marker: str, source: str) -> int:
    for index, line in enumerate(lines):
        if line.strip() == marker:
            return index
    _fail(source, f"falta la seccion {marker}")
    raise AssertionError("inalcanzable")


def _positive_count(token: str, source: str, line_number: int, what: str) -> int:
    try:
        value = int(token)
    except ValueError:
        _fail(source, f"conteo invalido de {what}: {token!r}", line_number)
    if value < 0:
        _fail(source, f"conteo negativo de {what}: {value}", line_number)
    return value


def _unique_insert(
    mapping: Dict[int, object], key: int, value: object, source: str, what: str
) -> None:
    if key <= 0:
        _fail(source, f"identificador no positivo de {what}: {key}")
    if key in mapping:
        _fail(source, f"identificador duplicado de {what}: {key}")
    mapping[key] = value


def _parse_vertices(lines: Sequence[str], source: str) -> Dict[int, Vertex]:
    start = _section(lines, "**vertex", source)
    count_line = _next_nonempty(lines, start + 1, source)
    count = _positive_count(
        lines[count_line].split()[0], source, count_line + 1, "vertices"
    )
    result: Dict[int, Vertex] = {}
    cursor = count_line + 1
    for _ in range(count):
        cursor = _next_nonempty(lines, cursor, source)
        fields = lines[cursor].split()
        if len(fields) < 4:
            _fail(source, "registro de vertice incompleto", cursor + 1)
        try:
            vertex_id = int(fields[0])
            coordinates = tuple(float(value) for value in fields[1:4])
        except ValueError:
            _fail(source, "registro numerico de vertice invalido", cursor + 1)
        if not all(math.isfinite(value) for value in coordinates):
            _fail(source, "coordenada de vertice no finita", cursor + 1)
        _unique_insert(
            result,
            vertex_id,
            Vertex(vertex_id, coordinates),  # type: ignore[arg-type]
            source,
            "vertice",
        )
        cursor += 1
    if not result:
        _fail(source, "la teselacion no contiene vertices")
    return result


def _parse_edges(
    lines: Sequence[str], vertices: Mapping[int, Vertex], source: str
) -> Dict[int, Edge]:
    start = _section(lines, "**edge", source)
    count_line = _next_nonempty(lines, start + 1, source)
    count = _positive_count(
        lines[count_line].split()[0], source, count_line + 1, "aristas"
    )
    result: Dict[int, Edge] = {}
    cursor = count_line + 1
    for _ in range(count):
        cursor = _next_nonempty(lines, cursor, source)
        fields = lines[cursor].split()
        if len(fields) < 3:
            _fail(source, "registro de arista incompleto", cursor + 1)
        try:
            edge_id, start_id, end_id = (int(value) for value in fields[:3])
        except ValueError:
            _fail(source, "registro numerico de arista invalido", cursor + 1)
        for vertex_id in (start_id, end_id):
            if vertex_id not in vertices:
                _fail(
                    source,
                    f"arista {edge_id} referencia vertice inexistente {vertex_id}",
                    cursor + 1,
                )
        _unique_insert(
            result,
            edge_id,
            Edge(edge_id, (start_id, end_id)),
            source,
            "arista",
        )
        cursor += 1
    if not result:
        _fail(source, "la teselacion no contiene aristas")
    return result


def _parse_faces(
    lines: Sequence[str],
    vertices: Mapping[int, Vertex],
    edges: Mapping[int, Edge],
    source: str,
) -> Dict[int, _RawFace]:
    start = _section(lines, "**face", source)
    count_line = _next_nonempty(lines, start + 1, source)
    count = _positive_count(
        lines[count_line].split()[0], source, count_line + 1, "caras"
    )
    result: Dict[int, _RawFace] = {}
    cursor = count_line + 1
    for _ in range(count):
        cursor = _next_nonempty(lines, cursor, source)
        header = lines[cursor].split()
        if len(header) < 2:
            _fail(source, "cabecera de cara incompleta", cursor + 1)
        try:
            face_id = int(header[0])
            vertex_count = int(header[1])
            vertex_ids = tuple(int(value) for value in header[2:])
        except ValueError:
            _fail(source, "cabecera numerica de cara invalida", cursor + 1)
        if vertex_count < 0 or len(vertex_ids) != vertex_count:
            _fail(
                source,
                f"cara {face_id}: declara {vertex_count} vertices y contiene "
                f"{len(vertex_ids)}",
                cursor + 1,
            )
        for vertex_id in vertex_ids:
            if vertex_id not in vertices:
                _fail(
                    source,
                    f"cara {face_id} referencia vertice inexistente {vertex_id}",
                    cursor + 1,
                )

        edge_line = _next_nonempty(lines, cursor + 1, source)
        edge_fields = lines[edge_line].split()
        if not edge_fields:
            _fail(source, f"cara {face_id}: lista de aristas vacia", edge_line + 1)
        try:
            edge_count = int(edge_fields[0])
            edge_ids = tuple(int(value) for value in edge_fields[1:])
        except ValueError:
            _fail(source, f"cara {face_id}: lista de aristas invalida", edge_line + 1)
        if edge_count < 0 or len(edge_ids) != edge_count:
            _fail(
                source,
                f"cara {face_id}: declara {edge_count} aristas y contiene "
                f"{len(edge_ids)}",
                edge_line + 1,
            )
        for signed_edge_id in edge_ids:
            if signed_edge_id == 0 or abs(signed_edge_id) not in edges:
                _fail(
                    source,
                    f"cara {face_id} referencia arista inexistente "
                    f"{signed_edge_id}",
                    edge_line + 1,
                )

        equation_line = _next_nonempty(lines, edge_line + 1, source)
        try:
            equation = tuple(float(value) for value in lines[equation_line].split())
        except ValueError:
            _fail(
                source,
                f"cara {face_id}: ecuacion de plano invalida",
                equation_line + 1,
            )
        if not equation or not all(math.isfinite(value) for value in equation):
            _fail(
                source,
                f"cara {face_id}: ecuacion de plano no finita o vacia",
                equation_line + 1,
            )
        # La cuarta linea es el estado/identificador de dominio de la cara.
        state_line = _next_nonempty(lines, equation_line + 1, source)
        if lines[state_line].lstrip().startswith("*"):
            _fail(source, f"cara {face_id}: falta su linea de estado", state_line + 1)
        _unique_insert(
            result,
            face_id,
            _RawFace(face_id, vertex_ids, edge_ids, equation),
            source,
            "cara",
        )
        cursor = state_line + 1
    if not result:
        _fail(source, "la teselacion no contiene caras")
    return result


def _parse_polyhedra(
    lines: Sequence[str], faces: Mapping[int, _RawFace], source: str
) -> Dict[int, Tuple[int, ...]]:
    start = _section(lines, "**polyhedron", source)
    count_line = _next_nonempty(lines, start + 1, source)
    count = _positive_count(
        lines[count_line].split()[0], source, count_line + 1, "poliedros"
    )
    result: Dict[int, Tuple[int, ...]] = {}
    cursor = count_line + 1
    for _ in range(count):
        cursor = _next_nonempty(lines, cursor, source)
        fields = lines[cursor].split()
        if len(fields) < 2:
            _fail(source, "registro de poliedro incompleto", cursor + 1)
        try:
            cell_id = int(fields[0])
            face_count = int(fields[1])
            face_ids = tuple(int(value) for value in fields[2:])
        except ValueError:
            _fail(source, "registro numerico de poliedro invalido", cursor + 1)
        if face_count < 0 or len(face_ids) != face_count:
            _fail(
                source,
                f"poliedro {cell_id}: declara {face_count} caras y contiene "
                f"{len(face_ids)}",
                cursor + 1,
            )
        for signed_face_id in face_ids:
            if signed_face_id == 0 or abs(signed_face_id) not in faces:
                _fail(
                    source,
                    f"poliedro {cell_id} referencia cara inexistente "
                    f"{signed_face_id}",
                    cursor + 1,
                )
        if cell_id in result:
            _fail(source, f"identificador duplicado de poliedro: {cell_id}")
        if cell_id <= 0:
            _fail(source, f"identificador no positivo de poliedro: {cell_id}")
        result[cell_id] = face_ids
        cursor += 1
    if not result:
        _fail(source, "la teselacion no contiene poliedros")
    return result


def _parse_general_dimension(lines: Sequence[str], source: str) -> int:
    try:
        start = next(
            index for index, line in enumerate(lines) if line.strip() == "**general"
        )
    except StopIteration:
        # Algunos TESS lineales antiguos omiten **general. La presencia de
        # **polyhedron determina 3D sin introducir un segundo parser.
        markers = {line.strip() for line in lines}
        if "**polyhedron" in markers:
            return 3
        if "**face" in markers:
            return 2
        _fail(source, "no se puede inferir la dimension; falta **general")
        raise AssertionError("inalcanzable")
    value_line = _next_nonempty(lines, start + 1, source)
    fields = lines[value_line].split()
    if not fields:
        _fail(source, "seccion **general vacia", value_line + 1)
    try:
        dimension = int(fields[0])
    except ValueError:
        _fail(source, f"dimension invalida: {fields[0]!r}", value_line + 1)
    if dimension not in (2, 3):
        _fail(source, f"solo se admiten teselaciones 2D/3D; se obtuvo {dimension}")
    return dimension


def _parse_cell_ids(
    lines: Sequence[str], source: str, expected_count: int
) -> Tuple[int, ...]:
    """Lee las etiquetas de ``**cell/*id`` en el orden de entidades.

    Neper puede conservar entidades ``face``/``polyhedron`` numeradas de 1 a
    N y, a la vez, asignar etiquetas de celda no ordenadas mediante
    ``-morphooptiini id:file(...)``. Las estadisticas usan estas etiquetas; el
    modelo topologico debe hacer lo mismo para que un objetivo por
    ``particle_id`` no termine asociado a otra celda.
    """

    try:
        start = _section(lines, "**cell", source)
    except TessellationParseError:
        return tuple(range(1, expected_count + 1))
    count_line = _next_nonempty(lines, start + 1, source)
    declared = _positive_count(
        lines[count_line].split()[0], source, count_line + 1, "celdas"
    )
    if declared != expected_count:
        _fail(
            source,
            f"**cell declara {declared} celdas pero la topologia contiene "
            f"{expected_count}",
            count_line + 1,
        )
    id_marker = None
    for index in range(count_line + 1, len(lines)):
        stripped = lines[index].strip()
        if stripped == "*id":
            id_marker = index
            break
        if stripped.startswith("**") or stripped == "***end":
            break
    if id_marker is None:
        return tuple(range(1, expected_count + 1))
    values: List[int] = []
    cursor = id_marker + 1
    while cursor < len(lines):
        stripped = lines[cursor].strip()
        if not stripped:
            cursor += 1
            continue
        if stripped.startswith("*"):
            break
        try:
            values.extend(int(value) for value in stripped.split())
        except ValueError:
            _fail(source, "lista **cell/*id invalida", cursor + 1)
        cursor += 1
    if len(values) != expected_count:
        _fail(
            source,
            f"**cell/*id contiene {len(values)} IDs y se esperaban "
            f"{expected_count}",
            id_marker + 1,
        )
    if any(value <= 0 for value in values) or len(set(values)) != len(values):
        _fail(source, "**cell/*id debe contener IDs positivos y unicos", id_marker + 1)
    return tuple(values)


def _parse_seeds(
    lines: Sequence[str], source: str, expected_count: int
) -> Dict[int, Seed]:
    """Lee ``**cell/*seed``; los TESS sinteticos pueden omitirlo."""

    try:
        cell_start = next(
            index for index, line in enumerate(lines) if line.strip() == "**cell"
        )
    except StopIteration:
        return {}
    marker = None
    for index in range(cell_start + 1, len(lines)):
        stripped = lines[index].strip()
        if stripped == "*seed":
            marker = index
            break
        if stripped.startswith("**") or stripped == "***end":
            break
    if marker is None:
        return {}
    result: Dict[int, Seed] = {}
    cursor = marker + 1
    while cursor < len(lines):
        stripped = lines[cursor].strip()
        if not stripped:
            cursor += 1
            continue
        if stripped.startswith("*"):
            break
        fields = stripped.split()
        if len(fields) != 5:
            _fail(source, "registro **cell/*seed invalido", cursor + 1)
        try:
            seed_id = int(fields[0])
            numeric = tuple(float(value) for value in fields[1:])
        except ValueError:
            _fail(source, "registro **cell/*seed invalido", cursor + 1)
        if (
            seed_id <= 0
            or seed_id in result
            or not all(math.isfinite(value) for value in numeric)
        ):
            _fail(source, "ID o valores **cell/*seed invalidos", cursor + 1)
        result[seed_id] = Seed(
            seed_id,
            (numeric[0], numeric[1], numeric[2]),
            numeric[3],
        )
        cursor += 1
    if len(result) != expected_count or set(result) != set(
        range(1, expected_count + 1)
    ):
        _fail(source, "**cell/*seed debe contener exactamente las semillas 1..N")
    return result


def _domain_subsection(
    lines: Sequence[str], domain_start: int, marker: str
) -> Union[int, None]:
    for index in range(domain_start + 1, len(lines)):
        stripped = lines[index].strip()
        if stripped == marker:
            return index
        if stripped == "***end":
            break
    return None


def _mapping_ids(
    line: str, source: str, line_number: int, boundary_name: str
) -> Tuple[int, ...]:
    fields = line.split()
    if not fields:
        _fail(source, f"frontera {boundary_name}: asociacion vacia", line_number)
    try:
        count = int(fields[0])
        ids = tuple(int(value) for value in fields[1:])
    except ValueError:
        _fail(source, f"frontera {boundary_name}: asociacion invalida", line_number)
    if count < 0 or len(ids) != count or any(value <= 0 for value in ids):
        _fail(
            source,
            f"frontera {boundary_name}: asociacion inconsistente",
            line_number,
        )
    return ids


def _parse_domain_boundaries(
    lines: Sequence[str], dimension: int, source: str
) -> Dict[str, Boundary]:
    try:
        domain_start = next(
            index for index, line in enumerate(lines) if line.strip() == "**domain"
        )
    except StopIteration:
        return {}

    result: Dict[str, Boundary] = {}
    for entity_dimension, marker, record_lines, name_offset, mapping_offset in (
        (0, "*vertex", 2, 0, 1),
        (1, "*edge", 5, 3, 4),
        (2, "*face", 6, 4, 5),
    ):
        if entity_dimension > dimension - 1:
            continue
        start = _domain_subsection(lines, domain_start, marker)
        if start is None:
            continue
        count_line = _next_nonempty(lines, start + 1, source)
        count = _positive_count(
            lines[count_line].split()[0],
            source,
            count_line + 1,
            f"entidades de dominio {marker}",
        )
        cursor = count_line + 1
        for _ in range(count):
            cursor = _next_nonempty(lines, cursor, source)
            record_indices: List[int] = []
            current = cursor
            for __ in range(record_lines):
                current = _next_nonempty(lines, current, source)
                if lines[current].lstrip().startswith("*"):
                    _fail(
                        source,
                        f"registro incompleto en **domain/{marker}",
                        current + 1,
                    )
                record_indices.append(current)
                current += 1
            header = lines[record_indices[0]].split()
            try:
                domain_id = int(header[0])
            except (IndexError, ValueError):
                _fail(source, "ID de entidad de dominio invalido", cursor + 1)
            if entity_dimension == 0:
                if len(header) < 2:
                    _fail(source, "vertice de dominio incompleto", cursor + 1)
                name = header[-1]
            else:
                name = lines[record_indices[name_offset]].strip()
            if not name:
                _fail(source, "nombre de frontera vacio", record_indices[0] + 1)
            ids = _mapping_ids(
                lines[record_indices[mapping_offset]],
                source,
                record_indices[mapping_offset] + 1,
                name,
            )
            boundary = Boundary(name, entity_dimension, domain_id, ids)
            if name in result:
                previous = result[name]
                if previous.dimension != entity_dimension:
                    _fail(source, f"nombre de frontera ambiguo: {name}")
                boundary = Boundary(
                    name,
                    entity_dimension,
                    None,
                    tuple(dict.fromkeys(previous.entity_ids + ids)),
                )
            result[name] = boundary
            cursor = current
    return result


def _edge_oriented_vertices(edge: Edge, sign: int) -> Tuple[int, int]:
    return edge.vertex_ids if sign > 0 else (edge.vertex_ids[1], edge.vertex_ids[0])


def _face_vertex_loop(
    face: Union[Face, _RawFace], edges: Mapping[int, Edge]
) -> Tuple[Tuple[int, ...], bool, Tuple[str, ...]]:
    problems: List[str] = []
    if len(face.edge_ids) < 3:
        problems.append("menos de tres aristas")
        return face.vertex_ids, False, tuple(problems)
    oriented: List[Tuple[int, int]] = []
    for signed_edge_id in face.edge_ids:
        oriented.append(
            _edge_oriented_vertices(edges[abs(signed_edge_id)], signed_edge_id)
        )
    continuous = all(
        oriented[index][1] == oriented[(index + 1) % len(oriented)][0]
        for index in range(len(oriented))
    )
    loop = tuple(pair[0] for pair in oriented)
    if not continuous:
        problems.append("las aristas orientadas no forman un ciclo")
    if len(set(loop)) != len(loop):
        problems.append("el ciclo repite vertices")
    if set(loop) != set(face.vertex_ids) or len(loop) != len(face.vertex_ids):
        problems.append("vertices y aristas de la cara no coinciden")
    return loop, not problems, tuple(problems)


def _bbox(points: np.ndarray) -> BBox:
    if len(points) == 0:
        zero: Point = (0.0, 0.0, 0.0)
        return zero, zero
    minimum = tuple(float(value) for value in np.min(points, axis=0))
    maximum = tuple(float(value) for value in np.max(points, axis=0))
    return minimum, maximum  # type: ignore[return-value]


def _edge_length(edge: Edge, vertices: Mapping[int, Vertex]) -> float:
    first = np.asarray(vertices[edge.vertex_ids[0]].coordinates)
    second = np.asarray(vertices[edge.vertex_ids[1]].coordinates)
    return float(np.linalg.norm(second - first))


def _polygon_signed_area_centroid(points: np.ndarray) -> Tuple[float, np.ndarray]:
    x = points[:, 0]
    y = points[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    twice_area = float(np.sum(cross))
    signed_area = 0.5 * twice_area
    if abs(twice_area) <= np.finfo(float).eps:
        return signed_area, np.mean(points, axis=0)
    centroid = np.asarray(
        [
            np.sum((x + np.roll(x, -1)) * cross) / (3.0 * twice_area),
            np.sum((y + np.roll(y, -1)) * cross) / (3.0 * twice_area),
            float(np.mean(points[:, 2])),
        ],
        dtype=float,
    )
    return signed_area, centroid


def _newell_area_vector(points: np.ndarray) -> np.ndarray:
    return 0.5 * np.sum(np.cross(points, np.roll(points, -1, axis=0)), axis=0)


def _face_area_centroid(points: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    area_vector = _newell_area_vector(points)
    area = float(np.linalg.norm(area_vector))
    if area <= np.finfo(float).eps:
        return area, np.mean(points, axis=0), np.zeros(3)
    unit_normal = area_vector / area
    anchor = points[0]
    weighted_centroid = np.zeros(3)
    signed_area_sum = 0.0
    for index in range(1, len(points) - 1):
        first = points[index]
        second = points[index + 1]
        signed_area = 0.5 * float(
            np.dot(np.cross(first - anchor, second - anchor), unit_normal)
        )
        weighted_centroid += signed_area * (anchor + first + second) / 3.0
        signed_area_sum += signed_area
    if abs(signed_area_sum) <= np.finfo(float).eps:
        centroid = np.mean(points, axis=0)
    else:
        centroid = weighted_centroid / signed_area_sum
    return area, centroid, unit_normal


def _face_geometry(
    raw: _RawFace,
    vertices: Mapping[int, Vertex],
    edges: Mapping[int, Edge],
    tolerance: float,
) -> FaceGeometry:
    loop, closed, loop_problems = _face_vertex_loop(raw, edges)
    geometry_ids = loop if closed else raw.vertex_ids
    points = np.asarray([vertices[value].coordinates for value in geometry_ids])
    bounds = _bbox(points)
    diagonal = float(
        np.linalg.norm(np.asarray(bounds[1], dtype=float) - np.asarray(bounds[0]))
    )
    # ``tolerance`` es relativa a la celda/cara. No se usa un piso de una
    # pulgada: hacerlo volveria degenerada una geometria valida al cambiar de
    # unidad o trabajar con particulas pequenas.
    length_tolerance = tolerance * diagonal
    area_tolerance = tolerance * diagonal * diagonal
    edge_lengths = [
        _edge_length(edges[abs(edge_id)], vertices) for edge_id in raw.edge_ids
    ]
    min_edge_length = min(edge_lengths, default=0.0)
    if len(points) >= 3:
        area, centroid, normal = _face_area_centroid(points)
        if area > area_tolerance:
            planarity_error = float(
                np.max(np.abs((points - points[0]) @ normal))
            )
        else:
            planarity_error = 0.0
    else:
        area = 0.0
        centroid = np.mean(points, axis=0) if len(points) else np.zeros(3)
        normal = np.zeros(3)
        planarity_error = 0.0
    problems = list(loop_problems)
    if min_edge_length <= length_tolerance:
        problems.append("arista degenerada")
    if area <= area_tolerance:
        problems.append("area de cara degenerada")
    if planarity_error > length_tolerance:
        problems.append("cara no plana")
    degenerate = any(
        problem in {"arista degenerada", "area de cara degenerada", "cara no plana"}
        for problem in problems
    )
    return FaceGeometry(
        area=area,
        centroid=tuple(float(value) for value in centroid),  # type: ignore[arg-type]
        normal=tuple(float(value) for value in normal),  # type: ignore[arg-type]
        bbox=bounds,
        min_edge_length=min_edge_length,
        closed=closed,
        degenerate=degenerate,
        planarity_error=planarity_error,
        problems=tuple(dict.fromkeys(problems)),
    )


def _orientation(value: float, threshold: float) -> int:
    if value > threshold:
        return 1
    if value < -threshold:
        return -1
    return 0


def _point_on_segment_2d(
    point: np.ndarray, first: np.ndarray, second: np.ndarray, tolerance: float
) -> bool:
    segment = second[:2] - first[:2]
    relative = point[:2] - first[:2]
    cross = segment[0] * relative[1] - segment[1] * relative[0]
    segment_length = float(np.linalg.norm(segment))
    if abs(float(cross)) > tolerance * segment_length:
        return False
    dot = float(np.dot(relative, segment))
    dot_tolerance = tolerance * segment_length
    return -dot_tolerance <= dot <= float(np.dot(segment, segment)) + dot_tolerance


def _point_in_polygon(
    point: np.ndarray, polygon: np.ndarray, tolerance: float
) -> bool:
    inside = False
    for index in range(len(polygon)):
        first = polygon[index]
        second = polygon[(index + 1) % len(polygon)]
        if _point_on_segment_2d(point, first, second, tolerance):
            return True
        crosses = (first[1] > point[1]) != (second[1] > point[1])
        if crosses:
            x_intersection = (second[0] - first[0]) * (
                point[1] - first[1]
            ) / (second[1] - first[1]) + first[0]
            if point[0] < x_intersection:
                inside = not inside
    return inside


def _surface_is_closed(
    signed_face_ids: Sequence[int], faces: Mapping[int, Face]
) -> bool:
    oriented_occurrences: Dict[int, List[int]] = {}
    if len({abs(value) for value in signed_face_ids}) != len(signed_face_ids):
        return False
    for signed_face_id in signed_face_ids:
        face = faces[abs(signed_face_id)]
        if not face.closed:
            return False
        face_sign = 1 if signed_face_id > 0 else -1
        for signed_edge_id in face.edge_ids:
            oriented_occurrences.setdefault(abs(signed_edge_id), []).append(
                face_sign * (1 if signed_edge_id > 0 else -1)
            )
    return bool(oriented_occurrences) and all(
        len(signs) == 2 and sum(signs) == 0
        for signs in oriented_occurrences.values()
    )


def _polyhedron_measure_centroid(
    signed_face_ids: Sequence[int],
    vertices: Mapping[int, Vertex],
    edges: Mapping[int, Edge],
    faces: Mapping[int, Face],
) -> Tuple[float, np.ndarray]:
    signed_volume = 0.0
    weighted_centroid = np.zeros(3)
    for signed_face_id in signed_face_ids:
        face = faces[abs(signed_face_id)]
        loop, closed, _ = _face_vertex_loop(face, edges)
        if not closed:
            loop = face.vertex_ids
        if signed_face_id < 0:
            loop = tuple(reversed(loop))
        points = np.asarray([vertices[value].coordinates for value in loop])
        if len(points) < 3:
            continue
        anchor = points[0]
        for index in range(1, len(points) - 1):
            first = points[index]
            second = points[index + 1]
            tetra_volume = float(np.dot(anchor, np.cross(first, second))) / 6.0
            signed_volume += tetra_volume
            weighted_centroid += tetra_volume * (anchor + first + second) / 4.0
    if abs(signed_volume) <= np.finfo(float).eps:
        unique_vertices = sorted(
            {
                vertex_id
                for signed_face_id in signed_face_ids
                for vertex_id in faces[abs(signed_face_id)].vertex_ids
            }
        )
        centroid = np.mean(
            [vertices[value].coordinates for value in unique_vertices], axis=0
        )
    else:
        centroid = weighted_centroid / signed_volume
    return signed_volume, np.asarray(centroid, dtype=float)


def _centroid_in_convex_polyhedron(
    centroid: np.ndarray,
    signed_face_ids: Sequence[int],
    signed_volume: float,
    vertices: Mapping[int, Vertex],
    edges: Mapping[int, Edge],
    faces: Mapping[int, Face],
    tolerance: float,
) -> bool:
    orientation = 1 if signed_volume >= 0.0 else -1
    for signed_face_id in signed_face_ids:
        face = faces[abs(signed_face_id)]
        loop, closed, _ = _face_vertex_loop(face, edges)
        if not closed:
            return False
        if signed_face_id < 0:
            loop = tuple(reversed(loop))
        points = np.asarray([vertices[value].coordinates for value in loop])
        normal = _newell_area_vector(points) * orientation
        normal_norm = float(np.linalg.norm(normal))
        if normal_norm <= np.finfo(float).eps:
            return False
        unit_normal = normal / normal_norm
        if float(np.dot(unit_normal, centroid - points[0])) > tolerance:
            return False
    return True


def _cell_geometry(
    dimension: int,
    signed_face_ids: Sequence[int],
    vertices: Mapping[int, Vertex],
    edges: Mapping[int, Edge],
    faces: Mapping[int, Face],
    tolerance: float,
) -> CellGeometry:
    face_values = [faces[abs(value)] for value in signed_face_ids]
    vertex_ids = sorted(
        {vertex_id for face in face_values for vertex_id in face.vertex_ids}
    )
    edge_ids = sorted(
        {abs(edge_id) for face in face_values for edge_id in face.edge_ids}
    )
    points = np.asarray([vertices[value].coordinates for value in vertex_ids])
    bounds = _bbox(points)
    diagonal = float(
        np.linalg.norm(np.asarray(bounds[1], dtype=float) - np.asarray(bounds[0]))
    )
    length_tolerance = tolerance * diagonal
    area_tolerance = tolerance * diagonal * diagonal
    volume_tolerance = tolerance * diagonal * diagonal * diagonal
    min_edge_length = min(
        (_edge_length(edges[value], vertices) for value in edge_ids), default=0.0
    )
    problems: List[str] = []

    if dimension == 2:
        face = face_values[0]
        loop, face_closed, _ = _face_vertex_loop(face, edges)
        if not face_closed:
            loop = face.vertex_ids
        polygon = np.asarray([vertices[value].coordinates for value in loop])
        signed_measure, centroid = _polygon_signed_area_centroid(polygon)
        measure = abs(signed_measure)
        closed = len(signed_face_ids) == 1 and face.closed
        orientation = _orientation(signed_measure, area_tolerance)
        centroid_inside = bool(
            closed
            and orientation != 0
            and _point_in_polygon(centroid, polygon, length_tolerance)
        )
        min_face_area: Union[float, None] = face.area
        if not closed:
            problems.append("contorno abierto")
        if face.degenerate or min_edge_length <= length_tolerance:
            problems.append("arista o cara degenerada")
        if measure <= area_tolerance or orientation == 0:
            problems.append("area de celda degenerada")
    else:
        signed_measure, centroid = _polyhedron_measure_centroid(
            signed_face_ids, vertices, edges, faces
        )
        measure = abs(signed_measure)
        closed = _surface_is_closed(signed_face_ids, faces)
        orientation = _orientation(signed_measure, volume_tolerance)
        min_face_area = min((face.area for face in face_values), default=0.0)
        centroid_inside = bool(
            closed
            and orientation != 0
            and _centroid_in_convex_polyhedron(
                centroid,
                signed_face_ids,
                signed_measure,
                vertices,
                edges,
                faces,
                length_tolerance,
            )
        )
        if not closed:
            problems.append("superficie abierta o con orientacion inconsistente")
        if (
            any(face.degenerate for face in face_values)
            or min_edge_length <= length_tolerance
            or min_face_area <= area_tolerance
        ):
            problems.append("arista o cara degenerada")
        if measure <= volume_tolerance or orientation == 0:
            problems.append("volumen de celda degenerado")

    if not centroid_inside:
        problems.append("centroide fuera de la celda")
    degenerate = any("degenerad" in problem for problem in problems)
    return CellGeometry(
        dimension=dimension,
        measure=measure,
        signed_measure=signed_measure,
        centroid=tuple(float(value) for value in centroid),  # type: ignore[arg-type]
        bbox=bounds,
        min_edge_length=min_edge_length,
        min_face_area=min_face_area,
        orientation=orientation,
        closed=closed,
        degenerate=degenerate,
        centroid_inside=centroid_inside,
        problems=tuple(dict.fromkeys(problems)),
    )


def _boundary_name_map(
    boundaries: Mapping[str, Boundary], entity_dimension: int
) -> Dict[int, Tuple[str, ...]]:
    names: Dict[int, List[str]] = {}
    for boundary in boundaries.values():
        if boundary.dimension != entity_dimension:
            continue
        for entity_id in boundary.entity_ids:
            names.setdefault(entity_id, []).append(boundary.name)
    return {key: tuple(sorted(set(value))) for key, value in names.items()}


def _freeze(mapping: Mapping) -> Mapping:
    return MappingProxyType(dict(mapping))


def parse_tessellation(
    text: str, *, source: str = "<string>", tolerance: float = 1e-12
) -> NeperTopology:
    """Lee texto TESS lineal 2D/3D y calcula sus metricas.

    El formato soportado es el que Neper 5.0 emite para teselaciones
    Voronoi/Laguerre estándar: una sola curva poligonal por cara, aristas
    rectas y caras planas.  Se rechazan referencias ausentes y registros de
    conteo inconsistentes con mensajes que incluyen archivo y linea.
    """

    _validate_tolerance(tolerance)
    lines = text.splitlines()
    if not lines or not any(line.strip() == "***tess" for line in lines):
        _fail(source, "no es un archivo TESS (falta ***tess)")
    if not any(line.strip() == "***end" for line in lines):
        _fail(source, "archivo TESS truncado (falta ***end)")

    dimension = _parse_general_dimension(lines, source)
    vertices = _parse_vertices(lines, source)
    edges = _parse_edges(lines, vertices, source)
    raw_faces = _parse_faces(lines, vertices, edges, source)
    entity_cells: Dict[int, Tuple[int, ...]]
    if dimension == 2:
        entity_cells = {face_id: (face_id,) for face_id in raw_faces}
    else:
        entity_cells = _parse_polyhedra(lines, raw_faces, source)
    cell_ids = _parse_cell_ids(lines, source, len(entity_cells))
    seeds = _parse_seeds(lines, source, len(entity_cells))
    expected_entity_ids = tuple(range(1, len(entity_cells) + 1))
    if tuple(sorted(entity_cells)) != expected_entity_ids:
        _fail(
            source,
            "las entidades topologicas de celda deben usar IDs contiguos 1..N",
        )
    neper_entity_to_particle = {
        entity_id: particle_id
        for entity_id, particle_id in zip(expected_entity_ids, cell_ids)
    }
    particle_to_neper_entity = {
        particle_id: entity_id
        for entity_id, particle_id in neper_entity_to_particle.items()
    }
    raw_cells = {
        neper_entity_to_particle[entity_id]: entity_cells[entity_id]
        for entity_id in expected_entity_ids
    }

    boundaries = _parse_domain_boundaries(lines, dimension, source)
    # Validar que las asociaciones de dominio referencien entidades existentes.
    entity_maps: Dict[int, Mapping[int, object]] = {
        0: vertices,
        1: edges,
        2: raw_faces,
    }
    for boundary in boundaries.values():
        missing = [
            value
            for value in boundary.entity_ids
            if value not in entity_maps[boundary.dimension]
        ]
        if missing:
            _fail(
                source,
                f"frontera {boundary.name} referencia entidades inexistentes "
                f"{missing}",
            )

    face_boundary_names = _boundary_name_map(boundaries, 2)
    faces: Dict[int, Face] = {}
    for raw in raw_faces.values():
        faces[raw.id] = Face(
            id=raw.id,
            vertex_ids=raw.vertex_ids,
            edge_ids=raw.edge_ids,
            plane_equation=raw.plane_equation,
            geometry=_face_geometry(raw, vertices, edges, tolerance),
            boundary_names=face_boundary_names.get(raw.id, ()),
        )

    edge_cells_mutable: Dict[int, List[int]] = {edge_id: [] for edge_id in edges}
    face_cells_mutable: Dict[int, List[int]] = {face_id: [] for face_id in faces}
    for cell_id, signed_face_ids in raw_cells.items():
        for signed_face_id in signed_face_ids:
            face_cells_mutable[abs(signed_face_id)].append(cell_id)
            for signed_edge_id in faces[abs(signed_face_id)].edge_ids:
                if cell_id not in edge_cells_mutable[abs(signed_edge_id)]:
                    edge_cells_mutable[abs(signed_edge_id)].append(cell_id)

    # Una teselacion sintetica puede omitir **domain. Las entidades con una
    # sola celda incidente siguen teniendo una relacion de frontera explicita.
    top_incidence = edge_cells_mutable if dimension == 2 else face_cells_mutable
    top_mapped = {
        entity_id
        for boundary in boundaries.values()
        if boundary.dimension == dimension - 1
        for entity_id in boundary.entity_ids
    }
    unmapped_exterior = tuple(
        sorted(
            entity_id
            for entity_id, incident in top_incidence.items()
            if len(incident) == 1 and entity_id not in top_mapped
        )
    )
    if unmapped_exterior:
        boundaries["boundary"] = Boundary(
            "boundary", dimension - 1, None, unmapped_exterior
        )

    vertex_names = _boundary_name_map(boundaries, 0)
    edge_names = _boundary_name_map(boundaries, 1)
    face_names = _boundary_name_map(boundaries, 2)
    vertices = {
        key: replace(value, boundary_names=vertex_names.get(key, ()))
        for key, value in vertices.items()
    }
    edges = {
        key: replace(value, boundary_names=edge_names.get(key, ()))
        for key, value in edges.items()
    }
    faces = {
        key: replace(value, boundary_names=face_names.get(key, ()))
        for key, value in faces.items()
    }

    cells: Dict[int, Cell] = {}
    for cell_id, signed_face_ids in raw_cells.items():
        cell_faces = [faces[abs(value)] for value in signed_face_ids]
        vertex_ids = tuple(
            sorted({value for face in cell_faces for value in face.vertex_ids})
        )
        edge_ids = tuple(
            sorted(
                {abs(value) for face in cell_faces for value in face.edge_ids}
            )
        )
        top_entities = edge_ids if dimension == 2 else tuple(
            abs(value) for value in signed_face_ids
        )
        boundary_names = tuple(
            sorted(
                {
                    name
                    for entity_id in top_entities
                    for name in (
                        edges[entity_id].boundary_names
                        if dimension == 2
                        else faces[entity_id].boundary_names
                    )
                }
            )
        )
        cells[cell_id] = Cell(
            id=cell_id,
            neper_entity_id=particle_to_neper_entity[cell_id],
            vertex_ids=vertex_ids,
            edge_ids=edge_ids,
            face_ids=signed_face_ids,
            geometry=_cell_geometry(
                dimension,
                signed_face_ids,
                vertices,
                edges,
                faces,
                tolerance,
            ),
            boundary_names=boundary_names,
        )

    edge_cells = {
        key: tuple(sorted(value)) for key, value in edge_cells_mutable.items()
    }
    face_cells = {
        key: tuple(sorted(value)) for key, value in face_cells_mutable.items()
    }
    return NeperTopology(
        dimension=dimension,
        vertices=_freeze(vertices),
        seeds=_freeze(seeds),
        edges=_freeze(edges),
        faces=_freeze(faces),
        cells=_freeze(cells),
        boundaries=_freeze(boundaries),
        edge_cells=_freeze(edge_cells),
        face_cells=_freeze(face_cells),
        particle_to_neper_entity=_freeze(particle_to_neper_entity),
        neper_entity_to_particle=_freeze(neper_entity_to_particle),
        source=source,
        tolerance=tolerance,
    )


def load_tessellation(
    path: Union[str, Path], *, tolerance: float = 1e-12
) -> NeperTopology:
    """Carga un archivo ``.tess`` desde disco."""

    tessellation_path = Path(path)
    try:
        text = tessellation_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise TessellationParseError(
            f"No se pudo leer {tessellation_path}: {exc}"
        ) from exc
    return parse_tessellation(
        text, source=str(tessellation_path), tolerance=tolerance
    )


# Nombres breves compatibles con consumidores que prefieren read/parse.
read_tessellation = load_tessellation
parse_tess = parse_tessellation


__all__ = [
    "BBox",
    "Boundary",
    "Cell",
    "CellGeometry",
    "ConvexCellData",
    "Edge",
    "Face",
    "FaceGeometry",
    "NeperTopology",
    "Point",
    "Seed",
    "TessellationParseError",
    "Vertex",
    "load_tessellation",
    "parse_tess",
    "parse_tessellation",
    "read_tessellation",
]
