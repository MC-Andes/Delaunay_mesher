"""Dependency-free ParaView and PNG previews for external campaign cases.

The preview files are deliberately not part of the solver input contract.  A
small XML PolyData writer is used instead of importing VTK, which keeps the
external command usable in the repository's normal virtual environment.
"""

from __future__ import annotations

import math
from pathlib import Path
import struct
from typing import Iterable, Sequence
import zlib


Point = tuple[float, ...]


def _vertices(particle: object) -> tuple[Point, ...]:
    return tuple(tuple(float(v) for v in point) for point in getattr(particle, "vertices"))


def _facets(particle: object) -> tuple[tuple[int, ...], ...]:
    value = getattr(particle, "facets", getattr(particle, "faces", ()))
    return tuple(tuple(int(index) for index in face) for face in value)


def _xml_numbers(values: Iterable[float | int]) -> str:
    return " ".join(format(value, ".17g") if isinstance(value, float) else str(value) for value in values)


def _write_polydata(
    path: Path,
    points: Sequence[Point],
    polygons: Sequence[Sequence[int]],
    lines: Sequence[Sequence[int]] = (),
    particle_ids: Sequence[int] | None = None,
) -> None:
    offsets: list[int] = []
    total = 0
    for polygon in polygons:
        total += len(polygon)
        offsets.append(total)
    line_offsets: list[int] = []
    total = 0
    for line in lines:
        total += len(line)
        line_offsets.append(total)
    xyz = [coordinate for point in points for coordinate in ((*point, 0.0)[:3])]
    cell_data = ""
    if particle_ids is not None:
        cell_data = (
            "      <CellData Scalars=\"particle_id\">\n"
            "        <DataArray type=\"Int64\" Name=\"particle_id\" format=\"ascii\">"
            f"{_xml_numbers(particle_ids)}</DataArray>\n"
            "      </CellData>\n"
        )
    xml = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="PolyData" version="1.0" byte_order="LittleEndian">\n'
        "  <PolyData>\n"
        f'    <Piece NumberOfPoints="{len(points)}" NumberOfVerts="0" '
        f'NumberOfLines="{len(lines)}" NumberOfStrips="0" NumberOfPolys="{len(polygons)}">\n'
        f"{cell_data}"
        "      <Points>\n"
        '        <DataArray type="Float64" NumberOfComponents="3" format="ascii">'
        f"{_xml_numbers(xyz)}</DataArray>\n"
        "      </Points>\n"
        "      <Lines>\n"
        '        <DataArray type="Int64" Name="connectivity" format="ascii">'
        f"{_xml_numbers(index for line in lines for index in line)}</DataArray>\n"
        '        <DataArray type="Int64" Name="offsets" format="ascii">'
        f"{_xml_numbers(line_offsets)}</DataArray>\n"
        "      </Lines>\n"
        "      <Polys>\n"
        '        <DataArray type="Int64" Name="connectivity" format="ascii">'
        f"{_xml_numbers(index for polygon in polygons for index in polygon)}</DataArray>\n"
        '        <DataArray type="Int64" Name="offsets" format="ascii">'
        f"{_xml_numbers(offsets)}</DataArray>\n"
        "      </Polys>\n"
        "    </Piece>\n"
        "  </PolyData>\n"
        "</VTKFile>\n"
    )
    path.write_text(xml, encoding="utf-8")


def write_vtm(
    outdir: Path | str,
    particles: Sequence[object],
    domain: Sequence[float],
) -> Path:
    """Write a multiblock preview whose interfaces remain separate polygons."""

    directory = Path(outdir)
    directory.mkdir(parents=True, exist_ok=True)
    dimension = len(domain)
    points: list[Point] = []
    polygons: list[tuple[int, ...]] = []
    particle_ids: list[int] = []
    for ordinal, particle in enumerate(particles, start=1):
        vertices = _vertices(particle)
        start = len(points)
        points.extend(vertices)
        faces = _facets(particle)
        if dimension == 2:
            polygons.append(tuple(start + index for index in range(len(vertices))))
            particle_ids.append(int(getattr(particle, "particle_id", ordinal)))
        else:
            for face in faces:
                polygons.append(tuple(start + index for index in face))
                particle_ids.append(int(getattr(particle, "particle_id", ordinal)))
    particle_path = directory / "preview_particles.vtp"
    _write_polydata(particle_path, points, polygons, particle_ids=particle_ids)

    if dimension == 2:
        lx, ly = domain
        domain_points = ((0.0, 0.0), (lx, 0.0), (lx, ly), (0.0, ly))
        domain_lines = ((0, 1, 2, 3, 0),)
    else:
        lx, ly, lz = domain
        domain_points = (
            (0.0, 0.0, 0.0), (lx, 0.0, 0.0), (lx, ly, 0.0), (0.0, ly, 0.0),
            (0.0, 0.0, lz), (lx, 0.0, lz), (lx, ly, lz), (0.0, ly, lz),
        )
        domain_lines = (
            (0, 1, 2, 3, 0), (4, 5, 6, 7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        )
    domain_path = directory / "preview_domain.vtp"
    _write_polydata(domain_path, domain_points, (), domain_lines)
    vtm_path = directory / "preview.vtm"
    vtm_path.write_text(
        '<?xml version="1.0"?>\n'
        '<VTKFile type="vtkMultiBlockDataSet" version="1.0" byte_order="LittleEndian">\n'
        "  <vtkMultiBlockDataSet>\n"
        '    <DataSet index="0" name="domain" file="preview_domain.vtp"/>\n'
        '    <DataSet index="1" name="aggregates" file="preview_particles.vtp"/>\n'
        "  </vtkMultiBlockDataSet>\n"
        "</VTKFile>\n",
        encoding="utf-8",
    )
    return vtm_path


def _set_pixel(image: bytearray, width: int, height: int, x: int, y: int, color: tuple[int, int, int]) -> None:
    if 0 <= x < width and 0 <= y < height:
        offset = 3 * (y * width + x)
        image[offset : offset + 3] = bytes(color)


def _line(
    image: bytearray,
    width: int,
    height: int,
    start: tuple[int, int],
    end: tuple[int, int],
    color: tuple[int, int, int],
) -> None:
    x0, y0 = start
    x1, y1 = end
    dx = abs(x1 - x0)
    sx = 1 if x0 < x1 else -1
    dy = -abs(y1 - y0)
    sy = 1 if y0 < y1 else -1
    error = dx + dy
    while True:
        _set_pixel(image, width, height, x0, y0, color)
        if x0 == x1 and y0 == y1:
            return
        twice = 2 * error
        if twice >= dy:
            error += dy
            x0 += sx
        if twice <= dx:
            error += dx
            y0 += sy


def _fill_polygon(
    image: bytearray,
    width: int,
    height: int,
    polygon: Sequence[tuple[int, int]],
    color: tuple[int, int, int],
) -> None:
    if len(polygon) < 3:
        return
    lower = max(0, min(point[1] for point in polygon))
    upper = min(height - 1, max(point[1] for point in polygon))
    for y in range(lower, upper + 1):
        intersections: list[float] = []
        for index, (x1, y1) in enumerate(polygon):
            x2, y2 = polygon[(index + 1) % len(polygon)]
            if (y1 <= y < y2) or (y2 <= y < y1):
                intersections.append(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
        intersections.sort()
        for index in range(0, len(intersections) - 1, 2):
            x0 = max(0, math.ceil(intersections[index]))
            x1 = min(width - 1, math.floor(intersections[index + 1]))
            for x in range(x0, x1 + 1):
                _set_pixel(image, width, height, x, y, color)


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def _write_png(path: Path, width: int, height: int, image: bytearray) -> None:
    rows = b"".join(b"\x00" + bytes(image[y * width * 3 : (y + 1) * width * 3]) for y in range(height))
    data = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(rows, 9))
        + _png_chunk(b"IEND", b"")
    )
    path.write_bytes(data)


def write_png(
    outdir: Path | str,
    particles: Sequence[object],
    domain: Sequence[float],
    *,
    maximum_side: int = 900,
) -> Path:
    """Write a deterministic orthographic (2D) or isometric (3D) preview."""

    directory = Path(outdir)
    directory.mkdir(parents=True, exist_ok=True)
    dimension = len(domain)
    margin = 24
    if dimension == 2:
        lx, ly = domain
        scale = (maximum_side - 2 * margin) / max(lx, ly)
        width = max(80, int(round(lx * scale)) + 2 * margin)
        height = max(80, int(round(ly * scale)) + 2 * margin)

        def project(point: Point) -> tuple[int, int]:
            return (int(round(margin + point[0] * scale)), int(round(height - margin - point[1] * scale)))

        projected = [tuple(project(point) for point in _vertices(particle)) for particle in particles]
        outline = (project((0.0, 0.0)), project((lx, 0.0)), project((lx, ly)), project((0.0, ly)))
    else:
        lx, ly, lz = domain
        raw_domain = (
            (0.0, 0.0, 0.0), (lx, 0.0, 0.0), (lx, ly, 0.0), (0.0, ly, 0.0),
            (0.0, 0.0, lz), (lx, 0.0, lz), (lx, ly, lz), (0.0, ly, lz),
        )

        def raw(point: Point) -> tuple[float, float]:
            return (point[0] - 0.72 * point[2], point[1] + 0.38 * point[0] + 0.38 * point[2])

        raw_points = [raw(point) for point in raw_domain]
        min_x = min(point[0] for point in raw_points)
        max_x = max(point[0] for point in raw_points)
        min_y = min(point[1] for point in raw_points)
        max_y = max(point[1] for point in raw_points)
        scale = (maximum_side - 2 * margin) / max(max_x - min_x, max_y - min_y)
        width = max(80, int(round((max_x - min_x) * scale)) + 2 * margin)
        height = max(80, int(round((max_y - min_y) * scale)) + 2 * margin)

        def project(point: Point) -> tuple[int, int]:
            px, py = raw(point)
            return (int(round(margin + (px - min_x) * scale)), int(round(height - margin - (py - min_y) * scale)))

        projected = [tuple(project(point) for point in _vertices(particle)) for particle in particles]
        outline = tuple(project(point) for point in raw_domain)

    image = bytearray((248, 248, 246) * (width * height))
    if dimension == 2:
        for polygon in projected:
            _fill_polygon(image, width, height, polygon, (151, 158, 165))
            for index, start in enumerate(polygon):
                _line(image, width, height, start, polygon[(index + 1) % len(polygon)], (45, 51, 57))
        for index, start in enumerate(outline):
            _line(image, width, height, start, outline[(index + 1) % len(outline)], (25, 30, 35))
    else:
        for particle, points in zip(particles, projected):
            for face in _facets(particle):
                polygon = tuple(points[index] for index in face)
                _fill_polygon(image, width, height, polygon, (166, 171, 177))
                for index, start in enumerate(polygon):
                    _line(image, width, height, start, polygon[(index + 1) % len(polygon)], (55, 60, 65))
        cube_edges = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
        for start, end in cube_edges:
            _line(image, width, height, outline[start], outline[end], (25, 30, 35))
    path = directory / "preview.png"
    _write_png(path, width, height, image)
    return path


def write_previews(outdir: Path | str, particles: Sequence[object], domain: Sequence[float]) -> tuple[Path, Path]:
    return write_vtm(outdir, particles, domain), write_png(outdir, particles, domain)
