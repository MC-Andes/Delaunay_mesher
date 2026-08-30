#!/usr/bin/env python3
"""Renderiza vistas exteriores, cortes y secciones ortogonales PNG desde salidas TXT 3D."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from typing import Iterable, Sequence
import zlib


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from external_postprocess.roundtrip import read_3d


COLORS = (
    (0.86, 0.25, 0.12),
    (0.96, 0.58, 0.10),
    (0.13, 0.62, 0.55),
    (0.12, 0.38, 0.72),
    (0.47, 0.27, 0.72),
)
REQUIRED = (
    "Input_nodos.txt",
    "Input_aristas.txt",
    "Input_caras.txt",
    "input_elements.txt",
)


@dataclass(frozen=True)
class CaseGeometry:
    case_id: str
    box: tuple[float, float, float]
    points: tuple[tuple[float, float, float], ...]
    triangles: tuple[tuple[int, int, int, int, int], ...]
    centers: dict[int, tuple[float, float, float]]
    sections: dict[str, tuple[tuple[int, tuple[tuple[float, float], ...]], ...]]
    section_counts: dict[str, int]
    particle_count: int


def _vector(values: Iterable[float]) -> str:
    return "<" + ",".join(format(float(value), ".10g") for value in values) + ">"


def _sample_classes(case_dir: Path) -> dict[int, int]:
    path = case_dir / "audit/sampled_inclusions.csv"
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = csv.DictReader(handle)
        result = {
            int(row["particle_id"]): int(row["class_id"])
            for row in rows
        }
    if not result:
        raise RuntimeError(f"no sampled inclusions in {path}")
    return result


def _intersection_polygon(
    topology,
    element,
    *,
    axis: int,
    value: float,
    projection: tuple[int, int],
    tolerance: float,
) -> tuple[tuple[float, float], ...]:
    edge_ids = {
        abs(edge_reference)
        for face_reference in element.faces
        for edge_reference in topology.faces[abs(face_reference) - 1].edges
    }
    candidates: list[tuple[float, float]] = []
    for edge_id in sorted(edge_ids):
        edge = topology.edges[edge_id - 1]
        start = topology.nodes[edge.nodes[0] - 1].coordinates
        end = topology.nodes[edge.nodes[1] - 1].coordinates
        first = start[axis] - value
        second = end[axis] - value
        if abs(first) <= tolerance:
            candidates.append((start[projection[0]], start[projection[1]]))
        if abs(second) <= tolerance:
            candidates.append((end[projection[0]], end[projection[1]]))
        if first * second < -(tolerance * tolerance):
            fraction = (value - start[axis]) / (end[axis] - start[axis])
            point = tuple(
                start[index] + fraction * (end[index] - start[index])
                for index in range(3)
            )
            candidates.append((point[projection[0]], point[projection[1]]))
    unique: list[tuple[float, float]] = []
    for point in candidates:
        if not any(math.dist(point, previous) <= tolerance for previous in unique):
            unique.append(point)
    if len(unique) < 3:
        return ()
    center = (
        math.fsum(point[0] for point in unique) / len(unique),
        math.fsum(point[1] for point in unique) / len(unique),
    )
    return tuple(
        sorted(
            unique,
            key=lambda point: math.atan2(
                point[1] - center[1], point[0] - center[0]
            ),
        )
    )


def load_case(case_dir: Path) -> CaseGeometry:
    missing = [name for name in REQUIRED if not (case_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"{case_dir.name}: missing {missing}")
    loaded = read_3d(case_dir)
    topology = loaded.topology
    classes = _sample_classes(case_dir)
    aggregates = tuple(
        element for element in topology.elements if element.phase == "aggregate"
    )
    if len(aggregates) != len(classes):
        raise RuntimeError(
            f"{case_dir.name}: {len(aggregates)} aggregate elements for {len(classes)} samples"
        )
    points = tuple(
        tuple(float(value) for value in node.coordinates) for node in topology.nodes
    )
    triangles: list[tuple[int, int, int, int, int]] = []
    centers: dict[int, tuple[float, float, float]] = {}
    section_definitions = {
        "xy_z050": (2, topology.box[2] / 2.0, (0, 1)),
        "xz_y100": (1, topology.box[1] / 2.0, (0, 2)),
        "yz_x050": (0, topology.box[0] / 2.0, (1, 2)),
    }
    sections: dict[str, list[tuple[int, tuple[tuple[float, float], ...]]]] = {
        name: [] for name in section_definitions
    }
    tolerance = max(topology.box) * 1.0e-9
    for particle_id, element in enumerate(aggregates, start=1):
        class_id = classes[particle_id]
        node_ids: set[int] = set()
        for face_reference in element.faces:
            face = topology.faces[abs(face_reference) - 1]
            cycle = face.nodes if face_reference > 0 else tuple(reversed(face.nodes))
            node_ids.update(cycle)
            anchor = cycle[0] - 1
            for index in range(1, len(cycle) - 1):
                triangles.append(
                    (
                        anchor,
                        cycle[index] - 1,
                        cycle[index + 1] - 1,
                        class_id,
                        particle_id,
                    )
                )
        centers[particle_id] = tuple(
            math.fsum(points[node_id - 1][axis] for node_id in node_ids)
            / len(node_ids)
            for axis in range(3)
        )
        for name, (axis, value, projection) in section_definitions.items():
            polygon = _intersection_polygon(
                topology,
                element,
                axis=axis,
                value=value,
                projection=projection,
                tolerance=tolerance,
            )
            if polygon:
                sections[name].append((class_id, polygon))
    return CaseGeometry(
        case_id=case_dir.name,
        box=tuple(float(value) for value in topology.box),
        points=points,
        triangles=tuple(triangles),
        centers=centers,
        sections={name: tuple(values) for name, values in sections.items()},
        section_counts={name: len(values) for name, values in sections.items()},
        particle_count=len(aggregates),
    )


def _box_edges(box: Sequence[float]):
    lx, ly, lz = box
    vertices = (
        (0.0, 0.0, 0.0),
        (lx, 0.0, 0.0),
        (lx, ly, 0.0),
        (0.0, ly, 0.0),
        (0.0, 0.0, lz),
        (lx, 0.0, lz),
        (lx, ly, lz),
        (0.0, ly, lz),
    )
    indices = (
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )
    return tuple((vertices[first], vertices[second]) for first, second in indices)


def write_3d_scene(path: Path, geometry: CaseGeometry, *, cutaway: bool) -> None:
    lx, ly, lz = geometry.box
    size = max(geometry.box)
    center = (lx / 2.0, ly / 2.0, lz / 2.0)
    selected = []
    for triangle in geometry.triangles:
        particle_id = triangle[4]
        particle_center = geometry.centers[particle_id]
        remove_octant = (
            particle_center[0] > lx / 2.0
            and particle_center[1] < ly / 2.0
            and particle_center[2] > lz / 2.0
        )
        if not cutaway or not remove_octant:
            selected.append(triangle)
    lines = [
        "#version 3.7;",
        "global_settings { assumed_gamma 1.0 ambient_light rgb <0.20,0.20,0.20> }",
        "background { color srgb <0.975,0.98,0.985> }",
        "camera {",
        "  orthographic",
        f"  location {_vector((center[0] + 1.50 * size, center[1] - 1.65 * size, center[2] + 1.35 * size))}",
        f"  look_at {_vector(center)}",
        "  sky <0,0,1>",
        "  right x*image_width/image_height",
        "  angle 39",
        "}",
        f"light_source {{ {_vector((lx + 1.8 * size, -1.3 * size, lz + 2.2 * size))} color rgb <1,1,1> }}",
        f"light_source {{ {_vector((-1.2 * size, ly + size, lz + size))} color rgb <0.42,0.45,0.52> }}",
        "mesh2 {",
        f"  vertex_vectors {{ {len(geometry.points)},",
    ]
    for index, point in enumerate(geometry.points):
        suffix = "," if index + 1 < len(geometry.points) else ""
        lines.append(f"    {_vector(point)}{suffix}")
    lines.extend(["  }", f"  texture_list {{ {len(COLORS)},"])
    for index, color in enumerate(COLORS):
        suffix = "," if index + 1 < len(COLORS) else ""
        lines.append(
            "    texture { pigment { color srgb "
            + _vector(color)
            + " } finish { diffuse 0.78 specular 0.20 roughness 0.045 } }"
            + suffix
        )
    lines.extend(["  }", f"  face_indices {{ {len(selected)},"])
    for index, triangle in enumerate(selected):
        suffix = "," if index + 1 < len(selected) else ""
        lines.append(
            f"    <{triangle[0]},{triangle[1]},{triangle[2]}>,{triangle[3] - 1}{suffix}"
        )
    lines.extend(["  }", "}"])
    radius = size / 650.0
    for first, second in _box_edges(geometry.box):
        lines.append(
            "cylinder { "
            + _vector(first)
            + ", "
            + _vector(second)
            + f", {radius:.10g} pigment {{ color srgb <0.08,0.10,0.14> }} "
            + "finish { diffuse 0.65 } }"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_section_scene(
    path: Path,
    polygons: Sequence[tuple[int, tuple[tuple[float, float], ...]]],
    dimensions: tuple[float, float],
) -> None:
    width, height = dimensions
    size = max(dimensions)
    lines = [
        "#version 3.7;",
        "global_settings { assumed_gamma 1.0 ambient_light rgb <1,1,1> }",
        "background { color srgb <0.975,0.98,0.985> }",
        "camera {",
        "  orthographic",
        f"  location {_vector((width / 2.0, height / 2.0, -5.0 * size))}",
        f"  look_at {_vector((width / 2.0, height / 2.0, 0.0))}",
        "  sky <0,1,0>",
        f"  right x*{1.08 * width:.10g}",
        f"  up y*{1.08 * height:.10g}",
        "}",
        "polygon { 5, <0,0,0>, "
        + _vector((width, 0.0, 0.0))
        + ", "
        + _vector((width, height, 0.0))
        + ", "
        + _vector((0.0, height, 0.0))
        + ", <0,0,0> pigment { color srgb <0.84,0.86,0.88> } finish { ambient 1 diffuse 0 } }",
    ]
    polygon_z = -size * 0.002
    edge_z = -size * 0.004
    edge_radius = size / 900.0
    for class_id, polygon in polygons:
        points = (*polygon, polygon[0])
        lines.append(
            f"polygon {{ {len(points)}, "
            + ", ".join(_vector((point[0], point[1], polygon_z)) for point in points)
            + " pigment { color srgb "
            + _vector(COLORS[class_id - 1])
            + " } finish { ambient 1 diffuse 0 } }"
        )
        for first, second in zip(polygon, (*polygon[1:], polygon[0])):
            local_radius = min(edge_radius, math.dist(first, second) / 9.0)
            lines.append(
                "cylinder { "
                + _vector((first[0], first[1], edge_z))
                + ", "
                + _vector((second[0], second[1], edge_z))
                + f", {local_radius:.10g} pigment {{ color srgb <0.07,0.08,0.10> }} "
                + "finish { ambient 1 diffuse 0 } }"
            )
    border_radius = size / 550.0
    corners = ((0.0, 0.0), (width, 0.0), (width, height), (0.0, height))
    for first, second in zip(corners, (*corners[1:], corners[0])):
        lines.append(
            "cylinder { "
            + _vector((first[0], first[1], edge_z * 1.5))
            + ", "
            + _vector((second[0], second[1], edge_z * 1.5))
            + f", {border_radius:.10g} pigment {{ color srgb <0.03,0.04,0.06> }} "
            + "finish { ambient 1 diffuse 0 } }"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render(scene: Path, output: Path, size: int, povray: str) -> None:
    completed = subprocess.run(
        [
            povray,
            f"+I{scene}",
            f"+O{output}",
            f"+W{size}",
            f"+H{size}",
            "+FN",
            "+Q9",
            "+A0.20",
            "+R3",
            "-D",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if completed.returncode != 0 or not output.is_file():
        raise RuntimeError(
            f"POV-Ray failed for {scene.name}:\n{completed.stdout[-4000:]}"
        )


def _paeth(left: int, above: int, upper_left: int) -> int:
    prediction = left + above - upper_left
    distances = (
        abs(prediction - left),
        abs(prediction - above),
        abs(prediction - upper_left),
    )
    return (left, above, upper_left)[distances.index(min(distances))]


def read_png(path: Path) -> tuple[int, int, bytearray]:
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError(f"not a PNG: {path}")
    cursor = 8
    compressed = bytearray()
    header = None
    while cursor < len(data):
        length = struct.unpack(">I", data[cursor : cursor + 4])[0]
        kind = data[cursor + 4 : cursor + 8]
        body = data[cursor + 8 : cursor + 8 + length]
        cursor += 12 + length
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            compressed.extend(body)
        elif kind == b"IEND":
            break
    if header is None:
        raise RuntimeError(f"PNG lacks IHDR: {path}")
    width, height, depth, color_type, compression, filtering, interlace = header
    if depth != 8 or color_type not in (2, 6) or (compression, filtering, interlace) != (0, 0, 0):
        raise RuntimeError(f"unsupported PNG encoding in {path}: {header}")
    channels = 3 if color_type == 2 else 4
    stride = width * channels
    raw = zlib.decompress(bytes(compressed))
    previous = bytearray(stride)
    rgb = bytearray(width * height * 3)
    offset = 0
    for y in range(height):
        filter_type = raw[offset]
        source = raw[offset + 1 : offset + 1 + stride]
        offset += stride + 1
        current = bytearray(stride)
        for index, value in enumerate(source):
            left = current[index - channels] if index >= channels else 0
            above = previous[index]
            upper_left = previous[index - channels] if index >= channels else 0
            if filter_type == 0:
                predictor = 0
            elif filter_type == 1:
                predictor = left
            elif filter_type == 2:
                predictor = above
            elif filter_type == 3:
                predictor = (left + above) // 2
            elif filter_type == 4:
                predictor = _paeth(left, above, upper_left)
            else:
                raise RuntimeError(f"unsupported PNG filter {filter_type}")
            current[index] = (value + predictor) & 0xFF
        for x in range(width):
            source_index = x * channels
            target_index = 3 * (y * width + x)
            if channels == 3:
                rgb[target_index : target_index + 3] = current[
                    source_index : source_index + 3
                ]
            else:
                alpha = current[source_index + 3] / 255.0
                for channel in range(3):
                    rgb[target_index + channel] = round(
                        alpha * current[source_index + channel]
                        + (1.0 - alpha) * 255
                    )
        previous = current
    return width, height, rgb


def _png_chunk(kind: bytes, body: bytes) -> bytes:
    payload = kind + body
    return (
        struct.pack(">I", len(body))
        + payload
        + struct.pack(">I", zlib.crc32(payload) & 0xFFFFFFFF)
    )


def write_png(path: Path, width: int, height: int, rgb: bytearray) -> None:
    rows = b"".join(
        b"\x00" + bytes(rgb[y * width * 3 : (y + 1) * width * 3])
        for y in range(height)
    )
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(
            b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
        )
        + _png_chunk(b"IDAT", zlib.compress(rows, 9))
        + _png_chunk(b"IEND", b"")
    )


def contact_sheet(paths: Sequence[Path], output: Path, *, columns: int = 3) -> None:
    images = [read_png(path) for path in paths]
    tile_width = max(image[0] for image in images)
    tile_height = max(image[1] for image in images)
    rows = math.ceil(len(images) / columns)
    gap = 12
    width = columns * tile_width + (columns + 1) * gap
    height = rows * tile_height + (rows + 1) * gap
    result = bytearray((232, 235, 239) * (width * height))
    for ordinal, (source_width, source_height, source) in enumerate(images):
        column = ordinal % columns
        row = ordinal // columns
        x0 = gap + column * (tile_width + gap) + (tile_width - source_width) // 2
        y0 = gap + row * (tile_height + gap) + (tile_height - source_height) // 2
        for source_y in range(source_height):
            source_start = 3 * source_y * source_width
            target_start = 3 * ((y0 + source_y) * width + x0)
            result[target_start : target_start + 3 * source_width] = source[
                source_start : source_start + 3 * source_width
            ]
    write_png(output, width, height, result)


def render_case(
    case_dir: Path, output_dir: Path, *, size: int, povray: str
) -> dict[str, object]:
    geometry = load_case(case_dir)
    scene_dir = output_dir / "scenes" / geometry.case_id
    scene_dir.mkdir(parents=True, exist_ok=True)
    case_output = output_dir / geometry.case_id
    case_output.mkdir(parents=True, exist_ok=True)
    images: list[Path] = []
    for stem, cutaway in (("exterior", False), ("corte_octante_3d", True)):
        scene = scene_dir / f"{stem}.pov"
        image = case_output / f"{geometry.case_id}_{stem}.png"
        write_3d_scene(scene, geometry, cutaway=cutaway)
        render(scene, image, size, povray)
        images.append(image)
    section_dimensions = {
        "xy_z050": (geometry.box[0], geometry.box[1]),
        "xz_y100": (geometry.box[0], geometry.box[2]),
        "yz_x050": (geometry.box[1], geometry.box[2]),
    }
    for name in ("xy_z050", "xz_y100", "yz_x050"):
        scene = scene_dir / f"corte_{name}.pov"
        image = case_output / f"{geometry.case_id}_corte_{name}.png"
        write_section_scene(scene, geometry.sections[name], section_dimensions[name])
        render(scene, image, size, povray)
        images.append(image)
    sheet = case_output / f"{geometry.case_id}_resumen.png"
    contact_sheet(images, sheet)
    return {
        "case_id": geometry.case_id,
        "particle_count": geometry.particle_count,
        "section_particle_counts": geometry.section_counts,
        "images": [str(path.relative_to(output_dir)) for path in (*images, sheet)],
        "contact_sheet_order": [
            "exterior",
            "corte_octante_3d",
            "corte_xy_z050",
            "corte_xz_y100",
            "corte_yz_x050",
        ],
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--case", action="append", required=True)
    parser.add_argument("--image-size", type=int, default=1000)
    parser.add_argument("--povray", default="povray")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    campaign = args.campaign.expanduser().resolve()
    output = args.outdir.expanduser().resolve()
    if not campaign.is_dir() or not (campaign / "campaign_validation.json").is_file():
        print(f"Error: invalid campaign directory: {campaign}", file=sys.stderr)
        return 2
    if args.image_size < 300:
        print("Error: --image-size must be at least 300", file=sys.stderr)
        return 2
    povray = shutil.which(args.povray) if Path(args.povray).parent == Path(".") else args.povray
    if povray is None or not Path(povray).is_file():
        print(f"Error: POV-Ray not found: {args.povray}", file=sys.stderr)
        return 2
    output.mkdir(parents=True, exist_ok=True)
    reports = []
    try:
        for case_id in args.case:
            reports.append(
                render_case(
                    campaign / "cases" / case_id,
                    output,
                    size=args.image_size,
                    povray=str(povray),
                )
            )
        exteriors = [
            output / report["images"][0]
            for report in reports
        ]
        overview = output / "comparacion_exteriores.png"
        contact_sheet(exteriors, overview)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    manifest = {
        "valid": True,
        "campaign": str(campaign),
        "image_size": args.image_size,
        "renderer": str(povray),
        "cases": reports,
        "overview": overview.name,
        "colors_by_size_class": {
            str(index): list(color) for index, color in enumerate(COLORS, start=1)
        },
    }
    (output / "visualization_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
