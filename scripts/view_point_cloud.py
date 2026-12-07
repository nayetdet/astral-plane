from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pygame
from numpy.typing import NDArray

PLY_TYPES = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


def header_lines(file: BinaryIO) -> Iterator[list[str]]:
    while True:
        line = file.readline()
        if not line:
            raise ValueError("Incomplete PLY header")
        fields = line.decode("ascii").split()
        if fields and fields[0] == "end_header":
            return
        if fields:
            yield fields


def read_header(file: BinaryIO) -> tuple[str, int, list[tuple[str, str]]]:
    if file.readline().strip() != b"ply":
        raise ValueError("Not a PLY file")
    encoding = ""
    vertex_count: int | None = None
    properties: list[tuple[str, str]] = []
    element = ""
    for fields in header_lines(file):
        if fields[0] == "format":
            encoding = fields[1]
        elif fields[0] == "element":
            element = fields[1]
            if element == "vertex":
                vertex_count = int(fields[2])
            elif vertex_count is None and int(fields[2]):
                raise ValueError("Vertex data must be the first element")
        elif fields[0] == "property" and element == "vertex":
            if (
                len(fields) != len(("property", "type", "name"))
                or fields[1] not in PLY_TYPES
            ):
                raise ValueError("Unsupported vertex property")
            properties.append((fields[2], PLY_TYPES[fields[1]]))
    if (
        vertex_count is None
        or vertex_count <= 0
        or not {"x", "y", "z"} <= {name for name, _ in properties}
    ):
        raise ValueError("PLY must contain vertices with x, y and z coordinates")
    return encoding, vertex_count, properties


def read_vertices(
    file: BinaryIO, encoding: str, count: int, properties: list[tuple[str, str]]
) -> tuple[NDArray, NDArray]:
    names = {name for name, _ in properties}
    channels = ("red", "green", "blue")
    if encoding == "ascii":
        dtype = np.dtype(properties)
        data = np.loadtxt(file, dtype=dtype, max_rows=count, ndmin=1)
    elif encoding in ("binary_little_endian", "binary_big_endian"):
        byte_order = "<" if encoding == "binary_little_endian" else ">"
        dtype = np.dtype([(name, byte_order + kind) for name, kind in properties])
        data = np.fromfile(file, dtype=dtype, count=count)
    else:
        raise ValueError(f"Unsupported PLY format: {encoding}")
    if len(data) != count:
        raise ValueError("Incomplete vertex data")
    points = np.column_stack([data[axis] for axis in ("x", "y", "z")])
    colors = (
        np.column_stack([data[channel] for channel in channels])
        if set(channels) <= names
        else np.full((count, 3), 200)
    )
    return points, colors


def load_ply(path: Path) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
    with path.open("rb") as file:
        encoding, count, properties = read_header(file)
        points, colors = read_vertices(file, encoding, count, properties)
    finite = np.isfinite(points).all(axis=1)
    if not finite.any():
        raise ValueError("PLY does not contain any finite points")
    return points[finite].astype(np.float32), np.clip(colors[finite], 0, 255).astype(
        np.uint8
    )


def draw_cloud(
    surface: pygame.Surface,
    points: NDArray[np.float32],
    colors: NDArray[np.uint8],
    *,
    angles: tuple[float, float],
    zoom: float,
) -> None:
    yaw, pitch = angles
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    rotated = np.empty_like(points)
    rotated[:, 0] = cy * points[:, 0] + sy * points[:, 2]
    z = -sy * points[:, 0] + cy * points[:, 2]
    rotated[:, 1] = cp * points[:, 1] - sp * z
    rotated[:, 2] = sp * points[:, 1] + cp * z
    radius = float(np.linalg.norm(points, axis=1).max())
    depth = max(radius * 2.8 / zoom, 0.8) - rotated[:, 2]
    near_plane = 0.1
    visible = depth > near_plane
    focal = min(surface.get_size()) * 1.15
    safe_depth = np.maximum(depth, near_plane)
    x = (surface.get_width() / 2 - focal * rotated[:, 0] / safe_depth).astype(int)
    y = (surface.get_height() / 2 + focal * rotated[:, 1] / safe_depth).astype(int)
    visible &= (x >= 1) & (x < surface.get_width() - 1)
    visible &= (y >= 1) & (y < surface.get_height() - 1)
    order = np.argsort(depth[visible])[::-1]
    pixels = pygame.surfarray.pixels3d(surface)
    x, y = x[visible][order], y[visible][order]
    visible_colors = colors[visible][order]
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        pixels[x + dx, y + dy] = visible_colors
    del pixels


def read_args() -> tuple[Path, NDArray[np.float32], NDArray[np.uint8]]:
    parser = argparse.ArgumentParser(description="View a PLY point cloud")
    parser.add_argument("file", type=Path, help="Path to a PLY file")
    args = parser.parse_args()
    try:
        points, colors = load_ply(args.file)
    except (IndexError, OSError, UnicodeError, ValueError) as error:
        parser.exit(1, f"Could not load {args.file}: {error}\n")
    return args.file, points, colors


def main() -> None:
    path, points, colors = read_args()
    points -= points.mean(axis=0)
    pygame.init()
    screen = pygame.display.set_mode((1000, 750), pygame.RESIZABLE)
    pygame.display.set_caption(f"{path.name} — drag to rotate, scroll to zoom")
    clock = pygame.time.Clock()
    yaw, pitch, zoom = 0.0, 0.45, 1.0
    dragging = False
    dirty = True
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                dragging = True
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging = False
            elif event.type == pygame.MOUSEMOTION and dragging:
                yaw += event.rel[0] * 0.01
                pitch = float(np.clip(pitch + event.rel[1] * 0.01, -1.45, 1.45))
                dirty = True
            elif event.type == pygame.MOUSEWHEEL:
                zoom = float(np.clip(zoom * 1.1**event.y, 0.15, 12.0))
                dirty = True
            elif event.type == pygame.VIDEORESIZE:
                screen = pygame.display.set_mode(event.size, pygame.RESIZABLE)
                dirty = True
        if dirty:
            screen.fill((36, 39, 44))
            draw_cloud(screen, points, colors, angles=(yaw, pitch), zoom=zoom)
            pygame.display.flip()
            dirty = False
        clock.tick(60)
    pygame.quit()


if __name__ == "__main__":
    main()
