from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

import numpy as np
import pygame
from numpy.typing import NDArray

from astral_plane.schemas.rgbd_frame import RGBDFrame


class PointCloudView:
    _SAMPLE_STEP: Final[int] = 3
    _VOXEL_SIZE: Final[float] = 0.008
    _MAX_POINTS: Final[int] = 500_000
    _COMPACTION_TARGET: Final[float] = 0.8
    _UPDATE_INTERVAL: Final[float] = 0.2
    _RENDER_INTERVAL: Final[float] = 0.1
    _MIN_DEPTH_MM: Final[int] = 150
    _MAX_DEPTH_MM: Final[int] = 6000
    _NEAR_PLANE: Final[float] = 0.1
    _SEGMENT_GAP: Final[float] = 0.5
    _FX: Final[float] = 517.306408
    _FY: Final[float] = 516.469215
    _CX: Final[float] = 318.643040
    _CY: Final[float] = 255.313989

    def __init__(self) -> None:
        self._points: NDArray[np.float32] = np.empty((0, 3), dtype=np.float32)
        self._colors: NDArray[np.uint8] = np.empty((0, 3), dtype=np.uint8)
        self._segments: NDArray[np.int32] = np.empty(0, dtype=np.int32)
        self._voxel_size: float = self._VOXEL_SIZE
        self._voxels: set[tuple[int, int, int, int]] = set()
        self._last_update: float = float("-inf")
        self._last_render: float = float("-inf")
        self._surface: pygame.Surface | None = None
        self._dirty: bool = True
        self._yaw: float = 0.0
        self._pitch: float = 0.45
        self._zoom: float = 1.0
        self._dragging: bool = False

    def handle_events(
        self, events: Iterable[pygame.event.Event], area: pygame.Rect
    ) -> None:
        for event in events:
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                self._dragging = area.collidepoint(event.pos)
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                self._dragging = False
            elif event.type == pygame.MOUSEMOTION and self._dragging:
                self._yaw += event.rel[0] * 0.01
                self._pitch = float(
                    np.clip(self._pitch + event.rel[1] * 0.01, -1.45, 1.45)
                )
                self._dirty = True
            elif event.type == pygame.MOUSEWHEEL and area.collidepoint(
                pygame.mouse.get_pos()
            ):
                self._zoom = float(np.clip(self._zoom * 1.1**event.y, 0.15, 12.0))
                self._dirty = True

    def clear(self) -> None:
        self._points = np.empty((0, 3), dtype=np.float32)
        self._colors = np.empty((0, 3), dtype=np.uint8)
        self._segments = np.empty(0, dtype=np.int32)
        self._voxel_size = self._VOXEL_SIZE
        self._voxels.clear()
        self._last_update = float("-inf")
        self._surface = None
        self._dirty = True

    def export_ply(self) -> Path:
        if not len(self._points):
            raise ValueError("The point cloud is empty")

        path = Path("exports") / (
            f"point_cloud_{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%f}.ply"
        )

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            (
                "ply\n"
                "format binary_little_endian 1.0\n"
                f"element vertex {len(self._points)}\n"
                "property float x\n"
                "property float y\n"
                "property float z\n"
                "property uchar red\n"
                "property uchar green\n"
                "property uchar blue\n"
                "end_header\n"
            ).encode("ascii")
            + np.rec.fromarrays(
                [*self._points.T, *self._colors.T],
                names="x,y,z,red,green,blue",
                formats=["<f4", "<f4", "<f4", "u1", "u1", "u1"],
            ).tobytes()
        )

        return path

    def update(
        self,
        frame: RGBDFrame,
        pose: NDArray[np.float32],
        *,
        tracking: bool,
        frame_updated: bool,
        map_segment: int,
    ) -> None:
        if (
            tracking
            and frame_updated
            and frame.timestamp - self._last_update >= self._UPDATE_INTERVAL
        ):
            self._add(frame, pose, map_segment)
            self._last_update = frame.timestamp

    def render(self, timestamp: float, size: tuple[int, int]) -> pygame.Surface:
        if self._surface is None or (
            self._dirty and timestamp - self._last_render >= self._RENDER_INTERVAL
        ):
            self._surface = pygame.Surface(size)
            self._surface.fill((36, 39, 44))
            if len(self._points):
                self._draw(self._surface)
            self._last_render = timestamp
            self._dirty = False
        return self._surface

    def _add(
        self, frame: RGBDFrame, pose: NDArray[np.float32], map_segment: int
    ) -> None:
        samples = self._sample_frame(frame, pose)
        if samples is None:
            return

        world_points, colors = samples
        voxel_coordinates = np.floor(world_points / self._voxel_size).astype(np.int32)
        _, point_indices = np.unique(voxel_coordinates, axis=0, return_index=True)
        point_indices.sort()

        new_point_indices = [
            index
            for index in point_indices
            if (map_segment, *voxel_coordinates[index]) not in self._voxels
        ]

        if not new_point_indices:
            return

        self._voxels.update(
            (map_segment, *voxel_coordinates[index]) for index in new_point_indices
        )
        self._points = np.concatenate((self._points, world_points[new_point_indices]))
        self._colors = np.concatenate((self._colors, colors[new_point_indices]))
        self._segments = np.concatenate(
            (
                self._segments,
                np.full(len(new_point_indices), map_segment, dtype=np.int32),
            )
        )
        if len(self._points) > self._MAX_POINTS:
            self._compact()
        self._dirty = True

    def _sample_frame(
        self, frame: RGBDFrame, pose: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], NDArray[np.uint8]] | None:
        sample_step = self._SAMPLE_STEP
        depth_samples = frame.depth_mm[::sample_step, ::sample_step]
        rows, columns = np.nonzero(
            (depth_samples > self._MIN_DEPTH_MM) & (depth_samples < self._MAX_DEPTH_MM)
        )

        if not len(rows):
            return None

        distance = depth_samples[rows, columns].astype(np.float32) / 1000.0
        camera_points = np.column_stack(
            (
                (columns * sample_step - self._CX) * distance / self._FX,
                (rows * sample_step - self._CY) * distance / self._FY,
                distance,
            )
        ).astype(np.float32)

        rotation = pose[:3, :3]
        camera_origin = -rotation.T @ pose[:3, 3]
        world_points = camera_points @ rotation + camera_origin
        colors = frame.rgb[rows * sample_step, columns * sample_step]
        return world_points, colors

    def _draw(self, surface: pygame.Surface) -> None:
        points = np.empty_like(self._points)
        offset = 0.0
        for segment in np.unique(self._segments):
            mask = self._segments == segment
            group = self._rotate(self._points[mask] - self._points[mask].mean(axis=0))
            minimum = float(group[:, 0].min())
            maximum = float(group[:, 0].max())
            group[:, 0] += offset - minimum
            points[mask] = group
            offset += maximum - minimum + self._SEGMENT_GAP

        points -= points.mean(axis=0)
        radius = float(np.linalg.norm(points, axis=1).max())
        distance = max(radius * 2.8 / self._zoom, 0.8)
        depth = distance - points[:, 2]
        visible = depth > self._NEAR_PLANE
        focal = min(surface.get_size()) * 1.15
        safe_depth = np.maximum(depth, self._NEAR_PLANE)
        x = (surface.get_width() / 2 - focal * points[:, 0] / safe_depth).astype(int)
        y = (surface.get_height() / 2 + focal * points[:, 1] / safe_depth).astype(int)
        visible &= (x >= 1) & (x < surface.get_width() - 1)
        visible &= (y >= 1) & (y < surface.get_height() - 1)
        if not visible.any():
            return

        order = np.argsort(depth[visible])[::-1]
        x, y = x[visible][order], y[visible][order]
        colors = self._colors[visible][order]
        pixels = pygame.surfarray.pixels3d(surface)
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            pixels[x + dx, y + dy] = colors

        del pixels

    def _compact(self) -> None:
        voxel_size = self._voxel_size * 1.1
        while True:
            voxel_coordinates = np.floor(self._points / voxel_size).astype(np.int32)
            voxel_keys = np.column_stack((self._segments, voxel_coordinates))
            unique_voxels, voxel_groups = np.unique(
                voxel_keys, axis=0, return_inverse=True
            )

            if len(unique_voxels) <= self._MAX_POINTS * self._COMPACTION_TARGET:
                break

            voxel_size *= 1.1

        counts = np.bincount(voxel_groups, minlength=len(unique_voxels)).astype(
            np.float32
        )

        points = np.zeros((len(unique_voxels), 3), dtype=np.float32)
        colors = np.zeros((len(unique_voxels), 3), dtype=np.float32)
        np.add.at(points, voxel_groups, self._points)
        np.add.at(colors, voxel_groups, self._colors)
        self._points = points / counts[:, None]
        self._colors = (colors / counts[:, None]).astype(np.uint8)
        self._segments = unique_voxels[:, 0].astype(np.int32)
        self._voxel_size = voxel_size
        self._voxels = {tuple(voxel) for voxel in unique_voxels}

    def _rotate(self, points: NDArray[np.float32]) -> NDArray[np.float32]:
        cy, sy = np.cos(self._yaw), np.sin(self._yaw)
        cp, sp = np.cos(self._pitch), np.sin(self._pitch)
        rotated = points.copy()
        rotated[:, 0] = cy * points[:, 0] + sy * points[:, 2]
        rotated[:, 2] = -sy * points[:, 0] + cy * points[:, 2]
        rotated[:, 1] = cp * points[:, 1] - sp * rotated[:, 2]
        rotated[:, 2] = sp * points[:, 1] + cp * rotated[:, 2]
        return rotated
