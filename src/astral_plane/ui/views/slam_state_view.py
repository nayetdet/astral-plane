from __future__ import annotations

from typing import Final

import numpy as np
import pygame
from numpy.typing import NDArray


class SlamStateView:
    _DETECTION_SCALE: Final[int] = 2
    _CELL_SIZE: Final[int] = 24
    _MIN_IMAGE_SIZE: Final[int] = 2
    _MIN_DISTANCE: Final[int] = 8
    _MARGIN: Final[int] = 5
    _MIN_RESPONSE: Final[float] = 100.0
    _RELATIVE_THRESHOLD: Final[float] = 0.01
    _MATCH_DISTANCE: Final[int] = 12

    def __init__(self) -> None:
        self._previous_corners: NDArray[np.int32] | None = None

    @staticmethod
    def _box_sum(values: NDArray[np.float32], radius: int) -> NDArray[np.float32]:
        padded = np.pad(values, ((radius, radius), (radius, radius)))
        integral = np.pad(padded, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
        size = 2 * radius + 1
        return (
            integral[size:, size:]
            - integral[:-size, size:]
            - integral[size:, :-size]
            + integral[:-size, :-size]
        )

    def _corner_response(self, rgb: NDArray[np.uint8]) -> NDArray[np.float32]:
        gray = np.dot(rgb[..., :3], np.array([0.299, 0.587, 0.114], dtype=np.float32))
        dy, dx = np.gradient(gray)
        xx = self._box_sum(dx * dx, 2)
        yy = self._box_sum(dy * dy, 2)
        xy = self._box_sum(dx * dy, 2)
        return ((xx + yy - np.sqrt((xx - yy) ** 2 + 4 * xy**2)) / 2).astype(np.float32)

    def _corners(self, rgb: NDArray[np.uint8]) -> list[tuple[int, int]]:
        if min(rgb.shape[:2]) < self._MIN_IMAGE_SIZE:
            return []

        response = self._corner_response(rgb)
        threshold = max(
            self._MIN_RESPONSE, float(response.max()) * self._RELATIVE_THRESHOLD
        )

        candidates: list[tuple[float, int, int]] = []
        height, width = response.shape
        for top in range(self._MARGIN, height - self._MARGIN, self._CELL_SIZE):
            for left in range(self._MARGIN, width - self._MARGIN, self._CELL_SIZE):
                cell = response[
                    top : min(top + self._CELL_SIZE, height - self._MARGIN),
                    left : min(left + self._CELL_SIZE, width - self._MARGIN),
                ]

                row, column = np.unravel_index(np.argmax(cell), cell.shape)
                if cell[row, column] > threshold:
                    candidates.append(
                        (float(cell[row, column]), int(left + column), int(top + row)),
                    )

        points: list[tuple[int, int]] = []
        for _, x, y in sorted(candidates, reverse=True):
            if all(
                (x - px) ** 2 + (y - py) ** 2 >= self._MIN_DISTANCE**2
                for px, py in points
            ):
                points.append((x, y))

        return points

    def render(self, rgb: NDArray[np.uint8]) -> pygame.Surface:
        surface = pygame.surfarray.make_surface(np.swapaxes(rgb, 0, 1))
        scale = self._DETECTION_SCALE
        size = (max(rgb.shape[1] // scale, 1), max(rgb.shape[0] // scale, 1))
        reduced = pygame.transform.smoothscale(surface, size)
        pixels = np.swapaxes(pygame.surfarray.array3d(reduced), 0, 1)
        corners = np.asarray(self._corners(pixels), dtype=np.int32).reshape(-1, 2)
        corners *= scale
        visible = corners
        if self._previous_corners is not None and len(corners):
            if len(self._previous_corners):
                distances = corners[:, None, :] - self._previous_corners[None, :, :]
                nearby = np.sum(distances * distances, axis=2).min(axis=1)
                visible = corners[nearby <= self._MATCH_DISTANCE**2]
            else:
                visible = corners[:0]
        self._previous_corners = corners
        for x, y in visible:
            pygame.draw.rect(surface, (0, 255, 70), (int(x) - 4, int(y) - 4, 9, 9), 2)

        return surface
