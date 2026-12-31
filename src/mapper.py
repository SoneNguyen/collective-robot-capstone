"""2D occupancy grid mapping and C-space obstacle inflation."""

from __future__ import annotations

import math

import numpy as np

from src.config import (
    CELL_FREE,
    CELL_OCCUPIED,
    CELL_RESOLUTION,
    CELL_UNKNOWN,
    GRID_HEIGHT,
    GRID_WIDTH,
    INFLATION_CELLS,
    ORIGIN_X,
    ORIGIN_Y,
    SENSOR_MARCH_STEP,
    SENSOR_MAX_RANGE,
)


class OccupancyMapper:
    """Maintain an occupancy grid from rangefinder scans and inflate C_obs."""

    def __init__(
        self,
        width: int = GRID_WIDTH,
        height: int = GRID_HEIGHT,
        r_cell: float = CELL_RESOLUTION,
    ) -> None:
        self.width = width
        self.height = height
        self.r_cell = r_cell
        self.grid = np.full(
            (self.height, self.width),
            CELL_UNKNOWN,
            dtype=np.int8,
        )

    def reset(self) -> None:
        """Reset all grid cells back to CELL_UNKNOWN."""
        self.grid.fill(CELL_UNKNOWN)

    def _world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        col = math.floor((x - ORIGIN_X) / self.r_cell)
        row = math.floor((y - ORIGIN_Y) / self.r_cell)
        return row, col

    def _in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.height and 0 <= col < self.width

    def _trace_ray_free(
        self,
        start_x: float,
        start_y: float,
        end_x: float,
        end_y: float,
        step_size: float = SENSOR_MARCH_STEP,
    ) -> None:
        dx = end_x - start_x
        dy = end_y - start_y
        dist = math.hypot(dx, dy)
        if dist <= 1e-9:
            return

        step = max(step_size, self.r_cell * 0.25)
        num_steps = int(dist / step)
        step_scale = step / dist
        step_x = dx * step_scale
        step_y = dy * step_scale

        for k in range(num_steps):
            row, col = self._world_to_grid(
                start_x + k * step_x,
                start_y + k * step_y,
            )
            if not self._in_bounds(row, col):
                break
            if self.grid[row, col] != CELL_OCCUPIED:
                self.grid[row, col] = CELL_FREE

    def update(
        self,
        pose: tuple[float, float, float],
        ranges: np.ndarray,
        hit_points: list[tuple[float, float]],
    ) -> None:
        """Update free and occupied cells from a rangefinder scan at pose."""
        x, y, _ = pose
        max_hit_dist = SENSOR_MAX_RANGE - 1e-6

        for i, (hit_x, hit_y) in enumerate(hit_points):
            rng = float(ranges[i]) if i < len(ranges) else SENSOR_MAX_RANGE
            has_hit = rng < max_hit_dist

            trace_end_x, trace_end_y = hit_x, hit_y
            if has_hit and rng > 1e-9:
                # Stop free marching short of the hit cell so occupied wins.
                back_off = min(self.r_cell * 0.5, rng * 0.5)
                scale = (rng - back_off) / rng
                trace_end_x = x + (hit_x - x) * scale
                trace_end_y = y + (hit_y - y) * scale

            self._trace_ray_free(x, y, trace_end_x, trace_end_y)

            if has_hit:
                row, col = self._world_to_grid(hit_x, hit_y)
                if self._in_bounds(row, col):
                    self.grid[row, col] = CELL_OCCUPIED

    def get_grid(self) -> np.ndarray:
        """Return a copy of the current occupancy grid."""
        return self.grid.copy()

    def inflate(self, inflation_cells: int = INFLATION_CELLS) -> np.ndarray:
        """Return a C-space copy with occupied cells dilated by a disk."""
        inflated = self.grid.copy()
        radius = max(0, int(inflation_cells))
        if radius == 0:
            return inflated

        occupied = self.grid == CELL_OCCUPIED
        if not np.any(occupied):
            return inflated

        padded = np.pad(
            occupied, radius, mode="constant", constant_values=False
        )
        dilated = np.zeros_like(occupied, dtype=bool)
        r2 = radius * radius
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                if dr * dr + dc * dc <= r2:
                    r0 = radius + dr
                    c0 = radius + dc
                    dilated |= padded[
                        r0 : r0 + self.height, c0 : c0 + self.width
                    ]

        inflated[dilated] = CELL_OCCUPIED
        return inflated
