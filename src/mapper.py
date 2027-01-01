"""2D occupancy grid mapping and C-space obstacle inflation (robot belief).

Implements the occupancy grid M^oc = (w, h, r_cell, o_x, o_y, OC) from
Lecture 4 with three discrete cell states: CELL_UNKNOWN, CELL_FREE, and
CELL_OCCUPIED. Range beams are stamped using only the estimated pose
p_hat = (x_hat, y_hat, theta_hat) and the measured ranges; ground-truth hit
coordinates are never read. Cells traversed by each beam are found with
Bresenham's integer line algorithm. Obstacles are enlarged into C_obs with a
square (Chebyshev) kernel so diagonal neighbours are covered as well.
"""

from __future__ import annotations

import math

import numpy as np

# GRID_WIDTH, GRID_HEIGHT, CELL_RESOLUTION, ORIGIN_X, and ORIGIN_Y define
# M^oc. SENSOR_FOV and SENSOR_MAX_RANGE reproduce the beam layout used by
# world.cast_rays(), and INFLATION_CELLS = ceil(ROBOT_RADIUS / r_cell) sets
# the C-space enlargement.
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
    SENSOR_FOV,
    SENSOR_MAX_RANGE,
)

# Ranges at or beyond this distance are treated as "no hit" (beam reached
# s_max without touching an obstacle).
_MAX_HIT_RANGE: float = SENSOR_MAX_RANGE - 1e-6


class OccupancyMapper:
    """Maintain M^oc from range scans and build the inflated C_obs grid."""

    def __init__(
        self,
        width: int = GRID_WIDTH,
        height: int = GRID_HEIGHT,
        r_cell: float = CELL_RESOLUTION,
        initial_grid: np.ndarray | None = None,
    ) -> None:
        """Create the grid, optionally pre-loaded with a static wall prior.

        Args:
            width: Number of grid columns (x-axis).
            height: Number of grid rows (y-axis).
            r_cell: Side length of one square cell in metres.
            initial_grid: Optional prior of shape ``(height, width)``, e.g.
                ``world.get_wall_grid()``. Defaults to all CELL_UNKNOWN.

        Raises:
            ValueError: If ``initial_grid`` does not match ``(height, width)``.

        """
        self.width = width
        self.height = height
        self.r_cell = r_cell

        if initial_grid is None:
            prior = np.full((height, width), CELL_UNKNOWN, dtype=np.int8)
        else:
            prior = np.array(initial_grid, dtype=np.int8)
            if prior.shape != (height, width):
                raise ValueError(
                    f"initial_grid shape {prior.shape} does not match "
                    f"({height}, {width})"
                )

        self._prior = prior
        # Kept for parity with the prior; update() never erases occupied
        # cells, so restoration on reset() uses self._prior directly.
        self._static_walls = prior == CELL_OCCUPIED
        self.grid = prior.copy()

    def reset(self) -> None:
        """Restore the grid to its prior (all unknown or static walls)."""
        np.copyto(self.grid, self._prior)

    def _world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        """Convert world coordinates (m) to grid indices ``(row, col)``."""
        col = math.floor((x - ORIGIN_X) / self.r_cell)
        row = math.floor((y - ORIGIN_Y) / self.r_cell)
        return row, col

    def _in_bounds(self, row: int, col: int) -> bool:
        """Return True if ``(row, col)`` lies inside the grid."""
        return 0 <= row < self.height and 0 <= col < self.width

    @staticmethod
    def bresenham(
        r0: int,
        c0: int,
        r1: int,
        c1: int,
    ) -> list[tuple[int, int]]:
        """Return the grid cells on the line from ``(r0, c0)`` to ``(r1, c1)``.

        Integer-only Bresenham line algorithm valid in all octants. The
        error term tracks the distance between the ideal line and the
        current cell; each iteration steps in column, row, or both.

        Args:
            r0: Start row index.
            c0: Start column index.
            r1: End row index.
            c1: End column index.

        Returns:
            Ordered, 8-connected list of ``(row, col)`` cells including both
            endpoints.

        """
        cells: list[tuple[int, int]] = []
        d_col = abs(c1 - c0)
        d_row = -abs(r1 - r0)
        step_col = 1 if c0 < c1 else -1
        step_row = 1 if r0 < r1 else -1
        err = d_col + d_row
        row, col = r0, c0

        while True:
            cells.append((row, col))
            if row == r1 and col == c1:
                return cells
            err2 = 2 * err # double the error term to avoid floating-point arithmetic
            if err2 >= d_row:
                err += d_row
                col += step_col
            if err2 <= d_col:
                err += d_col
                row += step_row

    def update(
        self,
        pose: tuple[float, float, float],
        ranges: np.ndarray,
    ) -> None:
        """Stamp one range scan into M^oc from the estimated pose.

        For beam i with relative angle phi_i and measured range d_i:

        1. Project the endpoint in the estimated frame:
           ``x_end = x_hat + d_i cos(theta_hat + phi_i)``,
           ``y_end = y_hat + d_i sin(theta_hat + phi_i)``.
        2. Trace cells from p_hat to the endpoint with Bresenham's line and
           carve only CELL_UNKNOWN cells to CELL_FREE. Already-occupied cells
           (static walls or detected obstacles) are never erased, preventing
           corner-grazing rays from flickering tight corridors open/closed.
        3. Mark the endpoint cell CELL_OCCUPIED if the beam hit something
           (``d_i < s_max``); otherwise it is marked CELL_FREE.

        All free traces are applied before any hits, so a beam passing
        through a cell cannot block a hit stamped by another beam in the
        same scan.

        Args:
            pose: Estimated pose ``(x_hat, y_hat, theta_hat)`` in metres and
                radians.
            ranges: Measured beam distances in metres, ordered exactly like
                ``world.cast_rays()``: beam i has relative angle
                ``-FOV/2 + i * FOV / n``.

        """
        ranges = np.asarray(ranges, dtype=np.float64)
        num_beams = ranges.size
        if num_beams == 0:
            return

        x_hat, y_hat, theta_hat = pose
        r0, c0 = self._world_to_grid(x_hat, y_hat)
        beam_angles = theta_hat + np.linspace(
            -0.5 * SENSOR_FOV,
            0.5 * SENSOR_FOV,
            num_beams,
            endpoint=False,
        )

        hit_cells: list[tuple[int, int]] = []
        for angle, dist in zip(beam_angles.tolist(), ranges.tolist()):
            has_hit = dist < _MAX_HIT_RANGE
            r1, c1 = self._world_to_grid(
                x_hat + dist * math.cos(angle),
                y_hat + dist * math.sin(angle),
            )

            line = self.bresenham(r0, c0, r1, c1)
            free_cells = line[:-1] if has_hit else line
            for row, col in free_cells:
                if not self._in_bounds(row, col):
                    break
                if self.grid[row, col] == CELL_UNKNOWN:
                    self.grid[row, col] = CELL_FREE

            if has_hit and self._in_bounds(r1, c1):
                hit_cells.append((r1, c1))

        for row, col in hit_cells:
            self.grid[row, col] = CELL_OCCUPIED

    def get_grid(self) -> np.ndarray:
        """Return a copy of the current occupancy grid."""
        return self.grid.copy()

    def inflate(self, inflation_cells: int = INFLATION_CELLS) -> np.ndarray:
        """Return C_obs: occupied cells enlarged by a square kernel.

        Every cell with ``max(|dr|, |dc|) <= inflation_cells`` from an
        occupied cell becomes CELL_OCCUPIED. A square (Chebyshev) kernel is
        used instead of a disk because with ROBOT_RADIUS = r_cell = 0.20 m a
        diagonal neighbour's centre is only sqrt(2) * 0.10 = 0.141 m from the
        occupied cell's corner, which is inside the robot's footprint.

        Args:
            inflation_cells: Enlargement radius in cells.

        Returns:
            Inflated copy of the grid; the internal grid is not modified.

        """
        inflated = self.grid.copy()
        radius = max(0, int(inflation_cells))
        occupied = self.grid == CELL_OCCUPIED
        if radius == 0 or not occupied.any():
            return inflated

        padded = np.pad(
            occupied, radius, mode="constant", constant_values=False
        )
        dilated = np.zeros_like(occupied)
        kernel_size = 2 * radius + 1
        for dr in range(kernel_size):
            for dc in range(kernel_size):
                dilated |= padded[dr : dr + self.height, dc : dc + self.width]

        inflated[dilated] = CELL_OCCUPIED
        return inflated
