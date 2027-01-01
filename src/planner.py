"""Grid-based A* path planning in inflated configuration space (C-space).

Converts between global-frame coordinates (metres) and 2D occupancy-grid
indices ``(row, col)``, validates start and goal poses against grid bounds and
inflated obstacles, and computes collision-free waypoint sequences on an
8-connected grid.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

# CELL_OCCUPIED marks impassable C-space obstacle cells, while CELL_UNKNOWN
# marks unexplored cells penalized by UNKNOWN_CELL_COST during A* expansion.
# ORIGIN_X and ORIGIN_Y anchor conversions between world metres and grid cells.
from src.config import (
    CELL_OCCUPIED,
    CELL_UNKNOWN,
    ORIGIN_X,
    ORIGIN_Y,
    UNKNOWN_CELL_COST,
)

# 8-connected motion primitives as (d_row, d_col, base_step_cost):
# cardinal steps have unit cell cost (1.0) and diagonal steps cost sqrt(2).
NEIGHBORS: tuple[tuple[int, int, float], ...] = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, math.sqrt(2.0)),
    (-1, 1, math.sqrt(2.0)),
    (1, -1, math.sqrt(2.0)),
    (1, 1, math.sqrt(2.0)),
)


def _world_to_grid(
    x: float,
    y: float,
    r_cell: float,
) -> tuple[int, int]:
    """Convert global-frame coordinates (m) to grid indices ``(row, col)``.

    Args:
        x: World x-coordinate in metres.
        y: World y-coordinate in metres.
        r_cell: Side length of one square grid cell in metres.

    Returns:
        Grid cell indices ``(row, col)`` obtained by flooring offsets from
        ``(ORIGIN_X, ORIGIN_Y)``.

    """
    col = math.floor((x - ORIGIN_X) / r_cell)
    row = math.floor((y - ORIGIN_Y) / r_cell)
    return row, col


def _grid_to_world(
    row: int,
    col: int,
    r_cell: float,
) -> tuple[float, float]:
    """Convert grid indices ``(row, col)`` to the cell center in world frame.

    Args:
        row: Zero-based grid row index (y-axis).
        col: Zero-based grid column index (x-axis).
        r_cell: Side length of one square grid cell in metres.

    Returns:
        Cell center coordinates ``(x, y)`` in metres in the global frame.

    """
    x = ORIGIN_X + (col + 0.5) * r_cell
    y = ORIGIN_Y + (row + 0.5) * r_cell
    return x, y


def _in_bounds(cell: tuple[int, int], rows: int, cols: int) -> bool:
    """Return True if ``(row, col)`` lies inside a grid of ``(rows, cols)``.

    Args:
        cell: Candidate grid indices ``(row, col)``.
        rows: Total number of rows in the occupancy grid.
        cols: Total number of columns in the occupancy grid.

    Returns:
        True when ``0 <= row < rows`` and ``0 <= col < cols``; False otherwise.

    """
    row, col = cell
    # Explicit check: NumPy would silently wrap negative indices.
    return 0 <= row < rows and 0 <= col < cols


def _heuristic(
    cell_a: tuple[int, int],
    cell_b: tuple[int, int],
) -> float:
    """Return admissible, consistent Octile distance between two grid cells.

    Args:
        cell_a: First grid cell ``(row, col)``.
        cell_b: Second grid cell ``(row, col)``.

    Returns:
        Minimum 8-connected path length in cell units with cardinal cost 1.0
        and diagonal cost sqrt(2).

    """
    dr = abs(cell_a[0] - cell_b[0])
    dc = abs(cell_a[1] - cell_b[1])
    return max(dr, dc) + (math.sqrt(2.0) - 1.0) * min(dr, dc)


def plan_path(
    inflated_grid: np.ndarray,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    r_cell: float,
) -> list[tuple[float, float]] | None:
    """Find a collision-free world-frame waypoint path using A*.

    Validates that both endpoints map to in-bounds, non-occupied cells in the
    inflated C-space grid before searching for a minimum-cost path.

    Args:
        inflated_grid: 2D occupancy grid with obstacles inflated by robot
            radius, using ``CELL_UNKNOWN``, ``CELL_FREE``, and
            ``CELL_OCCUPIED``.
        start_xy: Start position ``(x, y)`` in metres in the global frame.
        goal_xy: Goal position ``(x, y)`` in metres in the global frame.
        r_cell: Side length of one square grid cell in metres.

    Returns:
        Ordered list of ``(x, y)`` waypoints in metres from start to goal, or
        ``None`` if either endpoint is invalid or no collision-free path
        exists.

    """
    rows, cols = inflated_grid.shape
    start_cell = _world_to_grid(start_xy[0], start_xy[1], r_cell)
    goal_cell = _world_to_grid(goal_xy[0], goal_xy[1], r_cell)

    # 1a. Reject out-of-bounds start or goal before indexing the grid array.
    if not _in_bounds(start_cell, rows, cols):
        return None
    if not _in_bounds(goal_cell, rows, cols):
        return None

    # 1b. Reject start or goal inside inflated C-space obstacles (C_obs).
    if (
        inflated_grid[start_cell] == CELL_OCCUPIED
        or inflated_grid[goal_cell] == CELL_OCCUPIED
    ):
        return None

    # 1c. Trivial case: start and goal already lie in the same grid cell.
    if start_cell == goal_cell:
        return [_grid_to_world(goal_cell[0], goal_cell[1], r_cell)]

    # 2. Initialize open list (min-heap), best g-scores, and parent links.
    open_heap: list[tuple[float, float, tuple[int, int]]] = []
    g_cost: dict[tuple[int, int], float] = {start_cell: 0.0}
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    heapq.heappush(
        open_heap,
        (_heuristic(start_cell, goal_cell), 0.0, start_cell),
    )

    # 3. Main A* search loop.
    while open_heap:
        _, current_g, current = heapq.heappop(open_heap)

        # Skip stale heap entries when a cheaper path was already found.
        if current_g > g_cost[current]:
            continue

        # Goal popped: backtrack parent links and convert cells to metres.
        if current == goal_cell:
            path_cells: list[tuple[int, int]] = [current]
            while current in came_from:
                current = came_from[current]
                path_cells.append(current)
            path_cells.reverse()
            return [_grid_to_world(r, c, r_cell) for r, c in path_cells]

        # 4. Expand 8-connected neighbors with strict no-corner-cutting.
        row, col = current
        for dr, dc, base_cost in NEIGHBORS:
            nr = row + dr
            nc = col + dc
            neighbor = (nr, nc)

            if not _in_bounds(neighbor, rows, cols):
                continue
            if inflated_grid[nr, nc] == CELL_OCCUPIED:
                continue

            # Disallow diagonal moves that squeeze past an occupied corner.
            if (
                dr != 0
                and dc != 0
                and (
                    inflated_grid[row + dr, col] == CELL_OCCUPIED
                    or inflated_grid[row, col + dc] == CELL_OCCUPIED
                )
            ):
                continue

            step_cost = base_cost
            if inflated_grid[nr, nc] == CELL_UNKNOWN:
                step_cost *= UNKNOWN_CELL_COST

            tentative_g = current_g + step_cost
            if tentative_g < g_cost.get(neighbor, math.inf):
                g_cost[neighbor] = tentative_g
                came_from[neighbor] = current
                f_score = tentative_g + _heuristic(neighbor, goal_cell)
                heapq.heappush(open_heap, (f_score, tentative_g, neighbor))

    # 5. Open list emptied before popping goal_cell: no valid path exists.
    return None
