"""Unit tests for the A* path planner."""

from __future__ import annotations

import math
import unittest
from itertools import pairwise

import numpy as np

from src.config import CELL_FREE, CELL_OCCUPIED, CELL_RESOLUTION, CELL_UNKNOWN
from src.planner import _grid_to_world, _world_to_grid, plan_path


def _path_length_m(path: list[tuple[float, float]]) -> float:
    """Return total Euclidean length of a waypoint sequence in metres."""
    return sum(
        math.hypot(x1 - x0, y1 - y0) for (x0, y0), (x1, y1) in pairwise(path)
    )


class PlannerTests(unittest.TestCase):
    """Check path cost, collision freedom, and invalid-route handling."""

    def _assert_valid_path(
        self,
        grid: np.ndarray,
        path: list[tuple[float, float]] | None,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        r_cell: float,
    ) -> list[tuple[int, int]]:
        """Assert path continuity, collision freedom, and no corner-cuts."""
        self.assertIsNotNone(path)
        assert path is not None
        self.assertGreaterEqual(len(path), 1)
        cells = [_world_to_grid(x, y, r_cell) for x, y in path]
        self.assertEqual(
            cells[0], _world_to_grid(start_xy[0], start_xy[1], r_cell)
        )
        self.assertEqual(
            cells[-1], _world_to_grid(goal_xy[0], goal_xy[1], r_cell)
        )

        rows, cols = grid.shape
        for r, c in cells:
            self.assertTrue(0 <= r < rows and 0 <= c < cols)
            self.assertNotEqual(grid[r, c], CELL_OCCUPIED)

        for (r0, c0), (r1, c1) in pairwise(cells):
            dr, dc = r1 - r0, c1 - c0
            self.assertEqual(max(abs(dr), abs(dc)), 1)
            if dr != 0 and dc != 0:
                self.assertNotEqual(grid[r0 + dr, c0], CELL_OCCUPIED)
                self.assertNotEqual(grid[r0, c0 + dc], CELL_OCCUPIED)

        return cells

    def test_open_grid_matches_optimal_octile_length(self) -> None:
        """Match the shortest octile distance when every grid cell is free."""
        r_cell = CELL_RESOLUTION
        grid = np.full((20, 20), CELL_FREE, dtype=np.int8)
        start_xy = _grid_to_world(1, 1, r_cell)
        goal_xy = _grid_to_world(12, 17, r_cell)

        path = plan_path(grid, start_xy, goal_xy, r_cell)
        self._assert_valid_path(grid, path, start_xy, goal_xy, r_cell)
        assert path is not None

        expected_m = r_cell * (16 + (math.sqrt(2.0) - 1.0) * 11)
        self.assertAlmostEqual(_path_length_m(path), expected_m, places=9)

    def test_unknown_grid_is_traversable_optimistically(self) -> None:
        """Traverse unknown cells optimistically along the diagonal route."""
        r_cell = CELL_RESOLUTION
        grid = np.full((10, 10), CELL_UNKNOWN, dtype=np.int8)
        start_xy = _grid_to_world(0, 0, r_cell)
        goal_xy = _grid_to_world(9, 9, r_cell)

        path = plan_path(grid, start_xy, goal_xy, r_cell)
        cells = self._assert_valid_path(grid, path, start_xy, goal_xy, r_cell)
        self.assertEqual(len(cells), 10)

    def test_u_trap_routes_around_pocket(self) -> None:
        """Route around the U instead of crossing into its closed pocket."""
        r_cell = CELL_RESOLUTION
        grid = np.full((20, 20), CELL_FREE, dtype=np.int8)
        # Build a U-trap opening to the left (col < 6).
        grid[7:14, 11] = CELL_OCCUPIED
        grid[13, 6:12] = CELL_OCCUPIED
        grid[7, 6:12] = CELL_OCCUPIED

        start_xy = _grid_to_world(10, 8, r_cell)
        goal_xy = _grid_to_world(10, 15, r_cell)

        path = plan_path(grid, start_xy, goal_xy, r_cell)
        cells = self._assert_valid_path(grid, path, start_xy, goal_xy, r_cell)
        self.assertLess(min(c for _, c in cells), 6)

    def test_sealed_room_returns_none(self) -> None:
        """Return None when occupied walls completely enclose the goal."""
        r_cell = CELL_RESOLUTION
        grid = np.full((20, 20), CELL_FREE, dtype=np.int8)
        grid[8:13, 8] = CELL_OCCUPIED
        grid[8:13, 12] = CELL_OCCUPIED
        grid[8, 8:13] = CELL_OCCUPIED
        grid[12, 8:13] = CELL_OCCUPIED

        start_xy = _grid_to_world(2, 2, r_cell)
        goal_xy = _grid_to_world(10, 10, r_cell)

        self.assertIsNone(plan_path(grid, start_xy, goal_xy, r_cell))

    def test_no_corner_cutting_across_diagonal_barrier(self) -> None:
        """Reject paths that cross a diagonal wall by cutting corners."""
        r_cell = CELL_RESOLUTION
        grid = np.full((6, 6), CELL_FREE, dtype=np.int8)
        for i in range(6):
            grid[i, 5 - i] = CELL_OCCUPIED

        start_xy = _grid_to_world(0, 0, r_cell)
        goal_xy = _grid_to_world(5, 5, r_cell)

        self.assertIsNone(plan_path(grid, start_xy, goal_xy, r_cell))

    def test_invalid_and_oob_endpoints_return_none(self) -> None:
        """Return None if either endpoint is occupied or outside the grid."""
        r_cell = CELL_RESOLUTION
        grid = np.full((10, 10), CELL_FREE, dtype=np.int8)
        grid[4, 4] = CELL_OCCUPIED

        free_xy = _grid_to_world(1, 1, r_cell)
        occ_xy = _grid_to_world(4, 4, r_cell)
        oob_xy = (-0.5, 0.5)

        self.assertIsNone(plan_path(grid, occ_xy, free_xy, r_cell))
        self.assertIsNone(plan_path(grid, free_xy, occ_xy, r_cell))
        self.assertIsNone(plan_path(grid, oob_xy, free_xy, r_cell))
        self.assertIsNone(plan_path(grid, free_xy, oob_xy, r_cell))

    def test_same_cell_start_and_goal_returns_cell_center(self) -> None:
        """Return one centered waypoint when start and goal occupy one cell."""
        r_cell = CELL_RESOLUTION
        grid = np.full((10, 10), CELL_FREE, dtype=np.int8)
        cell_center = _grid_to_world(3, 4, r_cell)

        path = plan_path(grid, cell_center, cell_center, r_cell)

        self.assertEqual(path, [cell_center])


if __name__ == "__main__":
    unittest.main()
