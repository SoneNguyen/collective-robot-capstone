"""Tests for seeded world generation, collision checks, and range sensing."""

import unittest

import numpy as np

import src.config as config
from src.world import RectObstacle, World


class WorldTests(unittest.TestCase):
    """Check deterministic obstacles and ground-truth world queries."""

    def test_seed_reproduces_obstacles_and_wall_grid(self) -> None:
        """Generate identical obstacles and static-wall grids for one seed."""
        first = World(seed=17)
        second = World(seed=17)

        self.assertEqual(first.obstacles, second.obstacles)
        np.testing.assert_array_equal(
            first.get_wall_grid(), second.get_wall_grid()
        )

    def test_wall_grid_is_a_copy_with_expected_dimensions(self) -> None:
        """Return an independent wall-grid copy with configured dimensions."""
        world = World()
        grid = world.get_wall_grid()

        self.assertEqual(grid.shape, (config.GRID_HEIGHT, config.GRID_WIDTH))
        original_value = world.wall_grid[0, 0]
        grid[0, 0] = config.CELL_FREE
        self.assertEqual(world.wall_grid[0, 0], original_value)

    def test_collision_checks_boundaries_and_obstacles(self) -> None:
        """Reject boundary or obstacle poses but allow a free-space pose."""
        world = World(seed=1)
        world.obstacles = [RectObstacle(2.0, 2.0, 0.5, 0.5)]

        self.assertTrue(world.check_collision(0.1, 1.0))
        self.assertTrue(world.check_collision(2.25, 2.25))
        self.assertFalse(world.check_collision(1.0, 1.0))

    def test_ray_cast_returns_max_range_in_clear_space(self) -> None:
        """Return max-range readings and endpoints when the world is empty."""
        world = World(seed=1)
        world.static_walls = []
        world.obstacles = []

        ranges, hit_points = world.cast_rays(6.0, 4.0, 0.0)

        self.assertEqual(ranges.shape, (config.SENSOR_RAYS,))
        self.assertTrue(np.all(ranges == config.SENSOR_MAX_RANGE))
        self.assertEqual(len(hit_points), config.SENSOR_RAYS)


if __name__ == "__main__":
    unittest.main()
