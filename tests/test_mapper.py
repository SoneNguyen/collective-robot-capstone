"""Tests for occupancy evidence, wall priors, ray tracing, and inflation."""

import math
import unittest

import numpy as np

import src.config as config
from src.mapper import OccupancyMapper
from src.world import World

FORWARD_BEAM = config.SENSOR_RAYS // 2  # relative angle 0 rad


def _single_beam_ranges(dist: float) -> np.ndarray:
    """All beams at max range except the forward beam (relative angle 0)."""
    ranges = np.full(config.SENSOR_RAYS, config.SENSOR_MAX_RANGE)
    ranges[FORWARD_BEAM] = dist
    return ranges


class MapperTests(unittest.TestCase):
    """Check cell updates and the inflated obstacle map."""

    def test_initial_grid_is_all_unknown_and_reset_restores_it(self) -> None:
        """Reset a default map to unknown after manually occupying a cell."""
        mapper = OccupancyMapper(width=10, height=8, r_cell=0.2)

        self.assertEqual(mapper.grid.shape, (8, 10))
        self.assertEqual(mapper.grid.dtype, np.int8)
        self.assertTrue(np.all(mapper.grid == config.CELL_UNKNOWN))

        mapper.grid[2, 3] = config.CELL_OCCUPIED
        mapper.reset()

        self.assertTrue(np.all(mapper.grid == config.CELL_UNKNOWN))

    def test_wall_prior_is_loaded_and_restored_on_reset(self) -> None:
        """Restore the prior without preserving later caller mutations."""
        prior = np.full((8, 10), config.CELL_UNKNOWN, dtype=np.int8)
        prior[0, :] = config.CELL_OCCUPIED
        mapper = OccupancyMapper(width=10, height=8, initial_grid=prior)

        prior[1, 1] = config.CELL_OCCUPIED  # caller mutation must not leak
        mapper.grid[4, 4] = config.CELL_FREE
        mapper.reset()

        self.assertTrue(np.all(mapper.grid[0, :] == config.CELL_OCCUPIED))
        self.assertEqual(mapper.grid[1, 1], config.CELL_UNKNOWN)
        self.assertEqual(mapper.grid[4, 4], config.CELL_UNKNOWN)

    def test_prior_with_wrong_shape_raises(self) -> None:
        """Reject a prior whose shape differs from the map dimensions."""
        with self.assertRaises(ValueError):
            OccupancyMapper(width=10, height=8, initial_grid=np.zeros((3, 3)))

    def test_get_grid_returns_a_copy(self) -> None:
        """Keep mutations to a returned grid from changing mapper state."""
        mapper = OccupancyMapper(width=10, height=10, r_cell=0.2)
        grid = mapper.get_grid()

        grid[0, 0] = config.CELL_FREE

        self.assertEqual(mapper.grid[0, 0], config.CELL_UNKNOWN)

    def test_bresenham_includes_endpoints_and_is_8_connected(self) -> None:
        """Include endpoints and 8-connected steps in each tested line."""
        for r0, c0, r1, c1 in [
            (0, 0, 2, 5),
            (5, 5, 0, 0),
            (3, 7, 3, 1),
            (1, 1, 6, 1),
            (0, 0, 4, 4),
        ]:
            cells = OccupancyMapper.bresenham(r0, c0, r1, c1)

            self.assertEqual(cells[0], (r0, c0))
            self.assertEqual(cells[-1], (r1, c1))
            self.assertEqual(len(cells), max(abs(r1 - r0), abs(c1 - c0)) + 1)
            for (ra, ca), (rb, cb) in zip(cells, cells[1:]):
                self.assertEqual(max(abs(rb - ra), abs(cb - ca)), 1)

    def test_bresenham_single_cell(self) -> None:
        """Return one cell when both Bresenham endpoints are identical."""
        self.assertEqual(OccupancyMapper.bresenham(2, 3, 2, 3), [(2, 3)])

    def test_update_projects_ranges_from_estimated_heading(self) -> None:
        """Rotate the forward beam endpoint according to estimated heading."""
        ranges = _single_beam_ranges(1.0)

        east = OccupancyMapper()
        east.update((3.1, 3.1, 0.0), ranges)
        self.assertEqual(east.grid[15, 20], config.CELL_OCCUPIED)
        for col in range(15, 20):
            self.assertEqual(east.grid[15, col], config.CELL_FREE)

        north = OccupancyMapper()
        north.update((3.1, 3.1, math.pi / 2), ranges)
        self.assertEqual(north.grid[20, 15], config.CELL_OCCUPIED)
        self.assertNotEqual(north.grid[15, 20], config.CELL_OCCUPIED)

    def test_update_at_max_range_marks_only_free_cells(self) -> None:
        """Mark max-range traces free while creating no occupied endpoints."""
        mapper = OccupancyMapper()
        ranges = np.full(config.SENSOR_RAYS, config.SENSOR_MAX_RANGE)

        mapper.update((6.1, 4.1, 0.0), ranges)

        self.assertEqual(mapper.grid[20, 30], config.CELL_FREE)
        self.assertEqual(mapper.grid[20, 30 + 15], config.CELL_FREE)
        self.assertFalse(np.any(mapper.grid == config.CELL_OCCUPIED))

    def test_free_ray_does_not_overwrite_occupied_cell_or_wall(self) -> None:
        """Keep occupied walls and obstacles when free rays cross them."""
        prior = np.full(
            (config.GRID_HEIGHT, config.GRID_WIDTH),
            config.CELL_UNKNOWN,
            dtype=np.int8,
        )
        prior[15, 18] = config.CELL_OCCUPIED  # static wall on the beam
        mapper = OccupancyMapper(initial_grid=prior)
        mapper.grid[15, 17] = config.CELL_OCCUPIED  # already-detected obstacle

        mapper.update((3.1, 3.1, 0.0), _single_beam_ranges(1.0))

        self.assertEqual(mapper.grid[15, 16], config.CELL_FREE)
        self.assertEqual(mapper.grid[15, 17], config.CELL_OCCUPIED)
        self.assertEqual(mapper.grid[15, 18], config.CELL_OCCUPIED)
        self.assertEqual(mapper.grid[15, 20], config.CELL_OCCUPIED)

    def test_hits_survive_free_traces_from_other_beams(self) -> None:
        """Apply hits after free traces so later beams cannot erase them."""
        mapper = OccupancyMapper()
        ranges = np.full(config.SENSOR_RAYS, config.SENSOR_MAX_RANGE)
        ranges[FORWARD_BEAM] = 1.0  # hit at cell (15, 20)
        ranges[FORWARD_BEAM + 1] = 2.0  # neighbouring beam passes near it

        mapper.update((3.1, 3.1, 0.0), ranges)

        self.assertEqual(mapper.grid[15, 20], config.CELL_OCCUPIED)

    def test_update_with_empty_scan_is_a_no_op(self) -> None:
        """Leave the grid unchanged when the sensor returns no beams."""
        mapper = OccupancyMapper()

        mapper.update((3.1, 3.1, 0.0), np.array([]))

        self.assertTrue(np.all(mapper.grid == config.CELL_UNKNOWN))

    def test_beam_layout_matches_world_cast_rays(self) -> None:
        """Match mapper endpoints to hit locations from world rays."""
        world = World(seed=5)
        pose = (2.0, 4.0, 0.3)
        ranges, hit_points = world.cast_rays(*pose)
        mapper = OccupancyMapper()

        mapper.update(pose, ranges)

        for dist, (hx, hy) in zip(ranges, hit_points):
            if dist >= config.SENSOR_MAX_RANGE - 1e-6:
                continue
            row, col = mapper._world_to_grid(hx, hy)
            if mapper._in_bounds(row, col):
                self.assertEqual(mapper.grid[row, col], config.CELL_OCCUPIED)

    def test_drifted_estimate_stamps_obstacle_in_belief_frame(self) -> None:
        """Use estimated pose when stamping hits after odometry drift."""
        world = World(seed=5)
        true_pose = (1.0, 1.5, 0.0)  # facing the interior wall at x = 3.6
        est_pose = (1.3, 1.5, 0.0)  # 0.3 m drift along +x
        ranges, hit_points = world.cast_rays(*true_pose)
        mapper = OccupancyMapper()

        mapper.update(est_pose, ranges)

        dist = float(ranges[FORWARD_BEAM])
        self.assertLess(dist, config.SENSOR_MAX_RANGE)
        true_cell = mapper._world_to_grid(*hit_points[FORWARD_BEAM])
        belief_cell = mapper._world_to_grid(est_pose[0] + dist, est_pose[1])
        self.assertEqual(mapper.grid[belief_cell], config.CELL_OCCUPIED)
        self.assertNotEqual(true_cell, belief_cell)

    def test_inflate_zero_radius_and_empty_grid_return_unchanged_copy(
        self,
    ) -> None:
        """Return unchanged copies for empty maps and zero-radius inflation."""
        mapper = OccupancyMapper(width=8, height=8, r_cell=0.2)
        empty_inflated = mapper.inflate(inflation_cells=2)
        np.testing.assert_array_equal(empty_inflated, mapper.grid)

        mapper.grid[3, 3] = config.CELL_OCCUPIED
        zero_inflated = mapper.inflate(inflation_cells=0)
        np.testing.assert_array_equal(zero_inflated, mapper.grid)
        zero_inflated[0, 0] = config.CELL_FREE
        self.assertEqual(mapper.grid[0, 0], config.CELL_UNKNOWN)

    def test_inflate_radius_one_covers_diagonal_neighbours(self) -> None:
        """Cover all eight neighboring cells around one occupied cell."""
        mapper = OccupancyMapper(width=7, height=7, r_cell=0.2)
        mapper.grid[3, 3] = config.CELL_OCCUPIED

        inflated = mapper.inflate(inflation_cells=1)

        self.assertTrue(np.all(inflated[2:5, 2:5] == config.CELL_OCCUPIED))
        self.assertEqual(int(np.sum(inflated == config.CELL_OCCUPIED)), 9)

    def test_inflate_matches_chebyshev_dilation_for_multiple_radii(
        self,
    ) -> None:
        """Match independent dilation for radii one through three."""
        rng = np.random.default_rng(0)
        height, width = 12, 15

        for radius in (1, 2, 3):
            mapper = OccupancyMapper(width=width, height=height, r_cell=0.2)
            mapper.grid = rng.choice(
                [config.CELL_UNKNOWN, config.CELL_FREE, config.CELL_OCCUPIED],
                size=(height, width),
                p=[0.4, 0.5, 0.1],
            ).astype(np.int8)

            expected = mapper.grid.copy()
            for r, c in zip(*np.where(mapper.grid == config.CELL_OCCUPIED)):
                expected[
                    max(0, r - radius) : r + radius + 1,
                    max(0, c - radius) : c + radius + 1,
                ] = config.CELL_OCCUPIED

            np.testing.assert_array_equal(mapper.inflate(radius), expected)


if __name__ == "__main__":
    unittest.main()
