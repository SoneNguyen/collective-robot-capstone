"""Tests that shared simulation and display constants stay consistent."""

import unittest

import src.config as config


class ConfigTests(unittest.TestCase):
    """Check that dimensions and limits derive from their source settings."""

    def test_world_dimensions_match_grid(self) -> None:
        """Keep world dimensions equal to grid size times cell resolution."""
        self.assertEqual(
            config.WORLD_WIDTH, config.GRID_WIDTH * config.CELL_RESOLUTION
        )
        self.assertEqual(
            config.WORLD_HEIGHT, config.GRID_HEIGHT * config.CELL_RESOLUTION
        )

    def test_derived_motion_and_rendering_constants_match_config(self) -> None:
        """Keep motion limits and panel dimensions tied to their inputs."""
        self.assertEqual(config.WHEELBASE, 2 * config.HALF_WHEELBASE)
        self.assertEqual(
            config.VELOCITY_MAX, config.PHI_DOT_MAX * config.WHEEL_RADIUS
        )
        self.assertEqual(
            config.PANEL_WIDTH_PX,
            int(config.WORLD_WIDTH * config.PIXELS_PER_METER),
        )
        self.assertEqual(
            config.PANEL_HEIGHT_PX,
            int(config.WORLD_HEIGHT * config.PIXELS_PER_METER),
        )


if __name__ == "__main__":
    unittest.main()
