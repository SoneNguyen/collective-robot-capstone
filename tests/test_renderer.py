"""Tests for Pygame coordinate conversion, drawing, and HUD output."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
import pygame

import src.config as config
from src.renderer import Renderer
from src.world import RectObstacle, World


class RendererTests(unittest.TestCase):
    """Check rendered coordinates, semantic colors, HUD text, and cleanup."""

    def test_world_coordinates_convert_to_panel_pixels(self) -> None:
        """Map meter coordinates to the expected pixel position and y-axis."""
        renderer = Renderer.__new__(Renderer)
        renderer.scale = 10.0
        renderer.panel_h = 200

        self.assertEqual(renderer._to_px(1.2, 0.5, 5, 10), (17, 205))

    def test_trail_is_drawn_only_when_it_has_multiple_points(self) -> None:
        """Skip single-point trails and draw a line for multiple points."""
        renderer = Renderer.__new__(Renderer)
        renderer.scale = 10.0
        renderer.screen = pygame.Surface((1, 1))
        renderer.panel_h = 200
        trail = [(0.0, 0.0), (1.0, 1.0)]

        with patch("src.renderer.pygame.draw.lines") as draw_lines:
            renderer._draw_trail(trail, config.COLOR_TRUE_TRAIL, 0, 0)
            renderer._draw_trail(trail[:1], config.COLOR_TRUE_TRAIL, 0, 0)

        draw_lines.assert_called_once_with(
            renderer.screen,
            config.COLOR_TRUE_TRAIL,
            False,
            [(0, 200), (10, 190)],
            2,
        )

    def test_world_panel_uses_semantic_color_constants(self) -> None:
        """Pass configured colors to drawing calls for each world layer."""
        renderer = Renderer.__new__(Renderer)
        renderer.scale = 10.0
        renderer.panel_w = 120
        renderer.panel_h = 80
        renderer.screen = pygame.Surface((1, 1))

        world = World(seed=1)
        world.static_walls = [RectObstacle(x=0.0, y=0.0, w=1.0, h=1.0)]
        world.obstacles = [RectObstacle(x=2.0, y=2.0, w=1.0, h=1.0)]
        world.goal_xy = (5.0, 5.0)

        with (
            patch("src.renderer.pygame.draw.rect") as draw_rect,
            patch("src.renderer.pygame.draw.circle") as draw_circle,
            patch("src.renderer.pygame.draw.line") as draw_line,
            patch("src.renderer.pygame.draw.lines") as draw_lines,
        ):
            renderer._draw_world_panel(
                world=world,
                true_pose=(1.0, 1.0, 0.0),
                est_pose=(1.1, 1.0, 0.0),
                robot_radius=0.2,
                true_trail=[(0.0, 0.0), (1.0, 1.0)],
                est_trail=[(0.0, 0.0), (1.1, 1.0)],
                ray_hits=[(2.0, 1.0)],
                path=[(0.5, 0.5), (5.0, 5.0)],
                left_x=0,
                top_y=0,
            )

        rect_colors = [call.args[1] for call in draw_rect.call_args_list]
        self.assertEqual(
            rect_colors,
            [
                config.COLOR_FREE,
                config.COLOR_WALL,
                config.COLOR_OBSTACLE,
                config.COLOR_PANEL_BORDER,
            ],
        )

        circle_colors = [call.args[1] for call in draw_circle.call_args_list]
        self.assertEqual(
            circle_colors,
            [
                config.COLOR_GOAL,
                config.COLOR_TRUE_ROBOT,
                config.COLOR_EST_ROBOT,
            ],
        )

        line_colors = [call.args[1] for call in draw_line.call_args_list]
        self.assertEqual(
            line_colors,
            [
                config.COLOR_RAY,
                config.COLOR_ROBOT_HEADING,
                config.COLOR_EST_ROBOT,
            ],
        )

        trail_colors = [call.args[1] for call in draw_lines.call_args_list]
        self.assertEqual(
            trail_colors,
            [
                config.COLOR_PATH,
                config.COLOR_TRUE_TRAIL,
                config.COLOR_EST_TRAIL,
            ],
        )

    def test_distinct_semantic_colors_for_obstacle_goal_and_path(self) -> None:
        """Avoid reusing the same color for obstacles, goals, or paths."""
        self.assertEqual(
            len({config.COLOR_OBSTACLE, config.COLOR_GOAL, config.COLOR_PATH}),
            3,
        )

    def test_draw_renders_elapsed_time_in_hud(self) -> None:
        """Render elapsed time and right-align the selected noise preset."""
        renderer = Renderer.__new__(Renderer)
        renderer.scale = float(config.PIXELS_PER_METER)
        renderer.panel_w = config.PANEL_WIDTH_PX
        renderer.panel_h = config.PANEL_HEIGHT_PX
        renderer.gap = config.PANEL_GAP_PX
        renderer.hud_h = config.HUD_HEIGHT_PX
        renderer.screen = Mock()
        renderer.font = Mock()
        hud_text, elapsed_text, noise_text = Mock(), Mock(), Mock()
        noise_text.get_width.return_value = 72
        renderer.font.render.side_effect = [hud_text, elapsed_text, noise_text]

        with (
            patch.object(renderer, "_draw_world_panel"),
            patch.object(renderer, "_draw_map_panel"),
            patch("src.renderer.pygame.display.flip"),
        ):
            renderer.draw(
                world=World(seed=1),
                pose=(1.0, 1.0, 0.0),
                map_grid=np.zeros((1, 1), dtype=np.int8),
                elapsed_seconds=65.3,
                noise_preset="HIGH",
            )

        self.assertEqual(
            renderer.font.render.call_args_list[1].args[0],
            "Time elapsed: 00:01:05.3",
        )
        self.assertEqual(
            renderer.font.render.call_args_list[2].args[0], "Noise: HIGH"
        )
        self.assertEqual(
            renderer.screen.blit.call_args_list[2].args[1],
            (config.WINDOW_WIDTH_PX - config.PANEL_GAP_PX - 72, 44),
        )

    def test_close_quits_pygame(self) -> None:
        """Release the Pygame display when the renderer closes."""
        renderer = Renderer.__new__(Renderer)

        with patch("src.renderer.pygame.quit") as quit_pygame:
            renderer.close()

        quit_pygame.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
