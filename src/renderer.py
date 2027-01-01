"""Pygame split-screen renderer for the world, belief map, and HUD."""

from __future__ import annotations

import math

import numpy as np
import pygame

from src import config
from src.world import World


class Renderer:
    """Render the world, occupancy grid, sensor rays, pose trails, and HUD."""

    def __init__(self) -> None:
        """Initialize Pygame window, panel dimensions, and HUD font."""
        self.scale = float(config.PIXELS_PER_METER)
        self.panel_w = config.PANEL_WIDTH_PX
        self.panel_h = config.PANEL_HEIGHT_PX
        self.gap = config.PANEL_GAP_PX
        self.hud_h = config.HUD_HEIGHT_PX

        pygame.init()
        self.screen = pygame.display.set_mode(
            (config.WINDOW_WIDTH_PX, config.WINDOW_HEIGHT_PX)
        )
        pygame.display.set_caption("Collective Robotics - Capstone")
        self.font = pygame.font.SysFont("consolas", 18)

    def _to_px(
        self, x_m: float, y_m: float, panel_left_px: int, panel_top_px: int
    ) -> tuple[int, int]:
        """Convert world coordinates (m) to screen pixel coordinates."""
        px = panel_left_px + round((x_m - config.ORIGIN_X) * self.scale)
        py = (
            panel_top_px
            + self.panel_h
            - round((y_m - config.ORIGIN_Y) * self.scale)
        )
        return px, py

    def draw(
        self,
        world: World,
        pose: tuple[float, float, float],
        robot_radius: float = config.ROBOT_RADIUS,
        est_pose: tuple[float, float, float] | None = None,
        true_trail: list[tuple[float, float]] | None = None,
        est_trail: list[tuple[float, float]] | None = None,
        ray_hits: list[tuple[float, float]] | None = None,
        map_grid: np.ndarray | None = None,
        inflated_grid: np.ndarray | None = None,
        path: list[tuple[float, float]] | None = None,
        status_note: str = "",
        elapsed_seconds: float = 0.0,
        noise_preset: str = config.DEFAULT_PRESET,
    ) -> None:
        """Draw HUD, world panel, and occupancy grid panel."""
        resolved_est_pose = pose if est_pose is None else est_pose
        pos_error_m = math.hypot(
            pose[0] - resolved_est_pose[0],
            pose[1] - resolved_est_pose[1],
        )

        self.screen.fill(config.COLOR_BG)

        hud_str = (
            f"Seed: {world.seed}  |  "
            f"True: ({pose[0]:.2f}, {pose[1]:.2f}, {pose[2]:.2f})  |  "
            f"Est: ({resolved_est_pose[0]:.2f}, "
            f"{resolved_est_pose[1]:.2f}, {resolved_est_pose[2]:.2f})  |  "
            f"Err: {pos_error_m:.2f} m"
        )
        if status_note:
            hud_str += f"  |  {status_note}"

        hud_text = self.font.render(hud_str, True, config.COLOR_HUD_TEXT)
        self.screen.blit(hud_text, (self.gap, 18))

        elapsed_tenths = max(0, int(elapsed_seconds * 10 + 0.5))
        hours, remainder = divmod(elapsed_tenths, 36_000)
        minutes, remainder = divmod(remainder, 600)
        seconds = remainder / 10
        elapsed_str = (
            f"Time elapsed: {hours:02d}:{minutes:02d}:{seconds:04.1f}"
        )
        elapsed_text = self.font.render(
            elapsed_str, True, config.COLOR_HUD_TEXT
        )
        self.screen.blit(elapsed_text, (self.gap, 44))

        noise_text = self.font.render(
            f"Noise: {noise_preset}", True, config.COLOR_HUD_TEXT
        )
        noise_x = config.WINDOW_WIDTH_PX - self.gap - noise_text.get_width()
        self.screen.blit(noise_text, (noise_x, 44))

        left_x = self.gap
        right_x = self.gap * 2 + self.panel_w
        top_y = self.hud_h + self.gap

        self._draw_world_panel(
            world=world,
            true_pose=pose,
            est_pose=resolved_est_pose,
            robot_radius=robot_radius,
            true_trail=true_trail or [],
            est_trail=est_trail or [],
            ray_hits=ray_hits or [],
            path=path or [],
            left_x=left_x,
            top_y=top_y,
        )

        resolved_grid = world.get_wall_grid() if map_grid is None else map_grid
        self._draw_map_panel(
            grid=resolved_grid,
            inflated_grid=inflated_grid,
            r_cell=world.r_cell,
            true_pose=pose,
            est_pose=resolved_est_pose,
            robot_radius=robot_radius,
            est_trail=est_trail or [],
            path=path or [],
            right_x=right_x,
            top_y=top_y,
        )

        pygame.display.flip()

    def _draw_trail(
        self,
        trail: list[tuple[float, float]],
        color: tuple[int, int, int],
        panel_left_px: int,
        panel_top_px: int,
        width: int = 2,
    ) -> None:
        """Draw a polyline trail in world coordinates when 2+ points exist."""
        if len(trail) < 2:
            return
        points_px = [
            self._to_px(px, py, panel_left_px, panel_top_px)
            for px, py in trail
        ]
        pygame.draw.lines(self.screen, color, False, points_px, width)

    def _draw_pose(
        self,
        pose: tuple[float, float, float],
        robot_radius: float,
        circle_color: tuple[int, int, int],
        heading_color: tuple[int, int, int],
        panel_left_px: int,
        panel_top_px: int,
        circle_width: int = 0,
        heading_width: int = 2,
    ) -> None:
        """Draw a circular robot marker and its heading needle."""
        x, y, theta = pose
        cx, cy = self._to_px(x, y, panel_left_px, panel_top_px)
        pygame.draw.circle(
            self.screen,
            circle_color,
            (cx, cy),
            round(robot_radius * self.scale),
            circle_width,
        )
        hx, hy = self._to_px(
            x + robot_radius * 1.6 * math.cos(theta),
            y + robot_radius * 1.6 * math.sin(theta),
            panel_left_px,
            panel_top_px,
        )
        pygame.draw.line(
            self.screen, heading_color, (cx, cy), (hx, hy), heading_width
        )

    def _draw_world_panel(
        self,
        world: World,
        true_pose: tuple[float, float, float],
        est_pose: tuple[float, float, float],
        robot_radius: float,
        true_trail: list[tuple[float, float]],
        est_trail: list[tuple[float, float]],
        ray_hits: list[tuple[float, float]],
        path: list[tuple[float, float]],
        left_x: int,
        top_y: int,
    ) -> None:
        """Draw walls, obstacles, goal, rays, trails, path, and poses."""
        pygame.draw.rect(
            self.screen,
            config.COLOR_FREE,
            (left_x, top_y, self.panel_w, self.panel_h),
        )

        for rects, color in (
            (world.static_walls, config.COLOR_WALL),
            (world.obstacles, config.COLOR_OBSTACLE),
        ):
            for rect in rects:
                px, py = self._to_px(rect.x, rect.y + rect.h, left_x, top_y)
                pygame.draw.rect(
                    self.screen,
                    color,
                    (
                        px,
                        py,
                        round(rect.w * self.scale),
                        round(rect.h * self.scale),
                    ),
                )

        gx, gy = self._to_px(world.goal_xy[0], world.goal_xy[1], left_x, top_y)
        pygame.draw.circle(
            self.screen, config.COLOR_GOAL, (gx, gy), round(0.25 * self.scale)
        )

        trx, try_ = self._to_px(true_pose[0], true_pose[1], left_x, top_y)
        for hit_x, hit_y in ray_hits:
            hx, hy = self._to_px(hit_x, hit_y, left_x, top_y)
            pygame.draw.line(
                self.screen, config.COLOR_RAY, (trx, try_), (hx, hy), 1
            )

        self._draw_trail(path, config.COLOR_PATH, left_x, top_y, width=2)
        self._draw_trail(
            true_trail, config.COLOR_TRUE_TRAIL, left_x, top_y, width=2
        )
        self._draw_trail(
            est_trail, config.COLOR_EST_TRAIL, left_x, top_y, width=2
        )

        self._draw_pose(
            true_pose,
            robot_radius,
            config.COLOR_TRUE_ROBOT,
            config.COLOR_ROBOT_HEADING,
            left_x,
            top_y,
            circle_width=0,
            heading_width=3,
        )
        self._draw_pose(
            est_pose,
            robot_radius,
            config.COLOR_EST_ROBOT,
            config.COLOR_EST_ROBOT,
            left_x,
            top_y,
            circle_width=2,
            heading_width=2,
        )

        pygame.draw.rect(
            self.screen,
            config.COLOR_PANEL_BORDER,
            (left_x, top_y, self.panel_w, self.panel_h),
            1,
        )

    def _draw_map_panel(
        self,
        grid: np.ndarray,
        inflated_grid: np.ndarray | None,
        r_cell: float,
        true_pose: tuple[float, float, float],
        est_pose: tuple[float, float, float],
        robot_radius: float,
        est_trail: list[tuple[float, float]],
        path: list[tuple[float, float]],
        right_x: int,
        top_y: int,
    ) -> None:
        """Draw the occupancy grid, C-space inflation, path, and poses."""
        pygame.draw.rect(
            self.screen,
            config.COLOR_UNKNOWN,
            (right_x, top_y, self.panel_w, self.panel_h),
        )
        rows, cols = grid.shape
        cell_px = r_cell * self.scale
        inflation_grid = (
            inflated_grid
            if inflated_grid is not None and inflated_grid.shape == grid.shape
            else None
        )

        for r in range(rows):
            for c in range(cols):
                val = grid[r, c]
                inflated_occ = (
                    inflation_grid is not None
                    and inflation_grid[r, c] == config.CELL_OCCUPIED
                )
                if val == config.CELL_UNKNOWN and not inflated_occ:
                    continue
                if val == config.CELL_OCCUPIED:
                    color = config.COLOR_OCCUPIED
                elif inflated_occ:
                    color = config.COLOR_INFLATED
                else:
                    color = config.COLOR_FREE

                px = right_x + round(c * cell_px)
                py = top_y + self.panel_h - round((r + 1) * cell_px)
                pygame.draw.rect(
                    self.screen,
                    color,
                    (px, py, math.ceil(cell_px), math.ceil(cell_px)),
                )

        self._draw_trail(path, config.COLOR_PATH, right_x, top_y, width=2)
        self._draw_trail(
            est_trail, config.COLOR_EST_TRAIL, right_x, top_y, width=2
        )

        self._draw_pose(
            true_pose,
            robot_radius,
            config.COLOR_TRUE_ROBOT,
            config.COLOR_TRUE_ROBOT,
            right_x,
            top_y,
            circle_width=2,
            heading_width=2,
        )
        self._draw_pose(
            est_pose,
            robot_radius,
            config.COLOR_EST_ROBOT,
            config.COLOR_EST_ROBOT,
            right_x,
            top_y,
            circle_width=2,
            heading_width=2,
        )

        pygame.draw.rect(
            self.screen,
            config.COLOR_PANEL_BORDER,
            (right_x, top_y, self.panel_w, self.panel_h),
            1,
        )

    def close(self) -> None:
        """Close the pygame window cleanly."""
        pygame.quit()
