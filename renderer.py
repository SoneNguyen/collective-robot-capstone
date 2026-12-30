from __future__ import annotations

import math

import numpy as np
import pygame

import config
from world import World


class Renderer:
    def __init__(self) -> None:
        self.scale = float(config.PIXELS_PER_METER)
        self.panel_w = config.PANEL_WIDTH_PX
        self.panel_h = config.PANEL_HEIGHT_PX
        self.gap = config.PANEL_GAP_PX
        self.hud_h = config.HUD_HEIGHT_PX

        pygame.init()
        self.screen = pygame.display.set_mode(
            (config.WINDOW_WIDTH_PX, config.WINDOW_HEIGHT_PX)
        )
        pygame.display.set_caption("Collective Robotics - Day 1")
        self.font = pygame.font.SysFont("consolas", 18)

    def _to_px(
        self, x_m: float, y_m: float, panel_left_px: int, panel_top_px: int
    ) -> tuple[int, int]:
        px = panel_left_px + int(round((x_m - config.ORIGIN_X) * self.scale))
        py = (
            panel_top_px
            + self.panel_h
            - int(round((y_m - config.ORIGIN_Y) * self.scale))
        )
        return px, py

    def draw(
        self,
        world: World,
        pose: tuple[float, float, float],
        robot_radius: float = config.ROBOT_RADIUS,
    ) -> None:
        self.screen.fill(config.COLOR_BG)

        hud_text = self.font.render(
            f"Seed: {world.seed}  |  Pose: ({pose[0]:.2f}, {pose[1]:.2f}, {pose[2]:.2f})",
            True,
            config.COLOR_FREE,
        )
        self.screen.blit(hud_text, (self.gap, 18))

        left_x = self.gap
        right_x = self.gap * 2 + self.panel_w
        top_y = self.hud_h + self.gap

        self._draw_world_panel(world, pose, robot_radius, left_x, top_y)
        self._draw_map_panel(
            world.get_wall_grid(), world.r_cell, pose, robot_radius, right_x, top_y
        )

        pygame.display.flip()

    def _draw_world_panel(
        self,
        world: World,
        pose: tuple[float, float, float],
        robot_radius: float,
        left_x: int,
        top_y: int,
    ) -> None:
        pygame.draw.rect(
            self.screen, config.COLOR_FREE, (left_x, top_y, self.panel_w, self.panel_h)
        )

        for wall in world.static_walls:
            px, py = self._to_px(wall.x, wall.y + wall.h, left_x, top_y)
            pygame.draw.rect(
                self.screen,
                config.COLOR_OCCUPIED,
                (
                    px,
                    py,
                    int(round(wall.w * self.scale)),
                    int(round(wall.h * self.scale)),
                ),
            )

        for obs in world.obstacles:
            px, py = self._to_px(obs.x, obs.y + obs.h, left_x, top_y)
            pygame.draw.rect(
                self.screen,
                config.COLOR_GOAL,
                (
                    px,
                    py,
                    int(round(obs.w * self.scale)),
                    int(round(obs.h * self.scale)),
                ),
            )

        gx, gy = self._to_px(world.goal_xy[0], world.goal_xy[1], left_x, top_y)
        pygame.draw.circle(
            self.screen, config.COLOR_PATH, (gx, gy), int(round(0.25 * self.scale))
        )

        x, y, theta = pose
        rx, ry = self._to_px(x, y, left_x, top_y)
        pygame.draw.circle(
            self.screen,
            config.COLOR_TRUE_ROBOT,
            (rx, ry),
            int(round(robot_radius * self.scale)),
        )
        hx, hy = self._to_px(
            x + robot_radius * 1.6 * math.cos(theta),
            y + robot_radius * 1.6 * math.sin(theta),
            left_x,
            top_y,
        )
        pygame.draw.line(self.screen, config.COLOR_OCCUPIED, (rx, ry), (hx, hy), 3)

    def _draw_map_panel(
        self,
        grid: np.ndarray,
        r_cell: float,
        pose: tuple[float, float, float],
        robot_radius: float,
        right_x: int,
        top_y: int,
    ) -> None:
        pygame.draw.rect(
            self.screen,
            config.COLOR_UNKNOWN,
            (right_x, top_y, self.panel_w, self.panel_h),
        )
        rows, cols = grid.shape
        cell_px = r_cell * self.scale

        for r in range(rows):
            for c in range(cols):
                val = grid[r, c]
                if val == config.CELL_UNKNOWN:
                    continue
                color = (
                    config.COLOR_OCCUPIED
                    if val == config.CELL_OCCUPIED
                    else config.COLOR_FREE
                )
                px = right_x + int(round(c * cell_px))
                py = top_y + self.panel_h - int(round((r + 1) * cell_px))
                pygame.draw.rect(
                    self.screen, color, (px, py, math.ceil(cell_px), math.ceil(cell_px))
                )

        x, y, theta = pose
        rx, ry = self._to_px(x, y, right_x, top_y)
        pygame.draw.circle(
            self.screen,
            config.COLOR_TRUE_ROBOT,
            (rx, ry),
            int(round(robot_radius * self.scale)),
            2,
        )
        hx, hy = self._to_px(
            x + robot_radius * 1.6 * math.cos(theta),
            y + robot_radius * 1.6 * math.sin(theta),
            right_x,
            top_y,
        )
        pygame.draw.line(self.screen, config.COLOR_EST_ROBOT, (rx, ry), (hx, hy), 2)

    def close(self) -> None:
        pygame.quit()
