from __future__ import annotations

import math

import numpy as np
import pygame

import src.config as config
from src.world import World


class Renderer:
    """Render the world, occupancy grid, sensor rays, pose trails, and HUD."""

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
        pygame.display.set_caption("Collective Robotics - Day 2")
        self.font = pygame.font.SysFont("consolas", 18)

    def _to_px(
        self, x_m: float, y_m: float, panel_left_px: int, panel_top_px: int
    ) -> tuple[int, int]:
        """Convert world coordinates (m) to screen pixel coordinates."""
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
        est_pose: tuple[float, float, float] | None = None,
        true_trail: list[tuple[float, float]] | None = None,
        est_trail: list[tuple[float, float]] | None = None,
        ray_hits: list[tuple[float, float]] | None = None,
    ) -> None:
        """Draw the HUD, world panel (with rays/trails), and occupancy grid panel."""
        resolved_est_pose = pose if est_pose is None else est_pose
        pos_error_m = math.hypot(
            pose[0] - resolved_est_pose[0],
            pose[1] - resolved_est_pose[1],
        )

        self.screen.fill(config.COLOR_BG)

        hud_text = self.font.render(
            f"Seed: {world.seed}  |  "
            f"True: ({pose[0]:.2f}, {pose[1]:.2f}, {pose[2]:.2f})  |  "
            f"Est: ({resolved_est_pose[0]:.2f}, {resolved_est_pose[1]:.2f})  |  "
            f"Pos Error: {pos_error_m:.2f} m",
            True,
            config.COLOR_HUD_TEXT,
        )
        self.screen.blit(hud_text, (self.gap, 18))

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
            left_x=left_x,
            top_y=top_y,
        )
        self._draw_map_panel(
            grid=world.get_wall_grid(),
            r_cell=world.r_cell,
            true_pose=pose,
            est_pose=resolved_est_pose,
            robot_radius=robot_radius,
            est_trail=est_trail or [],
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
        """Draw a polyline trail in world coordinates if at least 2 points exist."""
        if len(trail) < 2:
            return
        points_px = [
            self._to_px(px, py, panel_left_px, panel_top_px) for px, py in trail
        ]
        pygame.draw.lines(self.screen, color, False, points_px, width)

    def _draw_world_panel(
        self,
        world: World,
        true_pose: tuple[float, float, float],
        est_pose: tuple[float, float, float],
        robot_radius: float,
        true_trail: list[tuple[float, float]],
        est_trail: list[tuple[float, float]],
        ray_hits: list[tuple[float, float]],
        left_x: int,
        top_y: int,
    ) -> None:
        """Draw static walls, obstacles, goal, sensor rays, trails, and poses."""
        pygame.draw.rect(
            self.screen, config.COLOR_FREE, (left_x, top_y, self.panel_w, self.panel_h)
        )

        for wall in world.static_walls:
            px, py = self._to_px(wall.x, wall.y + wall.h, left_x, top_y)
            pygame.draw.rect(
                self.screen,
                config.COLOR_WALL,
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
                config.COLOR_OBSTACLE,
                (
                    px,
                    py,
                    int(round(obs.w * self.scale)),
                    int(round(obs.h * self.scale)),
                ),
            )

        gx, gy = self._to_px(world.goal_xy[0], world.goal_xy[1], left_x, top_y)
        pygame.draw.circle(
            self.screen, config.COLOR_GOAL, (gx, gy), int(round(0.25 * self.scale))
        )

        tx, ty, ttheta = true_pose
        trx, try_ = self._to_px(tx, ty, left_x, top_y)

        for hit_x, hit_y in ray_hits:
            hx, hy = self._to_px(hit_x, hit_y, left_x, top_y)
            pygame.draw.line(self.screen, config.COLOR_RAY, (trx, try_), (hx, hy), 1)

        self._draw_trail(true_trail, config.COLOR_TRUE_TRAIL, left_x, top_y, width=2)
        self._draw_trail(est_trail, config.COLOR_EST_TRAIL, left_x, top_y, width=2)

        # True pose: filled circle + heading line
        pygame.draw.circle(
            self.screen,
            config.COLOR_TRUE_ROBOT,
            (trx, try_),
            int(round(robot_radius * self.scale)),
        )
        thx, thy = self._to_px(
            tx + robot_radius * 1.6 * math.cos(ttheta),
            ty + robot_radius * 1.6 * math.sin(ttheta),
            left_x,
            top_y,
        )
        pygame.draw.line(
            self.screen, config.COLOR_ROBOT_HEADING, (trx, try_), (thx, thy), 3
        )

        # Estimated pose: outlined circle + heading line
        ex, ey, etheta = est_pose
        erx, ery = self._to_px(ex, ey, left_x, top_y)
        pygame.draw.circle(
            self.screen,
            config.COLOR_EST_ROBOT,
            (erx, ery),
            int(round(robot_radius * self.scale)),
            2,
        )
        ehx, ehy = self._to_px(
            ex + robot_radius * 1.6 * math.cos(etheta),
            ey + robot_radius * 1.6 * math.sin(etheta),
            left_x,
            top_y,
        )
        pygame.draw.line(self.screen, config.COLOR_EST_ROBOT, (erx, ery), (ehx, ehy), 2)

        pygame.draw.rect(
            self.screen,
            config.COLOR_PANEL_BORDER,
            (left_x, top_y, self.panel_w, self.panel_h),
            1,
        )

    def _draw_map_panel(
        self,
        grid: np.ndarray,
        r_cell: float,
        true_pose: tuple[float, float, float],
        est_pose: tuple[float, float, float],
        robot_radius: float,
        est_trail: list[tuple[float, float]],
        right_x: int,
        top_y: int,
    ) -> None:
        """Draw the occupancy grid with true and estimated pose overlays."""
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

        self._draw_trail(est_trail, config.COLOR_EST_TRAIL, right_x, top_y, width=2)

        tx, ty, ttheta = true_pose
        trx, try_ = self._to_px(tx, ty, right_x, top_y)
        pygame.draw.circle(
            self.screen,
            config.COLOR_TRUE_ROBOT,
            (trx, try_),
            int(round(robot_radius * self.scale)),
            2,
        )
        thx, thy = self._to_px(
            tx + robot_radius * 1.6 * math.cos(ttheta),
            ty + robot_radius * 1.6 * math.sin(ttheta),
            right_x,
            top_y,
        )
        pygame.draw.line(
            self.screen, config.COLOR_TRUE_ROBOT, (trx, try_), (thx, thy), 2
        )

        ex, ey, etheta = est_pose
        erx, ery = self._to_px(ex, ey, right_x, top_y)
        pygame.draw.circle(
            self.screen,
            config.COLOR_EST_ROBOT,
            (erx, ery),
            int(round(robot_radius * self.scale)),
            2,
        )
        ehx, ehy = self._to_px(
            ex + robot_radius * 1.6 * math.cos(etheta),
            ey + robot_radius * 1.6 * math.sin(etheta),
            right_x,
            top_y,
        )
        pygame.draw.line(self.screen, config.COLOR_EST_ROBOT, (erx, ery), (ehx, ehy), 2)

        pygame.draw.rect(
            self.screen,
            config.COLOR_PANEL_BORDER,
            (right_x, top_y, self.panel_w, self.panel_h),
            1,
        )

    def close(self) -> None:
        """Close the pygame window cleanly."""
        pygame.quit()
