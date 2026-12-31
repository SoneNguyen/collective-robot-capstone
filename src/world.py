"""
Ground-truth 2D world environment, obstacles, collisions, and range sensing.

Defines the static building walls, deterministic seeded random obstacles,
circular robot collision queries, and exteroceptive 2D rangefinder ray
casting. Kept strictly isolated from the robot's belief modules.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src import config


@dataclass(frozen=True)
class RectObstacle:
    """Axis-aligned rectangular obstacle defined by bottom-left and size."""

    x: float
    y: float
    w: float
    h: float


class World:
    """Ground-truth simulation world with walls, obstacles, and ray sensor."""

    def __init__(self, seed: int = config.DEFAULT_SEED) -> None:
        """Build static walls, rasterize wall prior, and seed obstacles."""
        self.seed = seed
        self.width_cells = config.GRID_WIDTH
        self.height_cells = config.GRID_HEIGHT
        self.r_cell = config.CELL_RESOLUTION
        self.origin_x = config.ORIGIN_X
        self.origin_y = config.ORIGIN_Y
        self.width_m = config.WORLD_WIDTH
        self.height_m = config.WORLD_HEIGHT
        self.start_pose = config.START_POSITION
        self.goal_pose = config.GOAL_POSITION
        self.goal_xy = (config.GOAL_POSITION[0], config.GOAL_POSITION[1])

        self.static_walls: list[RectObstacle] = self._build_static_walls()
        self.wall_grid: np.ndarray = self._rasterize_wall_grid()
        self.obstacles: list[RectObstacle] = self._generate_random_obstacles(
            seed
        )

    def _build_static_walls(self) -> list[RectObstacle]:
        """Return outer boundary walls and interior walls with doorways."""
        t = self.r_cell
        w, h = self.width_m, self.height_m
        return [
            RectObstacle(0.0, 0.0, w, t),
            RectObstacle(0.0, h - t, w, t),
            RectObstacle(0.0, 0.0, t, h),
            RectObstacle(w - t, 0.0, t, h),
            RectObstacle(3.6, 0.0, t, 3.2),
            RectObstacle(3.6, 5.8, t, h - 5.8),
            RectObstacle(7.8, 2.2, t, 3.4),
        ]

    def _rasterize_wall_grid(self) -> np.ndarray:
        """Rasterize static walls only into a grid of shape (height, width)."""
        grid = np.full(
            (self.height_cells, self.width_cells),
            config.CELL_UNKNOWN,
            dtype=np.int8,
        )
        for r in range(self.height_cells):
            cy = self.origin_y + (r + 0.5) * self.r_cell
            for c in range(self.width_cells):
                cx = self.origin_x + (c + 0.5) * self.r_cell
                if any(
                    self._point_in_rect(cx, cy, wall)
                    for wall in self.static_walls
                ):
                    grid[r, c] = config.CELL_OCCUPIED
        return grid

    def _generate_random_obstacles(self, seed: int) -> list[RectObstacle]:
        """Place 10-18 non-overlapping obstacles clear of start and goal."""
        rng = np.random.default_rng(seed)
        target_count = int(rng.integers(10, 19))
        placed: list[RectObstacle] = []
        clear_radius = 1.0
        sx, sy, _ = self.start_pose
        gx, gy = self.goal_xy

        attempts = 0
        while len(placed) < target_count and attempts < 600:
            attempts += 1
            w = float(rng.choice([0.4, 0.6, 0.8]))
            h = float(rng.choice([0.4, 0.6, 0.8]))
            x = float(rng.uniform(0.6, self.width_m - 0.6 - w))
            y = float(rng.uniform(0.6, self.height_m - 0.6 - h))
            rect = RectObstacle(x, y, w, h)

            if self._dist_to_rect(sx, sy, rect) < clear_radius:
                continue
            if self._dist_to_rect(gx, gy, rect) < clear_radius:
                continue
            if any(
                self._rects_overlap(rect, wall, pad=0.45)
                for wall in self.static_walls
            ):
                continue
            if any(
                self._rects_overlap(rect, existing, pad=0.35)
                for existing in placed
            ):
                continue
            placed.append(rect)

        return placed

    def get_wall_grid(self) -> np.ndarray:
        """Return a copy of the static-wall prior (1 walls, -1 elsewhere).

        Random obstacles are never included, so this is safe to hand to the
        robot's mapper as an initial belief.
        """
        return self.wall_grid.copy()

    def check_collision(
        self, x: float, y: float, robot_radius: float = config.ROBOT_RADIUS
    ) -> bool:
        """Return True if a circular footprint overlaps walls or obstacles."""
        if (
            x - robot_radius < self.origin_x
            or x + robot_radius > self.origin_x + self.width_m
            or y - robot_radius < self.origin_y
            or y + robot_radius > self.origin_y + self.height_m
        ):
            return True
        for rect in self.static_walls:
            if self._circle_rect_overlap(x, y, robot_radius, rect):
                return True
        for rect in self.obstacles:
            if self._circle_rect_overlap(x, y, robot_radius, rect):
                return True
        return False

    @staticmethod
    def _point_in_rect(px: float, py: float, rect: RectObstacle) -> bool:
        return (
            rect.x <= px <= rect.x + rect.w
            and rect.y <= py <= rect.y + rect.h
        )

    @staticmethod
    def _dist_to_rect(px: float, py: float, rect: RectObstacle) -> float:
        dx = max(rect.x - px, 0.0, px - (rect.x + rect.w))
        dy = max(rect.y - py, 0.0, py - (rect.y + rect.h))
        return float(np.hypot(dx, dy))

    @staticmethod
    def _rects_overlap(
        a: RectObstacle, b: RectObstacle, pad: float = 0.0
    ) -> bool:
        return not (
            a.x + a.w + pad <= b.x
            or b.x + b.w + pad <= a.x
            or a.y + a.h + pad <= b.y
            or b.y + b.h + pad <= a.y
        )

    @staticmethod
    def _circle_rect_overlap(
        cx: float, cy: float, radius: float, rect: RectObstacle
    ) -> bool:
        closest_x = min(max(cx, rect.x), rect.x + rect.w)
        closest_y = min(max(cy, rect.y), rect.y + rect.h)
        return (cx - closest_x) ** 2 + (cy - closest_y) ** 2 < radius**2

    def cast_rays(
        self,
        true_x: float,
        true_y: float,
        true_theta: float,
    ) -> tuple[np.ndarray, list[tuple[float, float]]]:
        """Cast 2D rangefinder rays from the true pose against geometry.

        Args:
            true_x: Robot x-coordinate in world frame [m].
            true_y: Robot y-coordinate in world frame [m].
            true_theta: Robot heading angle [rad].

        Returns:
            Tuple ``(ranges, hit_points)`` where ``ranges`` has shape
            ``(SENSOR_RAYS,)`` in metres and ``hit_points`` stores ``(x, y)``
            endpoint coordinates strictly for visualization.
        """
        angles = true_theta + np.linspace(
            -0.5 * config.SENSOR_FOV,
            0.5 * config.SENSOR_FOV,
            config.SENSOR_RAYS,
            endpoint=False,
        )
        ranges = np.full(
            config.SENSOR_RAYS, config.SENSOR_MAX_RANGE, dtype=np.float64
        )
        hit_points: list[tuple[float, float]] = []

        for i, angle in enumerate(angles):
            cos_a = math.cos(float(angle))
            sin_a = math.sin(float(angle))
            dist = config.SENSOR_MARCH_STEP
            hit_x = true_x + config.SENSOR_MAX_RANGE * cos_a
            hit_y = true_y + config.SENSOR_MAX_RANGE * sin_a

            while dist <= config.SENSOR_MAX_RANGE:
                px = true_x + dist * cos_a
                py = true_y + dist * sin_a
                if not (
                    self.origin_x <= px <= self.origin_x + self.width_m
                    and self.origin_y <= py <= self.origin_y + self.height_m
                ):
                    hit_x, hit_y = px, py
                    ranges[i] = dist
                    break
                if self._point_in_any_obstacle(px, py):
                    hit_x, hit_y = px, py
                    ranges[i] = dist
                    break
                dist += config.SENSOR_MARCH_STEP
            hit_points.append((hit_x, hit_y))

        return ranges, hit_points

    def _point_in_any_obstacle(self, x: float, y: float) -> bool:
        """Return True if world point (x, y) lies inside any wall/obstacle."""
        for rect in (*self.static_walls, *self.obstacles):
            if (
                rect.x <= x <= rect.x + rect.w
                and rect.y <= y <= rect.y + rect.h
            ):
                return True
        return False
