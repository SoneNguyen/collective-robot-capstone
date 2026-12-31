from __future__ import annotations

import argparse
import math

import numpy as np
import pygame

from src import config
from src.controller import Controller
from src.mapper import OccupancyMapper
from src.planner import plan_path
from src.renderer import Renderer
from src.robot import Robot
from src.world import World

MAX_STUCK_TICKS = 15
MAX_DRIFT_FOR_GOAL_M = 1.5


def path_intersects_c_obs(
    path: list[tuple[float, float]],
    waypoint_idx: int,
    inflated_grid: np.ndarray,
    r_cell: float,
) -> bool:
    """Return True if any remaining pose is out of bounds or in C_obs."""
    if not path:
        return False
    rows, cols = inflated_grid.shape
    start_idx = min(max(waypoint_idx, 0), len(path) - 1)
    for wx, wy in path[start_idx:]:
        col = math.floor((wx - config.ORIGIN_X) / r_cell)
        row = math.floor((wy - config.ORIGIN_Y) / r_cell)
        if not (0 <= row < rows and 0 <= col < cols):
            return True
        if inflated_grid[row, col] == config.CELL_OCCUPIED:
            return True
    return False


def main() -> None:
    """Run the Day 4 navigation loop with immediate C_obs A* replanning."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    args = parser.parse_args()

    world = World(seed=args.seed)
    robot = Robot(start_position=world.start_pose, seed=args.seed)
    mapper = OccupancyMapper()
    controller = Controller()
    renderer = Renderer()
    clock = pygame.time.Clock()

    def is_collision_free(pos: tuple[float, float]) -> bool:
        return not world.check_collision(pos[0], pos[1], config.ROBOT_RADIUS)

    ranges, ray_hits = world.cast_rays(*robot.true_pose)
    mapper.update(robot.est_pose, ranges, ray_hits)
    raw_grid = mapper.get_grid()
    inflated_grid = mapper.inflate()

    path = plan_path(
        inflated_grid,
        robot.est_pose[:2],
        world.goal_xy,
        world.r_cell,
    )
    if path is not None:
        controller.set_path(path)

    stuck_ticks = 0
    status_note = "NAV"
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                mapper.reset()
                controller.set_path([])
                stuck_ticks = 0
                status_note = "RESET"

        pos_error_m, _ = robot.pose_error()
        goal_reached = (
            controller.is_goal_reached(robot.est_pose)
            and pos_error_m <= MAX_DRIFT_FOR_GOAL_M
        )

        if goal_reached:
            phi_dot_l, phi_dot_r = 0.0, 0.0
            status_note = "GOAL"
        elif stuck_ticks >= MAX_STUCK_TICKS:
            phi_dot_l, phi_dot_r = 0.0, 0.0
            status_note = "STUCK/DRIFT"
        elif not controller.path:
            phi_dot_l, phi_dot_r = 0.0, 0.0
            status_note = "NO PATH"
        else:
            phi_dot_l, phi_dot_r = controller.compute_control(robot.est_pose)
            status_note = "NAV"

        moved = robot.step(phi_dot_l, phi_dot_r, config.DT, is_collision_free)
        if not moved and not goal_reached:
            stuck_ticks += 1
        else:
            stuck_ticks = max(0, stuck_ticks - 1)

        ranges, ray_hits = world.cast_rays(*robot.true_pose)
        mapper.update(robot.est_pose, ranges, ray_hits)
        raw_grid = mapper.get_grid()
        inflated_grid = mapper.inflate()

        if not goal_reached:
            # Check every tick if any remaining pose in P now lies in C_obs.
            path_blocked = path_intersects_c_obs(
                controller.path,
                controller.waypoint_idx,
                inflated_grid,
                world.r_cell,
            )
            need_force_replan = not moved and stuck_ticks in (
                5,
                MAX_STUCK_TICKS,
            )
            if path_blocked or not controller.path or need_force_replan:
                new_path = plan_path(
                    inflated_grid,
                    robot.est_pose[:2],
                    world.goal_xy,
                    world.r_cell,
                )
                if new_path is not None:
                    controller.set_path(new_path)
                    if path_blocked:
                        status_note = "REPLAN"
                elif path_blocked:
                    controller.set_path([])
                    status_note = "NO PATH"

        renderer.draw(
            world=world,
            pose=robot.true_pose,
            robot_radius=config.ROBOT_RADIUS,
            est_pose=robot.est_pose,
            true_trail=robot.true_trail,
            est_trail=robot.est_trail,
            ray_hits=ray_hits,
            map_grid=raw_grid,
            inflated_grid=inflated_grid,
            path=controller.path,
            status_note=status_note,
        )
        clock.tick(config.SIM_HZ)

    renderer.close()


if __name__ == "__main__":
    main()
