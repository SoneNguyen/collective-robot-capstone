"""
Fixed-timestep Sense-Plan-Act loop (20 Hz, dt = 0.05 s).

Each tick runs the four lecture stages in order:

1. Sense: cast range rays from the true pose against world.py.
2. Map: stamp the measured ranges into M^oc from the estimated pose p_hat
   and build the inflated C_obs grid.
3. Plan: if P is empty or any remaining pose in P lies in C_obs, re-run A*
   from p_hat to P_g immediately.
4. Act: follow P with the controller and advance the true and estimated
   poses.

Navigation decisions only use belief (p_hat and M^oc). Ground truth is used
for collisions, the left render panel, and the HUD position error. The one
exception is a bump (contact) sensor: a rejected true step counts as a bump,
and MAX_STUCK_TICKS bumps latch the STUCK state until R is pressed.
"""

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

STATUS_NAVIGATING = "NAVIGATING"
STATUS_REPLANNING = "REPLANNING"
STATUS_GOAL_REACHED = "GOAL REACHED"
STATUS_NO_PATH = "NO PATH"
STATUS_STUCK = "STUCK"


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
    """Run the Day 4 Sense-Plan-Act navigation loop."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    args = parser.parse_args()

    world = World(seed=args.seed)
    robot = Robot(start_position=world.start_pose, seed=args.seed)
    mapper = OccupancyMapper(initial_grid=world.get_wall_grid())
    controller = Controller()
    renderer = Renderer()
    clock = pygame.time.Clock()

    def is_collision_free(pos: tuple[float, float]) -> bool:
        return not world.check_collision(pos[0], pos[1], config.ROBOT_RADIUS)

    stuck_ticks = 0
    is_stuck = False
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                # Full restart: robot back to P_s, belief and path cleared.
                robot = Robot(start_position=world.start_pose, seed=args.seed)
                mapper.reset()
                controller.set_path([])
                stuck_ticks = 0
                is_stuck = False

        # 1. Sense: exteroceptive rays from the true pose.
        ranges, ray_hits = world.cast_rays(*robot.true_pose)

        # 2. Map: stamp ranges from p_hat only, then build C_obs.
        mapper.update(robot.est_pose, ranges)
        raw_grid = mapper.get_grid()
        inflated_grid = mapper.inflate()

        # 3. Plan: replan immediately if P is empty or now intersects C_obs.
        if controller.is_goal_reached(robot.est_pose):
            status_note = STATUS_GOAL_REACHED
        elif is_stuck:
            status_note = STATUS_STUCK
        elif not controller.path or path_intersects_c_obs(
            controller.path,
            controller.waypoint_idx,
            inflated_grid,
            world.r_cell,
        ):
            had_path = bool(controller.path)
            new_path = plan_path(
                inflated_grid,
                robot.est_pose[:2],
                world.goal_xy,
                world.r_cell,
            )
            controller.set_path(new_path or [])
            if new_path is None:
                status_note = STATUS_NO_PATH
            elif had_path:
                status_note = STATUS_REPLANNING
            else:
                status_note = STATUS_NAVIGATING
        else:
            status_note = STATUS_NAVIGATING

        # 4. Act: drive only while navigating; halted states send zeros.
        if status_note in (STATUS_NAVIGATING, STATUS_REPLANNING):
            phi_dot_l, phi_dot_r = controller.compute_control(robot.est_pose)
        else:
            phi_dot_l, phi_dot_r = 0.0, 0.0

        moved = robot.step(phi_dot_l, phi_dot_r, config.DT, is_collision_free)

        # Bump sensor: count rejected steps; latch STUCK once exceeded.
        if not moved:
            stuck_ticks += 1
        else:
            stuck_ticks = max(0, stuck_ticks - 1)
        if stuck_ticks >= MAX_STUCK_TICKS:
            is_stuck = True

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
