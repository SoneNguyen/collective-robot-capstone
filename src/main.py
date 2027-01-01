"""Fixed-timestep Sense-Plan-Act loop (20 Hz, dt = 0.05 s).

Each tick runs the four stages in order:

1. Sense: cast range rays from the true pose against ``world.py``.
2. Map: stamp the measured ranges into M^oc from the estimated pose p_hat
   and build the inflated C_obs grid.
3. Plan: if P is empty or any remaining pose in P lies in C_obs, re-run A*
   from p_hat to P_g immediately.
4. Act: follow P with the controller and advance the true and estimated
   poses.

Navigation decisions use belief only (p_hat and M^oc). Ground truth is used
for physical collisions, the left render panel, and the HUD position error.
The one exception is a bump (contact) sensor: a rejected true step counts as
a bump, and MAX_STUCK_TICKS bumps latch the STUCK state until R is pressed.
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

# Consecutive contact bumps required to latch the STUCK state (~0.75 s).
MAX_STUCK_TICKS = 15

# HUD navigation state labels displayed in the top telemetry bar.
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
    """Return True if any remaining pose is out of bounds or in C_obs.

    Only checks waypoints from ``waypoint_idx`` onward so obstacles behind
    the robot do not trigger unnecessary replans.

    Args:
        path: Active waypoint sequence ``[(x, y), ...]`` in metres.
        waypoint_idx: Index of the robot's current target waypoint.
        inflated_grid: 2D C-space grid where ``CELL_OCCUPIED`` marks C_obs.
        r_cell: Side length of one square grid cell in metres.

    Returns:
        True if any remaining waypoint maps outside the grid or into C_obs;
        False when ``path`` is empty or all remaining waypoints are clear.

    """
    if not path:
        return False
    rows, cols = inflated_grid.shape
    # Clamp index to match Controller.compute_control's active target lookup.
    start_idx = min(max(waypoint_idx, 0), len(path) - 1)
    for wx, wy in path[start_idx:]:
        col = math.floor((wx - config.ORIGIN_X) / r_cell)
        row = math.floor((wy - config.ORIGIN_Y) / r_cell)
        if not (0 <= row < rows and 0 <= col < cols):
            return True
        if inflated_grid[row, col] == config.CELL_OCCUPIED:
            return True
    return False


def make_robot(
    preset_name: str,
    start_position: tuple[float, float, float],
    seed: int,
) -> Robot:
    """Construct a Robot configured from a named encoder noise preset.

    Shared by initial startup, R-key resets, and N-key noise cycling so the
    selected preset (``OFF``, ``LOW``, or ``HIGH``) stays consistent.

    Args:
        preset_name: Key in ``config.ENC_NOISE_PRESETS``.
        start_position: Initial pose ``(x, y, theta)`` in metres and radians.
        seed: Base RNG seed passed to ``Robot`` for reproducible noise.

    Returns:
        Initialized ``Robot`` instance with the preset's noise and bias.

    """
    params = config.ENC_NOISE_PRESETS[preset_name]
    return Robot(
        start_position=start_position,
        encoder_noise_sigma_rel=params["sigma_rel"],
        encoder_bias_left=params["bias_left"],
        encoder_bias_right=params["bias_right"],
        seed=seed,
    )


def main() -> None:
    """Parse CLI flags and run the Sense-Plan-Act navigation loop."""
    parser = argparse.ArgumentParser(
        description="Autonomous differential-drive navigation simulation."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.DEFAULT_SEED,
        help="Random seed for obstacle layout and encoder noise.",
    )
    parser.add_argument(
        "--noise",
        type=str.upper,  # Accept lowercase flags like --noise low.
        choices=config.ENC_NOISE_PRESETS,
        default=config.DEFAULT_PRESET,
        help="Wheel-encoder noise/bias preset (OFF, LOW, HIGH).",
    )
    args = parser.parse_args()

    preset_names = list(config.ENC_NOISE_PRESETS.keys())
    noise_preset = args.noise

    world = World(seed=args.seed)
    robot = make_robot(noise_preset, world.start_pose, args.seed)
    # Seed the belief grid with known static walls (never random obstacles).
    mapper = OccupancyMapper(initial_grid=world.get_wall_grid())
    controller = Controller()
    renderer = Renderer()
    clock = pygame.time.Clock()

    def is_collision_free(pos: tuple[float, float]) -> bool:
        return not world.check_collision(pos[0], pos[1], config.ROBOT_RADIUS)

    def reset_simulation() -> None:
        nonlocal robot, stuck_ticks, is_stuck, elapsed_ticks
        nonlocal status_note, ray_hits, raw_grid, inflated_grid
        robot = make_robot(noise_preset, world.start_pose, args.seed)
        mapper.reset()
        controller.set_path([])
        stuck_ticks = 0
        is_stuck = False
        elapsed_ticks = 0
        status_note = STATUS_NAVIGATING
        ray_hits = []
        raw_grid = mapper.get_grid()
        inflated_grid = mapper.inflate()

    stuck_ticks = 0
    is_stuck = False
    elapsed_ticks = 0
    paused = False
    running = True
    status_note = STATUS_NAVIGATING
    ray_hits: list[tuple[float, float]] = []
    raw_grid = mapper.get_grid()
    inflated_grid = mapper.inflate()

    while running:
        step_once = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    # Full restart: reset robot to P_s, clear belief, path, latch.
                    reset_simulation()
                elif event.key == pygame.K_SPACE:
                    # Pause/resume simulation loop for live demo walkthrough.
                    paused = not paused
                elif event.key == pygame.K_PERIOD and paused:
                    # Advance exactly one Sense-Plan-Act tick while paused.
                    step_once = True
                elif event.key == pygame.K_n:
                    # Cycle encoder noise preset (OFF -> LOW -> HIGH) and restart.
                    next_idx = (preset_names.index(noise_preset) + 1) % len(
                        preset_names
                    )
                    noise_preset = preset_names[next_idx]
                    reset_simulation()

        if not paused or step_once:
            # 1. Sense: cast exteroceptive range rays from the true pose.
            ranges, ray_hits = world.cast_rays(*robot.true_pose)

            # 2. Map: stamp ranges from p_hat only, then inflate to C_obs.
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
                    # Distinguish obstacle-triggered replan from initial plan.
                    status_note = STATUS_REPLANNING
                else:
                    status_note = STATUS_NAVIGATING
            else:
                status_note = STATUS_NAVIGATING

            # 4. Act: drive only while navigating; halted states command zeros.
            if status_note in (STATUS_NAVIGATING, STATUS_REPLANNING):
                phi_dot_l, phi_dot_r = controller.compute_control(
                    robot.est_pose
                )
            else:
                phi_dot_l, phi_dot_r = 0.0, 0.0

            moved = robot.step(phi_dot_l, phi_dot_r, config.DT, is_collision_free)
            if status_note not in (STATUS_GOAL_REACHED, STATUS_NO_PATH):
                elapsed_ticks += 1

            # Bump sensor: count rejected steps and latch STUCK once exceeded.
            if not moved:
                stuck_ticks += 1
            else:
                stuck_ticks = max(0, stuck_ticks - 1)
            if stuck_ticks >= MAX_STUCK_TICKS:
                is_stuck = True

        display_status = f"{status_note} [PAUSED]" if paused else status_note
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
            status_note=display_status,
            elapsed_seconds=elapsed_ticks * config.DT,
            noise_preset=noise_preset,
        )
        clock.tick(config.SIM_HZ)

    renderer.close()


if __name__ == "__main__":
    main()
