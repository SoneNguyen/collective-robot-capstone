from __future__ import annotations

import argparse
import math

import pygame

import config
from renderer import Renderer
from world import World


def step_forward_kinematics(
    x: float,
    y: float,
    theta: float,
    v_x: float,
    omega: float,
    dt: float,
) -> tuple[float, float, float]:
    """Integrate unicycle/differential-drive kinematics over one timestep."""
    x_new = x + v_x * math.cos(theta) * dt
    y_new = y + v_x * math.sin(theta) * dt
    theta_new = (theta + omega * dt + math.pi) % (2.0 * math.pi) - math.pi
    return x_new, y_new, theta_new


def _append_trail_if_moved(
    trail: list[tuple[float, float]], x: float, y: float, min_dist_m: float = 0.05
) -> None:
    """Append (x, y) to a trail only when displaced enough to keep memory bounded."""
    if not trail:
        trail.append((x, y))
        return
    last_x, last_y = trail[-1]
    if math.hypot(x - last_x, y - last_y) >= min_dist_m:
        trail.append((x, y))


def main() -> None:
    """Run the Day 2 interactive simulation with ray-casting and pose overlays."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    args = parser.parse_args()

    world = World(seed=args.seed)
    renderer = Renderer()
    clock = pygame.time.Clock()

    x, y, theta = world.start_pose
    # Placeholder estimated pose until Sơn's EKF/odometry module is wired in.
    est_x, est_y, est_theta = x, y, theta

    true_trail: list[tuple[float, float]] = [(x, y)]
    est_trail: list[tuple[float, float]] = [(est_x, est_y)]
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        keys = pygame.key.get_pressed()
        v_x = 0.0
        omega = 0.0
        if keys[pygame.K_UP]:
            v_x = min(0.8, config.VELOCITY_MAX)
        if keys[pygame.K_DOWN]:
            v_x = -min(0.5, config.VELOCITY_MAX)
        if keys[pygame.K_LEFT]:
            omega = min(1.6, config.OMEGA_MAX)
        if keys[pygame.K_RIGHT]:
            omega = -min(1.6, config.OMEGA_MAX)

        nx, ny, ntheta = step_forward_kinematics(x, y, theta, v_x, omega, config.DT)
        if not world.check_collision(nx, ny, config.ROBOT_RADIUS):
            x, y, theta = nx, ny, ntheta
            # Keep est_pose aligned for now; replace with EKF update once integrated.
            est_x, est_y, est_theta = x, y, theta

        _append_trail_if_moved(true_trail, x, y)
        _append_trail_if_moved(est_trail, est_x, est_y)

        _, ray_hits = world.cast_rays(x, y, theta)

        renderer.draw(
            world=world,
            pose=(x, y, theta),
            robot_radius=config.ROBOT_RADIUS,
            est_pose=(est_x, est_y, est_theta),
            true_trail=true_trail,
            est_trail=est_trail,
            ray_hits=ray_hits,
        )
        clock.tick(config.SIM_HZ)

    renderer.close()


if __name__ == "__main__":
    main()
