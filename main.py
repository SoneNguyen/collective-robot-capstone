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
    x_new = x + v_x * math.cos(theta) * dt
    y_new = y + v_x * math.sin(theta) * dt
    theta_new = (theta + omega * dt + math.pi) % (2.0 * math.pi) - math.pi
    return x_new, y_new, theta_new


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    args = parser.parse_args()

    world = World(seed=args.seed)
    renderer = Renderer()
    clock = pygame.time.Clock()

    x, y, theta = world.start_pose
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

        renderer.draw(world, (x, y, theta), robot_radius=config.ROBOT_RADIUS)
        clock.tick(config.SIM_HZ)

    renderer.close()


if __name__ == "__main__":
    main()
