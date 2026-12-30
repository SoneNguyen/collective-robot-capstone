from __future__ import annotations

import argparse

import pygame

import src.config as config
from src.kinematics import inverse_kinematics
from src.renderer import Renderer
from src.robot import Robot
from src.world import World


def main() -> None:
    """Run the Day 2 interactive simulation using Robot and kinematics."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    args = parser.parse_args()

    world = World(seed=args.seed)
    robot = Robot(start_position=world.start_pose, seed=args.seed)
    renderer = Renderer()
    clock = pygame.time.Clock()

    def is_collision_free(pos: tuple[float, float]) -> bool:
        return not world.check_collision(pos[0], pos[1], config.ROBOT_RADIUS)

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        # Manual teleop for Day 2; Day 3 replaces this block with
        # phi_dot_l, phi_dot_r = controller.compute_control(robot.est_pose)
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

        phi_dot_l, phi_dot_r = inverse_kinematics(v_x, omega)
        robot.step(phi_dot_l, phi_dot_r, config.DT, is_collision_free)

        _, ray_hits = world.cast_rays(*robot.true_pose)

        renderer.draw(
            world=world,
            pose=robot.true_pose,
            robot_radius=config.ROBOT_RADIUS,
            est_pose=robot.est_pose,
            true_trail=robot.true_trail,
            est_trail=robot.est_trail,
            ray_hits=ray_hits,
        )
        clock.tick(config.SIM_HZ)

    renderer.close()


if __name__ == "__main__":
    main()