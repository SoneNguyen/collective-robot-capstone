"""Tests for differential-drive motion, odometry, and encoder noise."""

import math
import unittest

import numpy as np

from src.robot import Robot


class RobotTests(unittest.TestCase):
    """Check collision response, deterministic noise, and pose estimates."""

    def test_step_updates_poses_without_encoder_error(self) -> None:
        """Keep true and estimated poses equal when encoder noise is zero."""
        robot = Robot(encoder_noise_sigma_rel=0.0, seed=1)

        moved = robot.step(2.0, 2.0, 0.5)

        self.assertTrue(moved)
        self.assertAlmostEqual(robot.true_pose[0], 1.05)
        self.assertAlmostEqual(robot.est_pose[0], 1.05)
        self.assertEqual(len(robot.true_trail), 2)
        self.assertEqual(len(robot.est_trail), 2)

    def test_collision_blocks_true_pose_but_updates_odometry(self) -> None:
        """Keep true pose fixed on contact while odometry continues."""
        robot = Robot(encoder_noise_sigma_rel=0.0, seed=1)
        initial_true_pose = robot.true_pose

        moved = robot.step(2.0, 2.0, 0.5, is_collision_free=lambda _: False)

        self.assertFalse(moved)
        self.assertEqual(robot.true_pose, initial_true_pose)
        self.assertGreater(robot.est_pose[0], initial_true_pose[0])
        self.assertEqual(robot.true_trail[-1], initial_true_pose[:2])

    def test_same_seed_reproduces_encoder_noise(self) -> None:
        """Produce identical noisy wheel rates from identical random seeds."""
        first = Robot(seed=9)
        second = Robot(seed=9)

        first_rates = first.error_wheel_rates(np.array([4.0, -3.0]))
        second_rates = second.error_wheel_rates(np.array([4.0, -3.0]))

        self.assertEqual(first_rates.tolist(), second_rates.tolist())

    def test_stationary_wheels_report_zero_despite_bias(self) -> None:
        """Report zero for stopped wheels despite configured encoder bias."""
        robot = Robot(
            encoder_noise_sigma_rel=0.05,
            encoder_bias_left=0.5,
            encoder_bias_right=-0.5,
            seed=3,
        )

        stopped = robot.error_wheel_rates(np.array([0.0, 0.0]))
        moving = robot.error_wheel_rates(np.array([4.0, 4.0]))

        self.assertEqual(stopped.tolist(), [0.0, 0.0])
        self.assertNotEqual(moving.tolist(), [4.0, 4.0])

    def test_halted_robot_estimate_does_not_creep_with_bias(self) -> None:
        """Prevent estimate drift while both commanded wheel rates are zero."""
        robot = Robot(encoder_bias_left=0.5, encoder_bias_right=0.5, seed=3)
        start = robot.est_pose

        for _ in range(100):
            robot.step(0.0, 0.0, 0.05)

        self.assertEqual(robot.est_pose, start)

    def test_pose_error_wraps_heading_difference(self) -> None:
        """Measure heading error across the angle boundary by the short arc."""
        robot = Robot(start_position=(0.0, 0.0, -math.pi + 0.1))
        robot.est_pose = (0.0, 0.0, math.pi - 0.1)

        position_error, heading_error = robot.pose_error()

        self.assertEqual(position_error, 0.0)
        self.assertAlmostEqual(heading_error, 0.2)


if __name__ == "__main__":
    unittest.main()
