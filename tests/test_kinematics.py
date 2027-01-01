"""Tests for differential-drive pose integration and inverse motion mapping."""

import math
import unittest

import src.config as config
from src.kinematics import forward_kinematics, inverse_kinematics, wrap_angle


class KinematicsTests(unittest.TestCase):
    """Check angle wrapping, pose updates, and wheel-rate limits."""

    def test_wrap_angle_normalizes_boundaries_and_multiple_turns(self) -> None:
        """Normalize pi and full-turn offsets into the principal interval."""
        self.assertEqual(wrap_angle(math.pi), -math.pi)
        self.assertAlmostEqual(wrap_angle(5 * math.pi / 2), math.pi / 2)

    def test_forward_kinematics_moves_straight_when_wheels_match(self) -> None:
        """Equal wheel rates should change x while preserving y and heading."""
        pose = forward_kinematics(2.0, 2.0, 0.5, (1.0, 2.0, 0.0))

        self.assertAlmostEqual(pose[0], 1.05)
        self.assertAlmostEqual(pose[1], 2.0)
        self.assertAlmostEqual(pose[2], 0.0)

    def test_inverse_and_forward_kinematics_round_trip(self) -> None:
        """Recover a commanded linear and angular velocity after one step."""
        left, right = inverse_kinematics(0.2, 0.4)
        pose = forward_kinematics(left, right, 1.0, (0.0, 0.0, 0.0))

        self.assertAlmostEqual(pose[0], 0.2)
        self.assertAlmostEqual(pose[1], 0.0)
        self.assertAlmostEqual(pose[2], 0.4)

    def test_inverse_kinematics_scales_wheels_together_at_limit(self) -> None:
        """Scale wheel rates together when either rate exceeds its limit."""
        left, right = inverse_kinematics(10.0, 0.0)

        self.assertAlmostEqual(left, config.PHI_DOT_MAX)
        self.assertAlmostEqual(right, config.PHI_DOT_MAX)


if __name__ == "__main__":
    unittest.main()
