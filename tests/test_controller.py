"""Tests for waypoint tracking and wheel-rate controller decisions."""

import unittest

from src.controller import Controller


class ControllerTests(unittest.TestCase):
    """Exercise empty, intermediate, and final waypoint control decisions."""

    def test_empty_path_stops_and_does_not_reach_a_goal(self) -> None:
        """An empty path should command zero wheel rates and no goal status."""
        controller = Controller()

        self.assertEqual(
            controller.compute_control((0.0, 0.0, 0.0)), (0.0, 0.0)
        )
        self.assertFalse(controller.is_goal_reached((0.0, 0.0, 0.0)))

    def test_turns_in_place_for_large_heading_error(self) -> None:
        """A large heading error should produce opposite wheel rates."""
        controller = Controller()
        controller.set_path([(0.0, 1.0)])

        left, right = controller.compute_control((0.0, 0.0, 0.0))

        self.assertLess(left, 0.0)
        self.assertGreater(right, 0.0)

    def test_advances_waypoint_and_stops_at_goal(self) -> None:
        """Advance the waypoint index, then command zero rates at the goal."""
        controller = Controller()
        controller.set_path([(0.1, 0.0), (2.0, 0.0)])

        left, right = controller.compute_control((0.0, 0.0, 0.0))
        self.assertEqual(controller.waypoint_idx, 1)
        self.assertGreater(left, 0.0)
        self.assertEqual(left, right)

        self.assertTrue(controller.is_goal_reached((2.0, 0.0, 0.0)))
        self.assertEqual(
            controller.compute_control((2.0, 0.0, 0.0)), (0.0, 0.0)
        )

    def test_replacing_path_resets_waypoint_tracking(self) -> None:
        """Start at waypoint zero after replacing the active path."""
        controller = Controller()
        controller.set_path([(0.0, 0.0), (1.0, 0.0)])
        controller.waypoint_idx = 1

        controller.set_path([(3.0, 0.0)])

        self.assertEqual(controller.waypoint_idx, 0)
        self.assertEqual(controller.path, [(3.0, 0.0)])


if __name__ == "__main__":
    unittest.main()
