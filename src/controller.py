"""
Waypoint-following control for a differential-drive robot.

Computes motion commands from the estimated pose and active path, then uses
inverse kinematics to return left and right wheel angular velocities.
"""

from __future__ import annotations

import math

# GOAL_TOLERANCE stops at the final waypoint, while WAYPOINT_TOLERANCE advances
# intermediate points. KP_LINEAR and KP_ANGULAR scale distance and heading
# errors, VELOCITY_MAX caps forward speed, and TURN_IN_PLACE_THRESHOLD selects
# rotation-only motion.
from src.config import (
    GOAL_TOLERANCE,
    KP_ANGULAR,
    KP_LINEAR,
    TURN_IN_PLACE_THRESHOLD,
    VELOCITY_MAX,
    WAYPOINT_TOLERANCE,
)
from src.kinematics import inverse_kinematics, wrap_angle


class Controller:
    """Compute wheel-rate commands that follow a sequence of waypoints."""

    def __init__(self) -> None:
        """Initialize controller settings and an empty waypoint path."""
        self.goal_tolerance = GOAL_TOLERANCE
        self.kp_angular = KP_ANGULAR
        self.kp_linear = KP_LINEAR
        self.v_max = VELOCITY_MAX
        self.turn_in_place_threshold = TURN_IN_PLACE_THRESHOLD
        self.waypoint_tolerance = WAYPOINT_TOLERANCE

        self.path: list[tuple[float, float]] = []
        self.waypoint_idx: int = 0

    def set_path(self, path: list[tuple[float, float]]) -> None:
        """Replace the active waypoint sequence and reset tracking."""
        self.path = list(path)
        self.waypoint_idx = 0

    def is_goal_reached(self, est_pose: tuple[float, float, float]) -> bool:
        """Return True when the estimated pose is within goal tolerance."""
        if not self.path:
            return False
        x_hat, y_hat, _ = est_pose
        goal_x, goal_y = self.path[-1]
        return (
            math.hypot(goal_x - x_hat, goal_y - y_hat) <= self.goal_tolerance
        )

    def compute_control(
        self,
        est_pose: tuple[float, float, float],
    ) -> tuple[float, float]:
        """Return left and right wheel rates for the current waypoint.

        Stop when there is no path or the robot is within the goal tolerance.
        Intermediate waypoints are advanced once they are within their
        waypoint tolerance.

        Args:
            est_pose: Estimated robot pose as ``(x, y, heading)`` in SI units.

        Returns:
            Left and right wheel angular velocities in radians per second.
        """
        if not self.path:
            self.waypoint_idx = 0
            return 0.0, 0.0

        self.waypoint_idx = min(max(self.waypoint_idx, 0), len(self.path) - 1)
        x_hat, y_hat, theta_hat = est_pose
        goal_x, goal_y = self.path[-1]
        if math.hypot(goal_x - x_hat, goal_y - y_hat) <= self.goal_tolerance:
            return 0.0, 0.0

        while self.waypoint_idx < len(self.path) - 1:
            x_w, y_w = self.path[self.waypoint_idx]
            if math.hypot(x_w - x_hat, y_w - y_hat) > self.waypoint_tolerance:
                break
            self.waypoint_idx += 1

        x_w, y_w = self.path[self.waypoint_idx]
        dx = x_w - x_hat
        dy = y_w - y_hat
        distance = math.hypot(dx, dy)
        alpha = wrap_angle(math.atan2(dy, dx) - theta_hat)

        omega = self.kp_angular * alpha
        if abs(alpha) > self.turn_in_place_threshold:
            v_x = 0.0
        else:
            v_x = min(self.v_max, self.kp_linear * distance) * math.cos(alpha)

        return inverse_kinematics(v_x, omega)
