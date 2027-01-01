"""Stateless differential-drive kinematic equations in SI units.

Provides angle normalization, forward kinematics (wheel rates to local body
velocities and global pose updates in inertial frame I), and inverse
kinematics (desired linear and angular velocities to proportionally scaled
wheel angular rates). Pure motion math with no robot state or world imports.
"""

from __future__ import annotations

import math

# WHEEL_RADIUS converts between wheel rates and linear speed; WHEELBASE maps
# angular speed to differential wheel rates; PHI_DOT_MAX caps wheel speeds.
from src.config import (
    PHI_DOT_MAX,
    WHEEL_RADIUS,
    WHEELBASE,
)


def wrap_angle(theta: float) -> float:
    """Wrap an angle in radians into ``[-pi, pi)``.

    Args:
        theta: Angle in radians.

    Returns:
        Equivalent angle normalized to ``[-pi, pi)``.

    """
    return (theta + math.pi) % (2 * math.pi) - math.pi


def forward_kinematics(
    phi_dot_l: float,
    phi_dot_r: float,
    dt: float,
    pose: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Integrate one Euler step of differential-drive motion in frame I.

    Args:
        phi_dot_l: Left wheel angular velocity [rad/s].
        phi_dot_r: Right wheel angular velocity [rad/s].
        dt: Simulation timestep [s].
        pose: Current pose ``(x, y, theta)`` in metres and radians.

    Returns:
        Updated pose ``(x_new, y_new, theta_new)`` with wrapped heading.

    """
    x, y, theta = pose
    v = ((phi_dot_r + phi_dot_l) / 2.0) * WHEEL_RADIUS
    omega = ((phi_dot_r - phi_dot_l) / WHEELBASE) * WHEEL_RADIUS

    x_new = x + v * math.cos(theta) * dt
    y_new = y + v * math.sin(theta) * dt
    theta_new = wrap_angle(theta + omega * dt)

    return x_new, y_new, theta_new


def inverse_kinematics(v: float, omega: float) -> tuple[float, float]:
    """Map desired body velocities to clamped wheel angular rates.

    Args:
        v: Desired linear velocity [m/s].
        omega: Desired angular velocity [rad/s].

    Returns:
        ``(phi_dot_l, phi_dot_r)`` in rad/s, scaled proportionally when
        saturated so the turning radius (ICR distance) is preserved.

    """
    phi_dot_l = (v - (omega * WHEELBASE / 2.0)) / WHEEL_RADIUS
    phi_dot_r = (v + (omega * WHEELBASE / 2.0)) / WHEEL_RADIUS

    # Scale both wheels together instead of independent clamping so saturation
    # does not distort the wheel-speed ratio or instantaneous turning radius.
    max_phi_dot = max(abs(phi_dot_l), abs(phi_dot_r))
    if max_phi_dot > PHI_DOT_MAX:
        scale = PHI_DOT_MAX / max_phi_dot
        phi_dot_l *= scale
        phi_dot_r *= scale

    return phi_dot_l, phi_dot_r
