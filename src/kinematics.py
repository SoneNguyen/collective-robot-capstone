"""
Implements stateless kinematic equations for a two-wheel differential-drive robot using SI units (metres, seconds, radians).
Provides angle normalization, forward kinematics (mapping wheel angular velocities to local velocities and global pose updates in frame I),
and inverse kinematics (mapping desired linear and angular velocities to clamped wheel angular velocities). Depends only on math and geometry/limit constants from config.py,
keeping pure motion math isolated from robot state, sensor noise, and world collisions.
"""

from __future__ import annotations
import math

# WHEEL_RADIUS converts wheel rates to linear speed and vice versa; WHEELBASE
# maps angular speed to differential wheel rates; PHI_DOT_MAX caps wheel rates.
from src.config import (
    PHI_DOT_MAX,
    WHEELBASE,
    WHEEL_RADIUS,
)


def wrap_angle(theta: float) -> float:
    """
    Use the modulo operation to wrap an angle in radians to the range [-pi, pi].

    Args:
        theta (float): Angle in radians.

    Returns:
        float: Wrapped angle in radians.
    """
    return (theta + math.pi) % (2 * math.pi) - math.pi


def forward_kinematics(
    phi_dot_l: float,
    phi_dot_r: float,
    dt: float,
    pose: tuple[float, float, float],
) -> tuple[float, float, float]:
    """
    Compute the new pose of a differential-drive robot given the left and right wheel velocities, time step, and current pose.

    Args:
        phi_dot_l (float): Left wheel angular velocity in radians per second.
        phi_dot_r (float): Right wheel angular velocity in radians per second.
        dt (float): Time step in seconds.
        pose (tuple[float, float, float]): Current pose as (x, y, theta) where x and y are in meters and theta is in radians.

    Returns:
        tuple[float, float, float]: New pose as (x_new, y_new, theta_new).
    """
    x, y, theta = pose
    # Compute linear and angular velocities
    v = ((phi_dot_r + phi_dot_l) / 2.0) * WHEEL_RADIUS  # Linear velocity
    omega = (
        (phi_dot_r - phi_dot_l) / WHEELBASE
    ) * WHEEL_RADIUS  # Angular velocity

    # Update pose
    x_new = (
        x + v * math.cos(theta) * dt
    )  # multiply by cos(theta) to get the change in x position
    y_new = (
        y + v * math.sin(theta) * dt
    )  # multiply by sin(theta) to get the change in y position
    theta_new = wrap_angle(theta + omega * dt)  # wrap the angle to [-pi, pi]

    return x_new, y_new, theta_new


def inverse_kinematics(v: float, omega: float) -> tuple[float, float]:
    """
    Compute the left and right wheel angular velocities given desired linear and angular velocities.

    Args:
        v (float): Desired linear velocity in meters per second.
        omega (float): Desired angular velocity in radians per second.

    Returns:
        tuple[float, float]: Left and right wheel angular velocities in radians per second, proportionally scaled into [-PHI_DOT_MAX, PHI_DOT_MAX].
    """
    # Compute wheel angular velocities
    phi_dot_l = (v - (omega * WHEELBASE / 2.0)) / WHEEL_RADIUS
    phi_dot_r = (v + (omega * WHEELBASE / 2.0)) / WHEEL_RADIUS

    # use proportional scaling instead of independent clamping to avoid distorting the wheel-speed ratio and turning radius when saturation hits.
    max_phi_dot = max(abs(phi_dot_l), abs(phi_dot_r))
    if max_phi_dot > PHI_DOT_MAX:
        scale = PHI_DOT_MAX / max_phi_dot
        phi_dot_l *= scale
        phi_dot_r *= scale

    return phi_dot_l, phi_dot_r
