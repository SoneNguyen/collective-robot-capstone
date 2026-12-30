"""
Stateful differential-drive robot simulation.

The :class:`Robot` model tracks true and estimated poses, simulates biased
and noisy wheel-encoder measurements, and updates motion through kinematics.
Optional collision checks gate true-pose updates while encoder-based pose
estimation continues. Positions are in metres, angles in radians, and wheel
speeds in radians per second.
"""

from __future__ import annotations

import math

from collections.abc import Callable

import numpy as np

# START_POSITION initializes both poses; DEFAULT_SEED makes encoder noise
# reproducible. ENC_NOISE_SIGMA_REL scales noise with wheel speed, while
# ENC_BIAS_LEFT and ENC_BIAS_RIGHT offset their respective measurements.
from src.config import (
    DEFAULT_SEED,
    ENC_BIAS_LEFT,
    ENC_BIAS_RIGHT,
    ENC_NOISE_SIGMA_REL,
    START_POSITION,
)
from src.kinematics import forward_kinematics, wrap_angle


class Robot:
    def __init__(
        self,
        start_position: tuple[float, float, float] = START_POSITION,
        encoder_noise_sigma_rel: float = ENC_NOISE_SIGMA_REL,
        encoder_bias_right: float = ENC_BIAS_RIGHT,
        encoder_bias_left: float = ENC_BIAS_LEFT,
        seed: int = DEFAULT_SEED,
    ) -> None:
        """
        Initialize the Robot with its starting position, encoder noise characteristics, and random seed for reproducibility.

        Args:
            start_position (tuple[float, float, float]): Initial pose as (x, y, theta) where x and y are in meters and theta is in radians.
            encoder_noise_sigma_rel (float): Relative standard deviation of encoder noise.
            encoder_bias_right (float): Constant bias for the right wheel encoder in radians per second.
            encoder_bias_left (float): Constant bias for the left wheel encoder in radians per second.
            seed (int): Seed for the random number generator to ensure reproducibility of noise.
        """
        self.true_pose = start_position
        self.est_pose = start_position
        self.true_trail = [start_position[0:2]]
        self.est_trail = [start_position[0:2]]
        self.encoder_noise_sigma_rel = encoder_noise_sigma_rel
        self.encoder_bias = np.array(
            [encoder_bias_left, encoder_bias_right], dtype=np.float64
        )
        self.encoder_rng = np.random.default_rng(seed + 1000)

    def step(
        self,
        phi_dot_l: float,
        phi_dot_r: float,
        dt: float,
        is_collision_free: Callable[[tuple[float, float]], bool] | None = None,
    ) -> bool:
        """
        Update the robot's true and estimated poses based on wheel velocities and time step.

        Args:
            phi_dot_l (float): Left wheel angular velocity in radians per second.
            phi_dot_r (float): Right wheel angular velocity in radians per second.
            dt (float): Time step in seconds.
            is_collision_free (Callable[[tuple[float, float]], bool] | None): Optional function to check for collisions at a given position.

        Returns:
            bool: True if the step was successful (no collision), False if a collision occurred.
        """
        candidate = forward_kinematics(
            phi_dot_l, phi_dot_r, dt, self.true_pose
        )
        moved = is_collision_free is None or is_collision_free(candidate[:2])

        if moved:
            self.true_pose = candidate
        self.true_trail.append(self.true_pose[0:2])

        phi_dot_true = np.array([phi_dot_l, phi_dot_r], dtype=np.float64)
        measured_l, measured_r = self.error_wheel_rates(phi_dot_true)
        self.update_odometry(float(measured_l), float(measured_r), dt)
        return moved

    def pose_error(self) -> tuple[float, float]:
        """
        Return the position and heading error between true and estimated poses.

        Args:
            None

        Returns:
            tuple[float, float]: Position error (Euclidean distance) and heading error (absolute angle difference in radians).
        """
        true_x, true_y, true_theta = self.true_pose
        est_x, est_y, est_theta = self.est_pose
        return (
            math.hypot(true_x - est_x, true_y - est_y),
            abs(wrap_angle(true_theta - est_theta)),
        )

    def error_wheel_rates(
        self,
        phi_dot_true: np.ndarray,
    ) -> np.ndarray:
        """
        Simulate the error in wheel rates due to encoder noise and bias.

        Args:
            phi_dot_true (np.ndarray): True wheel angular velocities as a 1D array [phi_dot_left, phi_dot_right].

        Returns:
            np.ndarray: Noisy and biased wheel angular velocities as a 1D array [measured_phi_dot_left, measured_phi_dot_right].
        """
        phi_dot_true = np.asarray(phi_dot_true, dtype=np.float64)
        scale = self.encoder_noise_sigma_rel * np.abs(phi_dot_true)
        eps = self.encoder_bias + self.encoder_rng.normal(0.0, scale=scale)
        return phi_dot_true + eps

    def update_odometry(
        self,
        phi_dot_l: float,
        phi_dot_r: float,
        dt: float,
    ) -> None:
        """
        Update the estimated pose by replacing the pose tuple with the updated one.

        Args:
            phi_dot_l (float): Left wheel angular velocity in radians per second.
            phi_dot_r (float): Right wheel angular velocity in radians per second.
            dt (float): Time step in seconds.
        """
        self.est_pose = forward_kinematics(
            phi_dot_l, phi_dot_r, dt, self.est_pose
        )
        self.est_trail.append(self.est_pose[0:2])
