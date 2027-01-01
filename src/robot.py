"""Stateful differential-drive robot simulation.

Tracks ground-truth and estimated poses, simulates biased and noisy
wheel-encoder measurements, and advances motion through kinematics. Optional
collision checks gate true-pose updates while encoder-based dead reckoning
continues (wheel slip). Positions are in metres, angles in radians, and wheel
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
    """Differential-drive robot maintaining true pose and odometry belief."""

    def __init__(
        self,
        start_position: tuple[float, float, float] = START_POSITION,
        encoder_noise_sigma_rel: float = ENC_NOISE_SIGMA_REL,
        encoder_bias_right: float = ENC_BIAS_RIGHT,
        encoder_bias_left: float = ENC_BIAS_LEFT,
        seed: int = DEFAULT_SEED,
    ) -> None:
        """Initialize poses, trails, encoder error model, and dedicated RNG.

        Args:
            start_position: Initial ``(x, y, theta)`` in metres and radians.
            encoder_noise_sigma_rel: Relative std dev of Gaussian noise.
            encoder_bias_right: Right-wheel encoder bias [rad/s].
            encoder_bias_left: Left-wheel encoder bias [rad/s].
            seed: Base seed; offset by +1000 so noise stays independent of
                the world obstacle layout RNG.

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
        """Advance true and estimated poses by one timestep.

        If ``is_collision_free`` rejects the candidate true position, the
        true pose remains fixed while encoders still integrate commanded
        wheel rates (modeling wheel slip on contact).

        Args:
            phi_dot_l: Commanded left wheel rate [rad/s].
            phi_dot_r: Commanded right wheel rate [rad/s].
            dt: Timestep duration [s].
            is_collision_free: Optional predicate checking ``(x, y)`` safety.

        Returns:
            True if the true pose moved, False if blocked by a collision.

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
        """Return position and heading error between true and estimated poses.

        Returns:
            ``(pos_error_m, heading_error_rad)`` where position error is
            Euclidean distance and heading error is wrapped absolute angle.

        """
        true_x, true_y, true_theta = self.true_pose
        est_x, est_y, est_theta = self.est_pose
        return (
            math.hypot(true_x - est_x, true_y - est_y),
            abs(wrap_angle(true_theta - est_theta)),
        )

    def error_wheel_rates(self, phi_dot_true: np.ndarray) -> np.ndarray:
        """Apply encoder bias and speed-proportional Gaussian noise.

        A wheel commanded to 0 rad/s produces no encoder ticks, so neither
        bias nor noise is applied to it; this keeps the estimated pose from
        creeping while the robot is halted (e.g., at GOAL or NO PATH).

        Args:
            phi_dot_true: True wheel speeds ``[phi_dot_left, phi_dot_right]``.

        Returns:
            Noisy and biased wheel speeds as a float64 NumPy array.

        """
        phi_dot_true = np.asarray(phi_dot_true, dtype=np.float64)
        scale = self.encoder_noise_sigma_rel * np.abs(phi_dot_true)
        eps = self.encoder_bias + self.encoder_rng.normal(0.0, scale=scale)
        eps = np.where(phi_dot_true == 0.0, 0.0, eps)
        return phi_dot_true + eps

    def update_odometry(
        self,
        phi_dot_l: float,
        phi_dot_r: float,
        dt: float,
    ) -> None:
        """Advance estimated pose using measured encoder wheel rates.

        Args:
            phi_dot_l: Measured left wheel angular velocity [rad/s].
            phi_dot_r: Measured right wheel angular velocity [rad/s].
            dt: Timestep duration [s].

        """
        self.est_pose = forward_kinematics(
            phi_dot_l, phi_dot_r, dt, self.est_pose
        )
        self.est_trail.append(self.est_pose[0:2])
