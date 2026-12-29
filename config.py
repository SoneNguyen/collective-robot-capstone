"""Shared SI configuration for collective-robot-capstone.

All physics, sensing, mapping, and planning modules operate strictly in
metres, seconds, and radians. Pixel conversion constants at the bottom
are reserved exclusively for renderer.py.
"""

from __future__ import annotations

import math

#___________________________________________________________________________________________________________
# 1. Simulation Timing & Determinism
# The fixed simulation timestep is used to integrate the robot's motion and update the occupancy grid.

# DT is the simulation timestep in seconds, providing a fixed time interval for each simulation update.
# SIM_HZ is the simulation frequency in Hz, indicating how many simulation updates occur per second.
# DEFAULT_SEED is the default RNG seed used to keep random obstacle layouts reproducible.


DT: float = 0.05
SIM_HZ: int = round(1 / DT)  # 1 / 0.05 = 20 Hz
DEFAULT_SEED: int = 36

#___________________________________________________________________________________________________________
# 2. 2D Occupancy Grid & World Dimensions: M^oc = (w, h, r_cell, o_x, o_y, OC)
# Instantiating a grid of 60 x 40 cells,
# each representing a 0.20 m x 0.20 m area in the world (12.0 m x 8.0 m total).
# The origin of the grid (o_x, o_y) is set at (0.0, 0.0) in the global inertial frame I.

# The continuous world dimensions are calculated by multiplying the grid cell counts and cell resolution.
# The occupancy grid uses three discrete states to represent the environment:
# -1 for unknown cells, 0 for free cells, and 1 for occupied cells.


GRID_WIDTH: int = 60  # w [cells]
GRID_HEIGHT: int = 40  # h [cells]
CELL_RESOLUTION: float = 0.20  # r_cell [m/cell]

ORIGIN_X: float = 0.0  # o_x [m]
ORIGIN_Y: float = 0.0  # o_y [m]

WORLD_WIDTH: float = GRID_WIDTH * CELL_RESOLUTION  # 60 * 0.20 = 12.0 [m]
WORLD_HEIGHT: float = GRID_HEIGHT * CELL_RESOLUTION  # 40 * 0.20 = 8.0 [m]

CELL_UNKNOWN: int = -1
CELL_FREE: int = 0
CELL_OCCUPIED: int = 1

#___________________________________________________________________________________________________________
# 3. Differential-Drive Robot Geometry & Limits (R1)
# The robot is modeled as a differential-drive system with two active standard wheels
# (right wheel: phi_dot_1, left wheel: phi_dot_2) rotating around reference point P.

# The robot's geometry is defined by:
# - WHEEL_RADIUS: the radius of each active wheel in meters.
# - HALF_WHEELBASE: half the distance between the two wheels (from P to each wheel) in meters.
# - WHEELBASE: the full axle distance between the two wheels in meters.
# - ROBOT_RADIUS: the radius of the robot's circular footprint for collision checking and C-space inflation.

# The robot's motion limits are defined by:
# - PHI_DOT_MAX: the maximum wheel angular velocity magnitude in radians per second.
# - VELOCITY_MAX: the maximum linear velocity of the robot in meters per second, calculated as the product of WHEEL_RADIUS and PHI_DOT_MAX.
# - OMEGA_MAX: the maximum chassis yaw rate (angular velocity) in radians per second during pure in-place rotation (phi_dot_1 = -phi_dot_2), calculated as VELOCITY_MAX divided by HALF_WHEELBASE.


WHEEL_RADIUS: float = 0.05  # r [m]
HALF_WHEELBASE: float = 0.15  # l [m]
WHEELBASE: float = 2 * HALF_WHEELBASE  # 2l [m] = 0.30 [m]
ROBOT_RADIUS: float = 0.20  # R_robot [m]

PHI_DOT_MAX: float = 20.0  # phi_dot_max [rad/s]
VELOCITY_MAX: float = WHEEL_RADIUS * PHI_DOT_MAX  # max linear velocity = r * phi_dot_max [m/s]
OMEGA_MAX: float = VELOCITY_MAX / HALF_WHEELBASE  # max yaw rate = v_max / l [rad/s]


#___________________________________________________________________________________________________________
# 4. Mission Start Pose & Goal Position (Global Frame I)
# The robot's starting state and target delivery location are defined by two constants: START_POSE and GOAL_POSITION:
# START_POSE: defined as a 3-tuple (P_s) containing the initial x-coordinate, y-coordinate, and heading angle (theta) in radians.
# GOAL_POSITION: defined as a 2-tuple (P_g) containing the target x-coordinate and y-coordinate in meters (no final heading constraint is enforced).

# To determine how close the robot needs to be to consider it has reached a waypoint or the final goal, two tolerance values are defined.
# These tolerances allow the robot to transition cleanly between waypoints and complete the mission without requiring exact floating-point convergence:
# WAYPOINT_TOLERANCE: the Euclidean distance tolerance for advancing to the next waypoint, set to 0.15 meters.
# GOAL_TOLERANCE: the Euclidean distance tolerance for declaring the goal reached, set to 0.25 meters.


START_POSE: tuple[float, float, float] = (1.0, 1.0, 0.0)  # (x [m], y [m], theta [rad])
GOAL_POSITION: tuple[float, float] = (10.8, 6.8)  # (x [m], y [m])

WAYPOINT_TOLERANCE: float = 0.15  # [m]: distance tolerance for advancing to the next waypoint
GOAL_TOLERANCE: float = 0.25  # [m]: distance tolerance for reaching the final goal

#___________________________________________________________________________________________________________
# 5. Exteroceptive Range Sensor (R3)

# The robot is equipped with a 2D active range sensor (LiDAR-style) that provides distance measurements to obstacles in the environment. The sensor's characteristics are defined by 6 constants:
# SENSOR_MIN_RANGE: the minimum measurable range (s_min) in meters, set to 0.0 to model no near-field blind zone (positive values represent a close-range blind-zone cutoff).
# SENSOR_MAX_RANGE: the maximum measurable range (s_max) in meters, set to 3.0 so the robot discovers obstacles progressively as it moves through the 12.0 m x 8.0 m building.
# SENSOR_RAYS: the number of discrete rays across the sensor's field of view, set to 36 to balance angular coverage and computational efficiency.
# SENSOR_FOV: the total angular field of view of the sensor in radians, set to 2*pi (360 degrees) so the robot senses obstacles in all directions.
# SENSOR_ANGLE_STEP: the angular resolution between adjacent rays in radians, calculated as SENSOR_FOV divided by SENSOR_RAYS.
# SENSOR_MARCH_STEP: the linear step size in meters used when marching each ray through the continuous true world, chosen much smaller than CELL_RESOLUTION so thin corners are not skipped.


SENSOR_MIN_RANGE: float = 0.0  # s_min [m]
SENSOR_MAX_RANGE: float = 3.0  # s_max [m]
SENSOR_RAYS: int = 36
SENSOR_FOV: float = 2.0 * math.pi  # [rad]
SENSOR_ANGLE_STEP: float = SENSOR_FOV / SENSOR_RAYS  # [rad] (2*pi / 36 = 10 deg)
SENSOR_MARCH_STEP: float = 0.02  # [m]


#___________________________________________________________________________________________________________
# 6. Proprioceptive Wheel Encoder Noise Model (R2)

# The robot's wheel encoders are subject to both random and systematic errors, causing the estimated pose from odometry to drift over time. The error model is defined by three constants:
# ENC_NOISE_SIGMA_REL: the relative standard deviation for zero-mean Gaussian random error, set to 0.05 (5% of |phi_dot|), so measurement variance scales with wheel speed and vanishes when the robot is stationary.

# Two bias constants are defined to model uncalibrated systematic errors (constant offsets, e.g. from slight wheel-radius mismatch) in the encoder readings, both defaulting to 0.0 rad/s.
# Non-zero biases cause the right and left wheel encoders to consistently over- or under-report angular velocity, accelerating heading and position drift:
# ENC_BIAS_RIGHT: the systematic offset on the right wheel encoder (phi_dot_1).
# ENC_BIAS_LEFT: the systematic offset on the left wheel encoder (phi_dot_2).

ENC_NOISE_SIGMA_REL: float = 0.05  # dimensionless (fraction of |phi_dot|)
ENC_BIAS_RIGHT: float = 0.0  # [rad/s]
ENC_BIAS_LEFT: float = 0.0  # [rad/s]

#___________________________________________________________________________________________________________
# 7. C-Space Planning & Motion Control (R4)

# The robot's motion planning and control are governed by parameters that define the configuration space (C-space) and the proportional waypoint controller:
# - INFLATION_CELLS: the number of grid cells used to enlarge occupied cells into the configuration-space obstacle region (C_obs), calculated as the ceiling of ROBOT_RADIUS divided by CELL_RESOLUTION so the robot can be planned safely as a point in C_free = C \ C_obs.
# - UNKNOWN_CELL_COST: the traversal cost multiplier assigned to unknown cells in the occupancy grid, set to 1.05. This slight penalty (> 1.0) lets A* plan optimistically through unknown areas when needed while preferring equally short verified free corridors.
# - KP_LINEAR: the proportional gain mapping Euclidean distance error to commanded linear velocity (in 1/s), set to 1.2. This determines how aggressively the robot accelerates toward distant waypoints and slows down as it approaches them.
# - KP_ANGULAR: the proportional gain mapping heading error to commanded chassis yaw rate (in 1/s), set to 2.5. This determines how aggressively the robot steers to align with the target heading.
# - TURN_IN_PLACE_THRESHOLD: the heading-error threshold, set to 35 degrees (~0.6109 radians). If the absolute heading error exceeds this threshold, the robot rotates in place (v = 0) to align before driving forward.


INFLATION_CELLS: int = math.ceil(ROBOT_RADIUS / CELL_RESOLUTION)  # [cells]
UNKNOWN_CELL_COST: float = 1.05

KP_LINEAR: float = 1.2  # [1/s]
KP_ANGULAR: float = 2.5  # [1/s]
TURN_IN_PLACE_THRESHOLD: float = math.radians(35.0)  # [rad]

#___________________________________________________________________________________________________________
# 8. Rendering Constants (ONLY import these in renderer.py)
# The rendering constants define how the simulation is visualized in pixels.
# These constants are used exclusively in the renderer.py module and should not be imported elsewhere to maintain strict separation between simulation logic (metres/seconds) and visualization (pixels).

# PIXELS_PER_METER: the number of pixels representing one meter in the simulation, set to 50 (yielding 600 x 400 px per panel and a 1272 x 520 px total window).
# PANEL_WIDTH_PX: the width of one rendering panel in pixels, calculated as the product of WORLD_WIDTH and PIXELS_PER_METER.
# PANEL_HEIGHT_PX: the height of one rendering panel in pixels, calculated as the product of WORLD_HEIGHT and PIXELS_PER_METER.
# PANEL_GAP_PX: the horizontal and margin gap between panels in pixels, set to 24.
# HUD_HEIGHT_PX: the height of the heads-up display (HUD) bar in pixels, set to 72.
# WINDOW_WIDTH_PX: the total width of the rendering window in pixels, calculated as twice PANEL_WIDTH_PX plus three times PANEL_GAP_PX.
# WINDOW_HEIGHT_PX: the total height of the rendering window in pixels, calculated as PANEL_HEIGHT_PX plus HUD_HEIGHT_PX plus twice PANEL_GAP_PX.


PIXELS_PER_METER: int = 50
PANEL_WIDTH_PX: int = int(WORLD_WIDTH * PIXELS_PER_METER)
PANEL_HEIGHT_PX: int = int(WORLD_HEIGHT * PIXELS_PER_METER)
PANEL_GAP_PX: int = 24
HUD_HEIGHT_PX: int = 72
WINDOW_WIDTH_PX: int = PANEL_WIDTH_PX * 2 + PANEL_GAP_PX * 3
WINDOW_HEIGHT_PX: int = PANEL_HEIGHT_PX + HUD_HEIGHT_PX + PANEL_GAP_PX * 2

# Occupancy grid colors: white = free, black = occupied, gray = unknown, represented as RGB tuples. These colors are used to visualize the occupancy grid, robot poses, sensor rays, goal, and planned path in the simulation.
COLOR_BG = (30, 34, 42)
COLOR_UNKNOWN = (140, 145, 152)
COLOR_FREE = (245, 247, 250)
COLOR_OCCUPIED = (25, 28, 34)
COLOR_INFLATED = (230, 195, 195)
COLOR_TRUE_ROBOT = (34, 139, 230)
COLOR_EST_ROBOT = (245, 159, 0)
COLOR_PATH = (43, 178, 92)
COLOR_GOAL = (224, 49, 49)
COLOR_RAY = (116, 192, 252)