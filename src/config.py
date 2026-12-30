"""
Shared SI configuration for collective-robot-capstone.

All physics, sensing, mapping, and planning modules operate strictly in
metres, seconds, and radians. Pixel conversion constants at the bottom
are reserved exclusively for renderer.py.
"""

from __future__ import annotations

import math

# ___________________________________________________________________________________________________________
# 1. Simulation Timing & Determinism
# The simulation timestep is used to integrate the robot's motion and update the occupancy grid.

# - DT: The simulation timestep in seconds, which provides a fixed time interval for each simulation update.
# - SIM_HZ: The simulation frequency in Hz, indicating how many simulation updates occur per second.
# - DEFAULT_SEED: The random seed for reproducibility.


DT: float = 0.05
SIM_HZ: int = round(1 / DT)  # 1 / 0.05 = 20Hz
DEFAULT_SEED: int = 36

# ___________________________________________________________________________________________________________
# 2. 2D Occupancy Grid & World Dimensions
# Instantiating a grid of 60 x 40 cells,
# each representing a 0.20m x 0.20m area in the world.
# The origin of the grid is set at (0, 0) in world coordinates.

# The world dimensions are calculated by multiplying the grid size and cell resolution.
# The occupancy grid uses three states to represent the environment:
# -1 for unknown cells, 0 for free cells, and 1 for occupied cells.


GRID_WIDTH: int = 60
GRID_HEIGHT: int = 40
CELL_RESOLUTION: float = 0.20

ORIGIN_X: float = 0.0
ORIGIN_Y: float = 0.0

WORLD_WIDTH: float = GRID_WIDTH * CELL_RESOLUTION
WORLD_HEIGHT: float = GRID_HEIGHT * CELL_RESOLUTION

CELL_UNKNOWN: int = -1
CELL_FREE: int = 0
CELL_OCCUPIED: int = 1

# ___________________________________________________________________________________________________________
# 3. Differential-Drive Robot Geometry & Limits (R1)
# The robot is modeled as a differential-drive system with two wheels.

# The robot's geometry is defined by:
# - WHEEL_RADIUS: the radius of each wheel in meters.
# - HALF_WHEELBASE: half the distance between the two wheels in meters.
# - WHEELBASE: the full distance between the two wheels in meters.
# - ROBOT_RADIUS: the radius of the robot's circular footprint for collision checking.

# The robot's motion limits are defined by:
# - PHI_DOT_MAX: the maximum angular velocity of the wheels in radians per second
# - VELOCITY_MAX: the maximum linear velocity of the robot in meters per second, calculated as the product of WHEEL_RADIUS and PHI_DOT_MAX.
# - OMEGA_MAX: the maximum angular velocity of the robot in radians per second, calculated as VELOCITY_MAX divided by HALF_WHEELBASE.


WHEEL_RADIUS: float = 0.05  # r[m]
HALF_WHEELBASE: float = 0.15  # l[m]
WHEELBASE: float = 2 * HALF_WHEELBASE  # 2l[m] = 0.30 [m]
ROBOT_RADIUS: float = 0.20  # [m]

PHI_DOT_MAX: float = 20.0  # [rad/s]
VELOCITY_MAX: float = (
    PHI_DOT_MAX * WHEEL_RADIUS
)  # max velocity = r * phi_dot_max [m/s]
OMEGA_MAX: float = (
    VELOCITY_MAX / HALF_WHEELBASE
)  # max angular velocity = v_max / l [rad/s]


# ___________________________________________________________________________________________________________
# 4. Mission Start Pose & Goal (Global Frame I)
# The robot's initial position and orientation are defined by two constants: START_POSITION and GOAL_POSITION:
# - START_POSITION, GOAL_POSITION: Both are defined as a tuple containing the x-coordinate, y-coordinate, and heading angle (theta) in radians.

# To determine how close the robot needs to be to consider it has reached the waypoint or goal, two tolerance values are defined
# These tolerances ensure that the robot can successfully navigate to its target locations without requiring perfect precision:
# - WAYPOINT_TOLERANCE: The distance tolerance for reaching the next waypoint
# - GOAL_TOLERANCE: The distance tolerance for reaching the goal


START_POSITION: tuple[float, float, float] = (
    1.0,
    1.0,
    0.0,
)  # (x[m], y[m], theta[rad])
GOAL_POSITION: tuple[float, float, float] = (
    10.8,
    6.8,
    0.0,
)  # (x[m], y[m], theta[rad])

WAYPOINT_TOLERANCE: float = (
    0.15  # [m]: distance tolerance for reaching the next waypoint
)
GOAL_TOLERANCE: float = 0.20  # [m]: distance tolerance for reaching the goal

# ___________________________________________________________________________________________________________
# 5. Exteroceptive Range Sensor (R3)

# The robot is equipped with a 2D range sensor that provides distance measurements to obstacles in the environment. The sensor's characteristics are defined by 6 constants:
# - SENSOR_MIN_RANGE: The minimum range of the sensor in meters, set to 0.0 for near-field detection, so no blind spot exists in front of the robot.
# - SENSOR_MAX_RANGE: The maximum range of the sensor in meters, set to 3.0 to allow the robot to detect obstacles at a reasonable distance.
# - SENSOR_RAYS: The number of rays in the sensor's field of view, set to 36 to provide a balance between resolution and computational efficiency.
# - SENSOR_FOV: The field of view of the sensor in radians, set to 2π * (360 degrees) to allow the robot to detect obstacles in all directions.
# - SENSOR_ANGLE_STEP: The angular step between rays in radians, calculated as SENSOR_FOV divided by SENSOR_RAYS, which determines the angular resolution of the sensor.
# - SENSOR_MARCH_STEP: The step size for ray marching in meters, set to 0.02 to provide a balance between accuracy and computational efficiency when simulating the sensor's measurements.


SENSOR_MIN_RANGE: float = 0.0  # [m]
SENSOR_MAX_RANGE: float = 3.0  # [m]
SENSOR_RAYS: int = 36
SENSOR_FOV: float = 2.0 * math.pi  # [rad]
SENSOR_ANGLE_STEP: float = SENSOR_FOV / SENSOR_RAYS  # [rad]
SENSOR_MARCH_STEP: float = 0.02  # [m]


# ___________________________________________________________________________________________________________
# 6. Proprioceptive Wheel Encoder Noise Model (R2)

# The robot's wheel encoders are subject to noise and bias, which can affect the accuracy of the robot's motion estimation. The noise model is defined by three constants:
# - ENC_NOISE_SIGMA_REL: The relative noise standard deviation, set to 0.05 (5% of the wheel angular velocity), which introduces variability in the encoder readings.

# Two of the bias constants are defined to account for systematic offsets in the encoder readings, both set to 0.0 rad/s.
# These biases can cause the left and right wheel encoders to report slightly different angular velocities than the actual values, which can affect the robot's motion estimation.
# - ENC_BIAS_RIGHT: The systematic offset on the right wheel encoder
# - ENC_BIAS_LEFT: The systematic offset on the left wheel encoder

ENC_NOISE_SIGMA_REL: float = 0.05
ENC_BIAS_RIGHT: float = 0.0  # [rad/s]
ENC_BIAS_LEFT: float = 0.0  # [rad/s]

# ___________________________________________________________________________________________________________
# 7. C-Space Planning & Motion Control (R4)

# The robot's motion planning and control are influenced by several constants that define the configuration space (C-space) and control parameters:
# - INFLATION_CELLS: The number of cells to inflate obstacles for collision checking, calculated as the ceiling of the ratio of ROBOT_RADIUS to CELL_RESOLUTION. This ensures that the robot maintains a safe distance from obstacles.
# - UNKNOWN_CELL_COST: The cost assigned to unknown cells in the occupancy grid, set to 1.05. This slightly higher cost penalizes unknown areas, so A* prefers known-free corridors while still optimistically traversing unknown space when needed.
# - KP_LINEAR: The proportional gain for linear velocity control, set to 1.2. This map Euclidean distance error to commanded linear velocity, determining how aggressively the robot responds.
# - KP_ANGULAR: The proportional gain for angular velocity control, set to 2.5. This gain determines how aggressively the robot responds to errors in its heading.
# - TURN_IN_PLACE_THRESHOLD: The threshold for turning in place, set to 35 degrees (0.6109 radians). If the absolute heading error exceeds this threshold, the robot will turn in place to correct its orientation before moving forward.


INFLATION_CELLS: int = math.ceil(ROBOT_RADIUS / CELL_RESOLUTION)
UNKNOWN_CELL_COST: float = 1.05

KP_LINEAR: float = 1.2
KP_ANGULAR: float = 2.5
TURN_IN_PLACE_THRESHOLD: float = math.radians(35.0)  # [rad]

# ___________________________________________________________________________________________________________
# 8. Rendering Constants (ONLY import these in renderer.py)
# The rendering constants define how the simulation is visualized in pixels.
# These constants are used exclusively in the renderer.py module and should not be imported elsewhere to maintain separation between simulation logic and visualization.

# - PIXELS_PER_METER: The number of pixels representing one meter in the simulation, set to 50. This scaling factor allows for a clear and detailed visualization of the robot and its environment.
# - PANEL_WIDTH_PX: The width of the rendering panel in pixels, calculated as the product of WORLD_WIDTH and PIXELS_PER_METER.
# - PANEL_HEIGHT_PX: The height of the rendering panel in pixels, calculated as the product of WORLD_HEIGHT and PIXELS_PER_METER.
# - PANEL_GAP_PX: The gap between rendering panels in pixels, set to 24
# - HUD_HEIGHT_PX: The height of the heads-up display (HUD) in pixels, set to 72.
# - WINDOW_WIDTH_PX: The total width of the rendering window in pixels, calculated as twice the PANEL_WIDTH_PX plus three times the PANEL_GAP_PX.
# - WINDOW_HEIGHT_PX: The total height of the rendering window in pixels, calculated as PANEL_HEIGHT_PX plus HUD_HEIGHT_PX plus twice the PANEL_GAP_PX.


PIXELS_PER_METER: int = 50
PANEL_WIDTH_PX: int = int(WORLD_WIDTH * PIXELS_PER_METER)
PANEL_HEIGHT_PX: int = int(WORLD_HEIGHT * PIXELS_PER_METER)
PANEL_GAP_PX: int = 24
HUD_HEIGHT_PX: int = 72
WINDOW_WIDTH_PX: int = PANEL_WIDTH_PX * 2 + PANEL_GAP_PX * 3
WINDOW_HEIGHT_PX: int = PANEL_HEIGHT_PX + HUD_HEIGHT_PX + PANEL_GAP_PX * 2

# Color palette (RGB tuples) — concrete semantic names grouped by visual layer.
# Window & HUD chrome
COLOR_BG: tuple[int, int, int] = (18, 22, 30)  # #12161E deep slate background
COLOR_HUD_TEXT: tuple[int, int, int] = (236, 241, 248)  # #ECF1F8 crisp off-white text
COLOR_PANEL_BORDER: tuple[int, int, int] = (56, 66, 82)  # #384252 subtle panel frame

# Occupancy grid & world geometry
COLOR_FREE: tuple[int, int, int] = (244, 246, 250)  # #F4F6FA soft cool-white free space
COLOR_UNKNOWN: tuple[int, int, int] = (138, 149, 166)  # #8A95A6 neutral slate unknown
COLOR_OCCUPIED: tuple[int, int, int] = (30, 37, 48)  # #1E2530 dark navy-slate occupied
COLOR_WALL: tuple[int, int, int] = (30, 37, 48)  # #1E2530 static structural walls
COLOR_OBSTACLE: tuple[int, int, int] = (217, 72, 84)  # #D94854 coral-crimson obstacles
COLOR_INFLATED: tuple[int, int, int] = (238, 206, 210)  # #EECED2 soft rose C-space

# Navigation goal & planned A* path
COLOR_GOAL: tuple[int, int, int] = (16, 163, 108)  # #10A36C emerald target goal
COLOR_PATH: tuple[int, int, int] = (108, 76, 232)  # #6C4CE8 royal violet planned path

# Robots, trajectory trails & range sensor rays
COLOR_TRUE_ROBOT: tuple[int, int, int] = (28, 126, 214)  # #1C7ED6 cobalt ground-truth pose
COLOR_TRUE_TRAIL: tuple[int, int, int] = (92, 164, 228)  # #5CA4E4 soft steel-blue trail
COLOR_EST_ROBOT: tuple[int, int, int] = (217, 119, 6)  # #D97706 rich amber estimated pose
COLOR_EST_TRAIL: tuple[int, int, int] = (245, 158, 11)  # #F59E0B warm gold estimated trail
COLOR_ROBOT_HEADING: tuple[int, int, int] = (18, 24, 34)  # #121822 high-contrast heading
COLOR_RAY: tuple[int, int, int] = (132, 204, 242)  # #84CCF2 subtle sky-cyan lidar rays
