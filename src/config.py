"""Shared SI configuration for collective-robot-capstone.

All physics, sensing, mapping, and planning modules operate strictly in
metres, seconds, and radians. Pixel conversion constants at the bottom
are reserved exclusively for ``renderer.py``.
"""

from __future__ import annotations

import math

# ---------------------------------------------------------------------------
# 1. Simulation Timing & Determinism
# - DT: Fixed simulation timestep in seconds.
# - SIM_HZ: Update frequency in Hz (20 Hz at DT = 0.05 s).
# - DEFAULT_SEED: Default RNG seed for reproducible runs.
# ---------------------------------------------------------------------------
DT: float = 0.05
SIM_HZ: int = round(1 / DT)
DEFAULT_SEED: int = 36

# ---------------------------------------------------------------------------
# 2. 2D Occupancy Grid & World Dimensions
# Grid of 60 x 40 square cells, each 0.20 m x 0.20 m, anchored at (0, 0).
# Three occupancy states represent belief:
# -1 = unknown, 0 = free, 1 = occupied.
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# 3. Differential-Drive Robot Geometry & Limits (R1)
# - WHEEL_RADIUS: Radius of each wheel [m].
# - HALF_WHEELBASE: Half distance between left and right wheels [m].
# - WHEELBASE: Full axle width 2 * l [m].
# - ROBOT_RADIUS: Circular body radius for collision checks [m].
# - PHI_DOT_MAX: Maximum wheel angular speed [rad/s].
# - VELOCITY_MAX: Maximum linear speed r * PHI_DOT_MAX [m/s].
# - OMEGA_MAX: Maximum angular speed VELOCITY_MAX / l [rad/s].
# ---------------------------------------------------------------------------
WHEEL_RADIUS: float = 0.05
HALF_WHEELBASE: float = 0.15
WHEELBASE: float = 2 * HALF_WHEELBASE
ROBOT_RADIUS: float = 0.20

PHI_DOT_MAX: float = 20.0
VELOCITY_MAX: float = PHI_DOT_MAX * WHEEL_RADIUS
OMEGA_MAX: float = VELOCITY_MAX / HALF_WHEELBASE

# ---------------------------------------------------------------------------
# 4. Mission Start Pose & Goal (Global Frame I)
# - START_POSITION / GOAL_POSITION: (x [m], y [m], theta [rad]).
# - WAYPOINT_TOLERANCE: Distance threshold to advance intermediate poses [m].
# - GOAL_TOLERANCE: Distance threshold to stop at the final goal [m].
# ---------------------------------------------------------------------------
START_POSITION: tuple[float, float, float] = (1.0, 1.0, 0.0)
GOAL_POSITION: tuple[float, float, float] = (10.8, 6.8, 0.0)

WAYPOINT_TOLERANCE: float = 0.15
GOAL_TOLERANCE: float = 0.20

# ---------------------------------------------------------------------------
# 5. Exteroceptive Range Sensor (R3)
# - SENSOR_MIN_RANGE / SENSOR_MAX_RANGE: Measurable distance bounds [m].
# - SENSOR_RAYS: Number of beams spanning SENSOR_FOV.
# - SENSOR_FOV: Full 360-degree field of view [rad].
# - SENSOR_ANGLE_STEP: Angular spacing between consecutive beams [rad].
# - SENSOR_MARCH_STEP: Ray-marching increment in world.cast_rays() [m].
# ---------------------------------------------------------------------------
SENSOR_MIN_RANGE: float = 0.0
SENSOR_MAX_RANGE: float = 3.0
SENSOR_RAYS: int = 36
SENSOR_FOV: float = 2.0 * math.pi
SENSOR_ANGLE_STEP: float = SENSOR_FOV / SENSOR_RAYS
SENSOR_MARCH_STEP: float = 0.02

# ---------------------------------------------------------------------------
# 6. Proprioceptive Wheel Encoder Noise Model (R2)
# - ENC_NOISE_PRESETS: Three named presets for relative Gaussian noise and
#   systematic bias. Each preset is a dict with keys:
#   + sigma_rel: Relative std dev of Gaussian noise (fraction of wheel speed).
#   + bias_left: Left-wheel encoder bias [rad/s].
#   + bias_right: Right-wheel encoder bias [rad/s].

# - ENC_NOISE_SIGMA_REL / ENC_BIAS_LEFT / ENC_BIAS_RIGHT: Defaults derived
#   from ENC_NOISE_PRESETS[DEFAULT_PRESET] so standalone Robot() matches main.
# ---------------------------------------------------------------------------
ENC_NOISE_PRESETS: dict[str, dict[str, float]] = {
    "OFF": {"sigma_rel": 0.00, "bias_left": 0.00, "bias_right": 0.00},
    "LOW": {"sigma_rel": 0.015, "bias_left": 0.00, "bias_right": 0.00},
    "HIGH": {"sigma_rel": 0.08, "bias_left": 0.15, "bias_right": -0.15},
}
DEFAULT_PRESET: str = "LOW"
ENC_NOISE_SIGMA_REL: float = ENC_NOISE_PRESETS[DEFAULT_PRESET]["sigma_rel"]
ENC_BIAS_RIGHT: float = ENC_NOISE_PRESETS[DEFAULT_PRESET]["bias_right"]
ENC_BIAS_LEFT: float = ENC_NOISE_PRESETS[DEFAULT_PRESET]["bias_left"]

# ---------------------------------------------------------------------------
# 7. C-Space Planning & Motion Control (R4)
# - INFLATION_CELLS: Cells to enlarge obstacles: ceil(ROBOT_RADIUS / r_cell).
# - UNKNOWN_CELL_COST: Slight penalty so A* prefers known-free cells while
#   still planning optimistically through unknown space.
# - KP_LINEAR / KP_ANGULAR: Proportional distance and heading gains.
# - TURN_IN_PLACE_THRESHOLD: Heading error above which v_x = 0 [rad].
# ---------------------------------------------------------------------------
INFLATION_CELLS: int = math.ceil(ROBOT_RADIUS / CELL_RESOLUTION)
UNKNOWN_CELL_COST: float = 1.05

KP_LINEAR: float = 3.0  # old was 1.2
KP_ANGULAR: float = 3.8  # old was 2.0
TURN_IN_PLACE_THRESHOLD: float = math.radians(35.0)

# ---------------------------------------------------------------------------
# 8. Rendering Constants (ONLY import these in renderer.py)
# Converts SI world coordinates to Pygame window pixels.
# ---------------------------------------------------------------------------
PIXELS_PER_METER: int = 50
PANEL_WIDTH_PX: int = int(WORLD_WIDTH * PIXELS_PER_METER)
PANEL_HEIGHT_PX: int = int(WORLD_HEIGHT * PIXELS_PER_METER)
PANEL_GAP_PX: int = 24
HUD_HEIGHT_PX: int = 72
WINDOW_WIDTH_PX: int = PANEL_WIDTH_PX * 2 + PANEL_GAP_PX * 3
WINDOW_HEIGHT_PX: int = PANEL_HEIGHT_PX + HUD_HEIGHT_PX + PANEL_GAP_PX * 2

# Color palette (RGB tuples) grouped by visual layer.
# Window & HUD chrome
COLOR_BG: tuple[int, int, int] = (18, 22, 30)  # #12161E deep slate
COLOR_HUD_TEXT: tuple[int, int, int] = (236, 241, 248)  # #ECF1F8 off-white
COLOR_PANEL_BORDER: tuple[int, int, int] = (56, 66, 82)  # #384252 frame

# Occupancy grid & world geometry
COLOR_FREE: tuple[int, int, int] = (244, 246, 250)  # #F4F6FA free space
COLOR_UNKNOWN: tuple[int, int, int] = (138, 149, 166)  # #8A95A6 unknown
COLOR_OCCUPIED: tuple[int, int, int] = (30, 37, 48)  # #1E2530 occupied
COLOR_WALL: tuple[int, int, int] = (30, 37, 48)  # #1E2530 static walls
COLOR_OBSTACLE: tuple[int, int, int] = (217, 72, 84)  # #D94854 obstacles
COLOR_INFLATED: tuple[int, int, int] = (238, 206, 210)  # #EECED2 C-space

# Navigation goal & planned A* path
COLOR_GOAL: tuple[int, int, int] = (16, 163, 108)  # #10A36C emerald goal
COLOR_PATH: tuple[int, int, int] = (108, 76, 232)  # #6C4CE8 violet path

# Robots, trajectory trails & range sensor rays
COLOR_TRUE_ROBOT: tuple[int, int, int] = (28, 126, 214)  # #1C7ED6 true pose
COLOR_TRUE_TRAIL: tuple[int, int, int] = (92, 164, 228)  # #5CA4E4 true trail
COLOR_EST_ROBOT: tuple[int, int, int] = (217, 119, 6)  # #D97706 est pose
COLOR_EST_TRAIL: tuple[int, int, int] = (245, 158, 11)  # #F59E0B est trail
COLOR_ROBOT_HEADING: tuple[int, int, int] = (18, 24, 34)  # #121822 needle
COLOR_RAY: tuple[int, int, int] = (132, 204, 242)  # #84CCF2 lidar rays
