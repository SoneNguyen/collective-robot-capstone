# Collective Robot Capstone

Differential-drive mobile robot simulation with 2D rangefinder sensing, occupancy grid mapping, C-space obstacle inflation, A* path planning, and dynamic replanning.

## Setup

Requires Python >= 3.13 and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Usage

Run the autonomous navigation simulation:

```bash
uv run python -m src.main --seed 36 --noise LOW
```

### Options

- `--seed <int>`: Random seed controlling obstacle layout and wheel-encoder noise (default: `36`).
- `--noise <OFF|LOW|HIGH>`: Wheel-encoder noise and systematic bias preset (case-insensitive, default: `LOW`).
  - `OFF`: `sigma_rel=0.00`, `bias_left=0.00`, `bias_right=0.00`
  - `LOW`: `sigma_rel=0.015`, `bias_left=0.00`, `bias_right=0.00`
  - `HIGH`: `sigma_rel=0.08`, `bias_left=0.15`, `bias_right=-0.15`

### Controls

- **`Space`**: Pause / resume the simulation.
- **`.` (Period)**: Step forward exactly one Sense–Plan–Act tick while paused.
- **`N`**: Cycle encoder noise preset (`OFF` → `LOW` → `HIGH`) and restart.
- **`R`**: Reset the robot to the start pose, restore the occupancy grid prior, reset the timer, and re-plan from scratch.
- **Close window**: Quit the simulation.

### Reading the Display

The window shows a top HUD bar (seed, true/estimated poses, position error, elapsed timer, active noise preset, and status) above two side-by-side panels:

- **Left panel (Ground-truth world)**: Static walls (dark slate), unknown obstacles (red), goal (green circle), lidar rays (light cyan), planned A* path (violet), ground-truth robot and trail (blue), and estimated robot pose and trail (amber outline).
- **Right panel (Occupancy map)**: Free cells (off-white), unknown cells (gray), occupied cells (dark slate), inflated C-space buffer (soft rose), active A* path (violet), and true/estimated poses.

### HUD Status Indicators

- **`NAVIGATING`**: Following the active path toward the goal.
- **`REPLANNING`**: A remaining waypoint became blocked by $\mathcal{C}_{\text{obs}}$ and A* immediately computed a new path.
- **`NO PATH`**: Current path was blocked and no collision-free detour exists; robot stops safely.
- **`STUCK`**: Bump sensor latched after repeated collisions (e.g., due to odometry drift); press **`R`** to reset.
- **`GOAL REACHED`**: Estimated pose reached the goal within tolerance.
- **`[PAUSED]`**: Appended to the current status while paused with **`Space`**.

## Configuration

Simulation timing, robot geometry, sensor limits, encoder noise presets, planner costs, controller gains, and display colors can all be adjusted in `src/config.py`.
