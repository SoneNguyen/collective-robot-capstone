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
uv run python -m src.main --seed 36
```

Choose a wheel-encoder noise preset with `--noise`:

```bash
uv run python -m src.main --seed 36 --noise high
```

### Options

- `--seed <int>`: Random seed controlling obstacle layout and wheel-encoder noise (default: `36`).
- `--noise {OFF,LOW,HIGH}`: Encoder noise and bias preset (default: `LOW`). The value is case-insensitive:
  - `OFF`: No encoder noise or bias.
  - `LOW`: 1.5% relative noise, with left/right biases of `0.00`/`0.00` rad/s.
  - `HIGH`: 8% relative noise, with left/right biases of `+0.15`/`-0.15` rad/s.

### Controls

- **`Space`**: Pause or resume the simulation (`[PAUSED]` is shown in the HUD).
- **`.`**: Step forward exactly one Sense-Plan-Act tick while paused.
- **`N`**: Cycle the encoder noise preset (`OFF` -> `LOW` -> `HIGH`) and reset the run while keeping the current seed.
- **`R`**: Reset the robot to the start pose, restore the occupancy grid prior, and re-plan from scratch. The selected noise preset and seed are retained.
- **Close window**: Quit the simulation.

### Curated Seeds (Verify Before Submission)

- **Clean Navigation & Replanning**: `<TBD — verify with --seed ... --noise low>`
- **No-Path Handling**: `<TBD — verify with --seed ...>`
- **Reproducible Drift Failure**: `<TBD — verify with --seed ... --noise high>`

### Reading the Display

The window shows a two-row HUD and two side-by-side panels. The HUD displays
simulation seed, true and estimated poses, position error, navigation status,
elapsed simulation time in `HH:MM:SS.s` format, and the active encoder noise
preset. Elapsed time pauses at `GOAL REACHED` or `NO PATH` and restarts when
you press **`R`**. The timer and noise preset are aligned at opposite sides of
the second HUD row.

- **Left panel (Ground-truth world)**: Static walls (dark slate), unknown obstacles (red), goal (green circle), lidar rays (light cyan), planned A* path (violet), ground-truth robot and trail (blue), and estimated robot pose and trail (amber outline).
- **Right panel (Occupancy map)**: Free cells (off-white), unknown cells (gray), occupied cells (dark slate), inflated C-space buffer (soft rose), active A* path (violet), and true/estimated poses.

### HUD Status Indicators

- **`NAVIGATING`**: Following the active path toward the goal.
- **`REPLANNING`**: A remaining waypoint became blocked by $\mathcal{C}_{\text{obs}}$ and A* immediately computed a new path.
- **`NO PATH`**: Current path was blocked and no collision-free detour exists; robot stops safely.
- **`STUCK`**: Bump sensor latched after repeated collisions (e.g., due to odometry drift); press **`R`** to reset.
- **`GOAL REACHED`**: Estimated pose reached the goal within tolerance.

## Configuration

Simulation timing, robot geometry, sensor limits, encoder noise, planner costs, controller gains, and display colors can all be adjusted in `src/config.py`.
