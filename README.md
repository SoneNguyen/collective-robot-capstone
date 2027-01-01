# Collective Robot Capstone

Differential-drive mobile robot simulation with 2D rangefinder sensing, occupancy grid mapping, C-space obstacle inflation, A* path planning, and dynamic replanning.

---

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

---

## How the Robot Works

The simulation implements the **Sense–Plan–Act** loop at **20 Hz** (`DT = 0.05 s`) on a `12.0 m × 8.0 m` arena represented as a `60 × 40` grid (`CELL_RESOLUTION = 0.20 m`).

### Core Idea: Ground Truth vs. Robot Belief

The most important architectural rule is that the **robot's brain never cheats**. Real-world physics and the robot's internal belief are kept strictly separated:

```mermaid
flowchart LR
    subgraph TRUTH["Ground-Truth World (Reality)"]
        W["World (src/world.py)<br/>Static walls + seeded obstacles"]
        TP["True Pose p<br/>Actual physical location"]
        S["Range Sensor<br/>36 beams, max 3.0 m"]
    end

    subgraph BELIEF["Robot Belief (What the Robot Knows)"]
        EP["Estimated Pose p_hat<br/>Odometry (may drift)"]
        M["OccupancyMapper (src/mapper.py)<br/>Grid M_oc + inflated C_obs"]
        P["A* Planner (src/planner.py)<br/>Waypoints in metres"]
        C["Controller (src/controller.py)<br/>Wheel speeds (phi_dot_l, phi_dot_r)"]
    end

    W --> S
    TP --> S
    S -- "only distances (ranges)" --> M
    EP --> M
    M -- "inflated grid C_obs" --> P
    EP --> P
    P -- "waypoints P" --> C
    EP --> C
    C -- "wheel commands" --> TP
    C -- "noisy/biased encoders" --> EP
    W -. "collision check (bump)" .-> TP
```

- **True pose** (`robot.true_pose`): Where the robot physically is inside `World`. Used only to cast rays, check collisions, draw the left panel, and show the HUD error.
- **Estimated pose** (`robot.est_pose`): Where the robot *thinks* it is based on noisy/biased wheel encoders. Every mapping, planning, and steering decision uses **only** this estimate.

---

### Before the Loop: Setup

When `uv run python -m src.main` starts:

1. **`World`** builds the outer boundary walls, interior walls with doorways, and places `10–18` seeded random obstacles with at least `0.65 m` padding from walls/other obstacles and a `1.0 m` clear zone around start `(1.0, 1.0)` and goal `(10.8, 6.8)`.
2. **`Robot`** is initialized at `START_POSITION` with `true_pose = est_pose = (1.0, 1.0, 0.0)` and a dedicated encoder RNG (`seed + 1000`) so changing noise never alters the obstacle layout.
3. **`OccupancyMapper`** starts with the static-wall prior from `world.get_wall_grid()` — known outer/interior walls are `CELL_OCCUPIED (1)`, and everything else is `CELL_UNKNOWN (-1)`. Random obstacles are **never** leaked into the mapper.
4. **`Controller`** starts with an empty waypoint path.
5. **`Renderer`** opens the split-screen Pygame window (strictly read-only).

---

### Inside Each 20 Hz Simulation Tick

Every unpaused frame (or each `.` single-step) runs the four stages in strict order inside `src/main.py`:

```mermaid
flowchart TD
    A["1. SENSE (world.cast_rays)<br/>Cast 36 beams from true pose"] --> B["2. MAP (mapper.update)<br/>Project ranges from est_pose<br/>using Bresenham's line"]
    B --> C["2b. INFLATE (mapper.inflate)<br/>Expand occupied cells by 3x3 buffer<br/>to build C_obs"]
    C --> D{"3. CHECK STATUS / PLAN"}
    D -- "est_pose within 0.20 m of goal" --> G["GOAL REACHED<br/>Halt (skip step & timer)"]
    D -- "is_stuck latched" --> S["STUCK<br/>Halt (skip step & timer)"]
    D -- "path empty OR remaining pose<br/>hits C_obs" --> PL["Run A* (planner.plan_path)<br/>from est_pose to goal"]
    PL -- "returns None" --> NP["NO PATH<br/>Clear path & halt"]
    PL -- "returns waypoints" --> ACT["4. ACT (controller + robot.step)<br/>Compute wheel speeds, advance<br/>true & est poses, tick timer"]
    D -- "remaining path is clear" --> ACT
    ACT --> BUMP{"Physical step<br/>rejected?"}
    BUMP -- "Yes: stuck_ticks += 1" --> LATCH{"stuck_ticks >= 15?"}
    BUMP -- "No: stuck_ticks -= 1" --> R["RENDER (renderer.draw)<br/>Left: truth | Right: belief"]
    LATCH -- "Yes" --> SET["is_stuck = True"] --> R
    LATCH -- "No" --> R
```

---

### Step-by-Step Walkthrough

#### 1. World / Sensor (`src/world.py`) — *"What distances do the sensors see?"*

`world.cast_rays(true_x, true_y, true_theta)` casts **36 evenly spaced beams** across a **360°** field of view (`SENSOR_MAX_RANGE = 3.0 m`), marching outward in `0.02 m` increments from the robot's **true pose**.

- If a beam hits a wall, obstacle, or arena boundary, it records the distance `d_i < 3.0 m`.
- If nothing is hit within `3.0 m`, it records `d_i = 3.0 m`.
- **Passes on**: `ranges` (just 36 scalar distances) to the mapper. `hit_points` are passed **only** to `renderer.draw()` for drawing the cyan lidar lines on the left panel.
- **Doesn't do**: update the map belief or build any route.

#### 2. Mapper + Bresenham (`src/mapper.py`) — *"Which grid cells do those measurements tell me about?"*

`mapper.update(est_pose, ranges)` receives only the robot's **estimated pose** $(\hat{x}, \hat{y}, \hat{\theta})$ and the 36 distances `ranges`.

For each beam $i$ with relative angle $\phi_i$:

1. It projects the endpoint in the robot's **estimated frame** (no ground-truth hit coordinates are ever read):
   $$x_{\text{end}} = \hat{x} + d_i \cos(\hat{\theta} + \phi_i), \qquad y_{\text{end}} = \hat{y} + d_i \sin(\hat{\theta} + \phi_i)$$
2. It converts both $(\hat{x}, \hat{y})$ and $(x_{\text{end}}, y_{\text{end}})$ to integer grid cells `(r0, c0)` and `(r1, c1)`.
3. **Bresenham's line algorithm** (`OccupancyMapper.bresenham`) lists every 8-connected grid cell along the straight line from `(r0, c0)` to `(r1, c1)` using integer-only arithmetic:

```text
Legend:  R = robot est_pose cell   . = carved FREE (0)   # = stamped OCCUPIED (1)   ? = UNKNOWN (-1)

Beam hits a wall at distance d < 3.0 m:
  ?  ?  ?  ?  ?  ?  ?
  ?  R  .  .  .  #  ?      <-- cells before endpoint -> FREE (0)
  ?  ?  ?  ?  ?  ?  ?          endpoint cell          -> OCCUPIED (1)

Beam reaches max range (d = 3.0 m, no hit):
  ?  ?  ?  ?  ?  ?  ?
  ?  R  .  .  .  .  .      <-- all traced cells       -> FREE (0)
  ?  ?  ?  ?  ?  ?  ?
```

Two important safeguards keep the map stable:

- **Monotonic free-carving**: A free trace only changes `CELL_UNKNOWN (-1)` → `CELL_FREE (0)` and **never** erases an already-occupied cell. This prevents corner-grazing rays (continuous-ray vs. discrete-cell aliasing) from flickering tight corridors open and closed every tick.
- **Two-phase scan update**: All free-cell traces across the 36 beams run *before* any hit endpoints are stamped `CELL_OCCUPIED (1)`, so a neighboring beam in the same scan can never block a detected obstacle.

- **Passes on**: the updated 3-state occupancy grid $M^{\text{oc}}$ (`-1` unknown, `0` free, `1` occupied).
- **Doesn't do**: move the robot or plan a route.

#### 3. C-Space Inflation (`src/mapper.py`) — *"Where can the robot's physical body fit?"*

A path planner that checks only single grid cells treats the robot like a zero-size point, which would scrape or crash into walls. `mapper.inflate()` builds a **copy** of $M^{\text{oc}}$ and dilates every `CELL_OCCUPIED` cell by `INFLATION_CELLS = ceil(ROBOT_RADIUS / CELL_RESOLUTION) = 1` cell using a **square (Chebyshev) `3×3` kernel** (`max(|dr|, |dc|) <= 1`):

```text
Raw map M^oc (for display):        Inflated C_obs (for A* planning):
  .  .  .  .  .                      .  .  .  .  .
  .  .  .  .  .    inflate (3x3)     .  *  *  *  .
  .  .  #  .  .   -------------->    .  *  #  *  .
  .  .  .  .  .                      .  *  *  *  .
  .  .  .  .  .                      .  .  .  .  .

# = occupied cell (dark slate)     * = inflated buffer (soft rose)
```

**Why a `3×3` square instead of a `+` cross?** With `ROBOT_RADIUS = 0.20 m` and `CELL_RESOLUTION = 0.20 m`, the center of a diagonal neighbor `(r+1, c+1)` sits only $\sqrt{0.10^2 + 0.10^2} \approx 0.141\text{ m}$ from the corner of obstacle `(r, c)`. Since `0.141 m < 0.20 m`, a robot entering that diagonal cell would clip the corner. The `3×3` kernel closes that gap.

- **Passes on**: the inflated grid ($\mathcal{C}_{\text{obs}}$) to the planner. The uninflated raw grid stays intact for display (and both are overlaid in the right panel).

#### 4. A* Path Planner (`src/planner.py`) — *"What route through this map looks good?"*

On each tick, `main.py` checks two triggers:

1. `controller.path` is empty (e.g., startup or after reset), **or**
2. `path_intersects_c_obs(...)` sees that **any remaining waypoint** (from `waypoint_idx` onward) now lies out of bounds or in $\mathcal{C}_{\text{obs}}$.

If either trigger fires, `plan_path(inflated_grid, est_pose[:2], goal_xy, r_cell)` immediately runs **A\*** using Python's `heapq` min-heap:

- **Cost function**: $f(n) = g(n) + h(n)$, where $h(n)$ is the admissible, consistent **Octile distance** heuristic.
- **8-connected moves**: Orthogonal step cost `1.0`; diagonal step cost $\sqrt{2}$.
- **Optimistic unknown traversal**: Both `CELL_FREE` and `CELL_UNKNOWN` are walkable, but unknown cells carry a slight penalty (`UNKNOWN_CELL_COST = 1.05`), so A* prefers known-free corridors when available while still exploring toward the goal.
- **Strict no corner-cutting**: A diagonal move is rejected if either adjacent cardinal cell is occupied:

```text
  [ ] [X]        Illegal diagonal move (blocked):
  [R] [ ]        R cannot squeeze diagonally past occupied corner X.
```

- **Passes on**: an ordered list of world-frame waypoints `[(x, y), ...]` in metres — or `None` if no valid route exists (in which case the robot clears its path, halts, and displays `NO PATH`).
- **Doesn't do**: compute wheel speeds or move the robot.

#### 5. Controller (`src/controller.py`) — *"How should I steer toward the next waypoint?"*

Given `est_pose` and the active waypoint sequence $\mathcal{P}$:

1. If within `GOAL_TOLERANCE = 0.20 m` of the final waypoint, command `(0.0, 0.0)`.
2. Advance `waypoint_idx` while within `WAYPOINT_TOLERANCE = 0.15 m` of intermediate waypoints.
3. Compute distance `d` and wrapped heading error $\alpha = \text{wrap}(\text{atan2}(\Delta y, \Delta x) - \hat{\theta})$.
4. Compute angular velocity $\omega = k_\omega \alpha$ (`KP_ANGULAR = 3.8`).
5. **Turn-in-place vs. drive**:
   - If $|\alpha| > 35^\circ$: set $v_x = 0$ (rotate in place so the robot does not swing wide into obstacles).
   - Otherwise: set $v_x = \min(v_{\max}, k_v d) \cos(\alpha)$ (`KP_LINEAR = 3.0`), slowing down smoothly when misaligned or approaching the waypoint.
6. Convert $(v_x, \omega)$ to left/right wheel angular speeds via `inverse_kinematics()` (`src/kinematics.py`). If either wheel exceeds `PHI_DOT_MAX = 20.0 rad/s`, **both wheels are scaled proportionally** so the turning radius (ICR) stays unchanged.

- **Passes on**: wheel-speed commands `(phi_dot_l, phi_dot_r)` in rad/s.
- **Doesn't do**: search for a route (A* already handled that).

#### 6. Robot Physics & Odometry Drift (`src/robot.py`, `src/kinematics.py`) — *"What happens when those wheel commands are applied?"*

Only when status is `NAVIGATING` or `REPLANNING` does `main.py` call `robot.step(...)` and increment the elapsed timer (so halted states — `GOAL REACHED`, `NO PATH`, `STUCK` — freeze the timer and never append duplicate trail points).

Inside `robot.step(phi_dot_l, phi_dot_r, DT, is_collision_free)`:

1. **Ground-truth update**: Integrate one Euler step of differential-drive `forward_kinematics()` to get a candidate true pose.
   - If `world.check_collision()` says clear: `true_pose` advances.
   - If it would collide: `true_pose` stays put (and `moved = False` increments the bump sensor counter).
2. **Encoder simulation & odometry drift**: Add the preset's systematic bias $b_i$ and speed-proportional Gaussian noise $\mathcal{N}(0, (\sigma_{\text{rel}} |\dot{\phi}_i|)^2)$ to each wheel rate (suppressed to `0.0` when a wheel is commanded to `0.0 rad/s` so halted poses do not creep). Integrate those noisy speeds to update `est_pose`.
   - Because there is **no measurement correction** (pure dead reckoning), `est_pose` and `true_pose` gradually drift apart — especially under `--noise HIGH` or during wheel slip on collisions.
3. **Bump-sensor latch**: `stuck_ticks` increments on rejected steps and decays on successful steps. Once `stuck_ticks >= 15` (`~0.75 s`), `is_stuck` latches `True` and holds the robot in `STUCK` until **`R`** (or **`N`**) restarts the run.

- **Passes on**: updated `true_pose` and `est_pose` for the next tick.

#### 7. Renderer (`src/renderer.py`) — *"Show me what is happening"*

A strictly **read-only** split-screen view drawn every tick (even while paused):

- **Left panel**: Ground-truth walls, red obstacles, green goal, cyan lidar rays, violet A* path, solid blue true robot/trail, and outlined amber estimated robot/trail.
- **Right panel**: Robot's belief map $M^{\text{oc}}$ (gray unknown, off-white free, dark slate occupied), soft-rose inflated $\mathcal{C}_{\text{obs}}$ buffer, violet A* path, and both pose markers so drift is immediately visible.
- **Top HUD**: Seed, true/estimated pose coordinates, Euclidean position error, elapsed timer, active noise preset, and navigation status.

---

### One Concrete Scenario: A Wall Appears Ahead

```text
1. Sensor     -> Ray #18 hits an unseen obstacle 1.2 m ahead; reports range = 1.2 m.
2. Bresenham  -> Lists the grid cells along that beam from est_pose to 1.2 m ahead.
3. Mapper     -> Marks UNKNOWN cells along the ray as FREE (0) and the hit cell as OCCUPIED (1).
4. Inflation  -> Expands that cell into a 3x3 C_obs safety buffer (soft rose).
5. A* Planner -> Sees a remaining waypoint now lies in C_obs; immediately replans around it
                 (HUD flashes REPLANNING).
6. Controller -> Turns the next waypoint into (v_x, omega), then (phi_dot_l, phi_dot_r).
7. Robot      -> Updates true pose (if collision-free) and drifted est_pose; next tick begins.
```

> **In short:** *Bresenham* stamps sensor beams into the grid; *inflation* adds body clearance; *A\** searches the inflated grid for a route; the *controller* turns the next waypoint into wheel speeds; the *robot model* updates true and estimated poses; and the *renderer* shows both side by side.

---

## Module Responsibility Summary

| File | Role | Key Output | Never Does |
| :--- | :--- | :--- | :--- |
| `src/config.py` | Shared SI constants, noise presets, palette | Read-only constants | Holds runtime state |
| `src/world.py` | Static walls, seeded obstacles, collisions, rays | `ranges`, `hit_points`, `bool` | Reads robot belief |
| `src/mapper.py` | 3-state grid $M^{\text{oc}}$, Bresenham, `3×3` inflation | Raw grid & $\mathcal{C}_{\text{obs}}$ grid | Reads true obstacles or `hit_points` |
| `src/planner.py` | 8-connected A* with Octile heuristic | Waypoints `[(x, y), ...]` or `None` | Imports `world.py` or reads truth |
| `src/controller.py` | Waypoint tracking & turn-in-place steering | `(phi_dot_l, phi_dot_r)` | Searches for paths or reads truth |
| `src/kinematics.py` | Differential-drive FK/IK & angle wrapping | Pose deltas & scaled wheel rates | Holds state or touches world |
| `src/robot.py` | True pose, encoder noise/bias, dead reckoning | `true_pose`, `est_pose`, `moved` | Plans routes or casts rays |
| `src/renderer.py` | Split-screen Pygame view & telemetry HUD | Window frame | Modifies simulation state |
| `src/main.py` | 20 Hz Sense–Plan–Act loop, CLI & hotkeys | Orchestrates all modules | Leaks ground truth into belief |

## Configuration

Simulation timing, robot geometry, sensor limits, encoder noise presets, planner costs, controller gains, and display colors can all be adjusted in `src/config.py`.
