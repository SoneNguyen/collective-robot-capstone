# Collective Robot Capstone

A 2D autonomous differential-drive robot simulator built from scratch in Python (`numpy`, `pygame`, `heapq`), implementing a 20 Hz **Sense–Plan–Act** loop with noisy wheel odometry, 36-ray rangefinding, Bresenham occupancy grid mapping, C-space inflation, A* path planning, and immediate online replanning.

> **Full Technical Report:** For mathematical derivations (R1–R4), lecture slide references, architecture diagrams, Seed 36 benchmarks, and failure analysis, see **[`docs/report.md`](docs/report.md)**.

---

## Setup

Requires Python >= 3.13 and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Quick Start

```bash
uv run python -m src.main --seed 36 --noise LOW
```

### CLI Options

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--seed <int>` | `36` | RNG seed for random obstacle layout and encoder noise |
| `--noise <OFF\|LOW\|HIGH>` | `LOW` | Wheel-encoder noise and bias preset (case-insensitive) |

**Encoder Noise Presets** (`src/config.py`):

| Preset | `sigma_rel` | `bias_left` [rad/s] | `bias_right` [rad/s] | Seed 36 Behavior |
| :--- | :---: | :---: | :---: | :--- |
| `OFF` | `0.000` | `0.00` | `0.00` | Exact tracking (`GOAL REACHED`, `0.00 m` err) |
| `LOW` | `0.015` | `0.00` | `0.00` | Minor drift with online replanning (`GOAL REACHED`) |
| `HIGH` | `0.080` | `+0.15` | `-0.15` | Reproducible drift failure (`NO PATH`) |

### Interactive Controls

- **`Space`**: Pause / resume simulation.
- **`.` (Period)**: Step forward exactly one Sense–Plan–Act tick while paused.
- **`N`**: Cycle encoder noise preset (`OFF` → `LOW` → `HIGH`) and restart.
- **`R`**: Reset robot to start pose, restore static-wall prior, reset timer, and re-plan.
- **Close window**: Quit simulation.

---

## Display & HUD Reference

- **Left panel (Ground Truth)**: Static walls (dark slate), random obstacles (red), goal (green), lidar rays (cyan), A* path (violet), true pose & trail (blue), estimated pose & trail (amber outline).
- **Right panel (Robot Belief $M^{oc}$)**: Free cells (off-white), unknown cells (gray), occupied cells (dark slate), inflated $\mathcal{C}_{\text{obs}}$ buffer (soft rose), active A* path (violet), and both poses.

| HUD Status | Meaning |
| :--- | :--- |
| `NAVIGATING` | Tracking active waypoints toward the goal |
| `REPLANNING` | Remaining waypoint entered $\mathcal{C}_{\text{obs}}$; A* replanned immediately |
| `GOAL REACHED` | Estimated pose reached the goal within `0.20 m` |
| `NO PATH` | Active path blocked with no collision-free detour; robot halted |
| `STUCK` | Tactile bumper latched after 15 collisions; press `R` to reset |
| `[PAUSED]` | Simulation paused via `Space` |

---

## Project Layout

| Path | Responsibility |
| :--- | :--- |
| [`docs/report.md`](docs/report.md) | Scientific technical report, lecture mappings, and Seed 36 evaluation |
| [`src/main.py`](src/main.py) | 20 Hz Sense–Plan–Act loop, CLI flags, and demo hotkeys |
| [`src/config.py`](src/config.py) | SI constants, noise presets, controller gains, and color palette |
| [`src/world.py`](src/world.py) | Ground-truth walls, seeded obstacles, collisions, and 36-ray lidar |
| [`src/kinematics.py`](src/kinematics.py) | Differential-drive forward/inverse kinematics and angle wrapping |
| [`src/robot.py`](src/robot.py) | True pose integration, noisy/biased encoders, and odometry belief |
| [`src/mapper.py`](src/mapper.py) | 3-state occupancy grid, Bresenham carving, and $3\times 3$ $\mathcal{C}_{\text{obs}}$ inflation |
| [`src/planner.py`](src/planner.py) | 8-connected A* planner with Octile heuristic and no corner-cutting |
| [`src/controller.py`](src/controller.py) | Proportional (P) waypoint controller with turn-in-place threshold |
| [`src/renderer.py`](src/renderer.py) | Read-only split-screen Pygame renderer and telemetry HUD |
