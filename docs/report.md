# Design, Implementation, and Evaluation of an Autonomous Differential-Drive Mobile Robot Simulator

**Collective Robotics (Project CP) — Winter Semester 2026/27**  
**Institution:** Vietnamese-German University (VGU)  
**Lecturer / TA:** Prof. Dr. Javad Ghofrani / Tran Hai Duong  
**Contributors:** Nguyen Ngoc Binh Son - 10423100, Tram Dinh Khoa - 10423059  
**Repository:** `collective-robot-capstone` (Python 3.13, NumPy, Pygame, `heapq`)

---

## Abstract

This report presents the design, mathematical formulation, software architecture, and experimental evaluation of a 2D autonomous delivery robot built from scratch without external robotics, path-planning, or SLAM libraries. Operating as a fixed **20 Hz** ($\Delta t = 0.05\text{ s}$) Sense–Plan–Act loop on a $12.0\text{ m} \times 8.0\text{ m}$ arena, the system integrates:

- a Type $(2, 0)$ differential-drive kinematic model (**R1**),
- noisy and biased wheel-encoder dead reckoning (**R2**),
- a 36-beam active rangefinder paired with an integer-Bresenham 3-state occupancy grid $M^{oc}$ and $3 \times 3$ Chebyshev configuration-space inflation (**R3**), and
- an 8-connected A\* graph planner with immediate online replanning and proportional waypoint tracking (**R4**).

Strict architectural separation guarantees that ground-truth geometry never crosses into the robot's belief modules. Benchmarks on **Seed 36** across three encoder-noise regimes demonstrate exact navigation under `OFF` noise ($18.55\text{ s}$, $0.00\text{ m}$ error), resilient online replanning under `LOW` noise ($18.40\text{ s}$, $0.27\text{ m}$ error, 7 replans), and a reproducible belief-driven halt (`NO PATH`) under `HIGH` noise ($11.30\text{ s}$, $1.64\text{ m}$ position error, $43.8^\circ$ heading error), illustrating why closed-loop localization is essential for long-horizon autonomy.

**Keywords:** *Autonomous Mobile Robots, Differential-Drive Kinematics, Odometry Drift, 2D Occupancy Grid, Bresenham's Line Algorithm, Configuration Space, A\* Path Planning, Sense–Plan–Act Architecture.*

---

## 1. Introduction and Problem Formulation

Autonomous indoor delivery requires a mobile platform to navigate from a known start pose $`P_s = (1.0, 1.0, 0.0)`$ to a goal pose $`P_g = (10.8, 6.8, 0.0)`$ inside a building whose static walls are known *a priori*, while interior obstacles are unknown and placed randomly from a deterministic seed [1]. Following Project CP specifications [1], the simulator must solve four coupled sub-problems strictly in SI units (`m`, `s`, `rad`) without third-party navigation frameworks:

- **R1 — Locomotion & Kinematics:** Move the platform solely via two wheel angular velocities using differential-drive forward and inverse kinematics.
- **R2 — Proprioceptive Localization:** Estimate pose $\hat{p}$ from simulated noisy/biased wheel encoders while planning and steering exclusively on $\hat{p}$.
- **R3 — Exteroceptive Mapping:** Maintain a 3-state occupancy grid (`unknown`, `free`, `occupied`) initialized from static walls and updated from simulated rangefinder rays.
- **R4 — Planning & Replanning:** Plan collision-free paths on the robot's belief grid and replan immediately whenever newly observed obstacles invalidate the active route.

---

## 2. System Architecture and Lecture-to-Implementation Correlation

### 2.1 Sense–Plan–Act Control Loop and Isolation Boundaries

Each unpaused simulation tick in `main()` ([`src/main.py`](../src/main.py)) executes the canonical four-stage **Sense–Plan–Act** (*See–Think–Act*) architecture (**Fig. 1**) [3, Slide 3; 8, Slides 9–11], realized across our modules with strict belief–truth isolation in **Fig. 2**.

![Canonical Sense-Plan-Act Cycle from course lectures](https://raw.githubusercontent.com/SoneNguyen/collective-robot-capstone/image/images/lectures/lec_sense_plan_act.png)

**Fig. 1.** Reference Sense–Plan–Act (See–Think–Act) architecture [3, Slide 3], showing Perception, Localization / Map Building, Cognition / Path Planning, and Motion Control interacting with the Real World Environment.

```mermaid
flowchart TD
    subgraph T["Ground Truth — src/world.py"]
        W["Walls & Seeded Obstacles"]
        S["1. SENSE: cast_rays(true_pose)"]
        W --> S
    end

    subgraph B["Robot Belief — Zero Ground-Truth Access"]
        M["2. MAP: update(est_pose, ranges)<br/>+ 3x3 C_obs inflation"]
        P["3. PLAN: A* plan_path()<br/>if empty or hits C_obs"]
        C["4. ACT: compute_control(est_pose)"]
        M -- "inflated C_obs" --> P
        P -- "waypoints P" --> C
    end

    R["Robot Plant — src/robot.py<br/>FK true_pose + noisy encoders → est_pose"]
    V["Renderer — src/renderer.py<br/>Read-only split-screen view"]

    S -- "ranges (36 floats only)" --> M
    C -- "(phi_dot_l, phi_dot_r)" --> R
    W -. "check_collision() bump" .-> R
    R -- "true_pose & est_pose" --> V
    W -. "left panel + rays" .-> V
    M -. "right panel M_oc & C_obs" .-> V
```

**Fig. 2.** Realization of Fig. 1 in [`src/main.py`](../src/main.py) with strict belief–truth isolation. Ground-truth coordinates never enter `mapper.py`, `planner.py`, or `controller.py`.

Three isolation invariants enforce scientific validity [1]:

1. **No ground-truth leakage:** `src/mapper.py`, `src/planner.py`, and `src/controller.py` never import `src/world.py` and never read `true_pose`, random obstacles, or ray `hit_points`.
2. **Unit and rendering isolation:** All simulation modules operate purely in SI units; pixel constants (`PIXELS_PER_METER`, `*_PX`) in [`src/config.py`](../src/config.py) are imported exclusively by the read-only visualizer [`src/renderer.py`](../src/renderer.py).
3. **Physical contact boundary:** The only physical feedback from `world.check_collision()` is a boolean contact flag (`moved = False` in `Robot.step()`), modeled as a passive exteroceptive tactile bumper [4, Slide 15] that latches `STUCK` after `MAX_STUCK_TICKS = 15` contacts without exposing obstacle geometry.

### 2.2 Direct Lecture-to-Implementation Correlation

**Table I** maps every theoretical concept from the course curriculum directly to its capstone requirement, source module, and implementation symbol.

*Table I. Direct correlation between lecture theory, Project CP requirements, and repository implementation.*

| Theoretical Concept | Citation | Req. | Source Module & Function | Implementation Detail |
| :--- | :--- | :---: | :--- | :--- |
| Sense–Plan–Act & High/Low Control | [3, Slide 3; 8, Slides 9–11] | R1–R4 | [`src/main.py`](../src/main.py) `main()` | Fixed 20 Hz loop (`Sense → Map → Plan → Act → Render`) |
| Type (2, 0) Mobility & Non-Holonomy | [2, Slides 17–18, 25; 3, Slides 34–38] | R1 | [`src/config.py`](../src/config.py), [`src/kinematics.py`](../src/kinematics.py) | δ<sub>m</sub> = 2, δ<sub>s</sub> = 0, δ<sub>M</sub> = 2; fixed standard wheels (<i>v<sub>y</sub></i> = 0) |
| Forward/Inverse Kinematics & ICR | [3, Slides 13–20, 33] | R1 | [`src/kinematics.py`](../src/kinematics.py) `forward_kinematics()`, `inverse_kinematics()` | <i>R</i>(θ)<sup>T</sup> transform, Euler step, proportional ICR-preserving scaling |
| Active Proprioceptive Encoders & Error | [4, Slides 14–16, 34–35] | R2 | [`src/robot.py`](../src/robot.py) `error_wheel_rates()`, `step()` | Bias <i>b<sub>i</sub></i> + <i>N</i>(0, (σ<sub>rel</sub> &#124;φ̇&#124;)<sup>2</sup>); wheel slip on collision |
| Passive Exteroceptive Bumper | [4, Slide 15, Table 5.1] | R2 | [`src/main.py`](../src/main.py) `stuck_ticks` / `is_stuck` | Latches `STUCK` after 15 rejected contact steps |
| Relative Positioning & Bayes Prediction | [7, Slides 20, 23–25; 8, Slides 12, 15–17, 24] | R2 | [`src/robot.py`](../src/robot.py) `update_odometry()` | Uncorrected prediction bel̄(<i>x<sub>t</sub></i>) ⇒ unbounded drift |
| Active Exteroceptive 2D Rangefinder | [4, Slides 15, 23, 33] | R3 | [`src/world.py`](../src/world.py) `cast_rays()` | 36 beams, 360°, <i>s</i><sub>max</sub> = 3.0 m, 0.02 m march |
| Metric 2D Occupancy Grid <i>M<sup>oc</sup></i> | [4, Slide 30; 5, Slides 13, 18–20, 24, 27] | R3 | [`src/mapper.py`](../src/mapper.py) `OccupancyMapper` | (60, 40, 0.20, 0, 0, <i>OC</i>), 3 discrete states, static-wall prior |
| C-Space <i>C</i><sub>free</sub> = <i>C</i> \ <i>C</i><sub>obs</sub> | [6, Slides 12–14] | R3, R4 | [`src/mapper.py`](../src/mapper.py) `inflate()` | Vectorized 3×3 Chebyshev dilation (⌈<i>R</i><sub>robot</sub> / <i>r</i><sub>cell</sub>⌉ = 1) |
| Deterministic A\* Search (Sound/Complete) | [6, Slides 13, 16–18, 30] | R4 | [`src/planner.py`](../src/planner.py) `plan_path()`, `_heuristic()` | 8-connected `heapq` A\*, Octile <i>h</i>(<i>n</i>), no corner-cutting |
| Online Replanning & Motion Execution | [6, Slides 33, 38] | R4 | [`src/main.py`](../src/main.py) `path_intersects_c_obs()`, [`src/controller.py`](../src/controller.py) | Zero-cooldown replanning; proportional (P) waypoint tracking |
| Closed-Loop Localization (EKF / MCL) | [7, Slides 26, 35–38; 8, Slides 26–49] | Outlook | Sections 3.2 & 5 | Landmark EKF / Likelihood-Field Particle Filter to bound drift |

---

## 3. Methodology

### 3.1 Locomotion and Differential-Drive Kinematics (R1)

The simulated base is a **Type (2, 0) differential-drive robot** ($`\delta_m = 2`$, $`\delta_s = 0`$, $`\delta_M = 2`$) equipped with two fixed standard wheels of radius $r = 0.05\text{ m}$ spaced by wheelbase $2l = 0.30\text{ m}$ ($l = 0.15\text{ m}$) within a circular footprint $`R_{\text{robot}} = 0.20\text{ m}`$ (**Fig. 3**) [2, Slides 17–18, 25; 3, Slides 34–37; 9]. Fixed standard wheels impose a non-integrable (non-holonomic) lateral sliding constraint $`v_y = 0`$ in body frame $R$ [3, Slides 17, 25, 38].

![Basic Types of Wheeled Mobile Robots showing Type (2,0) Differential Drive](https://raw.githubusercontent.com/SoneNguyen/collective-robot-capstone/image/images/lectures/lec2_robot_types.png)

**Fig. 3.** Wheeled mobile robot taxonomy [3, Slide 37]. Our platform corresponds to the Type (2, 0) Differential base ($`\delta_M = 2`$, $`\delta_m = 2`$, $`\delta_s = 0`$): two fixed wheels on a common axis, zero steering wheels.

Using wheel 1 = right ($`\dot{\varphi}_r`$) and wheel 2 = left ($`\dot{\varphi}_l`$), `forward_kinematics()` ([`src/kinematics.py`](../src/kinematics.py)) implements the reference model in **Fig. 4**, mapping local body velocity ${}^{R}\dot{p}$ into global inertial frame ${}^{I}\dot{p}$ via $R(\theta)^T$ [3, Slides 14, 17–20]:

```math
\begin{aligned}
{}^{R}\dot{p}
&= \begin{pmatrix} v_x \\ v_y \\ \omega \end{pmatrix}
 = \begin{pmatrix}
     \dfrac{r(\dot{\varphi}_r + \dot{\varphi}_l)}{2} \\[6pt]
     0 \\[4pt]
     \dfrac{r(\dot{\varphi}_r - \dot{\varphi}_l)}{2l}
   \end{pmatrix} \\[10pt]
{}^{I}\dot{p}
&= R(\theta)^{T} \, {}^{R}\dot{p}
 = \begin{pmatrix}
     \cos\theta & -\sin\theta & 0 \\
     \sin\theta &  \cos\theta & 0 \\
     0          &  0          & 1
   \end{pmatrix}
   \begin{pmatrix} v_x \\ 0 \\ \omega \end{pmatrix}
\end{aligned}
```

**Eq. (1).** Differential-drive forward kinematics in robot frame $R$ and inertial frame $I$.

![Differential-Drive Forward Kinematics Model from Lecture 2](https://raw.githubusercontent.com/SoneNguyen/collective-robot-capstone/image/images/lectures/lec2_forward_kinematics.png)

**Fig. 4.** Differential-drive forward kinematics model in body frame $R$ and inertial frame $I$ [3, Slide 20], directly implemented in `forward_kinematics()` (`src/kinematics.py`).

Each timestep integrates one Euler step ($`x_{t+1} = x_t + v_x \cos\theta_t \, \Delta t`$, $`y_{t+1} = y_t + v_x \sin\theta_t \, \Delta t`$) and wraps heading $`\theta_{t+1} = \text{wrap}(\theta_t + \omega \Delta t) \in [-\pi, \pi)`$ via `wrap_angle()`. Two limiting regimes follow directly from **Eq. (1)** [3, Slides 17, 19, 33]:

- **Straight-line translation** ($`\dot{\varphi}_r = \dot{\varphi}_l = \dot{\varphi}`$): $\omega = 0$ and $`v_x = r\dot{\varphi}`$, placing the Instantaneous Center of Rotation (ICR) at $\infty$.
- **In-place rotation** ($`\dot{\varphi}_r = -\dot{\varphi}_l = \dot{\varphi}`$): $`v_x = 0`$ and $\omega = r\dot{\varphi} / l$, placing the ICR at the axle midpoint $P$ ($D = 0$).

For actuation, `inverse_kinematics()` solves **Eq. (1)** for wheel speeds [3, Slide 13]:

```math
\dot{\varphi}_l = \frac{v_x - \omega l}{r},
\qquad
\dot{\varphi}_r = \frac{v_x + \omega l}{r}
```

**Eq. (2).** Differential-drive inverse kinematics mapping body commands $`(v_x, \omega)`$ to wheel angular speeds.

At $`\dot{\varphi}_{\max} = 20.0\text{ rad/s}`$, maximum platform speeds are $`v_{\max} = 1.0\text{ m/s}`$ and $`\omega_{\max} = 6.67\text{ rad/s}`$. Whenever $`\max(\lvert\dot{\varphi}_l\rvert, \lvert\dot{\varphi}_r\rvert) > \dot{\varphi}_{\max}`$, both speeds are scaled uniformly by $`\dot{\varphi}_{\max} / \max(\lvert\dot{\varphi}_l\rvert, \lvert\dot{\varphi}_r\rvert)`$, preserving the ratio $`\dot{\varphi}_r / \dot{\varphi}_l`$ and therefore the ICR turning radius $`D = l \cdot (r\dot{\varphi}_r + r\dot{\varphi}_l) / (r\dot{\varphi}_r - r\dot{\varphi}_l)`$ [3, Slide 19].

### 3.2 Proprioceptive Sensing and Odometry Drift (R2)

In the robotic sensor classification matrix (**Fig. 5**) [4, Slides 14–16, Table 5.1; 10], optical/magnetic wheel encoders are **active proprioceptive (`PC / A`)** sensors, the 2D laser rangefinder is an **active exteroceptive (`EC / A`)** sensor, and the contact switch (`stuck_ticks` / `is_stuck`) is a **passive exteroceptive (`EC / P`)** tactile sensor.

![Sensor classification Table 5.1 from Lecture 3](https://raw.githubusercontent.com/SoneNguyen/collective-robot-capstone/image/images/lectures/lec3_sensor_table.png)

**Fig. 5.** Sensor taxonomy by sensing objective (`PC` proprioceptive vs. `EC` exteroceptive) and acquisition method (`A` active vs. `P` passive) [4, Slide 15; 10].

`Robot.error_wheel_rates()` ([`src/robot.py`](../src/robot.py)) models both systematic error (constant bias $`b_i`$) and random error (speed-proportional Gaussian noise) [4, Slides 34–35]:

```math
\tilde{\dot{\varphi}}_i = \dot{\varphi}_{i,\text{true}} + \epsilon_i,
\qquad
\epsilon_i \sim \mathcal{N}\!\left(b_i,\; (\sigma_{\text{rel}} \lvert \dot{\varphi}_{i,\text{true}} \rvert)^2\right),
\qquad
i \in \{l, r\}
```

**Eq. (3).** Wheel-encoder measurement error combining constant bias and relative Gaussian noise.

A dedicated generator `np.random.default_rng(seed + 1000)` decouples encoder noise from world obstacle seeding. Commanded zero-speed wheels (`0.0 rad/s`) suppress $`\epsilon_i`$ to `0.0` so bias cannot cause stationary pose creep. During physical contact (`world.check_collision() == True`), `Robot.step()` holds `true_pose` fixed while `update_odometry()` still integrates $`(\tilde{\dot{\varphi}}_l, \tilde{\dot{\varphi}}_r)`$, faithfully reproducing wheel slip.

Wheel odometry is a **relative positioning** technique (**Fig. 6**) [8, Slides 12, 15–17, 24]. In recursive Bayes filtering terms (**Fig. 7**), `update_odometry()` executes only the **control update (prediction)** $`\overline{\text{bel}}(x_t)`$ — which monotonically increases pose uncertainty — without an exteroceptive **measurement update (correction)** $`\text{bel}(x_t)`$ [7, Slides 20, 23–25]. Because orientation errors $\Delta\theta$ rotate every subsequent forward translation, drift grows unboundedly with distance travelled and turns [8, Slides 17, 24].

![Relative Positioning / Differential-Drive Odometry from Lecture 7](https://raw.githubusercontent.com/SoneNguyen/collective-robot-capstone/image/images/lectures/lec7_odometry.png)

**Fig. 6.** Relative positioning via differential-drive wheel odometry [8, Slide 16]. Orientation errors $\Delta\vartheta$ compound through $`\cos\vartheta_{k-1}`$ and $`\sin\vartheta_{k-1}`$ at every subsequent step.

![Recursive State Estimation Using a Bayes Filter from Lecture 6](https://raw.githubusercontent.com/SoneNguyen/collective-robot-capstone/image/images/lectures/lec6_bayes_filter.png)

**Fig. 7.** Recursive Bayes filter prediction and correction steps [7, Slide 24]. Pure odometry performs only the top prediction equation, leaving pose uncertainty unbounded.

### 3.3 Exteroceptive Sensing and 2D Occupancy Grid Mapping (R3)

`World.cast_rays()` ([`src/world.py`](../src/world.py)) models an **active exteroceptive (`EC / A`)** 2D lidar with range $[0.0, 3.0]\text{ m}$, 36 beams spanning $360^\circ$ ($\Delta\phi = 10^\circ$), $0.02\text{ m}$ ray-marching resolution, and $20\text{ Hz}$ sampling rate [4, Slides 15, 23, 33]. Random obstacles (`10–18` rectangles) are generated deterministically with $0.65\text{ m}$ wall/obstacle clearance padding and a $1.0\text{ m}$ start/goal buffer.

The belief map follows the discrete metric **2D occupancy grid** formalism (**Fig. 8**) [5, Slides 13, 18–20, 24, 27]:

```math
M^{oc} = (w, h, r_{\text{cell}}, o_x, o_y, OC) = (60, 40, 0.20, 0.0, 0.0, OC)
```

**Eq. (4).** Formal definition of the simulator's 2D metric occupancy grid.

![Metric Maps: 2D Occupancy Grid definition from Lecture 4](https://raw.githubusercontent.com/SoneNguyen/collective-robot-capstone/image/images/lectures/lec4_occupancy_grid.png)

**Fig. 8.** Formal definition of a metric 2D occupancy grid $`M^{oc} = (w, h, r, o_x, o_y, OC)`$ [5, Slide 27], instantiated in `OccupancyMapper` (`src/mapper.py`) with three discrete states.

Cells take three discrete states (`CELL_UNKNOWN = -1`, `CELL_FREE = 0`, `CELL_OCCUPIED = 1`), rendered in gray, white, and black [4, Slide 30]. `OccupancyMapper` ([`src/mapper.py`](../src/mapper.py)) is initialized from `world.get_wall_grid()`, providing static building walls as a global prior while leaving all interior obstacles unknown [5, Slide 20].

Crucially, `OccupancyMapper.update(pose, ranges)` consumes **only** $\hat{p} = (\hat{x}, \hat{y}, \hat{\theta})$ and the 36 scalar distances `ranges` (never `hit_points`), projecting each endpoint strictly in the believed frame:

```math
x_{\text{end}} = \hat{x} + d_i \cos(\hat{\theta} + \phi_i),
\qquad
y_{\text{end}} = \hat{y} + d_i \sin(\hat{\theta} + \phi_i)
```

**Eq. (5).** Range-beam endpoint projection in the robot's estimated coordinate frame.

`OccupancyMapper.bresenham(r0, c0, r1, c1)` traverses all 8-connected cells between $\hat{p}$ and $`(x_{\text{end}}, y_{\text{end}})`$ using integer-only arithmetic across all octants. Updates execute in two phases: all free-cell traces carve `CELL_UNKNOWN → CELL_FREE` first, and hit endpoints ($`d_i < s_{\max} - 10^{-6}`$) are stamped `CELL_OCCUPIED` afterward so neighboring beams within one scan cannot cancel detected hits.

**C-Space Inflation (`OccupancyMapper.inflate()`):** To account for the robot's physical radius $`R_{\text{robot}} = 0.20\text{ m}`$ at $`r_{\text{cell}} = 0.20\text{ m}`$ (`INFLATION_CELLS = 1`), occupied cells are dilated via vectorized `np.pad` slicing over all 9 offsets of a **3×3 square (Chebyshev) kernel** ($\max(\lvert dr \rvert, \lvert dc \rvert) \le 1$). A Euclidean disk filter ($dr^2 + dc^2 \le 1$) omits diagonal neighbors $(\pm 1, \pm 1)$ whose centers sit only $`\sqrt{0.10^2 + 0.10^2} \approx 0.141\text{ m} < R_{\text{robot}}`$ from an obstacle corner, permitting corner clipping.

### 3.4 Configuration-Space Planning, Replanning, and Control (R4)

Because the robot's footprint is circular, planar C-space $q = (x, y, \theta)$ reduces to 2D free space $`\mathcal{C}_{\text{free}} = \mathcal{C} \setminus \mathcal{C}_{\text{obs}}`$ (**Fig. 9**) [6, Slides 12, 14]. Deterministic graph search (`plan_path()` in [`src/planner.py`](../src/planner.py)) was chosen over potential fields to avoid local minima and guarantee completeness (**Fig. 10**) [6, Slides 16–18, 30].

![Configuration Space definition from Lecture 5](https://raw.githubusercontent.com/SoneNguyen/collective-robot-capstone/image/images/lectures/lec5_cspace.png)

**Fig. 9.** Configuration space formulation $`\mathcal{C}_{\text{obs}} = \{q \in \mathcal{C} : \mathcal{A}(q) \cap \mathcal{O} \neq \emptyset\}`$ and $`\mathcal{C}_{\text{free}} = \mathcal{C} \setminus \mathcal{C}_{\text{obs}}`$ [6, Slide 14], realized via `OccupancyMapper.inflate()`.

![Deterministic Graph Search Algorithms from Lecture 5](https://raw.githubusercontent.com/SoneNguyen/collective-robot-capstone/image/images/lectures/lec5_astar.png)

**Fig. 10.** Deterministic graph search algorithms [6, Slide 18]. `plan_path()` implements A\* with $f(n) = g(n) + h(n)$ and an admissible, consistent Octile heuristic.

Using Python's `heapq`, A\* minimizes $f(n) = g(n) + h(n)$ over 8-connected cells:

- **Heuristic:** Admissible, consistent Octile distance $h(a, b) = \max(\lvert \Delta r \rvert, \lvert \Delta c \rvert) + (\sqrt{2} - 1)\min(\lvert \Delta r \rvert, \lvert \Delta c \rvert)$, matching orthogonal (`1.0`) and diagonal ($\sqrt{2}$) step costs.
- **Optimistic exploration:** Both `CELL_FREE` and `CELL_UNKNOWN` are traversable, with `UNKNOWN_CELL_COST = 1.05` preferring known-free corridors while enabling exploration toward $`P_g`$.
- **Strict no-corner-cutting:** Diagonal move $(dr, dc)$ is rejected if either adjacent cardinal cell $(r + dr, c)$ or $(r, c + dc)$ is `CELL_OCCUPIED`.
- **Soundness & completeness [6, Slide 13]:** Endpoint and neighbor guards (`_in_bounds()`, `!= CELL_OCCUPIED`) guarantee every returned waypoint sequence $`\mathcal{P} = (P_s, P_1, \dots, P_n, P_g)`$ lies strictly in $`\mathcal{C}_{\text{free}}`$ (*sound*); exhausting `open_heap` on the finite 2,400-cell graph returns `None` (*complete*).

**Online Replanning & Proportional Control:** To react to unknown obstacles within the $50\text{ ms}$ frame budget [6, Slides 33, 38], `path_intersects_c_obs()` ([`src/main.py`](../src/main.py)) checks every remaining waypoint `path[start_idx:]` against $`\mathcal{C}_{\text{obs}}`$ on every tick and invokes `plan_path()` immediately with zero cooldown (`REPLANNING`), or halts safely (`NO PATH`) if `None` is returned.

Path execution in `Controller.compute_control()` ([`src/controller.py`](../src/controller.py)) is a **Proportional (P) controller** (not PID — no integral or derivative terms):

1. Advance `waypoint_idx` when within `WAYPOINT_TOLERANCE = 0.15 m`; halt within `GOAL_TOLERANCE = 0.20 m` of `path[-1]`.
2. Compute wrapped heading error $`\alpha = \text{wrap}(\text{atan2}(y_w - \hat{y}, x_w - \hat{x}) - \hat{\theta})`$ and distance $d$.
3. Command $`\omega = k_\omega \alpha`$ (`KP_ANGULAR = 3.8`).
4. If $\lvert \alpha \rvert > 35^\circ$ (`TURN_IN_PLACE_THRESHOLD`), set $`v_x = 0`$ (turn in place); otherwise set $`v_x = \min(v_{\max}, k_v d)\cos(\alpha)`$ (`KP_LINEAR = 3.0`), then convert via **Eq. (2)**.
5. Halted states (`GOAL REACHED`, `NO PATH`, `STUCK`) skip `robot.step()` and freeze `elapsed_ticks` so trails and timers stop cleanly.

---

## 4. Experimental Evaluation and Failure Analysis

### 4.1 Parameter Tuning and Benchmark Setup

Tuning proportional gains from initial baseline values (`KP_LINEAR = 1.2`, `KP_ANGULAR = 2.0`) to (`KP_LINEAR = 3.0`, `KP_ANGULAR = 3.8`) alongside `0.65 m` obstacle spacing reduced Seed 36 navigation time from ~25–32 s to ~18.5 s without path overshoot. **Table II** reports reproducible benchmarks on Seed 36 across the three encoder-noise presets in [`src/config.py`](../src/config.py).

*Table II. Seed 36 quantitative navigation performance across encoder-noise presets (`main` branch).*

| Preset | σ<sub>rel</sub> | Bias (<i>b<sub>l</sub></i>, <i>b<sub>r</sub></i>) [rad/s] | Terminal Status | Time [s] | Pos Error [m] | Heading Error | True Dist to Goal | Replans |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`OFF`** | `0.000` | `(0.00, 0.00)` | `GOAL REACHED` | `18.55` | `0.00` | `0.0°` | `0.03 m` | `4` |
| **`LOW`** *(default)* | `0.015` | `(0.00, 0.00)` | `GOAL REACHED` | `18.40` | `0.27` | `0.9°` | `0.26 m` | `7` |
| **`HIGH`** | `0.080` | `(+0.15, -0.15)` | `NO PATH` | `11.30` | `1.64` | `43.8°` | `7.03 m` | `11` |

### 4.2 Visual Evaluation (Seed 36)

**Fig. 11** captures the `LOW` run mid-navigation right at Replan #4 (`t = 4.6 s`), showing all three occupancy states (gray unknown, white Bresenham-carved free, dark slate occupied), square $3 \times 3$ pink $`\mathcal{C}_{\text{obs}}`$ margins, active lidar beams, and an optimistic A\* route passing through an obstacle near the top-right that has not yet entered the `3.0 m` sensor range. **Figs. 12–14** show the terminal states for `OFF`, `LOW`, and `HIGH`.

![Seed 36 LOW mid-run REPLANNING frame at 4.6 s](https://raw.githubusercontent.com/SoneNguyen/collective-robot-capstone/image/images/seed36_low_replan.png)

**Fig. 11.** Mid-run online replanning on Seed 36 (`LOW`, `t = 4.6 s`, Replan #4). Left: ground-truth world and rays. Right: robot belief map $M^{oc}$, inflated $`\mathcal{C}_{\text{obs}}`$ (soft rose), and replanned A\* path (violet).

![Seed 36 OFF final frame](https://raw.githubusercontent.com/SoneNguyen/collective-robot-capstone/image/images/seed36_off.png)

**Fig. 12.** Seed 36 `OFF` terminal state (`18.6 s`, `0.00 m` error, `GOAL REACHED`): exact pose alignment and crisp obstacle contours.

![Seed 36 LOW final frame](https://raw.githubusercontent.com/SoneNguyen/collective-robot-capstone/image/images/seed36_low.png)

**Fig. 13.** Seed 36 `LOW` terminal state (`18.4 s`, `0.27 m` error, 7 replans, `GOAL REACHED`): minor belief–truth offset at goal with slight wall thickening.

![Seed 36 HIGH final frame](https://raw.githubusercontent.com/SoneNguyen/collective-robot-capstone/image/images/seed36_high.png)

**Fig. 14.** Seed 36 `HIGH` terminal state (`11.3 s`, `1.64 m` position error, `43.8°` heading error, `NO PATH`): drifted obstacle stamps enclose the robot's believed pocket while the true robot sits in open space.

### 4.3 Failure Analysis: Belief vs. Action Under `HIGH` Noise

Under `--noise HIGH`, the opposite-sign encoder bias ($`b_l = +0.15\text{ rad/s}`$, $`b_r = -0.15\text{ rad/s}`$) introduces a steady clockwise angular-rate error $`\Delta\omega = r(b_r - b_l) / (2l) = -0.05\text{ rad/s}`$ compounded by 8% random wheel noise [4, Slide 35; 8, Slide 17].

- **Ground truth (`t = 11.30 s`):** The physical robot (blue circle, **Fig. 14**, left) has passed the first doorway cleanly and sits in wide-open space at $(5.98, 1.69, +0.33\text{ rad})$.
- **Robot belief:** Dead reckoning has drifted to $(4.86, 0.50, -0.43\text{ rad})$ ($1.64\text{ m}$ position error, $43.8^\circ$ heading error). Because `OccupancyMapper.update()` projects ranges strictly from $\hat{p}$, obstacles ahead are stamped rotated and shifted southward into $M^{oc}$ (**Fig. 14**, right). Combined with the static-wall prior and $3 \times 3$ $`\mathcal{C}_{\text{obs}}`$ inflation, these ghost obstacles seal off the robot's believed pocket around `start_cell = (2, 24)` (`CELL_FREE`), disconnecting it from `goal_cell = (34, 54)`.
- **Logical action:** A\* exhausts its open heap and returns `None`; `main.py` immediately clears `controller.path`, halts wheel commands, freezes the elapsed timer, and flags `NO PATH`. The failure is therefore a direct, provably consistent consequence of uncorrected relative positioning under strict belief–truth separation.

### 4.4 Engineering Trade-Offs Observed During Development

1. **Monotonic vs. Overwrite Occupancy Updates (Seed 7 Chatter Fix):** An earlier overwrite rule (`not static_wall → CELL_FREE`) exhibited severe corridor flickering on tight gaps (e.g., Seed 7): continuous rays in `world.cast_rays()` skimming 2 cm past an obstacle corner missed the rectangle yet stepped through its discrete `0.20 m` grid cell in `bresenham()`, erasing it to `CELL_FREE` and oscillating A\* $180^\circ$ every tick. Restricting carving to `CELL_UNKNOWN → CELL_FREE` eliminated chatter while retaining the 3-state grid $M^{oc}$ (**Table III**), at the documented cost of retaining drift ghosts — motivating probabilistic log-odds grids in real deployments [5, Slides 19, 27].
2. **Chebyshev vs. Euclidean C-Space Inflation:** Switching `inflate()` from a disk kernel ($dr^2 + dc^2 \le 1$, `+` shape) to a $3 \times 3$ square kernel closed the $0.141\text{ m} < 0.20\text{ m}$ diagonal-corner gap and prevented corner-clipping collisions.

*Table III. Trade-off comparison of occupancy grid update policies.*

| Update Policy | Narrow-Corridor Stability | Erases Drift Ghosts? | Representation |
| :--- | :--- | :--- | :--- |
| Overwrite binary (`!= wall → FREE`) | Low (ray-aliasing chatter) | Yes | Discrete 3-state |
| **Monotonic 3-state (implemented)** (`UNKNOWN → FREE`) | **High (zero flicker)** | No | Discrete 3-state <i>M<sup>oc</sup></i> |
| Probabilistic log-odds (<i>l<sub>t</sub></i> = <i>l</i><sub><i>t</i>−1</sub> + <i>l</i><sub>obs</sub>) | High (threshold hysteresis) | Yes | Continuous float grid |

---

## 5. Conclusion, Reproducibility, and Future Work

All four capstone requirements (**R1–R4**) and architectural isolation rules [1] were implemented from scratch, verified by 60 unit tests across all modules, and validated experimentally on Seed 36. The primary limitation of pure wheel odometry — unbounded heading-dominated drift under `HIGH` noise — directly motivates future integration of an **Extended Kalman Filter (EKF)** (**Fig. 15**) [7, Slides 35–38] or **Particle Filter (MCL)** with Likelihood-Field scan matching [8, Slides 43–48] alongside a probabilistic log-odds occupancy grid.

![Linear vs Extended Kalman Filter equations from Lecture 6](https://raw.githubusercontent.com/SoneNguyen/collective-robot-capstone/image/images/lectures/lec6_ekf_comparison.png)

**Fig. 15.** Linear vs. Extended Kalman Filter (EKF) equations [7, Slide 38]: adding a landmark measurement update $`K_t (z_t - h(\bar{\mu}_t))`$ bounds the odometry drift observed in Fig. 14.

### Reproducibility & Demo Controls

```bash
uv sync
uv run python -m src.main --seed 36 --noise off
uv run python -m src.main --seed 36 --noise low
uv run python -m src.main --seed 36 --noise high

# Automated test suite (tests/ is local/gitignored)
uv run python -m unittest discover -s tests -v
uv run python -m tests.test_planner
```

**Live Demo Hotkeys:** `Space` (pause/resume), `.` (single-step 1 tick while paused), `N` (cycle `OFF` → `LOW` → `HIGH` and restart), `R` (full reset to $`P_s`$, wall prior, and zero timer).

---

## 6. References

1. J. Ghofrani and T. H. Duong, *Project CP — Capstone: Build an Autonomous Robot from Scratch*, Course Specification, Collective Robotics, Vietnamese-German University (VGU), Winter Semester 2026/27.
2. J. Ghofrani, *Lecture 1: Locomotion in Autonomous Mobile Robots (AMR)*, Collective Robotics Lecture Slides, VGU, Winter Semester 2026/27.
3. J. Ghofrani, *Lecture 2: Kinematics of Autonomous Mobile Robots (AMR)*, Collective Robotics Lecture Slides, VGU, Winter Semester 2026/27.
4. J. Ghofrani, *Lecture 3: Perception in Mobile Robots*, Collective Robotics Lecture Slides, VGU, Winter Semester 2026/27.
5. J. Ghofrani, *Lecture 4: Environment Representations in Autonomous Mobile Robots (AMR)*, Collective Robotics Lecture Slides, VGU, Winter Semester 2026/27.
6. J. Ghofrani, *Lecture 5: Path Planning in Autonomous Mobile Robots (AMR)*, Collective Robotics Lecture Slides, VGU, Winter Semester 2026/27.
7. J. Ghofrani, *Lecture 6: Localization Using Kalman Filter in Autonomous Mobile Robots (AMR)*, Collective Robotics Lecture Slides, VGU, Winter Semester 2026/27.
8. J. Ghofrani (with slides from E. Prassler and F. Bieber), *Lecture 7: Localization — Relative & Absolute Positioning, Landmarks, and Markov Localization / Particle Filters*, Robots and Autonomous Systems / Collective Robotics Lecture Slides, Hochschule Bonn-Rhein-Sieg & VGU, Winter Semester 2026/27.
9. R. Siegwart, I. R. Nourbakhsh, and D. Scaramuzza, *Introduction to Autonomous Mobile Robots*, 2nd ed. Cambridge, MA, USA: MIT Press, 2011.
10. B. Siciliano and O. Khatib, Eds., *Springer Handbook of Robotics*, 2nd ed. Cham, Switzerland: Springer, 2016.
