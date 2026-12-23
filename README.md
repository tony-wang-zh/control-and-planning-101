# Control & Planning Review — Spec Interview Prep

Each script stands on its own. **Read the docstring at the top first** (big idea, why it matters for AVs,
interview talking points), then skim the code and run it. Knobs you can change are the `CAPS` constants at the top.

```bash
.venv/bin/python 05_pid.py                         # opens plot windows
MPLBACKEND=Agg .venv/bin/python 05_pid.py          # headless: saves 05_pid.png instead
```

## Where everything fits in a self-driving stack

```
sensors -> perception -> prediction -> PLANNING ------------------------------> CONTROL -> actuators
                                       route (A*/Dijkstra on road graph)         lateral: pure pursuit / Stanley / LQR / MPC
                                       behavior (lane change? yield?)            longitudinal: PID + feedforward / MPC
                                       path (lattice, Hybrid A*, smoothing)
                                       speed profile (time parameterization)
             all of it uses: coordinate transforms (01) + vehicle model (04)
```

## Suggested order (★ = highest priority for an AV control/planning role)

| # | Script | One-line takeaway |
|---|--------|-------------------|
| 01 | `01_transforms.py` ★ | Poses are 3x3 / 4x4 matrices; chain them `T_world_car @ T_car_sensor`. Quaternions avoid gimbal lock. |
| 02 | `02_arm_kinematics.py` | FK easy, IK hard (many/no solutions); Jacobian maps joint speed to hand speed; det(J)=0 means singularity. |
| 03 | `03_pendulum_dynamics.py` | Dynamics = `accel = f(state, input)`; simulate by integrating. `M q̈ + C q̇ + G = τ`. |
| 04 | `04_vehicle_models.py` ★ | Kinematic bicycle: `yaw' = v/L·tan(δ)`. Non-holonomic: no sideways motion; min turning radius `L/tan(δmax)`. |
| 05 | `05_pid.py` ★ | Kp = speed (and oscillation), Ki = kills steady-state error (windup!), Kd = damping (noise!). |
| 06 | `06_feedforward_tracking.py` ★ | Feedforward does the predictable work, feedback fixes surprises. Feedback alone lags. |
| 07 | `07_lqr.py` ★ | State-space `x' = Ax + Bu`; LQR picks `u = -Kx` minimizing `xᵀQx + uᵀRu`. Tune Q/R, not gains. |
| 08 | `08_pure_pursuit_stanley.py` ★ | Geometric path trackers. Pure pursuit: chase a lookahead point. Stanley: heading + cross-track error. |
| 09 | `09_mpc.py` ★ | Predict N steps, optimize with constraints, apply first input, repeat. Preview + constraints. |
| 10 | `10_cspace.py` | Inflate obstacles (Minkowski sum) so robot = point. Car footprint ≈ circles. |
| 11 | `11_astar_dijkstra.py` ★ | A* = Dijkstra + admissible heuristic → same answer, far fewer expansions. |
| 12 | `12_rrt_prm.py` | Sampling beats grids in high-D. RRT fast/not optimal; RRT* rewires → optimal; PRM = reusable roadmap. |
| 13 | `13_potential_fields.py` | Attract to goal, repel from obstacles; cheap & reactive but gets stuck in local minima. |
| 14 | `14_hybrid_astar.py` ★ | A* whose edges are drivable car arcs (forward/reverse) — parking & unstructured planning. |
| 15 | `15_path_smoothing.py` ★ | Curvature = steering, so paths must be C2. Splines/Bezier for paths, quintics for lane changes. |
| 16 | `16_time_parameterization.py` ★ | Path + speed profile = trajectory. `v ≤ √(a_lat/κ)`, then forward (accel) & backward (brake) passes. |

## Cheat sheet — likely interview questions

**PID gains (05)**

| Raise | Rise time | Overshoot | Oscillation | Steady-state error | Gotcha |
|-------|-----------|-----------|-------------|--------------------|--------|
| Kp | faster | ↑ | faster, bigger | ↓ (not 0) | too high → unstable |
| Ki | faster | ↑ | slow, wallowing | → 0 | windup when actuator saturates |
| Kd | ~ | ↓ | damped | — | amplifies sensor noise → filter it |

- "Car oscillates around lane center" → too much gain / too little damping / too short lookahead / actuator delay.
- "Car never quite reaches target speed on a hill" → no integral term or no feedforward (grade compensation).

**Holonomic vs non-holonomic (04)** — holonomic can move in any direction of its C-space directly; a car has 3 DOF
(x, y, yaw) but only 2 controls and can't slide sideways, so it needs maneuvers (parallel parking) and curvature-bounded paths.

**PID vs LQR vs MPC (05, 07, 09)**

| | PID | LQR | MPC |
|---|---|---|---|
| Model needed? | no | linear model | model (often linearized) |
| Multi-variable? | one loop at a time | yes, whole state | yes |
| Constraints? | only clipping (+ anti-windup) | no | **yes, explicitly** |
| Preview of future? | no | no | **yes** (curvature, speed limits ahead) |
| Compute | trivial | offline gain K | solve QP every tick |

**Pure pursuit vs Stanley (08)** — pure pursuit: geometric arc to a lookahead point, larger lookahead = smoother but
corner-cutting; Stanley: heading error + `atan(k·cte/v)`, tracks tighter, sensitive at low speed.

**Planner comparison (11–14)**

| | Grid A* / Dijkstra | RRT / RRT* | PRM | Hybrid A* |
|---|---|---|---|---|
| Space | low-D, discretized | high-D, continuous | high-D, static map | (x, y, yaw) for cars |
| Optimal? | yes (resolution) | RRT no / RRT* asymptotically | on the roadmap | no (near-optimal) |
| Kinematics-aware? | no | only with steering edges | no | **yes** |
| Typical use | costmaps, road graphs | arms, unstructured | repeated queries | parking, U-turns |

**Path vs trajectory (15, 16)** — a path is geometry; a trajectory adds time. AV planners often solve path and speed
separately ("path-speed decomposition"). Smoothness targets: continuous curvature (steering) and bounded jerk (comfort).

**Feedforward (06)** — steering feedforward `δ_ff = atan(L·κ)`; longitudinal feedforward `F = m·a_ref + drag + grade`.
Feedback only corrects the residual.

## Things these scripts simplify (be ready to say so)
- Kinematic bicycle model ignores tire slip → at high speed / high lateral accel use a dynamic bicycle model.
- MPC uses a toy projected-gradient QP; real stacks use OSQP / qpOASES / acados, add steering-rate limits and actuator delay.
- Hybrid A* uses a Euclidean heuristic; real ones use Reeds-Shepp + obstacle-aware 2D heuristics and analytic expansions.
- Missing but worth a glance: **Frenet-frame / lattice planning** (sample lateral quintics × speed profiles along the lane,
  pick min cost — 15 + 16 combined) and **state estimation** (Kalman filters) feeding the controller.
