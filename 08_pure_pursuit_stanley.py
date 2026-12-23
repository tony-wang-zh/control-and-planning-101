"""
08 - Path Tracking for Cars: Pure Pursuit vs Stanley
=====================================================

BIG IDEA
  The planner hands the controller a path. The controller picks a STEERING ANGLE each tick so
  the car (kinematic bicycle model, 04_vehicle_models.py) follows it. Two classic geometric methods:

  PURE PURSUIT  ("chase a carrot")
    - Pick a target point on the path a lookahead distance Ld ahead of the REAR axle.
    - Compute the circular arc that goes from the car to that point; steer to drive that arc:
          delta = atan( 2 * L * sin(alpha) / Ld )      alpha = angle to target in car frame
    - Ld small -> tight tracking but twitchy/oscillating. Ld large -> smooth but cuts corners.
    - Usually Ld = k * speed + Ld_min (look farther ahead when going faster).

  STANLEY  (Stanford's DARPA Grand Challenge winner)
    - Measured at the FRONT axle. Two terms:
          delta = heading_error  +  atan( k * cross_track_error / speed )
                  "point the same way as the path"   "and steer back toward it"
    - Converges exponentially to the path; can be twitchy at low speed (divide by speed),
      so add a softening constant.

  CROSS-TRACK ERROR (CTE) = signed lateral distance from car to the path. The #1 metric.

WHY IT MATTERS FOR SELF-DRIVING
  These are the baseline lateral controllers everyone knows; MPC/LQR are the "advanced" answer.
  Interview Q: "Your car oscillates around the lane center at high speed - what do you change?"
  (Pure pursuit: increase lookahead / speed-scaled lookahead. Stanley: reduce k, add damping/
   yaw-rate feedback, add curvature feedforward, check actuator delay.)

WHAT TO TRY
  LOOKAHEAD_GAIN = 0.1 (twitchy) vs 1.0 (cuts corners). STANLEY_K = 0.2 vs 5. SPEED = 20.
"""
import numpy as np
import matplotlib.pyplot as plt

WHEELBASE = 2.7
MAX_STEER = np.deg2rad(30)
SPEED = 8.0                    # m/s, constant
DT, T_END = 0.05, 14.0
LOOKAHEAD_GAIN, LOOKAHEAD_MIN = 0.4, 2.0   # pure pursuit: Ld = gain * v + min
STANLEY_K, STANLEY_SOFT = 1.5, 1.0         # stanley gain, low-speed softening
START = np.array([0.0, -3.0, 0.0])         # start 3 m off the path

# Reference path: a wavy road, sampled densely
PX = np.linspace(0, 120, 1200)
PY = 6 * np.sin(PX / 12)
PYAW = np.arctan2(np.gradient(PY), np.gradient(PX))


def step(state, delta):
    """Kinematic bicycle model, state = rear axle (x, y, yaw)."""
    x, y, yaw = state
    delta = np.clip(delta, -MAX_STEER, MAX_STEER)
    return np.array([x + SPEED * np.cos(yaw) * DT,
                     y + SPEED * np.sin(yaw) * DT,
                     yaw + SPEED / WHEELBASE * np.tan(delta) * DT])


def nearest(px, py):
    i = int(np.argmin((PX - px) ** 2 + (PY - py) ** 2))
    # signed CTE: + means the point is LEFT of the path
    cte = -(px - PX[i]) * np.sin(PYAW[i]) + (py - PY[i]) * np.cos(PYAW[i])
    return i, cte


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def pure_pursuit(state):
    x, y, yaw = state
    i, cte = nearest(x, y)
    ld = LOOKAHEAD_GAIN * SPEED + LOOKAHEAD_MIN
    dist = np.hypot(PX[i:] - x, PY[i:] - y)                    # walk ahead until >= Ld away
    j = i + int(np.argmax(dist >= ld)) if (dist >= ld).any() else len(PX) - 1
    alpha = wrap(np.arctan2(PY[j] - y, PX[j] - x) - yaw)       # angle to carrot, car frame
    return np.arctan2(2 * WHEELBASE * np.sin(alpha), ld), cte, (PX[j], PY[j])


def stanley(state):
    x, y, yaw = state
    fx, fy = x + WHEELBASE * np.cos(yaw), y + WHEELBASE * np.sin(yaw)   # front axle
    i, cte = nearest(fx, fy)
    heading_err = wrap(PYAW[i] - yaw)
    return heading_err + np.arctan2(-STANLEY_K * cte, SPEED + STANLEY_SOFT), cte, (fx, fy)


def run(controller):
    s, log = START.copy(), []
    for _ in range(int(T_END / DT)):
        delta, cte, _ = controller(s)
        log.append([*s, np.clip(delta, -MAX_STEER, MAX_STEER), cte])
        s = step(s, delta)
    return np.array(log)


def main():
    t = np.arange(int(T_END / DT)) * DT
    fig = plt.figure(figsize=(12, 8))
    ax_map = fig.add_subplot(2, 1, 1)
    ax_cte, ax_st = fig.add_subplot(2, 2, 3), fig.add_subplot(2, 2, 4)
    ax_map.plot(PX, PY, "k--", label="reference path")
    for name, ctrl in [("pure pursuit", pure_pursuit), ("stanley", stanley)]:
        log = run(ctrl)
        settled = log[int(4 / DT):, 4]
        print(f"{name:13s} RMS CTE after 4 s = {np.sqrt(np.mean(settled**2)):.3f} m, "
              f"max |CTE| after 4 s = {np.abs(settled).max():.3f} m")
        ax_map.plot(log[:, 0], log[:, 1], label=name)
        ax_cte.plot(t, log[:, 4], label=name)
        ax_st.plot(t, np.rad2deg(log[:, 3]), label=name)
    ax_map.set_aspect("equal"); ax_map.legend(); ax_map.grid(True)
    ax_map.set_title(f"Path tracking at {SPEED} m/s, starting {abs(START[1])} m off the path")
    ax_cte.set_title("cross-track error (m)"); ax_cte.set_xlabel("t (s)"); ax_cte.grid(True)
    ax_st.set_title("steering (deg)"); ax_st.set_xlabel("t (s)"); ax_st.grid(True); ax_st.legend()
    print("Pure pursuit tends to cut inside on curves (steady CTE); Stanley's heading term fixes that.")
    fig.tight_layout()
    if plt.get_backend().lower() == "agg":
        fig.savefig(__file__.replace(".py", ".png"), dpi=80)
    else:
        plt.show()


if __name__ == "__main__":
    main()
