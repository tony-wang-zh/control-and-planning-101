"""
16 - Time Parameterization: trapezoidal profiles & speed planning along a path
===============================================================================

BIG IDEA
  A PATH is geometry only: "where" (x, y as a function of distance s).
  A TRAJECTORY adds timing: "where, WHEN" -> s(t), v(t), a(t).
  Time parameterization = choose how fast to move along the path while respecting limits
  (max speed, max accel/decel, max lateral accel for comfort/grip, motor torque for arms).

  1) Trapezoidal velocity profile (point-to-point, e.g. a joint or a car pulling forward):
        accelerate at a_max  ->  cruise at v_max  ->  decelerate at a_max
     If the distance is too short to reach v_max, the cruise phase vanishes -> TRIANGLE profile.
     (Downside: acceleration jumps -> infinite jerk. "S-curve" profiles limit jerk too.)

  2) Speed planning along a curvy path (how AV planners do it, simplified):
        a) Curvature limit: lateral accel = v^2 * kappa <= A_LAT_MAX  ->  v <= sqrt(A_LAT_MAX/kappa)
        b) FORWARD pass:  can't speed up faster than A_MAX:   v[i+1] <= sqrt(v[i]^2 + 2*A_MAX*ds)
        c) BACKWARD pass: must be able to BRAKE in time for the next curve / stop:
                          v[i]   <= sqrt(v[i+1]^2 + 2*D_MAX*ds)
     The result: slow down BEFORE curves, speed up after, stop at the end.

WHY IT MATTERS FOR SELF-DRIVING
  Planners commonly split into path (lateral) + speed (longitudinal) problems: "path-speed
  decomposition". The speed profile also handles stop lines, lead vehicles, and speed limits.

WHAT TO TRY
  A_LAT_MAX = 1.0 (comfy) vs 4.0 (sporty). Shorten POINT_TO_POINT distance to get a triangle.
"""
import numpy as np
import matplotlib.pyplot as plt

V_MAX, A_MAX, D_MAX = 15.0, 2.0, 3.0      # m/s, accel m/s^2, decel m/s^2
A_LAT_MAX = 2.0                           # m/s^2 lateral (comfort)
POINT_TO_POINT = [120.0, 30.0]            # distances for trapezoid vs triangle demo


def trapezoid(dist, v_max, a_max, dt=0.01):
    t_acc = v_max / a_max
    d_acc = 0.5 * a_max * t_acc**2
    if 2 * d_acc > dist:                      # can't reach v_max -> triangle
        t_acc = np.sqrt(dist / a_max)
        v_max, d_acc = a_max * t_acc, dist / 2
    t_cruise = (dist - 2 * d_acc) / v_max
    T = 2 * t_acc + t_cruise
    t = np.arange(0, T + dt, dt)
    a = np.where(t < t_acc, a_max, np.where(t < t_acc + t_cruise, 0.0, -a_max))
    v = np.clip(np.where(t < t_acc, a_max * t,
                np.where(t < t_acc + t_cruise, v_max, v_max - a_max * (t - t_acc - t_cruise))), 0, None)
    s = np.cumsum(v) * dt
    return t, s, v, a


def road_curvature(s):
    """A road described by curvature vs distance: straight, R=40 curve, straight, tight R=12 curve."""
    k = np.zeros_like(s)
    k[(s > 60) & (s < 110)] = 1 / 40
    k[(s > 170) & (s < 195)] = -1 / 12
    return k


def speed_profile(s, kappa):
    ds = s[1] - s[0]
    v = np.minimum(V_MAX, np.sqrt(A_LAT_MAX / np.maximum(np.abs(kappa), 1e-6)))
    v_limit = v.copy()
    v[0] = v[-1] = 0.0                              # start and end at rest
    for i in range(len(s) - 1):                     # forward: acceleration limit
        v[i + 1] = min(v[i + 1], np.sqrt(v[i]**2 + 2 * A_MAX * ds))
    for i in range(len(s) - 2, -1, -1):             # backward: braking limit
        v[i] = min(v[i], np.sqrt(v[i + 1]**2 + 2 * D_MAX * ds))
    return v_limit, v


def main():
    fig, axs = plt.subplots(2, 2, figsize=(13, 8))
    for dist, ls in zip(POINT_TO_POINT, ["-", "--"]):
        t, s, v, a = trapezoid(dist, V_MAX, A_MAX)
        kind = "trapezoid" if v.max() >= V_MAX - 1e-6 else "triangle"
        print(f"{dist:5.0f} m point-to-point: {kind}, duration {t[-1]:.2f} s, peak v {v.max():.2f} m/s")
        axs[0, 0].plot(t, v, ls, label=f"{dist:.0f} m ({kind})")
        axs[0, 1].plot(t, a, ls, label=f"{dist:.0f} m")
    axs[0, 0].set_title("Velocity profile"); axs[0, 0].set_ylabel("v (m/s)"); axs[0, 0].legend()
    axs[0, 1].set_title("Acceleration (note the jumps = jerk spikes)"); axs[0, 1].set_ylabel("a (m/s^2)")
    for a_ in axs[0]:
        a_.set_xlabel("t (s)")

    s = np.linspace(0, 250, 2501)
    kappa = road_curvature(s)
    v_limit, v = speed_profile(s, kappa)
    travel_time = np.sum(np.diff(s) / np.maximum((v[:-1] + v[1:]) / 2, 1e-3))
    print(f"Curvy road 250 m: travel time {travel_time:.1f} s; speed in R=12 m curve: "
          f"{v[(s > 175) & (s < 190)].max():.2f} m/s (= sqrt(A_LAT_MAX*12) = {np.sqrt(A_LAT_MAX*12):.2f})")
    axs[1, 0].plot(s, kappa); axs[1, 0].set_title("Road curvature vs distance")
    axs[1, 0].set_xlabel("s (m)"); axs[1, 0].set_ylabel("kappa (1/m)")
    axs[1, 1].plot(s, v_limit, "r:", label="curvature limit sqrt(a_lat/kappa)")
    axs[1, 1].plot(s, v, "b", lw=2, label="final profile (+accel/brake limits)")
    axs[1, 1].set_title("Speed plan: brake BEFORE curves, accelerate after")
    axs[1, 1].set_xlabel("s (m)"); axs[1, 1].set_ylabel("v (m/s)"); axs[1, 1].legend()
    axs[1, 1].set_ylim(0, V_MAX * 1.2)
    for a_ in axs.flat:
        a_.grid(True)
    fig.tight_layout()
    if plt.get_backend().lower() == "agg":
        fig.savefig(__file__.replace(".py", ".png"), dpi=80)
    else:
        plt.show()


if __name__ == "__main__":
    main()
