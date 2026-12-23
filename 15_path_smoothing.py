"""
15 - Path Smoothing: cubic splines, Bezier curves, quintic polynomials
=======================================================================

BIG IDEA
  Planners (A*, RRT) output jagged polylines. A car following a sharp corner would need an
  instant steering jump (infinite curvature) - impossible and uncomfortable. So we fit smooth curves.
  "Smoothness" levels:
    - C0: no gaps (polyline)                 -> heading jumps at corners
    - C1: heading continuous                 -> curvature (steering) can still jump
    - C2: curvature continuous               -> steering changes smoothly  <- what cars want
  Curvature kappa = 1 / turning radius. Steering angle ~ atan(L * kappa). So curvature IS steering.

  Tools:
    - Cubic spline: piecewise cubics that PASS THROUGH every waypoint, C2 continuous.
      (parameterize x(s), y(s) by distance s along the path.)
    - Bezier curve: defined by control points; curve is PULLED TOWARD them but doesn't pass
      through (except the ends). Stays inside their convex hull -> easy safety checks.
    - Quintic (5th-order) polynomial: connects two states with chosen position, velocity AND
      acceleration at both ends (6 conditions = 6 coefficients). Classic for lane changes and
      the building block of Frenet-frame planners (lateral offset d(t) as a quintic).
      Cubic = only pos+vel at ends -> acceleration jumps at the start/end.

WHY IT MATTERS FOR SELF-DRIVING
  Reference lines, lane-change trajectories, and smoothing of search-based paths all use these.
  Talking point: minimize jerk (derivative of acceleration) for passenger comfort -> quintics
  are the minimum-jerk solution between two states.

WHAT TO TRY
  Edit WAYPOINTS. Change LANE_CHANGE_TIME and watch the peak lateral acceleration.
"""
import numpy as np
import matplotlib.pyplot as plt

WAYPOINTS = np.array([[0, 0], [5, 0], [8, 3], [8, 8], [12, 11], [18, 11], [21, 6]], float)
LANE_WIDTH, LANE_CHANGE_TIME = 3.5, 4.0


def natural_cubic_spline(t, y, t_eval):
    """1D natural cubic spline (second derivative = 0 at both ends). Solves for knot curvatures."""
    n, h = len(t), np.diff(t)
    A, rhs = np.zeros((n, n)), np.zeros(n)
    A[0, 0] = A[-1, -1] = 1.0
    for i in range(1, n - 1):
        A[i, i - 1:i + 2] = [h[i - 1], 2 * (h[i - 1] + h[i]), h[i]]
        rhs[i] = 6 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    M = np.linalg.solve(A, rhs)                         # second derivatives at the knots
    i = np.clip(np.searchsorted(t, t_eval) - 1, 0, n - 2)
    a, b = t[i + 1] - t_eval, t_eval - t[i]
    return (M[i] * a**3 + M[i + 1] * b**3) / (6 * h[i]) + \
           (y[i] / h[i] - M[i] * h[i] / 6) * a + (y[i + 1] / h[i] - M[i + 1] * h[i] / 6) * b


def bezier(ctrl, n=400):
    """De Casteljau: repeatedly interpolate between control points."""
    out = []
    for u in np.linspace(0, 1, n):
        p = ctrl.copy()
        while len(p) > 1:
            p = (1 - u) * p[:-1] + u * p[1:]
        out.append(p[0])
    return np.array(out)


def quintic(p0, v0, a0, p1, v1, a1, T):
    """Solve for 6 coefficients so position/velocity/acceleration match at t=0 and t=T."""
    A = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 2, 0, 0, 0],
                  [1, T, T**2, T**3, T**4, T**5],
                  [0, 1, 2*T, 3*T**2, 4*T**3, 5*T**4],
                  [0, 0, 2, 6*T, 12*T**2, 20*T**3]], float)
    return np.linalg.solve(A, [p0, v0, a0, p1, v1, a1])


def curvature(pts):
    dx, dy = np.gradient(pts[:, 0]), np.gradient(pts[:, 1])
    ddx, ddy = np.gradient(dx), np.gradient(dy)
    return (dx * ddy - dy * ddx) / (dx**2 + dy**2) ** 1.5


def arclen(pts):
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])


def main():
    s = arclen(WAYPOINTS)
    se = np.linspace(0, s[-1], 400)
    spline = np.column_stack([natural_cubic_spline(s, WAYPOINTS[:, i], se) for i in (0, 1)])
    bez = bezier(WAYPOINTS)
    poly = np.array([np.interp(se, s, WAYPOINTS[:, i]) for i in (0, 1)]).T   # dense polyline

    fig, axs = plt.subplots(2, 2, figsize=(13, 9))
    ax = axs[0, 0]
    ax.plot(WAYPOINTS[:, 0], WAYPOINTS[:, 1], "ko--", label="waypoints (jagged)")
    ax.plot(spline[:, 0], spline[:, 1], label="cubic spline (passes through)")
    ax.plot(bez[:, 0], bez[:, 1], label="Bezier (pulled toward)")
    ax.set_aspect("equal"); ax.legend(); ax.set_title("Smoothing a jagged path")

    ax = axs[0, 1]
    for name, pts in [("polyline", poly), ("cubic spline", spline), ("Bezier", bez)]:
        k = curvature(pts)
        ax.plot(arclen(pts), k, label=name)
        print(f"{name:13s} max |curvature| = {np.abs(k).max():8.2f} 1/m  "
              f"(min turn radius {1/np.abs(k).max():6.2f} m)")
    ax.set_ylim(-2, 2); ax.set_xlabel("distance along path (m)"); ax.set_ylabel("curvature (1/m)")
    ax.set_title("Curvature = steering. Polyline spikes; smooth curves don't"); ax.legend()

    T = LANE_CHANGE_TIME
    t = np.linspace(0, T, 200)
    cq = quintic(0, 0, 0, LANE_WIDTH, 0, 0, T)
    cc = np.linalg.solve([[1, 0, 0, 0], [0, 1, 0, 0], [1, T, T**2, T**3], [0, 1, 2*T, 3*T**2]],
                         [0, 0, LANE_WIDTH, 0])                          # cubic: pos+vel only
    d_q = sum(cq[i] * t**i for i in range(6))
    acc_q = sum(i * (i - 1) * cq[i] * t**(i - 2) for i in range(2, 6))
    d_c = sum(cc[i] * t**i for i in range(4))
    acc_c = sum(i * (i - 1) * cc[i] * t**(i - 2) for i in range(2, 4))
    axs[1, 0].plot(t, d_q, label="quintic"); axs[1, 0].plot(t, d_c, "--", label="cubic")
    axs[1, 0].set_title(f"Lane change: lateral offset d(t), {LANE_WIDTH} m in {T} s")
    axs[1, 0].set_xlabel("t (s)"); axs[1, 0].legend()
    axs[1, 1].plot(t, acc_q, label="quintic: starts/ends at 0")
    axs[1, 1].plot(t, acc_c, "--", label="cubic: JUMPS at start/end (jerk spike)")
    axs[1, 1].set_title("Lateral acceleration"); axs[1, 1].set_xlabel("t (s)"); axs[1, 1].legend()
    print(f"Lane change peak lateral accel: quintic {np.abs(acc_q).max():.2f} m/s^2, "
          f"cubic {np.abs(acc_c).max():.2f} m/s^2 (cubic starts at {acc_c[0]:.2f}, not 0)")
    for a in axs.flat:
        a.grid(True)
    fig.tight_layout()
    if plt.get_backend().lower() == "agg":
        fig.savefig(__file__.replace(".py", ".png"), dpi=80)
    else:
        plt.show()


if __name__ == "__main__":
    main()
