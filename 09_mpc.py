"""
09 - MPC (Model Predictive Control) basics: lateral path tracking
==================================================================

BIG IDEA
  Every control tick (e.g. every 0.05 s):
    1) PREDICT: use a model to simulate the next N steps for a candidate steering sequence.
    2) OPTIMIZE: pick the steering sequence u_0..u_{N-1} minimizing
         cost = sum( Q * errors^2  +  R * steering^2  +  Rd * (steering change)^2 )
       SUBJECT TO constraints, e.g. |steering| <= max.
    3) APPLY only the FIRST command u_0, throw the rest away.
    4) Next tick, re-measure and repeat ("receding horizon").
  Why re-solve every tick? The model is imperfect and the world changes; feedback comes from
  re-planning from the newest measurement.

  MPC vs LQR (07_lqr.py):
    - Same quadratic cost idea. LQR = infinite horizon, no constraints, closed-form gain K.
    - MPC = finite horizon, handles CONSTRAINTS explicitly, and can use PREVIEW of the future
      (upcoming road curvature, speed limits) -> starts turning before the curve.
    - Cost: MPC solves an optimization every tick (QP solver: OSQP, qpOASES, acados in practice).

  Model used for prediction: the lateral ERROR dynamics of the kinematic bicycle at speed v:
        e_y'   = v * e_psi                       (lateral error grows with heading error)
        e_psi' = v/L * delta  -  v * curvature   (steering turns you; road curving away adds error)
  Solver here: a tiny projected-gradient QP (gradient step, then clip into the steering limits).

WHY IT MATTERS FOR SELF-DRIVING
  MPC is the dominant "serious" approach for AV lateral & longitudinal control (comfort limits,
  actuator limits, preview). Expect: "What's the horizon trade-off?", "What if the solver is late?",
  "Why only apply the first input?"

WHAT TO TRY
  HORIZONS = [3, 30]: short horizon can't see the curve coming. Lower MAX_STEER to see constraints
  bite. Raise R_D for smoother steering.
"""
import numpy as np
import matplotlib.pyplot as plt

WHEELBASE, SPEED = 2.7, 10.0
MAX_STEER = np.deg2rad(10)
DT, T_END = 0.05, 9.0
Q = np.diag([1.0, 2.0])        # weights on [lateral error, heading error]
R, R_D = 0.5, 20.0             # weight on steering, and on steering CHANGES (smoothness)
HORIZONS = [3, 30]             # N steps to look ahead (N * DT seconds)

# Path: straight, then a left curve (radius 20 m, 90 deg), then straight
s1 = np.linspace(0, 30, 300)
arc = np.linspace(0, np.pi / 2, 315)
PX = np.concatenate([s1, 30 + 20 * np.sin(arc), np.full(300, 50.0)])
PY = np.concatenate([np.zeros(300), 20 - 20 * np.cos(arc), 20 + np.linspace(0, 40, 300)])
PYAW = np.unwrap(np.arctan2(np.gradient(PY), np.gradient(PX)))
PS = np.concatenate([[0], np.cumsum(np.hypot(np.diff(PX), np.diff(PY)))])  # arc length
PK = np.gradient(PYAW) / np.gradient(PS)                                     # curvature

# Discrete error model: x[k+1] = A x[k] + B u[k] + E * curvature[k]
A = np.array([[1, SPEED * DT], [0, 1]])
B = np.array([0, SPEED / WHEELBASE * DT])
E = np.array([0, -SPEED * DT])


def build_prediction(N):
    """Stack the model N times: X = Sx x0 + Su U + Se K  (X = all predicted states)."""
    Sx = np.zeros((2 * N, 2)); Su = np.zeros((2 * N, N)); Se = np.zeros((2 * N, N))
    Ak = np.eye(2)
    powers = [np.eye(2)]
    for k in range(N):
        Ak = A @ Ak
        powers.append(Ak)
        Sx[2 * k:2 * k + 2] = Ak
    for k in range(N):
        for j in range(k + 1):
            Su[2 * k:2 * k + 2, j] = powers[k - j] @ B
            Se[2 * k:2 * k + 2, j] = powers[k - j] @ E
    return Sx, Su, Se


def solve_mpc(x0, curv, u_prev, pred, N, iters=300):
    Sx, Su, Se = pred
    Qbar = np.kron(np.eye(N), Q)
    D = np.eye(N) - np.eye(N, k=-1)           # D @ U = steering changes
    d0 = np.zeros(N); d0[0] = u_prev
    free = Sx @ x0 + Se @ curv                # where we'd go with zero steering
    H = Su.T @ Qbar @ Su + R * np.eye(N) + R_D * D.T @ D
    f = Su.T @ Qbar @ free - R_D * D.T @ d0
    U = np.full(N, u_prev)
    lr = 1.0 / np.linalg.eigvalsh(H).max()
    for _ in range(iters):                    # projected gradient descent on the QP
        U = np.clip(U - lr * (H @ U + f), -MAX_STEER, MAX_STEER)
    return U, (free + Su @ U).reshape(N, 2)


def errors(x, y, yaw):
    i = int(np.argmin((PX - x) ** 2 + (PY - y) ** 2))
    e_y = -(x - PX[i]) * np.sin(PYAW[i]) + (y - PY[i]) * np.cos(PYAW[i])
    e_psi = (yaw - PYAW[i] + np.pi) % (2 * np.pi) - np.pi
    return i, np.array([e_y, e_psi])


def run(N):
    pred = build_prediction(N)
    x, y, yaw, u = 0.0, 1.0, 0.0, 0.0      # start 1 m left of the path
    log, snapshots = [], []
    for k in range(int(T_END / DT)):
        i, e = errors(x, y, yaw)
        s_ahead = PS[i] + SPEED * DT * np.arange(N)          # PREVIEW: curvature ahead
        U, Xpred = solve_mpc(e, np.interp(s_ahead, PS, PK), u, pred, N)
        u = U[0]                                               # apply only the first input
        if k % 20 == 0:                                        # save predicted path to draw
            j = np.searchsorted(PS, s_ahead + SPEED * DT).clip(0, len(PS) - 1)
            snapshots.append((PX[j] - Xpred[:, 0] * np.sin(PYAW[j]),
                              PY[j] + Xpred[:, 0] * np.cos(PYAW[j])))
        log.append([x, y, e[0], u])
        x += SPEED * np.cos(yaw) * DT                          # true (nonlinear) bicycle model
        y += SPEED * np.sin(yaw) * DT
        yaw += SPEED / WHEELBASE * np.tan(u) * DT
    return np.array(log), snapshots


def main():
    t = np.arange(int(T_END / DT)) * DT
    fig, axs = plt.subplots(1, 3, figsize=(16, 5))
    axs[0].plot(PX, PY, "k--", label="path")
    for N, c in zip(HORIZONS, ["tab:red", "tab:blue"]):
        log, snaps = run(N)
        print(f"N={N:2d} ({N*DT:.2f} s look-ahead): max |lateral err| after 2 s = "
              f"{np.abs(log[int(2/DT):, 2]).max():.3f} m")
        axs[0].plot(log[:, 0], log[:, 1], color=c, label=f"MPC N={N}")
        for sx, sy in snaps:
            axs[0].plot(sx, sy, ".", color=c, ms=2)
        axs[1].plot(t, log[:, 2], color=c, label=f"N={N}")
        axs[2].plot(t, np.rad2deg(log[:, 3]), color=c, label=f"N={N}")
    axs[2].axhline(np.rad2deg(MAX_STEER), color="gray", ls=":")
    axs[0].set_aspect("equal"); axs[0].legend(); axs[0].set_title("path (dots = predicted horizons)")
    axs[1].set_title("lateral error (m)"); axs[2].set_title("steering (deg); dotted = limit")
    for ax in axs:
        ax.grid(True)
    axs[1].set_xlabel("t (s)"); axs[2].set_xlabel("t (s)"); axs[1].legend()
    fig.tight_layout()
    if plt.get_backend().lower() == "agg":
        fig.savefig(__file__.replace(".py", ".png"), dpi=80)
    else:
        plt.show()


if __name__ == "__main__":
    main()
