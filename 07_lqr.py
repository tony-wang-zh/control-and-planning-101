"""
07 - State-Space & LQR (Linear Quadratic Regulator): balancing an inverted pendulum on a cart
===============================================================================================

BIG IDEA
  STATE-SPACE: stack everything that describes "where the system is right now" into a vector x,
  and write the dynamics as a matrix equation:
        x_dot = A x + B u          (continuous)     x[k+1] = Ad x[k] + Bd u[k]   (discrete)
  Here x = [cart pos, cart vel, pole angle, pole angular vel], u = push force on the cart.
  (Real dynamics are nonlinear; we LINEARIZE around upright, which is fine for small angles.)

  PID handles one error at a time. LQR handles the WHOLE state at once and gives a gain matrix K:
        u = -K x
  K is chosen to minimize a cost you write down:
        J = sum( x^T Q x  +  u^T R u )
             "how much I hate error"   "how much I hate using effort"
  - Big Q (or small R) -> aggressive, fast, big forces.
  - Big R (or small Q) -> gentle, slow, cheap.
  You tune by saying WHAT you care about, not by twiddling gains by hand.
  K comes from solving the "Riccati equation" - here we just iterate it until it converges.

  Mental model: LQR = "optimal multi-variable P controller (on all states) for a linear model".
  It's guaranteed stable (for the linear model) if the system is controllable.

WHY IT MATTERS FOR SELF-DRIVING
  LQR on the lateral error model (state = [lateral error, its rate, heading error, its rate],
  input = steering) is a very common lateral controller. MPC (09_mpc.py) is "LQR + constraints +
  a finite look-ahead horizon, re-solved every step".

WHAT TO TRY
  Change Q / R in SETTINGS. Make the start angle 30 deg. Set the cart mass tiny.
"""
import numpy as np
import matplotlib.pyplot as plt

M_CART, M_POLE, L_POLE, G = 1.0, 0.3, 0.8, 9.81
DT, T_END = 0.01, 6.0
X0 = np.array([0.0, 0.0, np.deg2rad(10), 0.0])   # start 10 deg tilted

SETTINGS = {   # name: (Q diagonal, R)
    "aggressive (R=0.01)": ([10, 1, 100, 1], 0.01),
    "balanced   (R=1)":    ([10, 1, 100, 1], 1.0),
    "gentle     (R=20)":   ([10, 1, 100, 1], 20.0),
}

# Linearized cart-pole around upright (theta=0, point mass on massless rod)
A = np.array([[0, 1, 0, 0],
              [0, 0, -M_POLE * G / M_CART, 0],
              [0, 0, 0, 1],
              [0, 0, (M_CART + M_POLE) * G / (M_CART * L_POLE), 0]])
B = np.array([[0], [1 / M_CART], [0], [-1 / (M_CART * L_POLE)]])
Ad, Bd = np.eye(4) + A * DT, B * DT          # simple discretization (Euler)


def dlqr(Ad, Bd, Q, R, iters=5000):
    """Solve discrete-time Riccati equation by iteration; return gain K (u = -K x)."""
    P = Q.copy()
    for _ in range(iters):
        K = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
        P_new = Q + Ad.T @ P @ (Ad - Bd @ K)
        if np.allclose(P_new, P, atol=1e-9):
            break
        P = P_new
    return K


def simulate(K):
    x, log = X0.copy(), []
    for _ in range(int(T_END / DT)):
        u = (-K @ x).item()
        x = Ad @ x + (Bd * u).ravel()
        log.append([*x, u])
    return np.array(log)


def main():
    eig_open = np.linalg.eigvals(Ad)
    print("Open-loop |eigenvalues| of Ad:", np.abs(eig_open).round(4), "(>1 = unstable: pole falls)")
    t = np.arange(int(T_END / DT)) * DT
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for name, (qdiag, r) in SETTINGS.items():
        K = dlqr(Ad, Bd, np.diag(qdiag).astype(float), np.array([[r]]))
        log = simulate(K)
        print(f"{name}: K = {K.round(2).ravel()},  peak force = {np.abs(log[:, 4]).max():6.2f} N,"
              f"  closed-loop max|eig| = {np.abs(np.linalg.eigvals(Ad - Bd @ K)).max():.4f}")
        axs[0].plot(t, np.rad2deg(log[:, 2]), label=name)
        axs[1].plot(t, log[:, 0], label=name)
        axs[2].plot(t, log[:, 4], label=name)
    axs[0].set_ylabel("pole angle (deg)"); axs[0].legend()
    axs[1].set_ylabel("cart position (m)")
    axs[2].set_ylabel("force u (N)"); axs[2].set_xlabel("time (s)")
    axs[0].set_title("LQR: same Q, different R -> speed vs effort trade-off")
    for ax in axs:
        ax.grid(True)
    fig.tight_layout()
    if plt.get_backend().lower() == "agg":
        fig.savefig(__file__.replace(".py", ".png"), dpi=80)
    else:
        plt.show()


if __name__ == "__main__":
    main()
