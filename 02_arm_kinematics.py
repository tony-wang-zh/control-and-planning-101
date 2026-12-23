"""
02 - Arm Kinematics: Forward, Inverse, Jacobian, Singularities (2-link planar arm)
==================================================================================

BIG IDEA
  Forward kinematics (FK):  joint angles  ->  hand position.   Easy, just trig / chain transforms.
  Inverse kinematics (IK):  hand position ->  joint angles.    Hard: 0, 1, 2, or infinite answers.
    - Analytical IK: solve with geometry (law of cosines). Fast, exact, only for simple arms.
    - Numerical IK:  guess, then repeatedly nudge the joints to shrink the error. Works on anything.
  Jacobian J: "if I wiggle each joint a little, how does the hand move?"
        hand_velocity = J(q) @ joint_velocity
    Numerical IK just runs this backwards: dq = pinv(J) @ error.
  Singularity: a pose where J loses rank (det(J) = 0) -> the hand CAN'T move in some direction,
    and asking it to needs infinite joint speed. For this arm: fully stretched or fully folded.

  (DH parameters / product-of-exponentials are just systematic recipes for writing FK of a
   bigger arm as a chain of the transforms from 01_transforms.py.)

WHY IT MATTERS FOR SELF-DRIVING
  Mostly background. The same ideas show up as: "linearize a model with a Jacobian"
  (used in EKF localization, LQR, MPC) and "iterative solve by following the gradient".

WHAT TO TRY
  - Move TARGET out of reach (> L1+L2) and watch numerical IK stretch out & stall at the singularity.
  - Set DAMPING = 0 (plain pseudo-inverse) with an unreachable target -> joints jitter wildly.

Notes: 
- IK are optimization problems and IRL solved with numerical methods, the common one being damped least square -- which is a combination of gradient descend and gauss newton method -- which uses robot jacobian matrix 

"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

L1, L2 = 1.0, 0.8
TARGET = np.array([1, -0.8])
Q_START = np.array([0.2, 0.3])
DAMPING = 0.05      # damped least squares: keeps steps sane near singularities
STEP = 0.5          # fraction of the computed correction to apply per iteration


def fk(q):
    """Return elbow and hand positions for joint angles q = [q1, q2]."""
    elbow = np.array([L1 * np.cos(q[0]), L1 * np.sin(q[0])])
    hand = elbow + np.array([L2 * np.cos(q[0] + q[1]), L2 * np.sin(q[0] + q[1])])
    return elbow, hand


def jacobian(q):
    """Column i = how the hand moves per unit rotation of joint i."""
    s1, c1 = np.sin(q[0]), np.cos(q[0])
    s12, c12 = np.sin(q[0] + q[1]), np.cos(q[0] + q[1])
    return np.array([[-L1 * s1 - L2 * s12, -L2 * s12],
                     [ L1 * c1 + L2 * c12,  L2 * c12]])


def ik_analytical(target, elbow_up=True):
    """Law of cosines. Returns None if unreachable."""
    x, y = target
    c2 = (x**2 + y**2 - L1**2 - L2**2) / (2 * L1 * L2)
    if abs(c2) > 1:
        return None
    q2 = np.arccos(c2) * (-1 if elbow_up else 1)
    q1 = np.arctan2(y, x) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
    return np.array([q1, q2])


def ik_numerical(target, q, iters=60):
    """Damped least squares: dq = J^T (J J^T + lambda^2 I)^-1 * error."""
    history = [q.copy()]
    for _ in range(iters):
        err = target - fk(q)[1]
        J = jacobian(q)
        dq = J.T @ np.linalg.solve(J @ J.T + DAMPING**2 * np.eye(2), err)
        q = q + STEP * dq
        history.append(q.copy())
    return history


def main():
    print("Analytical IK (elbow up):  ", ik_analytical(TARGET, True))
    print("Analytical IK (elbow down):", ik_analytical(TARGET, False), " <- two valid answers!")

    hist = ik_numerical(TARGET, Q_START.copy())
    print("Numerical IK final q:", hist[-1].round(3),
          " hand error:", np.linalg.norm(TARGET - fk(hist[-1])[1]).round(5))

    for q2 in [1.5, 0.5, 0.1, 0.0]:
        print(f"q2 = {q2:.1f} rad  ->  det(J) = {np.linalg.det(jacobian([0.3, q2])):+.3f}"
              + ("   <-- SINGULAR (arm straight)" if q2 == 0 else ""))

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax.set_xlim(-2, 2); ax.set_ylim(-1, 2); ax.set_aspect("equal"); ax.grid(True)
    ax.add_patch(plt.Circle((0, 0), L1 + L2, fill=False, ls="--", color="gray"))
    ax.plot(*TARGET, "r*", ms=15)
    (arm_line,) = ax.plot([], [], "o-", lw=4)
    (trail,) = ax.plot([], [], "b.", ms=3)
    title = ax.set_title("")

    # Right: det(J) over q2 -> zero at 0 and pi (singular)
    q2s = np.linspace(-np.pi, np.pi, 200)
    ax2.plot(q2s, [np.linalg.det(jacobian([0, a])) for a in q2s])
    ax2.axhline(0, color="k", lw=0.5)
    ax2.set_xlabel("elbow angle q2 (rad)"); ax2.set_ylabel("det(J)")
    ax2.set_title("Singular where det(J)=0 (q2 = 0 or +-pi)")

    hand_pts = np.array([fk(q)[1] for q in hist])

    def update(i):
        elbow, hand = fk(hist[i])
        arm_line.set_data([0, elbow[0], hand[0]], [0, elbow[1], hand[1]])
        trail.set_data(hand_pts[:i + 1, 0], hand_pts[:i + 1, 1])
        title.set_text(f"Numerical IK iter {i}, det(J)={np.linalg.det(jacobian(hist[i])):.2f}")
        return arm_line, trail, title

    if plt.get_backend().lower() == "agg":
        update(len(hist) - 1)
        fig.savefig(__file__.replace(".py", ".png"), dpi=80)
    else:
        anim = FuncAnimation(fig, update, frames=len(hist), interval=80, repeat=False)  # noqa
        plt.show()


if __name__ == "__main__":
    main()
