"""
13 - Potential Fields & Reactive Avoidance
===========================================

BIG IDEA
  Pretend the robot is a ball rolling on a landscape:
    - Goal = a valley  -> ATTRACTIVE force pulling toward it:     F_att = K_ATT * (goal - pos)
    - Obstacles = hills -> REPULSIVE force pushing away, only when closer than INFLUENCE:
          F_rep = K_REP * (1/d - 1/INFLUENCE) / d^2 * (direction away from obstacle)
  Each tick: sum the forces, move a small step along the total. No search, no planning ahead
  -> extremely cheap, runs every millisecond, reacts instantly to new obstacles ("reactive").

  THE CATCH: LOCAL MINIMA. If an obstacle sits right between robot and goal, attraction and
  repulsion can cancel -> robot gets stuck (or oscillates in narrow passages).
  Fixes: random walks to escape, navigation functions, or (most commonly) use potential fields
  only as a LOCAL layer under a GLOBAL planner (A*/RRT) that handles the big picture.

WHY IT MATTERS FOR SELF-DRIVING
  The "costs" in AV planners are basically potential fields: cost rises near obstacles/lane edges,
  falls toward the lane center/goal. Optimization-based planners then minimize this cost.
  Pure potential fields as THE planner is rare for cars (they're non-holonomic, and local minima).

WHAT TO TRY
  Left panel reaches the goal; right panel gets trapped. Increase K_REP or INFLUENCE.
"""
import numpy as np
import matplotlib.pyplot as plt

K_ATT, K_REP, INFLUENCE = 1.0, 3.0, 2.0
STEP, MAX_ITERS = 0.05, 600
GOAL = np.array([9.0, 5.0])
START = np.array([1.0, 5.0])

SCENES = {
    "Obstacles off-axis: reaches goal": [(4, 6.2, 0.8), (6.5, 3.5, 0.8)],
    "Obstacle dead-ahead: LOCAL MINIMUM": [(5, 5.0, 1.0)],
}


def force(p, obstacles):
    f = K_ATT * (GOAL - p)
    for cx, cy, r in obstacles:
        diff = p - np.array([cx, cy])
        d = max(np.linalg.norm(diff) - r, 1e-3)          # distance to obstacle surface
        if d < INFLUENCE:
            f += K_REP * (1 / d - 1 / INFLUENCE) / d**2 * diff / (np.linalg.norm(diff) + 1e-9)
    return f


def descend(obstacles):
    p, path = START.copy(), [START.copy()]
    for _ in range(MAX_ITERS):
        f = force(p, obstacles)
        p = p + STEP * f / max(np.linalg.norm(f), 1.0)    # cap the step size
        path.append(p.copy())
        if np.linalg.norm(p - GOAL) < 0.1:
            break
    return np.array(path)


def main():
    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    gx, gy = np.meshgrid(np.linspace(0, 10, 25), np.linspace(0, 10, 25))
    for ax, (title, obs) in zip(axs, SCENES.items()):
        F = np.array([[force(np.array([x, y]), obs) for x, y in zip(rx, ry)] for rx, ry in zip(gx, gy)])
        mag = np.linalg.norm(F, axis=2, keepdims=True) + 1e-9
        Fn = F / mag                                       # normalize arrows for readability
        ax.quiver(gx, gy, Fn[..., 0], Fn[..., 1], color="gray", alpha=0.6)
        for cx, cy, r in obs:
            ax.add_patch(plt.Circle((cx, cy), r, color="k"))
        path = descend(obs)
        ax.plot(path[:, 0], path[:, 1], "r-", lw=2)
        ax.plot(*START, "go", ms=10); ax.plot(*GOAL, "m*", ms=15)
        reached = np.linalg.norm(path[-1] - GOAL) < 0.1
        print(f"{title:40s} -> {'REACHED goal' if reached else 'STUCK at ' + str(path[-1].round(2))}"
              f" after {len(path)} steps")
        ax.set_title(title); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_aspect("equal")
    fig.tight_layout()
    if plt.get_backend().lower() == "agg":
        fig.savefig(__file__.replace(".py", ".png"), dpi=80)
    else:
        plt.show()


if __name__ == "__main__":
    main()
