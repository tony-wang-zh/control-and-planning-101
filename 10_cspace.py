"""
10 - Configuration Space (C-space)
===================================

BIG IDEA
  Configuration = the minimum set of numbers that pins down the robot's pose.
    - Disc robot in a plane:  (x, y)              -> 2D C-space
    - Car:                    (x, y, yaw)         -> 3D C-space
    - 2-link arm:             (q1, q2)            -> 2D C-space (angles!)
  C-space trick: instead of asking "does this robot SHAPE hit an obstacle?", precompute which
  CONFIGURATIONS collide (C-obstacles). Then the robot is just a POINT moving in C-space, and
  any point-planner (A*, RRT, ...) works.

  For a disc robot of radius r: C-obstacle = obstacle "grown" by r. Formally that's the
  MINKOWSKI SUM  obstacle (+) robot_shape  (slide the robot shape around the obstacle border and
  take everything it covers). Yes - that's where you remember Minkowski sums from.
  For a robot that can rotate (car), the grown shape depends on yaw -> 3D C-space.
  For an arm, a simple round obstacle in the workspace becomes a weird blob in (q1, q2) space.

WHY IT MATTERS FOR SELF-DRIVING
  Costmaps "inflate" obstacles by the car's radius so the planner can treat the car as a point.
  Real AV planners often approximate the car footprint as 2-4 overlapping circles along its
  length and inflate by the circle radius -> cheap, accurate collision checks with yaw.

WHAT TO TRY
  Change ROBOT_RADIUS. Move/resize the arm's obstacle ARM_OBS and watch the C-space blob change.
"""
import numpy as np
import matplotlib.pyplot as plt

ROBOT_RADIUS = 0.8                                    # try 1.2: no longer fits the gap
RECTS = [(3, 2, 5, 7), (7, 0, 9, 4), (6, 7, 9, 8)]     # obstacles as (xmin, ymin, xmax, ymax)
L1, L2 = 1.0, 0.8
ARM_OBS = (1.0, 0.9, 0.3)                             # circle obstacle (cx, cy, radius)


def dist_to_rect(x, y, r):
    xmin, ymin, xmax, ymax = r
    dx = np.maximum.reduce([xmin - x, np.zeros_like(x), x - xmax])
    dy = np.maximum.reduce([ymin - y, np.zeros_like(y), y - ymax])
    return np.hypot(dx, dy)


def arm_collides(q1, q2, samples=15):
    """Check points along both links against the circular obstacle."""
    cx, cy, rad = ARM_OBS
    s = np.linspace(0, 1, samples)
    ex, ey = L1 * np.cos(q1), L1 * np.sin(q1)
    xs = np.concatenate([s * ex, ex + s * L2 * np.cos(q1 + q2)])
    ys = np.concatenate([s * ey, ey + s * L2 * np.sin(q1 + q2)])
    return np.any(np.hypot(xs - cx, ys - cy) < rad)


def main():
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.8))

    # --- Disc robot: workspace vs C-space ---
    gx, gy = np.meshgrid(np.linspace(0, 10, 300), np.linspace(0, 10, 300))
    d = np.min([dist_to_rect(gx, gy, r) for r in RECTS], axis=0)
    for ax, title in [(axs[0], "Workspace: robot is a DISC"),
                      (axs[1], f"C-space: obstacles grown by r={ROBOT_RADIUS}, robot is a POINT")]:
        for (x0, y0, x1, y1) in RECTS:
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, color="k"))
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_aspect("equal"); ax.set_title(title, fontsize=9)
    axs[0].add_patch(plt.Circle((6, 3), ROBOT_RADIUS, color="tab:blue", alpha=0.6))
    axs[0].text(6, 3, "fits?", ha="center")
    axs[1].contourf(gx, gy, d <= ROBOT_RADIUS, levels=[0.5, 1], colors=["salmon"])
    axs[1].plot(6, 3, "bo")
    free = d[np.argmin(abs(gy[:, 0] - 3)), np.argmin(abs(gx[0] - 6))] > ROBOT_RADIUS
    print(f"Disc at (6, 3): {'free' if free else 'COLLISION'} "
          f"(gap between obstacles is 2 m, robot diameter is {2*ROBOT_RADIUS} m)")

    # --- 2-link arm: workspace vs joint space ---
    ax = axs[2]
    ax.add_patch(plt.Circle(ARM_OBS[:2], ARM_OBS[2], color="k"))
    for q1, q2 in [(0.2, 0.3), (1.5, -0.8), (0.9, 0.2)]:
        ex, ey = L1 * np.cos(q1), L1 * np.sin(q1)
        hx, hy = ex + L2 * np.cos(q1 + q2), ey + L2 * np.sin(q1 + q2)
        c = "r" if arm_collides(q1, q2) else "g"
        ax.plot([0, ex, hx], [0, ey, hy], "o-", color=c, lw=3)
    ax.set_xlim(-2, 2); ax.set_ylim(-2, 2); ax.set_aspect("equal")
    ax.set_title("Arm workspace (red = colliding pose)", fontsize=9)

    qs = np.linspace(-np.pi, np.pi, 180)
    grid = np.array([[arm_collides(a, b) for a in qs] for b in qs])
    axs[3].imshow(grid, origin="lower", extent=[-np.pi, np.pi, -np.pi, np.pi], cmap="Reds")
    for q1, q2 in [(0.2, 0.3), (1.5, -0.8), (0.9, 0.2)]:
        axs[3].plot(q1, q2, "o", color="r" if arm_collides(q1, q2) else "g")
    axs[3].set_xlabel("q1 (rad)"); axs[3].set_ylabel("q2 (rad)")
    axs[3].set_title("Arm C-space: round obstacle -> odd blob", fontsize=9)
    print(f"Arm: {grid.mean():.1%} of joint space is in collision")

    fig.tight_layout()
    if plt.get_backend().lower() == "agg":
        fig.savefig(__file__.replace(".py", ".png"), dpi=80)
    else:
        plt.show()


if __name__ == "__main__":
    main()
