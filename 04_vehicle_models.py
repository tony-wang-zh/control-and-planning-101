"""
04 - Mobile Robot Models: Unicycle, Kinematic Bicycle, Non-holonomic Constraints
=================================================================================

BIG IDEA
  State of a car on the ground: (x, y, yaw).  3 numbers.
  But you only have 2 controls: speed v and steering angle delta.
  And a car CANNOT slide sideways (tires don't roll that way). That rule is a constraint on
  VELOCITY, not position:   sideways_velocity = 0.  ->  "NON-HOLONOMIC".
  Consequence: you can still reach ANY (x, y, yaw) - but maybe not directly (parallel parking!).
  A "holonomic" robot (omni-wheels, drone in 2D) can move in any direction instantly.

  Unicycle model (diff-drive robot, Roomba):   inputs v, omega (turn rate)
        x'   = v cos(yaw)
        y'   = v sin(yaw)
        yaw' = omega
  Kinematic bicycle model (car, rear-axle reference):  inputs v, delta (steering angle)
        x'   = v cos(yaw)
        y'   = v sin(yaw)
        yaw' = v / L * tan(delta)       L = wheelbase
    -> turn rate depends on speed! Parked car can't rotate in place.
    -> constant steering gives a circle of radius R = L / tan(delta).
    -> max steering => minimum turning radius => paths need curvature <= 1/R_min.

WHY IT MATTERS FOR SELF-DRIVING
  The kinematic bicycle model is THE default model for AV planning and for controllers like
  pure pursuit, Stanley, and MPC (scripts 08, 09, 14). Its "kinematic" assumption (no tire slip)
  is good at low/moderate lateral acceleration; at high speed you switch to a dynamic bicycle model.

WHAT TO TRY
  Change WHEELBASE or MAX_STEER and see the turning circles and parallel-park maneuver change.
"""
import numpy as np
import matplotlib.pyplot as plt

WHEELBASE = 2.7                 # meters (typical sedan)
MAX_STEER = np.deg2rad(35)
DT = 0.05


def bicycle_step(state, v, delta):
    x, y, yaw = state
    return np.array([x + v * np.cos(yaw) * DT,
                     y + v * np.sin(yaw) * DT,
                     yaw + v / WHEELBASE * np.tan(delta) * DT])


def unicycle_step(state, v, omega):
    x, y, yaw = state
    return np.array([x + v * np.cos(yaw) * DT, y + v * np.sin(yaw) * DT, yaw + omega * DT])


def rollout(step_fn, state, commands):
    """commands = list of (u1, u2, duration). Returns array of states."""
    traj = [state]
    for u1, u2, dur in commands:
        for _ in range(int(dur / DT)):
            traj.append(step_fn(traj[-1], u1, u2))
    return np.array(traj)


def draw_heading(ax, traj, every=20, color="k"):
    for x, y, yaw in traj[::every]:
        ax.arrow(x, y, 0.5 * np.cos(yaw), 0.5 * np.sin(yaw), head_width=0.2, color=color)


def main():
    fig, axs = plt.subplots(1, 3, figsize=(16, 5))

    # 1) Constant steering -> circles. Radius = L / tan(delta)
    ax = axs[0]
    for deg in [5, 10, 20, 35]:
        d = np.deg2rad(deg)
        traj = rollout(bicycle_step, np.zeros(3), [(5.0, d, 12.0)])
        ax.plot(traj[:, 0], traj[:, 1], label=f"delta={deg} deg, R={WHEELBASE/np.tan(d):.1f} m")
    ax.set_title("Bicycle model: constant steering = circle"); ax.legend(fontsize=8)

    # 2) Unicycle CAN turn in place (v=0, omega>0); bicycle cannot (yaw' = v/L tan(delta) = 0).
    ax = axs[1]
    uni = rollout(unicycle_step, np.zeros(3), [(2, 0, 2), (0, 1.57, 1), (2, 0, 2)])
    bic = rollout(bicycle_step, np.zeros(3), [(2, 0, 2), (0, MAX_STEER, 1), (2, MAX_STEER, 2.5)])
    ax.plot(uni[:, 0], uni[:, 1], "b", label="unicycle: stop, spin 90deg, go")
    ax.plot(bic[:, 0], bic[:, 1], "r", label="bicycle: stop, steer, go (must arc)")
    draw_heading(ax, uni, 15, "b"); draw_heading(ax, bic, 15, "r")
    ax.set_title("Turning in place: unicycle yes, car no"); ax.legend(fontsize=8)

    # 3) Goal: end up 2 m to the LEFT, same heading. Holonomic: just slide. Car: parallel park.
    ax = axs[2]
    ax.plot([0, 0], [0, 2], "g--", lw=2, label="holonomic: slide sideways")
    R, v, shift = WHEELBASE / np.tan(MAX_STEER), 2.0, 2.0
    arc = np.arccos(1 - shift / (2 * R))         # how much to turn on each arc (geometry)
    park = rollout(bicycle_step, np.zeros(3), [
        (v, MAX_STEER, arc * R / v),             # forward, steer left (swing nose left)
        (v, -MAX_STEER, arc * R / v),            # forward, steer right (straighten out)
        (-v, 0.0, 2 * R * np.sin(arc) / v),      # back up straight to original x
    ])
    ax.plot(park[:, 0], park[:, 1], "r", label="car: S-maneuver + reverse")
    draw_heading(ax, park, 12, "r")
    print(f"Car final pose: x={park[-1,0]:.2f}, y={park[-1,1]:.2f}, yaw={np.rad2deg(park[-1,2]):.1f} deg")
    ax.set_title("Non-holonomic: can't move sideways directly"); ax.legend(fontsize=8)

    for ax in axs:
        ax.set_aspect("equal"); ax.grid(True)
    print(f"Minimum turning radius = L / tan(max_steer) = {WHEELBASE/np.tan(MAX_STEER):.2f} m")
    fig.tight_layout()
    if plt.get_backend().lower() == "agg":
        fig.savefig(__file__.replace(".py", ".png"), dpi=80)
    else:
        plt.show()


if __name__ == "__main__":
    main()
