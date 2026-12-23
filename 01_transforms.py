"""
01 - Coordinate Transformations (SE(2), plus a quick look at 3D)
=================================================================

BIG IDEA
  A "pose" = position + orientation. We store it in one 3x3 matrix (2D) or 4x4 (3D):

        T = [ R  t ]      R = rotation (which way the frame faces)
            [ 0  1 ]      t = translation (where the frame's origin is)

  Multiplying matrices = chaining frames:  T_world_sensor = T_world_car @ T_car_sensor
  Read the subscripts like dominoes: world<-car, car<-sensor  =>  world<-sensor.
  The inverse flips direction: T_car_world = inv(T_world_car).

WHY IT MATTERS FOR SELF-DRIVING
  Lidar sees a pedestrian in the *lidar* frame. The planner needs it in the *map* frame.
  Control often works in the *car* frame ("the path is 0.4 m to my left").
  Every stack has a "TF tree" (map -> odom -> base_link -> lidar) and you chain transforms.

3D ROTATION OPTIONS (talking points)
  - Rotation matrix (3x3): unambiguous, easy to compose, but 9 numbers for 3 DOF.
  - Euler angles (roll, pitch, yaw): human-friendly, but order matters and suffer
    GIMBAL LOCK (at pitch = +-90 deg, roll and yaw do the same thing -> lose a DOF).
  - Quaternion (w, x, y, z): 4 numbers, no gimbal lock, smooth interpolation (slerp).
    Most robotics software (ROS) stores orientation as quaternions.
  - For a car on a road, yaw alone (SE(2)) is usually enough for planning/control.

WHAT TO TRY
  Change CAR_POSE / SENSOR_IN_CAR and see the obstacle's world position move.
"""
import numpy as np
import matplotlib.pyplot as plt

CAR_POSE = (4.0, 2.0, np.deg2rad(30))       # car in world: x, y, yaw
SENSOR_IN_CAR = (1.5, 0.0, np.deg2rad(0))   # lidar mounted 1.5 m ahead of car center
OBSTACLE_IN_SENSOR = np.array([5.0, 1.0])   # lidar sees something 5 m ahead, 1 m left


def se2(x, y, yaw):
    """Build a 3x3 homogeneous transform from (x, y, yaw)."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, x],
                     [s,  c, y],
                     [0,  0, 1]])


def se2_inv(T):
    """Inverse of a rigid transform: R^T and -R^T t (cheaper than np.linalg.inv)."""
    R, t = T[:2, :2], T[:2, 2]
    Ti = np.eye(3)
    Ti[:2, :2] = R.T
    Ti[:2, 2] = -R.T @ t
    return Ti


def apply(T, p):
    """Transform a 2D point: append 1 (homogeneous coords), multiply, drop the 1."""
    return (T @ np.array([p[0], p[1], 1.0]))[:2]


# ---------- 3D quaternion mini-demo ----------
def quat_from_axis_angle(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * axis])  # (w, x, y, z)


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2,
                     w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2,
                     w1*z2 + x1*y2 - y1*x2 + z1*w2])


def quat_rotate(q, v):
    """Rotate vector v by quaternion q:  q * v * q_conjugate."""
    q_conj = q * np.array([1, -1, -1, -1])
    return quat_mul(quat_mul(q, np.concatenate([[0], v])), q_conj)[1:]


def draw_frame(ax, T, name, length=1.0):
    o = T[:2, 2]
    ax.arrow(*o, *(T[:2, 0] * length), color="r", head_width=0.15)  # local x axis
    ax.arrow(*o, *(T[:2, 1] * length), color="g", head_width=0.15)  # local y axis
    ax.text(o[0] - 0.3, o[1] - 0.5, name)


def main():
    T_world_car = se2(*CAR_POSE)
    T_car_sensor = se2(*SENSOR_IN_CAR)
    T_world_sensor = T_world_car @ T_car_sensor          # chain: world<-car<-sensor

    obs_world = apply(T_world_sensor, OBSTACLE_IN_SENSOR)
    obs_car = apply(se2_inv(T_world_car), obs_world)     # back into car frame

    print("Obstacle in sensor frame:", OBSTACLE_IN_SENSOR)
    print("Obstacle in world  frame:", obs_world.round(3))
    print("Obstacle in car    frame:", obs_car.round(3), "(= sensor pt + 1.5 m in x)")

    # Quaternion: rotate x-axis 90 deg about z -> should become y-axis
    q = quat_from_axis_angle([0, 0, 1], np.deg2rad(90))
    print("\nQuaternion for 90deg yaw:", q.round(3))
    print("Rotate [1,0,0] by it ->", quat_rotate(q, np.array([1.0, 0, 0])).round(3))

    fig, ax = plt.subplots(figsize=(7, 6))
    draw_frame(ax, np.eye(3), "world", 1.5)
    draw_frame(ax, T_world_car, "car")
    draw_frame(ax, T_world_sensor, "lidar", 0.7)
    ax.plot(*obs_world, "ks", ms=10, label="obstacle")
    ax.plot(*zip(T_world_sensor[:2, 2], obs_world), "k:", label="lidar ray")
    ax.set_aspect("equal"); ax.grid(True); ax.legend()
    ax.set_xlim(-1, 12); ax.set_ylim(-1, 10)
    ax.set_title("SE(2): world <- car <- lidar   (red = local x, green = local y)")
    show(fig, __file__)


def show(fig, name):
    """Show the window, or save a PNG when running headless (MPLBACKEND=Agg)."""
    if plt.get_backend().lower() == "agg":
        fig.savefig(name.replace(".py", ".png"), dpi=80)
    else:
        plt.show()


if __name__ == "__main__":
    main()
