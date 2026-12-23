"""
06 - Trajectory Tracking: Feedforward + Feedback (and Computed Torque)
=======================================================================

BIG IDEA
  Feedback (PID) only reacts AFTER an error appears -> when chasing a MOVING target it always lags.
  Feedforward uses a model to predict the effort needed for the reference motion and applies
  it up front. Feedback then only cleans up the small leftover error (model errors, disturbances).

        u = u_feedforward(reference)   +   u_feedback(error)
            "what I expect to need"        "correction for surprises"

  Computed torque (a.k.a. inverse dynamics control) for a robot arm/pendulum:
        tau = M(q) * [ q_ddot_ref + Kp*e + Kd*e_dot ]  +  C(q, q_dot) + G(q)
    i.e. use the dynamics model (03_pendulum_dynamics.py) to CANCEL gravity/inertia, so the
    remaining system looks like a simple "double integrator" that PD handles perfectly.

  Demo: pendulum must follow a sinusoidal angle trajectory. Three controllers:
    1) PD only                       -> lags & droops (fights gravity with error)
    2) PD + gravity compensation      -> better, still lags (doesn't anticipate acceleration)
    3) Computed torque (full model)   -> tracks almost perfectly
  Then MODEL_ERROR makes the model wrong -> feedback still saves you (that's why we keep both).

WHY IT MATTERS FOR SELF-DRIVING
  Speed control: u = (mass * a_ref + drag(v) + grade force)  [feedforward]  + PID(v error).
  Steering:  delta_ff = atan(L * path_curvature)  [feedforward for the curve] + feedback on
  lateral/heading error. Without the feedforward, the car always cuts or drifts wide on curves.

WHAT TO TRY
  Increase MODEL_ERROR to 0.3 (model thinks mass is 30% off). Lower KP/KD.
"""
import numpy as np
import matplotlib.pyplot as plt

G, L, M, B = 9.81, 1.0, 1.0, 0.1   # true pendulum: gravity, length, mass, friction
MODEL_ERROR = 0.0                  # fraction by which our model's mass is wrong
KP, KD = 25.0, 10.0
DT, T_END = 0.002, 6.0


def reference(t):
    """Desired angle, angular velocity, angular acceleration (a swing)."""
    A, w = np.deg2rad(60), 2.0
    return A * np.sin(w * t), A * w * np.cos(w * t), -A * w**2 * np.sin(w * t)


def true_dynamics(th, om, tau):
    return -(G / L) * np.sin(th) - B * om + tau / (M * L**2)


def controller(kind, th, om, t):
    r, rd, rdd = reference(t)
    e, ed = r - th, rd - om
    m = M * (1 + MODEL_ERROR)                  # our (possibly wrong) model of the mass
    if kind == "PD only":
        return KP * e + KD * ed
    if kind == "PD + gravity comp":
        return KP * e + KD * ed + m * G * L * np.sin(th)
    if kind == "computed torque":
        # desired accel = reference accel (feedforward) + PD correction (feedback)
        a_cmd = rdd + KP * e + KD * ed
        return m * L**2 * a_cmd + m * G * L * np.sin(th) + B * om * m * L**2


def simulate(kind):
    th, om = 0.0, reference(0)[1]
    log = []
    for i in range(int(T_END / DT)):
        t = i * DT
        tau = controller(kind, th, om, t)
        om += true_dynamics(th, om, tau) * DT
        th += om * DT
        log.append((t, th, reference(t)[0]))
    return np.array(log)


def main():
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for kind in ["PD only", "PD + gravity comp", "computed torque"]:
        log = simulate(kind)
        err = np.rad2deg(log[:, 2] - log[:, 1])
        print(f"{kind:20s}  RMS tracking error = {np.sqrt(np.mean(err**2)):6.3f} deg")
        ax1.plot(log[:, 0], np.rad2deg(log[:, 1]), label=kind)
        ax2.plot(log[:, 0], err, label=kind)
    ax1.plot(log[:, 0], np.rad2deg(log[:, 2]), "k--", label="reference")
    ax1.set_ylabel("angle (deg)"); ax1.legend(); ax1.grid(True)
    ax1.set_title(f"Tracking a moving target (model error = {MODEL_ERROR:.0%})")
    ax2.set_ylabel("error (deg)"); ax2.set_xlabel("time (s)"); ax2.grid(True)
    fig.tight_layout()
    if plt.get_backend().lower() == "agg":
        fig.savefig(__file__.replace(".py", ".png"), dpi=80)
    else:
        plt.show()


if __name__ == "__main__":
    main()
