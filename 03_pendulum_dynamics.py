"""
03 - Equations of Motion (Dynamics) with a Pendulum
====================================================

BIG IDEA
  Kinematics = geometry of motion (where things are). Dynamics = WHY they move (forces/torques).
  A dynamics model is a function:   acceleration = f(state, input)
  Then a simulator just integrates it, over and over, in tiny time steps dt:
        velocity += acceleration * dt
        position += velocity * dt
  That's it. Every robot simulator is this loop with a fancier f().

  Where does f() come from?
    - Newton-Euler: F = m a, torque = I * alpha, applied body by body.
    - Euler-Lagrange: write energy (kinetic T - potential V), turn the crank of a formula.
  Both give the same answer. For a pendulum (mass m on massless rod of length L):
        theta_ddot = -(g/L) sin(theta) - b*theta_dot + tau / (m L^2)
                      gravity pulls down    friction      motor torque
  For a multi-joint arm it's the famous matrix form:
        M(q) q_ddot + C(q, q_dot) q_dot + G(q) = tau
        mass/inertia    Coriolis/centrifugal  gravity   motor torques

WHY IT MATTERS FOR SELF-DRIVING
  Car "dynamics" = tire forces, mass, yaw inertia. Planners mostly use the simpler *kinematic*
  bicycle model (next script); controllers at high speed need the *dynamic* one (tire slip).
  Knowing "model -> integrate -> simulate" is how you test any controller.

WHAT TO TRY
  - Set DT = 0.05 and see plain (explicit) Euler gain energy & blow up; semi-implicit stays sane.
  - Set FRICTION = 0.5 to see damping. Set TORQUE to hold the pendulum sideways (m*g*L).

Notes:
- kinematic is concerned with motion, dynamic is concerned with forces / energy of system 
- explicit euler and semi-implicit are methods to simulate a system's dynamic
- 

"""
import numpy as np
import matplotlib.pyplot as plt

G, L, M = 9.81, 1.0, 1.0
FRICTION = 0.0
TORQUE = 0.0
THETA0 = np.deg2rad(60)   # start angle (0 = hanging straight down)
DT = 0.05
T_END = 10.0


def accel(theta, omega, tau):
    """The dynamics model: given state + input, return angular acceleration."""
    return -(G / L) * np.sin(theta) - FRICTION * omega + tau / (M * L**2)


def simulate(semi_implicit):
    theta, omega = THETA0, 0.0
    out = []
    for _ in range(int(T_END / DT)):
        a = accel(theta, omega, TORQUE)
        if semi_implicit:            # update velocity first, then use NEW velocity
            omega += a * DT
            theta += omega * DT
        else:                        # plain explicit Euler: uses OLD velocity
            theta, omega = theta + omega * DT, omega + a * DT
        energy = 0.5 * M * (L * omega)**2 + M * G * L * (1 - np.cos(theta))
        out.append((theta, omega, energy))
    return np.array(out)


def main():
    t = np.arange(int(T_END / DT)) * DT
    explicit, semi = simulate(False), simulate(True)
    print(f"Start energy: {semi[0, 2]:.3f} J")
    print(f"End energy  explicit Euler: {explicit[-1, 2]:.3f} J   semi-implicit: {semi[-1, 2]:.3f} J")
    print("(no friction -> true energy is constant; explicit Euler drifts upward)")

    fig, axs = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    axs[0].plot(t, np.rad2deg(semi[:, 0]), label="semi-implicit")
    axs[0].plot(t, np.rad2deg(explicit[:, 0]), "--", label="explicit Euler")
    axs[0].set_ylabel("angle (deg)"); axs[0].legend()
    axs[1].plot(t, semi[:, 1]); axs[1].set_ylabel("ang. velocity (rad/s)")
    axs[2].plot(t, semi[:, 2], label="semi-implicit")
    axs[2].plot(t, explicit[:, 2], "--", label="explicit Euler")
    axs[2].set_ylabel("energy (J)"); axs[2].set_xlabel("time (s)"); axs[2].legend()
    axs[0].set_title("Pendulum: torque -> acceleration -> velocity -> position")
    fig.tight_layout()
    if plt.get_backend().lower() == "agg":
        fig.savefig(__file__.replace(".py", ".png"), dpi=80)
    else:
        plt.show()


if __name__ == "__main__":
    main()
