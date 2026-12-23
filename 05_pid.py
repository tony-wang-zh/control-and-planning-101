"""
05 - PID Control: what each gain does (and what "too high" looks like)
=======================================================================

BIG IDEA
  error = setpoint - measurement
  u = Kp * error  +  Ki * sum(error * dt)  +  Kd * d(error)/dt
      "present"       "past"                  "future (trend)"

  Scenario: a car must stop at a stop line 10 m ahead, ON A HILL (constant force pulling back).
  Plant: mass with friction,  accel = u - b*vel - hill.   Motor force limited to +-U_MAX.

  GAIN CHEAT SHEET (the thing you half-remembered):
    | raise...  | rise time | overshoot | oscillation          | steady-state error | notes
    | Kp        | faster    | more      | faster & bigger      | smaller, not zero  | too high -> unstable
    | Ki        | faster    | more      | slower, "wallowing"  | ELIMINATED         | windup w/ saturation
    | Kd        | ~         | less      | damped               | none               | amplifies sensor noise
  - Higher Kp => higher oscillation FREQUENCY (stiffer spring) and less damping.
  - Ki adds a slow pole: too much Ki => big, slow overshoot + oscillation.
  - Integrator WINDUP: while the motor is saturated, the integral keeps growing, then you
    overshoot massively. Fix: anti-windup (stop integrating when saturated / clamp the integral).
  - Kd acts on the measurement's derivative -> amplifies noise. Usually low-pass filtered.

WHY IT MATTERS FOR SELF-DRIVING
  Longitudinal control (throttle/brake to track a target speed) is very often PID + feedforward.
  Steering servo loops are PID. Interviewers love "what happens if Kp is too high?"

WHAT TO TRY
  Edit CASES. Set ANTI_WINDUP = False and look at the "high Ki" case. Raise NOISE_STD.
"""
import numpy as np
import matplotlib.pyplot as plt

SETPOINT = 10.0
FRICTION = 0.5
HILL = 1.0          # constant disturbance force (pulls car backward)
U_MAX = 8.0         # actuator saturation
NOISE_STD = 0.005   # position sensor noise (m)
D_FILTER = 0.1      # low-pass on derivative: 1.0 = no filter, smaller = smoother
ANTI_WINDUP = True
DT, T_END = 0.01, 30.0

CASES = {  # name: (Kp, Ki, Kd)
    "P (Kp=3)":            (3.0, 0.0, 0.0),
    "P high (Kp=12)":      (12.0, 0.0, 0.0),
    "PD (3, 0, 3)":        (3.0, 0.0, 3.0),
    "PID (3, 0.6, 3)":     (3.0, 0.6, 3.0),
    "PID high Ki (3,3,3)": (3.0, 3.0, 3.0),
}


class PID:
    def __init__(self, kp, ki, kd):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.integral, self.prev_err, self.deriv = 0.0, None, 0.0

    def update(self, err, dt):
        raw = 0.0 if self.prev_err is None else (err - self.prev_err) / dt
        self.deriv += D_FILTER * (raw - self.deriv)   # filtered derivative (tames noise)
        deriv = self.deriv
        self.prev_err = err
        u_unsat = self.kp * err + self.ki * (self.integral + err * dt) + self.kd * deriv
        u = np.clip(u_unsat, -U_MAX, U_MAX)
        # Anti-windup (conditional integration): only integrate if we're not saturated
        if not ANTI_WINDUP or u == u_unsat:
            self.integral += err * dt
        return u


def simulate(kp, ki, kd, rng):
    pos, vel = 0.0, 0.0
    pid = PID(kp, ki, kd)
    log = []
    for _ in range(int(T_END / DT)):
        measured = pos + rng.normal(0, NOISE_STD)
        u = pid.update(SETPOINT - measured, DT)
        acc = u - FRICTION * vel - HILL       # the plant (car on a hill)
        vel += acc * DT
        pos += vel * DT
        log.append((pos, u))
    return np.array(log)


def metrics(pos, t):
    overshoot = max(0.0, (pos.max() - SETPOINT) / SETPOINT * 100)
    rise = t[np.argmax(pos >= 0.9 * SETPOINT)] if (pos >= 0.9 * SETPOINT).any() else np.nan
    outside = np.where(np.abs(pos - SETPOINT) > 0.02 * SETPOINT)[0]
    settle = t[outside[-1]] if len(outside) and outside[-1] < len(t) - 1 else np.nan
    sse = SETPOINT - pos[-200:].mean()
    return rise, overshoot, settle, sse


def main():
    t = np.arange(int(T_END / DT)) * DT
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    print(f"{'case':22s} {'rise(s)':>8s} {'overshoot%':>11s} {'settle(s)':>10s} {'ss_err(m)':>10s}")
    for name, gains in CASES.items():
        log = simulate(*gains, np.random.default_rng(0))
        r, o, s, e = metrics(log[:, 0], t)
        settle = "never" if np.isnan(s) else f"{s:.2f}"
        print(f"{name:22s} {r:8.2f} {o:11.1f} {settle:>10s} {e:10.3f}")
        ax1.plot(t, log[:, 0], label=name)
        ax2.plot(t, log[:, 1], label=name, lw=0.8)
    ax1.axhline(SETPOINT, color="k", ls="--")
    ax1.set_ylabel("position (m)"); ax1.legend(); ax1.grid(True)
    ax1.set_title(f"PID stopping on a hill (anti-windup={ANTI_WINDUP}, noise={NOISE_STD} m)")
    ax2.axhline(U_MAX, color="gray", ls=":"); ax2.axhline(-U_MAX, color="gray", ls=":")
    ax2.set_ylabel("control u (force)"); ax2.set_xlabel("time (s)"); ax2.grid(True)
    print("(settle \"never\" = never stays within 2% of target)")
    print("\nNotes: P leaves a steady-state error (= HILL / Kp). Only the I term removes it.")
    print("       Kd terms make u noisy (bottom plot) because derivative amplifies sensor noise.")
    fig.tight_layout()
    if plt.get_backend().lower() == "agg":
        fig.savefig(__file__.replace(".py", ".png"), dpi=80)
    else:
        plt.show()


if __name__ == "__main__":
    main()
