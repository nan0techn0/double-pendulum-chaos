"""Two double pendulums with nearly identical initial conditions."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.integrate import solve_ivp

# Physical parameters (SI units)
g = 9.81
m1 = m2 = 1.0
L1 = L2 = 1.0
dt = 0.02
t = np.arange(0, 30 + dt / 2, dt)


def derivatives(t, state):
    theta1, omega1, theta2, omega2 = state
    delta = theta1 - theta2

    # Coupled equations of motion: A @ alpha = b
    A = np.array([
        [(m1 + m2) * L1, m2 * L2 * np.cos(delta)],
        [L1 * np.cos(delta), L2]
    ])
    b = np.array([
        -(m1 + m2) * g * np.sin(theta1)
        - m2 * L2 * omega2**2 * np.sin(delta),
        L1 * omega1**2 * np.sin(delta) - g * np.sin(theta2)
    ])
    alpha1, alpha2 = np.linalg.solve(A, b)
    return [omega1, alpha1, omega2, alpha2]


# Angles are measured from the downward vertical, in radians.
initial_a = [np.radians(120), 0, np.radians(-10), 0]
initial_b = initial_a.copy()
initial_b[0] += 0.001


def simulate(initial):
    sol = solve_ivp(derivatives, (t[0], t[-1]), initial,
                    t_eval=t, method="DOP853", rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    theta1, omega1, theta2, omega2 = sol.y
    x1 = L1 * np.sin(theta1)
    y1 = -L1 * np.cos(theta1)
    x2 = x1 + L2 * np.sin(theta2)
    y2 = y1 - L2 * np.cos(theta2)
    return x1, y1, x2, y2


a = simulate(initial_a)
b = simulate(initial_b)
separation = np.hypot(a[2] - b[2], a[3] - b[3])

# Animate both pendulums on the same axes.
fig, ax = plt.subplots(figsize=(7, 7))
limit = 1.1 * (L1 + L2)
ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal",
       xlabel="x (m)", ylabel="y (m)", title="Deterministic chaos: double pendulum")
ax.grid(alpha=0.2)
line_a, = ax.plot([], [], "o-", lw=2, label="Pendulum A")
line_b, = ax.plot([], [], "o-", lw=2, alpha=0.7, label="Pendulum B")
trail_a, = ax.plot([], [], lw=1, alpha=0.35, color=line_a.get_color())
trail_b, = ax.plot([], [], lw=1, alpha=0.35, color=line_b.get_color())
status = ax.text(0.02, 0.02, "", transform=ax.transAxes)
ax.legend(loc="upper right")


def update(i):
    for data, line, trail in [(a, line_a, trail_a), (b, line_b, trail_b)]:
        x1, y1, x2, y2 = data
        line.set_data([0, x1[i], x2[i]], [0, y1[i], y2[i]])
        start = max(0, i - 75)
        trail.set_data(x2[start:i+1], y2[start:i+1])
    status.set_text(f"Time: {t[i]:.2f} s | Separation: {separation[i]:.3f} m")
    return line_a, line_b, trail_a, trail_b, status


ani = FuncAnimation(fig, update, frames=len(t), interval=dt * 1000, blit=True)

# Optional: uncomment to export a video (requires FFmpeg installed).
# ani.save("double_pendulum.mp4", writer="ffmpeg", fps=round(1 / dt))

# A second figure shows how far apart the lower masses become.
fig2, ax2 = plt.subplots(figsize=(8, 4))
ax2.plot(t, separation)
ax2.set(xlabel="Time (s)", ylabel="Separation (m)",
        title="Distance between the two lower masses")
ax2.grid(alpha=0.25)
fig2.tight_layout()
plt.show()
