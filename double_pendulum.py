"""Two double pendulums with nearly identical initial conditions."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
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
initial_angle_offset_rad = 0.001
initial_a = [np.radians(120), 0, np.radians(-10), 0]
initial_b = initial_a.copy()
initial_b[0] += initial_angle_offset_rad
comparison_label = f"Run B first-arm offset from Run A: {initial_angle_offset_rad:+.6g} rad"


def simulate(initial):
    sol = solve_ivp(derivatives, (t[0], t[-1]), initial,
                    t_eval=t, method="DOP853", rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y


def positions(state):
    theta1, _, theta2, _ = state
    x1 = L1 * np.sin(theta1)
    y1 = -L1 * np.cos(theta1)
    x2 = x1 + L2 * np.sin(theta2)
    y2 = y1 - L2 * np.cos(theta2)
    return x1, y1, x2, y2


def mechanical_energy(state, coordinates):
    theta1, omega1, theta2, omega2 = state
    _, y1, _, y2 = coordinates
    speed1_sq = (L1 * omega1) ** 2
    speed2_sq = (speed1_sq + (L2 * omega2) ** 2
                 + 2 * L1 * L2 * omega1 * omega2 * np.cos(theta1 - theta2))
    kinetic = 0.5 * (m1 * speed1_sq + m2 * speed2_sq)
    # Set the potential energy to zero with both arms pointing straight down.
    potential = g * (m1 * (y1 + L1) + m2 * (y2 + L1 + L2))
    return kinetic, potential, kinetic + potential


def main(*, figure_dir=None):
    state_a = simulate(initial_a)
    state_b = simulate(initial_b)
    a = positions(state_a)
    b = positions(state_b)
    separation = np.hypot(a[2] - b[2], a[3] - b[3])

    # Animate both pendulums on the same axes.
    fig, ax = plt.subplots(figsize=(7, 7))
    limit = 1.1 * (L1 + L2)
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal",
           xlabel="x (m)", ylabel="y (m)", title=f"Double pendulum comparison\n{comparison_label}")
    ax.grid(alpha=0.2)
    line_a, = ax.plot([], [], "o-", lw=2, label="Run A (baseline)")
    line_b, = ax.plot([], [], "o-", lw=2, alpha=0.7, label="Run B (offset)")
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
            title=f"Distance between the two lower masses\n{comparison_label}")
    ax2.grid(alpha=0.25)
    fig2.tight_layout()

    # Use matching run colours across the animation and diagnostic plots.
    fig_energy, energy_axes = plt.subplots(2, 2, sharex=True, figsize=(10, 7),
                                           layout="constrained")
    fig_energy.suptitle(f"Mechanical energy\n{comparison_label}")
    for axis, title in zip(energy_axes.flat, ("Kinetic energy", "Potential energy",
                                            "Total energy", "Total energy drift")):
        axis.set(title=title, ylabel="Energy (J)")
        axis.grid(alpha=0.25)
    for axis in energy_axes[-1]:
        axis.set_xlabel("Time (s)")
    drift_ax = energy_axes[1, 1]
    drift_ax.set_ylabel("Change from initial total (J)")

    fig_phase, phase_axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    fig_phase.suptitle(f"Phase-space projections\n{comparison_label}")
    for arm, axis in enumerate(phase_axes, start=1):
        axis.set(title=f"Arm {arm}", xlabel="Unwrapped angle (rad)",
                 ylabel="Angular velocity (rad/s)")
        axis.grid(alpha=0.25)

    for state, coordinates, artist, style in ((state_a, a, line_a, "-"),
                                              (state_b, b, line_b, "--")):
        label = artist.get_label()
        color = artist.get_color()
        kinetic, potential, total = mechanical_energy(state, coordinates)
        drift = total - total[0]
        max_drift = np.max(np.abs(drift))
        for axis, values in zip(energy_axes.flat, (kinetic, potential, total, drift)):
            axis.plot(t, values, color=color, linestyle=style, label=label)
        drift_ax.lines[-1].set_label(f"{label}: max |drift| {max_drift:.2e} J")
        for i, axis in enumerate(phase_axes):
            theta, omega = state[2 * i:2 * i + 2]
            axis.plot(theta, omega, color=color, linestyle=style, lw=1, label=label)

    energy_axes[0, 0].legend()
    drift_ax.legend(fontsize="small")
    phase_axes[0].legend()
    if figure_dir is None:
        plt.show()
    else:
        figure_dir.mkdir(parents=True, exist_ok=True)
        for name, figure in (("trajectory_separation", fig2), ("mechanical_energy", fig_energy),
                             ("phase_space", fig_phase)):
            figure.savefig(figure_dir / f"{name}.png", dpi=180)
        # Save a real-time excerpt from the simulated states at 10 frames/s.
        excerpt = FuncAnimation(fig, update, frames=range(0, 801, 5), interval=100, blit=True)
        excerpt.save(figure_dir / "double_pendulum.gif", writer=PillowWriter(fps=10), dpi=75)
        plt.close("all")


if __name__ == "__main__":
    main()
