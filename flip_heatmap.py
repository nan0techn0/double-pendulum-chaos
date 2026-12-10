"""Map the first time either arm reaches an upright position."""
import argparse
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy.integrate import solve_ivp

from double_pendulum import L1, L2, derivatives, g, m1, m2

FORBIDDEN, NO_FLIP, FLIPPED = range(3)
A = g * (m1 + m2) * L1
B = g * m2 * L2
ENERGY_THRESHOLD = 2 * min(A, B)
ANGLE_ATOL = 8 * np.finfo(float).eps * np.pi
ENERGY_ATOL = 8 * np.finfo(float).eps * (A + B)


def potential(theta1, theta2):
    return A * (1 - np.cos(theta1)) + B * (1 - np.cos(theta2))


def upper_upright(time, state):
    return np.pi - abs(state[0])


def lower_upright(time, state):
    return np.pi - abs(state[2])


for event in (upper_upright, lower_upright):
    event.terminal = True
    event.direction = -1


def first_flip(theta1, theta2, *, duration, method, rtol, atol, max_step):
    """Return an outcome code and a time, with NaN for unobserved flips."""
    # Periodicity lets each trajectory use ±pi as its two nearest upright angles.
    angles = (np.array([theta1, theta2]) + np.pi) % (2 * np.pi) - np.pi
    if np.any(np.pi - np.abs(angles) <= ANGLE_ATOL):
        return FLIPPED, 0.0
    if potential(*angles) < ENERGY_THRESHOLD - ENERGY_ATOL:
        return FORBIDDEN, np.nan

    solution = solve_ivp(
        derivatives, (0, duration), [angles[0], 0, angles[1], 0],
        events=(upper_upright, lower_upright), method=method,
        rtol=rtol, atol=atol, max_step=max_step,
    )
    if not solution.success:
        raise RuntimeError(f"Integration failed at ({theta1:g}, {theta2:g}): {solution.message}")
    if solution.status == 1:
        return FLIPPED, solution.t[-1]
    return NO_FLIP, np.nan


def sweep(theta1, theta2, **settings):
    outcomes = np.empty((len(theta2), len(theta1)), dtype=np.uint8)
    times = np.empty_like(outcomes, dtype=float)
    for row, lower in enumerate(theta2):
        for col, upper in enumerate(theta1):
            outcomes[row, col], times[row, col] = first_flip(upper, lower, **settings)
    return outcomes, times


def plot_heatmap(theta1, theta2, outcomes, times, duration):
    fig, ax = plt.subplots(figsize=(8.5, 7), layout="constrained")
    forbidden_color = "#d9dde3"
    no_flip_color = "#272635"
    boundary_color = "#d14e20"
    categories = np.ma.masked_equal(outcomes, FLIPPED)
    ax.pcolormesh(theta1, theta2, categories, shading="nearest",
                  cmap=ListedColormap([forbidden_color, no_flip_color]),
                  vmin=-0.5, vmax=1.5, rasterized=True)
    observed = ax.pcolormesh(theta1, theta2, np.ma.masked_invalid(times),
                             shading="nearest", cmap="viridis", vmin=0,
                             vmax=duration, rasterized=True)
    fig.colorbar(observed, ax=ax, label="First-flip time (s)")

    fine_1 = np.linspace(theta1[0], theta1[-1], 600)
    fine_2 = np.linspace(theta2[0], theta2[-1], 600)
    energy = potential(fine_1[None, :], fine_2[:, None])
    if energy.min() < ENERGY_THRESHOLD < energy.max():
        ax.contour(fine_1, fine_2, energy, levels=[ENERGY_THRESHOLD],
                   colors=[boundary_color], linewidths=1.4)
    ax.set(xlabel="Initial upper-arm angle (rad)", ylabel="Initial lower-arm angle (rad)",
           xlim=(theta1[0], theta1[-1]), ylim=(theta2[0], theta2[-1]), aspect="equal",
           title=f"Double pendulum first-flip time\nReleased from rest · {duration:g} s observation window")
    ax.legend(handles=[
        Patch(facecolor="none", edgecolor="none", label="Flip detected (see colour bar)"),
        Patch(facecolor=forbidden_color, edgecolor="#667080", label="Energetically forbidden"),
        Patch(facecolor=no_flip_color, label="No flip observed"),
        Line2D([], [], color=boundary_color, label="Analytical energy boundary"),
    ], loc="upper center", bbox_to_anchor=(0.5, -0.11), ncols=2, frameon=False)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, nargs=2, default=(51, 51),
                        metavar=("N1", "N2"), help="samples per arm, including endpoints")
    parser.add_argument("--domain", type=float, nargs=4,
                        default=(-np.pi, np.pi, -np.pi, np.pi),
                        metavar=("MIN1", "MAX1", "MIN2", "MAX2"), help="angle bounds in radians")
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--method", choices=("DOP853", "RK45", "Radau"), default="DOP853")
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--atol", type=float, default=1e-10)
    parser.add_argument("--max-step", type=float, default=0.05)
    parser.add_argument("--output", type=Path, default=Path("first_flip"),
                        help="output file prefix")
    args = parser.parse_args()
    if min(args.grid) < 2:
        parser.error("each grid dimension must be at least 2")
    low1, high1, low2, high2 = args.domain
    if not np.isfinite(args.domain).all() or not (low1 < high1 and low2 < high2):
        parser.error("each angular domain needs finite, increasing bounds")
    settings = {name: getattr(args, name) for name in
                ("duration", "method", "rtol", "atol", "max_step")}
    for name in ("duration", "rtol", "atol", "max_step"):
        if not np.isfinite(settings[name]) or settings[name] <= 0:
            parser.error(f"{name} must be finite and positive")

    theta1 = np.linspace(low1, high1, args.grid[0])
    theta2 = np.linspace(low2, high2, args.grid[1])
    start = perf_counter()
    outcomes, times = sweep(theta1, theta2, **settings)
    sweep_seconds = perf_counter() - start
    fig = plot_heatmap(theta1, theta2, outcomes, times, args.duration)
    pdf_path = Path(f"{args.output}.pdf")
    data_path = Path(f"{args.output}.npz")
    fig.savefig(pdf_path, dpi=300)
    plt.close(fig)
    np.savez_compressed(
        data_path, theta1_rad=theta1, theta2_rad=theta2, outcome=outcomes,
        first_flip_seconds=times, energy_threshold_j=ENERGY_THRESHOLD,
        outcome_names=["energetically forbidden", "no flip observed", "flip detected"],
        g=g, m1=m1, m2=m2, L1=L1, L2=L2, sweep_seconds=sweep_seconds, **settings,
    )
    counts = np.bincount(outcomes.ravel(), minlength=3)
    print(f"{times.size} configurations in {sweep_seconds:.2f} s (sweep), "
          f"{perf_counter() - start:.2f} s including output")
    print(f"Energetically forbidden: {counts[FORBIDDEN]} | "
          f"No flip observed: {counts[NO_FLIP]} | Flip detected: {counts[FLIPPED]}")
    print(f"Saved {pdf_path} and {data_path}")


if __name__ == "__main__":
    main()
