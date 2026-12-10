"""Parallel fixed-step RK4 first-flip heatmap."""
import argparse
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from numba import config, njit, prange, set_num_threads, types

from double_pendulum import L1, L2, g, m1, m2
from flip_heatmap import (A, ANGLE_ATOL, B, ENERGY_ATOL, ENERGY_THRESHOLD,
                          FLIPPED, FORBIDDEN, NO_FLIP, plot_heatmap)

DEFAULT_STEP = 0.002
DEFAULT_THREADS = min(8, config.NUMBA_NUM_THREADS)


@njit
def rhs(state):
    theta1, omega1, theta2, omega2 = state
    cos_delta = np.cos(theta1 - theta2)
    sin_delta = np.sin(theta1 - theta2)
    # Solve the same 2×2 system as double_pendulum.derivatives without allocating.
    a11 = (m1 + m2) * L1
    a12 = m2 * L2 * cos_delta
    a21 = L1 * cos_delta
    a22 = L2
    b1 = -(m1 + m2) * g * np.sin(theta1) - m2 * L2 * omega2**2 * sin_delta
    b2 = L1 * omega1**2 * sin_delta - g * np.sin(theta2)
    det = a11 * a22 - a12 * a21
    return omega1, (b1 * a22 - a12 * b2) / det, omega2, (a11 * b2 - b1 * a21) / det


@njit(inline="always")
def shifted(state, rate, scale):
    return (state[0] + scale * rate[0], state[1] + scale * rate[1],
            state[2] + scale * rate[2], state[3] + scale * rate[3])


@njit
def rk4_step(state, step):
    k1 = rhs(state)
    k2 = rhs(shifted(state, k1, step / 2))
    k3 = rhs(shifted(state, k2, step / 2))
    k4 = rhs(shifted(state, k3, step))
    rate = (k1[0] + 2 * (k2[0] + k3[0]) + k4[0],
            k1[1] + 2 * (k2[1] + k3[1]) + k4[1],
            k1[2] + 2 * (k2[2] + k3[2]) + k4[2],
            k1[3] + 2 * (k2[3] + k3[3]) + k4[3])
    return shifted(state, rate, step / 6)


@njit
def potential(theta1, theta2):
    return A * (1 - np.cos(theta1)) + B * (1 - np.cos(theta2))


@njit
def energy(state):
    theta1, omega1, theta2, omega2 = state
    speed1_sq = (L1 * omega1) ** 2
    speed2_sq = (speed1_sq + (L2 * omega2) ** 2
                 + 2 * L1 * L2 * omega1 * omega2 * np.cos(theta1 - theta2))
    return potential(theta1, theta2) + 0.5 * (m1 * speed1_sq + m2 * speed2_sq)


@njit
def crossing_fraction(before, omega_before, after, omega_after, step):
    """Bisect a bracketed upright crossing on the cubic Hermite interpolant."""
    sign = np.sign(after)
    low, high = 0.0, 1.0
    for _ in range(32):
        u = (low + high) / 2
        angle = (before + u * u * (3 - 2 * u) * (after - before)
                 + step * u * (1 - u) * ((1 - u) * omega_before - u * omega_after))
        if sign * angle >= np.pi:
            high = u
        else:
            low = u
    return (low + high) / 2


@njit
def integrate(theta1, theta2, duration, step):
    theta1 = (theta1 + np.pi) % (2 * np.pi) - np.pi
    theta2 = (theta2 + np.pi) % (2 * np.pi) - np.pi
    if min(np.pi - abs(theta1), np.pi - abs(theta2)) <= ANGLE_ATOL:
        return FLIPPED, 0.0, 0.0
    initial_energy = potential(theta1, theta2)
    if initial_energy < ENERGY_THRESHOLD - ENERGY_ATOL:
        return FORBIDDEN, np.nan, np.nan

    state = (theta1, 0.0, theta2, 0.0)
    max_drift = 0.0
    for i in range(int(np.ceil(duration / step))):
        time = i * step
        h = min(step, duration - time)
        next_state = rk4_step(state, h)
        drift = abs(energy(next_state) - initial_energy)
        if not np.isfinite(drift):
            # Propagate failure to Python after the parallel region.
            return -1, np.nan, np.nan
        fraction = np.inf
        if abs(next_state[0]) >= np.pi:
            fraction = crossing_fraction(state[0], state[1], next_state[0], next_state[1], h)
        if abs(next_state[2]) >= np.pi:
            fraction = min(fraction, crossing_fraction(
                state[2], state[3], next_state[2], next_state[3], h))
        if fraction < np.inf:
            # Measure drift at the event, excluding the endpoint after the flip.
            event_state = rk4_step(state, h * fraction)
            event_drift = abs(energy(event_state) - initial_energy)
            return FLIPPED, time + h * fraction, max(max_drift, event_drift)
        max_drift = max(max_drift, drift)
        state = next_state
    return NO_FLIP, np.nan, max_drift


@njit(parallel=True)
def sweep(theta1, theta2, duration, step):
    shape = (theta2.size, theta1.size)
    outcomes = np.empty(shape, dtype=np.int8)
    times = np.empty(shape, dtype=np.float64)
    drift = np.empty(shape, dtype=np.float64)
    for row in prange(theta2.size):
        for col in range(theta1.size):
            status, time, error = integrate(theta1[col], theta2[row], duration, step)
            outcomes[row, col] = status
            times[row, col] = time
            drift[row, col] = error
    return outcomes, times, drift


def prepare(threads):
    start = perf_counter()
    sweep.compile((types.float64[::1], types.float64[::1], types.float64, types.float64))
    compile_seconds = perf_counter() - start
    set_num_threads(threads)
    tiny = np.array([0.0])
    sweep(tiny, tiny, 1.0, DEFAULT_STEP)
    return compile_seconds


def run_sweep(theta1, theta2, duration, step):
    start = perf_counter()
    outcomes, times, drift = sweep(theta1, theta2, duration, step)
    elapsed = perf_counter() - start
    if np.any(outcomes < 0):
        raise RuntimeError("RK4 integration became non-finite. Reduce --step.")
    return outcomes, times, drift, elapsed


def save_results(prefix, theta1, theta2, duration, step, threads,
                 compile_seconds, result):
    outcomes, times, drift, sweep_seconds = result
    fig = plot_heatmap(theta1, theta2, outcomes, times, duration)
    fig.savefig(f"{prefix}.pdf", dpi=300)
    plt.close(fig)
    np.savez_compressed(
        f"{prefix}.npz", theta1_rad=theta1, theta2_rad=theta2, outcome=outcomes,
        first_flip_seconds=times, max_energy_drift_j=drift, duration=duration,
        step=step, method="RK4", threads=threads, compile_seconds=compile_seconds,
        sweep_seconds=sweep_seconds, energy_threshold_j=ENERGY_THRESHOLD,
        g=g, m1=m1, m2=m2, L1=L1, L2=L2,
        outcome_names=["energetically forbidden", "no flip observed", "flip detected"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", nargs=2, type=int, default=(100, 100),
                        metavar=("N1", "N2"))
    parser.add_argument("--domain", nargs=4, type=float,
                        default=(-np.pi, np.pi, -np.pi, np.pi),
                        metavar=("MIN1", "MAX1", "MIN2", "MAX2"))
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--step", type=float, default=DEFAULT_STEP)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--output", type=Path, default=Path("first_flip_rk4"))
    args = parser.parse_args()
    lo1, hi1, lo2, hi2 = args.domain
    if min(args.grid) < 2 or not np.isfinite(args.domain).all() or not (lo1 < hi1 and lo2 < hi2):
        parser.error("grid dimensions must be at least 2 and angular bounds finite and increasing")
    if not all(np.isfinite(v) and v > 0 for v in (args.step, args.duration)):
        parser.error("duration and step must be finite and positive")
    if not 1 <= args.threads <= config.NUMBA_NUM_THREADS:
        parser.error(f"threads must be between 1 and {config.NUMBA_NUM_THREADS}")

    theta1 = np.linspace(lo1, hi1, args.grid[0])
    theta2 = np.linspace(lo2, hi2, args.grid[1])
    compile_seconds = prepare(args.threads)
    result = run_sweep(theta1, theta2, args.duration, args.step)
    save_results(args.output, theta1, theta2, args.duration, args.step,
                 args.threads, compile_seconds, result)
    counts = np.bincount(result[0].ravel(), minlength=3)
    print(f"Compilation: {compile_seconds:.4f} s | Sweep: {result[3]:.4f} s")
    print(f"Forbidden: {counts[FORBIDDEN]} | Unobserved: {counts[NO_FLIP]} | Observed: {counts[FLIPPED]}")
    print(f"Saved {args.output}.pdf and {args.output}.npz")


if __name__ == "__main__":
    main()
