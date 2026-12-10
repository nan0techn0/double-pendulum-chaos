"""Map directional finite-time Lyapunov growth for the double pendulum."""
import argparse
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, Normalize, SymLogNorm, TwoSlopeNorm
from matplotlib.patches import Patch
from numba import config, njit, prange, set_num_threads, types

from double_pendulum import L1, L2, g, m1, m2
from flip_heatmap import FLIPPED
from flip_heatmap_rk4 import DEFAULT_STEP, DEFAULT_THREADS, energy, rk4_step

TIME_SCALE = np.sqrt(L1 / g)
DEFAULT_DIRECTION = (1., 0., 0., 0.)
DEFAULT_DOMAIN = (-np.pi, np.pi, -np.pi, np.pi)
FLOAT_EPS = np.finfo(np.float64).eps


@njit
def wrap(angle):
    if -np.pi <= angle < np.pi:
        return angle
    return (angle + np.pi) % (2 * np.pi) - np.pi


@njit
def difference(reference, neighbor):
    return (wrap(neighbor[0] - reference[0]), TIME_SCALE * (neighbor[1] - reference[1]),
            wrap(neighbor[2] - reference[2]), TIME_SCALE * (neighbor[3] - reference[3]))


@njit
def norm(vector):
    return np.sqrt(sum((vector[0]**2, vector[1]**2, vector[2]**2, vector[3]**2)))


@njit
def displace(state, direction, magnitude):
    return (state[0] + magnitude * direction[0],
            state[1] + magnitude * direction[1] / TIME_SCALE,
            state[2] + magnitude * direction[2],
            state[3] + magnitude * direction[3] / TIME_SCALE)


@njit
def estimate(reference, duration, step, epsilon, interval, direction, trace,
             advance=rk4_step, invariant=energy):
    """Return rate, sampled invariant drift, elapsed time and status.

    Empty trace disables history. Status 1 means non-finite state or growth;
    status 2 means a perturbation collapsed or could not be represented.
    """
    initial_invariant = invariant(reference)
    neighbor = displace(reference, direction, epsilon)
    elapsed, observed, growth, drift = 0., 0., 0., 0.
    for i in range(int(np.ceil(duration / interval))):
        target = min((i + 1) * interval, duration)
        segment = target - elapsed
        if segment <= 0:
            break
        start = norm(difference(reference, neighbor))
        if not np.isfinite(start):
            return np.nan, np.nan, observed, 1
        if start == 0:
            return np.nan, np.nan, observed, 2
        # Keep aligned intervals on the same RK4 mesh despite round-off in
        # subtracting two large checkpoint times.
        nearest = int(np.rint(segment / step))
        if nearest > 0 and abs(segment - nearest * step) <= 8 * FLOAT_EPS * max(target, step):
            steps, h = nearest, step
        else:
            steps = int(np.ceil(segment / step))
            h = segment / steps
        for _ in range(steps):
            reference = advance(reference, h)
            neighbor = advance(neighbor, h)
        delta = difference(reference, neighbor)
        distance = norm(delta)
        error = abs(invariant(reference) - initial_invariant)
        if not np.isfinite(distance) or not np.isfinite(error):
            return np.nan, np.nan, observed, 1
        if distance == 0:
            return np.nan, np.nan, observed, 2
        growth += np.log(distance) - np.log(start)
        elapsed = target
        observed += steps * h
        drift = max(drift, error)
        if trace.size:
            trace[i, 0] = observed
            trace[i, 1] = growth / observed
            for j in range(4):
                trace[i, j + 2] = reference[j]
            trace[i, 6] = distance / start
        reference = (wrap(reference[0]), reference[1], wrap(reference[2]), reference[3])
        neighbor = displace(reference, delta, epsilon / distance)
    if not np.isfinite(growth) or observed == 0:
        return np.nan, np.nan, observed, 1
    return growth / observed, drift, observed, 0


@njit(parallel=True)
def sweep(theta1, theta2, duration, step, epsilon, interval, direction):
    shape = (theta2.size, theta1.size)
    rates = np.empty(shape)
    drift = np.empty(shape)
    elapsed = np.empty(shape)
    status = np.empty(shape, dtype=np.uint8)
    empty = np.empty((0, 7))
    for row in prange(theta2.size):
        for col in range(theta1.size):
            initial = (wrap(theta1[col]), 0., wrap(theta2[row]), 0.)
            rate, error, time, flag = estimate(initial, duration, step, epsilon,
                                               interval, direction, empty)
            rates[row, col] = rate
            drift[row, col] = error
            elapsed[row, col] = time
            status[row, col] = flag
    return rates, drift, elapsed, status


def prepare(threads, direction):
    # Compile against just one cell before timing any requested grid.
    set_num_threads(threads)
    axis = np.array([0.])
    start = perf_counter()
    sweep.compile((types.float64[::1], types.float64[::1], types.float64,
                   types.float64, types.float64, types.float64, types.UniTuple(types.float64, 4)))
    compilation = perf_counter() - start
    sweep(axis, axis, .001, .001, 1e-7, .1, direction)
    return compilation


def axis_ticks(ax, theta1, theta2):
    ax.set(xlabel="Initial upper-arm angle (rad)", ylabel="Initial lower-arm angle (rad)",
           xlim=(theta1[0], theta1[-1]), ylim=(theta2[0], theta2[-1]), aspect="equal")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(plt.MaxNLocator(5))
        axis.get_major_formatter().set_useOffset(False)


def draw_lyapunov(ax, theta1, theta2, rates):
    valid = rates[np.isfinite(rates)]
    if not valid.size:
        raise RuntimeError("All Lyapunov estimates are invalid; inspect the saved status array.")
    # Symmetric scale spans the observed range and keeps zero at its centre.
    bound = float(np.max(abs(valid))) or 1.
    norm = TwoSlopeNorm(0, -bound, bound)
    if valid.min() < 0 < valid.max():
        norm = SymLogNorm(linthresh=.01, vmin=-bound, vmax=bound)
    cmap = plt.get_cmap("coolwarm").with_extremes(bad="#777777")
    return ax.pcolormesh(theta1, theta2, np.ma.masked_invalid(rates), shading="nearest",
                         cmap=cmap, norm=norm, rasterized=True)


def plot_maps(prefix, theta1, theta2, rates, duration, first_flip=None, flip_duration=None):
    fig, ax = plt.subplots(figsize=(7.1, 6), layout="constrained")
    image = draw_lyapunov(ax, theta1, theta2, rates)
    axis_ticks(ax, theta1, theta2)
    ax.set_title(f"Directional finite-time Lyapunov rate | {duration:g} s")
    fig.colorbar(image, ax=ax, label="Growth rate (s⁻¹)")
    if np.any(~np.isfinite(rates)):
        ax.legend(handles=[Patch(facecolor="#777777", label="Invalid estimate")])
    fig.savefig(f"{prefix}.pdf", dpi=300)
    plt.close(fig)
    if first_flip is None:
        return

    outcomes, times = first_flip
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.6), layout="constrained")
    categories = ("#d9dde3", "#272635")
    left.pcolormesh(theta1, theta2, np.ma.masked_equal(outcomes, FLIPPED), shading="nearest",
                    cmap=ListedColormap(categories), vmin=-.5, vmax=1.5, rasterized=True)
    first = left.pcolormesh(theta1, theta2, np.ma.masked_invalid(times), shading="nearest",
                            cmap="viridis", norm=Normalize(0, flip_duration), rasterized=True)
    second = draw_lyapunov(right, theta1, theta2, rates)
    for ax in (left, right):
        axis_ticks(ax, theta1, theta2)
    left.set_title(f"First flip | {flip_duration:g} s window")
    right.set_title(f"Directional Lyapunov rate | {duration:g} s")
    fig.colorbar(first, ax=left, label="First-flip time (s)")
    fig.colorbar(second, ax=right, label="Growth rate (s⁻¹)")
    handles = [Patch(facecolor=categories[0], label="Energetically forbidden to flip"),
               Patch(facecolor=categories[1], label="No flip observed")]
    if np.any(~np.isfinite(rates)):
        handles.append(Patch(facecolor="#777777", label="Invalid estimate"))
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), frameon=False)
    fig.savefig(f"{prefix}_comparison.pdf", dpi=300)
    plt.close(fig)


def load_grid(path, grid):
    with np.load(path) as data:
        x, y = data["theta1_rad"], data["theta2_rad"]
        if any(float(data[key]) != value for key, value in
               dict(g=g, m1=m1, m2=m2, L1=L1, L2=L2).items()):
            raise ValueError("Saved map uses different model parameters.")
        counts = grid or (len(x), len(y))
        if counts[0] > len(x) or counts[1] > len(y):
            raise ValueError("Matched grid cannot exceed the source resolution.")
        cols = np.rint(np.linspace(0, len(x) - 1, counts[0])).astype(int)
        rows = np.rint(np.linspace(0, len(y) - 1, counts[1])).astype(int)
        indices = np.ix_(rows, cols)
        return (x[cols], y[rows], (data["outcome"][indices], data["first_flip_seconds"][indices]),
                float(data["duration"]), rows, cols)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", nargs=2, type=int, metavar=("N1", "N2"))
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument("--domain", nargs=4, type=float, metavar=("MIN1", "MAX1", "MIN2", "MAX2"))
    limits.add_argument("--match", type=Path, help="use exact node coordinates from a first-flip NPZ")
    parser.add_argument("--duration", type=float, default=100.)
    parser.add_argument("--step", type=float, default=DEFAULT_STEP)
    parser.add_argument("--epsilon", type=float, default=1e-7)
    parser.add_argument("--interval", type=float, default=.1)
    parser.add_argument("--direction", nargs=4, type=float, default=DEFAULT_DIRECTION,
                        metavar=("DTHETA1", "DOMEGA1_SCALED", "DTHETA2", "DOMEGA2_SCALED"))
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--output", type=Path, default=Path("lyapunov"))
    args = parser.parse_args()
    if args.grid and min(args.grid) < 2:
        parser.error("each grid dimension must be at least 2")
    if not all(np.isfinite(v) and v > 0 for v in (args.duration, args.step, args.epsilon, args.interval)):
        parser.error("duration, step, epsilon and interval must be finite and positive")
    if args.epsilon >= np.pi:
        parser.error("epsilon must be smaller than pi for the local periodic metric")
    magnitude = np.linalg.norm(args.direction)
    if magnitude == 0 or not np.isfinite(magnitude):
        parser.error("direction must have finite nonzero norm")
    direction = tuple(np.asarray(args.direction) / magnitude)
    if not 1 <= args.threads <= config.NUMBA_NUM_THREADS:
        parser.error(f"threads must be between 1 and {config.NUMBA_NUM_THREADS}")

    if args.match:
        try:
            theta1, theta2, first_flip, flip_duration, rows, cols = load_grid(args.match, args.grid)
        except (OSError, KeyError, ValueError) as exc:
            parser.error(str(exc))
    else:
        lo1, hi1, lo2, hi2 = args.domain or DEFAULT_DOMAIN
        if not np.isfinite([lo1, hi1, lo2, hi2]).all() or not (lo1 < hi1 and lo2 < hi2):
            parser.error("angular bounds must be finite and increasing")
        n1, n2 = args.grid or (101, 101)
        theta1, theta2 = np.linspace(lo1, hi1, n1), np.linspace(lo2, hi2, n2)
        first_flip, flip_duration, rows, cols = None, np.nan, [], []
    if any(not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0) for axis in (theta1, theta2)):
        parser.error("grid coordinates must be finite and strictly increasing")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    compilation = prepare(args.threads, direction)
    print(f"Compilation: {compilation:.3f} s", flush=True)
    start = perf_counter()
    rates, drift, elapsed, status = sweep(theta1, theta2, args.duration, args.step,
                                         args.epsilon, args.interval, direction)
    execution = perf_counter() - start
    metadata = {}
    if first_flip is not None:
        metadata.update(first_flip_outcome=first_flip[0], first_flip_seconds=first_flip[1],
                        first_flip_duration=flip_duration, source_rows=rows, source_columns=cols,
                        first_flip_source=str(args.match))
    np.savez_compressed(f"{args.output}.npz", theta1_rad=theta1, theta2_rad=theta2,
                        lyapunov_per_s=rates, max_energy_drift_j=drift, elapsed_s=elapsed,
                        status=status, status_names=["valid", "non-finite", "collapsed"],
                        duration=args.duration, step=args.step, epsilon=args.epsilon,
                        interval=args.interval, direction=direction, time_scale_s=TIME_SCALE,
                        threads=args.threads, compile_seconds=compilation, sweep_seconds=execution,
                        g=g, m1=m1, m2=m2, L1=L1, L2=L2, **metadata)
    counts = np.bincount(status.ravel(), minlength=3)
    print(f"Sweep: {execution:.3f} s | valid/non-finite/collapsed: {counts.tolist()}",
          flush=True)
    if counts[0]:
        print(f"Rate range [{np.nanmin(rates):.6g}, {np.nanmax(rates):.6g}] per s; "
              f"maximum sampled energy drift {np.nanmax(drift):.6g} J", flush=True)
    plot_maps(args.output, theta1, theta2, rates, args.duration, first_flip, flip_duration)


if __name__ == "__main__":
    main()
