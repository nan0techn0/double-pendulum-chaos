"""Validate V8 and plot diagnostic trajectories; optionally analyse a paired map."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numba import njit
from scipy.integrate import solve_ivp
from scipy.stats import spearmanr

import double_pendulum as model
import lyapunov_map as lyap
from flip_heatmap import FORBIDDEN, potential
from flip_heatmap_rk4 import rk4_step
from multiscale_flip import neighbor_edges

POINTS = ((.02, -.01), (-1.2182134020979578, -1.7483453696260194), (2., 2.5))
LABELS = ("Near downward equilibrium", "V7 zoom centre", "Large-angle release")
DURATIONS = (10., 50., 100., 200.)


@njit
def diagonal_flow(state, h):
    # Analytic time-h map of a diagonal linear system, three invariant directions.
    return state[0] * np.exp(.7 * h), state[1] * np.exp(-.4 * h), state[2], state[3]


@njit
def no_invariant(state):
    return 0.


def trajectory(point, duration=100., step=.002, epsilon=1e-7, interval=.1,
               direction=lyap.DEFAULT_DIRECTION):
    initial = (lyap.wrap(point[0]), 0., lyap.wrap(point[1]), 0.)
    history = np.full((int(np.ceil(duration / interval)), 7), np.nan)
    result = lyap.estimate(initial, duration, step, epsilon, interval, direction, history)
    assert result[3] == 0 and np.isclose(result[2], duration, rtol=1e-12, atol=0), result
    return result, history[np.isfinite(history[:, 0])]


def independent(point, duration, interval=.1, epsilon=1e-7):
    """An adaptive 8D integration using the baseline RHS and NumPy metric."""
    scale = np.array([1., lyap.TIME_SCALE, 1., lyap.TIME_SCALE])
    reference = np.array([point[0], 0., point[1], 0.])
    offset = np.array([epsilon, 0., 0., 0.])
    growth = 0.
    elapsed = 0.
    initial_energy = model.mechanical_energy(reference, model.positions(reference))[2]
    drift = 0.

    def pair_rhs(t, pair):
        return np.r_[model.derivatives(t, pair[:4]), model.derivatives(t, pair[4:])]

    def separation(a, b):
        angular = b - a
        angles = angular[::2]
        angular[::2] = np.arctan2(np.sin(angles), np.cos(angles))
        return angular * scale

    for i in range(int(np.ceil(duration / interval))):
        target = min((i + 1) * interval, duration)
        if target <= elapsed:
            break
        second = reference + offset / scale
        initial_distance = np.linalg.norm(separation(reference, second))
        solution = solve_ivp(pair_rhs, (elapsed, target), np.r_[reference, second],
                             method="DOP853", rtol=1e-12, atol=2e-14, max_step=.01)
        if not solution.success:
            raise RuntimeError(solution.message)
        reference, second = np.split(solution.y[:, -1], 2)
        delta = separation(reference, second)
        distance = np.linalg.norm(delta)
        growth += np.log(distance / initial_distance)
        offset = delta * (epsilon / distance)
        reference[::2] = np.arctan2(np.sin(reference[::2]), np.cos(reference[::2]))
        drift = max(drift, abs(model.mechanical_energy(reference, model.positions(reference))[2]
                               - initial_energy))
        elapsed = target
    return growth / elapsed, drift


def free_pair(point, duration=20.):
    """Two free trajectories, without periodic perturbation resets."""
    initial = (point[0], 0., point[1], 0.)
    second = lyap.displace(initial, lyap.DEFAULT_DIRECTION, 1e-7)
    reference = initial
    samples = [(0., reference[0], second[0], lyap.norm(lyap.difference(reference, second)))]
    step = .002
    for i in range(1, int(round(duration / step)) + 1):
        reference = rk4_step(reference, step)
        second = rk4_step(second, step)
        if i % 10 == 0:
            samples.append((i * step, reference[0], second[0],
                            lyap.norm(lyap.difference(reference, second))))
    return np.array(samples)


def plot_diagnostics(prefix, histories, free, indices):
    fig, ax = plt.subplots(figsize=(7.8, 4.4), layout="constrained")
    for label, trace in zip(LABELS, histories):
        ax.plot(trace[:, 0], trace[:, 1], label=label, linewidth=1.3)
    ax.axhline(0, color="#555555", linewidth=.8)
    ax.set(xlabel="Observation time (s)", ylabel="Running growth rate (s⁻¹)",
           xlim=(1, 200), title="Convergence of directional finite-time rates")
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig(f"{prefix}_running.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, sharex="col", figsize=(10, 6.2), layout="constrained")
    for col, (index, track) in enumerate(zip(indices, free)):
        t, a, b, distance = track.T
        upper, lower = axes[:, col]
        upper.plot(t, a, label="Reference", color="#266b8a", lw=1.2)
        upper.plot(t, b, label="Perturbed", color="#ba572d", lw=1, linestyle="--")
        upper.set(title=LABELS[index], ylabel="Unwrapped upper angle (rad)")
        upper.legend(fontsize="small")
        lower.semilogy(t, np.ma.masked_less_equal(distance, 0), color="#5a4976", lw=1.2)
        lower.set(xlabel="Time (s)", ylabel="Dimensionless 4D separation")
        for ax in (upper, lower):
            ax.grid(alpha=.24)
    fig.suptitle("Freely evolved neighbouring trajectories")
    fig.savefig(f"{prefix}_trajectories.pdf")
    plt.close(fig)


def check_known():
    results = []
    for direction, expected in (((1., 0., 0., 0.), .7), ((0., 1., 0., 0.), -.4),
                                ((0., 0., 1., 0.), 0.)):
        measured, _, elapsed, status = lyap.estimate(
            (0., 0., 0., 0.), 2.037, .013, 1e-7, .17, direction,
            np.empty((0, 7)), diagonal_flow, no_invariant)
        assert status == 0 and np.isclose(elapsed, 2.037, rtol=1e-12, atol=0)
        assert abs(measured - expected) < 1e-9, measured
        results.append(measured)
    # An unrepresentable perturbation must be flagged, never interpreted as zero growth.
    collapsed = lyap.estimate((1., 0., 0., 0.), 1., .01, 1e-300, .1, lyap.DEFAULT_DIRECTION,
                              np.empty((0, 7)), diagonal_flow, no_invariant)
    assert collapsed[3] == 2 and np.isnan(collapsed[0])
    return results


def map_statistics(path):
    with np.load(path) as data:
        rates, outcomes, times = (data[k] for k in
                                  ("lyapunov_per_s", "first_flip_outcome", "first_flip_seconds"))
        x, y = data["theta1_rad"], data["theta2_rad"]
    edges = neighbor_edges(outcomes, times, .5)
    active = np.zeros(rates.shape, dtype=bool)
    active[:, :-1] |= edges[0] > 0
    active[:, 1:] |= edges[0] > 0
    active[:-1, :] |= edges[1] > 0
    active[1:, :] |= edges[1] > 0
    eligible = (outcomes != FORBIDDEN) & np.isfinite(rates)
    energy = potential(x[None, :], y[:, None])
    bounds = np.quantile(energy[eligible], np.linspace(0, 1, 5))
    flagged = eligible & active
    quiet = eligible & ~active
    stratified = []
    for i, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        inside = (energy >= lo) & ((energy <= hi) if i == 3 else (energy < hi))
        a, b = rates[inside & flagged], rates[inside & quiet]
        stratified.append(dict(energy_range_j=[float(lo), float(hi)], active=int(a.size),
                               inactive=int(b.size),
                               active_median=float(np.median(a)) if a.size else None,
                               inactive_median=float(np.median(b)) if b.size else None))
    return dict(active=int(flagged.sum()), inactive=int(quiet.sum()),
                active_median=float(np.median(rates[flagged])),
                inactive_median=float(np.median(rates[quiet])),
                spearman_energy=float(spearmanr(energy[eligible], rates[eligible]).statistic),
                energy_quartiles=stratified)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("v8_diagnostics"))
    parser.add_argument("--paired-map", type=Path,
                        help="analyse neighbour contrast and energy on a saved matched V8 NPZ")
    args = parser.parse_args()
    if args.paired_map:
        print(json.dumps(map_statistics(args.paired_map), indent=2))
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    known = check_known()
    print(f"Analytic growth/decay/neutral: {known}", flush=True)
    histories, report = [], []
    variants = {"dt_0.004": dict(step=.004), "dt_0.001": dict(step=.001),
                "dt_0.0005": dict(step=.0005), "epsilon_1e-6": dict(epsilon=1e-6),
                "epsilon_1e-8": dict(epsilon=1e-8), "interval_0.05": dict(interval=.05),
                "interval_0.2": dict(interval=.2),
                "velocity_direction": dict(direction=(0., 1., 0., 0.)),
                "lower_arm_direction": dict(direction=(0., 0., 1., 0.))}
    for point, label in zip(POINTS, LABELS):
        baseline, trace = trajectory(point, 200.)
        histories.append(trace)
        indices = [int(np.argmin(abs(trace[:, 0] - t))) for t in DURATIONS]
        assert np.allclose(trace[indices, 0], DURATIONS)
        rates = trace[indices, 1].tolist()
        refined = {key: trajectory(point, **opts)[0][0] for key, opts in variants.items()}
        adaptive10 = independent(point, 10.)
        adaptive100 = independent(point, 100.)
        adaptive2 = independent(point, 2.)
        rk2, _ = trajectory(point, 2.)
        assert abs(adaptive2[0] - rk2[0]) < 2e-4, (point, adaptive2, rk2)
        short_refinement = [trajectory(point, 10., step=h)[0][0] for h in (.001, .0005)]
        summary = dict(label=label, angles=list(point), rates_per_s=rates,
                       energy_drift_200s_j=baseline[1], variants_100s_per_s=refined,
                       rk4_2s=rk2[0], dop853_2s=list(adaptive2), rk4_10s_refinement=short_refinement,
                       dop853_10s=list(adaptive10), dop853_100s=list(adaptive100))
        print(json.dumps(summary), flush=True)
        report.append(summary)
    assert abs(report[0]["rates_per_s"][-1]) < .02
    assert report[1]["rates_per_s"][-1] > .1
    # Inversion requires reversing perturbation direction as well as the initial angles.
    p = POINTS[1]
    initial_direction = (.5, -.5, .5, .5)
    direct, _ = trajectory(p, 10., direction=initial_direction)
    inverse, _ = trajectory(tuple(-x for x in p), 10.,
                            direction=tuple(-x for x in initial_direction))
    periodic, _ = trajectory((p[0] + 2*np.pi, p[1] - 2*np.pi), 10., direction=initial_direction)
    symmetry = [abs(direct[0] - inverse[0]), abs(direct[0] - periodic[0])]
    assert max(symmetry) < 1e-6, symmetry
    print(f"Symmetry and periodic errors: {symmetry}", flush=True)
    indices = (0, 2)
    free = [free_pair(POINTS[i]) for i in indices]
    plot_diagnostics(args.output, histories, free, indices)
    np.savez_compressed(f"{args.output}.npz", points=POINTS, labels=LABELS,
                        running=np.stack(histories), durations=DURATIONS, free=np.stack(free),
                        free_indices=indices, epsilon=1e-7, interval=.1, step=.002,
                        time_scale_s=lyap.TIME_SCALE)
    Path(f"{args.output}.json").write_text(json.dumps(dict(
        known=known, symmetry=symmetry, durations=DURATIONS, cases=report), indent=2) + "\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
