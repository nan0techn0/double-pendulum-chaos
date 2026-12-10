"""Verify V6, benchmark both solvers, and generate the resolution series."""
import argparse
import platform
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from numba import __version__ as numba_version, config, set_num_threads
from scipy import __version__ as scipy_version

import double_pendulum as model
import flip_heatmap as reference
import flip_heatmap_rk4 as rk4


def verify_model(threads):
    rng = np.random.default_rng(17)
    for state in rng.uniform(-4, 4, size=(24, 4)):
        np.testing.assert_allclose(rk4.rhs(tuple(state)), model.derivatives(0, state),
                                   rtol=1e-12, atol=1e-12)
        expected = model.mechanical_energy(state, model.positions(state))[2]
        np.testing.assert_allclose(rk4.energy(tuple(state)), expected, atol=1e-12)

    angles = np.linspace(-np.pi, np.pi, 17)
    result = rk4.run_sweep(angles, angles, 3.0, rk4.DEFAULT_STEP)
    status, times, drift, _ = result
    assert set(status.ravel()) == {0, 1, 2}
    assert status[8, 8] == reference.FORBIDDEN
    assert np.all(times[[0, -1]] == 0) and np.all(times[:, [0, -1]] == 0)
    assert np.all(np.isnan(times[status != reference.FLIPPED]))
    np.testing.assert_array_equal(status, status[::-1, ::-1])
    np.testing.assert_allclose(times, times[::-1, ::-1], atol=1e-8, rtol=0)
    periodic = rk4.run_sweep(angles + 2 * np.pi, angles - 2 * np.pi, 3.0, rk4.DEFAULT_STEP)
    np.testing.assert_array_equal(status, periodic[0])
    np.testing.assert_allclose(times, periodic[1], atol=1e-8, rtol=0)
    set_num_threads(1)
    try:
        serial = rk4.run_sweep(angles, angles, 3.0, rk4.DEFAULT_STEP)
    finally:
        set_num_threads(threads)
    for parallel_array, serial_array in zip((status, times, drift), serial):
        np.testing.assert_array_equal(parallel_array, serial_array)
    print(f"Small-grid symmetry: maximum half-turn difference "
          f"{np.nanmax(abs(times - times[::-1, ::-1])):.3g} s; "
          f"2*pi periodicity difference {np.nanmax(abs(times - periodic[1])):.3g} s",
          flush=True)

    flips = np.argwhere(times > 0)
    points = flips[np.linspace(0, len(flips) - 1, 8, dtype=int)]
    trial_steps = (0.008, 0.004, 0.002, 0.001)
    errors, drifts = [], []
    for step in trial_steps:
        trial_errors, trial_drifts = [], []
        for row, col in points:
            theta1, theta2 = angles[col], angles[row]
            status_ref, time_ref = reference.first_flip(
                theta1, theta2, duration=3.0, method="DOP853",
                rtol=1e-12, atol=1e-14, max_step=0.005)
            status_rk4, time_rk4, drift_rk4 = rk4.integrate(theta1, theta2, 3.0, step)
            assert status_ref == status_rk4 == reference.FLIPPED
            trial_errors.append(abs(time_ref - time_rk4))
            trial_drifts.append(drift_rk4)
        errors.append(max(trial_errors))
        drifts.append(max(trial_drifts))
        print(f"dt={step:g} s: max time error {errors[-1]:.6g} s; "
              f"max energy drift {drifts[-1]:.6g} J", flush=True)
    assert all(right < left for left, right in zip(errors, errors[1:]))
    assert all(right < left for left, right in zip(drifts, drifts[1:]))
    return trial_steps, errors, drifts


def timed_rk4(angles, duration, step):
    runs = [rk4.run_sweep(angles, angles, duration, step) for _ in range(3)]
    return sorted(runs, key=lambda run: run[3])[1]


def compare(ref_status, ref_times, result):
    status, times, drift, elapsed = result
    assert np.array_equal(status == reference.FORBIDDEN, ref_status == reference.FORBIDDEN)
    shared = (status == reference.FLIPPED) & (ref_status == reference.FLIPPED)
    absolute_error = abs(times[shared] - ref_times[shared])
    disagreement = np.count_nonzero(status != ref_status)
    p50, p95, peak = np.percentile(absolute_error, (50, 95, 100))
    print(f"Compared {shared.sum()} mutually detected flips; {disagreement} outcome differences; "
          f"median/p95/max time error {p50:.6g}/{p95:.6g}/{peak:.6g} s; "
          f"peak energy drift {np.nanmax(drift):.6g} J", flush=True)
    return disagreement, shared.sum(), p50, p95, peak, np.nanmax(drift)


def benchmark_plot(ref_seconds, fast_seconds, compilation, sizes, seconds, threads, size):
    fig, (bar, line) = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    values = (ref_seconds, fast_seconds, compilation)
    bars = bar.bar(("V5 DOP853", "V6 RK4", "V6 compile"), values,
                   color=("#656f80", "#267880", "#b57739"))
    bar.set(yscale="log", ylabel="Wall time (s, log scale)",
            title=f"{size} × {size} full-domain benchmark")
    bar.set_ylim(min(values) / 2, max(values) * 3)
    bar.bar_label(bars, labels=[f"{v:.3g} s" for v in values], padding=3)
    line.plot(np.square(sizes), seconds, "o-", color="#267880")
    line.set(xscale="log", yscale="log", xlabel="Configurations",
             ylabel="V6 sweep time (s, log scale)", title=f"Scaling with {threads} CPU threads")
    line.set_xticks(np.square(sizes), [f"{n}²" for n in sizes])
    for axis in (bar, line):
        axis.grid(axis="y", alpha=0.25)
    fig.savefig("v6_benchmark.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=rk4.DEFAULT_THREADS)
    args = parser.parse_args()
    if not 1 <= args.threads <= config.NUMBA_NUM_THREADS:
        parser.error(f"threads must be between 1 and {config.NUMBA_NUM_THREADS}")

    duration, step, size = 10.0, rk4.DEFAULT_STEP, 51
    compilation = rk4.prepare(args.threads)
    print(f"Python {platform.python_version()}, Numba {numba_version}, SciPy {scipy_version}; "
          f"{args.threads} threads; compilation {compilation:.6g} s", flush=True)
    convergence = verify_model(args.threads)
    angles = np.linspace(-np.pi, np.pi, size)
    ref_settings = dict(duration=duration, method="DOP853", rtol=1e-8, atol=1e-10, max_step=0.05)
    start = perf_counter()
    ref_status, ref_times = reference.sweep(angles, angles, **ref_settings)
    ref_seconds = perf_counter() - start
    fast = timed_rk4(angles, duration, step)
    print(f"{size}²: V5 {ref_seconds:.6g} s, V6 {fast[3]:.6g} s, "
          f"{ref_seconds / fast[3]:.6g}× faster", flush=True)
    accuracy = compare(ref_status, ref_times, fast)
    fine = timed_rk4(angles, duration, step / 2)
    print("Half-step comparison with V5", flush=True)
    fine_accuracy = compare(ref_status, ref_times, fine)

    sizes = (100, 250, 500)
    seconds = []
    for n in sizes:
        angle_grid = np.linspace(-np.pi, np.pi, n)
        result = timed_rk4(angle_grid, duration, step)
        rk4.save_results(f"first_flip_rk4_{n}", angle_grid, angle_grid, duration,
                         step, args.threads, compilation, result)
        counts = np.bincount(result[0].ravel(), minlength=3)
        seconds.append(result[3])
        print(f"{n}²: {result[3]:.6g} s; forbidden/unobserved/observed {counts.tolist()}; "
              f"peak energy drift {np.nanmax(result[2]):.6g} J", flush=True)
    benchmark_plot(ref_seconds, fast[3], compilation, sizes, seconds, args.threads, size)
    np.savez_compressed(
        "v6_benchmark.npz", angles_rad=angles, reference_outcome=ref_status,
        reference_seconds=ref_times, reference_elapsed=ref_seconds, rk4_outcome=fast[0],
        rk4_seconds=fast[1], rk4_elapsed=fast[3], max_energy_drift_j=fast[2],
        half_step_outcome=fine[0], half_step_seconds=fine[1], half_step_elapsed=fine[3],
        half_step_max_energy_drift_j=fine[2],
        metrics_names=["disagreements", "shared_flips", "median_error_s", "p95_error_s",
                       "max_error_s", "max_energy_drift_j"],
        metrics=accuracy, half_step_metrics=fine_accuracy,
        convergence_steps=convergence[0], convergence_errors_s=convergence[1],
        convergence_drifts_j=convergence[2], sizes=sizes, sweep_seconds=seconds,
        compilation_seconds=compilation, threads=args.threads, step=step, **ref_settings,
    )

    # Exercise the original four-figure entry point using the current backend.
    def render():
        assert len(plt.get_fignums()) == 4
        for number in plt.get_fignums():
            plt.figure(number).canvas.draw()
        plt.close("all")
    original_show = plt.show
    try:
        plt.show = render
        model.main()
    finally:
        plt.show = original_show
    print("V1–V4 rendered all four figures; V5 reference sweep completed.", flush=True)


if __name__ == "__main__":
    main()
