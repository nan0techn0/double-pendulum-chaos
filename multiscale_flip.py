"""Independently resample first-flip maps at nested angular scales."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from numba import config
from scipy.ndimage import uniform_filter

import flip_heatmap_rk4 as rk4
from flip_heatmap import ENERGY_THRESHOLD, FLIPPED, FORBIDDEN, potential

SCALES = (1, 10, 100, 1000)
CATEGORY_COLORS = ("#d9dde3", "#272635")
BOUNDARY_COLOR = "#d14e20"


def neighbor_edges(outcomes, times, jump):
    """Return horizontal and vertical edge codes: 1 outcome change, 2 time jump."""
    edges = []
    for left, right in ((np.s_[:, :-1], np.s_[:, 1:]),
                        (np.s_[:-1, :], np.s_[1:, :])):
        a, b = outcomes[left], outcomes[right]
        changes = (a != b) & (a != FORBIDDEN) & (b != FORBIDDEN)
        jumps = (a == FLIPPED) & (b == FLIPPED) & (abs(times[left] - times[right]) >= jump)
        edges.append(changes.astype(np.uint8) + 2 * jumps.astype(np.uint8))
    return edges


def zoom_bounds(center, base, magnification):
    half = (base[1::2] - base[::2]) / (2 * magnification)
    return np.column_stack((center - half, center + half)).ravel()


def choose_center(theta1, theta2, outcomes, times, child_span, jump):
    horizontal, vertical = neighbor_edges(outcomes, times, jump)
    activity = np.zeros_like(times)
    # Give each endpoint credit for the same active edge.
    activity[:, :-1] += horizontal > 0
    activity[:, 1:] += horizontal > 0
    activity[:-1, :] += vertical > 0
    activity[1:, :] += vertical > 0
    width = np.maximum(1, np.rint(child_span / [theta1[1] - theta1[0],
                                                 theta2[1] - theta2[0]]).astype(int))
    score = uniform_filter(activity, size=tuple(2 * (width[::-1] // 2) + 1),
                           mode="constant")
    valid1 = (theta1 >= theta1[0] + child_span[0] / 2) & (theta1 <= theta1[-1] - child_span[0] / 2)
    valid2 = (theta2 >= theta2[0] + child_span[1] / 2) & (theta2 <= theta2[-1] - child_span[1] / 2)
    score = np.where(valid2[:, None] & valid1[None, :], score, -np.inf)
    row, col = np.unravel_index(np.argmax(score), score.shape)
    if score[row, col] <= 0:
        return np.array([(theta1[0] + theta1[-1]) / 2, (theta2[0] + theta2[-1]) / 2]), False
    return np.array([theta1[col], theta2[row]]), True


def compare(coarse, fine):
    a, ta = coarse[:2]
    b, tb = fine[:2]
    if not np.array_equal(a == FORBIDDEN, b == FORBIDDEN):
        raise RuntimeError("Energy pruning changed on the same initial-condition grid.")
    shared = (a == FLIPPED) & (b == FLIPPED)
    errors = abs(ta[shared] - tb[shared])
    return dict(cells=a.size, outcome_changes=int(np.count_nonzero(a != b)),
                shared_flips=int(shared.sum()),
                p95_error_s=float(np.percentile(errors, 95)) if errors.size else None,
                max_error_s=float(errors.max()) if errors.size else None)


def convergence(prefix, theta1, theta2, base, duration, step, jump):
    half = rk4.run_sweep(theta1, theta2, duration, step / 2)
    quarter = rk4.run_sweep(theta1, theta2, duration, step / 4)
    coarse_half, half_quarter = compare(base, half), compare(half, quarter)
    edge_sets = [neighbor_edges(run[0], run[1], jump) for run in (base, half, quarter)]
    assessment = np.zeros_like(base[0], dtype=bool)
    for left, right in ((base, half), (half, quarter)):
        assessment |= left[0] != right[0]
    a, b, c = (run[0] for run in (base, half, quarter))
    all_flipped = (a == FLIPPED) & (b == FLIPPED) & (c == FLIPPED)
    large_error = (abs(base[1] - half[1]) > jump / 10) | (abs(half[1] - quarter[1]) > jump / 10)
    assessment |= all_flipped & large_error
    persistent = {}
    for code, kind in ((1, "outcome"), (2, "timing")):
        count = kept = 0
        for baseline, refined, finest, left, right in zip(
                *edge_sets, (np.s_[:, :-1], np.s_[:-1, :]), (np.s_[:, 1:], np.s_[1:, :])):
            count += int(np.count_nonzero(baseline == code))
            stable = (baseline == code) & (refined == code) & (finest == code)
            kept += int(np.count_nonzero(stable & ~assessment[left] & ~assessment[right]))
        persistent[kind] = dict(base=count, persistent=kept)
    np.savez_compressed(
        f"{prefix}_convergence.npz", theta1_rad=theta1, theta2_rad=theta2,
        steps=[step, step / 2, step / 4], duration=duration, jump_seconds=jump,
        outcomes=np.stack((base[0], half[0], quarter[0])),
        times_s=np.stack((base[1], half[1], quarter[1])),
        max_energy_drift_j=np.stack((base[2], half[2], quarter[2])),
        numerical_uncertainty=assessment, sweep_seconds=[base[3], half[3], quarter[3]],
    )
    return dict(coarse_to_half=coarse_half, half_to_quarter=half_quarter,
                half_seconds=half[3], quarter_seconds=quarter[3], edges=persistent,
                uncertain_cells=int(assessment.sum()))


def plot_series(panels, duration, output):
    multiple = len(panels) > 1
    fig, axes = plt.subplots(2 if multiple else 1, 2 if multiple else 1,
                             figsize=(9.6, 8.4) if multiple else (7.6, 6),
                             squeeze=False, layout="constrained")
    fig.suptitle(f"Double pendulum first-flip time | {duration:g} s observation window")
    norm = Normalize(0, duration)
    cmap = plt.get_cmap("viridis")
    for index, (axis, panel) in enumerate(zip(axes.flat, panels)):
        scale, bounds, theta1, theta2, result = panel
        outcome, times = result[:2]
        low1, high1, low2, high2 = bounds
        axis.pcolormesh(theta1, theta2, np.ma.masked_equal(outcome, FLIPPED),
                        shading="nearest", cmap=ListedColormap(CATEGORY_COLORS),
                        vmin=-0.5, vmax=1.5, rasterized=True)
        axis.pcolormesh(theta1, theta2, np.ma.masked_invalid(times),
                        shading="nearest", cmap=cmap, norm=norm, rasterized=True)
        fine1, fine2 = np.linspace(low1, high1, 300), np.linspace(low2, high2, 300)
        energy = potential(fine1[None, :], fine2[:, None])
        if energy.min() < ENERGY_THRESHOLD < energy.max():
            axis.contour(fine1, fine2, energy, levels=[ENERGY_THRESHOLD],
                         colors=[BOUNDARY_COLOR], linewidths=1.2)
        if index + 1 < len(panels):
            left, right, bottom, top = panels[index + 1][1]
            for color, linewidth in (("#20232b", 2.5), ("#ffffff", 1.15)):
                axis.add_patch(Rectangle((left, bottom), right-left, top-bottom,
                                         fill=False, ec=color, lw=linewidth))
        axis.set(xlim=(low1, high1), ylim=(low2, high2), aspect="equal",
                 xlabel="Initial upper-arm angle (rad)", ylabel="Initial lower-arm angle (rad)",
                 title=f"{chr(65 + index)}   {scale:.15g}× | Δθ₁ = {high1-low1:.4g} rad")
        axis.xaxis.set_major_locator(MaxNLocator(4))
        axis.yaxis.set_major_locator(MaxNLocator(4))
        for tick_axis, span in ((axis.xaxis, high1 - low1), (axis.yaxis, high2 - low2)):
            if span < 0.001:
                decimals = int(np.ceil(-np.log10(span))) + 1
                tick_axis.set_major_formatter(FormatStrFormatter(f"%.{decimals}f"))
    handles = [Patch(facecolor=CATEGORY_COLORS[0], edgecolor="#667080", label="Energetically forbidden"),
               Patch(facecolor=CATEGORY_COLORS[1], label="No flip observed"),
               Line2D([], [], color=BOUNDARY_COLOR, label="Energy threshold")]
    if multiple:
        handles.append(Patch(facecolor="none", edgecolor="#20232b", label="Next panel"))
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), frameon=False,
               fontsize=9)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes.ravel().tolist(),
                 label="Detected first-flip time (s)", shrink=0.88)
    fig.savefig(f"{output}.pdf", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", nargs=4, type=float, default=(-np.pi, np.pi, -np.pi, np.pi),
                        metavar=("MIN1", "MAX1", "MIN2", "MAX2"))
    parser.add_argument("--grid", nargs=2, type=int, default=(121, 121), metavar=("N1", "N2"))
    parser.add_argument("--center", "--centre", nargs=2, type=float, metavar=("THETA1", "THETA2"),
                        help="use one fixed centre for all zoom panels")
    zoom = parser.add_mutually_exclusive_group()
    zoom.add_argument("--magnification", type=float, help="generate a single manual zoom")
    zoom.add_argument("--scales", nargs=4, type=float, metavar="SCALE",
                      help="generate four panels at these increasing magnifications")
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--step", type=float, default=rk4.DEFAULT_STEP)
    parser.add_argument("--threads", type=int, default=rk4.DEFAULT_THREADS)
    parser.add_argument("--jump-seconds", type=float, default=0.5,
                        help="minimum neighbouring first-flip time difference")
    parser.add_argument("--convergence", action="store_true",
                        help="repeat the last two panels (or single zoom) at half and quarter step")
    parser.add_argument("--output", type=Path, default=Path("v7_multiscale"))
    args = parser.parse_args()
    base = np.asarray(args.domain)
    span = base[1::2] - base[::2]
    if min(args.grid) < 3 or not np.isfinite(base).all() or not np.isfinite(span).all() or np.any(span <= 0):
        parser.error("use grid dimensions of at least 3 and finite, increasing angular bounds")
    if not all(np.isfinite(v) and v > 0 for v in (args.duration, args.step, args.jump_seconds)):
        parser.error("duration, step, and jump threshold must be finite and positive")
    if not 1 <= args.threads <= config.NUMBA_NUM_THREADS:
        parser.error(f"threads must be between 1 and {config.NUMBA_NUM_THREADS}")
    if args.magnification is not None and (args.center is None
            or not np.isfinite(args.magnification) or args.magnification < 1):
        parser.error("single magnification requires a centre and a finite scale of at least 1")
    scales = (args.magnification,) if args.magnification is not None else tuple(args.scales or SCALES)
    if (not np.isfinite(scales).all() or scales[0] < 1
            or any(a >= b for a, b in zip(scales, scales[1:]))):
        parser.error("scales must be finite, at least 1, and strictly increasing")
    center = np.asarray(args.center) if args.center is not None else None
    if center is None and scales[0] != 1:
        parser.error("provide --center when the first panel starts above 1x")
    if center is not None:
        largest_zoom = scales[1] if scales[0] == 1 and len(scales) > 1 else scales[0]
        manual = zoom_bounds(center, base, largest_zoom)
        if (not np.isfinite(manual).all() or np.any(manual[::2] < base[::2])
                or np.any(manual[1::2] > base[1::2])):
            parser.error("the largest manual zoom window must fit inside the base domain")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    compilation = rk4.prepare(args.threads)
    print(f"JIT compilation: {compilation:.3f} s", flush=True)
    panels, reports = [], []
    selection = "manual" if center is not None else "full domain"
    for index, scale in enumerate(scales):
        bounds = base if scale == 1 else zoom_bounds(center, base, scale)
        x = np.linspace(*bounds[:2], args.grid[0])
        y = np.linspace(*bounds[2:], args.grid[1])
        if np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0):
            parser.error("zoom grid cannot be represented at floating-point precision")
        result = rk4.run_sweep(x, y, args.duration, args.step)
        panels.append((scale, bounds, x, y, result))
        counts = np.bincount(result[0].ravel(), minlength=3).tolist()
        prefix = f"{args.output}_{scale:.15g}x"
        energy = result[2][np.isfinite(result[2])]
        report = dict(magnification=scale, bounds_rad=bounds.tolist(), selection=selection,
                      sweep_seconds=result[3], counts=counts, prefix=prefix,
                      max_energy_drift_j=float(energy.max()) if energy.size else None)
        reports.append(report)
        print(f"{scale:.15g}x: {result[3]:.3f} s | forbidden/unobserved/detected: {counts}",
              flush=True)
        rk4.save_results(prefix, x, y, args.duration, args.step, args.threads, compilation, result)
        if args.convergence and (len(scales) == 1 or scale in scales[-2:]):
            report["convergence"] = convergence(prefix, x, y, result, args.duration,
                                                args.step, args.jump_seconds)
            print(f"{scale:.15g}x convergence: {report['convergence']}", flush=True)

        if args.center is None and scale != scales[-1]:
            center, active = choose_center(x, y, *result[:2], span / scales[index + 1],
                                           args.jump_seconds)
            selection = "neighbor contrast" if active else "parent midpoint (no active edges)"

    plot_series(panels, args.duration, args.output)
    elapsed = perf_counter() - start
    metadata = dict(grid=args.grid, domain_rad=base.tolist(), duration_s=args.duration,
                    step_s=args.step, threads=args.threads, jump_seconds=args.jump_seconds,
                    compilation_s=compilation, elapsed_s=elapsed, method="RK4",
                    outcome_order=["forbidden", "unobserved", "detected"], panels=reports)
    Path(f"{args.output}.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Total: {elapsed:.3f} s | Saved {args.output}.pdf and {args.output}.json")


if __name__ == "__main__":
    main()
