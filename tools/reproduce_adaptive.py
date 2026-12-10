"""Rerun the published adaptive zoom path from the full-domain data."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import flip_heatmap_rk4 as rk4
from multiscale_flip import choose_center, plot_series, zoom_bounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/data/first_flip_rk4.npz"))
    parser.add_argument("--output", type=Path, default=Path("runs/v7_adaptive_100s"))
    parser.add_argument("--grid", type=int, default=201)
    parser.add_argument("--threads", type=int, default=rk4.DEFAULT_THREADS)
    args = parser.parse_args()
    if args.grid < 3:
        parser.error("grid must be at least 3")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with np.load(args.source) as data:
        x, y = data["theta1_rad"], data["theta2_rad"]
        duration, step = float(data["duration"]), float(data["step"])
        result = tuple(data[key] for key in ("outcome", "first_flip_seconds", "max_energy_drift_j"))
        result += (float(data["sweep_seconds"]),)
        for name in ("g", "m1", "m2", "L1", "L2"):
            if float(data[name]) != getattr(rk4, name):
                parser.error(f"source uses a different {name}")
    start = perf_counter()
    base = np.array([x[0], x[-1], y[0], y[-1]])
    span = base[1::2] - base[::2]
    panels = [(1, base, x, y, result)]
    compilation = rk4.prepare(args.threads)
    for scale in (10, 100, 1000):
        center, active = choose_center(x, y, *result[:2], span / scale, .5)
        if not active:
            print(f"{scale}x: no eligible contrasts; using the parent midpoint.")
        bounds = zoom_bounds(center, base, scale)
        x = np.linspace(*bounds[:2], args.grid)
        y = np.linspace(*bounds[2:], args.grid)
        result = rk4.run_sweep(x, y, duration, step)
        panels.append((scale, bounds, x, y, result))
        rk4.save_results(f"{args.output}_{scale}x", x, y, duration, step,
                         args.threads, compilation, result)
        print(f"{scale}x: {result[3]:.3f} s", flush=True)

    plot_series(panels, duration, args.output)
    reports = [dict(scale=scale, bounds_rad=bounds.tolist(), grid=[len(x), len(y)],
                    sweep_s=result[3], counts=np.bincount(result[0].ravel(), minlength=3).tolist())
               for scale, bounds, x, y, result in panels]
    elapsed = perf_counter() - start
    Path(f"{args.output}.json").write_text(json.dumps(dict(
        source=str(args.source), duration_s=duration, step_s=step, jump_seconds=.5,
        compilation_s=compilation, threads=args.threads, elapsed_s=elapsed,
        panels=reports), indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}.pdf in {elapsed:.3f} s")


if __name__ == "__main__":
    main()
