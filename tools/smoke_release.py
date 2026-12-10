"""End-to-end checks for the published double pendulum project."""
from pathlib import Path
import os
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numba import config
from PIL import Image

import benchmark_rk4
import double_pendulum
import flip_heatmap_rk4 as rk4
from validate_lyapunov import check_known

ROOT = Path(__file__).resolve().parents[1]


def check_links():
    for file in (ROOT / "README.md", ROOT / "docs/experiment-notes.md", ROOT / "docs/provenance.md"):
        for target in re.findall(r"\]\(([^()]+)\)", file.read_text(encoding="utf-8")):
            if target.startswith(("https://", "http://", "#")):
                continue
            path = file.parent / target.split("#", 1)[0]
            assert path.exists(), (file.name, target)
            if path.suffix.lower() in {".gif", ".png"}:
                with Image.open(path) as image:
                    assert image.width >= 500 and image.height >= 300
                    if path.suffix.lower() == ".gif":
                        assert image.is_animated and image.n_frames > 100


def check_model():
    original_show = plt.show

    def render():
        assert len(plt.get_fignums()) == 4
        for number in plt.get_fignums():
            plt.figure(number).canvas.draw()
        plt.close("all")

    try:
        plt.show = render
        double_pendulum.main()
    finally:
        plt.show = original_show

    first = double_pendulum.simulate(double_pendulum.initial_a)
    second = double_pendulum.simulate(double_pendulum.initial_b)
    np.testing.assert_array_equal(first, double_pendulum.simulate(double_pendulum.initial_a))
    a, b = [double_pendulum.positions(state) for state in (first, second)]
    distance = np.hypot(a[2] - b[2], a[3] - b[3])
    assert np.isclose(distance[0], .001)
    assert np.isclose(distance.max(), 3.288, atol=.001)
    for state, coordinates in ((first, a), (second, b)):
        total = double_pendulum.mechanical_energy(state, coordinates)[2]
        assert np.max(abs(total - total[0])) < 1e-6


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True,
                   env={**os.environ, "MPLBACKEND": "Agg"})


def check_commands(threads):
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        reference, fast, multiscale, lyapunov = [directory / stem for stem in
                                                ("reference", "rk4", "multiscale", "lyapunov")]
        run("flip_heatmap.py", "--grid", 5, 5, "--duration", .3, "--output", reference)
        run("flip_heatmap_rk4.py", "--grid", 5, 5, "--duration", .3, "--threads", threads,
            "--output", fast)
        run("multiscale_flip.py", "--grid", 7, 7, "--duration", .3, "--threads", threads,
            "--output", multiscale)
        run("lyapunov_map.py", "--match", fast.with_suffix(".npz"), "--duration", .3,
            "--threads", threads, "--output", lyapunov)
        with np.load(reference.with_suffix(".npz")) as ref, np.load(fast.with_suffix(".npz")) as opt:
            np.testing.assert_array_equal(ref["outcome"], opt["outcome"])
        with np.load(lyapunov.with_suffix(".npz")) as result, np.load(fast.with_suffix(".npz")) as opt:
            np.testing.assert_array_equal(result["theta1_rad"], opt["theta1_rad"])
            np.testing.assert_array_equal(result["theta2_rad"], opt["theta2_rad"])
            assert not result["status"].any()
            np.testing.assert_allclose(result["elapsed_s"], .3)
        run("-m", "tools.reproduce_adaptive", "--source", fast.with_suffix(".npz"),
            "--grid", 5, "--threads", threads, "--output", directory / "adaptive")


def main():
    check_links()
    check_model()
    threads = min(config.NUMBA_NUM_THREADS, 8)
    rk4.prepare(threads)
    benchmark_rk4.verify_model(threads)
    check_known()
    check_commands(threads)
    print("Release checks passed: all README assets and V1–V8 entry points.")


if __name__ == "__main__":
    main()
