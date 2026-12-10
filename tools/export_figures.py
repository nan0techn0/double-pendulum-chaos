"""Regenerate README images from the simulation and archived PDFs."""
from pathlib import Path
from shutil import which
from subprocess import run

import matplotlib
matplotlib.use("Agg")

from double_pendulum import main as render_pendulum

FIGURES = Path("results/figures")
PDF_STEMS = ("first_flip_rk4", "v7_adaptive_100s", "v6_benchmark",
             "v8_full_100s", "v8_full_100s_comparison", "v8_zoom_100s_comparison",
             "v8_diagnostics_running", "v8_diagnostics_trajectories")


def main():
    converter = which("pdftoppm")
    if converter is None:
        raise SystemExit("Install Poppler and put pdftoppm on PATH to export the PDF panels.")
    render_pendulum(figure_dir=FIGURES)
    for stem in PDF_STEMS:
        target = FIGURES / stem
        run([converter, "-singlefile", "-scale-to", "1800", "-png",
             str(target.with_suffix(".pdf")), str(target)], check=True)


if __name__ == "__main__":
    main()
