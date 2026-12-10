# Experiment notes

These notes preserve the original experiment-by-experiment documentation. Historical commands and output names retain their original context. Use the main README for the current repository paths. Benchmark reruns can report different wall times from the archived figure datasets.

# Double Pendulum Chaos

Two double pendulums start from rest with the same lower-arm angle and a difference of just 0.001 radians (about 0.057 degrees) in their upper-arm angles. Watch their paths diverge and see how the distance between their lower masses changes over time.

## Run in VS Code on Windows

Open this folder in VS Code and run these commands in the integrated terminal with Python 3 installed.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe double_pendulum.py
```

The script opens four Matplotlib windows on a desktop with a graphical backend. All four show Run B's first-arm angle offset from Run A.

- **Animation** overlays Run A (baseline) and Run B (offset) and draws trails for their lower masses.
- **Separation** plots the distance between the lower masses in metres over the full 30-second simulation.
- **Mechanical energy** plots kinetic, gravitational potential, and total energy for both runs in joules. Potential energy is zero when both arms point straight down. The drift panel subtracts each run's own initial total energy and reports its maximum absolute deviation over the sampled times. The ideal model conserves total energy, so drift helps assess integration accuracy.
- **Phase-space projections** plot angular velocity in radians per second against angle in radians, with one panel per arm and both runs overlaid. Angles are unwrapped, so they continue through full rotations.

## How it works

Each pendulum has two 1 kg point masses on 1 m rigid, massless rods. The model uses gravity of 9.81 m/s² and omits friction and air resistance. Angles are measured from the downward vertical.

NumPy solves the coupled equations for the angular accelerations. SciPy integrates the motion with the DOP853 solver and samples the result every 0.02 seconds. Matplotlib uses the resulting Cartesian coordinates to draw the animation and separation plot.

Change `initial_angle_offset_rad` near the top of `double_pendulum.py` and rerun to explore sensitivity to initial conditions. Set it to `0.0` to compare identical initial conditions and see zero separation throughout.

For an MP4, install FFmpeg, make it available on your PATH, and uncomment the `ani.save(...)` line.

## V5 — First-flip heatmap

Run a small grid first, then generate the default 51 × 51 heatmap.

```powershell
.\.venv\Scripts\python.exe flip_heatmap.py --grid 9 9 --duration 3 --output first_flip_small
.\.venv\Scripts\python.exe flip_heatmap.py
```

The default domain is −π to π radians for both arms. The default observation
window is 10 seconds. Use `--grid N1 N2`, `--domain MIN1 MAX1 MIN2 MAX2`,
and `--duration SECONDS` to change the sampling. The solver defaults to DOP853
with `--rtol 1e-8 --atol 1e-10 --max-step 0.05`. Use `--method` to select
DOP853, RK45, or Radau. Run `python flip_heatmap.py --help` for all options.

### Energy threshold and first-flip events

Let A = g(m₁ + m₂)L₁ and B = gm₂L₂. With both arms hanging down as the
zero of potential energy, U = A(1 − cos θ₁) + B(1 − cos θ₂).
Both arms start at rest, so the initial mechanical energy equals U.
At upper-arm upright the potential is at least 2A, attained when the lower
arm points down. At lower-arm upright it is at least 2B, attained when
the upper arm points down. Kinetic energy is nonnegative, so if the initial
energy is strictly below 2 min(A, B), neither arm can reach upright.
The default model gives a threshold of 19.62 J. The contour shows equality.
Points at or above the threshold may or may not flip within the window.

Angles are treated periodically. A configuration starting upright is recorded
at zero seconds, including the ±π endpoints. SciPy locates the first upright
event with root finding inside a solver step and stops the trajectory there.
A small floating-point allowance is used at the upright and energy boundaries.

### Outputs

The command prints the sweep time, total time including saving, and the
counts for all three outcomes. It writes these files using the `--output` prefix.

- **first_flip.pdf** contains the heatmap, a seconds scale, and the analytical energy contour.
- **first_flip.npz** contains the two angle axes in radians, outcome codes
  (0 forbidden, 1 no flip observed, 2 detected), and first-flip times in seconds.
  Both arrays use row = lower arm, column = upper arm. Times are NaN when no
  flip was detected. Solver settings, physical parameters, and sweep time
  are included.

Load the arrays with `numpy.load("first_flip.npz")`. The heatmap shows
first-flip behaviour over a finite observation window. It cannot classify
chaotic and regular motion. Nearby configurations can yield very different
times, especially late in the run. Event detection can miss grazing contacts
or an outward and return crossing within one solver step. Reduce the maximum
step and tighten tolerances when investigating individual cells. Finer grids
require more integrations, and endpoints one full turn apart are included
as separate samples.

## V6 — Parallel RK4 first-flip heatmap

Install the updated requirements in your existing Python environment. V6
requires Numba; the measurements below use Python 3.14.5, Numba 0.68.1,
and SciPy 1.18.1.

```powershell
python -m pip install -r requirements.txt
python flip_heatmap_rk4.py --grid 500 500 --duration 10 --step 0.002 --threads 8 --output first_flip_rk4_500
python benchmark_rk4.py --threads 8
```

Run `python flip_heatmap_rk4.py --help` for defaults and options, including
custom bounds via `--domain MIN1 MAX1 MIN2 MAX2`. The default grid is
100 × 100. The benchmark regenerates all three resolution pairs and the
benchmark graph. Choose a thread count supported by your machine.
`python flip_heatmap.py` still runs the adaptive SciPy reference, and
`python double_pendulum.py` still opens the original four figures.

V6 solves the same coupled equations with a scalar 2 × 2 solve and classical
four-stage RK4. Numba compiles the integration loop and distributes independent
grid rows across CPU workers with `prange`. The analytical energy threshold
and outcome codes match V5. Integration stops after the first bracketed
upright crossing. A cubic interpolant uses endpoint angles and angular
velocities to estimate the crossing time within that step. The last step is
shortened when the observation duration is not a multiple of the timestep.

The `--output` prefix names a PDF heatmap and a compressed NPZ file. The
NPZ uses the V5 angle axes, outcome codes, and time arrays. It also records
the RK4 timestep, thread count, compilation and sweep times, and the maximum
sampled absolute mechanical energy drift for each configuration in joules.
Drift is measured from each trajectory's initial energy at completed step
endpoints and the estimated flip time; pruned cells have NaN drift.

### Measured performance

Measurements were taken on an Intel Core i7-1165G7 with eight logical CPUs.
Both solvers used the same inclusive −π to π grid, physical parameters,
release-from-rest states, and 10 s window. The reference used V5 defaults
(DOP853, rtol 1e-8, atol 1e-10, maximum step 0.05 s). RK4 used a 0.002 s
step and eight threads. Timings exclude plotting, file I/O, imports, and
thread-pool warm-up. The reference was timed once and each RK4 number is
the median of three warm sweeps. Fresh JIT compilation took **2.231 s**,
measured separately.

| Grid | V5 sweep | V6 sweep | Forbidden | Unobserved | Detected |
|---|---:|---:|---:|---:|---:|
| 51 × 51 | 90.948 s | 0.1303 s | 773 | 268 | 1,560 |
| 100 × 100 | | 0.5096 s | 3,004 | 1,126 | 5,870 |
| 250 × 250 | | 5.084 s | 19,000 | 7,388 | 36,112 |
| 500 × 500 | | 22.150 s | 76,304 | 29,280 | 144,416 |

The matched-grid warm speedup was **698×**. See `v6_benchmark.pdf` for
the benchmark graph and `v6_benchmark.npz` for matched-grid arrays,
timings, and error statistics. The generated resolution series uses
`first_flip_rk4_100`, `first_flip_rk4_250`, and `first_flip_rk4_500`
as the PDF and NPZ prefixes.

### Numerical checks and limitations

All 2,601 matched-grid cells agreed on outcome at both RK4 step sizes.
For the 1,560 mutually detected flips at 0.002 s, the median, 95th percentile,
and maximum differences versus default DOP853 were 1.33e-9 s, 3.94e-7 s,
and 4.57e-4 s. Peak energy drift was 5.15e-6 J on that grid and 5.45e-6 J
on the 500 × 500 grid. The 0.001 s run reduced matched-grid peak drift
to 3.31e-7 J. Its maximum difference versus default DOP853 increased to
5.59e-4 s. A tighter DOP853 rerun at the two symmetric worst cells located
the flip near 9.986 s. At those cells, the default DOP853 error was 5.62e-4 s,
and the RK4 error fell from 1.05e-4 s to 2.97e-6 s when the timestep was halved.

For eight selected positive first-flip times, a tighter DOP853 reference
(rtol 1e-12, atol 1e-14, maximum step 0.005 s) gave the following convergence
results. These errors apply to the sampled trajectories.

| RK4 step (s) | Worst timing error (s) | Worst energy drift (J) |
|---:|---:|---:|
| 0.008 | 5.87e-6 | 5.55e-4 |
| 0.004 | 1.98e-7 | 4.50e-5 |
| 0.002 | 6.89e-9 | 2.96e-6 |
| 0.001 | 2.59e-10 | 1.90e-7 |

The 500 × 500 map had zero outcome differences under simultaneous sign
reversal of both angles and a maximum timing difference of 2.20e-7 s.
A small-grid test also checked 2π periodicity and identical results with
one and eight threads. The benchmark checks the compiled accelerations and
energy against the original model and renders the V1–V4 figures.

Fixed-step crossing detection can miss a grazing contact or an outward
and return crossing within a single step. Late first-flip times can be
sensitive to solver error; reduce the timestep and cross-check sensitive
cells with the adaptive reference. These plots describe first-flip behaviour
within the selected observation window.

## V7 — Multiscale first-flip analysis

Run the automatic four-panel analysis, including the timestep checks.

```powershell
python multiscale_flip.py --convergence
```

The defaults are a 121 × 121 grid per panel, −π to π radians for both
arms, a 10 s observation window, a 0.002 s step and up to eight CPU
threads. Use `--grid N1 N2`, `--domain MIN1 MAX1 MIN2 MAX2`, `--duration`,
`--step`, `--threads` and `--jump-seconds` to change the settings.
Custom domains and centres are in radians. Use `--center THETA1 THETA2`
to keep one fixed centre across the four panels. Add `--magnification`
to compute one manual window, which must fit inside the base domain.

```powershell
python multiscale_flip.py --center -1.43309 -2.77455 --magnification 1000 --grid 201 201 --output manual_zoom
```

### How regions are chosen

Starting from the 1× map, the automatic selector scores horizontal and
vertical neighbours. An edge contributes if it separates a detected flip
from an unobserved flip, or if both flipped and their times differ by
at least 0.5 s (configurable). Edges touching the analytically forbidden
region are excluded from this score so the known energy boundary does
not drive zoom selection. The next window is centred at the highest
local edge density that fits within the parent panel. When there are
no eligible edges, the window uses the parent midpoint and the JSON
records the fallback.

The two angular spans shrink by the same factor at each level. Each
window gets a new inclusive angular grid and a fresh V6 RK4 sweep.
The four-panel figure draws the next window on each parent, uses the
same 0–10 s colour scale for the measured run, and preserves separate
colours for forbidden and unobserved cells. It draws the analytical
energy contour where that boundary intersects the panel.

### Measured results and files

The following run used 121 × 121 configurations per panel and eight
threads on the i7-1165G7. Fresh compilation took **1.380 s**. The full
run took **33.823 s**, including four baseline sweeps, the convergence
sweeps, plotting and saving. Times in the table are baseline sweeps only.

| Magnification | Angular span per axis (rad) | Sweep (s) | Forbidden | Unobserved | Detected |
|---|---:|---:|---:|---:|---:|
| 1× | 6.28319 | 0.597 | 4,405 | 1,700 | 8,536 |
| 10× | 0.628319 | 1.175 | 0 | 932 | 13,709 |
| 100× | 0.0628319 | 1.883 | 0 | 4,365 | 10,276 |
| 1,000× | 0.00628319 | 1.991 | 0 | 4,860 | 9,781 |

- [Four-panel PDF](../results/figures/v7_multiscale.pdf) and [run metadata](../results/data/v7_multiscale.json)
  give the zoom sequence, exact radian bounds, settings, counts and timings.
- Each `v7_multiscale_{1,10,100,1000}x` prefix has a standalone PDF and
  a V6-format NPZ with its angle axes, outcome codes, first-flip times,
  energy drift and simulation parameters.
- The two `*_convergence.npz` files include outcomes, times, drift and
  sweep timings at all three steps, plus the numerical uncertainty mask.

### Timestep convergence and interpretation

`--convergence` resimulates the same 100× and 1,000× coordinates (or the
single manual window) at half and quarter step. A cell is flagged for
numerical uncertainty if its outcome changes or, when detected across
all three runs, its first-flip time shifts by more than one tenth of the
jump threshold between successive steps. An edge persists if it meets
the same contrast rule at every step and neither endpoint is flagged.
The uncertainty mask is threshold-based, so the timing-error summaries
also report differences below that threshold.

| Magnification | Max timing shift, 0.002 → 0.001 s | Max timing shift, 0.001 → 0.0005 s | Persistent outcome edges | Persistent ≥0.5 s timing edges |
|---|---:|---:|---:|---:|
| 100× | 572 µs | 31.5 µs | 3,211 / 3,211 | 1,424 / 1,424 |
| 1,000× | 1,051 µs | 57.0 µs | 1,861 / 1,861 | 386 / 386 |

Both grids had zero changes in outcome through the timestep sequence.
The half- and quarter-step sweeps took 3.649 s and 7.428 s at 100×,
and 3.886 s and 9.075 s at 1,000×, respectively. Five points per panel
were checked by direct RK4 integration. Adaptive DOP853 spot checks at
12 endpoints of six contrast edges at 1,000× (rtol 1e-12, atol 1e-14,
maximum step 0.005 s) matched all outcomes. The nine detected flips
differed from quarter-step RK4 by at most 1.21 µs. The original V1–V4
figures, V5 reference command and V6 verification and command were also
checked.

The observed contrast at these sampled points persists across the
tested numerical settings. It describes sensitivity of first-flip
times and outcomes to initial angles within a finite 10 s window.
An unobserved trajectory may flip after that window. Grazing crossings
and very late, sensitive trajectories still warrant tighter checks.
The adaptive zoom path selects for contrast and samples different
windows at different scales. It does not establish a scaling range for
one fixed boundary, so no box-counting dimension is reported.

### Custom four-panel magnifications

Supply four increasing values with `--scales`. When the first scale
is above 1×, supply a common centre in radians. The example centre
below lies on a flip/no-flip boundary at the 0.002 s timestep.

```powershell
python multiscale_flip.py --scales 1000 10000 100000 1000000 --center -1.43392777270901 -2.77303147544615 --convergence --output v7_deep_zoom
```

The command creates `v7_deep_zoom.pdf` and the matching per-panel
data and figures. With custom scales, `--convergence` checks the last
two panels. In this example the first timestep halving changed 2
classifications at 100,000× and 8 at 1,000,000×, out of 14,641 per panel.
The second halving changed zero classifications at either scale.

## V8 — Directional finite-time Lyapunov mapping

For a reference state `(θ₁, ω₁, θ₂, ω₂)`, let τ = √(L₁/g).
Form the dimensionless displacement
`δq = (wrap(δθ₁), τδω₁, wrap(δθ₂), τδω₂)`,
where `wrap` takes the shortest angular difference in [−π, π).
The four components are in radians or radians after scaling time by τ.
The Euclidean norm therefore compares like units. The input perturbation
direction is specified in these scaled coordinates and normalised.

The reference starts with zero angular velocities. A nearby state is
initialised in the chosen direction with dimensionless norm ε. Both
states evolve under the same Numba RK4 step from V6. At each checkpoint,
compute the actual initial and final separation norms r₀ and r₁, add
log(r₁/r₀), and reset the neighbour to a separation of ε along the
new direction. The last interval is shortened as needed, and the sum
is divided by the accumulated integration time in seconds. Aligned
intervals keep their requested full timestep. Unaligned intervals use
equal substeps up to the requested maximum for that segment. Reference
angles are recentered modulo 2π at checkpoints to limit rounding in
long rotations. Energy drift is the maximum sampled |E(t) − E(0)| at
reference checkpoints, including the final one.

This single-perturbation Benettin-style procedure estimates a
directional finite-time growth rate in s⁻¹. With a generic direction,
sufficient time, and converged numerical settings and perturbation
size, it can approach the largest asymptotic Lyapunov exponent.
Finite-time rates depend on the start, direction and metric. A positive
finite-time rate alone does not establish chaos.

### Commands and files

From the project folder, with the existing requirements installed:

```powershell
python lyapunov_map.py --grid 9 7 --duration 2.037 --threads 4 --output v8_smoke
python validate_lyapunov.py
python lyapunov_map.py --match first_flip_rk4.npz --grid 151 151 --duration 100 --threads 8 --output v8_full_100s
python lyapunov_map.py --match v7_adaptive_100s_1000x.npz --grid 121 121 --duration 100 --threads 8 --output v8_zoom_100s
python validate_lyapunov.py --paired-map v8_full_100s.npz
python validate_lyapunov.py --paired-map v8_zoom_100s.npz
```

Without a source file, the default is a 101 × 101 grid over −π to π
on both axes. Use `--domain MIN1 MAX1 MIN2 MAX2` for a fresh custom domain.
With `--match`, omit `--grid` to compute on **every** source coordinate.
The commands above take exact, endpoint-inclusive subsets of the saved
100-second grids for both sides of each comparison. No rate or first-flip
time is interpolated. The sampled overview uses 151 × 151 nodes of the
original 1,000 × 1,000 grid, so the comparison displays fewer fine details.
V8 integrates every starting condition for the entire requested duration,
including low-energy configurations and trajectories that flip.

Options include `--duration`, `--step`, `--epsilon`, `--interval`,
`--direction DTHETA1 DOMEGA1_SCALED DTHETA2 DOMEGA2_SCALED`, and
`--threads`. The illustrated defaults are 100 s, 0.002 s, 1e-7,
0.1 s, direction (1,0,0,0), and up to eight threads. Each map saves a
PDF and NPZ. The NPZ includes the rates, parameters, axes, actual elapsed
times, drift and status codes (0 valid, 1 non-finite, 2 collapsed).
Invalid rates are NaN. Maps use a zero-centred diverging scale spanning all finite values, with grey for invalid cells. Mixed-sign maps use a symmetric logarithmic scale with a linear core of ±0.01 s⁻¹; single-sign maps use a linear scale. A matched
run adds a comparison PDF and stores the first-flip arrays and source
indices. Validation saves running-rate and free-trajectory PDFs, plus
NPZ traces and JSON measurements.

### Measured performance

The following 100-second runs used 0.002 s RK4 steps and eight threads
on the i7-1165G7, with Python 3.14.5 and Numba 0.68.1. Timings are
single measurements per grid. Sweep time excludes JIT compilation,
plotting and file output. A separate 9 × 7 smoke test exercised a
partial last interval. Unlike the first-flip sweeps, these runs evolve
two trajectories for the entire window in every cell.

| Domain and grid | Compilation (s) | Sweep (s) | Valid cells | Maximum sampled energy drift (J) |
|---|---:|---:|---:|---:|
| Full domain, 31 × 31 | 7.969 | 8.262 | 961 | 3.11e-5 |
| Matched full domain, 151 × 151 | 7.867 | 124.376 | 22,801 | 4.06e-5 |
| Matched V7 1,000× bounds, 121 × 121 | 6.612 | 65.833 | 14,641 | 1.68e-6 |

- [Full-domain rate map](../results/figures/v8_full_100s.pdf) and [matched comparison](../results/figures/v8_full_100s_comparison.pdf)
- [V7-region rate map](../results/figures/v8_zoom_100s.pdf) and [matched comparison](../results/figures/v8_zoom_100s_comparison.pdf)
- [Running rate](../results/figures/v8_diagnostics_running.pdf) and [low- and high-sensitivity trajectories](../results/figures/v8_diagnostics_trajectories.pdf)

### Verification and findings

A diagonal system with analytical rates +0.7, −0.4 and 0 s⁻¹ recovered
all three within 1.2e-14 s⁻¹. An unrepresentable perturbation returned
the collapsed status. A 10 s sign-reversal test with the correspondingly
reversed perturbation returned the same rate, and shifting the initial
angles by full rotations changed it by 6.88e-9 s⁻¹. Both saved maps matched
their first-flip source coordinates and arrays exactly. All mapped cells
completed the 100 s window. V1–V4 rendered and the V5, V6 and V7 commands
passed small-grid checks, including the V6 numerical verification.

| Initial angles (rad) | 10 s | 50 s | 100 s | 200 s | Peak drift through 200 s (J) |
|---|---:|---:|---:|---:|---:|
| (0.02, −0.01) | 0.06192 | −0.0000165 | 0.000263 | 0.001604 | 1.20e-11 |
| V7 centre (−1.21821, −1.74835) | 0.47538 | 0.33963 | 0.54239 | 0.52871 | 1.43e-6 |
| (2, 2.5) | 1.93351 | 1.48702 | 1.41477 | 1.49763 | 1.52e-5 |

Rates are in s⁻¹. The near-equilibrium free-pair separation remains
bounded over the illustrated 20 s. Its finite-time rate can have
either sign and varies with initial direction. The large-angle pair
separates by orders of magnitude over the same window.

The independent reference integrates both trajectories with SciPy
DOP853 (rtol 1e-12, atol 2e-14, maximum step 0.01 s) using the original
matrix-solve RHS. At 2 s the largest difference was 1.45e-8 in the
dimensionless reference state and 5.75e-8 s⁻¹ in directional rate.
For (2, 2.5) at 10 s, the rate was 1.96892 s⁻¹ with DOP853 versus
1.93351, 1.96753 and 1.96884 s⁻¹ with RK4 steps of 0.002, 0.001 and
0.0005 s respectively. At 100 s, DOP853 gave 0.49282 s⁻¹ at the V7
centre and 1.50079 s⁻¹ for (2, 2.5), compared with default RK4 rates
of 0.54239 and 1.41477 s⁻¹. Small energy drift does not ensure that a
sensitive trajectory follows the reference after extended integration.

The 100 s parameter sweep tested steps of 0.004, 0.002, 0.001 and
0.0005 s; ε of 1e-6, 1e-7 and 1e-8; intervals of 0.05, 0.1 and
0.2 s; and three starting directions. At the V7 centre, varying ε
changed the default rate by at most 8.1e-8 s⁻¹. The tested directions
gave 0.5375–0.5430 s⁻¹ and the intervals gave 0.5406–0.5882 s⁻¹.
Timestep changes gave 0.4327–0.5850 s⁻¹ without monotonic convergence
at 100 s. The default maps therefore provide exploratory finite-time
estimates. Exact late-time values at individual sensitive coordinates
remain unresolved under this refinement. Shorter checkpoints and
comparisons with an adaptive reference help separate local growth
from the effects of long-time trajectory divergence. An overly large
perturbation or interval can leave the local separation regime, and an
overly small perturbation can be lost to rounding.

### First flips versus finite-time growth

The exploratory comparison marks cells touching an allowed flip/no-flip
edge or a neighbouring detected-time jump of at least 0.5 s. It excludes
energetically forbidden cells from this comparison only. On the matched
full-domain grid, 8,929 marked cells had median 1.103 s⁻¹ and 6,977 other
eligible cells had median 1.227 s⁻¹. On the V7 zoom, the respective medians
were 0.576 and 0.579 s⁻¹. The marked cells did not consistently have
higher estimates across energy quartiles. For eligible cells on the
overview, the Spearman association between initial energy and rate
was 0.830. These are descriptive statistics for spatially dependent
samples, and the edge counts depend on grid spacing and jump threshold.
First-flip texture and finite-time growth measure different properties.
Full quartile results are saved in `v8_map_statistics.json`. The figures
do not establish fractal scaling or classify a trajectory from a single
finite-time rate.
