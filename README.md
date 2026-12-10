# Double Pendulum Chaos

This computational physics project studies how two coupled pendulums amplify small differences in their starting angles. It follows the same mechanical model from a single animated trajectory to million-cell first-flip surveys, adaptive angular zooms and finite-time Lyapunov maps. The goal is to see which patterns survive changes in numerical settings and which depend on how the experiment is measured.

![Two simulated double pendulums with overlapping trajectories and moving bob trails](results/figures/double_pendulum.gif)

*The two runs start from rest. Run B's upper arm starts 0.001 rad from Run A's. This 16-second excerpt shows that small initial differences can grow substantially even though both runs follow the same equations.*

## Results

### Trajectories, energy and phase space

The lower masses start 1 mm apart and reach 3.288 m separation in the 30-second baseline. The maximum absolute energy deviations in the two reference trajectories were 4.22 × 10⁻⁸ J and 5.17 × 10⁻⁸ J.

![Distance between the two lower masses versus time](results/figures/trajectory_separation.png)

*Separation is the Euclidean distance between the lower bobs. It measures divergence in physical position.*

![Kinetic, gravitational potential, total energy and total energy drift for the two runs](results/figures/mechanical_energy.png)

*Kinetic and potential energy exchange as the pendulums move. The drift panel measures change relative to each trajectory's own initial total energy.*

![Phase portraits for both arms with both runs overlaid](results/figures/phase_space.png)

*Phase portraits use unwrapped angles, so successive rotations remain visible. Each panel is a two-dimensional projection of the full four-dimensional state.*

### First-flip time and multiscale structure

The published 100-second map uses one million initial conditions over −π to π radians for both arms. Of these, 305,836 were energetically forbidden from flipping, 27,755 did not flip within 100 s, and 666,409 had a detected flip.

![1000 by 1000 first-flip map with analytical energy contour](results/figures/first_flip_rk4.png)

*The orange curve marks the analytical energy threshold. Grey cells cannot reach upright under the model's conserved energy. Dark cells outside that region had no detected flip within 100 s.*

![Four panels showing full domain and 10x, 100x and 1000x adaptive zooms](results/figures/v7_adaptive_100s.png)

*The 1× panel uses the saved million-cell map. Each box marks the next window. The 10×, 100× and 1,000× panels each use a new 201 × 201 integration grid and the same seconds scale. Windows are chosen from local density of flip/no-flip changes or neighbouring timing jumps of at least 0.5 s, excluding edges that touch forbidden cells. A refined [fixed-centre 100 s experiment](results/figures/v7_deep_zoom_100s.pdf) found both persistent timing jumps and large pointwise changes under timestep refinement.*

### Finite-time Lyapunov mapping

![Signed 100-second directional finite-time Lyapunov rates](results/figures/v8_full_100s.png)

*Rates use the complete angular state, with zero centred on the colour scale. A symmetric logarithmic scale with a linear core around zero makes weak rates visible while retaining the full measured range.*

![Side-by-side comparison of first-flip times and Lyapunov rates on identical angular coordinates](results/figures/v8_full_100s_comparison.png)

*Both sides use the same 151 × 151 coordinate subset of the published first-flip grid. The [1,000× comparison](results/figures/v8_zoom_100s_comparison.png) uses common coordinates within the adaptive V7 region. Sharp first-flip changes did not consistently coincide with higher directional growth rates. In that zoom, the medians were 0.576 s⁻¹ for cells touching a flagged first-flip edge and 0.579 s⁻¹ for the other eligible cells.*

![Running directional growth rates for three initial conditions](results/figures/v8_diagnostics_running.png)

*The near-equilibrium case approaches zero. The selected large-angle cases remain positive over the sampled windows. [Free trajectory comparisons](results/figures/v8_diagnostics_trajectories.png) show how the scaled separation evolves without renormalisation.*

## Physical and numerical model

The pendulum consists of point masses $m_1,m_2$ on massless, rigid arms of lengths $L_1,L_2$. The pivot is fixed, and gravity is uniform. The study uses $m_1=m_2=1$ kg, $L_1=L_2=1$ m and $g=9.81$ m/s². Absolute arm angles are measured from the downward vertical. There is no damping or forcing.

Writing $\Delta=\theta_1-\theta_2$ and $\omega_i=\dot\theta_i$, the angular accelerations satisfy

```math
\begin{bmatrix}
(m_1+m_2)L_1 & m_2L_2\cos\Delta \\
L_1\cos\Delta & L_2
\end{bmatrix}
\begin{bmatrix}\dot\omega_1\\\dot\omega_2\end{bmatrix}
=
\begin{bmatrix}
-(m_1+m_2)g\sin\theta_1-m_2L_2\omega_2^2\sin\Delta \\
L_1\omega_1^2\sin\Delta-g\sin\theta_2
\end{bmatrix}.
```

Gravitational potential is zero at the downward equilibrium. With $A=g(m_1+m_2)L_1$ and $B=gm_2L_2$,

$$
U = A(1-\cos\theta_1)+B(1-\cos\theta_2).
$$

A release from rest has $E_0=U$. The minimum potential on the upper-arm upright set is $2A$, and on the lower-arm upright set it is $2B$. Kinetic energy is nonnegative, so $E_0<2\min(A,B)=19.62\,\mathrm{J}$ excludes either flip. Meeting this energy threshold gives permission in the energy budget, while actual reachability and timing depend on the dynamics. A trajectory starting upright is recorded at time zero.

**Integration.** SciPy DOP853 provides the adaptive reference. Its terminal events locate the first upright crossing. The accelerated solver uses classical fixed-step RK4 and a scalar 2 × 2 solve compiled with Numba. Independent grid rows run via `prange`. An endpoint-bracketed event uses a cubic Hermite interpolant of angle and angular velocity. Each first-flip integration stops at the detected event or the specified horizon. A crossing and return inside one step, or a grazing contact, can escape detection.

**Directional growth.** V8 evolves two complete states for the full window. With $\tau=\sqrt{L_1/g}$, the displacement metric is the Euclidean norm of $(\mathrm{wrap}\,\delta\theta_1,\tau\delta\omega_1,\mathrm{wrap}\,\delta\theta_2,\tau\delta\omega_2)$. At each checkpoint the solver records $\log(r_1/r_0)$ and resets the separation along its current direction. The finite-time rate is the sum divided by the actual accumulated duration. Given a generic starting direction and appropriate convergence, this procedure can approach the largest asymptotic exponent. A positive finite-time rate alone does not establish chaos.

## Measured performance

These are recorded wall times. Sweep timings exclude JIT compilation, plotting and export. The 51 × 51 comparison used the same domain, dynamics and 10-second observation window. It compares the serial adaptive reference against the eight-thread fixed-step implementation.

| Experiment | Grid and duration | Sweep | JIT |
|---|---|---:|---:|
| V5 DOP853 reference | 51 × 51, 10 s | 90.948 s | — |
| V6 RK4, same grid | 51 × 51, 10 s | 0.1303 s | 2.231 s |
| V6 RK4 resolution sweep | 500 × 500, 10 s | 22.150 s | 2.231 s |
| Published first-flip map | 1,000 × 1,000, 100 s | 131.262 s | 7.488 s |
| Published Lyapunov overview | 151 × 151, 100 s | 86.263 s | 4.769 s |
| Published Lyapunov zoom | 121 × 121, 100 s | 64.043 s | 6.248 s |

The matched-grid benchmark measured a **698× warm-sweep speedup** on the recorded machine. The archived Lyapunov figures use the runs whose timings are stored in their NPZ files. An earlier repeat measured 124.376 s and 65.833 s for the same overview and zoom sizes. V8 evolves both trajectories through the full window, whereas first-flip analyses can prune cells or exit early.

![Log-scale comparison of original and optimised sweep times and resolution scaling](results/figures/v6_benchmark.png)

*The compilation bar is reported separately. The resolution series shows the 100², 250² and 500² RK4 sweeps.*

## Numerical validation and limitations

- **First-flip reference:** all 2,601 V5/V6 benchmark cells agreed on outcome. At 0.002 s the 95th-percentile timing difference was 3.94 × 10⁻⁷ s and the maximum was 4.57 × 10⁻⁴ s. Refining selected points against tighter DOP853 confirmed improvement where the default reference itself showed late-time error.
- **Symmetries and conservation:** the 500 × 500 first-flip run preserved outcomes under simultaneous angle reversal. Its maximum reflected timing difference was 2.20 × 10⁻⁷ s. Energy drift was measured separately from trajectory agreement.
- **Lyapunov checks:** the estimator recovered analytic rates of +0.7, −0.4 and 0 s⁻¹. The three pendulum checks sampled 10, 50, 100 and 200 s and varied timestep, perturbation magnitude, interval and initial direction. At 2 s their maximum rate discrepancy versus independent DOP853 was 5.75 × 10⁻⁸ s⁻¹. At the V7 centre the 100 s timestep study gave 0.433–0.585 s⁻¹, so individual long-time rates should be treated as exploratory.
- **Scope of inference:** an unobserved flip may occur after the stated horizon. Visual detail and persistence at selected zoom levels do not establish a fractal dimension. Local timing changes and directional exponential growth are different measurements. See the [experiment notes](docs/experiment-notes.md) and [published arrays](results/data/) for the detailed settings and comparisons.

## Reproduce

Open a terminal in the repository root. The release was tested on Windows with **Python 3.14.5** and the pinned dependencies. For macOS or Linux use `.venv/bin/python` in place of the Windows path. A graphical Matplotlib backend is needed to display the interactive animation. Map commands and validation also run with the noninteractive Agg backend.

```powershell
git clone https://github.com/nan0techn0/double-pendulum-chaos.git
cd double-pendulum-chaos
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1
python double_pendulum.py
```

Run a small release check and the diagnostic suite:

```powershell
python -m tools.smoke_release
python validate_lyapunov.py --output runs/v8_diagnostics
```

Regenerate the principal scientific runs. The published NPZ files can be used directly when only rebuilding the downstream figures.

```powershell
New-Item -ItemType Directory -Force runs | Out-Null
python flip_heatmap.py --grid 9 9 --duration 3 --output runs/first_flip_reference
python flip_heatmap_rk4.py --grid 1000 1000 --duration 100 --step 0.002 --threads 8 --output runs/first_flip_rk4
python -m tools.reproduce_adaptive --source results/data/first_flip_rk4.npz --output runs/v7_adaptive_100s --threads 8
python lyapunov_map.py --match results/data/first_flip_rk4.npz --grid 151 151 --duration 100 --threads 8 --output runs/v8_full_100s
python lyapunov_map.py --match results/data/v7_adaptive_100s_1000x.npz --grid 121 121 --duration 100 --threads 8 --output runs/v8_zoom_100s
python validate_lyapunov.py --paired-map runs/v8_full_100s.npz
python benchmark_rk4.py --threads 8
```

Replace eight threads with a count supported by your machine. The default `python multiscale_flip.py` still runs the original four-scale workflow. To rebuild the README graphics from the archival PDFs and simulated states, install [Poppler](https://poppler.freedesktop.org/), put `pdftoppm` on PATH, then run `python -m tools.export_figures`. Poppler is only required for reproducing the PNG exports. Matplotlib's Pillow writer produces the animation GIF.

## Repository layout

| Location | Contents |
|---|---|
| `double_pendulum.py` | Coupled model, adaptive solver and interactive figures |
| `flip_heatmap.py`, `flip_heatmap_rk4.py` | Reference and accelerated first-flip solvers |
| `multiscale_flip.py`, `lyapunov_map.py` | Multiscale and finite-time growth analyses |
| `benchmark_rk4.py`, `validate_lyapunov.py`, `tools/smoke_release.py` | Quantitative checks and release smoke tests |
| `tools/` | Figure export and published adaptive-zoom reproduction |
| `results/data/`, `results/figures/` | Selected original numerical results, metadata and figures |
| `docs/` | Detailed experiment notes and [file provenance](docs/provenance.md) |

## References

1. Shinbrot, T., Grebogi, C., Wisdom, J., and Yorke, J. A. (1992). *Chaos in a double pendulum*. American Journal of Physics, 60, 491–499. [DOI](https://doi.org/10.1119/1.16860)
2. Hairer, E., Nørsett, S. P., and Wanner, G. (1993). *Solving Ordinary Differential Equations I. Nonstiff Problems*. Springer. [DOI](https://doi.org/10.1007/978-3-540-78862-1)
3. Benettin, G., Galgani, L., Giorgilli, A., and Strelcyn, J.-M. (1980). *Lyapunov characteristic exponents for smooth dynamical systems and for Hamiltonian systems. Part 1: Theory*. Meccanica, 15, 9–20. [DOI](https://doi.org/10.1007/BF02128236)

## About the author

I'm a Mechanical Engineering and Physics undergraduate at the University of Technology Sydney. I'm interested in computational physics, mathematics, engineering and software development. This project used an AI-assisted workflow for implementation, debugging, test design, plotting and documentation. I directed the experiments, ran simulations including the published million-cell sweep, and used the numerical checks to assess the results.
