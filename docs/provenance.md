# Published data and figure provenance

The files under [results/data](../results/data/) are original numerical outputs. The archival NPZ files preserve the sampled axes and model settings. Arrays use lower-arm angle as the row index and upper-arm angle as the column index. First-flip codes are 0 for energetically forbidden, 1 for unobserved within the window, and 2 for detected. Undetected times are stored as NaN. Lyapunov status codes are 0 for valid, 1 for non-finite, and 2 for collapsed.

| Data or figure family | Origin |
|---|---|
| `first_flip_rk4` | User-run 1,000 × 1,000 sweep over [−π, π]², 100 s, 0.002 s and eight threads |
| `v6_benchmark` and `first_flip_rk4_{100,250,500}` | Matched 51 × 51 benchmark and 10 s scaling series |
| `v7_adaptive_100s` | Full-domain overview from the user-run sweep and fresh 201 × 201 zoom panels |
| `v7_multiscale` and `v7_deep_zoom*` | Original 10 s and 100 s zoom and convergence experiments |
| `v8_full_100s` and `v8_zoom_100s` | Finite-time growth rates on exact subsets of the respective first-flip sources |
| `v8_diagnostics` and `v8_map_statistics` | Controlled test cases, running rates and matched-map summaries |
| Baseline GIF and three PNG panels | Exported directly from the V1–V4 Python solver |
| Other README PNGs | Rendered from the archived PDFs using Poppler at 1,800 pixels on the longer edge |

NPZ and JSON file names in the experiment notes are historical. The corresponding published files now live in [results/data](../results/data/). Recorded durations are simulation horizons. Recorded wall times come from individual runs and vary between repeats.

The clean repository includes the maintained solvers and release checks. Earlier local trial files and exploratory exports were archived locally, including superseded standalone PDFs and small smoke-run outputs. The archive and unrelated local work are excluded by Git.
