# 2026-12-30: Revision 3 Evaluation Remediation Notes

Notes from addressing the third independent evaluation (runtime-shape fairness,
compiler-cache transparency, ISA/validation controls, repeated scaling runs, and a Linux
session). Numbers below are from the Windows reference machine unless stated otherwise.

## Runtime-shape alignment in C and Rust baselines

- `benchmarks/rust/{k_means,pca,mlp}.rs` now have `#[inline(never)]` fit functions with
  runtime shape parameters (`n`, `dims`, `k`, `components`, `hidden`, `epochs`, `lr`,
  `seed`, `tol`) hidden from constant propagation using `std::hint::black_box` in `main`.
- `benchmarks/c/{k_means,pca,mlp}.c` mark `fit_kmeans`, `fit_pca`, and `fit` with
  `__attribute__((noinline))` and load dimensions/hyperparameters through `volatile`
  locals in `main`; their storage uses maximum-capacity arrays with runtime loop bounds.
- Re-ran 20-repetition randomized/interleaved comparisons for k-means, PCA, MLP, and
  `pca_large`. The ordering changed substantially:
  - k-means: Blood `7.83 ms`, C `9.04 ms`, Rust `10.13 ms` (Blood fastest);
  - PCA core: Rust `1.43 ms`, C `2.22 ms`, Blood `2.43 ms`; PCA large: Blood `137.11 ms`,
    C `114.69 ms`, NumPy `253.07 ms`;
  - MLP: C `22.36 ms`, Rust `27.54 ms`, Blood `28.32 ms`.
  Reports 5/8/9, peak-track, Rust comparison, README, and system analysis were updated
  accordingly.

## Compile-time cache disclosure (`scripts/system_metrics.py`)

- Empirical check: after one warm-up, repeated `blood build` calls reuse the external
  Blood build cache (`%LOCALAPPDATA%\blood\cache`): ~0.45-0.46 s per warm build. With a
  fresh external `BLOOD_CACHE_DIR` per sample, a clean-cache Blood build takes
  `14.2-14.7 s` on the three workloads.
- `scripts/system_metrics.py` now records both `median_ms` (warm/incremental) and
  `cold_median_ms` (fresh temporary `BLOOD_CACHE_DIR` sample; C/Rust have no persistent
  cache so both columns are the same fresh compiler-process time). The report table shows
  both columns, the figure shows warm-cache compile time, and the prose states the cache
  distinction explicitly.

## Dynamic labels and script polish

- `scripts/compare.py` reads `clang --version` for the C label (including the peak C
  label), `rustc --version` for Rust, and the running Python version via `sys.version`
  for the Python label; `scripts/check_reports.py` canonicalizes compiler/interpreter
  versions when matching smoke/report rows.
- `scripts/real_data_study.py` uses `enumerate(METRICS)` for the bootstrap seed
  (`1000 + dims + metric_index`), removed the unused byte-hash helper, and reran the
  10-seed study; the real-data report CIs were refreshed.
- `README.md` Engineering notes now links this Revision 2/3 note history.

## ISA-flag control (`scripts/isa_flags_study.py`)

Aligned flags: `clang -O3 -march=x86-64-v3 -ffp-contract=off` and
`rustc -C opt-level=3 -C target-cpu=x86-64-v3`, 20 randomized/interleaved repetitions
after two warm-ups (Windows reference):

| Workload | Blood (v3) | C default | C aligned | Rust default | Rust aligned |
| --- | ---: | ---: | ---: | ---: | ---: |
| k-means (ms) | 8.13 | 9.66 | 10.36 | 10.49 | 11.39 |
| PCA (ms) | 2.54 | 2.22 | 2.34 | 1.50 | 1.46 |
| MLP (ms) | 32.00 | 24.51 | 22.21 | 30.09 | 29.69 |

For scaling PCA `d=256` (5-run medians): Blood `225.32 ms`, default C `280.85 ms`,
aligned C `221.61 ms` — aligning the ISA reverses Blood's default-flag win on that point.
(The ISA study was rerun after the scaling k-means timer fix and refreshed 5-run scaling
medians; the fixed-size k-means/PCA/MLP control medians also moved within run-to-run noise.)
The results are tabulated in `docs/results/system-analysis.md` §5.1 and noted in
`scaling.md`.

## k-means validation-cost ablation (`scripts/ablation_kmeans.py`)

`benchmarks/c/k_means.c` has an optional `-DKMEANS_FINITE_CHECK` build that inserts the
same `if (!isfinite(d))` check as Blood's `row_squared_distance` into C's `row_d2`.
Session medians (20 randomized/interleaved repetitions): Blood `8.31 ms`, C default
`9.45 ms`, C + check `17.09 ms`. The check adds `7.64 ms` (`80.9%` of C default), yet
Blood with its checked API remains faster; the ordering is not explained by validation
cost alone. Table in `system-analysis.md` §5.2.

## Repeated scaling runs

`scripts/scaling_study.py` now defaults to `--repeats 5` (every scenario/language,
including all sub-50 ms points), stores raw `fit_samples_ns` and median `fit_ns` in
`results/tmp/scaling.json`, checks parity across repetitions, and updates the report
table from medians. `docs/results/scaling.md` documents the 5-run medians and refreshed
numbers.

## Linux full-session supplement

Added `.github/workflows/linux-benchmarks.yml` (manual `workflow_dispatch`), which builds
all benchmarks on Ubuntu and runs the full 20-repetition session for nine fixed
benchmarks plus two large-input comparisons, uploading JSONs and an environment report.
Run `52769128481` on Ubuntu 26.04.1 LTS / Intel Xeon 6973P-C succeeded and is summarized
with hardware specs in `docs/results/linux-benchmarks.md` and
`docs/results/figures/blood/linux_summary.png` (new `scripts/plot_linux.py`). Linux used
clang 21.1.8, rustc 1.100.1, Python 3.11.18, NumPy 2.4.6; Naive Bayes triggered the 20%
drift warning (`31.6%`, C row), which is reported explicitly.

## CI and verification

- Linux CI now runs `scaling_study.py --repeats 1` (smoke), `ablation_kmeans.py`, and
  `isa_flags_study.py`; macOS runs ablation and one-repeat scaling; Windows remains
  checks/tests/lint/build.
- Local verification: 144/144 native (cache bypassed) and VM tests, `blood check`,
  `blood lint` 0, `scripts/test_harness.py`, `scripts/test_pca_edges.py`,
  `scripts/check_docs.py`, `scripts/check_reports.py`, `scripts/build-benchmarks.ps1`,
  `scripts/real_data_study.py --seeds 10`, `scripts/scaling_study.py --repeats 5`,
  `scripts/system_metrics.py --runs 3`, `scripts/ablation_kmeans.py`,
  `scripts/isa_flags_study.py`, `scripts/plot_supplement.py`, `scripts/plot_linux.py`,
  `scripts/prepare_chart_data.py`, and `blood run charts.main` pass.

## Post-evaluation clarifications

- `docs/results/scaling.md` now states that `benchmarks/c/scaling.c` keeps `d=2` and `k=6`
  as compile-time constants, unlike the runtime-shape-aligned `benchmarks/c/k_means.c`
  (`9.04 ms` main C vs `3.258 ms` shape-specialized scaling C at `n=12,000` after moving
  C's data allocation/generation/free outside `fit_ns`; refreshed 5-run Blood `7.202 ms`);
  the discussion no longer attributes the scaling Blood/C gap only to validation/bounds
  overhead and cites the system-analysis ablation (C check `9.45 -> 17.09 ms`, Blood
  `8.31 ms`).
- Removed the stale "small-`d` PCA loops still pay a bounds/abstraction cost in Rust"
  sentence from `rust-comparison.md` and `system-analysis.md`; safe Rust is fastest on PCA
  on Windows (`1.43 ms`) and Linux (`0.97 ms`).
- Added the Linux large-input naive Bayes comparison (`114.49 ms` Blood vs `48.90 ms` C,
  `2.34x`) against Windows (`63.76 ms` vs `61.66 ms`, `1.03x`) to `linux-benchmarks.md`.
- Labelled the Blood bars `(warm cache)` in `system_metrics.png` via
  `scripts/plot_supplement.py` so the chart cannot be mistaken for cold-cache Blood
  compilation; raised the RSS panel ceiling to `100 MB` so the legend clears the PCA bars,
  and tightened the label font. `docs/results/k-means.md` now says the README chart
  summarizes all nine benchmarks.
