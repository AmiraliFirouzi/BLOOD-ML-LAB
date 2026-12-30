# Safe Rust Comparison: k-Means, PCA, and MLP

**Date:** 2026-12-30 **Scope:** safe Rust baselines for k-means, PCA, and MLP (the three
workloads with the largest initial Blood/C ratios) **Status:** complete; all 144 registered tests pass natively and on the VM engine.

## 1. Purpose

To separate the cost of memory safety/default bounds checking from Blood's optimizer and
code-generation maturity, k-means, PCA, and MLP — the three workloads with the largest
Blood/C ratios in the initial report (`2.13x`, `1.83x`, `1.39x`) — were reimplemented in
safe Rust. After the Revision 3 runtime-shape alignment (run-time `n`/`dims`/`k`/`hidden`/
`epochs` hidden from the compiler and non-inlined `fit_*` functions in C and Rust), the
current Blood/C ratios are k-means `0.87x` (Blood faster), PCA `1.09x` on the core rows
(safe Rust is fastest overall), and MLP `1.27x`. Rust is compiled with
`rustc 1.101.0 (4fe83d837 2026-12-22)`, `-C opt-level=3`, default target (x86-64 baseline),
and default bounds checks; the sources contain no `unsafe` blocks. The Rust programs print
the same fields as the C/Blood baselines and pass the same parity gate.

## 2. Protocol

- Data, algorithms, summation order, deterministic tie rules, and hyperparameters are
  identical to the main reports:
  - k-means: 12,000 2D points, `k = 6`, `max_iter = 50`, seed 7, SplitMix64 k-means++,
    36 Lloyd iterations; 14 parity fields.
  - PCA: 100,000 x 4 Hadamard-mixed points, `components = 2`, `max_iter = 500`,
    `tol = 1e-12`; 28 parity fields (iterations, moments, covariance, eigenvalues/vectors,
    ratios).
  - MLP: 1,000 train / 400 holdout, `hidden = 4`, 300 epochs, learning rate 2, seed 7,
    softplus loss with Kahan gradient sums; 22 parity fields.
- Each benchmark runs Blood, C, and safe Rust together in one invocation with 20 timed
  repetitions after 2 untimed warm-ups and a randomized/interleaved order per repetition;
  only the fit is timed. C and Rust `fit_*` functions are non-inlined and receive their
  shape parameters (`n`, `dims`, `k`, `hidden`, `epochs`) as run-time values hidden from
  constant propagation (`volatile`/`std::hint::black_box`), matching Blood's run-time API.
  `scripts/compare.py` records the order/timeline, checks parity across Blood, C, and Rust
  on every run (`1e-12` absolute or relative tolerance), reports Student-t 95% CIs and
  paired bootstrap ratios vs the fastest median, and flags first-half/second-half drift.
  Optional Rust rows are skipped only if the binary is missing.
- Machine/toolchain: Windows 10 (19045) x64, Intel Core i7-1065G7, 15.7 GB RAM; Blood
  0.0.26 (`--release`), clang 23.1.7 (`-O3`), rustc 1.101.0 (`-C opt-level=3`).

## 3. Results

### 3.1 k-Means

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `iterations` | `inertia` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.26 (--release) | 6.91 | 7.36 | 7.83 | 8.04 | 0.67 | 7.73 | 0.48 | [7.51, 7.95] | 1.00x | 36 | 127698.20244749759 |
| C (clang 23.1.7, -O3) | 7.91 | 8.83 | 9.04 | 9.49 | 0.67 | 9.15 | 0.63 | [8.86, 9.45] | 1.15x | 36 | 127698.20244749759 |
| Rust safe (rustc 1.101.0, -C opt-level=3) | 9.05 | 9.39 | 10.13 | 10.70 | 1.31 | 10.19 | 0.88 | [9.78, 10.60] | 1.29x | 36 | 127698.20244749759 |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_k_means.json`). Maximum absolute first-half/second-half median drift is `5.6%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.26 (--release) median `7.83 ms` (IQR `0.67`, 95% t-CI `[7.51, 7.95]`, samples `0.883x–1.117x` its median); C (clang 23.1.7, -O3) median `9.04 ms` (IQR `0.67`, 95% t-CI `[8.86, 9.45]`, samples `0.875x–1.183x` its median); Rust safe (rustc 1.101.0, -C opt-level=3) median `10.13 ms` (IQR `1.31`, 95% t-CI `[9.78, 10.60]`, samples `0.894x–1.260x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`Blood 0.0.26 (--release)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.26 (--release) `1.00x [1.00, 1.00]`; C (clang 23.1.7, -O3) `1.17x [1.13, 1.23]`; Rust safe (rustc 1.101.0, -C opt-level=3) `1.33x [1.26, 1.36]`.

- **Blood: `7.83 ms`; C: `9.04 ms`; Rust: `10.13 ms`.** Rust is `1.12x` C and `1.29x` Blood on k-means (paired Rust/Blood ratio `1.33x [1.26, 1.36]`, stored in JSON); all three pass all parity fields within `1e-12` on every one of the 20 runs. Rust's IQR is `1.31 ms` and its 95% t-CI is `[9.78, 10.60] ms`.

### 3.2 PCA

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `iterations` | `eigenvalue_0` | `explained_ratio_0` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.26 (--release) | 2.14 | 2.25 | 2.43 | 2.52 | 0.26 | 2.42 | 0.20 | [2.33, 2.52] | 1.70x | 58 | 3.0057431409468673 | 0.631560531013613 |
| C (clang 23.1.7, -O3) | 1.95 | 2.14 | 2.22 | 2.54 | 0.39 | 2.42 | 0.49 | [2.20, 2.65] | 1.55x | 58 | 3.0057431409468673 | 0.631560531013613 |
| Rust safe (rustc 1.101.0, -C opt-level=3) | 1.33 | 1.37 | 1.43 | 1.50 | 0.13 | 1.46 | 0.13 | [1.41, 1.52] | 1.00x | 58 | 3.0057431409468673 | 0.631560531013613 |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_pca.json`). Maximum absolute first-half/second-half median drift is `16.0%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.26 (--release) median `2.43 ms` (IQR `0.26`, 95% t-CI `[2.33, 2.52]`, samples `0.880x–1.148x` its median); C (clang 23.1.7, -O3) median `2.22 ms` (IQR `0.39`, 95% t-CI `[2.20, 2.65]`, samples `0.878x–1.743x` its median); Rust safe (rustc 1.101.0, -C opt-level=3) median `1.43 ms` (IQR `0.13`, 95% t-CI `[1.41, 1.52]`, samples `0.932x–1.220x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`Rust safe (rustc 1.101.0, -C opt-level=3)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.26 (--release) `1.72x [1.56, 1.80]`; C (clang 23.1.7, -O3) `1.55x [1.48, 1.73]`; Rust safe (rustc 1.101.0, -C opt-level=3) `1.00x [1.00, 1.00]`.

- **Rust: `1.43 ms`; C: `2.22 ms`; Blood: `2.43 ms`.** Rust is fastest overall here; C is `1.55x` Rust and Blood `1.70x` Rust (paired ratios stored in JSON: C `1.55x [1.48, 1.73]`, Blood `1.72x [1.56, 1.80]`). All parity fields agree within `1e-12` on every run. Rust's IQR is `0.13 ms` and its 95% t-CI is `[1.41, 1.52] ms`.

### 3.3 MLP

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `train_loss` | `train_accuracy` | `test_loss` | `test_accuracy` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.26 (--release) | 25.78 | 27.50 | 28.32 | 29.31 | 1.81 | 28.25 | 1.06 | [27.75, 28.75] | 1.27x | 0.06433039058617848 | 1.0 | 0.06805713865979322 | 0.9975 |
| C (clang 23.1.7, -O3) | 20.77 | 21.80 | 22.36 | 22.85 | 1.05 | 22.41 | 0.86 | [22.00, 22.81] | 1.00x | 0.06433039058617845 | 1 | 0.0680571386597932 | 0.9975 |
| Rust safe (rustc 1.101.0, -C opt-level=3) | 25.95 | 27.16 | 27.54 | 27.92 | 0.76 | 27.42 | 0.73 | [27.08, 27.76] | 1.23x | 0.06433039058617845 | 1 | 0.0680571386597932 | 0.9975 |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_mlp.json`). Maximum absolute first-half/second-half median drift is `4.8%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.26 (--release) median `28.32 ms` (IQR `1.81`, 95% t-CI `[27.75, 28.75]`, samples `0.910x–1.044x` its median); C (clang 23.1.7, -O3) median `22.36 ms` (IQR `1.05`, 95% t-CI `[22.00, 22.81]`, samples `0.929x–1.090x` its median); Rust safe (rustc 1.101.0, -C opt-level=3) median `27.54 ms` (IQR `0.76`, 95% t-CI `[27.08, 27.76]`, samples `0.942x–1.031x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`C (clang 23.1.7, -O3)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.26 (--release) `1.25x [1.23, 1.29]`; C (clang 23.1.7, -O3) `1.00x [1.00, 1.00]`; Rust safe (rustc 1.101.0, -C opt-level=3) `1.23x [1.20, 1.25]`.

- **C: `22.36 ms`; Rust: `27.54 ms`; Blood: `28.32 ms`.** Rust is `1.23x` C and `0.97x` Blood on MLP (paired Rust/C ratio `1.23x [1.20, 1.25]`, stored in JSON); all parity fields agree within `1e-12` on every run. Rust's IQR is `0.76 ms` and its 95% t-CI is `[27.08, 27.76] ms`.

![Blood, C, and safe Rust timing](figures/blood/rust_comparison.png)

*Figure 1: median fit time of Blood, C, and safe Rust on the three workloads (logarithmic horizontal axis; `scripts/plot_supplement.py`, from the consolidated `compare_k_means.json`, `compare_pca.json`, and `compare_mlp.json` files).*

## 4. Interpretation

- **Safe Rust leads PCA, sits between C and Blood on MLP, and trails both on k-means.** On k-means Blood is fastest (`7.83 ms`), C follows (`9.04 ms`), and Rust is `10.13 ms`; on MLP C leads (`22.36 ms`), Rust is `27.54 ms`, and Blood is `28.32 ms`; on PCA Rust is fastest (`1.43 ms`), C is `2.22 ms` and Blood `2.43 ms`. The Rust sources use ordinary slice indexing (with bounds checks) and safe arrays; no `unsafe` or unchecked access was used. LLVM eliminates or hoists most bounds checks in the hot loops, and only a few cold `panic_bounds_check` sites remain; with run-time shapes aligned, safe Rust is fastest on PCA (`1.43 ms` on Windows and `0.97 ms` on Linux) and remains competitive on MLP and k-means (see the [system analysis](system-analysis.md)).
- **The ordering cannot be attributed to memory safety alone.** The C and Rust baselines now receive run-time shape parameters (`black_box`/`volatile`) behind non-inlined fit functions, matching Blood's calling convention; Blood is fastest on k-means despite its explicit finite/overflow checks, C leads MLP, and safe Rust leads PCA. The [system analysis](system-analysis.md) identifies explicit finite checks in Blood's hot loops, extra validation/constant-column passes in PCA, residual bounds-trap sites, `-ffp-contract=off` with limited vectorization, and C's extra finiteness-check ablation as concrete contributors to the remaining workload-specific ordering.
- **Parity holds across all three languages.** Every checked field agrees within the
  `1e-12` gate on every run; k-means centroids/inertia are bit-identical to the C output
  in the observed runs, PCA eigensystem values agree to round-off, and MLP parameters and
  metrics differ only at the last-bit level from Kahan/vector summation order.
- **Caveat on validation contracts.** The C and Rust benchmark programs mirror Blood's
  constant-column detection and residual/eigenvalue rank rules (checked by
  `scripts/test_pca_edges.py` and the `--edge-check` modes), but they do not implement
  Blood's full `NotFinite`/`Overflow` validation and checked error variants on every
  input/element, so Blood's measured time still includes checks the baselines omit.
  Closing that asymmetry (for example with an opt-in unchecked internal path) is tracked
  as `GEN-10` in the backlog.

## 5. Limitations

- Only three workloads and one Rust compiler/version/architecture; results may differ on
  other CPUs, targets, or with `unsafe`-hand-optimized Rust.
- Safe Rust sources are straightforward scalar translations of the C baselines, not
  auto-vectorized or hand-SIMD implementations; they test default safe-code performance,
  not Rust's ceiling.
- No separate "unsafe Rust" variant is benchmarked; the bounds-check discussion rests on
  safe Rust being competitive with C on all three workloads and on the assembly inspection
  rather than an unsafe ablation.
- Single Windows machine; 20-run randomized/interleaved dispersion tables, Student-t CIs, paired bootstrap intervals, and drift diagnostics show the measurement spread.

## 6. Reproducibility

```powershell
. .\scripts\env.ps1   # adds the rustup toolchain directory if present
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\compare.py k_means --runs 20 --warmups 2
python scripts\compare.py pca --runs 20 --warmups 2
python scripts\compare.py mlp --runs 20 --warmups 2
python scripts\plot_supplement.py
```

If `rustc` is not installed, `scripts/build-benchmarks.ps1`/`.sh` print a skip message and
continue building the Blood/C benchmarks; install Rust with rustup to reproduce the Rust
tables. Sources:

- [`benchmarks/rust/k_means.rs`](../../benchmarks/rust/k_means.rs)
- [`benchmarks/rust/pca.rs`](../../benchmarks/rust/pca.rs)
- [`benchmarks/rust/mlp.rs`](../../benchmarks/rust/mlp.rs)
