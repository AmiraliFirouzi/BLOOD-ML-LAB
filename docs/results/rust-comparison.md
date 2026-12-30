# Safe Rust Comparison: k-Means, PCA, and MLP

**Date:** 2026-12-30 **Scope:** safe Rust baselines for the three workloads with the
largest Blood/C gaps **Status:** complete; all 144 registered tests pass natively and on
the VM engine.

## 1. Purpose

To separate the cost of memory safety/default bounds checking from Blood's optimizer and
code-generation maturity, the three workloads with the largest Blood/C ratios in the
overall benchmark table — k-means (initial `2.13x`, now `2.20x`), PCA (initial `1.83x`, now `2.26x`), and MLP (initial `1.39x`, now `1.31x`) — were reimplemented in safe Rust. Rust is
compiled with `rustc 1.101.0 (4fe83d837 2026-12-22)`, `-C opt-level=3`, default target
(x86-64 baseline), and default bounds checks; the sources contain no `unsafe` blocks.
The Rust programs print the same fields as the C/Blood baselines and pass the same parity
gate.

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
  only the fit is timed. `scripts/compare.py` records the order/timeline, checks parity
  across Blood, C, and Rust on every run (`1e-12` absolute or relative tolerance), reports
  Student-t 95% CIs and paired bootstrap ratios vs the fastest median, and flags
  first-half/second-half drift. Optional Rust rows are skipped only if the binary is
  missing.
- Machine/toolchain: Windows 10 (19045) x64, Intel Core i7-1065G7, 15.7 GB RAM; Blood
  0.0.26 (`--release`), clang 23.1.7 (`-O3`), rustc 1.101.0 (`-C opt-level=3`).

## 3. Results

### 3.1 k-Means

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `iterations` | `inertia` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.26 (--release) | 7.06 | 7.46 | 8.04 | 8.59 | 1.14 | 8.37 | 1.45 | [7.70, 9.05] | 2.44x | 36 | 127698.20244749759 |
| C (clang 23.1.7, -O3) | 3.25 | 3.48 | 3.65 | 4.32 | 0.84 | 3.92 | 0.64 | [3.62, 4.22] | 1.11x | 36 | 127698.20244749759 |
| Rust safe (rustc 1.101.0, -C opt-level=3) | 3.15 | 3.25 | 3.29 | 3.46 | 0.21 | 3.54 | 0.55 | [3.28, 3.80] | 1.00x | 36 | 127698.20244749759 |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_k_means.json`). Maximum absolute first-half/second-half median drift is `9.2%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.26 (--release) median `8.04 ms` (IQR `1.14`, 95% t-CI `[7.70, 9.05]`, samples `0.879x–1.630x` its median); C (clang 23.1.7, -O3) median `3.65 ms` (IQR `0.84`, 95% t-CI `[3.62, 4.22]`, samples `0.891x–1.552x` its median); Rust safe (rustc 1.101.0, -C opt-level=3) median `3.29 ms` (IQR `0.21`, 95% t-CI `[3.28, 3.80]`, samples `0.958x–1.511x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`Rust safe (rustc 1.101.0, -C opt-level=3)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.26 (--release) `2.39x [2.23, 2.53]`; C (clang 23.1.7, -O3) `1.09x [1.04, 1.23]`; Rust safe (rustc 1.101.0, -C opt-level=3) `1.00x [1.00, 1.00]`.

- **Safe Rust: `3.29 ms`; C: `3.65 ms`; Blood: `8.04 ms`.** Rust is `0.90x` C and `0.41x` Blood on k-means (paired C/Rust ratio `1.09x [1.04, 1.23]`, stored in JSON); the three implementations pass all parity fields within `1e-12` on every one of the 20 runs. Rust's IQR is `0.21 ms` and its 95% t-CI is `[3.28, 3.80] ms`; see the table for all dispersion columns.

### 3.2 PCA

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `iterations` | `eigenvalue_0` | `explained_ratio_0` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.26 (--release) | 2.23 | 2.45 | 2.76 | 3.26 | 0.81 | 2.97 | 0.64 | [2.67, 3.27] | 2.26x | 58 | 3.0057431409468673 | 0.631560531013613 |
| C (clang 23.1.7, -O3) | 1.06 | 1.16 | 1.23 | 1.36 | 0.20 | 1.32 | 0.27 | [1.19, 1.45] | 1.00x | 58 | 3.0057431409468673 | 0.631560531013613 |
| Rust safe (rustc 1.101.0, -C opt-level=3) | 1.28 | 1.42 | 1.51 | 1.66 | 0.25 | 1.63 | 0.44 | [1.42, 1.83] | 1.23x | 58 | 3.0057431409468673 | 0.631560531013613 |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_pca.json`). Maximum absolute first-half/second-half median drift is `11.2%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.26 (--release) median `2.76 ms` (IQR `0.81`, 95% t-CI `[2.67, 3.27]`, samples `0.808x–1.479x` its median); C (clang 23.1.7, -O3) median `1.23 ms` (IQR `0.20`, 95% t-CI `[1.19, 1.45]`, samples `0.863x–1.876x` its median); Rust safe (rustc 1.101.0, -C opt-level=3) median `1.51 ms` (IQR `0.25`, 95% t-CI `[1.42, 1.83]`, samples `0.846x–2.144x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`C (clang 23.1.7, -O3)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.26 (--release) `2.26x [2.17, 2.45]`; C (clang 23.1.7, -O3) `1.00x [1.00, 1.00]`; Rust safe (rustc 1.101.0, -C opt-level=3) `1.23x [1.18, 1.28]`.

- **Safe Rust: `1.51 ms`; C: `1.23 ms`; Blood: `2.76 ms`.** Rust is `1.23x` C and `0.55x` Blood on PCA (paired Rust/C ratio `1.23x [1.18, 1.28]`, stored in JSON); the three implementations pass all parity fields within `1e-12` on every one of the 20 runs. Rust's IQR is `0.25 ms` and its 95% t-CI is `[1.42, 1.83] ms`; see the table for all dispersion columns.

### 3.3 MLP

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `train_loss` | `train_accuracy` | `test_loss` | `test_accuracy` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.26 (--release) | 28.92 | 29.92 | 30.11 | 31.44 | 1.52 | 30.90 | 1.76 | [30.07, 31.72] | 1.31x | 0.06433039058617848 | 1.0 | 0.06805713865979322 | 0.9975 |
| C (clang 23.1.7, -O3) | 21.74 | 22.52 | 23.00 | 24.06 | 1.54 | 23.65 | 1.68 | [22.87, 24.44] | 1.00x | 0.06433039058617845 | 1 | 0.0680571386597932 | 0.9975 |
| Rust safe (rustc 1.101.0, -C opt-level=3) | 22.71 | 23.33 | 23.80 | 24.39 | 1.07 | 24.28 | 1.53 | [23.56, 25.00] | 1.03x | 0.06433039058617845 | 1 | 0.0680571386597932 | 0.9975 |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_mlp.json`). Maximum absolute first-half/second-half median drift is `3.9%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.26 (--release) median `30.11 ms` (IQR `1.52`, 95% t-CI `[30.07, 31.72]`, samples `0.960x–1.160x` its median); C (clang 23.1.7, -O3) median `23.00 ms` (IQR `1.54`, 95% t-CI `[22.87, 24.44]`, samples `0.945x–1.196x` its median); Rust safe (rustc 1.101.0, -C opt-level=3) median `23.80 ms` (IQR `1.07`, 95% t-CI `[23.56, 25.00]`, samples `0.954x–1.169x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`C (clang 23.1.7, -O3)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.26 (--release) `1.31x [1.30, 1.33]`; C (clang 23.1.7, -O3) `1.00x [1.00, 1.00]`; Rust safe (rustc 1.101.0, -C opt-level=3) `1.03x [1.02, 1.05]`.

- **Safe Rust: `23.80 ms`; C: `23.00 ms`; Blood: `30.11 ms`.** Rust is `1.03x` C and `0.79x` Blood on MLP (paired Rust/C ratio `1.03x [1.02, 1.05]`, stored in JSON); the three implementations pass all parity fields within `1e-12` on every one of the 20 runs. Rust's IQR is `1.07 ms` and its 95% t-CI is `[23.56, 25.00] ms`; see the table for all dispersion columns.

![Blood, C, and safe Rust timing](figures/blood/rust_comparison.png)

*Figure 1: median fit time of Blood, C, and safe Rust on the three workloads (logarithmic horizontal axis; `scripts/plot_supplement.py`, from the consolidated `compare_k_means.json`, `compare_pca.json`, and `compare_mlp.json` files).*

## 4. Interpretation

- **Safe Rust is competitive with C on all three and faster than Blood on all three.** On k-means Rust timed `3.29 ms` vs C `3.65 ms` (`0.90x` C) and Blood `8.04 ms`; on MLP Rust `23.80 ms` vs C `23.00 ms` (`1.03x` C) and Blood `30.11 ms`; on PCA Rust `1.51 ms` vs C `1.23 ms` (`1.23x` C) and Blood `2.76 ms`. The Rust sources use ordinary slice indexing (with bounds checks) and safe arrays; no `unsafe` or unchecked access was used. LLVM eliminates or hoists most bounds checks in the hot loops, but a few cold `panic_bounds_check` sites remain and small-`d` PCA loops still pay a bounds/abstraction cost in Rust (see the [system analysis](system-analysis.md)).
- **Blood's gaps therefore cannot be attributed to memory safety alone.** Rust is memory safe (default borrow checker and bounds checks) yet is competitive with C on all three workloads and beats Blood on all three; the remaining Blood differences must come from Blood's generated code and library-level validation choices. The system analysis identifies explicit finite/overflow checks in Blood's hot loops (every point-centroid distance in k-means, every hidden preactivation/logit in MLP), extra validation/constant-column passes in PCA, residual bounds-trap sites, and `-ffp-contract=off` with limited vectorization as concrete contributors.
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
- No separate "unsafe Rust" variant is benchmarked; the bounds-check conclusion rests on
  safe Rust matching C and on the assembly inspection rather than an unsafe ablation.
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
