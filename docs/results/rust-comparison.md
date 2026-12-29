# Safe Rust Comparison: k-Means, PCA, and MLP

**Date:** 2026-12-30 **Scope:** safe Rust baselines for the three workloads with the
largest Blood/C gaps **Status:** complete; all 143 registered tests pass natively and on
the VM engine.

## 1. Purpose

To separate the cost of memory safety/default bounds checking from Blood's optimizer and
code-generation maturity, the three workloads with the largest Blood/C ratios in the
overall benchmark table — k-means (initial `2.13x`, unified 20-run `2.00x`), PCA (`1.83x`,
now `1.82x`), and MLP (`1.39x`, now `1.47x`) — were reimplemented in safe Rust. Rust is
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
- Each implementation ran 20 timed runs after 2 untimed warm-ups in the same unified
  session as the other reports; only the fit is timed. `scripts/compare.py` checks parity
  across Blood, C, and Rust on every run (`1e-12` absolute or relative tolerance).
- Machine/toolchain: Windows 10 (19045) x64, Intel Core i7-1065G7, 15.7 GB RAM; Blood
  0.0.26 (`--release`), clang 23.1.7 (`-O3`), rustc 1.101.0 (`-C opt-level=3`).

## 3. Results

### 3.1 k-Means

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% CI of mean | Slowdown | `iterations` | `inertia` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.26 (--release) | 12.74 | 14.26 | 15.80 | 16.90 | 2.63 | 16.04 | 2.25 | [15.06, 17.03] | 2.37x | 36 | 127698.20244749759 |
| C (clang 23.1.7, -O3) | 5.86 | 6.53 | 7.26 | 7.99 | 1.46 | 7.20 | 0.84 | [6.84, 7.57] | 1.09x | 36 | 127698.20244749759 |
| Rust safe (rustc 1.101.0, -C opt-level=3) | 5.51 | 5.93 | 6.65 | 7.07 | 1.14 | 6.61 | 0.80 | [6.26, 6.96] | 1.00x | 36 | 127698.20244749759 |

- **Safe Rust: `6.65 ms`; C: `7.26 ms`; Blood: `15.80 ms`.** Rust is `0.92x` C and `0.42x` Blood on k-means; the three implementations pass all parity fields within `1e-12` on every one of the 20 runs. Rust's IQR is `1.14 ms` and its 95% CI `[6.26, 6.96] ms`; see the table for all dispersion columns.

### 3.2 PCA

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% CI of mean | Slowdown | `iterations` | `eigenvalue_0` | `explained_ratio_0` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.26 (--release) | 3.43 | 3.65 | 3.78 | 4.75 | 1.10 | 4.15 | 0.65 | [3.87, 4.44] | 2.27x | 58 | 3.0057431409468673 | 0.631560531013613 |
| C (clang 23.1.7, -O3) | 1.49 | 1.54 | 1.66 | 1.86 | 0.32 | 1.70 | 0.18 | [1.62, 1.78] | 1.00x | 58 | 3.0057431409468673 | 0.631560531013613 |
| Rust safe (rustc 1.101.0, -C opt-level=3) | 1.92 | 2.67 | 2.81 | 3.01 | 0.34 | 2.79 | 0.48 | [2.58, 3.00] | 1.69x | 58 | 3.0057431409468673 | 0.631560531013613 |

- **Safe Rust: `2.81 ms`; C: `1.66 ms`; Blood: `3.78 ms`.** Rust is `1.69x` C and `0.74x` Blood on PCA; the three implementations pass all parity fields within `1e-12` on every one of the 20 runs. Rust's IQR is `0.34 ms` and its 95% CI `[2.58, 3.00] ms`; see the table for all dispersion columns.

### 3.3 MLP

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% CI of mean | Slowdown | `train_loss` | `train_accuracy` | `test_loss` | `test_accuracy` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.26 (--release) | 40.25 | 42.45 | 44.48 | 46.11 | 3.66 | 44.41 | 2.93 | [43.13, 45.70] | 1.52x | 0.06433039058617848 | 1.0 | 0.06805713865979322 | 0.9975 |
| C (clang 23.1.7, -O3) | 29.39 | 30.52 | 30.83 | 31.20 | 0.67 | 31.06 | 0.93 | [30.65, 31.47] | 1.06x | 0.06433039058617845 | 1 | 0.0680571386597932 | 0.9975 |
| Rust safe (rustc 1.101.0, -C opt-level=3) | 26.91 | 27.94 | 29.17 | 30.52 | 2.58 | 29.59 | 2.31 | [28.57, 30.60] | 1.00x | 0.06433039058617845 | 1 | 0.0680571386597932 | 0.9975 |

- **Safe Rust: `29.17 ms`; C: `30.83 ms`; Blood: `44.48 ms`.** Rust is `0.95x` C and `0.66x` Blood on MLP; the three implementations pass all parity fields within `1e-12` on every one of the 20 runs. Rust's IQR is `2.58 ms` and its 95% CI `[28.57, 30.60] ms`; see the table for all dispersion columns.

![Blood, C, and safe Rust timing](figures/blood/rust_comparison.png)

*Figure 1: median fit time of Blood, C, and safe Rust on the three workloads (logarithmic horizontal axis; `scripts/plot_supplement.py`, from `compare_*_rust.json`).*

## 4. Interpretation

- **Safe Rust matches C on k-means and MLP and trails C on PCA.** The Rust sources use
  ordinary slice indexing (with bounds checks) and safe arrays; no `unsafe` or unchecked
  access was used. On k-means Rust timed `6.65 ms` vs C `7.26 ms` (`0.92x` C) and Blood
  `15.80 ms`; on MLP Rust `29.17 ms` vs C `30.83 ms` (`0.95x` C) and Blood `44.48 ms`;
  on PCA Rust `2.81 ms` vs C `1.66 ms` (`1.69x` C) and Blood `3.78 ms` (Rust is `1.35x`
  faster than Blood). LLVM eliminates or hoists most bounds checks in the hot loops, but
  a few cold `panic_bounds_check` sites remain and small-`d` PCA loops still pay a
  bounds/abstraction cost in Rust (see the [system analysis](system-analysis.md)).
- **Blood's gaps therefore cannot be attributed to memory safety alone.** Rust is memory
  safe (default borrow checker and bounds checks) yet matches C on k-means and MLP, and
  beats Blood on PCA; the remaining Blood differences must come from Blood's generated
  code and library-level validation choices. The system analysis identifies explicit
  finite/overflow checks in Blood's hot loops (every point-centroid distance in k-means,
  every hidden preactivation/logit in MLP), extra validation/constant-column passes in
  PCA, residual bounds-trap sites, and `-ffp-contract=off` with limited vectorization as
  concrete contributors.
- **Parity holds across all three languages.** Every checked field agrees within the
  `1e-12` gate on every run; k-means centroids/inertia are bit-identical to the C output
  in the observed runs, PCA eigensystem values agree to round-off, and MLP parameters and
  metrics differ only at the last-bit level from Kahan/vector summation order.
- **Caveat on validation contracts.** The C and Rust benchmark programs do not implement
  Blood's public validation contracts (`NotFinite`/`Overflow` error variants on every
  input/element, constant-column detection), so Blood's measured time includes checks the
  baselines omit. Closing that asymmetry (for example with an opt-in unchecked internal
  path) is tracked as `GEN-10` in the backlog.

## 5. Limitations

- Only three workloads and one Rust compiler/version/architecture; results may differ on
  other CPUs, targets, or with `unsafe`-hand-optimized Rust.
- Safe Rust sources are straightforward scalar translations of the C baselines, not
  auto-vectorized or hand-SIMD implementations; they test default safe-code performance,
  not Rust's ceiling.
- No separate "unsafe Rust" variant is benchmarked; the bounds-check conclusion rests on
  safe Rust matching C and on the assembly inspection rather than an unsafe ablation.
- Single Windows machine; 20-run dispersion tables show the measurement spread.

## 6. Reproducibility

```powershell
. .\scripts\env.ps1   # adds the rustup toolchain directory if present
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\compare.py k_means_rust --runs 20 --warmups 2
python scripts\compare.py pca_rust --runs 20 --warmups 2
python scripts\compare.py mlp_rust --runs 20 --warmups 2
python scripts\plot_supplement.py
```

If `rustc` is not installed, `scripts/build-benchmarks.ps1`/`.sh` print a skip message and
continue building the Blood/C benchmarks; install Rust with rustup to reproduce the Rust
tables. Sources:

- [`benchmarks/rust/k_means.rs`](../../benchmarks/rust/k_means.rs)
- [`benchmarks/rust/pca.rs`](../../benchmarks/rust/pca.rs)
- [`benchmarks/rust/mlp.rs`](../../benchmarks/rust/mlp.rs)
