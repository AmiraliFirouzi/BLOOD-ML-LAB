# Safe Rust Comparison: k-Means, PCA, and MLP

**Date:** 2026-12-30 **Scope:** safe Rust baselines for k-means, PCA, and MLP (the three
workloads with the largest initial Blood/C ratios) **Status:** complete; all 144 registered tests pass natively and on the VM engine.

## 1. Purpose

To separate the cost of memory safety/default bounds checking from Blood's optimizer and
code-generation maturity, k-means, PCA, and MLP — the three workloads with the largest
Blood/C ratios in the initial report (`2.13x`, `1.83x`, `1.39x`) — were reimplemented in
safe Rust. After the Revision 3 runtime-shape alignment (run-time `n`/`dims`/`k`/`hidden`/
`epochs` hidden from the compiler and non-inlined `fit_*` functions in C and Rust), the
current Blood/C ratios are k-means `1.79x`, PCA `3.11x`, and MLP `1.25x` (safe Rust is fastest overall on PCA). Rust is compiled with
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
  0.0.28 (`--release`), clang 23.1.7 (`-O3`), rustc 1.101.0 (`-C opt-level=3`).

## 3. Results

### 3.1 k-Means

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `iterations` | `inertia` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.28 (--release) | 17.14 | 18.89 | 20.42 | 23.38 | 4.50 | 21.56 | 3.87 | [19.75, 23.37] | 1.79x | 36 | 127698.20244749759 |
| C (clang 23.1.7, -O3) | 9.43 | 10.80 | 11.43 | 13.00 | 2.20 | 12.09 | 2.21 | [11.05, 13.12] | 1.00x | 36 | 127698.20244749759 |
| Rust safe (rustc 1.101.0, -C opt-level=3) | 9.99 | 12.62 | 13.24 | 15.51 | 2.89 | 13.88 | 2.48 | [12.72, 15.04] | 1.16x | 36 | 127698.20244749759 |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_k_means.json`). Maximum absolute first-half/second-half median drift is `13.4%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.28 (--release) median `20.42 ms` (IQR `4.50`, 95% t-CI `[19.75, 23.37]`, samples `0.839x–1.571x` its median); C (clang 23.1.7, -O3) median `11.43 ms` (IQR `2.20`, 95% t-CI `[11.05, 13.12]`, samples `0.825x–1.516x` its median); Rust safe (rustc 1.101.0, -C opt-level=3) median `13.24 ms` (IQR `2.89`, 95% t-CI `[12.72, 15.04]`, samples `0.755x–1.482x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`C (clang 23.1.7, -O3)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.28 (--release) `1.77x [1.59, 1.84]`; C (clang 23.1.7, -O3) `1.00x [1.00, 1.00]`; Rust safe (rustc 1.101.0, -C opt-level=3) `1.13x [1.06, 1.24]`.

- **C: `11.43 ms`; Rust: `13.24 ms`; Blood: `20.42 ms`.** Rust is `1.16x` C and `0.65x` Blood on k-means (paired Rust/C ratio `1.13x [1.06, 1.24]`, stored in JSON); all three pass all parity fields within `1e-12` on every one of the 20 runs. Rust's IQR is `2.89 ms` and its 95% t-CI is `[12.72, 15.04] ms`.

### 3.2 PCA

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `iterations` | `eigenvalue_0` | `explained_ratio_0` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.28 (--release) | 6.45 | 6.85 | 7.37 | 9.20 | 2.35 | 8.25 | 2.02 | [7.30, 9.19] | 4.92x | 58 | 3.0057431409468673 | 0.631560531013613 |
| C (clang 23.1.7, -O3) | 2.11 | 2.29 | 2.37 | 2.49 | 0.20 | 2.50 | 0.51 | [2.27, 2.74] | 1.58x | 58 | 3.0057431409468673 | 0.631560531013613 |
| Rust safe (rustc 1.101.0, -C opt-level=3) | 1.26 | 1.38 | 1.50 | 1.56 | 0.18 | 1.65 | 0.52 | [1.41, 1.89] | 1.00x | 58 | 3.0057431409468673 | 0.631560531013613 |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_pca.json`). Maximum absolute first-half/second-half median drift is `14.4%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.28 (--release) median `7.37 ms` (IQR `2.35`, 95% t-CI `[7.30, 9.19]`, samples `0.874x–1.875x` its median); C (clang 23.1.7, -O3) median `2.37 ms` (IQR `0.20`, 95% t-CI `[2.27, 2.74]`, samples `0.892x–1.881x` its median); Rust safe (rustc 1.101.0, -C opt-level=3) median `1.50 ms` (IQR `0.18`, 95% t-CI `[1.41, 1.89]`, samples `0.845x–2.156x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`Rust safe (rustc 1.101.0, -C opt-level=3)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.28 (--release) `5.11x [4.77, 5.38]`; C (clang 23.1.7, -O3) `1.59x [1.51, 1.72]`; Rust safe (rustc 1.101.0, -C opt-level=3) `1.00x [1.00, 1.00]`.

- **Rust: `1.50 ms`; C: `2.37 ms`; Blood: `7.37 ms`.** Rust is fastest overall here; C is `1.58x` Rust and Blood `4.92x` Rust (paired ratios stored in JSON: C `1.59x [1.51, 1.72]`, Blood `5.11x [4.77, 5.38]`). All parity fields agree within `1e-12` on every run. Rust's IQR is `0.18 ms` and its 95% t-CI is `[1.41, 1.89] ms`.

### 3.3 MLP

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `train_loss` | `train_accuracy` | `test_loss` | `test_accuracy` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.28 (--release) | 26.37 | 28.03 | 28.87 | 29.38 | 1.35 | 28.69 | 1.08 | [28.18, 29.19] | 1.25x | 0.06433039058617848 | 1.0 | 0.06805713865979322 | 0.9975 |
| C (clang 23.1.7, -O3) | 21.50 | 22.13 | 23.03 | 23.26 | 1.13 | 23.01 | 1.08 | [22.51, 23.51] | 1.00x | 0.06433039058617845 | 1 | 0.0680571386597932 | 0.9975 |
| Rust safe (rustc 1.101.0, -C opt-level=3) | 25.60 | 27.10 | 27.54 | 27.89 | 0.79 | 27.48 | 0.90 | [27.05, 27.90] | 1.20x | 0.06433039058617845 | 1 | 0.0680571386597932 | 0.9975 |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_mlp.json`). Maximum absolute first-half/second-half median drift is `2.0%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.28 (--release) median `28.87 ms` (IQR `1.35`, 95% t-CI `[28.18, 29.19]`, samples `0.913x–1.049x` its median); C (clang 23.1.7, -O3) median `23.03 ms` (IQR `1.13`, 95% t-CI `[22.51, 23.51]`, samples `0.934x–1.098x` its median); Rust safe (rustc 1.101.0, -C opt-level=3) median `27.54 ms` (IQR `0.79`, 95% t-CI `[27.05, 27.90]`, samples `0.929x–1.048x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`C (clang 23.1.7, -O3)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.28 (--release) `1.25x [1.21, 1.28]`; C (clang 23.1.7, -O3) `1.00x [1.00, 1.00]`; Rust safe (rustc 1.101.0, -C opt-level=3) `1.19x [1.16, 1.23]`.

- **C: `23.03 ms`; Rust: `27.54 ms`; Blood: `28.87 ms`.** Rust is `1.20x` C and `0.95x` Blood on MLP (paired Rust/C ratio `1.19x [1.16, 1.23]`, stored in JSON); all parity fields agree within `1e-12` on every run. Rust's IQR is `0.79 ms` and its 95% t-CI is `[27.05, 27.90] ms`.

![Blood, C, and safe Rust timing](figures/blood/rust_comparison.png)

*Figure 1: median fit time of Blood, C, and safe Rust on the three workloads (logarithmic horizontal axis; `scripts/plot_supplement.py`, from the consolidated `compare_k_means.json`, `compare_pca.json`, and `compare_mlp.json` files).*

## 4. Interpretation

- **Safe Rust leads PCA and sits between C and Blood on k-means and MLP.** On k-means C is fastest (`11.43 ms`), Rust follows (`13.24 ms`), and Blood is `20.42 ms`; on MLP C leads (`23.03 ms`), Rust is `27.54 ms`, and Blood is `28.87 ms`; on PCA Rust is fastest (`1.50 ms`), C is `2.37 ms` and Blood `7.37 ms`. The Rust sources use ordinary slice indexing (with bounds checks) and safe arrays; no `unsafe` or unchecked access was used. LLVM eliminates or hoists most bounds checks in the hot loops, and only a few cold `panic_bounds_check` sites remain; with run-time shapes aligned, safe Rust is fastest on PCA (`1.50 ms` in the 0.0.28 Windows session; `1.01 ms` in the 0.0.28 Linux supplement) and remains competitive on MLP and k-means (see the [system analysis](system-analysis.md)).
- **The ordering cannot be attributed to memory safety alone.** The C and Rust baselines now receive run-time shape parameters (`black_box`/`volatile`) behind non-inlined fit functions, matching Blood's calling convention; C is fastest on k-means and MLP, safe Rust is fastest on PCA, and Blood trails C on all three under 0.0.28 (its k-means/PCA times increased substantially relative to 0.0.26). The [system analysis](system-analysis.md) identifies explicit finite checks in Blood's hot loops, extra validation/constant-column passes in PCA, residual bounds-trap sites, `-ffp-contract=off` with limited vectorization, and the 0.0.28 codegen changes as concrete contributors to the workload-specific ordering.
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
