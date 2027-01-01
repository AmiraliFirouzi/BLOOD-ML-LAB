# Safe Rust Comparison: k-Means, PCA, and MLP

**Date:** 2027-01-01 **Scope:** safe Rust baselines for k-means, PCA, and MLP (the three
workloads with the largest initial Blood/C ratios) **Status:** complete; all 144 registered tests pass natively and on the VM engine.

## 1. Purpose

To separate the cost of memory safety/default bounds checking from Blood's optimizer and
code-generation maturity, k-means, PCA, and MLP — the three workloads with the largest
Blood/C ratios in the initial report (`2.13x`, `1.83x`, `1.39x`) — were reimplemented in
safe Rust. After the Revision 3 runtime-shape alignment (run-time `n`/`dims`/`k`/`hidden`/
`epochs` hidden from the compiler and non-inlined `fit_*` functions in C and Rust), the
current Blood/C ratios are k-means `0.81x` (Blood ahead), PCA `1.13x`, and MLP `1.32x` (safe Rust is fastest overall on PCA). Rust is compiled with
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
  0.0.30 (`--release`), clang 23.1.7 (`-O3`), rustc 1.101.0 (`-C opt-level=3`).

## 3. Results

### 3.1 k-Means

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `iterations` | `inertia` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.30 (--release) | 6.84 | 7.51 | 8.15 | 9.00 | 1.49 | 8.88 | 2.28 | [7.81, 9.95] | 1.00x | 36 | 127698.20244749759 |
| C (clang 23.1.7, -O3) | 8.70 | 9.39 | 10.03 | 10.43 | 1.04 | 10.20 | 1.17 | [9.65, 10.74] | 1.23x | 36 | 127698.20244749759 |
| Rust safe (rustc 1.101.0, -C opt-level=3) | 9.62 | 10.85 | 11.24 | 12.05 | 1.21 | 11.70 | 1.41 | [11.04, 12.36] | 1.38x | 36 | 127698.20244749759 |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_k_means.json`). Maximum absolute first-half/second-half median drift is `8.5%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.30 (--release) median `8.15 ms` (IQR `1.49`, 95% t-CI `[7.81, 9.95]`, samples `0.840x–1.926x` its median); C (clang 23.1.7, -O3) median `10.03 ms` (IQR `1.04`, 95% t-CI `[9.65, 10.74]`, samples `0.867x–1.384x` its median); Rust safe (rustc 1.101.0, -C opt-level=3) median `11.24 ms` (IQR `1.21`, 95% t-CI `[11.04, 12.36]`, samples `0.856x–1.316x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`Blood 0.0.30 (--release)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.30 (--release) `1.00x [1.00, 1.00]`; C (clang 23.1.7, -O3) `1.23x [1.10, 1.34]`; Rust safe (rustc 1.101.0, -C opt-level=3) `1.40x [1.25, 1.55]`.

- **Blood: `8.15 ms`; C: `10.03 ms`; Rust: `11.24 ms`.** Rust is `1.12x` C and `1.38x` Blood on k-means (paired ratios vs fastest Blood stored in JSON: C `1.23x [1.10, 1.34]`, Rust `1.40x [1.25, 1.55]`); all three pass all parity fields within `1e-12` on every one of the 20 runs. Rust's IQR is `1.21 ms` and its 95% t-CI is `[11.04, 12.36] ms`.

### 3.2 PCA

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `iterations` | `eigenvalue_0` | `explained_ratio_0` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.30 (--release) | 2.21 | 2.29 | 2.47 | 2.76 | 0.47 | 2.58 | 0.33 | [2.42, 2.74] | 1.75x | 58 | 3.0057431409468673 | 0.631560531013613 |
| C (clang 23.1.7, -O3) | 2.11 | 2.15 | 2.19 | 2.30 | 0.15 | 2.26 | 0.19 | [2.17, 2.35] | 1.55x | 58 | 3.0057431409468673 | 0.631560531013613 |
| Rust safe (rustc 1.101.0, -C opt-level=3) | 1.28 | 1.38 | 1.41 | 1.50 | 0.13 | 1.47 | 0.17 | [1.38, 1.55] | 1.00x | 58 | 3.0057431409468673 | 0.631560531013613 |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_pca.json`). Maximum absolute first-half/second-half median drift is `17.6%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.30 (--release) median `2.47 ms` (IQR `0.47`, 95% t-CI `[2.42, 2.74]`, samples `0.894x–1.405x` its median); C (clang 23.1.7, -O3) median `2.19 ms` (IQR `0.15`, 95% t-CI `[2.17, 2.35]`, samples `0.962x–1.332x` its median); Rust safe (rustc 1.101.0, -C opt-level=3) median `1.41 ms` (IQR `0.13`, 95% t-CI `[1.38, 1.55]`, samples `0.907x–1.457x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`Rust safe (rustc 1.101.0, -C opt-level=3)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.30 (--release) `1.69x [1.56, 2.01]`; C (clang 23.1.7, -O3) `1.55x [1.47, 1.64]`; Rust safe (rustc 1.101.0, -C opt-level=3) `1.00x [1.00, 1.00]`.

- **Rust: `1.41 ms`; C: `2.19 ms`; Blood: `2.47 ms`.** Rust is fastest overall here; C is `1.55x` Rust and Blood `1.75x` Rust (paired ratios stored in JSON: C `1.55x [1.47, 1.64]`, Blood `1.69x [1.56, 2.01]`). All parity fields agree within `1e-12` on every run. Rust's IQR is `0.13 ms` and its 95% t-CI is `[1.38, 1.55] ms`.

### 3.3 MLP

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `train_loss` | `train_accuracy` | `test_loss` | `test_accuracy` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.30 (--release) | 26.66 | 28.77 | 29.34 | 30.89 | 2.12 | 29.85 | 2.02 | [28.90, 30.79] | 1.32x | 0.06433039058617848 | 1.0 | 0.06805713865979322 | 0.9975 |
| C (clang 23.1.7, -O3) | 21.06 | 21.82 | 22.24 | 23.35 | 1.52 | 22.89 | 1.68 | [22.10, 23.68] | 1.00x | 0.06433039058617845 | 1 | 0.0680571386597932 | 0.9975 |
| Rust safe (rustc 1.101.0, -C opt-level=3) | 25.56 | 26.69 | 27.44 | 28.35 | 1.66 | 28.07 | 2.18 | [27.05, 29.09] | 1.23x | 0.06433039058617845 | 1 | 0.0680571386597932 | 0.9975 |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_mlp.json`). Maximum absolute first-half/second-half median drift is `7.2%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.30 (--release) median `29.34 ms` (IQR `2.12`, 95% t-CI `[28.90, 30.79]`, samples `0.909x–1.211x` its median); C (clang 23.1.7, -O3) median `22.24 ms` (IQR `1.52`, 95% t-CI `[22.10, 23.68]`, samples `0.947x–1.253x` its median); Rust safe (rustc 1.101.0, -C opt-level=3) median `27.44 ms` (IQR `1.66`, 95% t-CI `[27.05, 29.09]`, samples `0.932x–1.235x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`C (clang 23.1.7, -O3)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.30 (--release) `1.29x [1.24, 1.34]`; C (clang 23.1.7, -O3) `1.00x [1.00, 1.00]`; Rust safe (rustc 1.101.0, -C opt-level=3) `1.23x [1.20, 1.26]`.

- **C: `22.24 ms`; Rust: `27.44 ms`; Blood: `29.34 ms`.** Rust is `1.23x` C and `0.94x` Blood on MLP (paired Rust/C ratio `1.23x [1.20, 1.26]`, stored in JSON); all parity fields agree within `1e-12` on every run. Rust's IQR is `1.66 ms` and its 95% t-CI is `[27.05, 29.09] ms`.

![Blood, C, and safe Rust timing](figures/blood/rust_comparison.png)

*Figure 1: median fit time of Blood, C, and safe Rust on the three workloads (logarithmic horizontal axis; `scripts/plot_supplement.py`, from the consolidated `compare_k_means.json`, `compare_pca.json`, and `compare_mlp.json` files).*

## 4. Interpretation

- **Safe Rust leads PCA; Blood leads k-means; C leads MLP.** On k-means Blood is fastest (`8.15 ms`), C follows (`10.03 ms`), and Rust is `11.24 ms`; on MLP C leads (`22.24 ms`), Rust is `27.44 ms`, and Blood is `29.34 ms`; on PCA Rust is fastest (`1.41 ms`), C is `2.19 ms` and Blood `2.47 ms`. The Rust sources use ordinary slice indexing (with bounds checks) and safe arrays; no `unsafe` or unchecked access was used. LLVM eliminates or hoists most bounds checks in the hot loops, and only a few cold `panic_bounds_check` sites remain; with run-time shapes aligned, safe Rust is fastest on PCA (`1.41 ms` in the 0.0.30 Windows session; `1.05 ms` in the 0.0.30 Linux supplement) and remains competitive on MLP and k-means (see the [system analysis](system-analysis.md)).
- **The ordering cannot be attributed to memory safety alone.** The C and Rust baselines now receive run-time shape parameters (`black_box`/`volatile`) behind non-inlined fit functions, matching Blood's calling convention; on 0.0.30 Blood is fastest on k-means despite its explicit checks, C is fastest on MLP, safe Rust is fastest on PCA, and Blood trails C on PCA and MLP. The [system analysis](system-analysis.md) identifies explicit finite checks in Blood's hot loops, extra validation/constant-column passes in PCA, residual bounds-trap sites, `-ffp-contract=off` with limited vectorization, and compiler codegen changes as concrete contributors to the workload-specific ordering; the 0.0.30 compiler recovered the 0.0.28 fixed-size k-means/PCA regression (see the [0.0.30 upgrade note](../notes/2027-01-01-blood-0.0.30-upgrade.md)).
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
