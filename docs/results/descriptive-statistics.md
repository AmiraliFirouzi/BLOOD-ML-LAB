# Report 2: Descriptive Statistics and Regression Metrics

**Date:** 2026-12-30 · **Algorithms:** mean, variance, sample variance, standard deviation, covariance, Pearson correlation, MSE, MAE, R² · **Status:** complete (unit, comprehensive, and integration tests passing; benchmarked in Blood, C, Python, and NumPy)

## 1. Problem

Before training a model, and every time one is evaluated, the same small set of one-shot numerical operations is needed: location and spread of a sample, the linear association between two samples, and the standard regression errors of predictions against targets. This step implements them from scratch in pure Blood:

- [`ml/stats.blood`](../../ml/stats.blood): `mean`, `variance`, `sample_variance`, `std_dev`, `covariance`, `correlation`.
- [`ml/metrics.blood`](../../ml/metrics.blood): `mse`, `mae`, `r2`.

All functions fail explicitly through local error enums instead of returning silent defaults, and all of them use two numerical safeguards: **two-pass variance** and **compensated (Kahan) summation**.

## 2. Definitions and numerical choices

For a sample `x₁ … xₙ` with mean `x̄` and a second sample `y₁ … yₙ` with mean `ȳ`:

- **Mean:** `x̄ = (1/n) Σ xᵢ`.
- **Population variance:** `(1/n) Σ (xᵢ − x̄)²`; **sample variance:** `(1/(n−1)) Σ (xᵢ − x̄)²`.
- **Standard deviation:** `sqrt(variance)`.
- **Covariance:** `(1/n) Σ (xᵢ − x̄)(yᵢ − ȳ)`.
- **Pearson correlation:** `r = cov(x, y) / sqrt(var(x)·var(y))`.
- **MSE:** `(1/n) Σ (pᵢ − yᵢ)²`; **MAE:** `(1/n) Σ |pᵢ − yᵢ|`.
- **R²:** `1 − SS_res / SS_tot`, where `SS_tot = Σ (yᵢ − ȳ)²`; undefined when all targets are equal.

Numerical safeguards:

- **Two-pass variance.** The mean is computed first and squared deviations are formed around it. A one-pass formula such as `Σx² − n·x̄²` suffers catastrophic cancellation when values are large and close (for example `1000000001 … 1000000004`, where it loses all digits of the variance). A test in `ml/stats_tests.blood` pins this case.
- **Compensated (Kahan) summation.** Every sum keeps a running compensation term `c`, as in `y = x − c; t = sum + y; c = (t − sum) − y; sum = t`, so rounding error does not accumulate over a million additions.
- **Explicit failures.** `StatsError` has `Empty`, `TooFew`, `LengthMismatch`, `ZeroVariance`, `NotFinite`; `MetricError` has `Empty`, `LengthMismatch`, `ConstantTarget`, `NotFinite`. Any NaN or infinite input or intermediate result is refused as `NotFinite`; exact all-equal finite slices are detected before centering (so repeated values such as `0.1` have exactly zero variance/covariance), a constant input makes correlation fail with `ZeroVariance`, and a constant target makes R² fail with `ConstantTarget`.

## 3. Blood implementation

Public API:

```text
ml.mean(xs: [f64]) -> f64 fails { StatsError }
ml.variance(xs: [f64]) -> f64 fails { StatsError }
ml.sample_variance(xs: [f64]) -> f64 fails { StatsError }
ml.std_dev(xs: [f64]) -> f64 fails { StatsError }
ml.covariance(xs: [f64], ys: [f64]) -> f64 fails { StatsError }
ml.correlation(xs: [f64], ys: [f64]) -> f64 fails { StatsError }
ml.mse(predictions: [f64], targets: [f64]) -> f64 fails { MetricError }
ml.mae(predictions: [f64], targets: [f64]) -> f64 fails { MetricError }
ml.r2(predictions: [f64], targets: [f64]) -> f64 fails { MetricError }
```

The variance core (the pattern repeated with different sums elsewhere):

```blood
let m = mean(xs)?
let total: f64 = 0.0
let c: f64 = 0.0
for x in xs {
    let d = x - m
    let term = d * d - c
    let t = total + term
    c = (t - total) - term
    total = t
}
let v = total / n.to_f64()
if !std.f64.is_finite(v) { fail .NotFinite }
v
```

For `correlation`, the variance and covariance sums are checked for finiteness and the denominator is evaluated as `sqrt(sxx) * sqrt(syy)` rather than `sqrt(sxx * syy)`, so finite variances around `1e306` do not overflow their product and produce a wrong zero.

## 4. Verification

This step and its regression fixes comprise 22 tests (16 unit, 5 comprehensive, and 1 integration); the project now has **144 registered tests** ([`docs/TESTS.md`](../TESTS.md)).

- **Unit (16):** hand-computed mean; variance, sample variance and standard deviation; covariance and correlation; correlation equal to `±1` for perfect linear relations; refusal of empty, too-short, mismatched, constant, and non-finite inputs (including overflowing variance sums in `correlation`) for every function; exact zero variance/covariance and `ZeroVariance` correlation for repeated non-exact constants such as `0.1` and `1/3`; and `R²` refusing repeated `0.1`/`1/3` targets with `ConstantTarget` while checking finiteness first.
- **Comprehensive (5):** variance accuracy under a `1e9` offset; invariance of correlation under positive affine transforms, sign flip under negative scaling, and exact `±1` at scale `1e153` where the variance product would overflow; population, sample and scaled-variable identities on a 100-point symmetric series; symmetry of MSE/MAE and scale behaviour of R²; the identity `R² = 1 − MSE / var(y)`.
- **Integration (1):** on 240 deterministic noisy points split 160/80, linear regression is fitted on the training slice, predictions are produced for every point, and MSE, MAE and R² are evaluated on the held-out slice (`mse = 0.015309942128952325`, `mae = 0.10689845306457299`, `r2 = 0.969735544450447`); the model's own `mse` method agrees with `ml.mse` within `1e-12`, and mean, standard deviation and correlation of the training data match expected values.

All 144 project tests pass natively and on the VM engine; `blood lint` reports 0 findings.

## 5. Benchmark protocol

The protocol follows [docs/PROJECT.md](../PROJECT.md): identical data and formulas in every language, only the timed region inside the clock, 20 timed repetitions after 2 untimed warm-ups in one randomized/interleaved invocation, release builds (order seed and per-repetition order/timeline recorded in the JSON; Student-t 95% CIs, paired bootstrap ratios/differences vs the fastest median, and first-half/second-half drift diagnostics are reported).

- `N = 1,024,000` points (exactly 1000 repetitions of a 1024-value pattern, which makes `mean_x = 0` exact).
- For `i = 0 … N−1`: `x = ((i mod 1024) − 511.5) / 512`, `noise = (((i·37) mod 11) / 10) − 0.5`, `prediction = 2x + 1.5`, `target = prediction + 0.25·noise`.
- One timed region computes eight quantities: `mean_x`, `var_x`, `std_x`, `cov_xy`, `corr_xy`, `mse`, `mae`, `r2`. Dataset construction is outside the clock.
- Blood, C, and pure Python run the same Kahan loops in the same evaluation order, including the overflow-safe correlation denominator `sqrt(sxx) * sqrt(syy)`. NumPy uses normalized vectorized reductions (`mean`, `var`, `std`, `corrcoef`, sums), so only its summation order can differ; the parity check allows `1e-12` with a relative tolerance for large fields.

| Item | Value |
| --- | --- |
| Date | 2026-12-30 |
| CPU | Intel Core i7-1065G7 (4 cores, 8 threads) |
| Memory | 15.7 GB |
| Operating system | Windows 10 (19045) x64 |
| Blood | 0.0.28 (`#905363dd`) |
| clang | 23.1.7 |
| Python / NumPy / matplotlib | 3.11.9 / 2.4.6 / 3.11.2 |

## 6. Results

Timing (20 randomized/interleaved repetitions after 2 warm-ups, milliseconds; 95% t-CI = Student-t 95% confidence interval of the mean):

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `corr_xy` | `mse` | `r2` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.28 (--release) | 80.59 | 85.34 | 89.38 | 95.81 | 10.47 | 91.71 | 8.83 | [87.57, 95.84] | 1.32x | 0.9976644530860539 | 0.0062500036621093765 | 0.9953343609514451 |
| C (clang 23.1.7, -O3) | 61.13 | 64.89 | 67.75 | 73.57 | 8.69 | 69.74 | 6.32 | [66.78, 72.69] | 1.00x | 0.9976644530860539 | 0.0062500036621093765 | 0.9953343609514451 |
| Python + NumPy | 60.65 | 64.59 | 68.37 | 74.22 | 9.62 | 70.71 | 9.57 | [66.23, 75.19] | 1.01x | 0.9976644530860539 | 0.0062500036621093765 | 0.9953343609514451 |
| Python (CPython 3.11) | 1589.23 | 1697.04 | 1840.97 | 2026.17 | 329.13 | 1875.66 | 224.30 | [1770.68, 1980.63] | 27.17x | 0.9976644530860539 | 0.0062500036621093765 | 0.9953343609514451 |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_descriptive_stats.json`). Maximum absolute first-half/second-half median drift is `15.8%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.28 (--release) median `89.38 ms` (IQR `10.47`, 95% t-CI `[87.57, 95.84]`, samples `0.902x–1.268x` its median); C (clang 23.1.7, -O3) median `67.75 ms` (IQR `8.69`, 95% t-CI `[66.78, 72.69]`, samples `0.902x–1.240x` its median); Python + NumPy median `68.37 ms` (IQR `9.62`, 95% t-CI `[66.23, 75.19]`, samples `0.887x–1.488x` its median); Python (CPython 3.11) median `1840.97 ms` (IQR `329.13`, 95% t-CI `[1770.68, 1980.63]`, samples `0.863x–1.306x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`C (clang 23.1.7, -O3)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.28 (--release) `1.32x [1.27, 1.33]`; C (clang 23.1.7, -O3) `1.00x [1.00, 1.00]`; Python + NumPy `0.99x [0.94, 1.01]`; Python (CPython 3.11) `25.96x [25.38, 28.44]`.

Output values (all within `2.8e-17`; the parity gate in `scripts/compare.py` allows `1e-12` absolute or relative):

| Quantity | Value | Max spread across implementations |
| --- | ---: | ---: |
| `mean_x` | `0.0` | `0` |
| `var_x` | `0.33333301544189453` | `0` |
| `std_x` | `0.5773499938874985` | `0` |
| `cov_xy` | `0.6666658845424651` | `0` |
| `corr_xy` | `0.9976644530860539` | `0` |
| `mse` | `0.0062500036621093765` | `0` |
| `mae` | `0.06818183593749999` | `2.8e-17` |
| `r2` | `0.9953343609514451` | `0` |

After aligning the C/Python correlation denominator with Blood's `sqrt(sxx) * sqrt(syy)` form, the only nonzero spread is `2.8e-17` in `mae` from NumPy's vectorized summation order; the other seven fields are bit-identical across all four languages.

## 7. Figures

Figure 1: distribution of targets `y` with the mean and ±1σ lines; the discrete deterministic noise gives the plateau shape.

![Distribution of targets](figures/blood/descriptive_stats_distribution.png)

Figure 2: predictions against targets for a subsample, with the identity line and the three regression metrics.

![Predictions vs targets](figures/blood/descriptive_stats_prediction.png)

Figure 3: median time of the eight statistic calls per implementation (logarithmic horizontal axis, from `results/tmp/compare_descriptive_stats.json`).

![Median time comparison](figures/blood/descriptive_stats_timing.png)

Figure 4: run-to-run timing distribution (each timed sample divided by that implementation's median; `1.0` = median). Normalized sample ranges: Blood `0.902x–1.268x`, C `0.902x–1.240x`, NumPy `0.887x–1.488x`, Python `0.863x–1.306x`. Order seed `20261230`, max first/second-half drift `15.8%` (no warning); raw samples and the per-repetition timeline are in `results/tmp/compare_descriptive_stats.json`.

![Run-to-run timing distribution](figures/blood/runtime_descriptive_stats.png)

Figures 1–3 are drawn by `scripts/plot_descriptive_stats.py` with matplotlib 3.11.2; Figure 4 is rendered in Blood by the `charts` package with hemocharts 0.1.0 (commit `82cee46`, MIT, pinned in `package.lock`). The cross-algorithm summary chart is in the [README](../../README.md).

## 8. Discussion

- **C and NumPy lead this one-shot reduction.** C has the lowest marginal median at `67.75 ms` (95% t-CI `[66.78, 72.69]`); NumPy follows at `68.37 ms` (1.01x C; paired NumPy/C ratio `0.99x [0.94, 1.01]`, stored in JSON), and Blood is at `89.38 ms` (1.32x C; 1.31x NumPy). For a large one-shot reduction C and NumPy's native kernels are essentially tied at the top, ahead of Blood; this is the opposite regime from Report 1, where small per-epoch operations were dominated by Python dispatch.
- **Blood is about 32% behind C and 31% behind NumPy on this benchmark.** The loops are Kahan dependency chains, so vectorization is limited and instruction scheduling/inlining matter; the [system analysis](system-analysis.md) records compile/binary/memory and codegen context. The observed ordering remains an implementation observation on one workload, not a language-wide claim.
- **Pure Python is `27.17x` slower than the fastest median** (`1840.97 ms` vs C `67.75 ms`), and the four implementations agree numerically to `2.8e-17` (table above).
- **Run-to-run dispersion is moderate** (Figure 4): IQRs are `10.47 ms` (Blood), `8.69 ms` (C), `9.62 ms` (NumPy), and `329.13 ms` (pure Python); normalized sample ranges are Blood `0.902x–1.268x`, C `0.902x–1.240x`, NumPy `0.887x–1.488x`, and pure Python `0.863x–1.306x`. Small differences between native medians remain inside this dispersion.
- **Together with Report 1**, the two benchmarks show why a single micro-benchmark cannot rank a language: the same language pair (Blood vs NumPy) changes from NumPy/Blood `9.60x` (Report 1) to `0.76x` (Report 2) depending on the workload.

## 9. Limitations

- One Windows machine; numbers do not generalize to other hardware or to Linux/macOS.
- The benchmark computes eight serial Kahan reductions; a tree or SIMD reduction would be faster in every language and is a separate experiment.
- The synthetic data is periodic and perfectly regular; branch predictors and caches see the friendliest possible case.
- Twenty randomized/interleaved timed repetitions after two warm-ups are reported with Student-t 95% CIs, paired bootstrap intervals, and drift diagnostics; maximum first/second-half drift was `15.8%` (below the 20% warning threshold) on this one-shot reduction.
- Compile time, executable size, and peak RSS are reported in the [system analysis](system-analysis.md).

## 10. Reproducibility

```powershell
. .\scripts\env.ps1
blood check
blood test ml tests/integration
blood test ml tests/integration --engine vm
blood lint
blood pkg fetch
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\compare.py descriptive_stats --runs 20 --warmups 2
python scripts\plot_descriptive_stats.py
# after compare.py has been run for all nine benchmarks (see docs/SETUP.md, "Reproduce all benchmarks and figures"):
python scripts\prepare_chart_data.py
blood run charts.main
```

Baseline implementations:

- [`benchmarks/blood/descriptive_stats/main.blood`](../../benchmarks/blood/descriptive_stats/main.blood)
- [`benchmarks/python/descriptive_stats.py`](../../benchmarks/python/descriptive_stats.py)
- [`benchmarks/python/descriptive_stats_numpy.py`](../../benchmarks/python/descriptive_stats_numpy.py)
- [`benchmarks/c/descriptive_stats.c`](../../benchmarks/c/descriptive_stats.c)

## References

- T. F. Chan, G. H. Golub, and R. J. LeVeque, "Algorithms for Computing the Sample Variance: Analysis and Recommendations," *The American Statistician* 37(3), 1983, pp. 242–247. DOI: <https://doi.org/10.1080/00031305.1983.10483115>.
- W. Kahan, "Pracniques: Further Remarks on Reducing Truncation Errors," *Communications of the ACM* 8(1), 1965, p. 40. DOI: <https://doi.org/10.1145/363707.363723>.
- Blood language repository and documentation: <https://github.com/anomalyco/blood>.
