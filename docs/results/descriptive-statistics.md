# Report 2: Descriptive Statistics and Regression Metrics

**Date:** 2026-12-29 · **Algorithms:** mean, variance, sample variance, standard deviation, covariance, Pearson correlation, MSE, MAE, R² · **Status:** complete (unit, comprehensive, and integration tests passing; benchmarked in Blood, C, Python, and NumPy)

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

This step and its regression fixes comprise 22 tests (16 unit, 5 comprehensive, and 1 integration); the project now has **143 registered tests** ([`docs/TESTS.md`](../TESTS.md)).

- **Unit (16):** hand-computed mean; variance, sample variance and standard deviation; covariance and correlation; correlation equal to `±1` for perfect linear relations; refusal of empty, too-short, mismatched, constant, and non-finite inputs (including overflowing variance sums in `correlation`) for every function; exact zero variance/covariance and `ZeroVariance` correlation for repeated non-exact constants such as `0.1` and `1/3`; and `R²` refusing repeated `0.1`/`1/3` targets with `ConstantTarget` while checking finiteness first.
- **Comprehensive (5):** variance accuracy under a `1e9` offset; invariance of correlation under positive affine transforms, sign flip under negative scaling, and exact `±1` at scale `1e153` where the variance product would overflow; population, sample and scaled-variable identities on a 100-point symmetric series; symmetry of MSE/MAE and scale behaviour of R²; the identity `R² = 1 − MSE / var(y)`.
- **Integration (1):** on 240 deterministic noisy points split 160/80, linear regression is fitted on the training slice, predictions are produced for every point, and MSE, MAE and R² are evaluated on the held-out slice (`mse = 0.015309942128952325`, `mae = 0.10689845306457299`, `r2 = 0.969735544450447`); the model's own `mse` method agrees with `ml.mse` within `1e-12`, and mean, standard deviation and correlation of the training data match expected values.

All 143 project tests pass natively and on the VM engine; `blood lint` reports 0 findings.

## 5. Benchmark protocol

The protocol follows [docs/PROJECT.md](../PROJECT.md): identical data and formulas in every language, only the timed region inside the clock, at least five runs, release builds.

- `N = 1,024,000` points (exactly 1000 repetitions of a 1024-value pattern, which makes `mean_x = 0` exact).
- For `i = 0 … N−1`: `x = ((i mod 1024) − 511.5) / 512`, `noise = (((i·37) mod 11) / 10) − 0.5`, `prediction = 2x + 1.5`, `target = prediction + 0.25·noise`.
- One timed region computes eight quantities: `mean_x`, `var_x`, `std_x`, `cov_xy`, `corr_xy`, `mse`, `mae`, `r2`. Dataset construction is outside the clock.
- Blood, C, and pure Python run the same Kahan loops in the same evaluation order, including the overflow-safe correlation denominator `sqrt(sxx) * sqrt(syy)`. NumPy uses normalized vectorized reductions (`mean`, `var`, `std`, `corrcoef`, sums), so only its summation order can differ; the parity check allows `1e-12` with a relative tolerance for large fields.

| Item | Value |
| --- | --- |
| Date | 2026-12-29 |
| CPU | Intel Core i7-1065G7 (4 cores, 8 threads) |
| Memory | 15.7 GB |
| Operating system | Windows 10 (19045) x64 |
| Blood | 0.0.26 (`#2be6ca2d`) |
| clang | 23.1.7 |
| Python / NumPy / matplotlib | 3.11.9 / 2.4.6 / 3.11.2 |

## 6. Results

Timing (5 runs per implementation):

| Implementation | Min (ms) | Median (ms) | Mean (ms) | Slowdown |
| --- | ---: | ---: | ---: | ---: |
| Blood 0.0.26 (`--release`) | 92.40 | 94.52 | 94.66 | 1.26x |
| C (clang 23.1.7, `-O3`) | 75.70 | 79.88 | 83.69 | 1.07x |
| Python + NumPy | 68.37 | 74.80 | 74.64 | 1.00x |
| Python (CPython 3.11) | 2290.01 | 2488.90 | 2448.04 | 33.27x |

Slowdown is relative to the fastest median (NumPy, 74.80 ms). This is a fresh 5-run session on the same machine with Blood 0.0.26. In the earlier session NumPy took 74.36 ms, C 72.64 ms, and Blood 84.49 ms (C fastest), so the three native-speed implementations swap places within run-to-run noise; this session also ran slower overall across languages.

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

Figure 4: run-to-run timing distribution. Because this one-shot benchmark has no training epochs, there is no cost-history curve; instead each timed sample is divided by that implementation's median and shown as a box plot (`1.0` = median; box = interquartile range, whiskers = non-outlier range, dots = outliers). Blood's samples stay within `0.98x-1.02x` its median (94.52 ms), NumPy's within `0.91x-1.05x` (74.80 ms), and pure Python's within `0.92x-1.03x` (2488.90 ms); C ranges from `0.95x` to `1.33x` (`79.88 ms`) because of one high outlier at 106.28 ms.

![Run-to-run timing distribution](figures/blood/runtime_descriptive_stats.png)

Figures 1–3 are drawn by `scripts/plot_descriptive_stats.py` with matplotlib 3.11.2; Figure 4 is rendered in Blood by the `charts` package with hemocharts 0.1.0 (commit `82cee46`, MIT, pinned in `package.lock`). The cross-algorithm summary chart is in the [README](../../README.md).

## 8. Discussion

- **NumPy is at native speed here.** For large one-shot reductions, vectorized NumPy (median 74.8 ms) is the fastest implementation, C `-O3` follows at 79.9 ms (1.07x), and Blood is at 94.5 ms (1.26x NumPy; 1.18x C). In earlier sessions the same three were 74.4, 72.6, 84.5 ms and 62.8, 65.9, 76.2 ms. This is the opposite regime from Report 1: there the small per-epoch operations were dominated by Python overhead, here a single large pass lets NumPy's native kernels close the gap completely.
- **Blood is about 18% behind C on this benchmark (26% behind NumPy).** The loops are Kahan dependency chains, so vectorization is limited and instruction scheduling and inlining matter more; the gap is small and varies by a few percentage points across sessions. It is not explained further here.
- **Pure Python is 33x slower**, and the four implementations agree numerically to `2.2e-16` (table above).
- **Run-to-run dispersion is modest in this session** (Figure 4): Blood stayed within 2.1% of its median, NumPy within 5%, and pure Python within 8%, while C produced one high outlier at 106.3 ms (1.33x its median; box within 1%). With five runs, differences of a few percent between native implementations are noise.
- **Together with Report 1**, the two benchmarks show why a single micro-benchmark cannot rank a language: the same language pair (Blood vs NumPy) spans a 12.5x slowdown (Report 1) and a 1.26x ratio (Report 2) depending on the workload.

## 9. Limitations

- One Windows machine; numbers do not generalize to other hardware or to Linux/macOS.
- The benchmark computes eight serial Kahan reductions; a tree or SIMD reduction would be faster in every language and is a separate experiment.
- The synthetic data is periodic and perfectly regular; branch predictors and caches see the friendliest possible case.
- Five runs without a separate warm-up; run-to-run variance is a few percent, with one visible C outlier and a wider NumPy range in this session (Figure 4).
- Memory use and binary size are not measured yet.

## 10. Reproducibility

```powershell
. .\scripts\env.ps1
blood check
blood test ml tests/integration
blood test ml tests/integration --engine vm
blood lint
blood pkg fetch
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\compare.py descriptive_stats --runs 5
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
