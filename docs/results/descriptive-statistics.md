# Report 2: Descriptive Statistics and Regression Metrics

**Date:** 2026-12-28 · **Algorithms:** mean, variance, sample variance, standard deviation, covariance, Pearson correlation, MSE, MAE, R² · **Status:** complete (unit, comprehensive, and integration tests passing; benchmarked in Blood, C, Python, and NumPy)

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
- **Explicit failures.** `StatsError` has `Empty`, `TooFew`, `LengthMismatch`, `ZeroVariance`, `NotFinite`; `MetricError` has `Empty`, `LengthMismatch`, `ConstantTarget`, `NotFinite`. Any NaN or infinite input or intermediate result is refused as `NotFinite`; a constant input makes correlation fail with `ZeroVariance` and a constant target makes R² fail with `ConstantTarget`.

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

## 4. Verification

The project now has **30 registered tests** ([`docs/TESTS.md`](../TESTS.md)), 20 of them added in this step: 14 unit, 5 comprehensive, and 1 integration.

- **Unit (14):** hand-computed mean; variance, sample variance and standard deviation; covariance and correlation; correlation equal to `±1` for perfect linear relations; refusal of empty, too-short, mismatched, constant, and non-finite inputs for every function.
- **Comprehensive (5):** variance accuracy under a `1e9` offset; invariance of correlation under positive affine transforms and sign flip under negative scaling; population, sample and scaled-variable identities on a 100-point symmetric series; symmetry of MSE/MAE and scale behaviour of R²; the identity `R² = 1 − MSE / var(y)`.
- **Integration (1):** on 240 deterministic noisy points split 160/80, linear regression is fitted on the training slice, predictions are produced for every point, and MSE, MAE and R² are evaluated on the held-out slice (`mse = 0.015309942128952325`, `mae = 0.10689845306457299`, `r2 = 0.969735544450447`); the model's own `mse` method agrees with `ml.mse` within `1e-12`, and mean, standard deviation and correlation of the training data match expected values.

All 30 tests pass natively and on the VM engine; `blood lint` reports 0 findings.

## 5. Benchmark protocol

The protocol follows [docs/PROJECT.md](../PROJECT.md): identical data and formulas in every language, only the timed region inside the clock, at least five runs, release builds.

- `N = 1,024,000` points (exactly 1000 repetitions of a 1024-value pattern, which makes `mean_x = 0` exact).
- For `i = 0 … N−1`: `x = ((i mod 1024) − 511.5) / 512`, `noise = (((i·37) mod 11) / 10) − 0.5`, `prediction = 2x + 1.5`, `target = prediction + 0.25·noise`.
- One timed region computes eight quantities: `mean_x`, `var_x`, `std_x`, `cov_xy`, `corr_xy`, `mse`, `mae`, `r2`. Dataset construction is outside the clock.
- Blood, C, and pure Python run the same Kahan loops in the same evaluation order. NumPy uses vectorized reductions (mean, var, std, corrcoef, sums), so its summation order differs; the parity check allows `1e-12`.

| Item | Value |
| --- | --- |
| Date | 2026-12-28 |
| CPU | Intel Core i7-1065G7 (4 cores, 8 threads) |
| Memory | 15.7 GB |
| Operating system | Windows 10 (19045) x64 |
| Blood | 0.0.25 (`#02fef4fd`) |
| clang | 23.1.7 |
| Python / NumPy / matplotlib | 3.11.9 / 2.4.6 / 3.11.2 |

## 6. Results

Timing (5 runs per implementation):

| Implementation | Min (ms) | Median (ms) | Mean (ms) | Slowdown |
| --- | ---: | ---: | ---: | ---: |
| Blood 0.0.25 (`--release`) | 72.62 | 76.18 | 75.90 | 1.21x |
| C (clang 23.1.7, `-O3`) | 64.28 | 65.88 | 66.40 | 1.05x |
| Python + NumPy | 61.62 | 62.77 | 65.51 | 1.00x |
| Python (CPython 3.11) | 1597.58 | 1649.00 | 1643.67 | 26.27x |

Slowdown is relative to the fastest median (NumPy, 62.77 ms).

Output values (identical across all four implementations within `2.2e-16`; the parity gate in `scripts/compare.py` allows `1e-12`):

| Quantity | Value |
| --- | ---: |
| `mean_x` | `0.0` |
| `var_x` | `0.33333301544189453` |
| `std_x` | `0.5773499938874985` |
| `cov_xy` | `0.6666658845424651` |
| `corr_xy` | `0.9976644530860537` |
| `mse` | `0.0062500036621093765` |
| `mae` | `0.06818183593749999` |
| `r2` | `0.9953343609514451` |

The largest spread is `2.2e-16` in `corr_xy`; `mae` differs by at most `2.8e-17`; both come from NumPy's vectorized summation order. The other six fields are bit-identical.

## 7. Figures

Figure 1: distribution of targets `y` with the mean and ±1σ lines; the discrete deterministic noise gives the plateau shape.

![Distribution of targets](figures/descriptive_stats_distribution.png)

Figure 2: predictions against targets for a subsample, with the identity line and the three regression metrics.

![Predictions vs targets](figures/descriptive_stats_prediction.png)

Figure 3: median time of the eight statistic calls per implementation (logarithmic horizontal axis, from `results/tmp/compare_descriptive_stats.json`).

![Median time comparison](figures/descriptive_stats_timing.png)

## 8. Discussion

- **NumPy is at native speed here.** For large one-shot reductions, vectorized NumPy (median 62.8 ms) is level with C `-O3` (65.9 ms) and slightly ahead of Blood (76.2 ms). This is the opposite regime from Report 1: there the small per-epoch operations were dominated by Python overhead, here a single large pass lets NumPy's native kernels close the gap completely.
- **Blood is about 15% behind C on this benchmark.** The loops are Kahan dependency chains, so vectorization is limited and instruction scheduling and inlining matter more; the gap is small but consistent across the five runs. It is not explained further here.
- **Pure Python is 26x slower**, and the four implementations agree numerically to `2.2e-16`.
- **Together with Report 1**, the two benchmarks show why a single micro-benchmark cannot rank a language: the same language pair (Blood vs NumPy) spans a 15x speedup (Report 1) and a 1.2x slowdown (Report 2) depending on the workload.

## 9. Limitations

- One Windows machine; numbers do not generalize to other hardware or to Linux/macOS.
- The benchmark computes eight serial Kahan reductions; a tree or SIMD reduction would be faster in every language and is a separate experiment.
- The synthetic data is periodic and perfectly regular; branch predictors and caches see the friendliest possible case.
- Five runs without a separate warm-up; run-to-run variance is a few percent.
- Memory use and binary size are not measured yet.

## 10. Reproducibility

```powershell
. .\scripts\env.ps1
blood check
blood test
blood test --engine vm
blood lint
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\compare.py descriptive_stats --runs 5
python scripts\plot_descriptive_stats.py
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
