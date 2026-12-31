# Report 1: Simple Linear Regression with Batch Gradient Descent

**Date:** 2026-12-30 · **Algorithm:** ordinary least squares with one feature · **Status:** complete (unit, comprehensive, and integration tests passing; benchmarked in Blood, C, Python, and NumPy)

## 1. Problem

The first algorithm is the simplest machine-learning model: linear regression with one feature. We look for the line that approximates the relationship between `x` and `y`:

$$ \hat{y} = w \cdot x + b $$

Two methods are implemented to find `w` and `b`:

1. **Closed form (ordinary least squares):** a direct formula from the data.
2. **Batch gradient descent:** start from `w = 0` and `b = 0` and update iteratively with a learning rate.

## 2. Mathematics

The loss is half the mean squared error:

$$ L(w, b) = \frac{1}{2n} \sum_{i=1}^{n} (w x_i + b - y_i)^2 $$

Its gradients:

$$ \frac{\partial L}{\partial w} = \frac{1}{n} \sum_i (w x_i + b - y_i) x_i, \qquad \frac{\partial L}{\partial b} = \frac{1}{n} \sum_i (w x_i + b - y_i) $$

Each update step:

$$ w \leftarrow w - \eta \frac{\partial L}{\partial w}, \qquad b \leftarrow b - \eta \frac{\partial L}{\partial b} $$

Closed-form ordinary least squares can be written with centered sums (the form used by the implementation) or equivalently with raw normal-equation sums:

$$ w = \frac{\sum_i (x_i - \bar{x})(y_i - \bar{y})}{\sum_i (x_i - \bar{x})^2}
= \frac{n \sum x_i y_i - \sum x_i \sum y_i}{n \sum x_i^2 - (\sum x_i)^2}, \qquad b = \bar{y} - w \bar{x}. $$

The implementation uses the centered form with two-pass Kahan sums and detects exact constant `x` before subtracting the mean, so non-exact constants such as `0.1` do not produce a spurious slope. If all `x` values are equal, the slope is not identifiable and the closed-form fitter rejects that case with `FitError.Degenerate`.

## 3. Blood implementation

- Implementation: [`ml/linear_regression.blood`](../../ml/linear_regression.blood)
- Unit and comprehensive tests: [`ml/linear_regression_tests.blood`](../../ml/linear_regression_tests.blood)
- Integration test: [`tests/integration/linear_regression_pipeline_tests.blood`](../../tests/integration/linear_regression_pipeline_tests.blood)
- Blood benchmark: [`benchmarks/blood/linear_regression/main.blood`](../../benchmarks/blood/linear_regression/main.blood)

The averaged gradient is a public function; `fit_gradient_descent` starts from `w = b = 0` and applies `w - lr·g.w`, `b - lr·g.b` once per epoch:

```blood
pub fn linear_batch_gradient(m: LinearRegression, data: [Point]) -> LinearGradient fails { FitError } {
    let n = data.len()
    if n == 0 { fail .Empty }
    let gw: f64 = 0.0
    let gb: f64 = 0.0
    for p in data {
        let err = m.w * p.x + m.b - p.y
        gw += err * p.x
        gb += err
    }
    let nf = n.to_f64()
    let g = LinearGradient { w: gw / nf, b: gb / nf }
    if !std.f64.is_finite(g.w) || !std.f64.is_finite(g.b) { fail .Overflow }
    g
}
```

Failures are modelled by a local enum: `Empty` for empty data, `BadOption` for zero epochs or a non-positive/non-finite learning rate, `Degenerate` for exactly constant `x` in the closed form, and `Overflow` when inputs are non-finite or parameters leave the finite `f64` range. The closed form uses centered two-pass Kahan sums (`w = Σ(x−x̄)(y−ȳ) / Σ(x−x̄)²`, `b = ȳ − w·x̄`) and detects exact constant `x` before subtracting the mean, so non-exact constants such as `0.1` are degenerate and large offsets stay accurate. `mse` is the unchecked fast path; `mse_checked` validates model, data, and result finiteness and returns `FitError.Overflow` on failure.

## 4. Verification

Thirteen tests are registered for this algorithm in [`docs/TESTS.md`](../TESTS.md) (8 unit, 4 comprehensive, 1 integration):

- **Unit (8 tests):** exact recovery of `y = 2x + 1` with the closed form; agreement with hand-computed least squares (`w = 0.8`, `b = 1.5`); `mse` on a perfect fit and on the zero model; `linear_batch_gradient` on five points gives `(-14, -5)` at the zero model, `(-11.5, -4.25)` at `w = 0.5, b = -0.25`, and `(0, 0)` on the exact fit, while empty data returns `Empty` and a `NaN` feature returns `Overflow`; `Empty` on empty data; `BadOption` for invalid options; `Overflow` for a rate of `1e308`; and non-exact constant `x` (`0.1`, `1/3`, `1000000000.1`) returns `Degenerate` while non-finite inputs are refused first with `Overflow`.
- **Comprehensive (4 tests):** convergence of gradient descent to the closed form on clean and noisy data with tolerance `1e-6`; constant `x` is `Degenerate` for the closed form while gradient descent still predicts the mean of `y`; centered closed form accuracy at a `1e9` offset and `mse_checked` validation of non-finite/overflowing inputs.
- **Integration (1 test):** full pipeline on 200 deterministic noisy points: 140/60 train/test split, fit with both methods on the training slice, agreement within `1e-6`, and evaluation on the test slice. Train `mse = 0.008978236324531342`, test `mse = 0.009142985041602781`; the generalization gap is about `0.000165`, below `0.001`.

All 144 project tests pass natively and on `--engine vm`; `blood lint` reports 0 findings.

## 5. Benchmark protocol

The problem is identical in every language:

- `N = 100000` points, `epochs = 200`, learning rate `0.5`.
- Data: `x_i = i * 0.00002 - 1.0` and `y_i = 2 * x_i + 1.5` (no noise; exact solution `w = 2`, `b = 1.5`).
- Only the fit loop is timed. Dataset construction and the final `mse` are outside the clock.
- All implementations for this benchmark run in one randomized/interleaved invocation: 20 timed repetitions after 2 untimed warm-up runs (order seed and per-repetition order/timeline recorded in the JSON). The table reports minimum, Q1, median, Q3, IQR, mean, sample standard deviation, Student-t 95% CI of the mean, and slowdown relative to the fastest median; paired bootstrap ratios/differences and first-half/second-half drift diagnostics are in the JSON.
- All implementations are single-threaded release builds: `blood build ... --release` and `clang -O3`.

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

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `w` | `b` | `mse` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.28 (--release) | 28.44 | 28.75 | 30.32 | 33.22 | 4.47 | 32.09 | 4.74 | [29.87, 34.31] | 1.03x | 1.9999999999999996 | 1.5 | 7.857954410471296e-32 |
| C (clang 23.1.7, -O3) | 27.73 | 28.75 | 29.56 | 31.69 | 2.94 | 31.15 | 4.31 | [29.14, 33.17] | 1.00x | 1.9999999999999996 | 1.5 | 7.857954410471296e-32 |
| Python + NumPy | 248.03 | 267.88 | 291.06 | 349.33 | 81.45 | 309.74 | 50.71 | [286.00, 333.47] | 9.85x | 1.9999999999999996 | 1.5 | 7.857954410471296e-32 |
| Python (CPython 3.11) | 2195.95 | 2229.69 | 2366.70 | 2418.15 | 188.45 | 2386.94 | 221.11 | [2283.45, 2490.42] | 80.06x | 1.9999999999999996 | 1.5 | 7.857954410471296e-32 |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_linear_regression.json`). Maximum absolute first-half/second-half median drift is `5.8%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.28 (--release) median `30.32 ms` (IQR `4.47`, 95% t-CI `[29.87, 34.31]`, samples `0.938x–1.508x` its median); C (clang 23.1.7, -O3) median `29.56 ms` (IQR `2.94`, 95% t-CI `[29.14, 33.17]`, samples `0.938x–1.532x` its median); Python + NumPy median `291.06 ms` (IQR `81.45`, 95% t-CI `[286.00, 333.47]`, samples `0.852x–1.492x` its median); Python (CPython 3.11) median `2366.70 ms` (IQR `188.45`, 95% t-CI `[2283.45, 2490.42]`, samples `0.928x–1.305x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`C (clang 23.1.7, -O3)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.28 (--release) `1.02x [1.00, 1.04]`; C (clang 23.1.7, -O3) `1.00x [1.00, 1.00]`; Python + NumPy `9.55x [9.07, 10.22]`; Python (CPython 3.11) `76.39x [75.24, 79.65]`.

Numerical parity holds: every implementation produced the same `w`, `b`, and `mse` (checked to within `1e-12` by `scripts/compare.py`), and the final values are bit-identical across all four languages. At every intermediate epoch the histories agree within `1.02e-14` absolute (Figure 5); Blood, C, and pure Python are bit-identical at all 201 points, while NumPy's vectorized reductions differ only at rounding level.

## 7. Figures

Figure 1: a sample of 400 synthetic points and the fitted line, which lies on the true line `y = 2x + 1.5`.

![Linear regression fit on synthetic data](figures/blood/linear_regression_fit.png)

Figure 2: mean squared error over 200 gradient-descent epochs (logarithmic vertical axis), decreasing from about 3.58 to `7.86e-32`.

![MSE per epoch](figures/blood/linear_regression_loss.png)

Figure 3: median fit time across the four implementations (logarithmic horizontal axis, data from `results/tmp/compare_linear_regression.json`).

![Median fit time comparison](figures/blood/linear_regression_timing.png)

Figure 4: mean-squared-error history of each implementation on a `log10` vertical axis, rendered in Blood with hemocharts from the benchmark `--history` mode (epochs 0–200, loss before each update and after the last). The four curves coincide. Hemocharts' logarithmic tick labels are unreliable below `1e-8`, so the vertical axis plots `log10(MSE)` on a linear scale.

![Per-language MSE history](figures/blood/linear_regression_history.png)

Figure 5: maximum relative difference across the four implementations at each epoch, scaled by `10^12` (linear vertical axis, `0` means all four values are identical). The largest spread is `1.02e-14` absolute at epoch 0 (`2.85e-15` relative); the peak plotted value `1.33e-12` occurs at epoch 123 when the loss is already `4.4e-20`, and after epoch 131 all four values are identical (epochs 132-200).

![Per-epoch parity of the four implementations](figures/blood/linear_regression_history_parity.png)

Figure 6: run-to-run timing distribution (each timed sample divided by that implementation's median; `1.0` = median). Normalized sample ranges: Blood `0.938x–1.508x`, C `0.938x–1.532x`, NumPy `0.852x–1.492x`, Python `0.928x–1.305x`. Order seed `20261230`, max first/second-half drift `5.8%` (no warning); raw samples and the per-repetition timeline are in `results/tmp/compare_linear_regression.json`.

![Run-to-run timing distribution](figures/blood/runtime_linear_regression.png)

Figures 1–3 and 6 are drawn by `scripts/plot_linear_regression.py` with matplotlib 3.11.2; Figures 4–5 are rendered in Blood by the `charts` package with hemocharts 0.1.0 (commit `82cee46`, MIT, pinned in `package.lock`). The cross-algorithm summary chart is in the [README](../../README.md).

## 8. Discussion

- **Blood and C are in the same performance class on this loop.** Blood median `30.32 ms` (IQR `4.47`, 95% t-CI `[29.87, 34.31]`, samples `0.938x–1.508x` its median) and C median `29.56 ms` (IQR `2.94`, 95% t-CI `[29.14, 33.17]`, samples `0.938x–1.532x` its median); the paired bootstrap Blood/C ratio is `1.02x [1.00, 1.04]` in rounded display (stored in JSON: median 1.016, 95% CI [1.003, 1.044], which excludes 1). The unrounded interval indicates a small resolved difference of about 2.5% in this session, but the marginal Student-t intervals overlap and session-to-session variation is visible, so this should not be over-interpreted. Straightforward Blood (`for` over a slice of structs) lowers to native code of the same class as `clang -O3`, consistent with the compile/binary/RSS comparison in the [system analysis](system-analysis.md).
- **Numerical parity is exact at the final point and holds per epoch.** The same `w`, `b`, and `mse` bits appear in all four implementations. The new per-epoch histories show Blood, C, and pure Python agree bit-for-bit at all 201 points; NumPy differs only through pairwise summation (at most `1.02e-14` absolute, and at most `1.33e-12` relative as the loss approaches `1e-20`). The curves on a `log10` scale are indistinguishable (Figure 4).
- **The gap to Python is large, but not a general claim.** NumPy is `9.85x` slower than the fastest core median here (`291.06 ms` vs C `29.56 ms`) because of per-epoch dispatch overhead at `N = 100k`, and pure Python is `80.06x` slower (`2366.70 ms`) because it interprets every point. On larger vectorized workloads NumPy and BLAS close the gap (for example the [descriptive statistics report](descriptive-statistics.md) and the [scaling study](scaling.md)).
- **Run-to-run dispersion is visible but manageable.** Normalized sample ranges are Blood `0.938x–1.508x`, C `0.938x–1.532x`, NumPy `0.852x–1.492x`, and pure Python `0.928x–1.305x` (IQRs `4.47`, `2.94`, `81.45`, and `188.45 ms`). Small ordering differences between the native languages remain noise; the order-of-magnitude contrast is the robust result.
- **Speed is not the only metric.** Build time, executable size, peak RSS, and codegen findings are reported in the [system analysis](system-analysis.md); developer ergonomics remains qualitative.

## 9. Limitations

- One Windows machine; the numbers do not generalize to Linux or other hardware.
- One dataset size and one algorithm on noiseless data. This is a micro-benchmark, not a general evaluation of the language.
- Single-threaded, no parallelization.
- Compile time, executable size, and peak RSS are reported in the [system analysis](system-analysis.md); Python/NumPy memory includes interpreter and temporary-array overhead.
- Twenty randomized/interleaved timed repetitions after two warm-ups are reported with Student-t 95% CIs, paired bootstrap intervals, and drift diagnostics; session-to-session and within-session variation is visible in this run and does not support precise ranking claims.
- History curves are single untimed runs of the four implementations, not repeated measurements; they check trajectory shape and parity, not speed.
- The integration test uses a deterministic noisy dataset; the separate [real-data study](real-data.md) exercises the library pipeline on WDBC and Ionosphere, while this report remains a synthetic micro-benchmark.
- The timed benchmark measures gradient descent; the closed-form fitter is verified by unit and comprehensive tests. Centered two-pass Kahan sums handle large offsets (tested near `1e9`) and exact constant `x` is rejected (`Degenerate`), but extreme ill-conditioning in non-constant `x` is not systematically studied. `LinearRegression.mse` remains the documented unchecked fast path; use `mse_checked` when inputs may be non-finite.

## 10. Reproducibility

```powershell
. .\scripts\env.ps1
blood check
blood test ml tests/integration
blood test ml tests/integration --engine vm
blood lint
blood pkg fetch
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\compare.py linear_regression --runs 20 --warmups 2
python scripts\plot_linear_regression.py
# after compare.py has been run for all nine benchmarks (see docs/SETUP.md, "Reproduce all benchmarks and figures"):
python scripts\prepare_chart_data.py
blood run charts.main
```

Baseline implementations:

- [`benchmarks/python/linear_regression.py`](../../benchmarks/python/linear_regression.py)
- [`benchmarks/python/linear_regression_numpy.py`](../../benchmarks/python/linear_regression_numpy.py)
- [`benchmarks/c/linear_regression.c`](../../benchmarks/c/linear_regression.c)

## References

- T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*, 2nd ed., Springer, 2009, Ch. 3 (Linear Methods for Regression). DOI: <https://doi.org/10.1007/978-0-387-84858-7>.
- Blood language repository and documentation: <https://github.com/anomalyco/blood>.
