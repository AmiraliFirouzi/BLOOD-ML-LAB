# Report 1: Simple Linear Regression with Batch Gradient Descent

**Date:** 2026-12-28 · **Algorithm:** ordinary least squares with one feature · **Status:** complete (unit, comprehensive, and integration tests passing; benchmarked in Blood, C, Python, and NumPy)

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

Closed-form solution:

$$ w = \frac{n \sum x_i y_i - \sum x_i \sum y_i}{n \sum x_i^2 - (\sum x_i)^2}, \qquad b = \bar{y} - w \bar{x} $$

If all `x` values are equal, the denominator is zero and the slope is not identifiable; the closed-form fitter rejects that case with `FitError.Degenerate`.

## 3. Blood implementation

- Implementation: [`ml/linear_regression.blood`](../../ml/linear_regression.blood)
- Unit and comprehensive tests: [`ml/linear_regression_tests.blood`](../../ml/linear_regression_tests.blood)
- Integration test: [`tests/integration/linear_regression_pipeline_tests.blood`](../../tests/integration/linear_regression_pipeline_tests.blood)
- Blood benchmark: [`benchmarks/blood/linear_regression/main.blood`](../../benchmarks/blood/linear_regression/main.blood)

The gradient-descent core:

```blood
loop (epoch: u64 = 0, w: f64 = 0.0, b: f64 = 0.0) {
    if epoch == epochs {
        if !std.f64.is_finite(w) || !std.f64.is_finite(b) { fail .Overflow }
        break LinearRegression { w, b }
    }
    let gw: f64 = 0.0
    let gb: f64 = 0.0
    for p in data {
        let err = w * p.x + b - p.y
        gw += err * p.x
        gb += err
    }
    continue(epoch + 1, w - lr * gw / nf, b - lr * gb / nf)
}
```

Failures are modelled by a local enum: `Empty` for empty data, `BadOption` for zero epochs or a non-positive/non-finite learning rate, `Degenerate` for constant `x` in the closed form, and `Overflow` when parameters leave the finite `f64` range.

## 4. Verification

Ten tests are registered in [`docs/TESTS.md`](../TESTS.md):

- **Unit (6 tests):** exact recovery of `y = 2x + 1` with the closed form; agreement with hand-computed least squares (`w = 0.8`, `b = 1.5`); `mse` on a perfect fit and on the zero model; `Empty` on empty data; `BadOption` for invalid options; `Overflow` for a rate of `1e308`.
- **Comprehensive (3 tests):** convergence of gradient descent to the closed form on clean and noisy data with tolerance `1e-6`; constant `x` is `Degenerate` for the closed form while gradient descent still predicts the mean of `y`.
- **Integration (1 test):** full pipeline on 200 deterministic noisy points: 140/60 train/test split, fit with both methods on the training slice, agreement within `1e-6`, and evaluation on the test slice. Train `mse = 0.008978236324531342`, test `mse = 0.009142985041602781`; the generalization gap is about `0.000165`, below `0.001`.

All 10 tests pass natively and on `--engine vm`; `blood lint` reports 0 findings.

## 5. Benchmark protocol

The problem is identical in every language:

- `N = 100000` points, `epochs = 200`, learning rate `0.5`.
- Data: `x_i = i * 0.00002 - 1.0` and `y_i = 2 * x_i + 1.5` (no noise; exact solution `w = 2`, `b = 1.5`).
- Only the fit loop is timed. Dataset construction and the final `mse` are outside the clock.
- Each implementation runs 5 times; the table reports minimum, median, and mean. "Slowdown" is relative to the fastest median.
- All implementations are single-threaded release builds: `blood build ... --release` and `clang -O3`.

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

| Implementation | Min (ms) | Median (ms) | Mean (ms) | Slowdown | `w` | `b` | `mse` |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Blood 0.0.25 (`--release`) | 33.66 | 34.69 | 34.97 | 1.1x | `1.9999999999999996` | `1.5` | `7.857954410471296e-32` |
| C (clang 23.1.7, `-O3`) | 29.19 | 32.02 | 32.45 | 1.0x | `1.9999999999999996` | `1.5` | `7.857954410471296e-32` |
| Python + NumPy | 391.42 | 471.18 | 469.12 | 14.7x | `1.9999999999999996` | `1.5` | `7.857954410471296e-32` |
| Python (CPython 3.11) | 2276.37 | 2315.33 | 2341.52 | 72.3x | `1.9999999999999996` | `1.5` | `7.857954410471296e-32` |

**Run-to-run variance.** In the previous run on the same machine, the median was 29.44 ms for Blood and 29.74 ms for C (level within noise). In this run C was about 8% ahead. The correct reading is that Blood's native code is in the same performance class as C `-O3`, not that one is precisely a few percent faster.

Numerical parity holds: every implementation produced the same `w`, `b`, and `mse` (checked to within `1e-12` by `scripts/compare.py`), which means the floating-point evaluation order and rounding are identical.

## 7. Figures

Figure 1: a sample of 400 synthetic points and the fitted line, which lies on the true line `y = 2x + 1.5`.

![Linear regression fit on synthetic data](figures/linear_regression_fit.png)

Figure 2: mean squared error over 200 gradient-descent epochs (logarithmic vertical axis), decreasing from about 3.58 to `7.86e-32`.

![MSE per epoch](figures/linear_regression_loss.png)

Figure 3: median fit time across the four implementations (logarithmic horizontal axis, data from `results/tmp/compare_linear_regression.json`).

![Median fit time comparison](figures/linear_regression_timing.png)

## 8. Discussion

- **Blood performs at C level on this loop.** The first run had the two medians level (29.4 ms vs 29.7 ms); the second run put C about 8% ahead (32.0 ms vs 34.7 ms). That spread is within run-to-run noise on this machine. Straightforward Blood (`for` over a slice of structs) lowers to native code of the same class as `clang -O3`.
- **Numerical parity is exact.** The same `w`, `b`, and `mse` across all four implementations shows identical floating-point operation order and rounding.
- **The gap to Python is large, but not a general claim.** NumPy carries overhead for small operations and a 200-step Python loop, and pure Python interprets every point. On larger vectorized workloads NumPy and BLAS close the gap; later steps will measure that fairly.
- **Speed is not the only metric.** Build time, executable size, memory, and developer ergonomics will be added in later reports.

## 9. Limitations

- One Windows machine; the numbers do not generalize to Linux or other hardware.
- One dataset size and one algorithm on noiseless data. This is a micro-benchmark, not a general evaluation of the language.
- Single-threaded, no parallelization.
- Memory use and binary size are not measured yet.
- Five runs without a separate warm-up; session-to-session variation is a few percent and does not support precise ranking claims.
- The integration test uses a deterministic noisy dataset, but none of this replaces evaluation on a real dataset.

## 10. Reproducibility

```powershell
. .\scripts\env.ps1
blood check
blood test
blood test --engine vm
blood lint
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\compare.py linear_regression --runs 5
python scripts\plot_linear_regression.py
```

Baseline implementations:

- [`benchmarks/python/linear_regression.py`](../../benchmarks/python/linear_regression.py)
- [`benchmarks/python/linear_regression_numpy.py`](../../benchmarks/python/linear_regression_numpy.py)
- [`benchmarks/c/linear_regression.c`](../../benchmarks/c/linear_regression.c)

## References

- T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*, 2nd ed., Springer, 2009, Ch. 3 (Linear Methods for Regression). DOI: <https://doi.org/10.1007/978-0-387-84858-7>.
- Blood language repository and documentation: <https://github.com/anomalyco/blood>.
