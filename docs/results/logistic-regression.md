# Report 3: Binary Logistic Regression with Full-Batch Gradient Descent

**Date:** 2026-12-29 · **Algorithm:** binary logistic regression with two features · **Status:** complete (unit, comprehensive, and integration tests passing; benchmarked in Blood, C, Python, and NumPy)

## 1. Problem

The third algorithm is binary classification with a linear decision boundary. Each example has two features `(x1, x2)` and a boolean label `y`. The model estimates the probability of the positive class and predicts that class by the sign of the linear logit (`z >= 0`, which corresponds to probability at least 0.5 up to rounding). The parameters are learned by full-batch gradient descent on the average binary cross-entropy loss.

## 2. Mathematics

**Model.** With parameter vector `θ = (w1, w2, b)` and score `z = w1·x1 + w2·x2 + b`:

$$ p(y = 1 \mid x) = \sigma(z) = \frac{1}{1 + e^{-z}} $$

The decision rule is `predict(x) = true` when `z ≥ 0`. In exact arithmetic this is equivalent to `p ≥ 0.5` because `σ` is strictly increasing and `σ(0) = 0.5`; in `f64`, however, `σ(z)` can round to exactly `0.5` for tiny negative `z` (for example `z = -1e-17`), so the implementation uses the logit sign for prediction and does not claim `predict == (probability >= 0.5)` at machine-precision boundaries.

**Loss.** Average binary cross-entropy over `n` samples:

$$ L(\theta) = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \ln p_i + (1 - y_i) \ln(1 - p_i) \right] $$

where `y_i ∈ {0, 1}` and `p_i = σ(z_i)`.

**Gradient.** Differentiating with `σ'(z) = σ(z)(1 - σ(z))` gives:

$$ \frac{\partial L}{\partial w_1} = \frac{1}{n} \sum_i (p_i - y_i)\, x_{1i}, \qquad \frac{\partial L}{\partial w_2} = \frac{1}{n} \sum_i (p_i - y_i)\, x_{2i}, \qquad \frac{\partial L}{\partial b} = \frac{1}{n} \sum_i (p_i - y_i) $$

**Optimization.** `L` is convex in `θ`: its Hessian is `(1/n) Σ p_i(1 − p_i) [x_i; 1][x_i; 1]ᵀ`, a positive semi-definite matrix. Full-batch gradient descent with a small enough learning rate therefore converges to a global minimum. Unlike linear regression, logistic regression has no closed-form solution, so convergence and the gradient itself are checked by independent means (finite differences and known boundaries).

**Numerical stability.**

- `sigmoid(z)` branches on the sign of `z`: `1 / (1 + e^{−z})` for `z ≥ 0`, and `e^z / (1 + e^z)` for `z < 0`. The exponent argument is never positive, so `exp` cannot overflow (even for `|z| = 1000`).
- The cross-entropy per sample is evaluated as `y·softplus(−z) + (1−y)·softplus(z)`, where `softplus(z) = max(z, 0) + log1p(e^{−|z|})`. This is algebraically identical to `−[y ln σ(z) + (1−y) ln(1−σ(z))]`, avoids `ln(0)` for confident correct predictions, and preserves the small positive tail (`softplus(−100) ≈ 3.72e-44`) instead of rounding it to zero.
- All sums use compensated (Kahan) summation.

## 3. Blood implementation

- Implementation: [`ml/logistic_regression.blood`](../../ml/logistic_regression.blood)
- Unit and comprehensive tests: [`ml/logistic_regression_tests.blood`](../../ml/logistic_regression_tests.blood)
- Integration test: [`tests/integration/logistic_regression_pipeline_tests.blood`](../../tests/integration/logistic_regression_pipeline_tests.blood)
- Blood benchmark: [`benchmarks/blood/logistic_regression/main.blood`](../../benchmarks/blood/logistic_regression/main.blood)

Public API:

```text
ml.sigmoid(z: f64) -> f64 fails { LogisticError }
ml.batch_gradient(m: LogisticRegression, data: [Sample]) -> Gradient fails { LogisticError }
ml.fit_logistic_gradient_descent(data: [Sample], epochs: u64, lr: f64) -> LogisticRegression fails { LogisticError }
ml.LogisticRegression.probability(m, s: Sample) -> f64 fails { LogisticError }
ml.LogisticRegression.predict(m, s: Sample) -> bool fails { LogisticError }
ml.LogisticRegression.log_loss(m, data: [Sample]) -> f64 fails { LogisticError }
ml.LogisticRegression.accuracy(m, data: [Sample]) -> f64 fails { LogisticError }
```

Types: `Sample { x1, x2, label: bool }`, `LogisticRegression { w1, w2, b }`, `Gradient { w1, w2, b }`. Errors: `LogisticError.Empty`, `.BadOption`, `.NotFinite`.

Stable sigmoid and the gradient core:

```blood
pub fn sigmoid(z: f64) -> f64 fails { LogisticError } {
    if !std.f64.is_finite(z) { fail .NotFinite }
    if z >= 0.0 {
        1.0 / (1.0 + std.f64.exp(-z))
    } else {
        let e = std.f64.exp(z)
        e / (1.0 + e)
    }
}

for s in data {
    let p = m.probability(s)?
    let y: f64 = if s.label { 1.0 } else { 0.0 }
    let err = p - y
    // Kahan accumulation of err * s.x1, err * s.x2 and err (compensation terms c1, c2, cb)
    ...
}
```

`fit_logistic_gradient_descent` starts from `w1 = w2 = b = 0` and applies `θ ← θ − lr · batch_gradient(θ)` for each epoch. The name carries the `logistic_` prefix because the `ml` package already has `fit_gradient_descent` for linear regression.

## 4. Verification

This module has 15 tests (10 unit, 4 comprehensive, and 1 integration); the project now has **143 registered tests** ([`docs/TESTS.md`](../TESTS.md)).

- **Unit (10):** sigmoid at known values and symmetry `σ(z) + σ(−z) = 1`; stability at `z = ±1000` and refusal of `NaN`/`∞`; hand-computed gradients at the zero model `(−0.25, 0.5, 0)` and at a non-zero model; hand-computed probabilities, log loss (`0.5531960503709317`) and accuracy; the 0.5 tie rule; refusal of empty data, bad options (`epochs = 0`, zero/negative/NaN learning rate) and non-finite inputs or overflowing updates for every function; and log loss at `z = ±100` preserving the positive tail (`< 1e-40`) with logit-sign predictions at `z = −1e-17, 0, +1e-17` while probability rounds to `0.5`.
- **Comprehensive (4):**
  - *Finite-difference gradient check:* the analytic gradient `(0.03872425235684429, −0.04298837394353793, −0.1125449601414538)` agrees with the central difference of `log_loss` at `h = 1e-5` to better than `1e-6` in every component.
  - *Separable data:* after 300 epochs (lr 0.5) accuracy is `1.0`, loss `0.0025759088843933142`, with `w1 = 2.562839212805907` and `w2 = 2.562530783016317`; the zero-model loss equals `ln 2`.
  - *XOR ceiling:* on a five-point non-separable XOR set (one corner duplicated), the model reaches only accuracy `0.4` and loss `0.6490719764115097` after 1000 epochs: a single linear boundary cannot represent XOR, and the loss stays above 0.6.
  - *Constant labels:* with all labels true the model reaches accuracy `1.0` and loss `0.003500933441266875`, and every predicted probability exceeds 0.99 (the bias alone learns the base rate).
- **Integration (1):** on 300 deterministic overlapping points split 200 train / 100 holdout: after 100 epochs (lr 0.5) the fitted weights are `w1 = 2.564074731145848`, `w2 = 2.7183001793905857`, `b = 0.06718638617350453`; train loss `0.0858045475666086` with accuracy `0.975`; holdout loss `0.1202953970557777` with accuracy `0.96`; the generalization gap is `0.0345`.

All 143 project tests pass natively and on the VM engine; `blood lint` reports 0 findings.

## 5. Benchmark protocol

The protocol follows [docs/PROJECT.md](../PROJECT.md): identical data and formulas in every language, only the timed region inside the clock, at least five runs, release builds.

- `N = 20,000` samples. For `i = 0 … N−1`: `label = (i is even)`; two multiplicative hashes give uniform values `u1 = ((i · 2654435761) mod 2³²) / 2³²` and `u2 = (((i+1) · 2246822519) mod 2³²) / 2³²`; `x1 = c + (2u1 − 1)` and `x2 = c + (2u2 − 1)`, where `c = +0.75` for the positive class and `−0.75` for the negative class. The classes overlap, so the loss has a finite minimizer.
- `epochs = 100`, learning rate `0.5`.
- The timed region is the call to `fit_logistic_gradient_descent` only; dataset construction, final `log_loss` and `accuracy` are outside the clock.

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
| Blood 0.0.26 (`--release`) | 36.01 | 39.63 | 39.03 | 1.02x |
| C (clang 23.1.7, `-O3`) | 35.47 | 38.68 | 37.99 | 1.00x |
| Python + NumPy | 143.91 | 200.88 | 206.25 | 5.19x |
| Python (CPython 3.11) | 1211.81 | 1228.48 | 1283.02 | 31.76x |

Output values (all four implementations agree within `4.4e-16`; `scripts/compare.py` enforces `1e-12`):

| Quantity | Value | Max spread across implementations |
| --- | ---: | ---: |
| `w1` | `2.6130394602148606` | `4.4e-16` |
| `w2` | `2.6149071173912537` | `0` |
| `b` | `-0.00015336711231395792` | `2.1e-18` |
| `log_loss` | `0.10032318097221404` | `0` |
| `accuracy` | `0.9688` | `0` |

The largest spread is `4.4e-16` in `w1` (NumPy's vectorized summation order); `w2`, `log_loss`, and `accuracy` are bit-identical across all four languages, and `b` differs by at most `2.1e-18`.

## 7. Figures

Figure 1: the two overlapping classes and the fitted decision boundary `w1·x1 + w2·x2 + b = 0` (training accuracy 0.9688). The stride used for the scatter is odd so both alternating classes are represented.

![Decision boundary](figures/blood/logistic_regression_boundary.png)

Figure 2: average binary cross-entropy before each update over the 100 epochs.

![Training loss per epoch](figures/blood/logistic_regression_loss.png)

Figure 3: median fit time per implementation (logarithmic horizontal axis, from `results/tmp/compare_logistic_regression.json`).

![Median fit time comparison](figures/blood/logistic_regression_timing.png)

Figure 4: average cross-entropy per epoch for all four implementations (`--history` mode, epochs 0–100, loss before each update and after the last), rendered in Blood with hemocharts on a logarithmic vertical axis. The four curves coincide; the initial loss is `ln 2 = 0.6931`.

![Per-language cross-entropy history](figures/blood/logistic_regression_history.png)

Figure 5: maximum relative difference across the four implementations at each epoch, scaled by `10^16` (linear vertical axis; `0` means all four values are identical). The largest absolute spread is `1.11e-16` at epoch 0 and the largest relative spread is `2.71e-16` at epoch 93 (at most 2 units in the last place); the final loss is identical, and the three non-NumPy implementations differ from each other at only five epochs.

![Per-epoch parity of the four implementations](figures/blood/logistic_regression_history_parity.png)

Figure 6: run-to-run timing distribution (each timed sample divided by that implementation's median). Blood's samples span `0.909x-1.025x` its median (39.63 ms), C's `0.917x-1.047x` (38.68 ms), NumPy's `0.716x-1.403x` (200.88 ms), and pure Python's `0.986x-1.164x` (1228.48 ms).

![Run-to-run timing distribution](figures/blood/runtime_logistic_regression.png)

Figures 1–3 and 6 are drawn by `scripts/plot_logistic_regression.py` with matplotlib 3.11.2; Figures 4–5 are rendered in Blood by the `charts` package with hemocharts 0.1.0 (commit `82cee46`, MIT, pinned in `package.lock`). The cross-algorithm summary chart is in the [README](../../README.md).

## 8. Discussion

- **Blood is 1.02x slower than C here** (39.63 ms vs 38.68 ms). The benchmark is dominated by one `exp` per sample per epoch and by Kahan dependency chains. This is a similar small gap to Report 2 (Blood 1.18x slower than C) and Report 1 (1.05x slower than C); C's `-O3` output remains the native ceiling, and Blood stays in the same order of magnitude.
- **NumPy is 5.19x slower than C and 5.07x slower than Blood on this workload** (200.88 ms). Each epoch launches several separate vector operations (exp, division, two dot products, a mean) over only 20,000 elements from Python, so dispatch and memory traffic dominate. With a much larger `N` this overhead would amortize; that is a hypothesis for a later experiment, not a claim made here.
- **Pure Python is 31.8x slower than C** (1228.48 ms), and all four implementations agree to `4.4e-16` at the final point, including across NumPy's different summation order. The new history check strengthens this: at every one of the 101 epochs the relative spread is at most `2.71e-16` (Figure 5), though NumPy's vectorized summation differs from the Kahan/sequential sum at 38 epochs by one or two last-place units, and C and pure Python differ from Blood at five epochs.
- **The first three benchmarks tell one story.** Report 1 (many small per-epoch loops) had NumPy 12.5x behind Blood; Report 2 (large one-shot reductions) had NumPy ahead of Blood and level with C; Report 3 (a medium-sized iterative loop with `exp`) puts NumPy 5.19x behind C and between Blood and pure Python. Single micro-benchmarks rank languages differently depending on the workload shape; the cross-algorithm chart in the [README](../../README.md) summarizes all nine benchmarks.

## 9. Limitations

- One Windows machine; results do not generalize to other hardware or operating systems.
- Synthetic overlapping uniform clusters generated from two multiplicative linear congruential hashes, not a real classification dataset; no feature scaling or regularization is studied. The hash pair has a one-dimensional lattice structure modulo `2^32`; it is deterministic and sufficient for these broad overlapping clusters, but replacing it with the `hash32` mixer is tracked as future work (`LOG-04` in the backlog).
- Fixed hyperparameters (`epochs = 100`, `lr = 0.5`) chosen for stable convergence; no learning-rate sweep is reported. Separable data (not the benchmark data) would make the weights grow without bound, as usual for unregularized logistic regression.
- Five runs without a separate warm-up; run-to-run variance is a few percent, with individual outliers visible in Figure 6.
- History curves are single untimed runs of the four implementations, not repeated measurements; they check trajectory shape and parity, not speed.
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
python scripts\compare.py logistic_regression --runs 5
python scripts\plot_logistic_regression.py
# after compare.py has been run for all nine benchmarks (see docs/SETUP.md, "Reproduce all benchmarks and figures"):
python scripts\prepare_chart_data.py
blood run charts.main
```

Baseline implementations:

- [`benchmarks/blood/logistic_regression/main.blood`](../../benchmarks/blood/logistic_regression/main.blood)
- [`benchmarks/python/logistic_regression.py`](../../benchmarks/python/logistic_regression.py)
- [`benchmarks/python/logistic_regression_numpy.py`](../../benchmarks/python/logistic_regression_numpy.py)
- [`benchmarks/c/logistic_regression.c`](../../benchmarks/c/logistic_regression.c)

## References

- T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*, 2nd ed., Springer, 2009, Section 4.4 (Logistic Regression, p. 119) and Section 4.4.1 (Fitting Logistic Regression Models, p. 120). DOI: <https://doi.org/10.1007/978-0-387-84858-7>.
- C. M. Bishop, *Pattern Recognition and Machine Learning*, Springer, 2006, Section 4.3 (Probabilistic Discriminative Models, p. 203) and Section 4.3.2 (Logistic regression, p. 205). <https://link.springer.com/book/9780387310732>.
- J. Nocedal and S. J. Wright, *Numerical Optimization*, 2nd ed., Springer, 2006 (unconstrained optimization and gradient methods). DOI: <https://doi.org/10.1007/978-0-387-40065-5>.
- W. Kahan, "Pracniques: Further Remarks on Reducing Truncation Errors," *Communications of the ACM* 8(1), 1965, p. 40. DOI: <https://doi.org/10.1145/363707.363723>.
