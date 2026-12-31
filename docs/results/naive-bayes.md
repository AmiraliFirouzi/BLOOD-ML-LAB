# Report 7: Gaussian Naive Bayes Classification

**Date:** 2026-12-30 · **Algorithm:** binary Gaussian naive Bayes with two numeric features, diagonal class-conditional variances, Kahan two-pass fitting, and a variance floor · **Status:** complete (unit, comprehensive, and integration tests passing; benchmarked in Blood, C, Python, and NumPy)

## 1. Problem

The seventh algorithm is a probabilistic generative classifier. For a binary label `y` and two features `x = (x1, x2)`, it models each class conditional density as a product of two univariate Gaussians, multiplies by the empirical class prior, and predicts the class with the larger joint score. The product form is the naive Bayes conditional-independence assumption (Hastie et al. 2009, Section 6.6.3, equation (6.26); Bishop 2006, Section 8.2.2); Gaussian class conditionals make each covariance matrix diagonal (Bishop 2006, p. 381). A user-supplied positive `variance_floor` clamps every estimated variance below, keeping zero-variance classes finite.

## 2. Mathematics

**Model.** For class `c` in {false, true}, with training count `n_c`, class prior, feature means, and diagonal variances:

$$ \hat{\pi}_c = \frac{n_c}{n}, \qquad
\hat{\mu}_{cj} = \frac{1}{n_c}\sum_{i:y_i=c} x_{ij}, \qquad
\hat{\sigma}^2_{cj} = \max\!\left(\epsilon,\; \frac{1}{n_c}\sum_{i:y_i=c}(x_{ij}-\hat{\mu}_{cj})^2\right), $$

where `ε = variance_floor > 0`. The Gaussian log density and joint log score are

$$ \log p(x_j \mid c) = -\frac{1}{2}\left[\ln(2\pi\hat{\sigma}^2_{cj}) + \frac{(x_j-\hat{\mu}_{cj})^2}{\hat{\sigma}^2_{cj}}\right], \qquad
L_c(x) = \ln\hat{\pi}_c + \sum_{j=1}^{2}\log p(x_j \mid c). $$

The naive Bayes product is `p(x | c) = p(x1 | c) · p(x2 | c)`, following equation (6.26) of Hastie et al. (2009). The posterior odds of the true class are `exp(L_true - L_false)` (the logit decomposition is equation (6.27) there). The implementation computes

$$ P(y=\text{true}\mid x) = \frac{1}{1+e^{-(L_{\text{true}}-L_{\text{false}})}} $$

with the usual sign branch so neither exponential can overflow for finite scores, and predicts `true` when `L_true >= L_false` (an exact tie predicts `true`; the log-score sign is authoritative because the sigmoid probability can round to `0.5` for tiny negative score differences). When the class variances are unequal the quadratic terms do not cancel and the decision boundary is quadratic; when they are shared, the boundary is linear. For the benchmark's equal isotropic variances and symmetric priors it is the line `x1 + x2 = 0`.

**Log loss.** For evaluation on labelled data,

$$ \mathrm{LogLoss} = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i\ln p_i + (1-y_i)\ln(1-p_i)\right]
= \frac{1}{n}\sum_{i=1}^{n}\left[\ln\!\left(e^{L_{\text{false}}(x_i)}+e^{L_{\text{true}}(x_i)}\right)-L_{y_i}(x_i)\right], $$

evaluated stably without cancellation: with `hi = max(L_false, L_true)`, `lo = min(L_false, L_true)`, `chosen = L_label`, and `tail = log1p(exp(lo - hi))`, the loss is `tail` when `chosen == hi` and `(hi - chosen) + tail` otherwise. This avoids `(hi + tail) - hi` rounding to zero when `hi` is a large negative finite log joint. Means, variances, and average losses use compensated (Kahan) summation.

**Maximum likelihood and variance floor.** With both classes present, the fitted means and population variances (denominator `n_c`) are the Gaussian maximum-likelihood estimates for diagonal covariances. The floor bounds the likelihood from below at zero-variance features; it does not change the fitted means or priors. Constant class-conditional feature values are detected by exact equality before the variance is computed, so repeated non-exact values such as `0.1` have raw variance exactly zero and are clamped to the requested floor. Without a floor, a feature constant within a class would divide by zero. Both classes must be represented; otherwise the fit fails with `OneClass`. A smoothing prior (Laplace) over class counts is not used, so priors are the raw empirical proportions.

**Scope and complexity.** Fitting makes two passes over the data (`O(n·d)` for `d = 2` features): one for class counts and means, one for squared deviations. It stores `O(d)` model parameters plus two fixed-shape classes; prediction is `O(d)` per sample. The benchmark data are deliberately generated from class-conditional independent features so that the naive Bayes assumptions hold and the analytic Bayes accuracy is known; Domingos and Pazzani (1997) show that even when independence is violated, the classifier can remain optimal under zero-one loss, although its probability estimates need not be calibrated.

## 3. Blood implementation

- Implementation: [`ml/naive_bayes.blood`](../../ml/naive_bayes.blood)
- Unit and comprehensive tests: [`ml/naive_bayes_tests.blood`](../../ml/naive_bayes_tests.blood)
- Integration test: [`tests/integration/naive_bayes_pipeline_tests.blood`](../../tests/integration/naive_bayes_pipeline_tests.blood)
- Blood benchmark: [`benchmarks/blood/naive_bayes/main.blood`](../../benchmarks/blood/naive_bayes/main.blood)

Public API:

```text
ml.fit_naive_bayes(data: [Sample], variance_floor: f64) -> NaiveBayes fails { NaiveBayesError }
m.predict(s: Sample) -> bool fails { NaiveBayesError }             // method on NaiveBayes
m.probability(s: Sample) -> f64 fails { NaiveBayesError }          // P(true | x)
m.log_loss(data: [Sample]) -> f64 fails { NaiveBayesError }
m.accuracy(data: [Sample]) -> f64 fails { NaiveBayesError }
```

`NaiveBayes` exposes `class_false` and `class_true` (`GaussianClass` with `prior`, `mean1`, `mean2`, `var1`, `var2`), `count_false`, `count_true`, and `variance_floor`. `NaiveBayesError` has `Empty`, `OneClass`, `BadOption`, `NotFinite`, and `Overflow`. `fit_naive_bayes` validates in the order Empty, BadOption, NotFinite, OneClass; non-finite fitted moments, log scores, or losses fail with `Overflow`. `predict` and `probability` refuse non-finite query features with `NotFinite`; `accuracy` and `log_loss` refuse empty slices with `Empty`.

Core of the Gaussian log score and stable posterior branch:

```blood
priv fn gaussian_log_density(x: f64, mean: f64, var: f64) -> f64 {
    let d = x - mean
    -0.5 * (std.f64.ln(2.0 * std.f64.PI * var) + (d * d) / var)
}

priv fn posterior_true(lt: f64, lf: f64) -> f64 {
    if lt >= lf {
        let e = std.f64.exp(lf - lt)
        1.0 / (1.0 + e)
    } else {
        let e = std.f64.exp(lt - lf)
        e / (1.0 + e)
    }
}
```

Fitting computes each class's means with Kahan sums, then accumulates squared deviations around those means in a second Kahan pass. Exact all-equal class features set the raw variance to zero before clamping; otherwise the raw variance is `sum_sq / n_c` and the stored variance is `max(raw_variance, variance_floor)`.

## 4. Verification

This module has 18 tests: 13 unit, 4 comprehensive, and 1 integration. The project now has **144 registered tests** ([`docs/TESTS.md`](../TESTS.md)): 95 unit, 40 comprehensive, and 9 integration.

- **Unit (13):**
  - hand-computed class parameters on four false and four true points: counts `4`/`4`, priors `0.5`/`0.5`, false mean `(1, 1)`, true mean `(11, 2)`, and all four variances `1.0`;
  - `variance_floor = 0.25` and `1.5` clamp zero-variance repeated points to exactly the floor while keeping the means;
  - symmetric Gaussian data: the origin has posterior `0.5` and predicts `true` (tie rule), the two mirrored queries have probabilities summing to `1`, and far points on each side have the expected class;
  - identical class distributions give posterior `0.5` everywhere, accuracy `0.5`, and log loss exactly `ln 2` for any labels;
  - unequal class variances (both classes mean `(0,0)`, variances `0.5` vs `2.0`): the narrow class wins near the origin and the wide class wins at `(3,0)`, `(0,3)`, and `(-3,0)`, demonstrating the quadratic discriminant;
  - `fit_naive_bayes` refuses empty input (`Empty`), zero/negative/NaN/infinite variance floor (`BadOption`), one-class data (`OneClass`), non-finite features (`NotFinite`), and overflowing sums or squared deviations (`Overflow`);
  - `predict`, `probability`, `accuracy`, and `log_loss` refuse empty slices (`Empty`), NaN/infinite samples (`NotFinite`), and a far query whose Gaussian density overflows a `1e-300` floor (`Overflow`);
  - separated duplicated clusters (`(-2,-2)` vs `(2,2)`, floor `1.0`) give training accuracy `1.0` and average log loss below `1e-5`;
  - accuracy and log loss agree with direct `probability` calculations on 50 deterministic queries to `1e-12`, and `predict` matches `probability >= 0.5` on these non-boundary queries (the log-score sign is authoritative near `0.5`);
  - non-exact constant features (`0.1`, `0.2`) are clamped exactly to floors `1e-100`, `1e-6`, and `2.0`, while a mixed constant/varying feature keeps its real variance `1.0`;
  - extreme finite log joints near `-1e308` return `ln 2` without cancellation, a one-ulp score difference with probability rounding to `0.5` still predicts `false` by the score sign, and malformed models (zero variance/prior, NaN mean, zero floor) are refused with `BadOption`/`NotFinite`.
- **Comprehensive (4):**
  - *Reference Gaussian dataset:* on 400 training and 100 holdout points from the deterministic generator, counts `200`/`200`, means `(-0.8237788408310734, -0.8175175512136775)` / `(1.148500522026734, 1.1492070440159297)`, variances `(1.4221334828329748, 1.7451058886844928)` / `(1.4162590836029196, 1.7435189439249041)`, train accuracy `0.865`, holdout accuracy `0.88`, log losses `0.3193337484897338` / `0.26349859514059665`, and 54 holdout positives are all pinned (tolerance `1e-12`), with holdout accuracy within `0.04` of the analytic Bayes accuracy `0.8710504823538303`;
  - *Variance-floor sweep:* floors `1e-6`, `2.0`, and `8.0` keep holdout accuracy `0.88` and the 54 positive predictions, while log losses increase from `0.26349859514059665` to `0.2761158243381587` and `0.48849347248935915`; the fitted variances are exactly the floor when it dominates;
  - *Order invariance:* reversing 200 training points preserves all model parameters within `1e-12`, all holdout predictions, accuracy, and log loss within `1e-12`;
  - *Degenerate variances:* zero-variance classes with floors `1e-100` and `2.0` keep probabilities finite in `[0, 1]`, predict the midpoint as a `0.5` tie (`true`), and return finite non-negative log loss.
- **Integration (1):** on 400 deterministic training points and 200 holdout points, `fit_naive_bayes(train, 1e-6)` returns 200 samples per class, priors `0.5`, the fitted means/variances pinned above, train accuracy `0.865` with log loss `0.3193337484897338`, and holdout accuracy `0.875` with log loss `0.3057773593853605` and 103 positive predictions; holdout accuracy is above `0.80`, above the majority baseline `0.5`, and within `0.05` of the analytic Bayes accuracy `0.8710504823538303`; `predict` matches `probability >= 0.5` on all 200 holdout points (away from the rounding boundary).

All 144 project tests pass natively and on the VM engine; `blood lint` reports 0 findings.

## 5. Benchmark protocol

The protocol follows [docs/PROJECT.md](../PROJECT.md): identical data, estimator, floor, and evaluation rules in every language; only the fit is timed; release builds; 20 timed repetitions after 2 untimed warm-ups in one randomized/interleaved invocation (order seed, per-repetition order/timeline, Student-t 95% CIs, paired bootstrap intervals, and drift diagnostics are in the JSON/report).

- `200,000` training points (indices `0..199999`) and `50,000` test points (indices `200000..249999`), with balanced labels `label = (i is even)`. Each point is generated deterministically from the integer mixer `hash32`: for feature `j` and `k = 0..11`, `u_k = hash32(i + offset_{j,k}) / 2^32` with `offset_{1,k} = 101k + 17` and `offset_{2,k} = 100003 + 101k + 17`; `z = sum_k u_k - 6` (an Irwin-Hall standardized variable with mean `0` and variance `1`); `x1 = center + 1.25 z1`, `x2 = center + 1.25 z2` with `center = +1` for true and `-1` for false. Generation uses only arithmetic, so all four languages see identical data without transcendental functions.
- `variance_floor = 1e-6`. The timed region is `fit_naive_bayes` only; prediction, accuracy, log loss, and printing are outside the clock.
- Output fields checked for parity: counts, priors, four means, four variances, train/test accuracy, test log loss, and predicted positives (16 fields, tolerance `1e-12`).
- `--sweep` is an untimed mode printing `floor,train_accuracy,test_accuracy,test_log_loss,predicted_true` for the ten floors `0.25, 1, 2, 4, 8, 12, 16, 24, 32, 64`.

The analytic Bayes accuracy for the generating distribution (equal priors, centers `±(1,1)`, shared isotropic standard deviation `1.25`) is `Φ(√2 / 1.25) = 0.8710504823538303`, where `Φ` is the standard normal CDF. The benchmark data are finite-sample deterministic draws around that distribution (the realized class-conditional correlations are below `0.004` in the training slice), so this is a close theoretical reference rather than an exact finite-sample identity.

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

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `test_accuracy` | `test_log_loss` | `predicted_true` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.28 (--release) | 1.09 | 1.15 | 1.21 | 1.38 | 0.23 | 1.30 | 0.25 | [1.19, 1.42] | 1.02x | 0.86836 | 0.30228003407398363 | 24978 |
| C (clang 23.1.7, -O3) | 1.05 | 1.13 | 1.19 | 1.33 | 0.21 | 1.27 | 0.25 | [1.16, 1.39] | 1.00x | 0.86836 | 0.30228003407398363 | 24978 |
| Python + NumPy | 9.15 | 10.34 | 11.22 | 13.33 | 2.99 | 12.09 | 2.61 | [10.87, 13.32] | 9.43x | 0.86836 | 0.30228003407398363 | 24978 |
| Python (CPython 3.11) | 134.59 | 139.25 | 149.17 | 157.28 | 18.04 | 154.74 | 26.79 | [142.20, 167.28] | 125.32x | 0.86836 | 0.30228003407398363 | 24978 |

Output values (all 16 fields are identical across the four implementations; maximum spread `0`):

| Quantity | Value |
| --- | ---: |
| `count_false`, `count_true` | `100000`, `100000` |
| `prior_false`, `prior_true` | `0.5`, `0.5` |
| `mean_false_x1`, `mean_false_x2` | `-0.9912329059602256`, `-0.9876288173115754` |
| `mean_true_x1`, `mean_true_x2` | `1.0088912246675057`, `1.0121662480701372` |
| `var_false_x1`, `var_false_x2` | `1.572829097380307`, `1.5748090990883394` |
| `var_true_x1`, `var_true_x2` | `1.5713978217985476`, `1.5729669827234414` |
| `train_accuracy` | `0.86899` |
| `test_accuracy` | `0.86836` |
| `test_log_loss` | `0.30228003407398363` |
| `predicted_true` | `24978` |

The fitted means are close to the true centers `(±1, ±1)` and the fitted variances are close to `1.25² = 1.5625`. The holdout accuracy `0.86836` is within `0.0027` of the analytic Bayes accuracy `0.87105`; the test log loss is `0.3023` nats.

The untimed variance-floor sweep agrees across all four implementations: training/test accuracies and predicted positives are identical, and the maximum test log-loss spread is `1.11e-16`:

| `variance_floor` | Train accuracy | Holdout accuracy | Holdout log loss | Predicted true |
| ---: | ---: | ---: | ---: | ---: |
| 0.25 | `0.86899` | `0.86836` | `0.30228003407398363` | `24978` |
| 1 | `0.86899` | `0.86836` | `0.30228003407398363` | `24978` |
| 2 | `0.86904` | `0.86844` | `0.3090173648208193` | `24980` |
| 4 | `0.86904` | `0.86844` | `0.3881548501482854` | `24980` |
| 8 | `0.86904` | `0.86844` | `0.4968650283987795` | `24980` |
| 12 | `0.86904` | `0.86844` | `0.5508789968359324` | `24980` |
| 16 | `0.86904` | `0.86844` | `0.5819792479594208` | `24980` |
| 24 | `0.86904` | `0.86844` | `0.6159945945389745` | `24980` |
| 32 | `0.86904` | `0.86844` | `0.6341292278167747` | `24980` |
| 64 | `0.86904` | `0.86844` | `0.6627675019631909` | `24980` |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_naive_bayes.json`). Maximum absolute first-half/second-half median drift is `1.9%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.28 (--release) median `1.21 ms` (IQR `0.23`, 95% t-CI `[1.19, 1.42]`, samples `0.898x–1.739x` its median); C (clang 23.1.7, -O3) median `1.19 ms` (IQR `0.21`, 95% t-CI `[1.16, 1.39]`, samples `0.884x–1.809x` its median); Python + NumPy median `11.22 ms` (IQR `2.99`, 95% t-CI `[10.87, 13.32]`, samples `0.815x–1.770x` its median); Python (CPython 3.11) median `149.17 ms` (IQR `18.04`, 95% t-CI `[142.20, 167.28]`, samples `0.902x–1.710x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`C (clang 23.1.7, -O3)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.28 (--release) `1.04x [0.93, 1.09]`; C (clang 23.1.7, -O3) `1.00x [1.00, 1.00]`; Python + NumPy `9.10x [8.57, 10.50]`; Python (CPython 3.11) `127.63x [112.54, 135.68]`.

## Large-Input Precision Run

The standard 200k/50k fit takes only about a millisecond in native code. A supplementary randomized/interleaved 20-repetition run after 2 warm-ups uses 10,000,000 training points and 250,000 holdout points (`--large`) for Blood, C, and NumPy so the native timed region is tens of milliseconds. Pure Python is omitted from this large track because its standard-size fit is already about 160 ms and its Python-level data generator dominates wall time. The 16 parity fields (counts, priors, means, variances, accuracies, log loss, positive count) all agree within the `1e-12` gate.

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `test_accuracy` | `test_log_loss` | `predicted_true` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.28 (--release) | 53.07 | 53.45 | 54.52 | 64.03 | 10.58 | 59.88 | 9.68 | [55.35, 64.41] | 1.07x | 0.870772 | 0.29789537817790784 | 125251 |
| C (clang 23.1.7, -O3) | 48.66 | 49.69 | 50.94 | 54.25 | 4.55 | 53.00 | 5.46 | [50.45, 55.56] | 1.00x | 0.870772 | 0.29789537817790784 | 125251 |
| Python + NumPy | 435.64 | 446.14 | 473.84 | 510.03 | 63.89 | 503.11 | 95.69 | [458.32, 547.89] | 9.30x | 0.870772 | 0.2978953781779079 | 125251 |

Medians: Blood `54.52 ms` (IQR `10.58`, 95% t-CI `[55.35, 64.41]`), C `50.94 ms` (IQR `4.55`, 95% t-CI `[50.45, 55.56]`), NumPy `473.84 ms` (IQR `63.89`, 95% t-CI `[458.32, 547.89]`). Blood/C = `1.07x`, NumPy/C = `9.30x`. Paired bootstrap median ratios vs fastest (`C (clang 23.1.7, -O3)`): Blood `1.09x [1.07, 1.11]`, NumPy `9.12x [9.01, 9.42]` (stored in JSON). All parity fields pass the `1e-12` absolute/relative gate on every one of the 20 runs. Design: randomized/interleaved order (seed `20261230`), max drift `15.0%` (no warning).

## 7. Figures

Figure 1: posterior probability of the true class and decision regions of the fitted model (200,000 training points, variance floor `1e-6`) on a `241 × 241` grid over `[-4.5, 4.5]²`. Class 0 (grey) and class 1 (red) training samples are shown every 21st index; the posterior `0.5` contour coincides with the diagonal Bayes boundary `x1 + x2 = 0`; holdout accuracy is `0.8684`.

![Gaussian naive Bayes decision regions](figures/blood/naive_bayes_boundary.png)

Figure 2: holdout log loss as the variance floor grows from `0.25` to `64` on the benchmark data. Because the priors and class means remain symmetric and every variance is clamped to the same isotropic floor once it dominates, the decision boundary and accuracy barely move (`0.86836` to `0.86844`), while the predicted probabilities become over-smoothed and log loss rises from `0.3023` to `0.6628`.

![Holdout log loss vs variance floor](figures/blood/naive_bayes_floor.png)

Figure 3: median fit time per implementation (logarithmic horizontal axis, from `results/tmp/compare_naive_bayes.json`).

![Median fit time comparison](figures/blood/naive_bayes_timing.png)

Figure 4: holdout log loss by variance floor for the four implementations, rendered in Blood with hemocharts (`--sweep` mode). The four curves coincide within `1.11e-16` at every floor.

![Variance floor sweep for all implementations](figures/blood/naive_bayes_sweep.png)

Figure 5: run-to-run timing distribution (each timed sample divided by that implementation's median; `1.0` = median). Normalized sample ranges: Blood `0.898x–1.739x`, C `0.884x–1.809x`, NumPy `0.815x–1.770x`, Python `0.902x–1.710x`. Order seed `20261230`, max first/second-half drift `1.9%` (no warning); raw samples and the per-repetition timeline are in `results/tmp/compare_naive_bayes.json`.

![Run-to-run timing distribution](figures/blood/runtime_naive_bayes.png)

Figures 1–3 are drawn by `scripts/plot_naive_bayes.py` with matplotlib 3.11.2; Figures 4–5 are rendered in Blood by the `charts` package with hemocharts 0.1.0 (commit `82cee46`, MIT, pinned in `package.lock`). The cross-algorithm summary chart in the [README](../../README.md) now includes Gaussian naive Bayes as its seventh benchmark.

## 8. Discussion

- **Blood and C are in the same performance class at the standard size (`1.21 ms` vs `1.19 ms`; paired Blood/C ratio `1.04x [0.93, 1.09]`, stored in JSON).** Both fit in two tight linear passes over 200,000 samples with Kahan accumulation; `clang -O3` and native Blood both keep the working set small and stay within run-to-run noise. In the 10M-point precision run, Blood is `54.52 ms` (IQR `10.58`, 95% t-CI `[55.35, 64.41]`) and C `50.94 ms` (IQR `4.55`, 95% t-CI `[50.45, 55.56]`), a `1.07x` ratio; neither ordering at the standard size is a stable claim.
- **NumPy is `9.43x` slower than the fastest median (`11.22 ms` vs C `1.19 ms`), and pure Python is `125.32x` slower (`149.17 ms`).** Unlike k-means, the NumPy baseline vectorizes the per-class masks and reductions, so the interpreter only handles set-up and a handful of array operations; its residual overhead is Python/NumPy dispatch and temporary arrays rather than arithmetic. Pure Python executes the two passes and 50,000-sample evaluation in the interpreter.
- **The fitted model recovers the generating distribution.** With 100,000 training points per class, the fitted means (`~±1`) and variances (`~1.57`) are close to the true means `(±1, ±1)` and variance `1.5625`; holdout accuracy `0.86836` is within `0.0027` of the Bayes rate `0.87105`. This is expected because the synthetic features are conditionally independent by construction, so the naive Bayes independence assumption holds.
- **The variance floor is a calibration knob here, not an accuracy knob.** Because the benchmark is symmetric with equal priors and equal true variances, an isotropic floor that dominates keeps the boundary at `x1 + x2 = 0`; predictions change only for a few points where the original class variances differed, while log loss worsens monotonically as probabilities become over-smoothed. On asymmetric data or unequal class variances the floor can also shift or reshape the quadratic boundary, as exercised by the unequal-variance unit test and the degenerate-class comprehensive test.
- **Numerical parity is strong but not bitwise at every intermediate step.** The 16 final benchmark fields match across all four implementations with spread `0`, and across the ten-floor sweep only test log loss shows rounding differences up to `1.11e-16` (NumPy's vectorized reduction order vs the sequential Kahan loops in Blood/C/Python). Discrete predictions and accuracies are identical everywhere.
- **Naive Bayes assumptions matter for probabilities.** Domingos and Pazzani (1997) show that the classifier can remain optimal under zero-one loss even when features are dependent, but its probability estimates are then biased; on correlated data the log-loss and probability outputs should not be read as calibrated posterior probabilities.

## 9. Limitations

- Two numeric features and binary labels only; categorical features, missing values, class weights, prior smoothing, full covariance matrices, and more than two classes are not implemented.
- The variance floor is a fixed hyperparameter chosen a priori (`1e-6` for the timed run); the sweep explores ten values only, and no cross-validation or prior smoothing is used.
- The benchmark data are synthetic and deliberately satisfy the model assumptions (independent, nearly Gaussian features with shared variance). The separate [real-data study](real-data.md) exercises correlated features on WDBC and Ionosphere (as a two-PC pipeline pilot without calibration analysis), while this report remains a synthetic micro-benchmark.
- One Windows machine; the standard-size native fit region is close to a millisecond, so the report adds the 20-run large-input precision section above, while run-to-run dispersion is reported with 20 randomized/interleaved repetitions after 2 warm-ups (Figure 5). Compile time, binary size, peak RSS, and platform differences are in the [system analysis](system-analysis.md).
- The NumPy baseline is an exact-parity implementation with Python-driven set-up and array reductions, not a claim about NumPy's ceiling for Gaussian mixture fitting.

## 10. Reproducibility

```powershell
. .\scripts\env.ps1
blood pkg fetch
blood check
blood test ml tests/integration
blood test ml tests/integration --engine vm
blood lint
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\compare.py naive_bayes --runs 20 --warmups 2
python scripts\plot_naive_bayes.py
# after compare.py has been run for all nine benchmarks (see docs/SETUP.md, "Reproduce all benchmarks and figures"):
python scripts\prepare_chart_data.py
blood run charts.main
```

Baseline implementations:

- [`benchmarks/blood/naive_bayes/main.blood`](../../benchmarks/blood/naive_bayes/main.blood)
- [`benchmarks/python/naive_bayes.py`](../../benchmarks/python/naive_bayes.py)
- [`benchmarks/python/naive_bayes_numpy.py`](../../benchmarks/python/naive_bayes_numpy.py)
- [`benchmarks/c/naive_bayes.c`](../../benchmarks/c/naive_bayes.c)

## References

- T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*, 2nd ed., Springer, 2009: Section 6.6.3 (The Naive Bayes Classifier, pp. 210–212), equations (6.26)–(6.27), DOI: <https://doi.org/10.1007/978-0-387-84858-7>.
- C. M. Bishop, *Pattern Recognition and Machine Learning*, Springer, 2006: Section 4.2.1 (Continuous inputs, pp. 198–200) and Section 8.2.2 (D-separation, p. 381, naively independent features and diagonal Gaussian class conditionals), DOI: <https://doi.org/10.1007/978-0-387-45528-0>.
- P. Domingos and M. Pazzani, "On the Optimality of the Simple Bayesian Classifier under Zero-One Loss," *Machine Learning* 29, 1997, pp. 103–130. DOI: <https://doi.org/10.1023/A:1007413511361>.
- W. Kahan, "Pracniques: Further Remarks on Reducing Truncation Errors," *Communications of the ACM* 8(1), 1965, p. 40. DOI: <https://doi.org/10.1145/363707.363723>.
- Blood language repository and documentation: <https://github.com/anomalyco/blood>.
