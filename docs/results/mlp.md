# Report 9: Two-Layer Multilayer Perceptron with Backpropagation

**Date:** 2026-12-30 · **Algorithm:** two-layer MLP (2 inputs → 4 sigmoid hidden units → 1 sigmoid output) trained by full-batch backpropagation on binary cross-entropy · **Status:** complete (unit, comprehensive, and integration tests passing; benchmarked in Blood, C, Python, and NumPy)

## 1. Problem

The ninth algorithm is a small feed-forward neural network for binary classification on an XOR-like four-cluster dataset. Each input `x = (x1, x2)` passes through one hidden layer of sigmoid units and a sigmoid output, and all weights are learned from scratch by backpropagation of the average binary cross-entropy loss. The hidden layer is essential: the four cluster centres alternate labels in a pattern that no single linear threshold can separate.

## 2. Mathematics

**Network.** With `M` hidden units (`M = 4` in the benchmark and tests), hidden index `j = 1..M`, and logistic sigmoid `σ(t) = 1 / (1 + e^{-t})`, the forward pass is

$$ a_j = w^{(1)}_{j1} x_1 + w^{(1)}_{j2} x_2 + b^{(1)}_j, \qquad h_j = \sigma(a_j), $$

$$ z = b^{(2)} + \sum_{j=1}^{M} w^{(2)}_j h_j, \qquad p = \sigma(z). $$

This is the single-hidden-layer feed-forward model of Bishop (2006, Section 5.1, pp. 227–234) and Hastie et al. (2009, Section 11.3, pp. 392–395), specialized to two inputs, one hidden layer, a logistic hidden activation, and one logistic output.

**Loss.** For labelled data `{(x_i, y_i)}_{i=1}^n` with `y_i ∈ {0, 1}` and logit `z_i`, the objective is average binary cross-entropy:

$$ L = \frac{1}{n}\sum_{i=1}^{n} \left[ y_i\,\mathrm{softplus}(-z_i) + (1-y_i)\,\mathrm{softplus}(z_i) \right], $$

with `softplus(t) = ln(1 + e^t) = max(t, 0) + ln(1 + e^{-|t|})`, evaluated in the implementation as `max(t, 0) + log1p(exp(-|t|))` to preserve small tail losses. The output is interpreted as `P(y = 1 | x) = p = σ(z)`; predictions use the logit sign `z ≥ 0` (with an exact tie predicting `true`). Because `σ(z)` can round to exactly `0.5` for tiny negative `z`, `p ≥ 0.5` is not a reliable boundary test in `f64` and the implementation uses the logit sign.

**Backpropagation.** Differentiating the loss for one sample gives `∂L_i/∂z_i = p_i - y_i = δ_i`. With `δ_i` as the output error and `h_{ij}` the hidden activations of sample `i`, the average gradients are

$$ \frac{\partial L}{\partial b^{(2)}} = \frac{1}{n}\sum_{i=1}^{n} \delta_i, \qquad
\frac{\partial L}{\partial w^{(2)}_j} = \frac{1}{n}\sum_{i=1}^{n} \delta_i h_{ij}, $$

$$ \delta_{ij} = \delta_i\, w^{(2)}_j\, h_{ij}(1-h_{ij}), \qquad
\frac{\partial L}{\partial b^{(1)}_j} = \frac{1}{n}\sum_{i=1}^{n} \delta_{ij}, $$

$$ \frac{\partial L}{\partial w^{(1)}_{j1}} = \frac{1}{n}\sum_{i=1}^{n} \delta_{ij} x_{i1}, \qquad
\frac{\partial L}{\partial w^{(1)}_{j2}} = \frac{1}{n}\sum_{i=1}^{n} \delta_{ij} x_{i2}. $$

These are the local error-propagation rules of Bishop (2006, Section 5.3, pp. 241–246, equations 5.48–5.56), with the logistic-output cross-entropy simplification `δ = p - y`, and the back-propagating-errors algorithm of Rumelhart, Hinton, and Williams (1986). Every epoch is one full-batch gradient-descent step:

$$ \theta \leftarrow \theta - \eta \nabla_\theta L, $$

where `θ` collects all `4M + 1` parameters (`w1x1`, `w1x2`, `b1`, `w2`, `b2`) and `η = lr`.

**Initialization.** Weights are deterministic functions of `seed` and parameter index using the project's integer `hash32` mixer:

$$ w = \frac{\mathrm{hash32}((\mathrm{seed} \bmod 2^{32})\cdot 1000003 + \mathrm{index}\cdot 7919 + 12345)}{2^{32}} - 0.5 \in [-0.5, 0.5), $$

with indices `0..M-1` for `w1x1`, `M..2M-1` for `w1x2`, and `2M..3M-1` for `w2`; all hidden and output biases start at zero. Nonzero random-like incoming weights break the hidden-unit symmetry while keeping the initial logits near zero.

**Complexity.** One epoch performs `O(n M)` forward and backward scalar operations; each sample evaluates `M + 1` sigmoid exponentials and `O(M)` multiply-adds, plus `O(M)` parameter updates per epoch. Memory is `O(M)` parameters plus the training slice. The optimization problem is non-convex, so convergence to a particular local minimum depends on initialization, learning rate, and epoch count. Loss sums in Blood, C, and pure Python use compensated (Kahan) summation; NumPy uses vectorized sums, which differ only at round-off level (Section 6).

## 3. Blood implementation

- Implementation: [`ml/mlp.blood`](../../ml/mlp.blood)
- Unit and comprehensive tests: [`ml/mlp_tests.blood`](../../ml/mlp_tests.blood)
- Integration test: [`tests/integration/mlp_pipeline_tests.blood`](../../tests/integration/mlp_pipeline_tests.blood)
- Blood benchmark: [`benchmarks/blood/mlp/main.blood`](../../benchmarks/blood/mlp/main.blood)

Public API:

```text
ml.init_mlp(hidden: u64, seed: u64) -> Mlp fails { MlpError }
ml.mlp_gradient(m: Mlp, data: [Sample]) -> MlpGradient fails { MlpError }
ml.fit_mlp(data: [Sample], hidden: u64, epochs: u64, lr: f64, seed: u64) -> Mlp fails { MlpError }
m.probability(s: Sample) -> f64 fails { MlpError }       // method on Mlp
m.predict(s: Sample) -> bool fails { MlpError }          // method on Mlp
m.log_loss(data: [Sample]) -> f64 fails { MlpError }     // method on Mlp
m.accuracy(data: [Sample]) -> f64 fails { MlpError }     // method on Mlp
```

`Mlp` exposes `hidden`, `w1x1`, `w1x2`, `b1`, `w2` (`hidden` values each), and scalar `b2`. `MlpGradient` exposes the same five fields. Inputs reuse the `Sample { x1, x2, label }` type already defined by the logistic-regression module in namespace `ml`. `MlpError` has `Empty`, `BadOption`, `NotFinite`, and `Overflow`. `fit_mlp` validates in the order Empty, BadOption, NotFinite; updates or intermediate values leaving the finite `f64` range fail with `Overflow`. `init_mlp` refuses `hidden = 0` with `BadOption`. `mlp_gradient`, `log_loss`, and `accuracy` refuse empty slices with `Empty`; `probability`, `predict`, `log_loss`, and `accuracy` refuse non-finite inputs with `NotFinite` and overflowing scores/losses with `Overflow`.

Core of the forward/backward pass and Kahan gradient accumulation:

```blood
for j in 0..h {
    let pre = m.w1x1[j] * s.x1 + m.w1x2[j] * s.x2 + m.b1[j]
    if !std.f64.is_finite(pre) { fail .Overflow }
    hs[j] = mlp_sigmoid(pre)
}
let z0 = m.b2
for j in 0..h { z0 += m.w2[j] * hs[j] }
let delta = mlp_sigmoid(z0) - target
// accumulate delta (b2), delta*h (w2), delta*w2*h*(1-h)
// for b1, w1x1 (times x1), and w1x2 (times x2), then divide by n
```

Stable sigmoid branches on the sign of its argument, `softplus` uses `max(z, 0) + log1p(exp(-|z|))`, and each gradient component is accumulated with the Kahan update `y = x - c; t = s + y; c = (t - s) - y; s = t` before division by `n`. Full-batch update uses the already-computed gradient for every parameter simultaneously.

## 4. Verification

This module has 18 tests: 13 unit, 4 comprehensive, and 1 integration. The project now has **144 registered tests** ([`docs/TESTS.md`](../TESTS.md)): 95 unit, 40 comprehensive, and 9 integration.

- **Unit (13):**
  - *Deterministic initialization:* repeated `init_mlp(3, 7)` calls are identical, all weights lie in `[-0.5, 0.5)`, biases are zero, a different seed changes weights, and `hidden = 0` returns `BadOption`;
  - *Hand-computed tiny network:* one hidden unit with zero incoming weights, `w2 = 2`, gives probability `0.7310585786300049`, average log loss `0.8132616875182228`, and accuracy `0.5` on two opposite-label samples;
  - *Tie threshold:* a zero-logit network has probability exactly `0.5`, predicts `true`, scores `ln 2 = 0.6931471805599453` for either label, and yields accuracy `1.0`/`0.0` against true/false labels;
  - *Hand-computed hidden delta:* a one-unit model with `w2 = 1` and zero other weights gives the five gradients `(-0.047192583599768176, 0.07780741640023182, 0.03061483280046365, 0.0612296656009273, 0.1224593312018546)`;
  - *One-step consistency:* after one epoch with `lr = 0.5`, every fitted parameter equals `init_mlp` minus `0.5 * mlp_gradient` at the initial model within `1e-15`;
  - *Large-logit stability:* logits `±100` give matching-label loss positive and below `1e-40`, and opposite-label loss `100.0` within `1e-12`;
  - *Empty inputs:* `fit_mlp`, `mlp_gradient`, `log_loss`, and `accuracy` all return `Empty`, including validation-order precedence over bad options;
  - *Bad options:* `hidden = 0`, `epochs = 0`, zero/negative/NaN/infinite `lr` return `BadOption`;
  - *Non-finite/overflowing evaluation:* NaN/`∞` samples return `NotFinite` for every entry point, and a constructed model with `w1x1 = 2` on `x1 = 1e308` returns `Overflow` from probability, predict, loss, accuracy, and gradient;
  - *Overflowing updates:* two epochs with `x = 100`, four hidden units, and `lr = 1e308` return `MlpError.Overflow` instead of a non-finite model;
  - *Large seeds and boundary/malformed models:* seeds `10000`, `10000 + 2^32`, and `u64::MAX` initialize without overflow and match pinned modulo-`2^32` weights; biases `-1e-17`, `0`, `+1e-17` give probability `0.5` with predictions `false`, `true`, `true`; and malformed `hidden = 0`/truncated/NaN models return `BadOption`/`NotFinite` instead of trapping.
- **Comprehensive (4):**
  - *Finite-difference gradient check:* on eight deterministic points and a two-hidden-unit model, every one of the nine analytic gradient components matches central differences (`h = 1e-5`) within `1e-6` and pinned values within `1e-12`; loss is `0.6840013682575068`;
  - *Monotonic XOR-like training:* on 80 training / 50 holdout points, 200 epochs with four hidden units, `lr = 2`, seed `7` decrease training loss from `0.6936938764313485` to `0.1621330670919284` at every epoch, reach accuracy `1.0` on both slices, holdout loss `0.15094336331946112`, 25 positive holdout predictions, and match pinned weights and the public `fit_mlp` result;
  - *Duplicate-row invariance:* duplicating each of five points leaves all gradient components within `1e-15`, 50-epoch fitted parameters within `1e-12`, and loss `0.6710403509448748`;
  - *XOR capacity:* on the four XOR corners after 1000 epochs, one hidden unit is capped at accuracy `0.75` (loss `0.6894165210161667`) while four hidden units reach accuracy `1.0` (loss `0.013372837723597378`).
- **Integration (1):** on 200 train / 100 holdout four-cluster points, `fit_mlp(train, 4, 200, 2.0, 7)` gives pinned weights and output bias `-1.4460533382082617`, train loss `0.2434067874759399` with accuracy `0.99`, holdout loss `0.22758091117310264` with accuracy `1.0`, and 50 predicted positives.

All 144 project tests pass natively and on the VM engine; `blood lint` reports 0 findings.

## 5. Benchmark protocol

The protocol follows [docs/PROJECT.md](../PROJECT.md): identical data, initialization, sigmoid/softplus formulas, Kahan gradient sums in Blood, C, and pure Python, full-batch update order, and hyperparameters across all languages; only the fit is timed; release builds; 20 timed repetitions after 2 untimed warm-ups in one randomized/interleaved invocation (order seed, per-repetition order/timeline, Student-t 95% CIs, paired bootstrap intervals, and drift diagnostics are in the JSON/report).

- **Data:** 1,000 training and 400 holdout points in 2D. For row index `i`, quadrant `q = i mod 4` sets the centre: `q = 0 → (-1,-1)` true, `q = 1 → (1,-1)` false, `q = 2 → (-1,1)` false, `q = 3 → (1,1)` true. Two independent uniform streams from the integer mixer give square noise:
  `x1 = cx + 0.6(2u1 - 1)`, `x2 = cy + 0.6(2u2 - 1)`, with `u1 = hash32(i)/2^32`, `u2 = hash32(i + 100003)/2^32`. The four centres form an XOR pattern and the noise boxes overlap near the axes.
- **Training:** `hidden = 4`, `epochs = 300`, `lr = 2.0`, `seed = 7`; weights initialized from the deterministic hash rule (seed reduced modulo `2^32` before multiplication) and biases at zero. Only `fit_mlp` (or the matching update loop) is inside the clock; data construction, metrics, and printing are outside.
- **Parity fields (22):** all 17 parameters (`w1x1_0..3`, `w1x2_0..3`, `b1_0..3`, `w2_0..3`, `b2`) plus 5 metrics (`train_loss`, `train_accuracy`, `test_loss`, `test_accuracy`, `predicted_true`).
- **Boundary rule:** prediction uses the logit sign (`z >= 0`); the reported probability can round to exactly `0.5` for tiny negative logits, so `probability >= 0.5` is not used as the prediction rule.
- **History mode:** `--history` prints `epoch,train_loss` for epochs `0..300` (loss before each update, then the final loss after 300 updates); it is untimed and checked at every epoch by `scripts/prepare_chart_data.py`.

| Item | Value |
| --- | --- |
| Date | 2026-12-30 |
| CPU | Intel Core i7-1065G7 (4 cores, 8 threads) |
| Memory | 15.7 GB |
| Operating system | Windows 10 (19045) x64 |
| Blood | 0.0.26 (`#2be6ca2d`) |
| clang | 23.1.7 |
| Python / NumPy / matplotlib | 3.11.9 / 2.4.6 / 3.11.2 |

## 6. Results

Timing (20 randomized/interleaved repetitions after 2 warm-ups, milliseconds; 95% t-CI = Student-t 95% confidence interval of the mean):

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `train_loss` | `train_accuracy` | `test_loss` | `test_accuracy` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.26 (--release) | 25.78 | 27.50 | 28.32 | 29.31 | 1.81 | 28.25 | 1.06 | [27.75, 28.75] | 1.27x | 0.06433039058617848 | 1.0 | 0.06805713865979322 | 0.9975 |
| C (clang 23.1.7, -O3) | 20.77 | 21.80 | 22.36 | 22.85 | 1.05 | 22.41 | 0.86 | [22.00, 22.81] | 1.00x | 0.06433039058617845 | 1 | 0.0680571386597932 | 0.9975 |
| Python + NumPy | 68.40 | 69.57 | 70.38 | 71.30 | 1.73 | 70.39 | 1.09 | [69.88, 70.90] | 3.15x | 0.06433039058617848 | 1.0 | 0.06805713865979322 | 0.9975 |
| Python (CPython 3.11) | 1361.30 | 1380.18 | 1389.04 | 1403.86 | 23.68 | 1396.23 | 25.55 | [1384.28, 1408.19] | 62.12x | 0.06433039058617845 | 1.0 | 0.0680571386597932 | 0.9975 |

Output values: all 22 fields agree across the four implementations within `1e-12` (observed maximum spread `2.66e-15` in `w2_0`). Fitted Blood parameters:

| Quantity | Value |
| --- | ---: |
| `train_loss`, `test_loss` | `0.06433039058617848`, `0.06805713865979322` |
| `train_accuracy`, `test_accuracy`, `predicted_true` | `1.0`, `0.9975` (399/400), `201` |
| `w1x1` | `(2.648612429301167, 2.6240165131251065, 3.509458024808763, 1.1432573656046967)` |
| `w1x2` | `(2.6236562284489686, -3.2860185629842253, -3.0518282100882885, 1.558195622703362)` |
| `b1` | `(3.0857042735544993, -2.8645984494531587, 3.342122032567408, -0.9952033293112671)` |
| `w2` | `(-4.24697655301745, -5.739084954996057, 6.199607667481771, 2.1424357652355575)` |
| `b2` | `-0.45311174417049405` |

The untimed 301-point training histories agree across languages: maximum absolute spread is `6.66e-16` at epoch 196 and maximum relative spread is `1.55e-15` at epoch 211 (parity chart is scaled by `10^16`, so `15.50` in figure units); 189 of 301 epochs show a nonzero (round-off) relative spread.

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_mlp.json`). Maximum absolute first-half/second-half median drift is `4.8%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.26 (--release) median `28.32 ms` (IQR `1.81`, 95% t-CI `[27.75, 28.75]`, samples `0.910x–1.044x` its median); C (clang 23.1.7, -O3) median `22.36 ms` (IQR `1.05`, 95% t-CI `[22.00, 22.81]`, samples `0.929x–1.090x` its median); Python + NumPy median `70.38 ms` (IQR `1.73`, 95% t-CI `[69.88, 70.90]`, samples `0.972x–1.028x` its median); Python (CPython 3.11) median `1389.04 ms` (IQR `23.68`, 95% t-CI `[1384.28, 1408.19]`, samples `0.980x–1.052x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`C (clang 23.1.7, -O3)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.26 (--release) `1.25x [1.23, 1.29]`; C (clang 23.1.7, -O3) `1.00x [1.00, 1.00]`; Python + NumPy `3.15x [3.11, 3.19]`; Python (CPython 3.11) `62.82x [61.60, 63.61]`.

## 7. Figures

Figure 1: training and holdout binary cross-entropy over 300 epochs; loss stays near the `ln 2 = 0.6931` baseline until about epoch 160, then falls steeply to final values `0.0643` (train) and `0.0681` (holdout); rendered by `scripts/plot_mlp.py`.

![MLP training and holdout loss](figures/blood/mlp_loss.png)

Figure 2: predicted probability surface and `p = 0.5` decision boundary of the fitted four-hidden-unit MLP with all 400 holdout points (true red, false cream). The boundary separates the diagonal true corners from the off-diagonal false corners; rendered by `scripts/plot_mlp.py`.

![MLP decision surface](figures/blood/mlp_decision_boundary.png)

Figure 3: median fit time per implementation (logarithmic horizontal axis, from `results/tmp/compare_mlp.json`).

![Median fit time comparison](figures/blood/mlp_timing.png)

Figure 4: training cross-entropy per epoch across Blood, C, NumPy, and Python (`--history`), rendered in Blood with hemocharts. The four curves coincide at every one of the 301 epochs.

![Cross-language training loss history](figures/blood/mlp_history.png)

Figure 5: maximum relative spread across the four implementations at each epoch, scaled by `10^16`; the peak is `15.50` at epoch 211 (`1.55e-15` actual relative spread).

![Per-epoch training parity](figures/blood/mlp_history_parity.png)

Figure 6: run-to-run timing distribution (each timed sample divided by that implementation's median; `1.0` = median). Normalized sample ranges: Blood `0.910x–1.044x`, C `0.929x–1.090x`, NumPy `0.972x–1.028x`, Python `0.980x–1.052x`. Order seed `20261230`, max first/second-half drift `4.8%` (no warning); raw samples and the per-repetition timeline are in `results/tmp/compare_mlp.json`.

![Run-to-run timing distribution](figures/blood/runtime_mlp.png)

Figures 1–3 are drawn by `scripts/plot_mlp.py` with matplotlib 3.11.2; Figures 4–6 are rendered in Blood by the `charts` package with hemocharts 0.1.0 (commit `82cee46`, MIT, pinned in `package.lock`). The cross-algorithm summary chart in the [README](../../README.md) now includes MLP as its ninth benchmark.

## 8. Discussion

- **C is fastest at `22.36 ms`; Blood follows at `28.32 ms` (`1.27x` slower; paired Blood/C ratio `1.25x [1.23, 1.29]`, stored in JSON).** Both native implementations execute the same scalar `O(300 × 1,000 × 4)` epoch loop with Kahan-compensated gradients and `exp` calls. The [system analysis](system-analysis.md) shows that Blood checks finiteness of sample features, all four hidden preactivations, and the logit for every sample in every epoch, re-validates the model each epoch, and carries 11 bounds-trap call sites in `mlp_gradient`; C has no such checks and safe Rust has one cold bounds-check site. In the same JSON, safe Rust timed `27.54 ms` vs C `22.36 ms` and Blood `28.32 ms`, so bounds checks alone do not explain the gap.
- **NumPy is `3.15x` slower than C (`70.38 ms`) and pure Python `62.12x` slower (`1389.04 ms`).** NumPy vectorizes each epoch into a handful of `1,000 × 4` matrix products, but 300 epochs of tiny `exp` and outer-product dispatches cost more than expected for a width-4 network. Pure Python evaluates 1.2 million hidden-unit sigmoid/gradient updates in the interpreter, which dominates its time.
- **Backpropagation is correct and deterministic.** The finite-difference check validates all nine gradient components of a two-hidden-unit network, and the tiny-network hand calculation validates the hidden delta and both layer updates. All four implementations reach the same 22 output values within `2.66e-15`, and their 301-epoch training histories differ by at most `6.66e-16` absolute (`1.55e-15` relative). NumPy's vectorized summation order is the source of the tiny round-off differences; every discrete prediction is identical (`predicted_true = 201`).
- **The hidden layer solves the XOR-like pattern.** Training loss decreases monotonically, reaching `0.0643` on train and `0.0681` on holdout; accuracy is `1.0` on all 1,000 training points and `0.9975` (399/400) on holdout. The fitted boundary in Figure 2 has the expected two-arm XOR shape. The one-unit capacity test in the suite confirms the nonlinear requirement: one sigmoid hidden unit is capped at `0.75` on the four XOR corners, while four hidden units reach `1.0`.
- **The benchmark data are synthetic and generous.** The uniform noise half-width `0.6` leaves the four centres well separated, so near-perfect accuracy is expected once the hidden units break symmetry. The loss curve has a long flat plateau near `ln 2` before the symmetry-breaking descent around epochs 160–220; this is a property of small-initialization sigmoid networks and full-batch gradient descent, not evidence about harder data.

## 9. Limitations

- Only a fixed-shallow `2 → 4 → 1` sigmoid network is implemented in the benchmark; there is no general layer/matrix API, arbitrary depth, tanh/ReLU activations, multiclass softmax output, or convolutional/regularized layer.
- Training is plain full-batch gradient descent with fixed `epochs = 300` and `lr = 2`; there is no momentum, Adam, mini-batching, learning-rate schedule, early stopping, weight decay, dropout, or convergence criterion. A bad learning rate can diverge to `Overflow` (tested), and small-initialization symmetry breaking can require hundreds of epochs.
- One deterministic seed, one hidden width, one dataset, and one set of hyperparameters are benchmarked; no seed/variance study, hidden-width sweep, or cross-validation is reported. The test suite's 80/50 and 200/100 scales are smaller than the benchmark to keep the VM engine within its test step budget.
- The synthetic four-cluster problem is easy and 2D; the separate [real-data study](real-data.md) evaluates MLP alongside logistic regression, decision tree, naive Bayes, and k-NN on standardized WDBC and Ionosphere through a two-PCA-component pipeline, but d-dimensional features, class imbalance, and cross-validation remain open.
- Sigmoid probabilities saturate to `0`/`1` and softplus tails underflow to zero for extremely confident logits; log loss becomes exactly zero once the matching tail falls below the smallest positive `f64`. The benchmark does not measure calibration.
- One Windows machine; 20 randomized/interleaved repetitions after 2 warm-ups are reported with Student-t 95% CIs, paired bootstrap intervals, and drift diagnostics (Figure 6). Compile time, binary size, peak RSS, and codegen/validation findings are in the [system analysis](system-analysis.md); safe Rust timing is in the [Rust comparison](rust-comparison.md). Deferred work is tracked in [`docs/BACKLOG.md`](../BACKLOG.md).

## 10. Reproducibility

```powershell
. .\scripts\env.ps1
blood pkg fetch
blood check
blood test ml tests/integration
blood test ml tests/integration --engine vm
blood lint
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\compare.py mlp --runs 20 --warmups 2
python scripts\plot_mlp.py
# after compare.py has been run for all nine benchmarks (see docs/SETUP.md, "Reproduce all benchmarks and figures"):
python scripts\prepare_chart_data.py
blood run charts.main
```

Baseline implementations:

- [`benchmarks/blood/mlp/main.blood`](../../benchmarks/blood/mlp/main.blood)
- [`benchmarks/python/mlp.py`](../../benchmarks/python/mlp.py)
- [`benchmarks/python/mlp_numpy.py`](../../benchmarks/python/mlp_numpy.py)
- [`benchmarks/c/mlp.c`](../../benchmarks/c/mlp.c)

## References

- C. M. Bishop, *Pattern Recognition and Machine Learning*, Springer, 2006: Section 5.1 (Feed-forward Network Functions, pp. 227–234) and Section 5.3 (Error Backpropagation, pp. 241–246, equations 5.48–5.56), DOI: <https://doi.org/10.1007/978-0-387-45528-0>.
- T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*, 2nd ed., Springer, 2009: Section 11.3 (Neural Networks, pp. 392–395) and Section 11.4 (Fitting Neural Networks, pp. 395–397), DOI: <https://doi.org/10.1007/978-0-387-84858-7>.
- D. E. Rumelhart, G. E. Hinton, and R. J. Williams, "Learning representations by back-propagating errors," *Nature* 323, 1986, pp. 533–536, DOI: <https://doi.org/10.1038/323533a0>.
- W. Kahan, "Pracniques: Further Remarks on Reducing Truncation Errors," *Communications of the ACM* 8(1), 1965, p. 40, DOI: <https://doi.org/10.1145/363707.363723>.
- Blood language repository and documentation: <https://github.com/anomalyco/blood>.
