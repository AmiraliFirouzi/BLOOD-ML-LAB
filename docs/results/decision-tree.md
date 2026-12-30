# Report 6: Decision Tree Classification (CART with Gini Impurity)

**Date:** 2026-12-30 · **Algorithm:** binary CART classification tree with Gini impurity, two numeric features, exact split comparison, and explicit depth/leaf-size limits · **Status:** complete (unit, comprehensive, and integration tests passing; benchmarked in Blood, C, Python, and NumPy)

## 1. Problem

The sixth algorithm is a classification tree. It partitions the feature space with binary, axis-aligned tests of the form `x_j <= threshold` and predicts a class at each leaf. The implementation follows the CART idea of greedy tree growth (Breiman et al. 1984, Chapters 2 and 4): at every internal node it tries both features (`x1` and `x2` of the existing `ml.Sample` type), finds the split that minimizes the weighted Gini impurity of the two children, applies the split, and recurses until a stopping rule fires. There is no pruning; `max_depth` and `min_samples_leaf` bound the fitted tree.

## 2. Mathematics

**Node impurity.** For a node `S` with `n` training samples, let `t` be the number of class-1 (true) samples and `f = n - t` the number of class-0 (false) samples. With `p = t/n`, the two-class Gini index (Hastie et al. 2009, Section 9.2.3 and equation (9.17), pp. 308–310) is

$$ \mathrm{Gini}(S) = 1 - \left(p^2 + (1-p)^2\right) = 2p(1-p) = \frac{2tf}{n^2}. $$

It is zero for a pure node and maximal (`0.5`) when the two classes are equally frequent.

**Split criterion.** A split sends a candidate node into two non-empty child sets `S_L` (`n_L` samples, `t_L` true, `f_L` false) and `S_R` (`n_R`, `t_R`, `f_R`). CART minimizes the sample-weighted child impurity:

$$ \frac{n_L}{n}\mathrm{Gini}(S_L) + \frac{n_R}{n}\mathrm{Gini}(S_R)
= \frac{2}{n}\left(\frac{t_L f_L}{n_L} + \frac{t_R f_R}{n_R}\right)
= \frac{2}{n}\cdot\frac{t_L f_L n_R + t_R f_R n_L}{n_L n_R}. $$

The factor `2/n` is common to every candidate split at the node, so the search minimizes the exact non-negative rational number

$$ J = \frac{t_L f_L n_R + t_R f_R n_L}{n_L n_R}. $$

The implementation compares two candidates `a/b` and `c/d` exactly with a continued-fraction (Euclidean) comparison, so there is no floating-point rounding in the split decision. The numerator and denominator products are checked `u64` operations; counts large enough to overflow raise `TreeError.Overflow` instead of wrapping.

**Candidate thresholds.** For each feature, the node's samples are sorted by that feature value (ties broken by original training index). Only boundaries between adjacent distinct values need consideration, because all samples with the same value have to stay on the same side. For adjacent distinct values `a < b`, the stored threshold is the midpoint `0.5*a + 0.5*b` (written so finite values cannot overflow); if rounding produces `a` or `b` itself (adjacent representable floats), the lower value `a` is used. Then `x <= threshold` sends the lower group left and the upper group right. Samples with `x == threshold` go left. Candidates are visited in ascending threshold order for feature 0 and then feature 1; an exact tie keeps the first candidate, so ties go to the lower feature index and then the lower threshold.

**Stopping rules and prediction.** A node becomes a leaf when it is pure (`t == 0` or `t == n`), when its depth reaches `max_depth` (the root is level 1), when fewer than `2 * min_samples_leaf` samples remain, or when no split satisfies the minimum child size. A leaf predicts its majority class, with ties predicted as `false` (`t * 2 > n` is the true rule). Prediction walks from the root until a leaf. The public validation rules are:

- `fit_decision_tree` refuses empty data (`Empty`), `max_depth == 0`, `min_samples_leaf == 0`, or `min_samples_leaf > n` (`BadOption`), and any non-finite feature (`NotFinite`), in the order Empty, BadOption, NotFinite.
- `predict` and `accuracy` refuse non-finite feature values (`NotFinite`); `accuracy` also refuses an empty evaluation slice (`Empty`).

**Complexity and scope.** At a node with `n` samples, sorting both features costs `O(n log n)` and scanning costs `O(n)`. With depth limit `D`, the worst-case time is `O(d·D·n log n)` for `d = 2` features, and working memory is `O(n·D)` for the recursive index buffers plus the output tree. Tree growth is greedy: each split is optimal for the current node only, and later splits cannot revise it. Cost-complexity pruning (Breiman et al., Chapter 3) is intentionally outside this step.

**The benchmark distribution.** Points are uniform on the square `[-3, 3]^2` with the deterministic label `y = (x1 + x2 > 0)`. The label is noise-free and the Bayes rule has accuracy `1`, but its boundary is a diagonal line while every tree boundary is an axis-aligned staircase; deeper trees can use more steps to approximate the diagonal. This makes the depth sweep informative without an unknown noise floor.

## 3. Blood implementation

- Implementation: [`ml/decision_tree.blood`](../../ml/decision_tree.blood)
- Unit and comprehensive tests: [`ml/decision_tree_tests.blood`](../../ml/decision_tree_tests.blood)
- Integration test: [`tests/integration/decision_tree_pipeline_tests.blood`](../../tests/integration/decision_tree_pipeline_tests.blood)
- Blood benchmark: [`benchmarks/blood/decision_tree/main.blood`](../../benchmarks/blood/decision_tree/main.blood)

Public API:

```text
ml.fit_decision_tree(data: [Sample], max_depth: u64, min_samples_leaf: u64) -> DecisionTree fails { TreeError }
m.predict(s: Sample) -> bool fails { TreeError }                 // method on DecisionTree
m.accuracy(data: [Sample]) -> f64 fails { TreeError }            // method on DecisionTree
```

`DecisionTree` exposes `root: TreeNode`, `max_depth`, `min_samples_leaf`, `nodes`, `leaves`, and the actual reached `depth`. `TreeNode` is a recursive enum with `Leaf { label, samples }` and `Split { feature, threshold, left, right }`; Blood accepts the direct recursive enum fields, so no `Box` is needed. `TreeError` has `Empty`, `BadOption`, `NotFinite`, and `Overflow`.

Core of the split search:

```blood
let t_right = total_true - t_left
let f_right = (n - total_true) - f_left
let num = try {
    split_numerator(t_left, f_left, n_right, t_right, f_right, n_left)?
} catch {
    std.Overflow => { fail .Overflow }
}
let den = try {
    n_left.checked_mul(n_right)?
} catch {
    std.Overflow => { fail .Overflow }
}
if !best_found || ratio_less(num, den, best_num, best_den) {
    best_found = true
    best_num = num
    best_den = den
    best_feature = feature
    let midpoint = 0.5 * value + 0.5 * next_value
    if midpoint > value && midpoint < next_value {
        best_threshold = midpoint
    } else {
        best_threshold = value
    }
}
```

`ratio_less` uses the Euclidean continued-fraction expansion of the two rational numbers; `split_numerator` performs the four factor products and the addition with checked `u64` arithmetic.

## 4. Verification

This step added 14 tests: 9 unit, 4 comprehensive, and 1 integration. The project now has **144 registered tests** ([`docs/TESTS.md`](../TESTS.md)): 95 unit, 40 comprehensive, and 9 integration.

- **Unit (9):**
  - hand-computed separable split (`x1` values `0, 1, 5, 6`) chooses feature 0 and the midpoint threshold `3.0`, gives two pure leaves with sample counts 2 and 2, and accuracy `1.0`;
  - majority leaves: a 2–2 tie predicts `false`, a depth-limited 3–1 node predicts `true`, and a pure false node stops as a leaf without splitting;
  - exact score ties choose the lower feature index on the four-point XOR set (root feature 0, threshold `0.5`) and the lower threshold `0.5` on a second hand-computed dataset;
  - `min_samples_leaf = 2` permits the pure `0,1` vs `2,3,4` split at threshold `1.5`, while `min_samples_leaf = 3` and `max_depth = 1` leave a majority leaf;
  - duplicate feature values stay in the same child (root threshold `0.5` on repeated `0` and `1` values), and two adjacent floats `2.0` and `2.0000000000000004` split at the lower value `2.0` because the rounded midpoint is not interior;
  - `fit_decision_tree` returns `Empty` for empty data, `BadOption` for `max_depth = 0`, `min_samples_leaf = 0`, or `min_samples_leaf > n`, and `NotFinite` for NaN, `+inf`, and `-inf` features;
  - `predict` and `accuracy` return `NotFinite` for NaN/`inf` evaluation samples and `Empty` for an empty evaluation slice;
  - exact rational ordering: small fractions and the 53-bit values `(2^53+2)/(2^53+1) < (2^53+1)/2^53` are ordered correctly where conversion to `f64` would call both `1.0`; `split_numerator` accepts normal counts and raises `std.Overflow` on `2^32` factors;
  - prediction boundary: `x1 = 3.0` goes to the left (`false`) branch while `3.0000001` goes right (`true`), and `accuracy` matches `3/4` on four queries.
- **Comprehensive (4):**
  - *XOR capacity:* depth 1 and depth 2 reach accuracy `0.5` (3 nodes / 2 leaves at depth 2), while depth 3 reaches `1.0` with 7 nodes, 4 leaves, and depth 3;
  - *Reference depth sweep:* on the deterministic 320-point diagonal dataset split 240 train / 80 holdout, depths 1..6 match reference nodes `[1, 3, 7, 15, 23, 29]`, leaves `[1, 2, 4, 8, 12, 15]`, train accuracies `[0.5291666666666667, 0.7875, 0.8916666666666667, 0.9208333333333333, 0.9791666666666666, 0.9875]`, holdout accuracies `[0.475, 0.775, 0.9125, 0.925, 0.9875, 0.975]`, holdout positive counts `[0, 28, 35, 38, 43, 42]`, and root threshold `0.9207832049578428` whenever a split exists;
  - *Order invariance:* reversing 200 training points or taking all even indices followed by all odd indices produces the identical tree structure, thresholds, leaf labels, and sample counts, with identical predictions on 20 queries;
  - *Memorization:* on 80 training points from the diagonal dataset, a depth-1 stump has train/holdout accuracy `0.625`/`0.45`, while a fully grown tree (depth limit 16) stops at actual depth 5 with 13 nodes and 7 leaves, reaches training accuracy `1.0` and holdout accuracy `0.85` (gap `0.15`).
- **Integration (1):** on 400 deterministic diagonal points split 300 train / 100 holdout, `fit_decision_tree(train, 4, 2)` returns 15 nodes, 8 leaves, depth 4, root feature 0 threshold `0.9207832049578428`, train accuracy `0.93`, holdout accuracy `0.92` (57 predicted positives against 61 true positives), above the majority-class baseline `0.39` and above `0.85`.

All 144 project tests pass natively and on the VM engine; `blood lint` reports 0 findings.

## 5. Benchmark protocol

The protocol follows [docs/PROJECT.md](../PROJECT.md): identical data, Gini criterion, exact rational split comparison, tie rules, threshold fallback, and tree limits in every language; only the fit is timed; dataset construction, final metrics, and printing are outside the clock; 20 timed repetitions after 2 untimed warm-ups in one randomized/interleaved invocation with release builds (order seed, per-repetition order/timeline, Student-t 95% CIs, paired bootstrap intervals, and drift diagnostics are in the JSON/report).

- `10,000` training points (indices `0..9999`) and `2,500` test points (indices `10000..12499`), uniform on `[-3, 3]^2`: for index `i`, `u1 = hash32(i) / 2^32`, `u2 = hash32(i + 100003) / 2^32`, `x1 = 6 u1 - 3`, `x2 = 6 u2 - 3`, `label = (x1 + x2 > 0)`. The integer mixer is `h0 = (i·2654435761 + 1013904223) mod 2^32`, `h1 = h0 xor (h0 div 2^16)`, `h2 = (h1·1597334677 + 3812015801) mod 2^32`, `hash32(i) = h2 xor (h2 div 2^13)`.
- Tree limits for the timed run: `max_depth = 6`, `min_samples_leaf = 5`. Only `fit_decision_tree` is inside the clock; training and test accuracy, positive predictions, and printing are after the clock.
- Output fields checked for parity: `nodes`, `leaves`, `depth`, `root_feature`, `root_threshold`, `train_accuracy`, `test_accuracy`, and `predicted_true` (8 fields, tolerance `1e-12`).
- `--sweep` is an untimed mode that prints `depth,train_accuracy,test_accuracy,nodes,leaves` for `max_depth = 1..10` with `min_samples_leaf = 5`.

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

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `nodes` | `leaves` | `train_accuracy` | `test_accuracy` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.26 (--release) | 12.39 | 13.64 | 14.62 | 15.51 | 1.87 | 14.59 | 1.32 | [13.97, 15.21] | 1.03x | 61 | 31 | 0.9774 | 0.9732 |
| C (clang 23.1.7, -O3) | 12.77 | 13.65 | 14.19 | 14.67 | 1.03 | 14.21 | 0.90 | [13.79, 14.64] | 1.00x | 61 | 31 | 0.9774 | 0.9732 |
| Python + NumPy | 90.17 | 93.14 | 95.82 | 97.73 | 4.59 | 97.89 | 9.57 | [93.42, 102.37] | 6.75x | 61 | 31 | 0.9774 | 0.9732 |
| Python (CPython 3.11) | 125.48 | 130.83 | 134.17 | 138.79 | 7.96 | 139.44 | 15.02 | [132.41, 146.47] | 9.46x | 61 | 31 | 0.9774 | 0.9732 |

Output values (the maximum spread is exactly `0` across all four implementations; the parity gate allows `1e-12`):

| Quantity | Value | Max spread |
| --- | ---: | ---: |
| `nodes` | `61` | `0` |
| `leaves` | `31` | `0` |
| `depth` | `6` | `0` |
| `root_feature` | `0` | `0` |
| `root_threshold` | `-0.3175624399445951` | `0` |
| `train_accuracy` | `0.9774` | `0` |
| `test_accuracy` | `0.9732` | `0` |
| `predicted_true` | `1264` | `0` |

The untimed depth sweep agrees across all four implementations at every depth (`nodes`, `leaves`, and both accuracies have spread `0`):

| `max_depth` | Nodes | Leaves | Train accuracy | Holdout accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | `0.5080` | `0.4996` |
| 2 | 3 | 2 | `0.7543` | `0.7520` |
| 3 | 7 | 4 | `0.8732` | `0.8736` |
| 4 | 15 | 8 | `0.9121` | `0.9092` |
| 5 | 31 | 16 | `0.9597` | `0.9532` |
| 6 | 61 | 31 | `0.9774` | `0.9732` |
| 7 | 103 | 52 | `0.9916` | `0.9836` |
| 8 | 135 | 68 | `0.9947` | `0.9868` |
| 9 | 147 | 74 | `0.9970` | `0.9892` |
| 10 | 151 | 76 | `0.9978` | `0.9892` |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_decision_tree.json`). Maximum absolute first-half/second-half median drift is `5.9%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.26 (--release) median `14.62 ms` (IQR `1.87`, 95% t-CI `[13.97, 15.21]`, samples `0.847x–1.213x` its median); C (clang 23.1.7, -O3) median `14.19 ms` (IQR `1.03`, 95% t-CI `[13.79, 14.64]`, samples `0.900x–1.140x` its median); Python + NumPy median `95.82 ms` (IQR `4.59`, 95% t-CI `[93.42, 102.37]`, samples `0.941x–1.418x` its median); Python (CPython 3.11) median `134.17 ms` (IQR `7.96`, 95% t-CI `[132.41, 146.47]`, samples `0.935x–1.327x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`Python + NumPy peak (vectorized Gini)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.26 (--release) `1.09x [0.96, 1.10]`; C (clang 23.1.7, -O3) `1.03x [0.94, 1.07]`; Python + NumPy `7.06x [6.73, 7.28]`; Python (CPython 3.11) `9.73x [9.37, 10.02]`.

## 7. Figures

Figure 1: decision regions of the depth-6 tree (`min_samples_leaf = 5`, 10,000 training points) on a `201 × 201` grid over `[-3, 3]^2`. The staircase boundary approximates the diagonal Bayes boundary `x1 + x2 = 0` (dashed); holdout accuracy is `0.9732`.

![CART decision regions](figures/blood/decision_tree_boundary.png)

Figure 2: training and holdout accuracy as `max_depth` grows from 1 to 10 (`min_samples_leaf = 5`). The annotated benchmark point is depth 6 with 61 nodes and `0.9732` holdout accuracy; at depth 10 the tree has 151 nodes and `0.9892` holdout accuracy.

![Accuracy by depth](figures/blood/decision_tree_depth.png)

Figure 3: median fit time per implementation (logarithmic horizontal axis, from `results/tmp/compare_decision_tree.json`).

![Median fit time comparison](figures/blood/decision_tree_timing.png)

Figure 4: holdout accuracy by `max_depth` for the four implementations, rendered in Blood with hemocharts (`--sweep` mode). Every point coincides exactly across Blood, C, Python, and NumPy (maximum spread `0` at all ten depths).

![Depth sweep for all implementations](figures/blood/decision_tree_sweep.png)

Figure 5: run-to-run timing distribution (each timed sample divided by that implementation's median; `1.0` = median). Normalized sample ranges: Blood `0.847x–1.213x`, C `0.900x–1.140x`, NumPy `0.941x–1.418x`, Python `0.935x–1.327x`. Order seed `20261230`, max first/second-half drift `5.9%` (no warning); raw samples and the per-repetition timeline are in `results/tmp/compare_decision_tree.json`.

![Run-to-run timing distribution](figures/blood/runtime_decision_tree.png)

Figures 1–3 are drawn by `scripts/plot_decision_tree.py` with matplotlib 3.11.2; Figures 4–5 are rendered in Blood by the `charts` package with hemocharts 0.1.0 (commit `82cee46`, MIT, pinned in `package.lock`). The cross-algorithm summary chart in the [README](../../README.md) now includes the decision tree as its sixth benchmark.

## 8. Discussion

- **Blood and C are level on this benchmark** (C `14.19 ms`, Blood `14.62 ms`; 1.03x C, marginal t-CIs overlap). Paired ratios vs the fastest overall row (NumPy peak, stored in JSON) are Blood `1.09x [0.96, 1.10]` and C `1.03x [0.94, 1.07]`, both including 1. Both spend most of the fit sorting candidate splits and partitioning index arrays at every node; C's `qsort` comparator is called through a function pointer, while Blood's generic `sort_by` is specialized for the element type. The difference is inside run-to-run noise, so the supported statement is that the recursive Blood implementation is in the same native performance class as `clang -O3` here.
- **The exact-parity NumPy baseline is `6.55x` slower than Blood (`95.82 ms`) and pure Python `9.46x` slower than C (`134.17 ms`).** In NumPy, `lexsort`, group-boundary detection, cumulative counts, and boolean-mask partitioning run inside compiled kernels, but the per-candidate exact-rational loop still runs in Python. The [peak track](peak-track.md) vectorizes candidate scoring and makes NumPy the fastest row in the combined JSON (`13.88 ms`, `0.95x` Blood and `0.98x` C) with the identical 61-node/31-leaf tree, so the exact-parity timing measures the baseline, not NumPy's ceiling. Sorting, grouping, and split scanning in pure Python all execute in the interpreter.
- **Deeper trees approximate the diagonal boundary better on this noise-free dataset.** The main depth-6 tree reaches `0.9774` training and `0.9732` holdout accuracy with a `0.0042` gap; depth 10 reaches `0.9978`/`0.9892` with 151 nodes, and holdout accuracy is still rising at the sweep limit. At depth 3 holdout accuracy `0.8736` is slightly above training accuracy `0.8732`; that is finite-sample fluctuation, not a general rule. Because the labels are noise-free and no pruning is applied, this sweep does not identify a universal optimal depth.
- **Exact rational scoring gives bit-level parity.** All eight benchmark fields and all ten sweep rows are identical across the four languages, including thresholds such as `-0.3175624399445951`, because split comparisons use integer arithmetic, tie order is fully specified, and the midpoint fallback handles adjacent float values without changing the intended partition.
- **Greedy growth is a real limitation.** The four-point XOR test needs depth 3 because no depth-1 split can separate one class; in larger noisy XOR-like data, greedy CART can spend early splits on small impurity reductions near the margin and miss globally better partitions. Pruning, cross-validation, and cost-complexity tuning are left for later work.

## 9. Limitations

- Binary classification only, with exactly two numeric features (`x1`, `x2`); multiclass labels, categorical features, missing values, class weights, and probability output are not implemented.
- The tree is grown greedily and is not pruned; `max_depth` and `min_samples_leaf` are fixed hyperparameters, not tuned by cross-validation. The depth sweep goes only to `max_depth = 10`.
- The benchmark uses one deterministic, noise-free synthetic distribution on one Windows machine; timing dispersion is reported with 20 randomized/interleaved repetitions after 2 warm-ups in Figure 5, and compile time/binary size/peak RSS are in the [system analysis](system-analysis.md).
- The exact-parity NumPy baseline intentionally keeps the exact rational candidate search in Python to satisfy the `1e-12` parity gate, so its timing is not a fully vectorized NumPy implementation; the [peak track](peak-track.md) adds a vectorized NumPy CART that reaches native speed with the identical tree.
- The exact `u64` split score supports datasets whose counts fit checked 64-bit arithmetic; larger inputs are refused with `Overflow` rather than silently wrapping. This checked-overflow guarantee applies to the Blood library; the C/Python benchmark baselines target the fixed benchmark scale (`n <= 10,000`) and do not emulate that overflow path (`DT-04`).

## 10. Reproducibility

```powershell
. .\scripts\env.ps1
blood pkg fetch
blood check
blood test ml tests/integration
blood test ml tests/integration --engine vm
blood lint
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\compare.py decision_tree --runs 20 --warmups 2
python scripts\plot_decision_tree.py
# after compare.py has been run for all nine benchmarks (see docs/SETUP.md, "Reproduce all benchmarks and figures"):
python scripts\prepare_chart_data.py
blood run charts.main
```

Baseline implementations:

- [`benchmarks/blood/decision_tree/main.blood`](../../benchmarks/blood/decision_tree/main.blood)
- [`benchmarks/python/decision_tree.py`](../../benchmarks/python/decision_tree.py)
- [`benchmarks/python/decision_tree_numpy.py`](../../benchmarks/python/decision_tree_numpy.py)
- [`benchmarks/c/decision_tree.c`](../../benchmarks/c/decision_tree.c)

## References

- L. Breiman, J. H. Friedman, R. A. Olshen, and C. J. Stone, *Classification and Regression Trees*, Wadsworth, 1984; Chapman & Hall/CRC reissue, 368 pp., DOI: <https://doi.org/10.1201/9781315139470>. Tree classification and initial tree growth: Chapter 2 (pp. 18–58); cost-complexity pruning: Chapter 3 (pp. 59–92); splitting rules and Gini splitting: Chapter 4 (pp. 93–129).
- T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*, 2nd ed., Springer, 2009: Section 9.2 (Tree-Based Methods, pp. 305–316), Section 9.2.3 (Classification Trees, pp. 308–310), and equation (9.17) (node impurity measures, including the Gini index), DOI: <https://doi.org/10.1007/978-0-387-84858-7>.
- Blood language repository and documentation: <https://github.com/anomalyco/blood>.
