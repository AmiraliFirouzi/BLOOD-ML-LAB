# Report 4: k-Nearest-Neighbours Classification

**Date:** 2027-01-01 · **Algorithm:** brute-force k-nearest-neighbours classifier with squared Euclidean distance and majority vote · **Status:** complete (unit, comprehensive, and integration tests passing; benchmarked in Blood, C, Python, and NumPy)

## 1. Problem

The fourth algorithm is the simplest non-parametric classifier: k-nearest neighbours (k-NN). There is no fitted model. Every training point is stored, and a query point receives the majority label of its `k` nearest training points. The implementation is binary classification on two features using the existing `ml.Sample { x1, x2, label: bool }` type, and works by brute-force search over the whole training set.

## 2. Mathematics

**Distance.** For a training point `a = (a1, a2)` and a query `x = (x1, x2)` the squared Euclidean distance is

$$ d^2(a, x) = (a_1 - x_1)^2 + (a_2 - x_2)^2. $$

The squared distance orders points exactly like the Euclidean distance `d(a, x) = sqrt(d²)` because the square root is strictly increasing on non-negative values, so sorting and neighbour selection use `d²` and avoid one square root per pair.

**Decision rule.** Let `N_k(x)` be the `k` training points with the smallest `d²(a, x)`. The prediction is the majority label among `N_k(x)`. In symbols, with indicator `1[·]`, the predicted class is `1` when

$$ \sum_{a \in N_k(x)} \mathbf{1}[y_a = 1] \;>\; \frac{k}{2}. $$

**Deterministic ties.** Textbooks often break ties at random (Hastie et al. 2009, Section 13.3); this library uses two deterministic rules instead, and tests pin both:

1. **Distance tie** (`d²` equal): the training point with the lower training index is nearer.
2. **Vote tie** (only possible for even `k`): the label of the nearest neighbour decides.

**Theory.** Fix and Hodges (1951) introduced the k-NN rule and proved its consistency when `k → ∞` and `k/n → 0`. Cover and Hart (1967) analysed the 1-NN rule: as the training sample grows, its error `R` satisfies `R* ≤ R ≤ 2R*(1 − R*) ≤ 2R*`, where `R*` is the Bayes error (assuming no distance ties); thus 1-NN is never worse than twice the Bayes error. For a larger `k` the rule smooths the estimate, at the cost of bias near decision boundaries; the synthetic experiment below shows this empirically.

**Bayes error of the benchmark distribution.** In the benchmark, both classes are uniform on a square of side `2 × 1.4 = 2.8` (area 7.84) centred at `(+0.75, +0.75)` for the true class and `(−0.75, −0.75)` for the false class. The overlap is a square of side `1.3` (area 1.69), so a point lands in the overlap with probability `1.69 / 7.84 ≈ 0.2156`, where both classes are equally likely. The Bayes classifier therefore has error `0.5 × 0.2156 ≈ 0.1078` and accuracy about `0.892`. A k-NN classifier on a finite sample should approach this value from below or fluctuate around it.

## 3. Blood implementation

- Implementation: [`ml/k_nearest_neighbors.blood`](../../ml/k_nearest_neighbors.blood)
- Unit and comprehensive tests: [`ml/k_nearest_neighbors_tests.blood`](../../ml/k_nearest_neighbors_tests.blood)
- Integration test: [`tests/integration/k_nearest_neighbors_pipeline_tests.blood`](../../tests/integration/k_nearest_neighbors_pipeline_tests.blood)
- Blood benchmark: [`benchmarks/blood/k_nearest_neighbors/main.blood`](../../benchmarks/blood/k_nearest_neighbors/main.blood)

Public API:

```text
ml.squared_distance(a: Sample, b: Sample) -> f64 fails { KnnError }
ml.distance(a: Sample, b: Sample) -> f64 fails { KnnError }
ml.predict(train: [Sample], query: Sample, k: u64) -> bool fails { KnnError }
ml.predict_all(train: [Sample], queries: [Sample], k: u64) -> Vec<bool> fails { KnnError }
ml.accuracy(train: [Sample], queries: [Sample], k: u64) -> f64 fails { KnnError }
```

Errors: `KnnError.Empty` (empty training set or query slice), `.BadK` (`k == 0` or `k > train.len()`), `.NotFinite` (NaN or infinite coordinate, or an overflowing distance).

Core of a single prediction (build the neighbour list, sort, vote):

```blood
for i in 0..train.len() {
    neighbors.push(Neighbor {
        dist: squared_distance(train[i], query)?
        index: i
        label: train[i].label
    })
}
neighbors.sort_by { a, b =>
    if a.dist < b.dist {
        .Less
    } else if a.dist > b.dist {
        .Greater
    } else {
        a.index.cmp(b.index)
    }
}
// count votes among neighbors[0..k];
// majority wins, an even-k tie takes neighbors[0].label
```

The training set is validated once per `predict_all` / `accuracy` call; each query is checked through `squared_distance` when its distances are computed.

## 4. Verification

This step added 13 tests (8 unit, 4 comprehensive, and 1 integration); the project now has **144 registered tests** ([`docs/TESTS.md`](../TESTS.md)).

- **Unit (8):** squared and Euclidean distance on the 3-4-5 triangle; `k = 1` returns the nearest label and breaks equal distances by lower training index; majority vote for `k = 3` and `k = 5` plus the nearest-label rule for an even-k 2–2 tie; hand-computed accuracy (`2/3` for `k = 1` and `k = 3`) and `predict_all` output on three queries; `k` equal to the training size reduces to the global majority label; refusal of empty training/query input; refusal of `k = 0` and `k > n`; refusal of NaN coordinates and overflowing distances (`±1e308`).
- **Comprehensive (4):**
  - *XOR capacity:* on the four XOR points, `k = 1` memorizes the training set (accuracy `1.0`) while `k = 3` misclassifies every point (accuracy `0.0`).
  - *Clean clusters:* two clusters around `(2, 2)` and `(−2, −2)` give accuracy `1.0` for `k = 1, 3, 5`.
  - *Order invariance:* reversing the training order does not change any of 40 predictions when there are no distance ties.
  - *Reference holdout accuracies:* on the 300-point deterministic dataset split 200 train / 100 queries, accuracy is `0.90` (`k = 1`), `0.91` (`k = 3`), `0.91` (`k = 5`), `0.89` (`k = 7`), `0.89` (`k = 9`), and `k = 5` predicts 51 positives (all checked to `1e-12`).
- **Integration (1):** builds the 300-point dataset, splits it 200/100, checks the holdout accuracies for `k = 1, 3, 5`, confirms `accuracy > 0.85`, the positive count `51`, and that `predict_all` agrees with `predict` on the first query.

All 144 project tests pass natively and on the VM engine; `blood lint` reports 0 findings.

## 5. Benchmark protocol

The protocol follows [docs/PROJECT.md](../PROJECT.md): identical data and rules in every language, only the timed region inside the clock, 20 timed repetitions after 2 untimed warm-ups in one randomized/interleaved invocation, release builds (order seed and per-repetition order/timeline recorded in the JSON; Student-t 95% CIs, paired bootstrap ratios/differences vs the fastest median, and first-half/second-half drift diagnostics are reported).

- `2400` training points (indices `0 … 2399`) and `600` query points (indices `2400 … 2999`), `k = 5`.
- For each index `i`: `label = (i is even)`. Two uniform values come from an integer mixer: `h0 = (i · 2654435761 + 1013904223) mod 2³²`, `h1 = h0 xor (h0 div 2¹⁶)`, `h2 = (h1 · 1597334677 + 3812015801) mod 2³²`, `u = (h2 xor (h2 div 2¹³)) / 2³²`; `u1` uses `i` and `u2` uses `i + 100003`. Then `x = c + 1.4 · (2u − 1)` with `c = +0.75` for the true class and `−0.75` for the false class.
- The timed region predicts all 600 queries (`predict_all` in Blood; the prediction loop in the other languages). Counting correct predictions and positives happens after the clock. The key `fit_ns` keeps the name used by `scripts/compare.py`; here it measures the query batch.
- All four implementations use squared distances, a full sort of the training set per query, distance ties by lower index, and vote ties by the nearest label. NumPy uses `np.argsort(..., kind="stable")` (stable sort keeps the lower index first on equal distances).

| Item | Value |
| --- | --- |
| Date | 2027-01-01 |
| CPU | Intel Core i7-1065G7 (4 cores, 8 threads) |
| Memory | 15.7 GB |
| Operating system | Windows 10 (19045) x64 |
| Blood | 0.0.30 (`#29ac5249`) |
| clang | 23.1.7 |
| Python / NumPy / matplotlib | 3.11.9 / 2.4.6 / 3.11.2 |

## 6. Results

Timing (20 randomized/interleaved repetitions after 2 warm-ups, milliseconds; 95% t-CI = Student-t 95% confidence interval of the mean):

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `accuracy` | `predicted_true` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.30 (--release) | 133.18 | 147.65 | 150.58 | 164.88 | 17.24 | 155.71 | 13.38 | [149.45, 161.97] | 1.51x | 0.8666666666666667 | 284 |
| C (clang 23.1.7, -O3) | 210.95 | 219.63 | 224.48 | 236.49 | 16.86 | 230.69 | 16.57 | [222.94, 238.45] | 2.25x | 0.8666666666666667 | 284 |
| Python + NumPy | 95.37 | 98.46 | 99.71 | 105.48 | 7.02 | 103.31 | 7.48 | [99.81, 106.81] | 1.00x | 0.8666666666666667 | 284 |
| Python (CPython 3.11) | 746.50 | 763.93 | 789.17 | 843.71 | 79.78 | 813.18 | 64.34 | [783.07, 843.29] | 7.91x | 0.8666666666666667 | 284 |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_k_nearest_neighbors.json`). Maximum absolute first-half/second-half median drift is `9.5%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.30 (--release) median `150.58 ms` (IQR `17.24`, 95% t-CI `[149.45, 161.97]`, samples `0.884x–1.257x` its median); C (clang 23.1.7, -O3) median `224.48 ms` (IQR `16.86`, 95% t-CI `[222.94, 238.45]`, samples `0.940x–1.169x` its median); Python + NumPy median `99.71 ms` (IQR `7.02`, 95% t-CI `[99.81, 106.81]`, samples `0.956x–1.203x` its median); Python (CPython 3.11) median `789.17 ms` (IQR `79.78`, 95% t-CI `[783.07, 843.29]`, samples `0.946x–1.257x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`C peak (bounded heap, clang 23.1.7, -O3)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.30 (--release) `57.54x [53.40, 61.81]`; C (clang 23.1.7, -O3) `87.90x [78.24, 91.66]`; Python + NumPy `40.05x [34.82, 40.90]`; Python (CPython 3.11) `311.25x [274.67, 327.93]`.

Output values (identical in all four implementations; the parity gate in `scripts/compare.py` allows `1e-12` and the observed spread is exactly `0`):

| Quantity | Value | Max spread across implementations |
| --- | ---: | ---: |
| `accuracy` | `0.8666666666666667` | `0` |
| `predicted_true` | `284` | `0` |

The extended `--sweep` check (odd `k = 1..29`, 15 values) also agrees exactly across all four implementations in both `accuracy` and `predicted_true`.

## 7. Figures

Figure 1: decision regions of the `k = 5` classifier on the training set, computed on a `131 × 131` grid over `[-2.6, 2.6]²`; the boundary is smooth outside the overlap square and jagged inside it, where the two classes are indistinguishable.

![k-NN decision regions](figures/blood/k_nearest_neighbors_boundary.png)

Figure 2: holdout accuracy for `k ∈ {1, 3, 5, 7, 9, 15, 25}`; accuracy stays between `0.860` and `0.877`, below the analytical Bayes accuracy `≈ 0.892`.

![Accuracy versus k](figures/blood/k_nearest_neighbors_accuracy.png)

Figure 3: median prediction time per implementation (logarithmic horizontal axis, from `results/tmp/compare_k_nearest_neighbors.json`).

![Median prediction time comparison](figures/blood/k_nearest_neighbors_timing.png)

Figure 4: holdout accuracy for every odd `k` from 1 to 29, one curve per implementation (`--sweep` mode, 600 queries), rendered in Blood with hemocharts. All four implementations produce the same value at every `k` (maximum spread exactly `0`); the accuracy ranges from `0.8600` at `k = 9` to `0.8867` at `k = 29`, staying close to the analytical Bayes accuracy `≈ 0.892`.

![Accuracy for each implementation across k](figures/blood/k_nearest_neighbors_k_sweep.png)

Figure 5: run-to-run timing distribution (each timed sample divided by that implementation's median; `1.0` = median). Normalized sample ranges: Blood `0.884x–1.257x`, C `0.940x–1.169x`, NumPy `0.956x–1.203x`, Python `0.946x–1.257x`. Order seed `20261230`, max first/second-half drift `9.5%` (no warning); raw samples and the per-repetition timeline are in `results/tmp/compare_k_nearest_neighbors.json`.

![Run-to-run timing distribution](figures/blood/runtime_k_nearest_neighbors.png)

Figures 1-3 and 5 are drawn by `scripts/plot_k_nearest_neighbors.py` with matplotlib 3.11.2; Figure 4 is rendered in Blood by the `charts` package with hemocharts 0.1.0 (commit `82cee46`, MIT, pinned in `package.lock`). The cross-algorithm summary chart is in the [README](../../README.md).

## 8. Discussion

- **NumPy exact is fastest in the core table (`99.71 ms`, 1.00x).** Blood follows at `150.58 ms` (1.51x core median, IQR `17.24`), C exact at `224.48 ms` (2.25x), and pure Python at `789.17 ms` (7.91x). Paired bootstrap ratios vs the fastest implementation overall (C peak) are stored in JSON and summarized in the timing-design paragraph above. Summing the 600 query rows dominates the native timings, and the exact-parity baselines keep their deterministic tie rules.
- **The exact-parity C baseline is still dominated by `qsort`'s function-pointer comparator; the peak track fixes that.** In the [peak track](peak-track.md), C with a bounded max-heap takes `2.57 ms` (`58.5x` faster than Blood's unchanged full-sort implementation `150.58 ms` and `87.3x` faster than C exact `224.48 ms`) and NumPy `argpartition` takes `30.11 ms` (`3.3x` faster than NumPy exact `99.71 ms` and `5.0x` faster than Blood), both with identical predictions (`accuracy = 0.8667`, `predicted_true = 284`). Blood's library still sorts all neighbours per query; adding partial selection to Blood is tracked as follow-up work.
- **Pure Python is `7.91x` slower than the fastest core median** (`789.17 ms`) because each of the 1.44 million distance evaluations and the 600 sorts run in the interpreter.
- **The empirical accuracy agrees with theory.** The Bayes accuracy of the overlapping uniform squares is `≈ 0.892`; the `k = 5` holdout accuracy `0.8667` on 600 queries is within about 0.025 of it, the original accuracy-versus-`k` curve stays in `[0.860, 0.877]`, and the extended sweep over odd `k = 1..29` stays in `[0.8600, 0.8867]`. All four implementations agree exactly at every `k` (Figure 4).
- **Across the first four reports**, the ordering depends on the workload: Report 1 has NumPy `12.63x` behind the fastest core median; Report 2 has NumPy leading C and Blood on the one-shot reduction; Report 3 has NumPy `4.40x` behind the fastest median; Report 4 has NumPy exact fastest in the core table, while the peak track shows how much of the remaining gap is algorithm choice. The workload shape, not the language label, decides the ranking; the [README](../../README.md) summarizes all nine benchmarks in one chart.

## 9. Limitations

- One Windows machine; results do not generalize to other hardware or operating systems.
- Synthetic overlapping uniform squares generated from an integer mixer, not a real dataset.
- Blood's library implementation is brute-force full sort per query (`O(n log n)` per query); spatial indexes (kd-trees, ball trees) and a Blood partial-selection implementation are not included. The [peak track](peak-track.md) adds bounded-heap C and `argpartition` NumPy baselines, and the [scaling study](scaling.md) shows the resulting gap grows with `n`.
- Only two features and two classes; k-NN degrades in high dimensions (Hastie et al. 2009, Section 2.5), which this benchmark does not explore.
- The exact-parity C baseline pays for `qsort`'s function-pointer comparator; the peak track shows bounded-heap C is about `70.9x` faster than Blood on this workload with identical predictions.
- Twenty randomized/interleaved timed repetitions after two warm-ups are reported with Student-t 95% CIs, paired bootstrap intervals, and drift diagnostics; the exact-parity table retains the C `qsort` and NumPy `argsort` baselines as the numerical reference.
- History and sweep runs are single untimed runs; they check parity and the accuracy curve, not speed.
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
python scripts\compare.py k_nearest_neighbors --runs 20 --warmups 2
python scripts\plot_k_nearest_neighbors.py
# after compare.py has been run for all nine benchmarks (see docs/SETUP.md, "Reproduce all benchmarks and figures"):
python scripts\prepare_chart_data.py
blood run charts.main
```

Baseline implementations:

- [`benchmarks/blood/k_nearest_neighbors/main.blood`](../../benchmarks/blood/k_nearest_neighbors/main.blood)
- [`benchmarks/python/k_nearest_neighbors.py`](../../benchmarks/python/k_nearest_neighbors.py)
- [`benchmarks/python/k_nearest_neighbors_numpy.py`](../../benchmarks/python/k_nearest_neighbors_numpy.py)
- [`benchmarks/c/k_nearest_neighbors.c`](../../benchmarks/c/k_nearest_neighbors.c)

## References

- E. Fix and J. L. Hodges Jr., "Discriminatory Analysis. Nonparametric Discrimination: Consistency Properties," Report No. 4, Project 21-49-004, USAF School of Aviation Medicine, Randolph Field, Texas, February 1951; reprinted in *International Statistical Review* 57(3), 1989. DOI: <https://doi.org/10.2307/1403797>.
- T. M. Cover and P. E. Hart, "Nearest neighbor pattern classification," *IEEE Transactions on Information Theory* 13(1), 1967, pp. 21–27. DOI: <https://doi.org/10.1109/TIT.1967.1053964>.
- T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*, 2nd ed., Springer, 2009: Section 2.3.2 (Nearest-Neighbor Methods, p. 14), Section 2.5 (Local Methods in High Dimensions, p. 22), and Section 13.3 (k-Nearest-Neighbor Classifiers, p. 463). DOI: <https://doi.org/10.1007/978-0-387-84858-7>.
- Blood language repository and documentation: <https://github.com/anomalyco/blood>.
