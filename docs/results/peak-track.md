# Peak/Idiomatic Track: Removing Exact-Parity Distortions from Baselines

**Date:** 2026-12-30 **Scope:** k-NN, k-means, and CART with vectorized NumPy and optimized
C baselines **Status:** complete; all 144 registered tests pass natively and on the VM
engine.

## 1. Motivation

The exact-parity baselines used in the nine main reports reproduce scalar summation order
and tie rules bit-for-bit, which is what makes the numerical parity gate strong. For three
workloads those constraints also made the baselines slower than necessary:

- k-NN's C baseline sorts all training points per query with `qsort`; NumPy uses
  `np.argsort` for every query.
- k-means's NumPy baseline computes the weighted k-means++ draw and the inertia sum with
  sequential Python loops (`for value in nearest: total += float(value)` and the scan for
  the weighted pick), even though the distance and centroid steps are vectorized.
- CART's NumPy baseline evaluates every candidate split threshold in a Python loop with
  exact Python-integer rational comparisons.

This track keeps the same data, hyperparameters, tie semantics, and accuracy evidence, but
uses idiomatic implementations for the baselines so the comparison is not dominated by
those artifacts. Blood is unchanged (still the `ml` library implementation).

## 2. Protocol

- **k-NN (2,400 train / 600 queries, `k = 5`):** C peak uses a bounded size-`k` max-heap
  ordered by `(distance, training index)`, so it never sorts the full training set
  (`benchmarks/c/k_nearest_neighbors_peak.c`). NumPy peak computes one query against the
  training arrays with `argpartition`, sorts only the selected candidates by `(distance,
  index)`, and falls back to a full stable lexicographic sort for a query only if more than
  `k` points share the boundary distance (`benchmarks/python/k_nearest_neighbors_peak.py`).
  Tie rules are identical to the main benchmark; accuracy and `predicted_true` must match
  exactly.
- **k-Means (12,000 points, `k = 6`, 36 iterations, seed 7):** NumPy peak replaces the
  Python cumulative-sum scan with `np.cumsum` + `np.searchsorted` (with the same
  last-positive fallback), replaces the inertia loop with `np.sum`, and computes distances
  as `data_sq + centroid_sq - 2 * data @ centroids.T` clamped at zero
  (`benchmarks/python/k_means_peak.py`). k-means++ selection, empty-cluster repair, and the
  update order are unchanged; outputs must pass the `1e-12` parity gate.
- **CART (10,000 train / 2,500 test, depth 6, leaf 5):** NumPy peak sorts each feature once
  per node, computes cumulative counts and all Gini numerators/denominators as NumPy
  arrays, picks the best threshold per feature by vectorized `argmin` of the float score,
  and compares the two feature winners with the exact rational helper
  (`benchmarks/python/decision_tree_peak.py`). The benchmark tree outputs must match the
  exact-parity tree.
- **Timing:** each benchmark runs all of its core and peak rows in one invocation with 20
  timed repetitions after 2 untimed warm-ups and a randomized/interleaved order per
  repetition (Windows 10 19045, Intel Core i7-1065G7, Blood 0.0.26, clang 23.1.7,
  Python 3.11.9, NumPy 2.4.6); only the fit/query region is timed. `scripts/compare.py`
  records the order/timeline, enforces parity across all implementations and runs, reports
  Student-t 95% CIs and paired bootstrap ratios vs the fastest median, and flags
  first-half/second-half drift.
- **Accuracy evidence:** in addition to the shared parity gate, the peak track checks that
  k-NN predictions (`accuracy = 0.8666666666666667`, `predicted_true = 284`), k-means
  iterations/inertia/centroids, and the CART tree (`nodes = 61`, `leaves = 31`, root
  threshold `-0.3175624399445951`, accuracies `0.9774`/`0.9732`, `predicted_true = 1264`)
  agree with the exact-parity implementations; the observed differences are recorded below.

## 3. Results

### 3.1 k-NN

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `accuracy` | `predicted_true` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.26 (--release) | 125.40 | 145.09 | 149.69 | 153.37 | 8.28 | 150.88 | 12.59 | [144.99, 156.78] | 66.63x | 0.8666666666666667 | 284 |
| C (clang 23.1.7, -O3) | 198.87 | 204.69 | 207.91 | 220.40 | 15.71 | 213.33 | 12.03 | [207.70, 218.96] | 92.55x | 0.8666666666666667 | 284 |
| C peak (bounded heap, clang 23.1.7, -O3) | 2.12 | 2.22 | 2.25 | 2.48 | 0.26 | 2.42 | 0.41 | [2.23, 2.61] | 1.00x | 0.8666666666666667 | 284 |
| Python + NumPy | 86.92 | 93.42 | 95.59 | 100.86 | 7.44 | 99.69 | 12.26 | [93.95, 105.43] | 42.55x | 0.8666666666666667 | 284 |
| Python + NumPy peak (argpartition) | 26.42 | 27.97 | 28.93 | 30.07 | 2.10 | 29.23 | 2.11 | [28.24, 30.22] | 12.88x | 0.8666666666666667 | 284 |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_k_nearest_neighbors.json`). Maximum absolute first-half/second-half median drift is `4.8%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.26 (--release) median `149.69 ms` (IQR `8.28`, 95% t-CI `[144.99, 156.78]`, samples `0.838x–1.169x` its median); C (clang 23.1.7, -O3) median `207.91 ms` (IQR `15.71`, 95% t-CI `[207.70, 218.96]`, samples `0.957x–1.147x` its median); C peak (bounded heap, clang 23.1.7, -O3) median `2.25 ms` (IQR `0.26`, 95% t-CI `[2.23, 2.61]`, samples `0.943x–1.626x` its median); Python + NumPy median `95.59 ms` (IQR `7.44`, 95% t-CI `[93.95, 105.43]`, samples `0.909x–1.439x` its median); Python + NumPy peak (argpartition) median `28.93 ms` (IQR `2.10`, 95% t-CI `[28.24, 30.22]`, samples `0.913x–1.238x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`C peak (bounded heap, clang 23.1.7, -O3)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.26 (--release) `65.46x [61.67, 68.80]`; C (clang 23.1.7, -O3) `91.81x [86.03, 96.35]`; C peak (bounded heap, clang 23.1.7, -O3) `1.00x [1.00, 1.00]`; Python + NumPy `42.80x [40.69, 43.76]`; Python + NumPy peak (argpartition) `12.63x [11.71, 13.44]`.

- **C peak (bounded heap) takes `2.25 ms`, about `92.5x` faster than C exact (`207.91 ms`) and `66.6x` faster than Blood (`149.69 ms`).** NumPy peak (`28.93 ms`) is `3.3x` faster than NumPy exact (`95.59 ms`) and `5.2x` faster than Blood. All variants return the same `accuracy = 0.8666666666666667` and `predicted_true = 284` (parity spread 0). Blood's library implementation still sorts every training point per query, so a Blood-side partial-selection implementation remains a separate follow-up.

### 3.2 k-Means

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `iterations` | `inertia` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.26 (--release) | 7.06 | 7.46 | 8.04 | 8.59 | 1.14 | 8.37 | 1.45 | [7.70, 9.05] | 2.20x | 36 | 127698.20244749759 |
| C (clang 23.1.7, -O3) | 3.25 | 3.48 | 3.65 | 4.32 | 0.84 | 3.92 | 0.64 | [3.62, 4.22] | 1.00x | 36 | 127698.20244749759 |
| Python + NumPy | 151.07 | 166.84 | 171.74 | 185.84 | 19.00 | 179.09 | 23.10 | [168.28, 189.90] | 47.04x | 36 | 127698.20244749759 |
| Python + NumPy peak (vectorized k-means++) | 83.74 | 90.65 | 93.01 | 95.73 | 5.08 | 94.87 | 8.10 | [91.08, 98.66] | 25.47x | 36 | 127698.20244749753 |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_k_means.json`). Maximum absolute first-half/second-half median drift is `9.2%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.26 (--release) median `8.04 ms` (IQR `1.14`, 95% t-CI `[7.70, 9.05]`, samples `0.879x–1.630x` its median); C (clang 23.1.7, -O3) median `3.65 ms` (IQR `0.84`, 95% t-CI `[3.62, 4.22]`, samples `0.891x–1.552x` its median); Python + NumPy median `171.74 ms` (IQR `19.00`, 95% t-CI `[168.28, 189.90]`, samples `0.880x–1.346x` its median); Python + NumPy peak (vectorized k-means++) median `93.01 ms` (IQR `5.08`, 95% t-CI `[91.08, 98.66]`, samples `0.900x–1.283x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`Rust safe (rustc 1.101.0, -C opt-level=3)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.26 (--release) `2.39x [2.23, 2.53]`; C (clang 23.1.7, -O3) `1.09x [1.04, 1.23]`; Python + NumPy `50.98x [47.91, 54.05]`; Python + NumPy peak (vectorized k-means++) `27.55x [26.51, 28.36]`.

- **Vectorized NumPy k-means drops from `171.74 ms` to `93.01 ms` (`1.85x` faster), but is still `25.5x` slower than C (`3.65 ms`) and `11.6x` slower than Blood (`8.04 ms`).** Removing the sequential k-means++/inertia loops helps, but 36 Lloyd iterations of small-array NumPy dispatches still dominate. All fields pass the `1e-12` gate: `iterations = 36`, centroids match, and the vectorized inertia differs only at round-off level (`5.82e-11` absolute, `4.56e-16` relative across the consolidated rows).

### 3.3 Decision tree

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `nodes` | `leaves` | `train_accuracy` | `test_accuracy` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.26 (--release) | 12.39 | 13.64 | 14.62 | 15.51 | 1.87 | 14.59 | 1.32 | [13.97, 15.21] | 1.05x | 61 | 31 | 0.9774 | 0.9732 |
| C (clang 23.1.7, -O3) | 12.77 | 13.65 | 14.19 | 14.67 | 1.03 | 14.21 | 0.90 | [13.79, 14.64] | 1.02x | 61 | 31 | 0.9774 | 0.9732 |
| Python + NumPy | 90.17 | 93.14 | 95.82 | 97.73 | 4.59 | 97.89 | 9.57 | [93.42, 102.37] | 6.90x | 61 | 31 | 0.9774 | 0.9732 |
| Python + NumPy peak (vectorized Gini) | 12.58 | 13.41 | 13.88 | 14.66 | 1.25 | 14.41 | 2.28 | [13.34, 15.48] | 1.00x | 61 | 31 | 0.9774 | 0.9732 |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_decision_tree.json`). Maximum absolute first-half/second-half median drift is `5.9%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.26 (--release) median `14.62 ms` (IQR `1.87`, 95% t-CI `[13.97, 15.21]`, samples `0.847x–1.213x` its median); C (clang 23.1.7, -O3) median `14.19 ms` (IQR `1.03`, 95% t-CI `[13.79, 14.64]`, samples `0.900x–1.140x` its median); Python + NumPy median `95.82 ms` (IQR `4.59`, 95% t-CI `[93.42, 102.37]`, samples `0.941x–1.418x` its median); Python + NumPy peak (vectorized Gini) median `13.88 ms` (IQR `1.25`, 95% t-CI `[13.34, 15.48]`, samples `0.906x–1.698x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`Python + NumPy peak (vectorized Gini)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.26 (--release) `1.09x [0.96, 1.10]`; C (clang 23.1.7, -O3) `1.03x [0.94, 1.07]`; Python + NumPy `7.06x [6.73, 7.28]`; Python + NumPy peak (vectorized Gini) `1.00x [1.00, 1.00]`.

- **Vectorized NumPy CART drops from `95.82 ms` to `13.88 ms` (`6.90x` faster) and is the fastest row in the combined JSON (`0.95x` Blood `14.62 ms`, `0.98x` C `14.19 ms`).** The tree fields are identical to the exact-parity baseline: `nodes = 61`, `leaves = 31`, root threshold `-0.3175624399445951`, train/holdout accuracy `0.9774`/`0.9732`, `predicted_true = 1264` (parity spread 0 on all eight fields).

![Exact-parity vs peak baselines](figures/blood/peak_track.png)

*Figure 1: median fit/query time of exact-parity and peak implementations on a logarithmic axis (`scripts/plot_supplement.py`, from the consolidated `compare_k_nearest_neighbors.json`, `compare_k_means.json`, and `compare_decision_tree.json` files).*

## 4. Interpretation

- **CART NumPy closes the gap and now leads.** Removing the per-candidate Python rational loop brings vectorized NumPy CART to `13.88 ms`, ahead of Blood `14.62 ms` and C `14.19 ms`, while producing the identical tree and predictions. The paired bootstrap Blood/NumPy-peak ratio is `1.09x [0.96, 1.10]` (stored in JSON), so the small ordering difference remains within paired uncertainty despite the lower marginal median.
- **k-NN is a two-track lesson.** The exact-parity C baseline's `qsort` and NumPy's per-query `argsort` are both order-of-magnitude slower than the bounded-heap C and `argpartition` NumPy versions. Blood's unchanged full-sort implementation (`149.69 ms`) is slower than both peak baselines; the core table orders NumPy exact (`95.59 ms`) ahead of Blood and C exact (`207.91 ms`), reflecting the baseline algorithms, not just language speed.
- **k-Means NumPy improves but remains dispatch-bound.** Vectorizing k-means++ and inertia removes the sequential Python loops, yet 36 Lloyd iterations of small NumPy operations still cost much more than the tight C/Blood loops (`93.01 ms` vs C `3.65 ms` and Blood `8.04 ms`). This is a property of NumPy's per-iteration overhead, not a parity artifact.
- **Correctness is preserved.** The peak k-NN and CART outputs are identical to the exact-parity outputs on every benchmark field; the peak k-means inertia differs only at round-off level (`5.82e-11` absolute, `4.56e-16` relative) while iterations and centroids agree within the harness tolerance. The exact-parity track remains the primary numerical reference.

## 5. Limitations

- Only the three workloads where the review identified exact-parity distortions are in the
  peak track; other NumPy/C baselines were already close to idiomatic.
- The peak k-means baseline still uses a Python loop over the `k = 6` clusters and small
  NumPy arrays per iteration; it is not claimed to be the fastest possible NumPy k-means.
- The peak CART baseline selects the within-feature threshold using float64 scores and
  reserves exact rational comparison for the two feature winners; the benchmark tree is
  identical, but pathological near-ties within one feature would need an exact tie pass.
- Peak NumPy k-NN builds a `600 x 2400` distance matrix in the fixed-size run; memory
  scales with `n_query * n_train` and would need batching for larger inputs (the scaling
  study uses per-query selection instead).
- Single Windows machine; one randomized/interleaved invocation per benchmark with 20
  repetitions; run-to-run dispersion, Student-t CIs, paired bootstrap ratios, and drift
  diagnostics are reported in the tables and the JSON files.

## 6. Reproducibility

```powershell
. .\scripts\env.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\compare.py k_nearest_neighbors --runs 20 --warmups 2
python scripts\compare.py k_means --runs 20 --warmups 2
python scripts\compare.py decision_tree --runs 20 --warmups 2
python scripts\plot_supplement.py
```

Baseline implementations:

- [`benchmarks/c/k_nearest_neighbors_peak.c`](../../benchmarks/c/k_nearest_neighbors_peak.c)
- [`benchmarks/python/k_nearest_neighbors_peak.py`](../../benchmarks/python/k_nearest_neighbors_peak.py)
- [`benchmarks/python/k_means_peak.py`](../../benchmarks/python/k_means_peak.py)
- [`benchmarks/python/decision_tree_peak.py`](../../benchmarks/python/decision_tree_peak.py)
