# Peak/Idiomatic Track: Removing Exact-Parity Distortions from Baselines

**Date:** 2026-12-30 **Scope:** k-NN, k-means, and CART with vectorized NumPy and optimized
C baselines **Status:** complete; all 143 registered tests pass natively and on the VM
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
- **Timing:** 20 timed runs after 2 untimed warm-ups in the same unified session as the
  main reports (Windows 10 19045, Intel Core i7-1065G7, Blood 0.0.26, clang 23.1.7,
  Python 3.11.9, NumPy 2.4.6); only the fit/query region is timed. `scripts/compare.py`
  enforces parity across all implementations and all runs.
- **Accuracy evidence:** in addition to the shared parity gate, the peak track checks that
  k-NN predictions (`accuracy = 0.8666666666666667`, `predicted_true = 284`), k-means
  iterations/inertia/centroids, and the CART tree (`nodes = 61`, `leaves = 31`, root
  threshold `-0.3175624399445951`, accuracies `0.9774`/`0.9732`, `predicted_true = 1264`)
  agree with the exact-parity implementations; the observed differences are recorded below.

## 3. Results

### 3.1 k-NN

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% CI of mean | Slowdown | `accuracy` | `predicted_true` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.26 (--release) | 135.54 | 171.78 | 205.76 | 230.50 | 58.72 | 203.36 | 43.82 | [184.15, 222.56] | 70.59x | 0.8666666666666667 | 284 |
| C exact (qsort, clang 23.1.7, -O3) | 202.47 | 209.39 | 214.85 | 226.57 | 17.18 | 218.24 | 12.16 | [212.91, 223.57] | 73.71x | 0.8666666666666667 | 284 |
| C peak (bounded heap, clang 23.1.7, -O3) | 2.71 | 2.83 | 2.91 | 3.19 | 0.36 | 3.02 | 0.28 | [2.90, 3.15] | 1.00x | 0.8666666666666667 | 284 |
| Python + NumPy exact (argsort) | 95.13 | 106.26 | 127.32 | 141.47 | 35.20 | 126.12 | 22.23 | [116.38, 135.86] | 43.68x | 0.8666666666666667 | 284 |
| Python + NumPy peak (argpartition) | 29.54 | 31.36 | 34.27 | 41.80 | 10.44 | 39.21 | 13.95 | [33.10, 45.33] | 11.76x | 0.8666666666666667 | 284 |

- **C peak (bounded heap) takes `2.91 ms`, about `73.7x` faster than C exact (`214.85 ms`) and `70.6x` faster than Blood (`205.76 ms`).** NumPy peak (`34.27 ms`) is `3.7x` faster than NumPy exact (`127.32 ms`) and `6.0x` faster than Blood. All variants return the same `accuracy = 0.8666666666666667` and `predicted_true = 284` (parity spread 0). Blood's library implementation still sorts every training point per query, so a Blood-side partial-selection implementation remains a separate follow-up.

### 3.2 k-Means

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% CI of mean | Slowdown | `iterations` | `inertia` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.26 (--release) | 7.85 | 8.17 | 8.59 | 8.97 | 0.80 | 8.74 | 0.77 | [8.40, 9.08] | 2.10x | 36 | 127698.20244749759 |
| C (clang 23.1.7, -O3) | 4.01 | 4.04 | 4.08 | 4.26 | 0.22 | 4.18 | 0.20 | [4.09, 4.26] | 1.00x | 36 | 127698.20244749759 |
| Python + NumPy exact | 153.70 | 157.96 | 174.48 | 185.33 | 27.37 | 174.36 | 17.46 | [166.71, 182.02] | 42.76x | 36 | 127698.20244749759 |
| Python + NumPy peak (vectorized k-means++) | 88.85 | 94.84 | 99.47 | 110.83 | 16.00 | 104.55 | 16.34 | [97.39, 111.71] | 24.38x | 36 | 127698.20244749753 |

- **Vectorized NumPy k-means drops from `174.48 ms` to `99.47 ms` (`1.75x` faster), but is still `24.4x` slower than C (`4.08 ms`) and `11.6x` slower than Blood (`8.59 ms`).** Removing the sequential k-means++/inertia loops helps, but 36 Lloyd iterations of small-array NumPy dispatches still dominate. All 14 fields pass the `1e-12` gate: `iterations = 36`, centroids match, and the vectorized inertia differs only at round-off level (`5.82e-11` absolute).

### 3.3 Decision tree

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% CI of mean | Slowdown | `nodes` | `leaves` | `train_accuracy` | `test_accuracy` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.26 (--release) | 13.90 | 14.42 | 14.72 | 14.89 | 0.47 | 14.62 | 0.36 | [14.46, 14.78] | 1.00x | 61 | 31 | 0.9774 | 0.9732 |
| C (clang 23.1.7, -O3) | 15.25 | 15.29 | 15.37 | 15.44 | 0.14 | 15.52 | 0.49 | [15.30, 15.73] | 1.04x | 61 | 31 | 0.9774 | 0.9732 |
| Python + NumPy exact | 90.38 | 94.66 | 102.91 | 115.30 | 20.63 | 107.90 | 18.80 | [99.66, 116.14] | 6.99x | 61 | 31 | 0.9774 | 0.9732 |
| Python + NumPy peak (vectorized Gini) | 17.06 | 18.64 | 21.97 | 22.87 | 4.23 | 21.20 | 2.58 | [20.07, 22.33] | 1.49x | 61 | 31 | 0.9774 | 0.9732 |

- **Vectorized NumPy CART drops from `102.91 ms` to `21.97 ms` (`4.7x` faster) and comes within `1.49x` of the fastest median (Blood `14.72 ms`; C `15.37 ms`).** The tree fields are identical to the exact-parity baseline: `nodes = 61`, `leaves = 31`, root threshold `-0.3175624399445951`, train/holdout accuracy `0.9774`/`0.9732`, `predicted_true = 1264` (parity spread 0 on all eight fields).

![Exact-parity vs peak baselines](figures/blood/peak_track.png)

*Figure 1: median fit/query time of exact-parity and peak implementations on a logarithmic axis (`scripts/plot_supplement.py`, from the three `compare_*_peak.json` files).*

## 4. Interpretation

- **CART NumPy closes most of the gap.** Removing the per-candidate Python rational loop
  brings vectorized NumPy CART to `1.49x` the fastest median (`21.97 ms` vs Blood
  `14.72 ms` and C `15.37 ms`) while producing the identical tree and predictions.
- **k-NN is a two-track lesson.** The exact-parity C baseline's `qsort` and NumPy's
  per-query `argsort` are both order-of-magnitude slower than the bounded-heap C and
  `argpartition` NumPy versions. Blood's unchanged full-sort implementation is slower than
  both peak baselines; the original main-table ordering (Blood faster than C exact, NumPy
  exact and Blood close) reflects the baseline algorithm, not just language speed.
- **k-Means NumPy improves but remains dispatch-bound.** Vectorizing k-means++ and inertia
  removes the sequential Python loops, yet 36 Lloyd iterations of small NumPy operations
  still cost much more than the tight C/Blood loops. This is a property of NumPy's
  per-iteration overhead, not a parity artifact.
- **Correctness is preserved.** The peak k-NN and CART outputs are identical to the
  exact-parity outputs on every benchmark field; the peak k-means inertia differs only at
  round-off level (`~6e-11` absolute, `~4.6e-16` relative) while iterations and centroids
  agree within the harness tolerance. Exact-parity track remains the primary numerical
  reference.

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
- Single Windows machine and unified-session session; run-to-run dispersion is reported in
  each table and the raw samples are in the JSON files.

## 6. Reproducibility

```powershell
. .\scripts\env.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\compare.py k_nearest_neighbors_peak --runs 20 --warmups 2
python scripts\compare.py k_means_peak --runs 20 --warmups 2
python scripts\compare.py decision_tree_peak --runs 20 --warmups 2
python scripts\plot_supplement.py
```

Baseline implementations:

- [`benchmarks/c/k_nearest_neighbors_peak.c`](../../benchmarks/c/k_nearest_neighbors_peak.c)
- [`benchmarks/python/k_nearest_neighbors_peak.py`](../../benchmarks/python/k_nearest_neighbors_peak.py)
- [`benchmarks/python/k_means_peak.py`](../../benchmarks/python/k_means_peak.py)
- [`benchmarks/python/decision_tree_peak.py`](../../benchmarks/python/decision_tree_peak.py)
