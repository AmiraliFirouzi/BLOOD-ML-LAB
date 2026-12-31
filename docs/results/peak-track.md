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
  repetition (Windows 10 19045, Intel Core i7-1065G7, Blood 0.0.28, clang 23.1.7,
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
| Blood 0.0.28 (--release) | 144.59 | 167.43 | 172.31 | 185.49 | 18.06 | 183.44 | 29.28 | [169.74, 197.14] | 70.78x | 0.8666666666666667 | 284 |
| C (clang 23.1.7, -O3) | 198.67 | 205.75 | 208.60 | 231.28 | 25.53 | 223.74 | 33.35 | [208.13, 239.35] | 85.69x | 0.8666666666666667 | 284 |
| C peak (bounded heap, clang 23.1.7, -O3) | 2.16 | 2.28 | 2.43 | 2.67 | 0.38 | 2.62 | 0.62 | [2.33, 2.91] | 1.00x | 0.8666666666666667 | 284 |
| Python + NumPy | 89.77 | 92.82 | 96.15 | 108.75 | 15.93 | 106.63 | 25.53 | [94.68, 118.58] | 39.50x | 0.8666666666666667 | 284 |
| Python + NumPy peak (argpartition) | 30.31 | 31.93 | 32.24 | 36.44 | 4.52 | 36.91 | 11.18 | [31.68, 42.14] | 13.24x | 0.8666666666666667 | 284 |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_k_nearest_neighbors.json`). Maximum absolute first-half/second-half median drift is `10.1%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.28 (--release) median `172.31 ms` (IQR `18.06`, 95% t-CI `[169.74, 197.14]`, samples `0.839x–1.520x` its median); C (clang 23.1.7, -O3) median `208.60 ms` (IQR `25.53`, 95% t-CI `[208.13, 239.35]`, samples `0.952x–1.570x` its median); C peak (bounded heap, clang 23.1.7, -O3) median `2.43 ms` (IQR `0.38`, 95% t-CI `[2.33, 2.91]`, samples `0.887x–2.007x` its median); Python + NumPy median `96.15 ms` (IQR `15.93`, 95% t-CI `[94.68, 118.58]`, samples `0.934x–2.037x` its median); Python + NumPy peak (argpartition) median `32.24 ms` (IQR `4.52`, 95% t-CI `[31.68, 42.14]`, samples `0.940x–2.492x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`C peak (bounded heap, clang 23.1.7, -O3)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.28 (--release) `71.57x [67.24, 76.78]`; C (clang 23.1.7, -O3) `88.58x [84.66, 92.36]`; C peak (bounded heap, clang 23.1.7, -O3) `1.00x [1.00, 1.00]`; Python + NumPy `40.26x [38.25, 42.68]`; Python + NumPy peak (argpartition) `13.92x [13.46, 14.68]`.

- **C peak (bounded heap) takes `2.43 ms`, about `85.8x` faster than C exact (`208.60 ms`) and `70.9x` faster than Blood (`172.31 ms`).** NumPy peak (`32.24 ms`) is `3.0x` faster than NumPy exact (`96.15 ms`) and `5.3x` faster than Blood. All variants return the same `accuracy = 0.8666666666666667` and `predicted_true = 284` (parity spread 0). Blood's library implementation still sorts every training point per query, so a Blood-side partial-selection implementation remains a separate follow-up.

### 3.2 k-Means

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `iterations` | `inertia` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.28 (--release) | 17.14 | 18.89 | 20.42 | 23.38 | 4.50 | 21.56 | 3.87 | [19.75, 23.37] | 1.79x | 36 | 127698.20244749759 |
| C (clang 23.1.7, -O3) | 9.43 | 10.80 | 11.43 | 13.00 | 2.20 | 12.09 | 2.21 | [11.05, 13.12] | 1.00x | 36 | 127698.20244749759 |
| Python + NumPy | 167.98 | 186.55 | 212.19 | 234.89 | 48.34 | 216.00 | 42.09 | [196.30, 235.70] | 18.57x | 36 | 127698.20244749759 |
| Python + NumPy peak (vectorized k-means++) | 98.24 | 101.45 | 108.33 | 121.40 | 19.95 | 115.65 | 18.97 | [106.77, 124.52] | 9.48x | 36 | 127698.20244749753 |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_k_means.json`). Maximum absolute first-half/second-half median drift is `13.4%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.28 (--release) median `20.42 ms` (IQR `4.50`, 95% t-CI `[19.75, 23.37]`, samples `0.839x–1.571x` its median); C (clang 23.1.7, -O3) median `11.43 ms` (IQR `2.20`, 95% t-CI `[11.05, 13.12]`, samples `0.825x–1.516x` its median); Python + NumPy median `212.19 ms` (IQR `48.34`, 95% t-CI `[196.30, 235.70]`, samples `0.792x–1.667x` its median); Python + NumPy peak (vectorized k-means++) median `108.33 ms` (IQR `19.95`, 95% t-CI `[106.77, 124.52]`, samples `0.907x–1.489x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`C (clang 23.1.7, -O3)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.28 (--release) `1.77x [1.59, 1.84]`; C (clang 23.1.7, -O3) `1.00x [1.00, 1.00]`; Python + NumPy `17.99x [17.53, 18.43]`; Python + NumPy peak (vectorized k-means++) `9.97x [9.18, 10.35]`.

- **Vectorized NumPy k-means drops from `212.19 ms` to `108.33 ms` (`1.96x` faster), but is still `9.5x` slower than C (`11.43 ms`) and `5.3x` slower than Blood (`20.42 ms`).** Removing the sequential k-means++/inertia loops helps, but 36 Lloyd iterations of small-array NumPy dispatches still dominate. All fields pass the `1e-12` gate: `iterations = 36`, centroids match, and the vectorized inertia differs only at round-off level (`5.82e-11` absolute, `4.56e-16` relative across the consolidated rows).

### 3.3 Decision tree

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `nodes` | `leaves` | `train_accuracy` | `test_accuracy` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.28 (--release) | 17.05 | 18.62 | 20.20 | 22.29 | 3.67 | 20.49 | 2.49 | [19.33, 21.66] | 1.27x | 61 | 31 | 0.9774 | 0.9732 |
| C (clang 23.1.7, -O3) | 14.35 | 15.07 | 15.92 | 16.84 | 1.77 | 16.21 | 1.42 | [15.55, 16.88] | 1.00x | 61 | 31 | 0.9774 | 0.9732 |
| Python + NumPy | 101.11 | 105.32 | 109.46 | 111.84 | 6.52 | 109.35 | 5.80 | [106.63, 112.06] | 6.88x | 61 | 31 | 0.9774 | 0.9732 |
| Python + NumPy peak (vectorized Gini) | 14.79 | 15.83 | 17.01 | 18.06 | 2.22 | 17.22 | 1.97 | [16.30, 18.14] | 1.07x | 61 | 31 | 0.9774 | 0.9732 |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_decision_tree.json`). Maximum absolute first-half/second-half median drift is `9.1%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.28 (--release) median `20.20 ms` (IQR `3.67`, 95% t-CI `[19.33, 21.66]`, samples `0.844x–1.244x` its median); C (clang 23.1.7, -O3) median `15.92 ms` (IQR `1.77`, 95% t-CI `[15.55, 16.88]`, samples `0.902x–1.225x` its median); Python + NumPy median `109.46 ms` (IQR `6.52`, 95% t-CI `[106.63, 112.06]`, samples `0.924x–1.131x` its median); Python + NumPy peak (vectorized Gini) median `17.01 ms` (IQR `2.22`, 95% t-CI `[16.30, 18.14]`, samples `0.870x–1.337x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`C (clang 23.1.7, -O3)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.28 (--release) `1.22x [1.19, 1.29]`; C (clang 23.1.7, -O3) `1.00x [1.00, 1.00]`; Python + NumPy `6.91x [6.70, 7.09]`; Python + NumPy peak (vectorized Gini) `1.04x [0.99, 1.10]`.

- **Vectorized NumPy CART drops from `109.46 ms` to `17.01 ms` (`6.44x` faster) and lands between C (`15.92 ms`) and Blood (`20.20 ms`).** It is `1.07x` slower than C and `0.84x` Blood; C is the fastest row in the combined JSON. The tree fields are identical to the exact-parity baseline: `nodes = 61`, `leaves = 31`, root threshold `-0.3175624399445951`, train/holdout accuracy `0.9774`/`0.9732`, `predicted_true = 1264` (parity spread 0 on all eight fields).

![Exact-parity vs peak baselines](figures/blood/peak_track.png)

*Figure 1: median fit/query time of exact-parity and peak implementations on a logarithmic axis (`scripts/plot_supplement.py`, from the consolidated `compare_k_nearest_neighbors.json`, `compare_k_means.json`, and `compare_decision_tree.json` files).*

## 4. Interpretation

- **CART C leads; vectorized NumPy CART closes the gap.** Removing the per-candidate Python rational loop brings vectorized NumPy CART to `17.01 ms`, behind C `15.92 ms` (`1.07x` C) and ahead of Blood `20.20 ms` (`0.84x` Blood), while producing the identical tree and predictions. Paired ratios vs C (stored in JSON) are Blood `1.22x [1.19, 1.29]` and NumPy peak `1.04x [0.99, 1.10]`, so NumPy peak is statistically indistinguishable from C while Blood is clearly slower.
- **k-NN is a two-track lesson.** The exact-parity C baseline's `qsort` and NumPy's per-query `argsort` are both order-of-magnitude slower than the bounded-heap C and `argpartition` NumPy versions. Blood's unchanged full-sort implementation (`172.31 ms`) is slower than both peak baselines; the core table orders NumPy exact (`96.15 ms`) ahead of Blood (`172.31 ms`) and C exact (`208.60 ms`), reflecting the baseline algorithms, not just language speed.
- **k-Means NumPy improves but remains dispatch-bound.** Vectorizing k-means++ and inertia removes the sequential Python loops, yet 36 Lloyd iterations of small NumPy operations still cost much more than the tight Blood/C loops (`108.33 ms` vs Blood `20.42 ms` and C `11.43 ms`). This is a property of NumPy's per-iteration overhead, not a parity artifact.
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
