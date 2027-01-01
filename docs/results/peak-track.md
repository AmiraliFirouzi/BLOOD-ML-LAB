# Peak/Idiomatic Track: Removing Exact-Parity Distortions from Baselines

**Date:** 2027-01-01 **Scope:** k-NN, k-means, and CART with vectorized NumPy and optimized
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
  repetition (Windows 10 19045, Intel Core i7-1065G7, Blood 0.0.30, clang 23.1.7,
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
| Blood 0.0.30 (--release) | 133.18 | 147.65 | 150.58 | 164.88 | 17.24 | 155.71 | 13.38 | [149.45, 161.97] | 58.53x | 0.8666666666666667 | 284 |
| C (clang 23.1.7, -O3) | 210.95 | 219.63 | 224.48 | 236.49 | 16.86 | 230.69 | 16.57 | [222.94, 238.45] | 87.26x | 0.8666666666666667 | 284 |
| C peak (bounded heap, clang 23.1.7, -O3) | 2.25 | 2.41 | 2.57 | 3.15 | 0.73 | 2.74 | 0.39 | [2.56, 2.92] | 1.00x | 0.8666666666666667 | 284 |
| Python + NumPy | 95.37 | 98.46 | 99.71 | 105.48 | 7.02 | 103.31 | 7.48 | [99.81, 106.81] | 38.76x | 0.8666666666666667 | 284 |
| Python + NumPy peak (argpartition) | 26.66 | 29.14 | 30.11 | 31.73 | 2.59 | 30.84 | 2.68 | [29.58, 32.10] | 11.70x | 0.8666666666666667 | 284 |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_k_nearest_neighbors.json`). Maximum absolute first-half/second-half median drift is `9.5%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.30 (--release) median `150.58 ms` (IQR `17.24`, 95% t-CI `[149.45, 161.97]`, samples `0.884x–1.257x` its median); C (clang 23.1.7, -O3) median `224.48 ms` (IQR `16.86`, 95% t-CI `[222.94, 238.45]`, samples `0.940x–1.169x` its median); C peak (bounded heap, clang 23.1.7, -O3) median `2.57 ms` (IQR `0.73`, 95% t-CI `[2.56, 2.92]`, samples `0.874x–1.326x` its median); Python + NumPy median `99.71 ms` (IQR `7.02`, 95% t-CI `[99.81, 106.81]`, samples `0.956x–1.203x` its median); Python + NumPy peak (argpartition) median `30.11 ms` (IQR `2.59`, 95% t-CI `[29.58, 32.10]`, samples `0.885x–1.235x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`C peak (bounded heap, clang 23.1.7, -O3)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.30 (--release) `57.54x [53.40, 61.81]`; C (clang 23.1.7, -O3) `87.90x [78.24, 91.66]`; C peak (bounded heap, clang 23.1.7, -O3) `1.00x [1.00, 1.00]`; Python + NumPy `40.05x [34.82, 40.90]`; Python + NumPy peak (argpartition) `11.45x [10.84, 12.01]`.

- **C peak (bounded heap) takes `2.57 ms`, about `87.3x` faster than C exact (`224.48 ms`) and `58.5x` faster than Blood (`150.58 ms`).** NumPy peak (`30.11 ms`) is `3.3x` faster than NumPy exact (`99.71 ms`) and `5.0x` faster than Blood. All variants return the same `accuracy = 0.8666666666666667` and `predicted_true = 284` (parity spread 0). Blood's library implementation still sorts every training point per query, so a Blood-side partial-selection implementation remains a separate follow-up.

### 3.2 k-Means

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `iterations` | `inertia` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.30 (--release) | 6.84 | 7.51 | 8.15 | 9.00 | 1.49 | 8.88 | 2.28 | [7.81, 9.95] | 1.00x | 36 | 127698.20244749759 |
| C (clang 23.1.7, -O3) | 8.70 | 9.39 | 10.03 | 10.43 | 1.04 | 10.20 | 1.17 | [9.65, 10.74] | 1.23x | 36 | 127698.20244749759 |
| Python + NumPy | 153.90 | 160.32 | 172.63 | 180.31 | 19.99 | 173.23 | 14.47 | [166.46, 180.01] | 21.19x | 36 | 127698.20244749759 |
| Python + NumPy peak (vectorized k-means++) | 91.21 | 96.49 | 102.71 | 107.33 | 10.84 | 102.80 | 8.25 | [98.94, 106.66] | 12.60x | 36 | 127698.20244749753 |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_k_means.json`). Maximum absolute first-half/second-half median drift is `8.5%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.30 (--release) median `8.15 ms` (IQR `1.49`, 95% t-CI `[7.81, 9.95]`, samples `0.840x–1.926x` its median); C (clang 23.1.7, -O3) median `10.03 ms` (IQR `1.04`, 95% t-CI `[9.65, 10.74]`, samples `0.867x–1.384x` its median); Python + NumPy median `172.63 ms` (IQR `19.99`, 95% t-CI `[166.46, 180.01]`, samples `0.892x–1.195x` its median); Python + NumPy peak (vectorized k-means++) median `102.71 ms` (IQR `10.84`, 95% t-CI `[98.94, 106.66]`, samples `0.888x–1.238x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`Blood 0.0.30 (--release)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.30 (--release) `1.00x [1.00, 1.00]`; C (clang 23.1.7, -O3) `1.23x [1.10, 1.34]`; Python + NumPy `20.90x [18.98, 23.29]`; Python + NumPy peak (vectorized k-means++) `12.80x [11.46, 13.29]`.

- **Vectorized NumPy k-means drops from `172.63 ms` to `102.71 ms` (`1.68x` faster), but is still `12.6x` slower than Blood (`8.15 ms`) and `10.2x` slower than C (`10.03 ms`).** Removing the sequential k-means++/inertia loops helps, but 36 Lloyd iterations of small-array NumPy dispatches still dominate. All fields pass the `1e-12` gate: `iterations = 36`, centroids match, and the vectorized inertia differs only at round-off level (`5.82e-11` absolute, `4.56e-16` relative across the consolidated rows).

### 3.3 Decision tree

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `nodes` | `leaves` | `train_accuracy` | `test_accuracy` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.30 (--release) | 11.92 | 13.23 | 14.62 | 15.24 | 2.01 | 14.70 | 1.70 | [13.90, 15.49] | 1.03x | 61 | 31 | 0.9774 | 0.9732 |
| C (clang 23.1.7, -O3) | 13.52 | 13.99 | 14.53 | 14.89 | 0.90 | 14.63 | 0.90 | [14.21, 15.05] | 1.02x | 61 | 31 | 0.9774 | 0.9732 |
| Python + NumPy | 89.18 | 92.70 | 95.56 | 101.41 | 8.71 | 97.83 | 7.15 | [94.49, 101.18] | 6.74x | 61 | 31 | 0.9774 | 0.9732 |
| Python + NumPy peak (vectorized Gini) | 12.89 | 13.81 | 14.18 | 15.60 | 1.78 | 14.71 | 1.41 | [14.05, 15.36] | 1.00x | 61 | 31 | 0.9774 | 0.9732 |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_decision_tree.json`). Maximum absolute first-half/second-half median drift is `10.9%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.30 (--release) median `14.62 ms` (IQR `2.01`, 95% t-CI `[13.90, 15.49]`, samples `0.815x–1.283x` its median); C (clang 23.1.7, -O3) median `14.53 ms` (IQR `0.90`, 95% t-CI `[14.21, 15.05]`, samples `0.931x–1.172x` its median); Python + NumPy median `95.56 ms` (IQR `8.71`, 95% t-CI `[94.49, 101.18]`, samples `0.933x–1.231x` its median); Python + NumPy peak (vectorized Gini) median `14.18 ms` (IQR `1.78`, 95% t-CI `[14.05, 15.36]`, samples `0.909x–1.283x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`Python + NumPy peak (vectorized Gini)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.30 (--release) `1.00x [0.94, 1.04]`; C (clang 23.1.7, -O3) `1.04x [0.98, 1.05]`; Python + NumPy `6.62x [6.48, 6.88]`; Python + NumPy peak (vectorized Gini) `1.00x [1.00, 1.00]`.

- **Vectorized NumPy CART drops from `95.56 ms` to `14.18 ms` (`6.74x` faster) and joins C (`14.53 ms`) and Blood (`14.62 ms`) at the top.** Its median is `0.98x` C and `0.97x` Blood, within session noise (paired intervals vs NumPy peak include 1 for both); the three native/vectorized rows are statistically indistinguishable. The tree fields are identical to the exact-parity baseline: `nodes = 61`, `leaves = 31`, root threshold `-0.3175624399445951`, train/holdout accuracy `0.9774`/`0.9732`, `predicted_true = 1264` (parity spread 0 on all eight fields).

![Exact-parity vs peak baselines](figures/blood/peak_track.png)

*Figure 1: median fit/query time of exact-parity and peak implementations on a logarithmic axis (`scripts/plot_supplement.py`, from the consolidated `compare_k_nearest_neighbors.json`, `compare_k_means.json`, and `compare_decision_tree.json` files).*

## 4. Interpretation

- **CART C, Blood, and vectorized NumPy are statistically tied at the top.** Removing the per-candidate Python rational loop brings vectorized NumPy CART to `14.18 ms`, close to C `14.53 ms` and Blood `14.62 ms`, while producing the identical tree and predictions. Paired ratios vs the fastest overall row (vectorized NumPy, stored in JSON) are C `1.04x [0.98, 1.05]` and Blood `1.00x [0.94, 1.04]`, so all three overlap 1; the 0.0.28 slowdown on Blood is gone in 0.0.30.
- **k-NN is a two-track lesson.** The exact-parity C baseline's `qsort` and NumPy's per-query `argsort` are both order-of-magnitude slower than the bounded-heap C and `argpartition` NumPy versions. Blood's unchanged full-sort implementation (`150.58 ms`) is slower than both peak baselines; the core table orders NumPy exact (`99.71 ms`) ahead of Blood (`150.58 ms`) and C exact (`224.48 ms`), reflecting the baseline algorithms, not just language speed.
- **k-Means NumPy improves but remains dispatch-bound.** Vectorizing k-means++ and inertia removes the sequential Python loops, yet 36 Lloyd iterations of small NumPy operations still cost much more than the tight Blood/C loops (`102.71 ms` vs Blood `8.15 ms` and C `10.03 ms`). This is a property of NumPy's per-iteration overhead, not a parity artifact.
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
