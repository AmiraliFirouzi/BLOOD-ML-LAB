# Report 10: k-Medoids Clustering (PAM and Alternate)

**Date:** 2027-01-01 · **Algorithm:** k-medoids clustering (`Alternate` and `PAM` with `Heuristic`, `BUILD`, `k-medoids++`, and `Random` initializations; Euclidean, Manhattan, squared Euclidean, and precomputed distance metrics) · **Status:** complete (unit, comprehensive, and integration tests passing; benchmarked in Blood, C, Python, and NumPy)

## 1. Problem

k-medoids partitions `n` samples into `k` clusters by selecting `k` actual data points `m_0, ..., m_{k-1} in {0, ..., n-1}` as cluster representatives (**medoids**) to minimize the sum of dissimilarities from each sample to its nearest medoid:

$$ J(M) = \sum_{i=0}^{n-1} \min_{c \in \{0, \dots, k-1\}} d(x_i, x_{m_c}). $$

Unlike k-means, which represents each cluster by its arithmetic mean and minimizes squared Euclidean distances, k-medoids chooses real samples from the dataset and supports arbitrary dissimilarity measures (Euclidean, Manhattan, squared Euclidean, or a precomputed symmetric distance matrix). Representing clusters by medoids reduces sensitivity to extreme outliers and enables clustering when only pairwise distances are known.

## 2. Mathematics

**Assignment.** Given medoids `m_0, ..., m_{k-1}`, each sample `i` is assigned to its nearest medoid:

$$ \text{label}(i) = \arg\min_{c \in \{0, \dots, k-1\}} d(i, m_c). $$

Exact distance ties go to the **lower medoid slot** `c`.

**Initialization.** Four initializers match `sklearn_extra.cluster.KMedoids`:

1. `Heuristic`: computes each sample's total distance `s_i = sum_j d(i, j)` and picks the `k` distinct samples with the smallest sums (ties to lower index).
2. `Build` (PAM BUILD, Kaufman & Rousseeuw 1990): picks the first medoid minimizing `sum_j d(i, j)`, then iteratively adds the non-medoid `h` maximizing total distance reduction `sum_j max(0, D_j - d(h, j))` where `D_j` is sample `j`'s distance to the closest already-selected medoid (ties to lower index).
3. `KMedoidsPlusPlus`: chooses the first medoid uniformly at random via `std.rand.seeded(seed)` and each subsequent medoid with probability proportional to its distance `D_i` to the nearest already-chosen medoid.
4. `Random`: samples `k` distinct indices uniformly without replacement via `std.rand.seeded(seed)`.

**Optimization methods.** Two optimization phases are implemented:

- **Alternate (Park & Jun 2009):** alternates between assigning every sample to its nearest medoid and updating each cluster `c` to the member `i` minimizing the within-cluster total distance `sum_{j in S_c} d(i, j)` (ties to lower sample index), stopping when medoids stop changing or after `max_iter` iterations.
- **PAM SWAP (Kaufman & Rousseeuw 1990):** starting from the current medoids and each sample's nearest (`d_1(i)`) and second-nearest (`d_2(i)`) medoid distances, evaluates every candidate swap `(m, h)` between medoid slot `m` and non-medoid `h`:

$$ \Delta(m, h) = \sum_{i : \text{label}(i) = m} \bigl(\min(d(i, h), d_2(i)) - d_1(i)\bigr) + \sum_{i : \text{label}(i) \neq m} \min\bigl(0,\, d(i, h) - d_1(i)\bigr). $$

The swap with the smallest `Delta(m, h) < -1e-12` (ties to lower `(m, h)`) is applied, assignments and `(d_1, d_2)` are updated, and the loop stops when no swap strictly reduces inertia or at `max_iter`. Setting `max_iter = 0` runs initialization and initial assignment only.

**Complexity.** Computing the symmetric pairwise matrix takes `O(n^2 d)` distance evaluations and `O(n^2)` memory. `Build` takes `O(k n^2)` operations; each `Alternate` iteration takes `O(n^2)` in the worst case; each `Pam` swap scan takes `O(k (n - k) n)` operations.

**Sanity check for the benchmark data.** The benchmark draws `N = 600` points uniformly inside six `7 x 7` squares (`center ± 3.5`, `100` points per cluster) around `(0,0)`, `(8,0)`, `(16,0)`, `(0,8)`, `(8,8)`, `(16,8)`. The expected Euclidean distance to the center of a `[-3.5, 3.5]^2` square is `E[sqrt(X^2 + Y^2)] ≈ 2.678`, giving an expected total Euclidean inertia near `600 * 2.678 ≈ 1607`, matching the observed optimum `1607.20`.

## 3. Blood implementation

- Implementation: [`ml/k_medoids.blood`](../../ml/k_medoids.blood)
- Unit and comprehensive tests: [`ml/k_medoids_tests.blood`](../../ml/k_medoids_tests.blood)
- Integration test: [`tests/integration/k_medoids_pipeline_tests.blood`](../../tests/integration/k_medoids_pipeline_tests.blood)
- Blood benchmark: [`benchmarks/blood/k_medoids/main.blood`](../../benchmarks/blood/k_medoids/main.blood)

Public API:

```text
ml.fit_kmedoids(data: [f64], dims: u64, k: u64, metric: KMedoidsMetric, method: KMedoidsMethod, init: KMedoidsInit, max_iter: u64, seed: u64) -> KMedoids fails { KMedoidsError }
ml.fit_kmedoids_from(data: [f64], dims: u64, initial_medoids: [u64], metric: KMedoidsMetric, method: KMedoidsMethod, max_iter: u64) -> KMedoids fails { KMedoidsError }
ml.fit_kmedoids_precomputed(dist_matrix: [f64], n: u64, k: u64, method: KMedoidsMethod, init: KMedoidsInit, max_iter: u64, seed: u64) -> KMedoids fails { KMedoidsError }
ml.predict_kmedoids(m: KMedoids, data: [f64]) -> Vec<u64> fails { KMedoidsError }
ml.transform_kmedoids(m: KMedoids, data: [f64]) -> Vec<f64> fails { KMedoidsError }
ml.score_kmedoids(m: KMedoids, data: [f64]) -> f64 fails { KMedoidsError }
```

`KMedoids` stores `k`, `dims`, `metric`, `method`, `medoid_indices`, `medoids`, `labels`, `counts`, `inertia`, `iterations`, and `history`. `KMedoidsError` models invalid inputs explicitly with `Empty`, `BadDims`, `BadK`, `BadMedoids`, `BadDistanceMatrix`, `NotFinite`, and `Overflow`. Models fitted via `fit_kmedoids_precomputed` validate matrix symmetry (`|d_ij - d_ji| <= 1e-12`), zero diagonal, and non-negativity, and store `dims = 0` and empty `medoids`; feature-space `predict_kmedoids`, `transform_kmedoids`, and `score_kmedoids` reject precomputed or malformed models with `BadMedoids`.

## 4. Verification

This step added 15 tests: 9 unit, 5 comprehensive, and 1 integration. The project now has **159 registered tests** ([`docs/TESTS.md`](../TESTS.md)): 104 unit, 45 comprehensive, and 10 integration.

- **Unit (9):** hand-computed Euclidean, Manhattan, and squared Euclidean clustering from supplied medoids; `k = 1` geometric median resisting an outlier (`[0, 1, 2, 100]` selects `1.0`, inertia `101.0`); `predict_kmedoids`, `transform_kmedoids`, and `score_kmedoids` with tie-breaking to lower slot and `score == -inertia`; all four initializers (`Heuristic`, `Build`, `KMedoidsPlusPlus`, `Random`) with deterministic seeding; `max_iter = 0` initialization-only mode; precomputed distance matrix equivalence and validation (`Empty`, `BadDims`, `BadK`, `BadDistanceMatrix`, `NotFinite`); explicit error variants for `fit_kmedoids` (`Empty`, `BadDims`, `BadK`, `NotFinite`, `Overflow`); `fit_kmedoids_from` validation (`BadMedoids`, `BadK`); and malformed model / invalid query rejection in `predict_kmedoids`, `transform_kmedoids`, and `score_kmedoids`.
- **Comprehensive (5):**
  - *Separated 2D blobs:* 90 deterministic points around `(0,0)`, `(10,0)`, and `(0,10)` recover counts `[30, 30, 30]`, one medoid inside each cluster, and bit-identical repeats.
  - *PAM vs Alternate:* on `[0.0, 0.1, 10.0, 10.1, 20.0, 20.1]` from poor initial medoids `[0, 1, 2]`, `Alternate` stalls at inertia `20.0` while `Pam` swaps to inertia `0.3` with counts `[2, 2, 2]`.
  - *All-equal points:* 10 copies of `(2,3)` with `k = 3` converge with zero inertia and distinct medoid indices.
  - *`k = n`:* 6 distinct points with `k = 6` produce counts `[1, 1, 1, 1, 1, 1]` and zero inertia.
  - *Monotonic history:* on 90 overlapping points (`k = 4`, `Pam`, `KMedoidsPlusPlus`, seed `11`), `history.len() == iterations`, consecutive inertias never increase, and the last history entry equals `inertia`.
- **Integration (1):** on 240 deterministic points around `(0,0)`, `(3,0)`, `(0,3)` split 160 train / 80 holdout, `fit_kmedoids(train, 2, 3, Euclidean, Pam, Build, 50, 0)` evaluates `predict_kmedoids`, `transform_kmedoids`, and `score_kmedoids` consistently (`score == -sum_min_dist`), beats the `k = 1` single-medoid baseline (`-score < 0.6 * -base_score`), and achieves at least 75/80 holdout cluster purity.

All 159 project tests pass natively and on the VM engine; `blood lint` reports 0 findings.

## 5. Benchmark protocol

The protocol follows [docs/PROJECT.md](../PROJECT.md): identical dataset, Euclidean pairwise distances, PAM BUILD initialization, PAM SWAP loop, and tie rules across all four languages; only `fit_kmedoids` is timed; 20 timed repetitions after 2 untimed warm-ups in one randomized/interleaved invocation (`order_seed = 20261230`).

- `N = 600` two-dimensional points (`100` per cluster) around six centers `(0,0)`, `(8,0)`, `(16,0)`, `(0,8)`, `(8,8)`, and `(16,8)` with `SPREAD = 3.5` from the same `hash32` generator used in Report 5.
- `k = 6`, `metric = Euclidean`, `method = Pam`, `init = Build`, `max_iter = 50`.
- Default mode prints `iterations`, `inertia`, all 6 medoid indices (`m0..m5`), and all 12 medoid coordinates (`c0..c11`) for parity verification; `--history` prints `iteration,inertia` (untimed).

| Item | Value |
| --- | --- |
| Date | 2027-01-01 |
| CPU | Apple M4 (10 cores) |
| Memory | 16 GB (17,179,869,184 bytes) |
| Operating system | macOS 15.7.9 (`24G830`, arm64) |
| Blood | 0.0.30 (`#76630ce8`) |
| clang | Apple clang 17.0.0 (`clang-1700.0.13.5`) |
| Python / NumPy / matplotlib | 3.12.13 / 2.4.6 / 3.11.2 |

## 6. Results

Timing (20 randomized/interleaved repetitions after 2 warm-ups, milliseconds; 95% t-CI = Student-t 95% confidence interval of the mean):

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `iterations` | `inertia` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.30 (`--release`) | 26.31 | 26.46 | 26.57 | 26.73 | 0.27 | 26.74 | 0.52 | [26.49, 26.98] | 1.41x | 10 | 1607.2004786742273 |
| C (clang 17.0.0, `-O3`) | 18.77 | 18.81 | 18.90 | 18.96 | 0.15 | 19.03 | 0.39 | [18.84, 19.21] | 1.00x | 10 | 1607.2004786742273 |
| Python + NumPy | 24.85 | 25.14 | 25.48 | 25.93 | 0.79 | 26.40 | 3.08 | [24.96, 27.85] | 1.35x | 10 | 1607.200478674229 |
| Python (CPython 3.12) | 582.66 | 586.61 | 589.41 | 593.26 | 6.65 | 591.64 | 8.30 | [587.75, 595.52] | 31.19x | 10 | 1607.2004786742273 |

Output values: all four implementations agree on `iterations`, all 6 `medoid_indices`, and all 12 medoid coordinates identically (`0` spread), while `inertia` agrees within `1.82e-12` absolute (`1.13e-15` relative, inside the `1e-12` gate; NumPy sums rows in vectorized tree-reduction order):

| Quantity | Value |
| --- | ---: |
| `iterations` | `10` |
| `inertia` | `1607.2004786742273` (`1607.200478674229` NumPy) |
| `medoid_indices` | `[457, 80, 291, 342, 131, 538]` |
| medoid 0 `(c0, c1)` | `(8.408754609525204, -0.4595693980809301)` |
| medoid 1 `(c2, c3)` | `(16.186103360028937, 0.0578365835826844)` |
| medoid 2 `(c4, c5)` | `(-0.08215559180825949, 8.26750991679728)` |
| medoid 3 `(c6, c7)` | `(0.40703841811046004, 0.04570814943872392)` |
| medoid 4 `(c8, c9)` | `(15.891560852527618, 8.296628534793854)` |
| medoid 5 `(c10, c11)` | `(8.372896499931812, 8.014207052299753)` |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_k_medoids.json`). Maximum absolute first-half/second-half median drift is `1.1%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.30 (`--release`) median `26.57 ms` (IQR `0.27`, 95% t-CI `[26.49, 26.98]`, samples `0.990x–1.072x` its median); C (clang 17.0.0, `-O3`) median `18.90 ms` (IQR `0.15`, 95% t-CI `[18.84, 19.21]`, samples `0.993x–1.077x` its median); Python + NumPy median `25.48 ms` (IQR `0.79`, 95% t-CI `[24.96, 27.85]`, samples `0.975x–1.520x` its median); Python (CPython 3.12) median `589.41 ms` (IQR `6.65`, 95% t-CI `[587.75, 595.52]`, samples `0.989x–1.047x` its median). Paired bootstrap median ratios vs `C (clang 17.0.0, -O3)` (95% CI, stored per row in JSON): Blood 0.0.30 (`--release`) `1.41x [1.40, 1.41]`; C (clang 17.0.0, `-O3`) `1.00x [1.00, 1.00]`; Python + NumPy `1.35x [1.33, 1.37]`; Python (CPython 3.12) `31.23x [30.94, 31.36]`.

## 7. Figures

Figure 1: the 600 benchmark points colored by their final cluster, with the six chosen medoids (`×`).

![k-medoids clusters and medoids](figures/blood/k_medoids_clusters.png)

Figure 2: inertia after each of the 10 PAM SWAP iterations. BUILD initialization produces an initial inertia of `1,946.92` (`1946.920791232274`), and the plotted SWAP history drops from `1,854.13` after the first swap to `1,607.20` at convergence (9 improving swaps followed by a final verification pass).

![Inertia per PAM iteration](figures/blood/k_medoids_inertia.png)

Figure 3: median fit time per implementation (logarithmic horizontal axis, from `results/tmp/compare_k_medoids.json`).

![Median fit time comparison](figures/blood/k_medoids_timing.png)

Figure 4: the same inertia history for all four implementations, rendered in Blood with hemocharts (`--history` mode). All four curves coincide across all 10 iterations (maximum absolute spread `1.82e-12`, maximum relative spread `1.13e-15`).

![Per-language inertia history](figures/blood/k_medoids_history.png)

Figure 5: run-to-run timing distribution (each timed sample divided by that implementation's median; `1.0` = median). Normalized sample ranges: Blood `0.990x–1.072x`, C `0.993x–1.077x`, NumPy `0.975x–1.520x`, Python `0.989x–1.047x`. Order seed `20261230`, max first/second-half drift `1.1%` (no warning).

![Run-to-run timing distribution](figures/blood/runtime_k_medoids.png)

Figures 1–3 are drawn by `scripts/plot_k_medoids.py` with matplotlib 3.11.2; Figures 4–5 are rendered in Blood by the `charts` package with hemocharts 0.1.0 (commit `82cee46`, MIT, pinned in `package.lock`).

## 8. Discussion

- **C is fastest (`18.90 ms`), followed closely by NumPy (`25.48 ms`, `1.35x` C) and Blood (`26.57 ms`, `1.41x` C).** Unlike k-means, where per-iteration Python loops hurt NumPy, PAM SWAP's `k * (n - k) * n` delta matrix maps cleanly to contiguous 2D NumPy array reductions inside each iteration (`6` matrix reductions per iteration instead of `6 * 594 * 600` scalar Python operations). Blood sits only `4.3%` behind vectorized NumPy while retaining full scalar bounds checks and finiteness validation.
- **Pure Python is `31.19x` slower than C (`589.41 ms` vs `18.90 ms`).** Even at `N = 600`, the cubic-in-`n` nested PAM swap scan spends over half a second in Python bytecode loops.
- **Exact parity across all four implementations.** Every implementation selects the identical medoid sequence `[457, 80, 291, 342, 131, 538]` and runs 10 iterations, with `inertia` differing only at the last ULPs (`1.13e-15` relative spread) due to NumPy's pairwise summation order.

## 9. Limitations

- One Apple Silicon (M4, macOS 15.7.9, Blood 0.0.30) machine; absolute timings are not directly comparable to the Windows Intel Core i7-1065G7 timings in Reports 1–9.
- Synthetic `N = 600` 2D uniform clusters with `k = 6`, Euclidean metric, `BUILD` init, and `PAM` SWAP; Manhattan, squared Euclidean, `Alternate`, `k-medoids++`, `Random`, and `Heuristic` modes are verified by unit/comprehensive tests but not benchmarked separately.
- Twenty randomized/interleaved timed repetitions after two warm-ups are reported with Student-t 95% CIs, paired bootstrap intervals, and drift diagnostics.

## 10. Reproducibility

```sh
. ./scripts/env.sh
blood pkg fetch
blood check
blood test ml tests/integration
blood test ml tests/integration --engine vm
blood lint
sh scripts/build-benchmarks.sh
python scripts/compare.py k_medoids --runs 20 --warmups 2
python scripts/plot_k_medoids.py
# after compare.py has been run for all ten benchmarks:
python scripts/prepare_chart_data.py
blood run charts.main
```

Baseline implementations:

- [`benchmarks/blood/k_medoids/main.blood`](../../benchmarks/blood/k_medoids/main.blood)
- [`benchmarks/python/k_medoids.py`](../../benchmarks/python/k_medoids.py)
- [`benchmarks/python/k_medoids_numpy.py`](../../benchmarks/python/k_medoids_numpy.py)
- [`benchmarks/c/k_medoids.c`](../../benchmarks/c/k_medoids.c)

## References

- L. Kaufman and P. J. Rousseeuw, "Partitioning Around Medoids (Program PAM)," in *Finding Groups in Data: An Introduction to Cluster Analysis*, Wiley, 1990, Ch. 2, pp. 68–125. DOI: <https://doi.org/10.1002/9780470316801.ch2>.
- H.-S. Park and C.-H. Jun, "A simple and fast algorithm for K-medoids clustering," *Expert Systems with Applications* 36(2), 2009, pp. 3336–3341. DOI: <https://doi.org/10.1016/j.eswa.2008.01.039>.
- E. Schubert and P. J. Rousseeuw, "Faster k-Medoids Clustering: Improving the PAM, CLARA, and CLARANS Algorithms," *SISAP 2019*, LNCS 11807, pp. 171–187. DOI: <https://doi.org/10.1007/978-3-030-32047-8_16>.
- `scikit-learn-extra` `KMedoids` documentation: <https://scikit-learn-extra.readthedocs.io/en/stable/generated/sklearn_extra.cluster.KMedoids.html>.
