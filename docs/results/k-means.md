# Report 5: k-Means Clustering with Lloyd's Algorithm and Seeded k-Means++

**Date:** 2026-12-29 · **Algorithm:** Lloyd's k-means clustering with seeded k-means++ initialization · **Status:** complete (unit, comprehensive, and integration tests passing; benchmarked in Blood, C, Python, and NumPy)

## 1. Problem

k-means partitions `n` unlabeled samples `x_i ∈ R^d` into `k` groups and represents each group by its centroid `μ_c`. The quality criterion is the within-cluster sum of squares, also called **inertia**:

$$ J(C, \mu) = \sum_{i=1}^{n} \left\| x_i - \mu_{\text{label}(i)} \right\|_2^2 $$

Unlike the supervised models in Reports 1–4, there are no labels: the algorithm minimizes `J` by alternating assignments and centroid means (Lloyd's algorithm), starting from centroids chosen by k-means++ seeding from a fixed random seed.

## 2. Mathematics

**Assignment step.** Given centroids `μ_0, …, μ_{k−1}`, assigned each sample to the nearest centroid:

$$ \text{label}(i) = \arg\min_{c \in \{0,\dots,k-1\}} \left\| x_i - \mu_c \right\|_2^2. $$

Distances are squared Euclidean, and an exact tie goes to the **lower centroid index**.

**Update step.** Each centroid becomes the mean of its assigned samples:

$$ \mu_c = \frac{1}{|S_c|} \sum_{i \in S_c} x_i, \qquad S_c = \{ i : \text{label}(i) = c \}. $$

Starting from any initial centroids, the assignment step cannot increase `J` and the update step cannot increase `J` (the mean minimizes the sum of squared distances within a fixed cluster). The deterministic empty-cluster repair also preserves non-increase: the moved sample becomes a singleton cluster with zero cost, and recomputing the donor's mean cannot increase the cost of its remaining samples. Thus the recorded inertia is non-increasing; the algorithm stops when labels stop changing or at `max_iter`. The fixed point is a local minimum, not necessarily the global one; both initialization and the stopping rule matter.

**Empty clusters.** If a cluster loses every sample during assignment, the split is repaired deterministically: processing clusters in ascending index order, an empty cluster takes the sample farthest from its current centroid among samples whose cluster still has more than one member (ties keep the lower sample index). Centroids are then recomputed from the repaired assignment.

**k-means++ seeding.** The first centroid is a uniformly random sample. Each next centroid is chosen among the samples with probability proportional to `D(x)²`, where `D(x)` is the Euclidean distance from `x` to the nearest centroid chosen so far (so the probability is proportional to the squared distance):

$$ P(x \text{ is chosen}) = \frac{D(x)^2}{\sum_j D(x_j)^2}. $$

Arthur and Vassilvitskii (2007) show this seeding is `Θ(log k)`-competitive with the optimal clustering in expectation. Our implementation draws the uniform sample with `std.rand.Rng.below(n)` and each weighted choice with one `std.rand.Rng.unit()` draw in `[0, 1)` (single scan over the squared distances in row order), so the same seed always chooses the same centroids.

**Stopping rule.** The implementation stops after the first iteration whose assignment labels equal the previous iteration's labels, or after `max_iter` iterations. The reported `labels` are the last assignment, `centroids` are the means of those labels, and `inertia` is measured against those final centroids; `history` stores the inertia after every iteration and is non-increasing.

**Complexity.** One Lloyd iteration costs `O(n · k · d)` for distances plus `O(n · d)` for the means. Seeding costs `O(n · k · d)` as well. Memory is `O(n · d + k · d + n + k)`.

**Sanity check for the benchmark data.** The benchmark draws each coordinate uniformly from `center ± 4` (interval width `8`, variance `8² / 12 = 16/3`) in six clusters; the expected inertia of the generating partition is therefore `n · d · 16/3 = 12,000 · 2 · 16/3 = 128,000`. Finite samples and slightly unequal cluster counts place the observed optimum near that value.

## 3. Blood implementation

- Implementation: [`ml/k_means.blood`](../../ml/k_means.blood)
- Unit and comprehensive tests: [`ml/k_means_tests.blood`](../../ml/k_means_tests.blood)
- Integration test: [`tests/integration/k_means_pipeline_tests.blood`](../../tests/integration/k_means_pipeline_tests.blood)
- Blood benchmark: [`benchmarks/blood/k_means/main.blood`](../../benchmarks/blood/k_means/main.blood)

Public API:

```text
ml.fit_kmeans(data: [f64], dims: u64, k: u64, max_iter: u64, seed: u64) -> KMeans fails { KMeansError }
ml.fit_kmeans_from(data: [f64], dims: u64, initial_centroids: [f64], max_iter: u64) -> KMeans fails { KMeansError }
ml.assign_kmeans(m: KMeans, data: [f64]) -> Vec<u64> fails { KMeansError }
```

`data` is row-major (`values[i * dims + j]`). `KMeans` holds `k`, `dims`, `centroids` (`k * dims` values), `labels` (`n` values), `counts` (`k` values), `inertia`, `iterations`, and `history`. `KMeansError` has variants `Empty`, `BadDims`, `BadK`, `BadOption`, `BadCentroids`, `NotFinite`, and `Overflow`. `fit_kmeans` uses k-means++ with `std.rand.seeded(seed)`; `fit_kmeans_from` starts from supplied centroids, which makes hand-checked tests and comparisons with other implementations possible. Scratch buffers are allocated once per fit and reused across iterations.

Core of the assignment and update loop:

```blood
for i in 0..rows {
    let best: u64 = 0
    let best_d = row_squared_distance(data, i, centroids, 0, dims)?
    for c in 1..k {
        let d = row_squared_distance(data, i, centroids, c, dims)?
        if d < best_d {
            best_d = d
            best = c
        }
    }
    new_labels[i] = best
    distances[i] = best_d
}
// empty-cluster recovery: farthest sample of an over-full cluster moves to e
// update: sums[lab * dims + j] += data[i * dims + j]; mean = sums / count
let inertia_sum: f64 = 0.0
for i in 0..rows {
    inertia_sum += row_squared_distance(data, i, new_centroids, new_labels[i], dims)?
}
```

Blood itself ships a more feature-rich package in `anomalyco/blood` (`pkg/kmeans`: Lloyd and mini-batch, `f32`/`f64`, k-means++/random inits, histogram metric, parallel blocks using `std.tasks.Tasks`, `caps: [.Scheduler]`). It cannot be used inside `ml/`, whose rules require only `std` and no capabilities, so this report implements a self-contained single-threaded version. A separate comparison against `pkg/kmeans` is left as a follow-up experiment.

## 4. Verification

This step added 12 tests: 6 unit, 5 comprehensive, and 1 integration. The project now has **143 registered tests** ([`docs/TESTS.md`](../TESTS.md)).

- **Unit (6):** hand-computed Lloyd run on four 2D points with supplied centroids; `k = 1` mean and total squared deviation; nearest-centroid tie to the lower index plus `assign_kmeans`; deterministic empty-cluster refill from the farthest sample; invalid inputs for `fit_kmeans` (`Empty`, `BadDims`, `BadK`, `BadOption`, `NotFinite`, `Overflow`); invalid inputs for `fit_kmeans_from` and `assign_kmeans` (`BadCentroids`, `BadK`, `BadOption`, `NotFinite`, `Empty`, `BadDims`).
- **Comprehensive (5):**
  - *Seeded recovery:* on 120 deterministic points around `(0,0)`, `(10,0)`, and `(0,10)`, `fit_kmeans(..., 2, 3, 50, 42)` returns counts `[40,40,40]`, 2 iterations, inertia `79.19782520594266`, centroids within `0.1` of each true center, and bit-identical repeats for the same seed.
  - *Order invariance:* reversing a 1D dataset with given centroids gives the same centroids, counts, iterations, and inertia within `1e-12`, with labels reversed accordingly.
  - *All-equal points:* ten copies of `(2,3)` with `k = 3` converge to three identical centroids with positive counts, zero inertia, and no division by zero.
  - *`k = n`:* six distinct points with `k = 6` yield one sample per centroid, zero inertia, and centroids equal to input rows.
  - *History:* on 90 overlapping points, `history.len() == iterations`, consecutive inertias never increase, and the last history value equals the final inertia.
- **Integration (1):** on 240 deterministic points around `(0,0)`, `(3,0)`, `(0,3)` with spread 1.4, split 160 train / 80 holdout: `fit_kmeans(train, 2, 3, 50, 19)` returns 7 iterations, counts `[54,53,53]`, inertia `204.66586068287424`; holdout assignment reaches mean squared distance `1.4711493246427956` against `5.821935187448171` for the single-centroid baseline, and all 80 holdout points map to their generator cluster.

All 143 project tests pass natively and on the VM engine; `blood lint` reports 0 findings.

## 5. Benchmark protocol

The protocol follows [docs/PROJECT.md](../PROJECT.md): identical data, seeding, update rule, tie handling, and empty-cluster rule in every language, only the timed region inside the clock, five runs, release builds.

- `N = 12,000` two-dimensional points (`2,000` per cluster) around six centers `(0,0)`, `(8,0)`, `(16,0)`, `(0,8)`, `(8,8)`, and `(16,8)`. For sample `i`, `c = i mod 6`, `u1 = hash32(i) / 2³²`, `u2 = hash32(i + 100003) / 2³²` with the integer mixer `h0 = (i·2654435761 + 1013904223) mod 2³²`, `h1 = h0 xor (h0 div 2¹⁶)`, `h2 = (h1·1597334677 + 3812015801) mod 2³²`, `u = (h2 xor (h2 div 2¹³)) / 2³²`; `x = center_x + 4·(2u1 − 1)`, `y = center_y + 4·(2u2 − 1)`.
- `k = 6`, `max_iter = 50`, `seed = 7`. Each language replicates Blood's SplitMix64 stream (`std.rand.seeded` and its rejection rule for `below(n)`) and the same k-means++ scan.
- The timed region is `fit_kmeans` only; dataset construction, final metric checks, and printing are outside the clock. `iterations`, `inertia`, and all 12 centroid coordinates (`c0..c11`) are printed for parity checking.
- `--history` is an untimed mode that prints `iteration,inertia` for each Lloyd iteration.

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

| Implementation | Min (ms) | Median (ms) | Mean (ms) | Slowdown | `iterations` | `inertia` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.26 (`--release`) | 9.60 | 11.20 | 11.45 | 2.13x | 36 | `127698.20244749759` |
| C (clang 23.1.7, `-O3`) | 4.48 | 5.27 | 5.94 | 1.00x | 36 | `127698.20244749759` |
| Python + NumPy | 258.23 | 263.01 | 270.28 | 49.94x | 36 | `127698.20244749759` |
| Python (CPython 3.11) | 2373.19 | 2531.47 | 2659.51 | 480.72x | 36 | `127698.20244749759` |

Output values: all four implementations produce identical `iterations`, `inertia`, and 12 centroid coordinates — the maximum spread is exactly `0` for all 14 fields (the parity gate allows `1e-12`):

| Quantity | Value |
| --- | ---: |
| `iterations` | `36` |
| `inertia` | `127698.20244749759` |
| centroid 0 `(c0, c1)` | `(-0.05831653279728785, 8.09206654586779)` |
| centroid 1 `(c2, c3)` | `(15.985090432136236, -0.13291467750054034)` |
| centroid 2 `(c4, c5)` | `(15.985891814789559, 7.910454940500851)` |
| centroid 3 `(c6, c7)` | `(8.194587481825518, 0.12077660915563089)` |
| centroid 4 `(c8, c9)` | `(0.08036938353517933, 0.0855865691354121)` |
| centroid 5 `(c10, c11)` | `(7.816428305632718, 8.150412087346057)` |

The 36-entry inertia history is also bit-identical across all four languages (first `186480.9156760544`, last `127698.20244749759`; Section 7 shows it). The final inertia `127,698.20` is within `0.24%` of the `128,000` expected for six independent uniform `8 × 8` squares.

**Run-to-run variance.** This session showed larger timing dispersion than earlier reports: Blood's five samples ranged from `9.60` to `14.25 ms` around an `11.20 ms` median, C's from `4.48` to `8.30 ms` around `5.27 ms`, NumPy's from `258` to `298 ms`, and pure Python's from `2373` to `2994 ms` (Figure 5). The robust readings are the order of magnitude and the exact numerical parity; the precise 2.13x Blood/C ratio can move within this noise.

## 7. Figures

Figure 1: the 12,000 benchmark points colored by their final cluster, with the six learned centroids (`×`). The six `8 × 8` uniform squares touch at the grid lines; centroids sit near their generating centers `(0,0)`, `(8,0)`, `(16,0)`, `(0,8)`, `(8,8)`, `(16,8)`.

![k-means clusters and centroids](figures/blood/k_means_clusters.png)

Figure 2: inertia after each of the 36 Lloyd iterations, from `186,480.92` to `127,698.20`; most of the decrease happens in the first ten iterations, and the last iteration only confirms that labels stopped changing.

![Inertia per Lloyd iteration](figures/blood/k_means_inertia.png)

Figure 3: median fit time per implementation (logarithmic horizontal axis, from `results/tmp/compare_k_means.json`).

![Median fit time comparison](figures/blood/k_means_timing.png)

Figure 4: the same inertia history for all four implementations, rendered in Blood with hemocharts (`--history` mode). The four curves coincide exactly: every one of the 36 inertia values is bit-identical across Blood, C, Python, and NumPy (maximum relative spread `0`).

![Per-language inertia history](figures/blood/k_means_history.png)

Figure 5: run-to-run timing distribution (each timed sample divided by that implementation's median). Blood ranges from `0.857x` to `1.273x` its median, C from `0.850x` to `1.575x`, NumPy from `0.982x` to `1.131x`, and pure Python from `0.937x` to `1.183x`.

![Run-to-run timing distribution](figures/blood/runtime_k_means.png)

Figures 1–3 are drawn by `scripts/plot_k_means.py` with matplotlib 3.11.2; Figures 4–5 are rendered in Blood by the `charts` package with hemocharts 0.1.0 (commit `82cee46`, MIT, pinned in `package.lock`). The cross-algorithm summary chart in the [README](../../README.md) now includes k-means as a fifth benchmark.

## 8. Discussion

- **C is fastest (5.27 ms); Blood is 2.13x slower (11.20 ms).** This is the largest Blood/C gap among the nine reports (the others are 1.00x-1.83x between Blood and C, and the k-NN C baseline is slower than Blood because of `qsort`). The k-means inner loop is a tight double loop over `Vec` slices with bounds-checked indexing and a helper call per centroid; `clang -O3` sees raw pointers and can keep values in registers. The gap is an implementation observation on this workload, not a language-wide claim; checking hoisted bounds checks or slice iteration in the inner loop is a natural follow-up experiment.
- **NumPy is 49.9x slower than C and 23.5x slower than Blood (263.0 ms).** Unlike k-NN, where `argsort` kept the whole loop inside NumPy's C code, k-means++ weighted selection and the inertia sum are sequential Python loops in this baseline to match the scalar addition order bit-for-bit. An earlier fully vectorized `.sum()` version was identical in every output except a `5.8e-11` inertia rounding difference (relative `4.6e-16`), which would still pass a relative test but not the project's absolute `1e-12` gate on inertia `≈ 1.3e5`. The vectorized path also allocates `n × k × d` distance arrays on every iteration. NumPy's result here is therefore a statement about the exact-parity implementation, not about NumPy's ceiling.
- **Pure Python is 481x slower than C (2531.5 ms).** The `36 × 12,000 × 6` distance evaluations run in the interpreter; this is the largest pure-Python/C ratio of the nine benchmarks (81x for linear regression, 33x for statistics, 32x for logistic regression, 7x for k-NN, 9x for the decision tree, 123x for naive Bayes, and 329x for PCA), as expected for nested scalar loops.
- **Numerical parity is exact at every step.** All 14 benchmark outputs and all 36 history values agree to the last bit across the four languages. This required matching Blood's SplitMix64 stream (including the rejection rule in `below(n)`), the k-means++ scan order, tie handling, empty-cluster recovery, and summation order; the effort paid off in deterministic parity rather than tolerance-only agreement.
- **Determinism and convergence.** The same seed reproduces the same clustering; the objective is non-increasing over the 36 iterations (checked by a test and visible in Figure 2); the final inertia matches the analytic expectation for the generating uniform squares to `0.24%`.

## 9. Limitations

- One Windows machine; results do not generalize to other hardware or operating systems.
- Synthetic uniform square clusters with a fixed `k = 6`, one seed, and one dataset size; Lloyd's algorithm finds local minima, and seed/k sweeps or multiple restarts are not studied here.
- The benchmark uses only the squared Euclidean metric and a single (Lloyd) variant; mini-batch k-means, `f32`, other initializations, and the `pkg/kmeans` package comparison are not benchmarked in this report.
- Run-to-run timing dispersion in this session was noticeable (Figure 5), with five runs and no separate warm-up.
- The integration test adapts the unsupervised task to a train/holdout split by fitting on training points and scoring assigned holdout points; there is no notion of holdout labels in the algorithm itself.
- Memory use and binary size are not measured yet.

## 10. Reproducibility

```powershell
. .\scripts\env.ps1
blood pkg fetch
blood check
blood test ml tests/integration
blood test ml tests/integration --engine vm
blood lint
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\compare.py k_means --runs 5
python scripts\plot_k_means.py
# after compare.py has been run for all nine benchmarks (see docs/SETUP.md, "Reproduce all benchmarks and figures"):
python scripts\prepare_chart_data.py
blood run charts.main
```

Baseline implementations:

- [`benchmarks/blood/k_means/main.blood`](../../benchmarks/blood/k_means/main.blood)
- [`benchmarks/python/k_means.py`](../../benchmarks/python/k_means.py)
- [`benchmarks/python/k_means_numpy.py`](../../benchmarks/python/k_means_numpy.py)
- [`benchmarks/c/k_means.c`](../../benchmarks/c/k_means.c)

## References

- S. P. Lloyd, "Least squares quantization in PCM," *IEEE Transactions on Information Theory* 28(2), 1982, pp. 129–137. DOI: <https://doi.org/10.1109/TIT.1982.1056489>.
- J. MacQueen, "Some methods for classification and analysis of multivariate observations," *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability*, Vol. 1, University of California Press, 1967, pp. 281–297. <https://projecteuclid.org/euclid.bsmsp/1200512992>.
- D. Arthur and S. Vassilvitskii, "k-means++: The advantages of careful seeding," *Proceedings of the 18th Annual ACM-SIAM Symposium on Discrete Algorithms (SODA '07)*, 2007, pp. 1027–1035. <https://dl.acm.org/doi/10.5555/1283383.1283494> (author PDF: <https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf>).
- T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*, 2nd ed., Springer, 2009: Section 13.2.1 (K-means Clustering, p. 460) and Section 14.3.6 (K-means, p. 509). DOI: <https://doi.org/10.1007/978-0-387-84858-7>.
- Blood language repository and documentation: <https://github.com/anomalyco/blood>; its built-in `pkg/kmeans` package (`kmeans.blood`, `README.md`) was inspected as a reference for this step.
