# Backlog and Known Limitations

This is the single living register of deferred work, known limitations, and follow-up experiments for BLOOD ML LAB. Each report keeps its own detailed limitations section; this file collects them in one place so later sessions can prioritize work as the project matures toward a paper.

- Status: `open` (not started), `deferred` (intentionally postponed), `planned` (on the roadmap).
- Priority: `P1` important before a public paper submission, `P2` valuable next experiment, `P3` optional/idea.
- Update this file when a new limitation or follow-up appears, and mark items as done when they are addressed. Source links point to the report or roadmap section that motivates the item.

## Cross-cutting and publication readiness

| ID | Item | Source | Priority | Status |
| --- | --- | --- | --- | --- |
| GEN-01 | Reports 1–9 were timed in separate 5-run sessions on the same machine; the summary chart combines the report-table medians. Run one fresh 9-benchmark session after all algorithms are frozen for camera-ready tables and figures. | [README](../README.md), reports 1–9 | P1 | open |
| GEN-02 | Timing results cover one Windows 10 machine only. Collect Linux (CI-grade) and macOS numbers and report them separately; macOS workflow has not been run on the full 9-benchmark pipeline yet. | [PROJECT](PROJECT.md) §7, `.github/workflows/` | P1 | open |
| GEN-03 | Short native fits for naive Bayes (~1 ms) and PCA (~1.5–3 ms) have large relative run-to-run dispersion, and the MLP native timings (~23–32 ms) still show one large C outlier (30.57 ms vs 22.97 ms median). Consider more runs, warm-up, CPU pinning/governor control, or larger datasets for final timing claims. | [Report 7](results/naive-bayes.md), [Report 8](results/pca.md), [Report 9](results/mlp.md) | P1 | open |
| GEN-04 | No real-world dataset benchmark exists yet; all datasets are deterministic synthetic generators. The roadmap's real-data pipeline (Step 11) should add one and keep the synthetic benchmarks as microbenchmarks. | [ROADMAP](ROADMAP.md) | P1 | open |
| GEN-05 | Peak memory, binary size, and build time are listed in the roadmap comparison dimensions but not measured in any report yet. | [PROJECT](PROJECT.md) §7, [ROADMAP](ROADMAP.md) | P2 | open |
| GEN-06 | Raw `compare_*.json` samples and chart data are gitignored; reports contain summary tables and scripts regenerate raw data. Consider an optional artifact/release bundle for archival reproducibility. | [PROJECT](PROJECT.md) §10 | P3 | open |
| GEN-07 | References are verified online per step and cited in each report, but there is no unified bibliography file yet. Consolidate if the reports are merged into a paper. | report reference sections | P3 | open |
| GEN-08 | Windows CI is experimental (`continue-on-error`) and Linux CI uses 3 runs; add scheduled/periodic full 5-run Linux checks and keep the macOS workflow maintained. | `.github/workflows/ci.yml`, `ci-macos.yml` | P2 | open |

## Linear regression

| ID | Item | Source | Priority | Status |
| --- | --- | --- | --- | --- |
| LR-01 | The closed-form fitter now uses centered two-pass Kahan sums, detects exact constant `x` before subtraction, and validates finiteness first; large-offset and non-exact constant cases are covered by tests. | [Report 1](results/linear-regression.md) §3–4 | P2 | done |
| LR-02 | `LinearRegression.mse` remains the documented unchecked fast path; `mse_checked` provides a fallible variant returning `FitError.Overflow` for non-finite model/data/results. | [linear_regression.blood](../ml/linear_regression.blood) | P2 | done |
| LR-03 | Only one feature and no regularization; extension to multiple regression, ridge/lasso, or a learning-rate/epoch sweep is not covered. | [ROADMAP](ROADMAP.md), [Report 1](results/linear-regression.md) | P3 | open |

## Descriptive statistics and metrics

| ID | Item | Source | Priority | Status |
| --- | --- | --- | --- | --- |
| DS-01 | `correlation` returns `NotFinite` when variance sums themselves overflow (beyond ~`1e153` scale); compensated scaling of squared deviations could extend the finite range. | [Report 2](results/descriptive-statistics.md), [stats.blood](../ml/stats.blood) | P3 | open |
| DS-02 | Kahan summation is not exact summation. Extremely ill-conditioned data could justify Neumaier or exact/compensated algorithms; current tests pin the chosen behavior. | [Report 2](results/descriptive-statistics.md) | P3 | open |
| DS-03 | Only the implemented descriptive statistics and regression metrics are covered; quantiles, robust statistics, classification metrics (precision/recall/F1/ROC), and confidence intervals are future work. | [metrics.blood](../ml/metrics.blood), [stats.blood](../ml/stats.blood) | P2 | open |

## Logistic regression

| ID | Item | Source | Priority | Status |
| --- | --- | --- | --- | --- |
| LOG-01 | Unregularized logistic regression has diverging weights on separable data; no L2/prior regularization or early stopping is implemented. | [Report 3](results/logistic-regression.md) §9 | P2 | open |
| LOG-02 | Fixed `epochs = 100`, `lr = 0.5`; no learning-rate/epoch sweep, convergence criterion, or line search is reported. | [Report 3](results/logistic-regression.md) §9 | P2 | open |
| LOG-03 | Binary classification with two features only; multiclass softmax, basis expansion, and probability calibration are not covered. | [logistic_regression.blood](../ml/logistic_regression.blood) | P3 | open |
| LOG-04 | Benchmark and integration data use two multiplicative linear-congruential hashes, whose `(u1, u2)` pairs have a one-dimensional lattice structure modulo `2^32`. The broad overlapping clusters are deterministic and parity-safe, but replacing this generator with the `hash32` mixer requires regenerating Report 3 and integration pinned values. | [Report 3](results/logistic-regression.md) §5, §9 | P2 | open |

## k-nearest neighbours

| ID | Item | Source | Priority | Status |
| --- | --- | --- | --- | --- |
| KN-01 | Brute-force full sort per query (`O(n log n)`); kd-trees, ball trees, and partial selection (`O(n)` selection for small `k`) are not studied. | [Report 4](results/k-nearest-neighbors.md) §9 | P2 | open |
| KN-02 | The C baseline is slower than Blood partly because `qsort` invokes a function-pointer comparator; add a fairer C baseline with inlined sort/partial selection. | [Report 4](results/k-nearest-neighbors.md) §8 | P2 | open |
| KN-03 | High-dimensional degradation and feature scaling are not explored; only two features with equal units are benchmarked. | [Report 4](results/k-nearest-neighbors.md) §9 | P3 | open |
| KN-04 | Deterministic tie rules (lower index, nearest-label vote tie) are used instead of random tie-breaking; alternative tie policies are not benchmarked. | [k_nearest_neighbors.blood](../ml/k_nearest_neighbors.blood) | P3 | open |

## k-means clustering

| ID | Item | Source | Priority | Status |
| --- | --- | --- | --- | --- |
| KM-01 | Lloyd's algorithm finds local minima; one seed and one `k` are benchmarked. Add seed/k/restart sweeps and report stability of inertia/accuracy. | [Report 5](results/k-means.md) §9 | P2 | open |
| KM-02 | Only full-batch Lloyd with k-means++ is implemented; mini-batch, `f32`, alternative initializations, and Hartigan–Wong refinement are not compared. | [ROADMAP](ROADMAP.md), [Report 5](results/k-means.md) | P3 | open |
| KM-03 | External comparison with Blood's bundled `pkg/kmeans` is left as a follow-up experiment (the library `ml` must stay `std`-only with no capabilities). | [Report 5](results/k-means.md) §8 | P3 | open |
| KM-04 | Only 2D Gaussian-style square clusters are benchmarked; higher dimensions, scaling, categorical/noisy data, and edge cases like duplicate points are test-only. | [Report 5](results/k-means.md) §9 | P3 | open |
| KM-05 | The test-only `blob_data` helper uses linear multiplicative hashes; the timed benchmark already uses seeded SplitMix64. Replace test hashes with `hash32` only if pinned test values are regenerated. | [k_means_tests.blood](../ml/k_means_tests.blood) | P3 | open |

## Decision tree

| ID | Item | Source | Priority | Status |
| --- | --- | --- | --- | --- |
| DT-01 | No pruning, cost-complexity pruning, or cross-validation; `max_depth` and `min_samples_leaf` are fixed a priori. | [Report 6](results/decision-tree.md) §9 | P2 | open |
| DT-02 | Binary classification with two numeric features only; multiclass labels, categorical splits, missing values, class weights, and leaf probabilities are not implemented. | [decision_tree.blood](../ml/decision_tree.blood) | P2 | open |
| DT-03 | Surrogate splits, feature importance, and comparison with other tree implementations (e.g., a fair CART library) are not studied. | [ROADMAP](ROADMAP.md), [Report 6](results/decision-tree.md) | P3 | open |
| DT-04 | Exact split scores use checked `u64` arithmetic and fail with `Overflow` for extremely large training counts. Checked overflow is a Blood-library guarantee; C/Python benchmark baselines target the fixed benchmark scale (`n <= 10,000`) and do not emulate the error path. Arbitrary-precision or scaled score handling is future work. | [Report 6](results/decision-tree.md) §9 | P3 | open |

## Gaussian naive Bayes

| ID | Item | Source | Priority | Status |
| --- | --- | --- | --- | --- |
| NB-01 | Model assumes diagonal class-conditional Gaussian features and two classes; full covariance, multiclass, categorical/mixed features, and missing values are not implemented. | [Report 7](results/naive-bayes.md) §9 | P2 | open |
| NB-02 | Priors are raw empirical fractions (no Laplace smoothing); the variance floor is a single fixed hyperparameter (`1e-6` in the timed run) with a 10-value sweep only. | [Report 7](results/naive-bayes.md) §9 | P2 | open |
| NB-03 | Benchmark data deliberately satisfies the naive Bayes assumptions; probability calibration and zero-one-loss behavior on correlated real data (Domingos & Pazzani) are not tested. | [Report 7](results/naive-bayes.md) §8–9 | P1 | open |
| NB-04 | No ROC/calibration curves or cross-validated comparison with logistic regression and decision trees on shared datasets. | [ROADMAP](ROADMAP.md) | P2 | open |

## PCA

| ID | Item | Source | Priority | Status |
| --- | --- | --- | --- | --- |
| PCA-01 | Only dense covariance PCA via power iteration and Hotelling deflation is implemented; SVD-based PCA, QR/Jacobi eigensolvers, and incremental/streaming PCA are not compared. | [Report 8](results/pca.md) §9 | P2 | open |
| PCA-02 | Features are centered but not standardized; a correlation-matrix option, whitening, and scale sensitivity studies are not implemented. | [Report 8](results/pca.md) §8–9 | P2 | open |
| PCA-03 | Over-requesting components beyond the numerical rank now fails deterministically with `Degenerate` using the documented residual/eigenvalue threshold `total_variance * tol`, instead of returning duplicate eigenvectors. Returning deterministic zero-eigenvalue directions with orthonormal completion remains future work; dense storage scales as `d²`. | [Report 8](results/pca.md) §9 | P2 | open |
| PCA-04 | Power iteration converges linearly and can be slow when top eigenvalues are close; `tol` bounds step change, not eigenvector residual or angle error. Residual-based stopping, shifts, and Rayleigh quotient iteration are future work. | [Report 8](results/pca.md) §9 | P3 | open |
| PCA-05 | Benchmark is one synthetic 4D uniform-Hadamard dataset; no real high-dimensional data, probabilistic PCA/EM, kernel PCA, sparse PCA, or reconstruction visualization on a realistic dataset. | [Report 8](results/pca.md) §9 | P2 | open |

## Small neural network / MLP

| ID | Item | Source | Priority | Status |
| --- | --- | --- | --- | --- |
| MLP-01 | Only a fixed-shallow `2 -> 4 -> 1` sigmoid MLP is implemented; general layer/matrix APIs, deeper networks, tanh/ReLU activations, and multiclass softmax are not covered. | [Report 9](results/mlp.md) §9 | P2 | open |
| MLP-02 | Training is plain full-batch gradient descent with fixed epochs/learning rate; momentum, Adam, mini-batches, schedules, early stopping, weight decay, and dropout are not implemented or swept. | [Report 9](results/mlp.md) §9 | P2 | open |
| MLP-03 | One seed, hidden width, and dataset hyperparameter set are benchmarked; no seed variance, hidden-unit sweep, repeated runs, or cross-validation is reported. | [Report 9](results/mlp.md) §8–9 | P2 | open |
| MLP-04 | Benchmark data are a synthetic, well-separated 2D XOR-like pattern; no real tabular dataset, feature scaling, class-imbalance study, or shared-data comparison against logistic regression, trees, and naive Bayes exists. | [Report 9](results/mlp.md) §9 | P1 | open |
| MLP-05 | Sigmoid probabilities saturate and softplus tails underflow for very confident logits; calibration, label noise, and extreme-logit loss behavior are not studied, and the VM test step budget forced smaller test datasets than the benchmark. | [Report 9](results/mlp.md) §9, [notes](notes/2026-12-29-mlp.md) | P3 | open |

## Documentation and maintenance

| ID | Item | Source | Priority | Status |
| --- | --- | --- | --- | --- |
| DOC-01 | Keep test/figure/benchmark counts, version numbers, reproduction commands, and historical decision-log rows consistent in every public Markdown file after each step. | all docs | P1 | ongoing |
| DOC-02 | Run the documentation hygiene pass (working links, GitHub-safe math macros, registry/name equality, no stale count claims) before each commit and at least once before submission. | all docs | P1 | ongoing |
| DOC-03 | README cleanup completed: Key results are split into setup + table + takeaways + summary figure, Documentation is grouped, Quick start is short, the full nine-benchmark pipeline moved to `docs/SETUP.md`, and `docs/README.md` is the documentation index. | [README](../README.md), [docs/README.md](README.md) | P3 | done |
