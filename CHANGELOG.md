# Changelog

All notable changes to BLOOD ML LAB are documented here. Format follows Keep a Changelog; versions follow Semantic Versioning before 1.0 (minor versions may break compatibility).

## [0.18.0] - 2027-01-01

### Added

- Implemented k-medoids clustering from scratch in pure Blood (`ml/k_medoids.blood`): `Alternate` (Park & Jun 2009) and `Pam` (Kaufman & Rousseeuw 1990 SWAP) methods; `Euclidean`, `Manhattan`, `SquaredEuclidean`, and direct precomputed symmetric distance matrices (`fit_kmedoids_precomputed`); `Heuristic`, `Build` (PAM BUILD), `KMedoidsPlusPlus`, and `Random` initializers plus custom initial medoids (`fit_kmedoids_from`) and `max_iter = 0` init-only support; and inference/scoring (`predict_kmedoids`, `transform_kmedoids`, `score_kmedoids`) with explicit `KMedoidsError` variants.
- Registered 15 new tests (`KMD-U1..9`, `KMD-C1..5`, `KMD-I1`) in `ml/k_medoids_tests.blood`, `tests/integration/k_medoids_pipeline_tests.blood`, and `docs/TESTS.md` (159 total: 104 unit, 45 comprehensive, 10 integration), passing natively, on `--engine vm`, and with 0 `blood lint` findings.
- Added four-language `k_medoids` benchmarks (`benchmarks/blood/k_medoids/`, `benchmarks/c/k_medoids.c`, `benchmarks/python/k_medoids.py`, `benchmarks/python/k_medoids_numpy.py`) with `--history` parity, `scripts/plot_k_medoids.py`, `charts/main.blood` / `scripts/prepare_chart_data.py` / `scripts/check_reports.py` integration, and CI/workflow wiring (`.github/workflows/ci.yml`, `ci-macos.yml`, `linux-benchmarks.yml`).
- Published Report 10 (`docs/results/k-medoids.md`, macOS 15.7.9 Apple M4 on Blood `0.0.30`), 5 new figures (`docs/results/figures/blood/k_medoids_{clusters,inertia,timing,history}.png`, `runtime_k_medoids.png`, bringing total figures to 61), and refreshed `benchmark_summary.png`, `README.md`, `docs/README.md`, `docs/SETUP.md`, and `docs/ROADMAP.md`.

## [0.17.0] - 2027-01-01

### Changed

- Upgraded the pinned Blood toolchain from `0.0.28` to `0.0.30` (two-release jump through `0.0.29`): verified the Windows archive SHA-256 (`cd2afe5aeeb4a63d72cf7800b27bb349a99b069ddbae7592852778dbf9fddbec`), installed with the official installer, moved `workspace.blood` to `0.0.30`, updated `BLOOD_VERSION` in all CI workflows, and refreshed setup, project, test-registry, and agent docs. Project version is now `0.17.0`.
- Reviewed the `0.0.29` and `0.0.30` `UPGRADE.md`/`api-diff.txt` and bundled migration rules: `blood pkg update --dry-run` reported the lock unchanged and `blood pkg fetch` verified both dependencies. `blood rewrite` is unavailable on Windows (exit 2), so migration was reviewed manually; no workspace source edits were required (no `@sealed`/`impl`/`Grant`, `filled`/`slice.new`, TLS/crypto, or `pkg/` sources; `0.0.30` has 0 public API changes).
- Rebuilt all benchmark binaries and reran the full 20-repetition core and large-input sessions plus scaling, ISA-control, k-means ablation, system-metrics (`BLOOD_PKG_CACHE` preserved for cold-cache samples), and real-data studies on Blood `0.0.30`. Refreshed all eleven core/peak/Rust reports, README, system-analysis/scaling/real-data reports, all 56 figures (including the Linux supplement from workflow run `53172385188`), and added `docs/notes/2027-01-01-blood-0.0.30-upgrade.md`.

### Known changes

- Blood `0.0.30` passes all 144 tests natively and on the VM engine with 0 `blood lint` findings and identical parity outputs, and recovers the fixed-size `0.0.28` slowdowns with unchanged sources: k-means (`20.42 -> 8.15 ms`, now fastest ahead of C `10.03 ms` and Rust `11.24 ms`), PCA (`7.37 -> 2.47 ms`; C `2.19 ms`, Rust `1.41 ms`), large PCA (`458.17 -> 169.22 ms`; C `157.32 ms`, NumPy `349.69 ms`; C-row drift warning `26.4%`), and decision tree (`20.20 -> 14.62 ms`; C `14.53 ms`). Compile/codegen and scaling entry points moved differently: the scaling k-means `n=12,000` and PCA `d=256` Blood medians are slower (`6.991 -> 9.694 ms`, `259.17 -> 643.06 ms`) than on `0.0.28`; reports state the measurements as observed.

## [0.16.0] - 2026-12-31

### Changed

- Upgraded the pinned Blood toolchain from `0.0.26` to `0.0.28` (two-release jump through `0.0.27`): verified the Windows archive SHA-256 (`096ab95093b94792736121437f43f5eed7a240d14030196c126db79dd1f6aa0b`), installed with the official installer, moved `workspace.blood` to `0.0.28`, updated `BLOOD_VERSION` in all CI workflows, and refreshed setup, project, test-registry, and agent docs. Project version is now `0.16.0`.
- Reviewed the `0.0.27` and `0.0.28` `UPGRADE.md`/`api-diff.txt` and bundled migration rules: `blood pkg update --dry-run` reported the lock unchanged and `blood pkg fetch` verified both dependencies. `blood rewrite` is unavailable on Windows (exit 2), so migration was reviewed manually; no workspace source edits were required (no removed/changed APIs, root `Grant`, `filled`/`slice.new`, TLS/crypto, or `pkg/` sources).
- Rebuilt all benchmark binaries and reran the full 20-repetition core and large-input sessions plus scaling, ISA-control, k-means ablation, system-metrics (`BLOOD_PKG_CACHE` preserved for cold-cache samples), and real-data studies on Blood `0.0.28`. Refreshed all eleven core/peak/Rust reports, README, system-analysis/scaling/real-data reports, all 56 figures (including the Linux supplement from workflow run `52934293147`), and added `docs/notes/2026-12-30-blood-0.0.28-upgrade.md`.

### Known changes

- Blood `0.0.28` passes all 144 tests natively and on the VM engine with 0 `blood lint` findings and identical parity outputs, but its measured timings regress substantially on k-means (`7.83 -> 20.42 ms`), PCA (`2.43 -> 7.37 ms`), large PCA (`137.11 -> 458.17 ms`), and decision tree (`14.62 -> 20.20 ms`) while C/Python/NumPy/Rust remain in the same range modulo session noise; the upgrade note records a same-machine `0.0.26` vs `0.0.28` binary check and assembly-count change.

## [0.15.0] - 2026-12-30

### Fixed

- Runtime-shape fairness: C and Rust k-means/PCA/MLP baselines now use non-inlined `fit_*` functions with runtime `n`/`dims`/`k`/`hidden`/`epochs` parameters hidden from constant propagation (`volatile`/`std::hint::black_box`). Reran the affected 20-repetition comparisons (plus `pca_large`) and regenerated Reports 5, 8, 9, peak-track, Rust comparison, README, and system/scaling analyses; Blood is now fastest on k-means, C leads MLP, and Rust leads PCA.
- Compile-time cache transparency: `scripts/system_metrics.py` records both warm/incremental Blood build time and true cold-cache time using fresh external `BLOOD_CACHE_DIR` samples; system-analysis table/narrative report both (~0.45 s warm vs ~14.2-14.7 s cold), and C/Rust fresh-process compile times are shown consistently.
- Dynamic compiler/interpreter labels in `scripts/compare.py` from `clang --version`, `rustc --version`, and `sys.version`; `check_reports.py` canonicalizes version labels for Linux/CI smoke runs.
- Real-data bootstrap seed now uses `enumerate(METRICS)` (no equal-length metric collisions), unused helper removed, and CIs refreshed; `README.md` Engineering notes links the remediation notes.
- Repeated scaling study: `scripts/scaling_study.py` defaults to 5 runs per scenario/language with raw samples and median `fit_ns` stored, parity checked across runs; report numbers refreshed (including corrected footprint labels).
- Added ISA-flag control (`scripts/isa_flags_study.py`) with aligned C (`-march=x86-64-v3 -ffp-contract=off`) and Rust (`-C target-cpu=x86-64-v3`) timings, and k-means C finiteness-check ablation (`scripts/ablation_kmeans.py`, `-DKMEANS_FINITE_CHECK`); both tabulated in `docs/results/system-analysis.md`.
- Added manual Linux full-benchmark workflow (`.github/workflows/linux-benchmarks.yml`) and `docs/results/linux-benchmarks.md` with Ubuntu/CPU/toolchain details, 20-run medians, drift warning disclosure, and a new `scripts/plot_linux.py` summary figure. CI now runs one-repeat scaling, ablation, and ISA controls (Linux x86-64).
- Following the final independent evaluation, documented that `benchmarks/c/scaling.c` specializes k-means for compile-time `d=2, k=6` (unlike aligned `benchmarks/c/k_means.c`) and aligned the scaling discussion with the system-analysis ablation; removed stale `small-d` Rust PCA wording; documented the Linux large-input naive Bayes gap (`2.34x` vs `1.03x` on Windows); and labelled Blood bars `(warm cache)` in `system_metrics.png`.
- Fixed the C scaling k-means timing boundary so `malloc`/`make_kmeans_data`/`free` for the input array happen outside `fit_ns` (matching Blood and NumPy), refreshed the 5-run scaling table/figure/discussion and ISA control after the rerun, cleared the RSS legend overlap in `system_metrics.png`, and updated `k-means.md` wording to refer to all nine benchmarks.

### Changed

- Version 0.15.0; figures 56 (55 prior + Linux supplement); updated notes, README, PROJECT, SETUP, BACKLOG, and report tables/prose for the Revision 3 evidence.

## [0.14.0] - 2026-12-30

### Fixed

- PCA numerical-rank criterion: residual check now uses the scale-consistent Frobenius norm (and post-lambda eigenvalue cutoff) with documented `tol` coupling; constant-column and rank/eigenvalue checks mirrored in C, Rust, NumPy, and pure-Python baselines. Added Blood comprehensive test `PC-C6` (64D weak component, total 144 tests: 95 unit, 40 comprehensive, 9 integration) and `scripts/test_pca_edges.py` with C/Rust `--edge-check` modes.
- Timing harness redesigned: all core/peak/Rust implementations for a benchmark run in one randomized/interleaved invocation (deterministic order seed recorded with timeline), repeated 20 times after 2 warm-ups; Student-t 95% CIs replace the normal approximation, paired bootstrap ratio/difference CIs and a first-half/second-half drift diagnostic are reported, and separate `*_peak`/`*_rust` compare configurations were removed. Reports/README now quote only one-invocation JSON provenance.
- `scripts/prepare_chart_data.py` uses the shared combined absolute/relative tolerance for history, final-value, and sweep parity (not only sweeps); harness self-tests cover t-CI, interleaved orders, paired bootstrap, drift, and optional-Rust skipping.
- Real-data study: seeded stratified 75/25 splits (default 10 seeds) with mean ± SD and percentile-bootstrap 95% CIs, while retaining the systematic split as a smoke test; Blood PCA ratios verified against NumPy on every split. Standard-deviation floor is consistently `1e-12`; both committed dataset SHA-256 checksums documented and verified by `scripts/real_data_study.py` (Ionosphere committed hash added).
- CI/documentation: Windows installer pinned to the `v0.0.26` tag instead of `HEAD`; CI now runs PCA edge checks, large-input parity, system metrics, supplementary figures, and report-number checking; `scripts/check_reports.py` validates report/README timing tables against JSON; `scripts/check_docs.py` checks `blood --list` registry names, personal absolute paths, and new obsolete-claim guards.
- Corrected scaling report per-point arithmetic (formula `fit_ms / (200 × n_train)`; refreshed report reports `1.82` and `1.83 ns` per point per query), stale README parity/CI claims, the naive-Bayes "no real dataset" limitation sentence, and the k-means "assigned each sample" typo; the personal Windows user-profile path was replaced with `%LOCALAPPDATA%\Programs\Blood`.
- Documentation cleanup: added `docs/notes/2026-12-30-revision2-fixes.md`, marked the earlier reviewer-response note as historical for superseded timing details, and refreshed BACKLOG/PROJECT/SETUP/README statuses.

### Changed

- Version 0.14.0; figures remain 55; actual real-data evidence is framed explicitly as a two-PC pipeline pilot with d-dimensional classifier APIs tracked as `GEN-09`.

## [0.13.0] - 2026-12-30

### Added

- Timing protocol upgrade: `scripts/compare.py` now defaults to 20 timed runs after 2 untimed warm-ups, reports min/Q1/median/Q3/IQR/mean/sample standard deviation/95% CI of the mean, records session metadata in JSON, and keeps all raw samples. `scripts/test_harness.py` covers the new dispersion helpers. The nine reports and README use one unified 20-run session.
- Large-input precision track (`--large`) for naive Bayes (10M train / 250k holdout) and PCA (5M x 4) in Blood, C, pure Python, and NumPy, plus `naive_bayes_large` and `pca_large` compare entries.
- Idiomatic/peak baseline track with `benchmarks/c/k_nearest_neighbors_peak.c`, `benchmarks/python/k_nearest_neighbors_peak.py`, `benchmarks/python/k_means_peak.py`, and `benchmarks/python/decision_tree_peak.py`; `/docs/results/peak-track.md`.
- Safe Rust baselines (`benchmarks/rust/{k_means,pca,mlp}.rs`, no `unsafe`) and `/docs/results/rust-comparison.md`; optional Rust discovery in `scripts/env.*` and build scripts.
- System metrics: `scripts/system_metrics.py` (compile time, executable size, whole-process peak RSS) and `/docs/results/system-analysis.md` with LLVM IR/assembly evidence on validation checks, bounds traps, vectorization, and FMA contraction.
- Scaling study (`benchmarks/blood/scaling`, `benchmarks/c/scaling.c`, `benchmarks/python/scaling.py`, `scripts/scaling_study.py`) and `/docs/results/scaling.md` across `n` and `d`, crossing cache/working-set levels.
- Real-data pipeline (`benchmarks/blood/real_data`, package `bench.real_data`) and two committed CC BY 4.0 datasets (`datasets/wdbc.csv`, `datasets/ionosphere.csv`, provenance in `datasets/README.md`), verified by `scripts/real_data_study.py` and reported in `/docs/results/real-data.md`.
- `scripts/plot_supplement.py` generating seven supplementary figures (`peak_track`, `rust_comparison`, `system_metrics`, `scaling_knn`, `scaling_kmeans`, `scaling_pca`, `real_data_accuracy`); total figures now 55.
- `docs/notes/2026-12-30-reviewer-response.md` documenting the additions, Blood compiler/manifest findings, and reproduction gotchas.

### Changed

- Updated all nine result reports and README key results to the unified 20-run tables with dispersion/CI and the large-input naive Bayes/PCA checks; outdated "5 runs / no warm-up" claims replaced.
- `docs/PROJECT.md` methodology/layout, `docs/SETUP.md` pipeline and health checklist, `docs/ROADMAP.md`, `docs/BACKLOG.md` (`GEN-01`/`GEN-03`/`GEN-04`/`GEN-05`, `KN-02`, `MLP-04` done, new `GEN-09`/`GEN-10`), and `docs/README.md` updated for the new studies.
- Version 0.13.0, 143 tests unchanged, Blood pinned at 0.0.26.

## [0.12.2] - 2026-12-29

### Fixed

- `docs/results/linear-regression.md`: removed the stale limitation claiming the closed form uses raw normal-equation sums; it now documents the centered two-pass Kahan implementation, tested large-offset/constant behavior, and the checked `mse_checked` companion.
- Removed stale cross-benchmark claims from other reports: Report 2 now uses the `2.8e-17` agreement figure, Report 3 points to the nine-benchmark summary, Report 5 includes MLP in the pure-Python ratio context, Report 7 documents exact constant-feature floor handling, and Report 8 states the deterministic rank-threshold behavior.
- `docs/BACKLOG.md`: marked `DOC-03` done and linked the documentation index.

### Added

- `scripts/check_docs.py`: dependency-free documentation hygiene check for relative links/images, disallowed `\operatorname` macros, test-registry summary/row counts and README/report counts, version agreement across `ml/package.blood`/`CITATION.cff`/`CHANGELOG.md`, and guards against known obsolete claims. It runs in Linux and macOS CI and is listed in the setup health checklist and documentation guide.

## [0.12.1] - 2026-12-29

### Changed

- Documentation restructure: added [`docs/README.md`](docs/README.md) as the grouped documentation index (project guides, nine reports, engineering notes, figures, reading order).
- README.md cleanup: replaced the long benchmark narrative with a compact setup note, results table, three takeaways, and summary figure; grouped the documentation links; simplified the repository layout; shortened Quick start and moved the full nine-benchmark reproduction pipeline to [`docs/SETUP.md`](docs/SETUP.md#reproduce-all-benchmarks-and-figures).
- Report reproducibility notes now point to the full pipeline in `docs/SETUP.md`; `PROJECT.md` layout and documentation standards list the index and the new placement of the pipeline.
- No algorithm or benchmark logic changed; test counts and benchmark results are unchanged.

## [0.12.0] - 2026-12-29

### Fixed

- Exact degenerate/constant handling for non-exact f64 values such as `0.1` and `1/3`: statistics (`variance`, `sample_variance`, `std_dev`, `covariance`, `correlation`), regression metrics (`r2`), Gaussian naive Bayes variance floors, and PCA constant columns now detect exact equality/finiteness before rounding-prone centering. Linear regression uses centered two-pass Kahan OLS and detects exact constant `x` after input validation.
- PCA rank deficiency: constant non-exact data returns `Degenerate`; double modified Gram-Schmidt plus the documented `total_variance * tol` residual/eigenvalue threshold prevents duplicate eigenvectors and ratio sums above one for extra components beyond numerical rank.
- Checked integer overflow in `mlp_hash32`/`pca_hash32`: arguments are reduced modulo `2^32` before multiplication, so valid large `u64` seeds no longer trap Blood and match C/Python modulo semantics.
- Logistic softplus now uses `log1p` in Blood, C, and Python (NumPy already used `logaddexp`), preserving tiny tails at large logits. Naive Bayes log loss computes the tail separately when the chosen class is the maximum, avoiding cancellation to zero for finite log joints around `-1e308` across Blood, C, Python, NumPy, and the plotting helper.
- Prediction boundary convention: logistic regression now uses the logit sign (`z >= 0`), matching MLP and naive Bayes; docs and tests state that probability can round to `0.5` for tiny negative logits, and `predict == (probability >= 0.5)` is not claimed at rounding boundaries.
- Public model validation: malformed MLP/NaiveBayes/PCA models return `BadOption`/`BadDims`/`NotFinite` rather than trapping or producing late overflows; k-means already validated centroid blocks.
- Parity harness: `scripts/compare.py` rejects non-finite tokens, preserves integer fields, checks parity across every run and implementation, and uses finite absolute/relative tolerance; `scripts/prepare_chart_data.py` rejects non-finite history/sweep values; new dependency-free `scripts/test_harness.py` self-test.

### Added

- `LinearRegression.mse_checked`: fallible companion to documented unchecked `mse`, returning `FitError.Overflow` for non-finite/overflowing model/data/results.
- 15 new regression tests, bringing the suite to 143 tests (95 unit, 39 comprehensive, 9 integration): closed-form constant/large-offset and checked-mse cases, exact non-exact constants for stats/metrics/NB/PCA, PCA rank-deficiency and malformed-model tests, large-seed hash initialization, log-tail/boundary/malformed-model tests for logistic/MLP/NB, and updates to the test registry.
- `docs/notes/2026-12-29-evaluation-fixes.md` documenting the remediation, the Blood integer-overflow trap, and scoped caveats (`LOG-04`, `KM-05`, `DT-04`).

### Changed

- Report 2 attributions/output table, Report 3 boundary/tail/hash-caveat text, Report 7 tail-floor/boundary details, Report 8 iteration counts/notation and rank-deficiency behavior, and Report 9 parameter/complexity/boundary details corrected; README, SETUP, PROJECT, ROADMAP, TEST registry, and BACKLOG counts/statuses updated. Version 0.12.0, 143 tests, 48 figures.

## [0.11.0] - 2026-12-29

### Added

- `ml/mlp.blood`: two-layer multilayer perceptron (two inputs → sigmoid hidden layer → one sigmoid output) with stable sigmoid and softplus cross-entropy, full-batch backpropagation gradients using Kahan summation, deterministic hash-derived weight initialization and zero biases, `init_mlp`, `mlp_gradient`, `fit_mlp`, `probability`, `predict`, `log_loss`, and `accuracy`; explicit `MlpError` failures (`Empty`, `BadOption`, `NotFinite`, `Overflow`).
- 15 new registered tests (10 unit, 4 comprehensive, 1 integration), bringing the suite to 128 tests (82 unit, 37 comprehensive, 9 integration): deterministic initialization, hand-computed outputs and hidden gradients, one-step consistency, large-logit stability, all error variants including update overflow, finite-difference gradient check, monotonic XOR-like training, duplicate-row invariance, XOR capacity of one versus four hidden units, and a train/holdout pipeline test.
- Four-language MLP benchmark (Blood, C, Python, NumPy) on 1,000 train / 400 holdout deterministic XOR-like four-cluster points (`hidden = 4`, `epochs = 300`, `lr = 2.0`, `seed = 7`) with parity over 22 fields and a 301-point untimed `--history`, three matplotlib figures, three hemocharts figures, and Report 9 (`docs/results/mlp.md`).
- `scripts/plot_mlp.py`; MLP integrated into `scripts/compare.py`, `scripts/prepare_chart_data.py`, build scripts, CI, the hemocharts history/parity/runtime charts (`mlp_history.png`, `mlp_history_parity.png`, `runtime_mlp.png`), and the nine-benchmark summary chart.
- `docs/notes/2026-12-29-mlp.md` with MLP implementation notes.

### Changed

- `docs/ROADMAP.md` marks Step 9 done and Step 10 (SIMD/optimization with `blood bench` and `blood profile`) next; `README.md`, `docs/PROJECT.md`, `docs/SETUP.md`, and `docs/TESTS.md` reflect 128 tests and 48 figures (27 matplotlib + 21 hemocharts); earlier reports carry updated total counts, benchmark lists, and reproduction notes.
- `docs/BACKLOG.md` adds the MLP limitation group (`MLP-01`–`MLP-05`) and refreshes cross-cutting counts for nine benchmarks.

## [0.10.0] - 2026-12-29

### Added

- `ml/pca.blood`: population-covariance PCA on row-major data with two-pass Kahan means/covariance, deterministic hash-derived power iteration, re-orthogonalization against previous eigenvectors, Hotelling deflation, canonical eigenvector signs, Rayleigh-quotient eigenvalues, explained-variance ratios, and `Pca.project`; explicit `PcaError` failures (`Empty`, `TooFew`, `BadDims`, `BadOption`, `NotFinite`, `Degenerate`, `NoConvergence`, `Overflow`).
- 15 new registered tests (10 unit, 4 comprehensive, 1 integration), bringing the suite to 113 tests (72 unit, 33 comprehensive, 8 integration): hand-computed diagonal/correlated/3D eigensystems, projection variances and reconstruction errors, all error variants including non-convergence and overflow, deterministic signs, 4D reference spectrum, nested component sweep, order invariance, and a train/holdout PCA reconstruction pipeline.
- Four-language PCA benchmark (Blood, C, Python, NumPy) on 100,000 4D deterministic Hadamard-mixed uniform points with parity over 28 fields and a 4-component untimed `--sweep`, three matplotlib figures, two hemocharts figures, and Report 8 (`docs/results/pca.md`).
- `scripts/plot_pca.py`; PCA integrated into `scripts/compare.py`, `scripts/prepare_chart_data.py`, build scripts, CI, the hemocharts sweep/runtime charts (`pca_sweep.png`, `runtime_pca.png`), and the eight-benchmark summary chart.
- `docs/BACKLOG.md`: consolidated living register of deferred work, known limitations, and risks across all steps; linked from the README, PROJECT.md, and reports.
- `docs/notes/2026-12-29-pca.md` with PCA implementation notes.

### Changed

- `docs/ROADMAP.md` marks Step 8 done and Step 9 (small MLP with backpropagation) next; `README.md`, `docs/PROJECT.md`, `docs/SETUP.md`, and `docs/TESTS.md` reflect 113 tests and 42 figures (24 matplotlib + 18 hemocharts); earlier reports carry updated total counts, benchmark lists, and reproduction notes.
- Documentation hygiene pass: corrected stale counts, links, and Markdown math macros; added the backlog to the repository layout.

## [0.9.0] - 2026-12-29

### Added

- `ml/naive_bayes.blood`: binary Gaussian naive Bayes on two numeric features with diagonal class-conditional variances, two-pass Kahan moment estimates, positive `variance_floor` clamping, stable log-posterior and log-loss evaluation, and explicit `NaiveBayesError` failures (`Empty`, `OneClass`, `BadOption`, `NotFinite`, `Overflow`).
- 14 new registered tests (9 unit, 4 comprehensive, 1 integration), bringing the suite to 98 tests (62 unit, 29 comprehensive, 7 integration): hand-computed parameter fits, variance clamping, symmetric posterior and tie rule, identical-class analytic `ln 2` loss, unequal-variance quadratic boundary, all error variants, overflow in moments and log densities, direct-probability consistency, reference quasi-Gaussian dataset, floor sweep, order invariance, zero-variance classes, and a train/holdout pipeline test matching the analytic Bayes accuracy.
- Four-language Gaussian naive Bayes benchmark (Blood, C, Python, NumPy) on 200,000 training / 50,000 test deterministic quasi-Gaussian points with parity over 16 fields and a 10-floor untimed `--sweep`, three matplotlib figures, two hemocharts figures, and Report 7 (`docs/results/naive-bayes.md`).
- Naive Bayes integrated into `scripts/compare.py`, `scripts/plot_naive_bayes.py`, `scripts/prepare_chart_data.py`, the build scripts, CI, the hemocharts sweep/runtime charts (`naive_bayes_sweep.png`, `runtime_naive_bayes.png`), and the seven-benchmark summary chart.

### Changed

- `docs/ROADMAP.md` marks Step 7 done and Step 8 (PCA with power iteration) next; `README.md`, `docs/PROJECT.md`, `docs/SETUP.md`, and `docs/TESTS.md` reflect 98 tests and 37 figures (21 matplotlib + 16 hemocharts); earlier reports carry the updated total counts and reproduction notes.

## [0.8.1] - 2026-12-29

### Fixed

- `ml/stats.blood`: `correlation` now checks finite variance/covariance sums and evaluates the denominator as `sqrt(sxx) * sqrt(syy)` instead of `sqrt(sxx * syy)`, so finite large-scale inputs no longer overflow the product and return a wrong `0`; added regression assertions in `ml/stats_tests.blood`.
- `docs/results/decision-tree.md`: replaced `\operatorname{Gini}` with `\mathrm{Gini}` so GitHub renders the math without the disallowed-macro error.
- Corrected stale test counts (84 tests), benchmark counts (six), literal question-mark encoding glitches, and the k-means++ distance notation in reports; documented the empty-cluster monotonicity argument in Report 5 and the normal-equation cancellation caveat in Report 1.
- Recorded the independent audit pass in `docs/PROJECT.md` and Report 2; `ml/package.blood` and `CITATION.cff` bumped to `0.8.1`.

## [0.8.0] - 2026-12-29

### Added

- `ml/decision_tree.blood`: binary CART classification tree on two numeric features with Gini impurity, exact integer rational split comparison, checked split-score arithmetic, deterministic feature/threshold tie rules, adjacent-float midpoint fallback, `max_depth`/`min_samples_leaf` limits, majority leaves with ties to `false`, recursive `TreeNode`, `DecisionTree`, and explicit `TreeError` failures (`Empty`, `BadOption`, `NotFinite`, `Overflow`).
- 14 new registered tests (9 unit, 4 comprehensive, 1 integration), bringing the suite to 84 tests: hand-computed splits, majority/tie rules, threshold and feature ties, leaf-size and depth limits, duplicate and adjacent-float values, explicit error variants, exact rational ordering and overflow detection, XOR capacity, reference depth curves, order invariance, full-tree memorization, and a train/holdout pipeline test.
- Four-language benchmark for the decision tree (Blood, C, Python, NumPy) with exact parity over 8 fields and all 10 rows of the untimed `--sweep` mode (`max_depth = 1..10`), three matplotlib plots, and Report 6 (`docs/results/decision-tree.md`).
- Decision tree integrated into `scripts/compare.py`, `scripts/prepare_chart_data.py`, the build scripts, CI, the hemocharts sweep/runtime charts (`decision_tree_sweep.png`, `runtime_decision_tree.png`), and the six-benchmark summary chart.
- `docs/notes/2026-12-29-decision-tree.md` with Blood implementation notes.

### Changed

- `docs/ROADMAP.md` marks Step 6 done and Step 7 (Naive Bayes) next; `README.md`, `docs/PROJECT.md`, `docs/SETUP.md`, and `docs/TESTS.md` reflect 84 tests and 32 figures (18 matplotlib + 14 hemocharts).

## [0.7.0] - 2026-12-29

### Changed

- Upgraded the pinned Blood toolchain from `0.0.25` to `0.0.26` (`#2be6ca2d`): verified the Windows archive SHA-256, moved `workspace.blood`, and updated CI (`BLOOD_VERSION`), setup docs, version badges, and prerequisite text.
- `blood pkg update --dry-run` reported the lock unchanged; `blood pkg fetch` verified both hemocharts packages; the pinned hemocharts commit compiles unchanged on 0.0.26. `blood rewrite --to 0.0.26 --from 0.0.25` is not available on Windows, so the migration/API diff was checked manually; no workspace source changes were required.
- All 70 tests pass natively and on the VM engine; `blood check` is clean and `blood lint` reports 0 findings on 0.0.26.
- Rebuilt all five benchmark binaries with Blood 0.0.26, reran 5-run comparisons, histories, figures (all 27 in `docs/results/figures/blood/`), and refreshed report/README tables from the new session; numerical parity is unchanged.

## [0.6.0] - 2026-12-28

### Added

- `ml/k_means.blood`: Lloyd's k-means on row-major `f64` samples with `dims` features, seeded k-means++ initialization (`std.rand.seeded`), supplied-centroid fitting (`fit_kmeans_from`), nearest-centroid assignment (`assign_kmeans`), deterministic distance ties and empty-cluster recovery, inertia history, and explicit `KMeansError` failures.
- 12 new registered tests (6 unit, 5 comprehensive, 1 integration), bringing the suite to 70 tests: hand-computed Lloyd steps, ties, empty-cluster recovery, invalid inputs, seeded blob recovery, order invariance, all-equal and `k = n` edge cases, non-increasing inertia, and a train/holdout pipeline test.
- Four-language benchmark for k-means (Blood, C, Python, NumPy) with exact parity over 14 fields and all 36 inertia history points, three matplotlib plots, and Report 5 (`docs/results/k-means.md`).
- k-means `--history` mode collected by `scripts/prepare_chart_data.py`, rendered by `charts/main.blood` (`k_means_history.png`, `runtime_k_means.png`), and included in the cross-algorithm summary chart.
- `scripts/plot_k_means.py`; `scripts/compare.py`, build scripts, and CI updated for the fifth benchmark.

### Changed

- All 27 report figures now use a shared dark Blood visual identity (near-black canvas, charcoal grid, off-white text, blood-red accent; language palette Blood `#ff4057`, C `#e3e1dd`, NumPy `#ffe6a3`, Python `#ff8fb1`): the matplotlib scripts use the new `scripts/plot_style.py`, and `charts/main.blood` configures `hemocharts.Theme.blood()` with the same palette.
- Replaced the banner with the dark black-and-blood-red BLOOD ML LAB banner (`assets/banner-blood.jpg`) matching the chart theme.
- Moved all 27 dark-theme PNGs into `docs/results/figures/blood/` and updated script outputs and report links, so local and GitHub previews do not keep cached white-theme images.
- Removed the HOL Blood scan badge from the README, the `.github/workflows/blood-scan.yml` workflow, and the `hol/blood-scan-badge` and `hol/blood-scan-workflow` branches.

## [0.5.0] - 2026-12-28

### Added

- `ml/linear_regression.blood`: public `linear_batch_gradient` (hand-checked in `LR-U7`); `fit_gradient_descent` now uses it.
- Untimed `--history` modes in the linear- and logistic-regression benchmarks for Blood, C, Python, and NumPy (`epoch,loss` for epochs 0..E) and an untimed `--sweep` mode for k-NN (`k,accuracy,predicted_true` for odd `k = 1..29`).
- `scripts/prepare_chart_data.py`: collects per-epoch histories, the k sweep, and timing samples; validates parity at every epoch and k; writes chart input files to `results/tmp/chart_data/` and checks to `results/tmp/chart_checks.json`.
- Blood package `charts/` rendering ten comparison figures with hemocharts 0.1.0 (MIT, pinned by commit in `package.lock`): per-language cost histories and relative-spread parity charts for linear and logistic regression, the k-NN accuracy sweep, normalized run-to-run box plots for all four benchmarks, and a cross-algorithm slowdown chart.
- `scripts/compare.py` now stores every timed sample (`samples_ms`) in its JSON output.
- Supplementary figures, parity tables, and discussion in all four reports; cross-algorithm summary chart in the README; dated note `docs/notes/2026-12-28-hemocharts-and-cross-language-charts.md`.

### Changed

- C and Python linear-regression baselines use the gradient-first update order `lr * (gw / n)` to match Blood and NumPy; final benchmark values are unchanged.
- Test suite now has 58 tests (added `LR-U7`).
- CI fetches Blood packages (`blood pkg fetch`) before checks and renders the hemocharts figures after the Python plot scripts; all timing tables, plots, and README numbers are refreshed from one 5-run session.

## [0.4.0] - 2026-12-28

### Added

- `ml/k_nearest_neighbors.blood`: brute-force k-NN with squared Euclidean distance, full sort, deterministic distance and vote tie rules, `predict`, `predict_all`, `accuracy`, `squared_distance`, and `distance`; explicit `KnnError` failures.
- 13 new registered tests (8 unit, 4 comprehensive, 1 integration), bringing the suite to 57 tests: tie rules, XOR capacity, order invariance, and reference holdout accuracies across k.
- Four-language benchmark for k-NN (Blood, C, Python, NumPy) with parity over accuracy and positive count, three plots, and Report 4 (`docs/results/k-nearest-neighbors.md`).
- `scripts/plot_k_nearest_neighbors.py`; `scripts/compare.py`, build scripts, and CI updated for the fourth benchmark.

## [0.3.0] - 2026-12-28

### Added

- `ml/logistic_regression.blood`: binary logistic regression with two features, stable `sigmoid`, stable softplus-based cross-entropy, `batch_gradient`, `fit_logistic_gradient_descent`, `probability`, `predict`, `log_loss`, and `accuracy`; explicit `LogisticError` failures.
- 14 new registered tests (9 unit, 4 comprehensive, 1 integration), bringing the suite to 44 tests: finite-difference gradient check, separable convergence, XOR ceiling, constant labels, and a held-out train/test pipeline.
- Four-language benchmark for logistic regression (Blood, C, Python, NumPy) with parity over five output fields, three plots, and Report 3 (`docs/results/logistic-regression.md`).
- `scripts/plot_logistic_regression.py`; `scripts/compare.py`, build scripts, and CI updated for the third benchmark.

## [0.2.0] - 2026-12-28

### Added

- `ml/stats.blood`: mean, population and sample variance, standard deviation, covariance, and Pearson correlation with two-pass variance and compensated (Kahan) summation; explicit `StatsError` failures.
- `ml/metrics.blood`: MSE, MAE, and R² with explicit `MetricError` failures, including `ConstantTarget` for R² on constant targets.
- 20 new registered tests (14 unit, 5 comprehensive, 1 integration), bringing the suite to 30 tests, all passing natively and on `--engine vm`.
- Four-language benchmark for descriptive statistics and regression metrics (Blood, C, Python, NumPy) with numerical parity over eight output fields, three plots, and Report 2 (`docs/results/descriptive-statistics.md`).
- Multi-benchmark `scripts/compare.py` registry with per-benchmark parity fields and JSON output; build scripts and CI updated for both benchmarks.

### Changed

- CI split into `.github/workflows/ci.yml` (Linux blocking, Windows non-blocking) and `.github/workflows/ci-macos.yml` (weekly and manual), after GitHub arm64 macOS runners occasionally failed to be acquired.

## [0.1.0] - 2026-12-28

### Added

- Blood package `ml` with simple linear regression: closed-form ordinary least squares and batch gradient descent, with explicit `FitError` failures (`ml/linear_regression.blood`).
- 10 registered tests in three levels: unit, comprehensive, and integration (`docs/TESTS.md`); all passing natively and on the VM engine, with 0 lint findings.
- Cross-language benchmark on identical synthetic data (100k points, 200 epochs): Blood `--release`, C `-O3`, pure Python, and NumPy baselines; numerical parity checked within `1e-12`.
- `scripts/compare.py` comparison harness with Markdown table, parity check, and JSON output; `scripts/plot_linear_regression.py` generating three figures in `docs/results/figures/`.
- Report 1: simple linear regression with results, figures, limitations, and reproduction commands (`docs/results/linear-regression.md`).
- Reproducible setup scripts and documentation for Windows, Linux, and macOS (`scripts/env.ps1`, `scripts/env.sh`, `docs/SETUP.md`).
- CI workflows: Linux is blocking and Windows (experimental) is non-blocking in `.github/workflows/ci.yml`; macOS checks run in a separate weekly and manual workflow (`.github/workflows/ci-macos.yml`). Actions are pinned to full commit SHAs.
- Project charter and methodology (`docs/PROJECT.md`), roadmap (`docs/ROADMAP.md`), environment notes (`docs/notes/`), contributing guide, code of conduct, security policy, citation metadata, MIT license, and repository banner.
- GitHub Actions in CI pinned to full commit SHAs, with the reviewed versions recorded in comments.
