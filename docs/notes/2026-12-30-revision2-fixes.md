# 2026-12-30: Revision 2 Evaluation Remediation Notes

Notes from addressing the second independent evaluation (Revision 2 in the local
`docs/EVALUATION.md`, which is gitignored and not part of public documentation).

## PCA numerical-rank criterion (NEW-01, NEW-11, NEW-12)

- The old pre-component rank check used the entrywise maximum of the residual covariance.
  For a rank-one residual `lambda v v^T` with a spread unit vector (for example `±1/sqrt(d)`
  Hadamard entries), the largest entry is only `lambda/d`, so a legitimate weak component
  with `lambda/total > tol` could be rejected as `Degenerate` (the evaluator's 64D probe
  had `lambda2 = 5e-11`, entrywise max `~7.8e-13`, `tol = 1e-12`; the regression test
  `PC-C6` uses a related 64D rank-two dataset with `lambda2 = 3.9e-12`).
- `ml/pca.blood` now checks the **Frobenius norm** of the residual covariance:
  `sqrt(sum residual_ij^2) <= total_variance * tol` raises `Degenerate`. The same `tol`
  remains shared between the power-iteration step criterion and the numerical-rank
  threshold, and that coupling is now stated explicitly in the module header, the
  `PcaError.Degenerate` doc comment, the fit doc comment, and Report 8.
- Added comprehensive Blood test `PC-C6` (`weak high-dimensional component survives
  Frobenius rank check`) on a 64D four-row rank-two dataset with eigenvalues `1` and
  `3.9e-12`; it must return two orthonormal components (the old entrywise check would fail).
- Ported the exact constant-column handling, Frobenius residual check, zero-total check,
  and eigenvalue cutoff to `benchmarks/c/pca.c`, `benchmarks/rust/pca.rs`,
  `benchmarks/python/pca.py`, `benchmarks/python/pca_numpy.py`,
  `benchmarks/c/scaling.c`, and `benchmarks/python/scaling.py`. C `pca.c` and Rust
  `pca.rs` gained an `--edge-check` mode covering constant, rank-deficient,
  weak-but-accepted, and below-tolerance datasets; C `scaling.c` gained an `--edge-check`
  mode for its generic fixed-`d` path (constant, weak-accepted, and weak-cutoff cases).
  `scripts/test_pca_edges.py` checks Python/NumPy/scaling edge cases in-process plus the
  C modes and the Rust check when built; Blood's 64D case runs in the registered test
  suite.

## Timing design and report consistency (NEW-02, NEW-03)

- `scripts/compare.py` now runs **all implementations for a benchmark in one invocation**,
  including core languages plus peak-track and optional Rust rows (e.g., k-NN JSON has
  Blood, C exact, NumPy exact, Python, C peak, NumPy peak; k-means/PCA/MLP include Rust
  rows). Separate `*_peak`/`*_rust` compare configurations were removed so a benchmark's
  absolute medians are traceable to one JSON file and its recorded timeline.
- After untimed warm-ups, implementation order is shuffled independently for every timed
  repetition (deterministic seed recorded in `timing_design.order_seed`, all orders and
  per-repetition start/finish UTC timestamps stored in `timing_design.orders` and
  `timeline`). Each row's samples remain in repetition order for paired analysis.
- Marginal mean intervals use exact two-sided Student-t critical values (table for df 1-30
  plus Cornish-Fisher tail; df = runs - 1), replacing the normal 1.96 approximation.
- Each row reports paired median ratio and median difference vs the fastest median with
  deterministic percentile-bootstrap 95% CIs over repetitions, plus a first-half vs
  second-half median drift diagnostic (warning above 20%). The CLI prints the paired table
  and design diagnostics; JSON stores an `"orders"`/`"timeline"`, `"ci_method"`, and
  `"drift_diagnostic"` block.
- Optional Rust rows are skipped with an explicit warning/JSON entry if the binary is
  absent; CI Linux/macOS provide rustc and exercise Rust parity.
- `scripts/prepare_chart_data.py` filters to core rows (`core: true`) using the JSON `lang`
  field; `scripts/plot_style.py` does the same for timing bars. Peak/Rust figures read the
  merged core+extra JSONs and select rows by track/language.
- `scripts/check_reports.py` spot-checks all nine report timing tables, the large-input
  tables, the peak/Rust comparison tables, and the README summary table against
  `results/tmp/compare_*.json` (formatted medians, dispersion, t-CI, per-table slowdown;
  exact values for 20-run JSONs and schema/row checks for CI smoke JSONs).
  `scripts/test_harness.py` covers t critical values, interleaved orders,
  paired bootstrap, drift diagnostics, and optional-implementation skipping.

## Real data and provenance (NEW-05, NEW-06)

- `datasets/README.md` records both committed SHA-256 values for their canonical LF blob
  bytes (`wdbc.csv` `9dc3ead3...64866896`, `ionosphere.csv` `a0fc5e23...14f8c6e0`) as well
  as the raw download hashes. `scripts/real_data_study.py` normalizes CRLF checkouts to LF
  (rejecting mixed line endings) before hashing, so Windows and Linux checkouts verify the
  same committed content.
- `scripts/real_data_study.py` verifies both committed dataset SHA-256 values on every
  run. The standardization rule is consistently a standard-deviation floor of `1e-12` in
  Blood (`benchmarks/blood/real_data/main.blood`) and the NumPy reference (previously a
  fallback divisor of `1.0` was described inaccurately). Constant columns remain zero
  after standardization; the deterministic smoke results are unchanged.
- `bench.real_data.main` accepts an optional fifth `seed` argument: with a seed each class
  is shuffled with `std.rand.seeded(seed)` (SplitMix64; true class seeded with
  `seed + 1000003`) and the last floor-quarter goes to holdout, giving a seeded stratified
  75/25 split. Without a seed the original every-fourth-sample systematic split remains as
  a reproducibility smoke test.
- The study reports 10 seeded stratified splits (seeds 1..10) with mean ± sample standard
  deviation and percentile-bootstrap 95% CIs of the mean for accuracy and log loss,
  verifying Blood PCA ratios against the NumPy eigenvalue reference on every split. The
  report explicitly frames the work as a two-principal-component pipeline pilot because
  the current classifiers take two features (`GEN-09`); the deterministic split table is
  retained as a smoke reference only.

## Harness, CI, and documentation polish (NEW-04, NEW-07..NEW-10)

- `scripts/prepare_chart_data.py` now uses `values_agree` combined absolute/relative
  tolerance for per-epoch history parity, final history values, and k-means inertia history
  (not only sweeps); `scripts/test_harness.py` checks large-magnitude inertia round-off and
  non-finite rejection.
- Corrected the scaling report per-point arithmetic: the old `0.39 ns` used the wrong
  divisor; the formula is `fit_ms / (200 × n_train)` and the refreshed scaling report now
  gives `1.82` and `1.83 ns` per training point per query from the rerun table.
- `docs/notes/2026-12-28-blood-setup-windows.md` replaces the personal absolute path with
  `%LOCALAPPDATA%\Programs\Blood`; `scripts/check_docs.py` now guards personal paths,
  checks registered test names against `blood test ml tests/integration --list` when
  `blood` is available, and adds obsolete-claim guards.
- CI pins the Windows installer URL to the `v0.0.26` tag instead of mutable `HEAD`, runs
  `test_pca_edges.py`, large-input parity (`naive_bayes_large`, `pca_large`),
  `system_metrics.py`, and `plot_supplement.py` on Linux/macOS, and the report freshness
  checker runs after all nine core and both large-input comparisons. `check_reports.py`
  canonicalizes the dynamic Rust version label and tolerates the optional Rust row when
  the binary is skipped; `test_pca_edges.py` treats the Rust edge check as optional if the
  binary was not built. The Windows job remains experimental but builds the
  scaling/real-data/peak/optional-Rust binaries.
- Stale README claims were narrowed: parity statement is scoped per report/row
  (`2.7e-15` is not claimed as a universal maximum; the large-input PCA covariance spread
  `4.88e-15` and peak k-means inertia absolute spread `5.82e-11` / relative `4.6e-16` are
  documented where relevant), the CI sentence now distinguishes Linux/macOS full figure
  pipelines from Windows checks/builds, the naive-Bayes "no real dataset" limitation now
  points to the real-data pilot, and the k-means "assigned each sample" typo is fixed.
- `docs/BACKLOG.md` statuses were refreshed (`GEN-01`, `GEN-03`, `PCA-03`, `PCA-04`
  wording, `GEN-08` CI coverage, `GEN-09` two-PC pilot note); remaining scoped caveats
  (linear-hash logistic/test data, C/Python decision-tree overflow scope, validation-cost
  ablation, Zenodo/DataCite archival DOI) remain documented rather than silently claimed.

## Final timing session and verification

- The final 20-repetition / 2-warm-up randomized/interleaved session ran all nine fixed
  benchmarks plus `naive_bayes_large` and `pca_large` with order seed `20261230` (11 JSONs
  with recorded orders/timeline, Student-t CIs, paired bootstrap intervals, and drift
  diagnostics). All parity gates passed; Rust rows were present.
- Maximum absolute first/second-half drift stayed below the 20% warning threshold for ten
  benchmarks; `logistic_regression` triggered the warning at `21.3%` (NumPy row), which is
  stated explicitly in the report table design paragraph, figure caption, and discussion
  rather than suppressed. `naive_bayes_large` took about 6 minutes (368 s) of the session;
  the whole 11-invocation session took about 15 minutes.
- Reports 1–9, peak/Rust tables, large-input tables, README timings, scaling and system
  reports, 55 figures, and supplementary plots were regenerated from the new JSONs.
  `scripts/check_reports.py` now checks all report/large/peak/Rust/README tables against
  those JSONs; `scripts/check_docs.py` passes with 144 registry names matched.
- Final verification: all 144 tests pass natively and on the VM engine (cache bypassed),
  `blood check` and `blood lint` (0 findings) pass, `scripts/test_harness.py` and
  `scripts/test_pca_edges.py` pass, all benchmark builds pass, and the real-data,
  scaling, system-metrics, chart, and figure pipelines pass.
