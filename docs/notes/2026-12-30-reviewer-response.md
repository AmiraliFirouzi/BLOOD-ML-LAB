# Reviewer-Response Additions: Timing Protocol, Peak/Rust Baselines, Systems, Scaling, and Real Data

**Date:** 2026-12-30

> Historical note: the timing protocol, report tables, real-data split study, PCA
> baseline edge-parity caveats, and CI details recorded here were superseded later on
> 2026-12-30 by the Revision 2 remediation
> ([`2026-12-30-revision2-fixes.md`](2026-12-30-revision2-fixes.md)); current numbers and
> methodology live in that note and the reports.

This note records the engineering work done in response to the paper review comments,
including Blood-specific findings and reproduction details that are easy to forget.

## Timing protocol and short-fit precision track

- `scripts/compare.py` now defaults to 20 timed runs and 2 untimed warm-up runs per
  implementation (`--runs 20 --warmups 2`), prints min/Q1/median/Q3/IQR/mean/sample
  standard deviation/approximate 95% CI of the mean, stores all of them in the JSON
  alongside raw `samples_ms`, and records a UTC timestamp/platform/Python version.
  `scripts/test_harness.py` covers the dispersion helpers.
- One unified session ran all nine fixed benchmarks, three peak-track benchmarks, three
  Rust benchmarks, and two large-input precision benchmarks back to back on the same
  machine. CI keeps `--runs 3` for fast parity smoke checks; report tables come from the
  20-run session.
- Naive Bayes and PCA gained a `--large` mode in Blood, C, pure Python, and NumPy:
  naive Bayes uses 10M train / 250k holdout; PCA uses 5M x 4. The report large-input
  tables use Blood, C, and NumPy (pure Python is omitted because its standard-size fit is
  already above 50 ms and its generator dominates wall time).
- Gotcha: `scripts/compare.py` labels Rust with the installed `rustc --version`; Rust
  labels are therefore version-accurate if the toolchain changes.

## Peak/idiomatic track

- Added `benchmarks/c/k_nearest_neighbors_peak.c` (bounded max-heap, same tie rules),
  `benchmarks/python/k_nearest_neighbors_peak.py` (vectorized distance matrix +
  `argpartition`, exact lexicographic fallback only for boundary ties),
  `benchmarks/python/k_means_peak.py` (vectorized `np.cumsum`/`searchsorted` k-means++ and
  `np.sum` inertia, fast matrix distances), and
  `benchmarks/python/decision_tree_peak.py` (array-vectorized Gini candidate scoring per
  feature, exact rational comparison only between the two feature winners).
- All peak variants reproduce the exact-parity outputs on the benchmark data within the
  harness tolerance; CART tree fields and k-NN predictions are identical. Blood remains on
  its library implementation (k-NN still sorts all neighbours per query), which is
  documented as an algorithmic finding rather than changed in `ml/`.

## Safe Rust baselines

- Rust 1.101.0 was installed outside the repository with rustup
  (`--no-modify-path --profile minimal` under `%LOCALAPPDATA%\Programs\rust`).
  `scripts/env.ps1` and `scripts/env.sh` add the standard rustup bin directory when
  present; build scripts compile `benchmarks/rust/{k_means,pca,mlp}.rs` if `rustc` is found
  and otherwise print a clear skip message.
- The Rust files are safe Rust with default bounds checks and `-C opt-level=3`; no
  `unsafe` blocks. They pass the same parity fields as the Blood/C baselines.
- Pairing observed: safe Rust matches C on k-means (`6.65` vs `7.26 ms`) and MLP
  (`29.17` vs `30.83 ms`), but trails C on PCA (`2.81` vs `1.66 ms`, `1.69x`) while still
  beating Blood (`3.78 ms`). Default bounds checking therefore does not by itself
  reproduce Blood's `1.5x–2.0x` gaps on k-means/MLP/PCA, though small-`d` generic loops
  still cost something in Rust too.

## Code generation and systems findings

- `blood build --emit ir -o <dir>` writes a directory of IR shards (33 shards for the
  benchmark), not a single file. The manifest's `cflags` record Blood's backend flags:
  `-O3 -march=x86-64-v3 -ffp-contract=off ...`. Compiling the relevant shard with those
  flags and `clang -O3 -S -x ir` gives assembly comparable to the shipped binary; symbols
  in the shipped executable appear stripped even with `--symbols` in the tested build, so
  IR-shard assembly was the practical inspection route.
- Blood's `row_squared_distance` checks `std.f64.is_finite(d)` on every call, i.e. on every
  point-centroid distance in every Lloyd iteration; `mlp_gradient` checks finiteness of
  inputs/preactivations/logits and re-validates the model every epoch; `fit_pca` adds a
  full finiteness scan and a column-wise constant-column scan before mean/covariance. The
  C/Rust baselines do not implement those API validation contracts, so part of the
  Blood/C ratio is a validation-cost difference, not a pure compiler gap. This is now
  stated explicitly in the system-analysis report and backlog (`GEN-10`).
- Assembly inspection shows Blood's `fit_kmeans` has 25 `__blood_trap_bounds` and 4
  `__blood_trap_integer_overflow` call sites, and `-ffp-contract=off` leaves zero `vfmadd`
  instructions despite the AVX2-capable target. Safe Rust retains a handful of cold
  panic-bounds-check sites yet matches C timings.
- `scripts/system_metrics.py` measures compile time (fresh compiler invocations after one
  warm-up), executable bytes, and whole-process peak RSS. On Windows it polls
  `GetProcessMemoryInfo` on the live process; on POSIX it uses a fresh Python wrapper with
  `resource.getrusage(RUSAGE_CHILDREN)`. Measurement must be run after building binaries.

## Scaling and real datasets

- `benchmarks/blood/scaling/main.blood`, `benchmarks/c/scaling.c`, and
  `benchmarks/python/scaling.py` implement n/d sweeps for k-NN (200 fixed queries), k-means,
  and PCA with parity checks in `scripts/scaling_study.py`. Blood k-NN's full-sort behavior
  makes it roughly two orders of magnitude slower than the C heap at the largest size and
  grows superlinearly; PCA's d-sweep shows NumPy's BLAS advantage at d=256 while Blood
  slightly beats plain C at that size.
- `benchmarks/blood/real_data/main.blood` (package `bench.real_data`, caps
  `[.Stdio, .Env, .Fs]`) reads committed CSVs with `std.sys.Fs.read_text`, splits each class
  every fourth row to holdout, standardizes, runs `ml.fit_pca`, whitens two components,
  and trains logistic regression, Gaussian NB, k-NN, CART, and MLP. The `test` identifier
  is a keyword in Blood, so holdout variables are named `holdout`; `std.num.parse_u64`
  adds `std.Overflow` to the `fails` row.
- Datasets `datasets/wdbc.csv` and `datasets/ionosphere.csv` are CC BY 4.0 with citations,
  raw and cleaned SHA-256 checksums, and transformation notes in `datasets/README.md`.
  The NumPy PCA eigenvalue reference matches Blood's ratios to ~`3e-16`; the two-component
  projection explains the lower linear-model accuracy on Ionosphere (40% variance retained)
  and is reported honestly.
- The scaling study uses a single timed fit per size (shape/order-of-magnitude study),
  while the fixed-size benchmarks carry the 20-run dispersion statistics. Figures for all
  supplementary studies are produced by `scripts/plot_supplement.py` from `results/tmp/`
  JSON files.
