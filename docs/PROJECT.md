# Project Charter and Methodology

Version 0.17, 2027-01-01

This document defines what BLOOD ML LAB builds, how it is built, and when a piece of work counts as done. Any new decision must be recorded here so the code and the documentation never drift apart.

## 1. Purpose and scope

- Implement machine-learning algorithms from scratch in Blood, from the simplest to the most complex.
- Run each algorithm against several other languages on the same problem to see where Blood excels and where it is painful.
- Publish the findings: both the good results and the failures, API changes, and pitfalls.

What this project is not:

- A production library or a replacement for NumPy or PyTorch.
- A claim about general accuracy or speed based on a single micro-benchmark.
- Algorithm code that depends on FFI, external libraries, or OS capabilities. Everything in `ml/` uses only `std`.

## 2. Registered decisions

| Topic | Decision |
| --- | --- |
| Blood version | `0.0.30`, pinned in `workspace.blood` with `toolchain: "0.0.30"` |
| Public language | English (code, comments, documentation, reports) |
| Algorithm library | One Blood package named `ml` in `ml/` |
| Blood benchmark | One package per benchmark in `benchmarks/blood/<name>/`, named `bench.<name>` |
| Integration tests | Separate package in `tests/integration/` depending on `ml` |
| Comparison languages (first stage) | Blood, C (clang), Python, Python + NumPy; a safe Rust baseline covers k-means, PCA, and MLP, and an idiomatic/peak track covers k-NN, k-means, and CART where exact-parity constraints distorted baseline speed |
| Datasets | Deterministic and reproducible synthetic generators for the nine fixed-size benchmarks; two committed public real tabular datasets (CC BY 4.0, provenance in `datasets/README.md`) for the pipeline study |
| Timing protocol | Per benchmark, all core/peak/Rust implementations run in one invocation with 20 timed repetitions and 2 untimed warm-ups; implementation order is randomized/interleaved per repetition (seed and orders recorded), with a first-half/second-half drift diagnostic, Student-t 95% CIs, paired bootstrap ratio/difference CIs vs the fastest median, and raw samples; short native fits (naive Bayes, PCA) have a supplementary large-input timing track |
| Toolchains | Outside the repository: Blood in `%LOCALAPPDATA%\Programs\Blood` (Windows) or `~/.local/blood` (Linux/macOS); LLVM in `%LOCALAPPDATA%\blood-lab\llvm` or `BLOOD_LLVM_BIN` |
| Plots | Data, fit, and contour figures by Python matplotlib scripts (`plot_<name>.py`, plus `plot_linux.py` for the Linux supplement, versions pinned in `requirements.txt`); cross-language histories, parity, sweeps, runtime distributions, and the cross-algorithm summary by the Blood `charts` package with hemocharts; output in `docs/results/figures/blood/` |
| Charts dependency | `hemocharts` 0.1.0 (MIT) and `hemocharts.svg` pinned by commit `82cee462831bbc43eb2f7b8a2c2420613a3d2427` in `package.lock`; fetched with `blood pkg fetch` |
| Untimed data modes | Every benchmark implementation supports `--history` (linear regression, logistic regression, and MLP: `epoch,loss` for epochs 0..E; k-means: `iteration,inertia` for iterations 1..T) or `--sweep` (k-NN: `k,accuracy,predicted_true` for odd k = 1..29; decision tree: `depth,train_accuracy,test_accuracy,nodes,leaves` for max_depth = 1..10; naive Bayes: `floor,train_accuracy,test_accuracy,test_log_loss,predicted_true` for ten variance floors; PCA: `components,cumulative_explained_variance` for components 1..4); default timed output is unchanged |
| License | MIT (see `LICENSE`) |
| Repository | Public: <https://github.com/AmiraliFirouzi/BLOOD-ML-LAB> |

## 3. Repository layout

```text
workspace.blood          Blood workspace; members: ml, benchmarks/blood/*, charts, tests/integration
package.lock             pinned Blood dependency lock (hemocharts and hemocharts.svg)
requirements.txt         pinned versions of numpy and matplotlib (Python plot scripts and baselines)
LICENSE                  MIT license
CONTRIBUTING.md          how to contribute or reproduce a result
CODE_OF_CONDUCT.md       community expectations
SECURITY.md              how to report a security problem
CHANGELOG.md             version history
CITATION.cff             citation metadata
assets/banner-blood.jpg        repository banner
ml/
  package.blood          library package `ml` (empty caps)
  <algorithm>.blood      algorithm implementation
  <algorithm>_tests.blood unit and comprehensive tests for that algorithm
tests/integration/
  package.blood          package `tests.integration` depending on `ml`
  <name>_pipeline_tests.blood  end-to-end pipeline test (data, train/test split, fit, evaluate)
benchmarks/
  blood/<name>/          package `bench.<name>`, depends on `ml` via .Path
    package.blood
    main.blood           prints one key=value line containing fit_ns; optional untimed --history/--sweep
  blood/scaling/         package `bench.scaling`: k-NN/k-means/PCA n and d scaling study
  blood/real_data/       package `bench.real_data`: CSV -> split -> standardize -> PCA -> classifiers
  python/                pure-Python and NumPy baselines (same untimed modes), plus *_peak.py idiomatic baselines and scaling.py
  c/                     portable C11 baselines, k_nearest_neighbors_peak.c (bounded-heap k-NN), and scaling.c
  rust/                  safe Rust baselines for k_means, pca, and mlp
charts/
  package.blood          package `charts`: hemocharts + hemocharts.svg dependencies, caps [.Fs]
  main.blood             renders the hemocharts PNGs from results/tmp/chart_data/
datasets/
  README.md              provenance, license, and checksums for the two real tabular datasets
  wdbc.csv, ionosphere.csv  committed CC BY 4.0 CSV files (description, features, label)
scripts/
  env.ps1                loads Blood + LLVM + vcvars64 (and optional Rust) environment in PowerShell (Windows)
  env.sh                 loads PATH in Linux/macOS shells (including optional Rust)
  blood-run.ps1          runs blood inside that environment (no param block, arguments pass verbatim)
  blood.cmd              Windows wrapper for blood-run.ps1
  build-benchmarks.ps1   builds Blood + C + peak + scaling + real-data (+ Rust if available) binaries into results/tmp/ (Windows)
  build-benchmarks.sh    same on Linux and macOS
  compare.py             runs all implementations for a benchmark in one randomized/interleaved invocation with warm-ups, checks parity, reports dispersion/t-CI/paired bootstrap/drift, saves JSON
  test_harness.py        self-test for non-finite token rejection, parity tolerance, t-CI, interleaved orders, paired bootstrap, and drift diagnostics
  test_pca_edges.py      cross-language PCA edge checks (constant columns, rank deficiency, weak components; C/Rust --edge-check)
  check_docs.py          documentation hygiene: links, macros, test/version counts, blood --list names, personal paths, obsolete-claim guards
  check_reports.py       spot-checks report, large-input, peak/Rust, and README timing tables against results/tmp/compare_*.json
  prepare_chart_data.py  collects histories and sweeps, validates combined-tolerance parity, writes results/tmp/chart_data/ and chart_checks.json
  system_metrics.py      warm/incremental and cold-cache Blood compile times, binary size, and whole-process peak RSS measurements
  scaling_study.py       runs the scaling binaries/NumPy script (5 repeats per scenario/language by default), validates parity per size/repeat, writes median+raw samples to results/tmp/scaling.json
  ablation_kmeans.py     C k-means with/without the per-distance isfinite check vs Blood; writes results/tmp/ablation_kmeans.json
  isa_flags_study.py     aligned x86-64-v3 C/Rust controls for k-means/PCA/MLP and scaling PCA d=256; writes results/tmp/isa_flags.json
  real_data_study.py     verifies dataset checksums, runs systematic smoke + repeated seeded stratified splits of the Blood real-data pipeline, verifies PCA ratios against NumPy eigenvalues, writes real_data.json
  plot_supplement.py     builds peak-track, Rust, system-metrics, scaling, and real-data figures
  plot_linux.py          builds the Linux supplementary summary figure from downloaded workflow artifacts
  plot_style.py          shared Blood dark palette, title/axes styling, and timing bars for matplotlib
  plot_<name>.py         builds the matplotlib report figures from the same data and algorithm
docs/
  README.md              documentation index (guides, reports, notes, reading order)
  PROJECT.md             this document
  ROADMAP.md             algorithm ladder and comparison plan
  SETUP.md               setup on a fresh machine and full reproduction pipeline
  TESTS.md               registered inventory of every test: ID, level, guarantee, status
  BACKLOG.md             living register of deferred work, known limitations, and follow-up experiments
  notes/                 dated notes on installation, API changes, pitfalls, and remediation
  results/<name>.md      result report for each algorithm
  results/figures/blood/     report figures (PNG, Blood dark theme)
assets/                  repository banner
.github/workflows/ci.yml CI on Linux and Windows (macOS in ci-macos.yml); linux-benchmarks.yml manual full 20-run Linux session
datasets/                only if a dataset cannot reasonably be generated in code
results/tmp/             build and run outputs, chart inputs (gitignored)
```

Layout rules:

- A Blood package name matches its folder (`ml`, and `bench.linear_regression` in `benchmarks/blood/linear_regression`).
- Tests for an algorithm stay in `*_tests.blood` next to it; integration tests live in `tests/integration/`.
- No binaries, build outputs, local toolchains, or `results/tmp` files are committed.
- Toolchains (LLVM, compiler, reference checkouts) stay outside the repository so the root remains clean.
- Root files are limited to: `README.md`, `LICENSE`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CHANGELOG.md`, `CITATION.cff`, `AGENTS.md`, `requirements.txt`, `workspace.blood`, `package.lock`, `.gitignore`, `.gitattributes`, `.editorconfig`.
- `charts/` holds the Blood chart renderer; hemocharts is consumed as a pinned dependency in `package.lock`, never copied into the repository.

## 4. Blood coding rules

- Algorithms live in `namespace ml`, with no `needs` capabilities and no FFI.
- Every public item is explicitly marked `pub` or `priv` and has a `///` doc comment describing what it does, its failure modes, and any contract.
- Failures are modelled with `fails { ... }` and a local error enum; invalid input never produces a meaningless value. The failure enum has the same name used in `fails` so `fail .Variant` stays readable.
- Naming: operations use verbs (`fit_...`, `predict`, `mse`), types use domain names (`LinearRegression`, `Point`), errors end in `Error`.
- Numerical work uses `f64` unless there is an explicit reason for `f32`.
- In tests, every `catch` arm names every error variant explicitly; `_ => ...` triggers the `silent_catch` lint warning. To turn a failure into a `bool`, use the `try { ...? ... } catch { ... }` pattern.
- `mut` and `move` arguments are written explicitly at call sites; ownership is never worked around.
- Blood keywords (`test`, `region`, ...) are not used as variable names.
- Code in `ml/` must be OS-independent: no FFI, no `std.sys`, no absolute paths.

## 5. Test policy and registration

There are three test levels, kept in `ml/` or `tests/integration/`:

1. **Unit (`@tag("unit")`)**: checks one function or small behaviour against an analytic or hand-computed answer. Fast and deterministic.
2. **Comprehensive (`@tag("comprehensive")`)**: covers fuller scenarios of an algorithm: numerical convergence with explicit tolerances, edge cases (empty input, bad options, degenerate data, overflow), and combined behaviours.
3. **Integration (`@tag("integration")`)**: covers the whole pipeline from data to training and evaluation in `tests/integration/`, on noisy data with a train/test split and held-out error checks.

Registration and maintenance rules:

- Every test must be registered in `docs/TESTS.md` with an ID (for example `LR-U1` for linear regression, unit), its exact name as printed by `blood test ml tests/integration --list`, its level, file, what it guarantees, and its status.
- Adding a test without registering it in `docs/TESTS.md` is not allowed; removing or renaming a test must update the registry too.
- Tests must be deterministic, offline, independent of the real clock, and free of unseeded randomness.
- Verification commands: `blood test ml tests/integration` (native), `blood test ml tests/integration --engine vm` (VM engine), `blood test ml tests/integration --tag integration` (integration only), and `blood test ml tests/integration --list` (names). Because the workspace `charts` member depends on hemocharts, whose source carries 10 inline tests under the `hemocharts.*` prefix, the project targets are named explicitly; bare `blood test` also runs those dependency tests and is not the project count.
- A "comprehensive" claim without edge-case coverage documented in `docs/TESTS.md` is not accepted.

## 6. Definition of done for an algorithm

An algorithm is done when all of the following exist:

1. `ml/<name>.blood` with a short mathematical description at the top of the file and `///` docs on public items.
2. Unit and comprehensive tests in `ml/<name>_tests.blood` and an integration test in `tests/integration/`, all tagged appropriately and registered in `docs/TESTS.md`.
3. `blood check`, `blood test ml tests/integration` (native and VM), and `blood lint` are clean.
4. A Blood benchmark in `benchmarks/blood/<name>/` that times only the computation and prints one `key=value` line containing `fit_ns`. Iterative algorithms also support an untimed `--history` mode, and parameter-sweep algorithms an untimed `--sweep` mode, in every implementation.
5. Baseline implementations in `benchmarks/python/` and `benchmarks/c/` (and later other languages) with the same dataset, hyperparameters, and update rule, including the same untimed modes.
6. A run of `scripts/build-benchmarks.*`, `python scripts/compare.py <name> --runs 20 --warmups 2` (all core/peak/Rust implementations in one randomized/interleaved invocation), `python scripts/plot_<name>.py`, `python scripts/check_reports.py`, and, with comparison JSONs for all benchmarks present, `python scripts/prepare_chart_data.py` and `blood run charts.main`; the table and figures are recorded in `docs/results/<name>.md` with date, machine, and tool versions.
7. Any surprising language behaviour or API break is recorded in a dated `docs/notes/` file.

## 7. Benchmark methodology

- **Time only the target region.** Dataset construction, program start-up, output, and final metric computation stay outside the clock. Blood uses `std.perf.now_ns()`, Python uses `time.perf_counter_ns()`, C uses `timespec_get`.
- **Equal data and algorithm.** All languages use the exact same dataset (same formula and evaluation order), learning rate, and epoch count. Any difference in summation order (for example NumPy vector reductions) is noted in the report.
- **Release builds.** `blood build ... --release` for Blood, `clang -O3` for C, single-threaded, no parallelization.
- **Number of runs, order, and dispersion.** 20 timed repetitions per implementation after 2 untimed warm-up runs, with all core/peak/Rust implementations for a benchmark executed in one `compare.py` invocation. C and Rust `fit_*` functions are non-inlined and receive run-time shape parameters hidden from constant propagation (`volatile`/`black_box`) so dimensions match Blood's run-time API; compiler/tool labels are read dynamically from `clang --version`, `rustc --version`, and the running Python. ISA-aligned (`x86-64-v3`) controls and the k-means finite-check ablation are reported in [system-analysis.md](results/system-analysis.md). Implementation order is shuffled independently for every repetition (deterministic seed recorded), the order/timeline is written to JSON, and a first-half vs second-half median drift diagnostic is reported with a 20% warning threshold. Marginal means use an exact Student-t 95% CI (df = runs - 1); each row also reports paired median ratios/differences vs the fastest median with deterministic percentile-bootstrap 95% CIs over repetitions. Report minimum, Q1, median, Q3, IQR, mean, sample standard deviation, t-CI, and paired intervals alongside every raw sample. Different invocations (for example the large-input precision runs) carry their own JSON provenance and are never juxtaposed as if they were one session. CI smoke runs use 3 repetitions for parity only and do not replace report tables.
- **Short-fit precision track.** For benchmarks whose native fits are only a few milliseconds (naive Bayes and PCA), also time a larger deterministic input (`--large`: naive Bayes 10M train / 250k holdout; PCA 5M x 4) in 20 repetitions with 2 warm-ups and the same randomized/interleaved harness so native fits reach roughly 50-200 ms. Pure Python is omitted from the large track because its standard-size fit is already above 50 ms and generator/scaling costs dominate.
- **Two baseline tracks.** The *exact-parity* track reproduces the scalar implementations' tie rules, summation order, and outputs within `1e-12`. The *idiomatic/peak* track removes artificial constraints from baselines where they distorted the comparison (C k-NN bounded max-heap instead of `qsort` of every point; NumPy k-NN `argpartition` with exact tie fallback; vectorized NumPy k-means++/inertia; vectorized NumPy CART candidate scoring), while verifying that accuracy/predictions/tree outputs still agree within the parity tolerance. Blood stays on its library implementation unless stated; core, peak, and Rust rows share one invocation per benchmark so absolute medians are directly traceable and never mixed across separate runs.
- **Modern memory-safe peer.** Safe Rust baselines (`rustc -C opt-level=3`, default bounds checks, no `unsafe`) cover the original three workloads chosen for the largest initial Blood/C ratios (k-means, PCA, MLP) with the same data, update rules, and parity gate, to separate memory-safety/bounds-check cost from Blood's optimizer/codegen maturity.
- **Root-cause evidence.** `scripts/system_metrics.py` reports compile time, binary size, and whole-process peak RSS; `docs/results/system-analysis.md` records LLVM IR/assembly evidence (compiler flags, trap/bounds-check sites, finite-validation checks, extra passes, vectorization, FMA contraction) instead of attributing gaps by speculation.
- **Scaling and real data.** `benchmarks/blood/scaling`, `benchmarks/c/scaling.c`, and `benchmarks/python/scaling.py` measure k-NN, k-means, and PCA across `n` and `d` spanning cache/working-set levels with parity checks (five repeated timed fits per size/language, median `fit_ns` stored with raw samples, reported as a shape/order-of-magnitude study); `benchmarks/blood/real_data` runs the two-PC real-data pipeline on two committed CC BY 4.0 tabular datasets with SHA-256 checksum verification and PCA verified against an independent NumPy reference. The deterministic systematic split is retained as a smoke test; the main real-data evidence uses repeated seeded stratified 75/25 splits (default 10 seeds) with mean ± SD and percentile-bootstrap 95% CIs; the study is explicitly framed as a two-feature pipeline pilot.
- **Numerical parity.** Output parameters (`w`, `b`, `mse`, ...) are compared across languages with a tolerance of `1e-12`. If parity fails, the timing number is meaningless.
- **Cross-language histories.** For iterative training, every implementation prints the loss at epochs 0..E (before each update and after the last) in an untimed `--history` run. `scripts/prepare_chart_data.py` checks parity at every epoch, not only the final value, and records the largest absolute and relative spreads.
- **Parameter sweeps.** Algorithms with a discrete hyperparameter (for example k in k-NN) provide an untimed `--sweep` run that prints `k,metric,...`; all implementations must agree at every point.
- **Every timed sample is kept.** `scripts/compare.py` writes each run's `samples_ms` to its JSON so the runtime-distribution figures are built from the raw samples, not only summary statistics.
- **Honest reporting.** Every result is published with reproduction commands, date, and machine; benchmark limitations (single machine, clean data, single thread, validation differences between Blood and baselines) are stated in the report.
- **Baseline languages.** C is always present as the native-speed ceiling, pure Python as the simple reference, and NumPy as the conventional data-science reference; safe Rust is added for selected workloads and the `peak` track shows optimized baselines. Comparing against pure Python alone is misleading.

## 8. Figures

- Every result report includes at least one figure: fit or prediction on the data, a loss or accuracy curve over training, and a timing chart when a comparison exists. For iterative algorithms it also includes a per-language cost-history chart and a per-epoch parity chart; for sweeps, a per-language sweep chart; and every report includes a run-to-run timing distribution chart. A cross-algorithm summary chart lives in the README.
- Algorithm and data figures are generated by `scripts/plot_<name>.py` with matplotlib from the same data and algorithm. Cross-language and summary figures are rendered in Blood by the `charts` package with hemocharts from `results/tmp/chart_data/` written by `scripts/prepare_chart_data.py`. Supplementary peak, Rust, system, scaling, and real-data figures are generated by `scripts/plot_supplement.py`. All write PNGs to `docs/results/figures/blood/` as `<name>_<subject>.png`.
- Each figure appears in the report with a short caption explaining what it shows and which script rendered it.
- Figure labels stay in English.
- Figures share the Blood visual identity: near-black `#090909` canvas, charcoal grid `#23211e`, off-white text `#e8e6e1`, blood-red accent `#ff4057`, and the language palette Blood `#ff4057`, C `#e3e1dd`, NumPy `#ffe6a3`, Python `#ff8fb1`. The matplotlib scripts share `scripts/plot_style.py`; the Blood `charts` package configures the same palette on `hemocharts.Theme.blood()`.
- Python dependencies are pinned to exact versions in `requirements.txt` (`numpy`, `matplotlib`). The Blood chart dependency `hemocharts` 0.1.0 (MIT) is pinned by commit in `package.lock`; it is fetched with `blood pkg fetch` before the first Blood command after checkout.
- Hemocharts limitations are respected in the layout: it has no chart title or subplot grid, its logarithmic tick labels are unreliable far below `1e-8` (so the linear-regression history plots `log10(MSE)` on a linear axis), and contour maps stay in matplotlib.

## 9. Documentation standards

- The public documentation is in English. Code, comments, commands, and outputs are English.
- `docs/README.md` is the documentation index: it groups project guides, algorithm reports, engineering notes, and reading order. README.md gives the short project overview and points to that index. Run `python scripts/check_docs.py` after documentation changes; CI runs it on Linux and macOS.
- Every result report in `docs/results/` contains: problem, mathematics, code, tests, results table, figures, interpretation, limitations, and reproduction commands.
- Deferred work and known limitations from every step are summarized in `docs/BACKLOG.md` and kept current; fixes or follow-up experiments should update the relevant entries.
- Every important Blood version change or API break is recorded in `docs/notes/` with a date.
- Claims must match evidence. No unverifiable statement, invented statistic, or omitted limitation.
- References must be verified before they are cited: check the title, authors, venue, year, and section or page, and include a DOI or stable URL. Never cite from memory. Mathematical formulas must also be checked against the cited source or an independent numerical test (for example, a finite-difference gradient check).
- Commands in docs are copy-pasteable and match the scripts in the repository.

## 10. Cleanliness and portability

- The repository contains only code, tests, scripts, documentation, and required assets. Toolchains are installed outside the repository.
- No personal absolute paths appear in code or scripts; `env.ps1` and `env.sh` discover Blood and LLVM through `BLOOD_LLVM_BIN`, `LOCALAPPDATA`, `PATH`, or conventional locations.
- Algorithm code in `ml/` is OS-independent: only `std`, no `std.sys`, no FFI. C baselines are standard C11 (`timespec_get`) and compile on Windows, Linux, and macOS.
- Blood code itself is OS-independent, but the compiler is better supported on macOS (15+ on Apple Silicon) and Linux (x86-64-v3 or arm64); Windows is experimental in 0.x. CI therefore makes Linux blocking and runs Windows (experimental) with `continue-on-error`; macOS checks run in a separate weekly and manual workflow because GitHub's arm64 macOS hosted runners can be unavailable for long periods.
- CI runs `blood pkg fetch`, `blood check`, native and VM tests, `blood lint`, and benchmark builds: `.github/workflows/ci.yml` covers Linux on push and pull requests plus Windows (experimental, `continue-on-error`), and `.github/workflows/ci-macos.yml` covers macOS weekly and on demand. The Linux and macOS jobs also run `test_harness.py`, `check_docs.py`, `test_pca_edges.py`, every core/large `compare.py`, `check_reports.py`, the matplotlib plot scripts, `system_metrics.py`, `scaling_study.py`, `ablation_kmeans.py`, `real_data_study.py`, `plot_supplement.py`, `prepare_chart_data.py`, and `blood run charts.main`; Linux additionally runs `isa_flags_study.py`. `.github/workflows/linux-benchmarks.yml` is a manual workflow for a full 20-repetition Linux session (nine fixed + two large-input comparisons) that uploads JSON and environment artifacts.
- Commands are the same on every OS: `source scripts/env.sh` (Linux/macOS) or `. .\scripts\env.ps1` (Windows), then `blood pkg fetch`, `blood check`, `blood test ml tests/integration`, `blood test ml tests/integration --engine vm`, `blood lint`, `sh scripts/build-benchmarks.sh` or `powershell -File scripts\build-benchmarks.ps1`, `python scripts/compare.py ...`, `python scripts/plot_<name>.py`, `python scripts/prepare_chart_data.py`, `blood run charts.main`.

## 11. Blood version pinning and API changes

Blood is early pre-alpha and makes no backward-compatibility promise before 1.0. Our rules:

1. The version pinned in `workspace.blood` changes only in a dedicated commit with the explicit purpose of upgrading.
2. Before upgrading, read `blood guide upgrading` and the `UPGRADE.md` for that version; run `blood rewrite` when available and review the result.
3. After upgrading, re-run all tests (native and VM), `blood lint`, and every benchmark; update report tables and figures.
4. If an upgrade is not possible or breaks something, the pin is not reverted without recording the reason in `docs/notes/`.

## 12. Open questions

- Which additional comparison languages (Rust, Go, JavaScript/TypeScript) to add in later steps.
- Whether results reports should also have a short blog-style summary for wider audiences.

## 13. Decision log

| Date | Decision |
| --- | --- |
| 2026-12-28 | First version of this document after reviewing and installing Blood 0.0.25 and completing the linear-regression algorithm. |
| 2026-12-28 | Version 0.2: three test levels with registration in `docs/TESTS.md`, integration test with a train/test split, mandatory figures in reports, reproducible setup guide, toolchains moved outside the repository, and a three-OS CI workflow. |
| 2026-12-28 | Repository named BLOOD ML LAB; public content is English only; MIT license added; banner in `assets/banner-blood.jpg`; contributor and citation files added. |
| 2026-12-28 | Published as a public repository at <https://github.com/AmiraliFirouzi/BLOOD-ML-LAB> under the MIT license; README badges added. |
| 2026-12-28 | CI actions pinned to full commit SHAs; `SECURITY.md` and `.blood/` ignore added; macOS checks moved to a separate weekly/manual workflow after GitHub arm64 runner acquisition failures. |
| 2026-12-28 | Step 2 complete: descriptive statistics (`ml/stats.blood`) and regression metrics (`ml/metrics.blood`), 20 new tests, a four-language benchmark with parity over eight fields, and Report 2. Version 0.2.0. |
| 2026-12-28 | Step 3 complete: binary logistic regression (`ml/logistic_regression.blood`) with a finite-difference gradient check, 14 new tests, a four-language benchmark with parity over five fields, and Report 3. Version 0.3.0. |
| 2026-12-28 | Step 4 complete: k-nearest neighbours (`ml/k_nearest_neighbors.blood`) with deterministic tie rules, 13 new tests, a four-language benchmark, and Report 4. Version 0.4.0. |
| 2026-12-28 | Step 4 supplement: cross-language cost histories (`--history`), k-NN sweep (`--sweep`), per-epoch parity checks, raw timing samples, run-to-run distribution charts, and a cross-algorithm summary chart; `charts` Blood package renders hemocharts 0.1.0 figures (pinned in `package.lock`) alongside matplotlib; `linear_batch_gradient` added to `ml/linear_regression.blood`. Version 0.5.0, 58 tests. |
| 2026-12-28 | Step 5 complete: k-means clustering (`ml/k_means.blood`) with Lloyd iterations, seeded k-means++ via `std.rand.seeded`, deterministic ties and empty-cluster recovery, 12 new tests, a four-language benchmark with exact parity over 14 fields and 36 inertia history points, Report 5, and k-means integrated into the hemocharts history/summary pipeline. Version 0.6.0, 70 tests. |
| 2026-12-28 | Visual refresh: shared Blood dark theme across all matplotlib and hemocharts figures (`scripts/plot_style.py`, `Theme.blood()` palette), new blood-red/black repository banner (`assets/banner-blood.jpg`), and removal of the HOL badge, Blood scan workflow, and HOL branches from the repository. |
| 2026-12-29 | Dedicated Blood upgrade: installed Blood 0.0.26 (SHA-256 verified), moved the workspace pin to `0.0.26`, confirmed package lock unchanged, compiled and passed all 70 tests natively and on the VM, re-ran all five benchmarks/figures/reports on the new compiler, and updated CI/setup/docs. Version 0.7.0. |
| 2026-12-29 | Step 6 complete: binary CART classification tree (`ml/decision_tree.blood`) with exact rational Gini split comparison, checked arithmetic, deterministic feature/threshold tie rules, and midpoint rounding fallback; 14 new tests, a four-language benchmark with exact parity over 8 fields and all 10 depth-sweep rows, Report 6, and decision tree integrated into the hemocharts sweep/runtime/summary pipeline. Version 0.8.0, 84 tests, 32 figures. |
| 2026-12-29 | Independent audit across all six algorithms and reports: fixed correlation overflow at large finite scale (`ml/stats.blood` and test assertions), fixed GitHub math macro (`\mathrm{Gini}`), corrected stale counts/encoding glitches and k-means++ notation, and verified all tests, benchmarks, figures, and references. Version 0.8.1. |
| 2026-12-29 | Step 7 complete: Gaussian naive Bayes (`ml/naive_bayes.blood`) with diagonal class-conditional Gaussian variances, Kahan two-pass moment estimates, variance floor, stable log-space posterior and log loss; 14 new tests, four-language benchmark with parity over 16 fields and a 10-floor sweep, Report 7, and Naive Bayes integrated into the hemocharts sweep/runtime/summary pipeline. Version 0.9.0, 98 tests, 37 figures. |
| 2026-12-29 | Step 8 complete: PCA with power iteration (`ml/pca.blood`) on population covariance with Kahan two-pass moments, deterministic orthogonalized power iteration, Hotelling deflation, canonical eigenvector signs, and projection; 15 new tests, four-language benchmark with parity over 28 fields and a 4-component sweep, Report 8, and PCA integrated into the hemocharts sweep/runtime/summary pipeline. Added `docs/BACKLOG.md` and performed a documentation cleanup pass. Version 0.10.0, 113 tests, 42 figures. |
| 2026-12-29 | Step 9 complete: two-layer MLP (`ml/mlp.blood`) with 2 inputs, sigmoid hidden units, one sigmoid output, stable softplus cross-entropy, Kahan-compensated backpropagation gradients, deterministic hash initialization, and full-batch gradient descent; 15 new tests, four-language benchmark with parity over 22 fields plus 301-epoch history, Report 9, and MLP integrated into the hemocharts history/parity/runtime/summary pipeline. Version 0.11.0, 128 tests, 48 figures. |
| 2026-12-29 | Independent evaluation remediation: exact-constant/degenerate checks for statistics, metrics, naive Bayes, and PCA; centered closed-form OLS and `mse_checked`; PCA rank-deficiency threshold, double Gram-Schmidt, and 57-iteration documentation; seed reduction modulo `2^32` in hash helpers; `log1p` logistic softplus and cancellation-safe naive Bayes log loss across languages; logit/log-score prediction convention; hardened non-finite/all-run parity harness with self-test; model validation; 15 new tests (143 total) and corrected reports/backlog. Version 0.12.0, 48 figures. |
| 2026-12-29 | Documentation and structure cleanup: added `docs/README.md` documentation index, reorganized README key results into a compact setup+table+takeaways layout with grouped documentation and a short quick start, moved the full nine-benchmark reproduction pipeline to `docs/SETUP.md`, and simplified the repository layout section. Version 0.12.1. |
| 2026-12-29 | Documentation hygiene follow-up: removed stale raw-normal-equation and outdated benchmark-count claims from reports, updated PCA/naive Bayes limitation wording, added `scripts/check_docs.py` (relative links, macros, registry/counts, versions, obsolete claims) and wired it into Linux/macOS CI. Version 0.12.2. |
| 2026-12-30 | Reviewer-response additions (v0.13.0): 20-run/2-warm-up protocol with Q1/Q3/IQR/std/95% CI on Windows; large-input naive Bayes/PCA precision track; peak/idiomatic baselines for k-NN, k-means, CART; safe Rust baselines for k-means, PCA, MLP; system/codegen analysis; n/d scaling study; real-data pipeline on committed CC BY 4.0 WDBC and Ionosphere CSVs; 55 figures, tests unchanged at 143. |
| 2026-12-30 | Revision 2 remediation (v0.14.0): PCA Frobenius rank criterion with Frobenius/eigenvalue threshold and `tol` coupling documented, mirrored across baselines and edge-checked; single randomized/interleaved timed invocation per benchmark including core+peak+Rust rows, reported order/timeline, Student-t CIs, paired bootstrap ratio/difference CIs, drift diagnostic, consolidated specs; real-data 10-seed stratified 75/25 splits with bootstrap CIs and dataset checksum verification; history/final parity uses combined tolerance; CI pinning/coverage, report-number checker, docs/path guards; 144 tests (new PC-C6), 55 figures. |
| 2026-12-30 | Revision 3 remediation (v0.15.0): C/Rust runtime-shape alignment with non-inlined `fit_*` and hidden runtime parameters, rerun k-means/PCA/MLP and `pca_large` plus updated reports/README/peak/Rust comparisons; warm vs cold-cache Blood compile times; dynamic clang/Python labels in `compare.py` and canonical label handling in `check_reports.py`; `real_data_study` bootstrap index/cleanup; 5-repeat scaling medians; ISA-flag control (`isa_flags_study.py`), k-means check ablation (`ablation_kmeans.py`), Linux full 20-run workflow with hardware-captured supplementary report and figure; 144 tests, 56 figures. |
| 2026-12-30 | Dedicated Blood upgrade from 0.0.26 to 0.0.28 (v0.16.0): verified the v0.0.28 Windows archive SHA-256, moved the workspace pin, confirmed `package.lock` unchanged, reviewed the 0.0.27 and 0.0.28 `UPGRADE.md`/`api-diff.txt` (no workspace source edits required), passed all 144 tests natively and on the VM plus `blood lint`, refreshed benchmarks/studies/reports/figures on 0.0.28, and updated CI/setup/docs. |
| 2027-01-01 | Dedicated Blood upgrade from 0.0.28 to 0.0.30 (v0.17.0): verified the v0.0.30 Windows archive SHA-256, moved the workspace pin, confirmed `package.lock` unchanged, reviewed the 0.0.29 and 0.0.30 `UPGRADE.md`/`api-diff.txt` (no workspace source edits required), passed all 144 tests natively and on the VM plus `blood lint`, refreshed benchmarks/studies/reports/figures on 0.0.30, verified fixed-size regression recovery, and updated CI/setup/docs. |
| 2027-01-01 | k-Medoids clustering added (v0.18.0, `ml/k_medoids.blood`) covering `Alternate` and `Pam` methods, `Euclidean`, `Manhattan`, `SquaredEuclidean`, and precomputed distance matrices, four initializers (`Heuristic`, `Build`, `KMedoidsPlusPlus`, `Random`), `predict_kmedoids`, `transform_kmedoids`, and `score_kmedoids`; 15 new tests (159 total), four-language benchmark with `--history` parity, 5 new figures (61 total) + updated `benchmark_summary.png`, and Report 10. |
