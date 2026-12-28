# Project Charter and Methodology

Version 0.2, 2026-12-28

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
| Blood version | `0.0.25`, pinned in `workspace.blood` with `toolchain: "0.0.25"` |
| Public language | English (code, comments, documentation, reports) |
| Algorithm library | One Blood package named `ml` in `ml/` |
| Blood benchmark | One package per benchmark in `benchmarks/blood/<name>/`, named `bench.<name>` |
| Integration tests | Separate package in `tests/integration/` depending on `ml` |
| Comparison languages (first stage) | Blood, C (clang), Python, Python + NumPy |
| Datasets | Deterministic and reproducible; generated in code when a formula is enough |
| Toolchains | Outside the repository: Blood in `%LOCALAPPDATA%\Programs\Blood` (Windows) or `~/.local/blood` (Linux/macOS); LLVM in `%LOCALAPPDATA%\blood-lab\llvm` or `BLOOD_LLVM_BIN` |
| Plots | Python with versions pinned in `requirements.txt`; output in `docs/results/figures/` |
| License | MIT (see `LICENSE`) |
| Repository | Public: <https://github.com/AmiraliFirouzi/BLOOD-ML-LAB> |

## 3. Repository layout

```text
workspace.blood          Blood workspace; members: ml, benchmarks/blood/*, tests/integration
requirements.txt         pinned versions of numpy and matplotlib
LICENSE                  MIT license
CONTRIBUTING.md          how to contribute or reproduce a result
CODE_OF_CONDUCT.md       community expectations
SECURITY.md              how to report a security problem
CHANGELOG.md             version history
CITATION.cff             citation metadata
assets/banner.jpg        repository banner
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
    main.blood           prints one key=value line containing fit_ns
  python/                pure-Python and NumPy baselines
  c/                     portable C11 baselines
scripts/
  env.ps1                loads Blood + LLVM + vcvars64 environment in PowerShell (Windows)
  env.sh                 loads PATH in Linux/macOS shells
  blood-run.ps1          runs blood inside that environment (no param block, arguments pass verbatim)
  blood.cmd              Windows wrapper for blood-run.ps1
  build-benchmarks.ps1   builds all benchmark binaries into results/tmp/ (Windows)
  build-benchmarks.sh    same on Linux and macOS
  compare.py             runs each implementation N times, prints a Markdown table, checks numerical parity, saves JSON
  plot_<name>.py         builds the report figures from the same data and algorithm
docs/
  PROJECT.md             this document
  ROADMAP.md             algorithm ladder and comparison plan
  SETUP.md               setup on a fresh machine (Windows, Linux, macOS)
  TESTS.md               registered inventory of every test: ID, level, guarantee, status
  notes/                 dated notes on installation, API changes, and pitfalls
  results/<name>.md      result report for each algorithm
  results/figures/       report figures (PNG)
assets/                  repository banner
.github/workflows/ci.yml CI on Linux, macOS, and Windows
datasets/                only if a dataset cannot reasonably be generated in code
results/tmp/             build and run outputs (gitignored)
```

Layout rules:

- A Blood package name matches its folder (`ml`, and `bench.linear_regression` in `benchmarks/blood/linear_regression`).
- Tests for an algorithm stay in `*_tests.blood` next to it; integration tests live in `tests/integration/`.
- No binaries, build outputs, local toolchains, or `results/tmp` files are committed.
- Toolchains (LLVM, compiler, reference checkouts) stay outside the repository so the root remains clean.
- Root files are limited to: `README.md`, `LICENSE`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CHANGELOG.md`, `CITATION.cff`, `AGENTS.md`, `requirements.txt`, `workspace.blood`, `.gitignore`, `.gitattributes`, `.editorconfig`.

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

- Every test must be registered in `docs/TESTS.md` with an ID (for example `LR-U1` for linear regression, unit), its exact name as printed by `blood test --list`, its level, file, what it guarantees, and its status.
- Adding a test without registering it in `docs/TESTS.md` is not allowed; removing or renaming a test must update the registry too.
- Tests must be deterministic, offline, independent of the real clock, and free of unseeded randomness.
- Verification commands: `blood test` (native), `blood test --engine vm` (VM engine), `blood test --tag integration` (integration only), and `blood test --list` (names).
- A "comprehensive" claim without edge-case coverage documented in `docs/TESTS.md` is not accepted.

## 6. Definition of done for an algorithm

An algorithm is done when all of the following exist:

1. `ml/<name>.blood` with a short mathematical description at the top of the file and `///` docs on public items.
2. Unit and comprehensive tests in `ml/<name>_tests.blood` and an integration test in `tests/integration/`, all tagged appropriately and registered in `docs/TESTS.md`.
3. `blood check`, `blood test` (native and VM), and `blood lint` are clean.
4. A Blood benchmark in `benchmarks/blood/<name>/` that times only the computation and prints one `key=value` line containing `fit_ns`.
5. Baseline implementations in `benchmarks/python/` and `benchmarks/c/` (and later other languages) with the same dataset, hyperparameters, and update rule.
6. A run of `scripts/build-benchmarks.*`, `python scripts/compare.py <name> --runs 5`, and `python scripts/plot_<name>.py`; the table and figures are recorded in `docs/results/<name>.md` with date, machine, and tool versions.
7. Any surprising language behaviour or API break is recorded in a dated `docs/notes/` file.

## 7. Benchmark methodology

- **Time only the target region.** Dataset construction, program start-up, output, and final metric computation stay outside the clock. Blood uses `std.perf.now_ns()`, Python uses `time.perf_counter_ns()`, C uses `timespec_get`.
- **Equal data and algorithm.** All languages use the exact same dataset (same formula and evaluation order), learning rate, and epoch count. Any difference in summation order (for example NumPy vector reductions) is noted in the report.
- **Release builds.** `blood build ... --release` for Blood, `clang -O3` for C, single-threaded, no parallelization.
- **Number of runs.** At least 5 runs per implementation; report minimum, median, and mean. A single run is not a result, and a few-percent difference between runs or sessions is noise, not proof of superiority.
- **Numerical parity.** Output parameters (`w`, `b`, `mse`, ...) are compared across languages with a tolerance of `1e-12`. If parity fails, the timing number is meaningless.
- **Honest reporting.** Every result is published with reproduction commands, date, and machine; benchmark limitations (single machine, clean data, single thread, no memory measurement) are stated in the report.
- **Baseline languages.** C is always present as the native-speed ceiling, pure Python as the simple reference, and NumPy as the conventional data-science reference. Comparing against pure Python alone is misleading.

## 8. Figures

- Every result report includes at least one figure: fit or prediction on the data, a loss or accuracy curve over training, and a timing chart when a comparison exists.
- Figures are generated by `scripts/plot_<name>.py` from the same data and algorithm and stored in `docs/results/figures/` as `<name>_<subject>.png`.
- Each figure appears in the report with a short caption explaining what it shows.
- Figure labels stay in English.
- Python dependencies are pinned to exact versions in `requirements.txt` (`numpy`, `matplotlib`).

## 9. Documentation standards

- The public documentation is in English. Code, comments, commands, and outputs are English.
- Every result report in `docs/results/` contains: problem, mathematics, code, tests, results table, figures, interpretation, limitations, and reproduction commands.
- Every important Blood version change or API break is recorded in `docs/notes/` with a date.
- Claims must match evidence. No unverifiable statement, invented statistic, or omitted limitation.
- References must be verified before they are cited: check the title, authors, venue, year, and section or page, and include a DOI or stable URL. Never cite from memory. Mathematical formulas must also be checked against the cited source or an independent numerical test (for example, a finite-difference gradient check).
- Commands in docs are copy-pasteable and match the scripts in the repository.

## 10. Cleanliness and portability

- The repository contains only code, tests, scripts, documentation, and required assets. Toolchains are installed outside the repository.
- No personal absolute paths appear in code or scripts; `env.ps1` and `env.sh` discover Blood and LLVM through `BLOOD_LLVM_BIN`, `LOCALAPPDATA`, `PATH`, or conventional locations.
- Algorithm code in `ml/` is OS-independent: only `std`, no `std.sys`, no FFI. C baselines are standard C11 (`timespec_get`) and compile on Windows, Linux, and macOS.
- Blood code itself is OS-independent, but the compiler is better supported on macOS (15+ on Apple Silicon) and Linux (x86-64-v3 or arm64); Windows is experimental in 0.x. CI therefore makes Linux blocking and runs Windows (experimental) with `continue-on-error`; macOS checks run in a separate weekly and manual workflow because GitHub's arm64 macOS hosted runners can be unavailable for long periods.
- CI runs `blood check`, native and VM tests, `blood lint` and benchmark builds: `.github/workflows/ci.yml` covers Linux on push and pull requests plus Windows (experimental, `continue-on-error`), and `.github/workflows/ci-macos.yml` covers macOS weekly and on demand.
- Commands are the same on every OS: `source scripts/env.sh` (Linux/macOS) or `. .\scripts\env.ps1` (Windows), then `blood check`, `blood test`, `blood test --engine vm`, `blood lint`, `sh scripts/build-benchmarks.sh` or `powershell -File scripts\build-benchmarks.ps1`, `python scripts/compare.py ...`, `python scripts/plot_<name>.py`.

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
| 2026-12-28 | Repository named BLOOD ML LAB; public content is English only; MIT license added; banner in `assets/banner.jpg`; contributor and citation files added. |
| 2026-12-28 | Published as a public repository at <https://github.com/AmiraliFirouzi/BLOOD-ML-LAB> under the MIT license; README badges added. |
| 2026-12-28 | CI actions pinned to full commit SHAs; `SECURITY.md` and `.blood/` ignore added; macOS checks moved to a separate weekly/manual workflow after GitHub arm64 runner acquisition failures. |
| 2026-12-28 | Step 2 complete: descriptive statistics (`ml/stats.blood`) and regression metrics (`ml/metrics.blood`), 20 new tests, a four-language benchmark with parity over eight fields, and Report 2. Version 0.2.0. |
| 2026-12-28 | Step 3 complete: binary logistic regression (`ml/logistic_regression.blood`) with a finite-difference gradient check, 14 new tests, a four-language benchmark with parity over five fields, and Report 3. Version 0.3.0. |
| 2026-12-28 | Step 4 complete: k-nearest neighbours (`ml/k_nearest_neighbors.blood`) with deterministic tie rules, 13 new tests, a four-language benchmark, and Report 4. Version 0.4.0. |
