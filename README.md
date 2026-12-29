![BLOOD ML LAB banner](assets/banner-blood.jpg)

# BLOOD ML LAB

[![CI](https://github.com/AmiraliFirouzi/BLOOD-ML-LAB/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AmiraliFirouzi/BLOOD-ML-LAB/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Blood 0.0.26](https://img.shields.io/badge/Blood-0.0.26-b91c1c.svg)](https://github.com/anomalyco/blood/releases/tag/v0.0.26)

**From-scratch machine-learning algorithms in [Blood](https://github.com/anomalyco/blood), with reproducible cross-language benchmarks, tests, and plots.**

> **Research status.** Exploratory study of Blood 0.0.26 (early pre-alpha, December 2026). Syntax and APIs change without notice and Windows support is experimental. The compiler version is pinned in `workspace.blood`, and every result records the exact toolchain, hardware, and date.

## Overview

Blood is a new native-compiling language: ownership without lifetime annotations, explicit effects, a self-hosting compiler, and a first-party standard library. Nobody knows yet how it behaves on data-science and numerical workloads.

This repository is a public lab notebook. For each algorithm we:

1. implement it from scratch in pure Blood (`ml/`, no FFI, no OS services, only `std`);
2. verify it with unit, comprehensive, and end-to-end integration tests registered in [docs/TESTS.md](docs/TESTS.md);
3. benchmark it against C, Python, and NumPy on identical data, hyperparameters, and update rules, checking numerical parity;
4. publish the result as a report with reproducible commands, plots, and limitations.

The goal is not to replace NumPy or PyTorch. It is to measure, one algorithm at a time, how a pre-alpha systems language behaves on numerical and machine-learning code.

## Key results

Machine (2026-12-29, fresh 5-run sessions on Blood 0.0.26): Intel Core i7-1065G7 (4 cores / 8 threads), 15.7 GB RAM, Windows 10 (19045) x64. Toolchains: Blood 0.0.26 (`--release`), clang 23.1.7 (`-O3`), Python 3.11.9, NumPy 2.4.6. Timed region: the fit (or the 600-query batch for k-NN) only; 5 runs; median; rows 1–5 are one session and rows 6, 7, 8, and 9 are separate sessions on the same machine and toolchain.

| # | Algorithm | Blood | C (`-O3`) | Python + NumPy | Python | Numerical parity | Report |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| 1 | Linear regression, batch gradient descent (100k points x 200 epochs) | 34.1 ms (1.05x) | 32.4 ms (1.00x) | 426.9 ms (13.17x) | 2633.1 ms (81.22x) | `w`, `b`, `mse` identical | [Report 1](docs/results/linear-regression.md) |
| 2 | Descriptive statistics and regression metrics (8 quantities, 1,024,000 points) | 94.5 ms (1.26x) | 79.9 ms (1.07x) | 74.8 ms (1.00x) | 2488.9 ms (33.27x) | 8 fields within `2.2e-16` | [Report 2](docs/results/descriptive-statistics.md) |
| 3 | Binary logistic regression (2 features, 20k points x 100 epochs) | 39.6 ms (1.02x) | 38.7 ms (1.00x) | 200.9 ms (5.19x) | 1228.5 ms (31.76x) | 5 fields within `4.4e-16` | [Report 3](docs/results/logistic-regression.md) |
| 4 | k-nearest neighbours (2,400 train / 600 queries, k = 5) | 169.3 ms (1.11x) | 276.4 ms (1.81x) | 153.0 ms (1.00x) | 1070.8 ms (7.00x) | `accuracy`, `predicted_true` identical | [Report 4](docs/results/k-nearest-neighbors.md) |
| 5 | k-means clustering (12,000 points, k = 6, 36 Lloyd iterations) | 11.2 ms (2.13x) | 5.3 ms (1.00x) | 263.0 ms (49.94x) | 2531.5 ms (480.72x) | 14 fields and 36 history values identical | [Report 5](docs/results/k-means.md) |
| 6 | Decision tree, CART with Gini impurity (10,000 train / 2,500 test, depth 6, min leaf 5) | 14.0 ms (1.00x) | 13.9 ms (1.00x) | 93.0 ms (6.67x) | 127.9 ms (9.18x) | 8 fields identical; 10 depth rows exact | [Report 6](docs/results/decision-tree.md) |
| 7 | Gaussian naive Bayes (200k train / 50k test, variance floor 1e-6) | 1.1 ms (1.02x) | 1.0 ms (1.00x) | 8.9 ms (8.45x) | 129.5 ms (123.37x) | 16 fields identical; 10 floor rows within `1.1e-16` | [Report 7](docs/results/naive-bayes.md) |
| 8 | PCA with power iteration (100k x 4, 2 components) | 2.8 ms (1.83x) | 1.5 ms (1.00x) | 5.2 ms (3.48x) | 495.0 ms (329.13x) | 28 fields within `8.9e-16`; 4-component sweep exact | [Report 8](docs/results/pca.md) |
| 9 | Two-layer MLP with backpropagation (1,000 train / 400 test, 4 hidden units, 300 epochs) | 32.0 ms (1.39x) | 23.0 ms (1.00x) | 81.2 ms (3.54x) | 1538.5 ms (66.97x) | 22 fields within `2.7e-15`; 301 history points within `6.7e-16` | [Report 9](docs/results/mlp.md) |

Run-to-run variance is a few percent, and individual outliers occur (see the runtime-distribution figures in each report); rows 1–5 are one fresh session, and rows 6, 7, 8, and 9 are separate 5-run sessions on the same machine and toolchain, all on Blood 0.0.26; the host was slower across all languages than the previous session in rows 1–5. Slowdowns are relative to the fastest median in each row. In row 1 C is fastest (32.4 ms), Blood is 1.05x slower (34.1 ms), while NumPy pays per-epoch dispatch overhead and is 13.2x slower and pure Python 81x slower. In row 2 NumPy (74.8 ms), C (79.9 ms, 1.07x) and Blood (94.5 ms, 1.26x) are all near native speed, while pure Python is 33x slower. In row 3 C is fastest (38.7 ms), Blood follows at 1.02x (39.6 ms), NumPy at 5.19x (200.9 ms), and pure Python at 31.8x (1228.5 ms). In row 4 NumPy is fastest (153.0 ms), Blood follows at 1.11x (169.3 ms), the C baseline is 1.81x (276.4 ms) because its qsort comparator is called through a function pointer, and pure Python is 7.0x slower (1070.8 ms). In row 5 C is fastest (5.3 ms), Blood follows at 2.13x (11.2 ms), NumPy at 49.94x (263.0 ms) because the exact-parity baseline keeps sequential Python loops for seeding and inertia, and pure Python is 481x slower (2531.5 ms). In row 6 C (13.9 ms) and Blood (14.0 ms) are level (0.2% apart), while NumPy is 6.67x (93.0 ms) and pure Python 9.18x (127.9 ms) slower than C; the NumPy baseline keeps the exact rational candidate loop in Python. In row 7 C is fastest (1.05 ms), Blood follows at 1.02x (1.07 ms), NumPy at 8.45x (8.87 ms), and pure Python at 123.37x (129.49 ms); the 16 output fields are identical across all four implementations. In row 8 C is fastest (1.5 ms), Blood follows at 1.83x (2.8 ms), NumPy at 3.48x (5.2 ms), and pure Python at 329.13x (495.0 ms); all 28 output fields agree within `8.9e-16` and the component sweep within `2.3e-16`. In row 9 C is fastest (23.0 ms), Blood follows at 1.39x (32.0 ms), NumPy at 3.54x (81.2 ms), and pure Python at 66.97x (1538.5 ms); all 22 output fields agree within `2.7e-15` and 301 training-loss history points within `6.7e-16` absolute. Treat small differences as noise, not a ranking.

![MSE per epoch for batch gradient descent](docs/results/figures/blood/linear_regression_loss.png)

Cross-algorithm summary: median time of each implementation divided by the fastest median in that benchmark (logarithmic vertical axis; `1.0` = fastest), rendered in Blood with hemocharts. Every report adds per-language cost histories (for the iterative algorithms), per-epoch parity, a k sweep for k-NN, a depth sweep for the decision tree, a variance-floor sweep for naive Bayes, a component sweep for PCA, MLP training histories, and run-to-run timing distributions.

![Cross-algorithm benchmark summary](docs/results/figures/blood/benchmark_summary.png)

## Verification at a glance

- **143 Blood tests**: 95 `@tag("unit")`, 39 `@tag("comprehensive")`, and 9 `@tag("integration")` (train/test pipelines). Every test is registered with an ID in [docs/TESTS.md](docs/TESTS.md).
- All 143 tests pass both natively and on the VM engine (`--engine vm`); `blood lint` reports 0 findings.
- Cross-language parity: every reported output field agrees across Blood, C, Python, and NumPy within `1e-12` (the largest observed spread is `2.7e-15`). Per-epoch training histories agree too: the largest absolute spread is `1.02e-14` for linear regression (relative spread at most `1.33e-12` while the loss approaches `1e-20`), `1.11e-16` for logistic regression, and `6.66e-16` for MLP (relative spread at most `1.55e-15`); the k-NN sweep (`k = 1..29`) is exact at every `k`; k-means produces bit-identical centroids, inertia, and all 36 iteration values; the decision tree's 8 output fields and all 10 depth-sweep rows agree exactly (`0` spread); naive Bayes matches on all 16 fields and its 10-floor sweep log losses agree within `1.11e-16` (discrete predictions exact); PCA matches on all 28 fields within `8.88e-16` and its 4-component sweep within `2.22e-16`; the MLP matches on all 22 fields within `2.66e-15` and all 301 training-history points within `6.66e-16`.
- **48 figures**: 27 matplotlib figures from the nine `plot_<name>.py` scripts and 21 hemocharts figures rendered in Blood by the `charts` package from `scripts/prepare_chart_data.py` data.
- CI workflow in `.github/workflows/ci.yml`: Linux is blocking and Windows (experimental Blood support) runs with `continue-on-error`; macOS checks live in `.github/workflows/ci-macos.yml` (weekly and manual) because GitHub's arm64 macOS runners can be unavailable for long periods. CI fetches the pinned Blood packages (`blood pkg fetch`) and regenerates all figures, including the hemocharts ones.

## Repository layout

```text
workspace.blood            pinned Blood workspace (members: ml, benchmarks/blood/*, charts, tests/integration)
package.lock               pinned Blood dependency lock (hemocharts 0.1.0, commit 82cee46)
requirements.txt           pinned Python dependencies for plot scripts and baselines (numpy, matplotlib)
ml/                        Blood library package `ml`: <algorithm>.blood + <algorithm>_tests.blood
tests/integration/         end-to-end pipeline tests (data -> train/test split -> fit -> evaluate)
benchmarks/blood/          one workspace member per Blood benchmark binary (bench.<name>)
benchmarks/python/         pure-Python and NumPy baselines (untimed --history / --sweep modes for chart data)
benchmarks/c/              portable C11 baselines (same modes)
charts/                    Blood package `charts`: renders the hemocharts figures from results/tmp/chart_data/
scripts/                   env.ps1 / env.sh / blood.cmd, build-benchmarks.*, compare.py, prepare_chart_data.py, plot_style.py, plot_*.py
docs/                      PROJECT.md, ROADMAP.md, SETUP.md, TESTS.md, notes/, results/, results/figures/blood/
assets/                    repository banner
.github/workflows/         CI for Linux, macOS, and Windows (experimental)
results/tmp/               gitignored benchmark binaries, comparison JSON, and chart input data
```

Toolchains live outside the repository: Blood under `%LOCALAPPDATA%\Programs\Blood` (Windows) or `~/.local/blood` (Linux/macOS); LLVM under `%LOCALAPPDATA%\blood-lab\llvm` or wherever `BLOOD_LLVM_BIN` points. Full guide: [docs/SETUP.md](docs/SETUP.md).

## Quick start

Prerequisites: Git, Python 3.11+, `pip install -r requirements.txt`, Blood 0.0.26, and a platform toolchain (on Windows: Visual Studio Build Tools with the C++ x64 workload, Windows SDK, and LLVM 23.1.7; on Linux: Clang 16+; on macOS 15+ arm64: Xcode Command Line Tools). See [docs/SETUP.md](docs/SETUP.md) for exact versions and install commands.

```powershell
# Windows
. .\scripts\env.ps1
blood pkg fetch             # hemocharts is pinned in package.lock
blood check
blood test ml tests/integration             # native tests through clang
blood test ml tests/integration --engine vm # VM tests, no clang needed
blood lint
python scripts\test_harness.py              # parity-harness self-test
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\compare.py linear_regression --runs 5
python scripts\plot_linear_regression.py
python scripts\compare.py descriptive_stats --runs 5
python scripts\plot_descriptive_stats.py
python scripts\compare.py logistic_regression --runs 5
python scripts\plot_logistic_regression.py
python scripts\compare.py k_nearest_neighbors --runs 5
python scripts\plot_k_nearest_neighbors.py
python scripts\compare.py k_means --runs 5
python scripts\plot_k_means.py
python scripts\compare.py decision_tree --runs 5
python scripts\plot_decision_tree.py
python scripts\compare.py naive_bayes --runs 5
python scripts\plot_naive_bayes.py
python scripts\compare.py pca --runs 5
python scripts\plot_pca.py
python scripts\compare.py mlp --runs 5
python scripts\plot_mlp.py
python scripts\prepare_chart_data.py
blood run charts.main
```

```sh
# Linux / macOS
. ./scripts/env.sh
blood pkg fetch             # hemocharts is pinned in package.lock
blood check && blood test ml tests/integration && blood test ml tests/integration --engine vm && blood lint
python scripts/test_harness.py
sh scripts/build-benchmarks.sh
python scripts/compare.py linear_regression --runs 5
python scripts/plot_linear_regression.py
python scripts/compare.py descriptive_stats --runs 5
python scripts/plot_descriptive_stats.py
python scripts/compare.py logistic_regression --runs 5
python scripts/plot_logistic_regression.py
python scripts/compare.py k_nearest_neighbors --runs 5
python scripts/plot_k_nearest_neighbors.py
python scripts/compare.py k_means --runs 5
python scripts/plot_k_means.py
python scripts/compare.py decision_tree --runs 5
python scripts/plot_decision_tree.py
python scripts/compare.py naive_bayes --runs 5
python scripts/plot_naive_bayes.py
python scripts/compare.py pca --runs 5
python scripts/plot_pca.py
python scripts/compare.py mlp --runs 5
python scripts/plot_mlp.py
python scripts/prepare_chart_data.py
blood run charts.main
```

## Documentation

- [docs/PROJECT.md](docs/PROJECT.md) — project charter, layout, coding rules, test policy, benchmark methodology, portability rules
- [docs/ROADMAP.md](docs/ROADMAP.md) — algorithm ladder and comparison plan
- [docs/TESTS.md](docs/TESTS.md) — registered test inventory with IDs and levels
- [docs/SETUP.md](docs/SETUP.md) — reproducible setup on Windows, Linux, and macOS
- [docs/BACKLOG.md](docs/BACKLOG.md) — living register of deferred work, known limitations, and follow-up experiments
- [docs/notes/2026-12-28-blood-setup-windows.md](docs/notes/2026-12-28-blood-setup-windows.md) — environment note: install log, syntax notes, pitfalls
- [docs/notes/2026-12-28-hemocharts-and-cross-language-charts.md](docs/notes/2026-12-28-hemocharts-and-cross-language-charts.md) — hemocharts pilot, pinned commit, and chart-generation notes
- [docs/notes/2026-12-29-blood-0.0.26-upgrade.md](docs/notes/2026-12-29-blood-0.0.26-upgrade.md) — dedicated Blood 0.0.26 upgrade record and verification
- [docs/notes/2026-12-29-decision-tree.md](docs/notes/2026-12-29-decision-tree.md) — decision tree implementation notes on Blood 0.0.26
- [docs/notes/2026-12-29-naive-bayes.md](docs/notes/2026-12-29-naive-bayes.md) — Gaussian naive Bayes implementation notes on Blood 0.0.26
- [docs/notes/2026-12-29-pca.md](docs/notes/2026-12-29-pca.md) — PCA and power-iteration implementation notes on Blood 0.0.26
- [docs/notes/2026-12-29-mlp.md](docs/notes/2026-12-29-mlp.md) — two-layer MLP and backpropagation implementation notes on Blood 0.0.26
- [docs/notes/2026-12-29-evaluation-fixes.md](docs/notes/2026-12-29-evaluation-fixes.md) — independent-evaluation remediation notes: exact constants, PCA rank checks, hash overflow, log tails, parity guards
- [docs/results/linear-regression.md](docs/results/linear-regression.md) — Report 1: linear regression, with plots
- [docs/results/descriptive-statistics.md](docs/results/descriptive-statistics.md) — Report 2: descriptive statistics and regression metrics
- [docs/results/logistic-regression.md](docs/results/logistic-regression.md) — Report 3: binary logistic regression with gradient descent
- [docs/results/k-nearest-neighbors.md](docs/results/k-nearest-neighbors.md) — Report 4: k-nearest-neighbours classification
- [docs/results/k-means.md](docs/results/k-means.md) — Report 5: k-means clustering with Lloyd's algorithm and seeded k-means++
- [docs/results/decision-tree.md](docs/results/decision-tree.md) — Report 6: decision tree classification with CART and Gini impurity
- [docs/results/naive-bayes.md](docs/results/naive-bayes.md) — Report 7: Gaussian naive Bayes classification
- [docs/results/pca.md](docs/results/pca.md) — Report 8: PCA with power iteration
- [docs/results/mlp.md](docs/results/mlp.md) — Report 9: two-layer MLP with backpropagation
- [CONTRIBUTING.md](CONTRIBUTING.md) — how to add an algorithm or report an issue
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) — community expectations
- [CHANGELOG.md](CHANGELOG.md) — version history
- [CITATION.cff](CITATION.cff) — how to cite this work

## Contributing

Contributions and independent reproductions are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/PROJECT.md](docs/PROJECT.md); every algorithm must meet the same definition of done, including registered tests, numerical parity, plots, and a report.

## Citation

If you use these benchmarks or results, cite the repository as described in [CITATION.cff](CITATION.cff).

## License

MIT License. See [LICENSE](LICENSE).
