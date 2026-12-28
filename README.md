![BLOOD ML LAB banner](assets/banner.jpg)

# BLOOD ML LAB

[![HOL Blood scan](https://img.shields.io/endpoint?url=https%3A%2F%2Fhol.org%2Fapi%2Fregistry%2Fbadges%2Fblood%2Fawesome-blood-ml-lab)](https://hol.org/registry/blood-lang/awesome-blood-ml-lab/trust?utm_source=hol_marketplace&utm_medium=blood_badge&utm_campaign=blood&utm_content=awesome-blood-ml-lab&utm_term=awesome_blood)

[![CI](https://github.com/AmiraliFirouzi/BLOOD-ML-LAB/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AmiraliFirouzi/BLOOD-ML-LAB/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Blood 0.0.25](https://img.shields.io/badge/Blood-0.0.25-b91c1c.svg)](https://github.com/anomalyco/blood/releases/tag/v0.0.25)

**From-scratch machine-learning algorithms in [Blood](https://github.com/anomalyco/blood), with reproducible cross-language benchmarks, tests, and plots.**

> **Research status.** Exploratory study of Blood 0.0.25 (early pre-alpha, December 2026). Syntax and APIs change without notice and Windows support is experimental. The compiler version is pinned in `workspace.blood`, and every result records the exact toolchain, hardware, and date.

## Overview

Blood is a new native-compiling language: ownership without lifetime annotations, explicit effects, a self-hosting compiler, and a first-party standard library. Nobody knows yet how it behaves on data-science and numerical workloads.

This repository is a public lab notebook. For each algorithm we:

1. implement it from scratch in pure Blood (`ml/`, no FFI, no OS services, only `std`);
2. verify it with unit, comprehensive, and end-to-end integration tests registered in [docs/TESTS.md](docs/TESTS.md);
3. benchmark it against C, Python, and NumPy on identical data, hyperparameters, and update rules, checking numerical parity;
4. publish the result as a report with reproducible commands, plots, and limitations.

The goal is not to replace NumPy or PyTorch. It is to measure, one algorithm at a time, how a pre-alpha systems language behaves on numerical and machine-learning code.

## Key results

Machine (2026-12-28, fresh 5-run session): Intel Core i7-1065G7 (4 cores / 8 threads), 15.7 GB RAM, Windows 10 (19045) x64. Toolchains: Blood 0.0.25 (`--release`), clang 23.1.7 (`-O3`), Python 3.11.9, NumPy 2.4.6. Timed region: the fit (or the 600-query batch for k-NN) only; 5 runs; median.

| # | Algorithm | Blood | C (`-O3`) | Python + NumPy | Python | Numerical parity | Report |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| 1 | Linear regression, batch gradient descent (100k points x 200 epochs) | 25.3 ms (1.00x) | 25.6 ms (1.01x) | 266.6 ms (10.53x) | 1904.5 ms (75.22x) | `w`, `b`, `mse` identical | [Report 1](docs/results/linear-regression.md) |
| 2 | Descriptive statistics and regression metrics (8 quantities, 1,024,000 points) | 84.5 ms (1.16x) | 72.6 ms (1.00x) | 74.4 ms (1.02x) | 1688.7 ms (23.25x) | 8 fields within `2.2e-16` | [Report 2](docs/results/descriptive-statistics.md) |
| 3 | Binary logistic regression (2 features, 20k points x 100 epochs) | 33.4 ms (1.26x) | 26.4 ms (1.00x) | 105.4 ms (3.99x) | 978.1 ms (37.01x) | 5 fields within `4.4e-16` | [Report 3](docs/results/logistic-regression.md) |
| 4 | k-nearest neighbours (2,400 train / 600 queries, k = 5) | 125.1 ms (1.15x) | 207.3 ms (1.91x) | 108.5 ms (1.00x) | 835.8 ms (7.71x) | `accuracy`, `predicted_true` identical | [Report 4](docs/results/k-nearest-neighbors.md) |
| 5 | k-means clustering (12,000 points, k = 6, 36 Lloyd iterations) | 14.2 ms (2.81x) | 5.1 ms (1.00x) | 251.6 ms (49.64x) | 2027.7 ms (400.00x) | 14 fields and 36 history values identical | [Report 5](docs/results/k-means.md) |

Run-to-run variance is a few percent, and individual outliers occur (see the runtime-distribution figures in each report): in an earlier session of Report 1 on the same machine Blood and C were 29.4 ms vs 29.7 ms and in another 34.7 ms vs 32.0 ms. Slowdowns are relative to the fastest median in each row. In row 1 Blood and C are level (1% apart), while NumPy pays per-epoch dispatch overhead and is 10.5x slower and pure Python 75x slower. In row 2 C (72.6 ms), NumPy (74.4 ms, 1.02x) and Blood (84.5 ms, 1.16x) are all near native speed, while pure Python is 23x slower. In row 3 C is fastest (26.4 ms), Blood follows at 1.26x (33.4 ms), NumPy at 3.99x (105.4 ms), and pure Python at 37x (978.1 ms). In row 4 NumPy is fastest (108.5 ms), Blood follows at 1.15x (125.1 ms), the C baseline is 1.91x (207.3 ms) because its qsort comparator is called through a function pointer, and pure Python is 7.7x slower (835.8 ms). In row 5 C is fastest (5.1 ms), Blood follows at 2.81x (14.2 ms), NumPy at 49.64x (251.6 ms) because the exact-parity baseline keeps sequential Python loops for seeding and inertia, and pure Python at 400x (2027.7 ms). Treat small differences as noise, not a ranking.

![MSE per epoch for batch gradient descent](docs/results/figures/linear_regression_loss.png)

Cross-algorithm summary: median time of each implementation divided by the fastest median in that benchmark (logarithmic vertical axis; `1.0` = fastest), rendered in Blood with hemocharts. Every report adds per-language cost histories (for the iterative algorithms), per-epoch parity, a k sweep for k-NN, and run-to-run timing distributions.

![Cross-algorithm benchmark summary](docs/results/figures/benchmark_summary.png)

## Verification at a glance

- **70 Blood tests**: 44 `@tag("unit")`, 21 `@tag("comprehensive")`, and 5 `@tag("integration")` (noisy train/test pipelines). Every test is registered with an ID in [docs/TESTS.md](docs/TESTS.md).
- All 70 tests pass both natively and on the VM engine (`--engine vm`); `blood lint` reports 0 findings.
- Cross-language parity: every reported output field agrees across Blood, C, Python, and NumPy within `1e-12` (the largest observed spread is `4.4e-16`). Per-epoch training histories agree too: the largest absolute spread is `1.02e-14` for linear regression (relative spread at most `1.33e-12` while the loss approaches `1e-20`) and `1.11e-16` for logistic regression; the k-NN sweep (`k = 1..29`) is exact at every `k`; k-means produces bit-identical centroids, inertia, and all 36 iteration values.
- **27 figures**: 15 matplotlib figures from the five `plot_<name>.py` scripts and 12 hemocharts figures rendered in Blood by the `charts` package from `scripts/prepare_chart_data.py` data.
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
scripts/                   env.ps1 / env.sh / blood.cmd, build-benchmarks.*, compare.py, prepare_chart_data.py, plot_*.py
docs/                      PROJECT.md, ROADMAP.md, SETUP.md, TESTS.md, notes/, results/, results/figures/
assets/                    repository banner
.github/workflows/         CI for Linux, macOS, and Windows (experimental)
results/tmp/               gitignored benchmark binaries, comparison JSON, and chart input data
```

Toolchains live outside the repository: Blood under `%LOCALAPPDATA%\Programs\Blood` (Windows) or `~/.local/blood` (Linux/macOS); LLVM under `%LOCALAPPDATA%\blood-lab\llvm` or wherever `BLOOD_LLVM_BIN` points. Full guide: [docs/SETUP.md](docs/SETUP.md).

## Quick start

Prerequisites: Git, Python 3.11+, `pip install -r requirements.txt`, Blood 0.0.25, and a platform toolchain (on Windows: Visual Studio Build Tools with the C++ x64 workload, Windows SDK, and LLVM 23.1.7; on Linux: Clang 16+; on macOS 15+ arm64: Xcode Command Line Tools). See [docs/SETUP.md](docs/SETUP.md) for exact versions and install commands.

```powershell
# Windows
. .\scripts\env.ps1
blood pkg fetch             # hemocharts is pinned in package.lock
blood check
blood test ml tests/integration             # native tests through clang
blood test ml tests/integration --engine vm # VM tests, no clang needed
blood lint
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
python scripts\prepare_chart_data.py
blood run charts.main
```

```sh
# Linux / macOS
. ./scripts/env.sh
blood pkg fetch             # hemocharts is pinned in package.lock
blood check && blood test ml tests/integration && blood test ml tests/integration --engine vm && blood lint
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
python scripts/prepare_chart_data.py
blood run charts.main
```

## Documentation

- [docs/PROJECT.md](docs/PROJECT.md) — project charter, layout, coding rules, test policy, benchmark methodology, portability rules
- [docs/ROADMAP.md](docs/ROADMAP.md) — algorithm ladder and comparison plan
- [docs/TESTS.md](docs/TESTS.md) — registered test inventory with IDs and levels
- [docs/SETUP.md](docs/SETUP.md) — reproducible setup on Windows, Linux, and macOS
- [docs/notes/2026-12-28-blood-setup-windows.md](docs/notes/2026-12-28-blood-setup-windows.md) — environment note: install log, syntax notes, pitfalls
- [docs/notes/2026-12-28-hemocharts-and-cross-language-charts.md](docs/notes/2026-12-28-hemocharts-and-cross-language-charts.md) - hemocharts pilot, pinned commit, and chart-generation notes
- [docs/results/linear-regression.md](docs/results/linear-regression.md) — Report 1: linear regression, with plots
- [docs/results/descriptive-statistics.md](docs/results/descriptive-statistics.md) — Report 2: descriptive statistics and regression metrics
- [docs/results/logistic-regression.md](docs/results/logistic-regression.md) — Report 3: binary logistic regression with gradient descent
- [docs/results/k-nearest-neighbors.md](docs/results/k-nearest-neighbors.md) — Report 4: k-nearest-neighbours classification
- [docs/results/k-means.md](docs/results/k-means.md) ? Report 5: k-means clustering with Lloyd's algorithm and seeded k-means++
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
