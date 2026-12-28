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

Machine (2026-12-28): Intel Core i7-1065G7 (4 cores / 8 threads), 15.7 GB RAM, Windows 10 (19045) x64. Toolchains: Blood 0.0.25 (`--release`), clang 23.1.7 (`-O3`), Python 3.11.9, NumPy 2.4.6. Timed region: the fit only; 5 runs; median.

| # | Algorithm | Blood | C (`-O3`) | Python + NumPy | Python | Numerical parity | Report |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| 1 | Linear regression, batch gradient descent (100k points x 200 epochs) | 34.7 ms (1.1x) | 32.0 ms (1.0x) | 471.2 ms (14.7x) | 2315.3 ms (72.3x) | `w`, `b`, `mse` identical | [Report 1](docs/results/linear-regression.md) |
| 2 | Descriptive statistics and regression metrics (8 quantities, 1,024,000 points) | 76.2 ms (1.2x) | 65.9 ms (1.0x) | 62.8 ms (1.0x) | 1649.0 ms (26.3x) | 8 fields within `2.2e-16` | [Report 2](docs/results/descriptive-statistics.md) |
| 3 | Binary logistic regression (2 features, 20k points x 100 epochs) | 31.7 ms (1.3x) | 24.0 ms (1.0x) | 109.0 ms (4.6x) | 1028.9 ms (43.0x) | 5 fields within `4.4e-16` | [Report 3](docs/results/logistic-regression.md) |
| 4 | k-nearest neighbours (2,400 train / 600 queries, k = 5) | 132.3 ms (1.3x) | 188.5 ms (1.8x) | 105.2 ms (1.0x) | 840.8 ms (8.0x) | `accuracy`, `predicted_true` identical | [Report 4](docs/results/k-nearest-neighbors.md) |

Run-to-run variance is a few percent: in an earlier run of Report 1 on the same machine Blood and C were level (29.4 ms vs 29.7 ms). Slowdowns are relative to the fastest median in each row: in row 2 NumPy (62.8 ms), C (65.9 ms, 1.05x) and Blood (76.2 ms, 1.21x) are all near native speed, while pure Python is 26x slower. In row 3, C is fastest (24.0 ms), Blood follows at 1.32x (31.7 ms), NumPy at 4.55x (109.0 ms), and pure Python at 43x (1028.9 ms). In row 4, NumPy is fastest (105.2 ms), Blood follows at 1.26x (132.3 ms), the C baseline is 1.79x (188.5 ms) because its qsort comparator is called through a function pointer, and pure Python is 8x slower (840.8 ms). Treat small differences as noise, not a ranking.

![MSE per epoch for batch gradient descent](docs/results/figures/linear_regression_loss.png)

## Verification at a glance

- **57 Blood tests**: 37 `@tag("unit")`, 16 `@tag("comprehensive")`, and 4 `@tag("integration")` (noisy train/test pipelines). Every test is registered with an ID in [docs/TESTS.md](docs/TESTS.md).
- All 57 tests pass both natively and on the VM engine (`--engine vm`); `blood lint` reports 0 findings.
- Cross-language parity: every reported output field agrees across Blood, C, Python, and NumPy within `1e-12` (the largest observed spread is `4.4e-16`).
- CI workflow in `.github/workflows/ci.yml`: Linux is blocking and Windows (experimental Blood support) runs with `continue-on-error`; macOS checks live in `.github/workflows/ci-macos.yml` (weekly and manual) because GitHub's arm64 macOS runners can be unavailable for long periods.

## Repository layout

```text
workspace.blood            pinned Blood workspace (members: ml, benchmarks/blood/*, tests/integration)
requirements.txt           pinned Python dependencies for plots and baselines (numpy, matplotlib)
ml/                        Blood library package `ml`: <algorithm>.blood + <algorithm>_tests.blood
tests/integration/         end-to-end pipeline tests (data -> train/test split -> fit -> evaluate)
benchmarks/blood/          one workspace member per Blood benchmark binary (bench.<name>)
benchmarks/python/         pure-Python and NumPy baselines
benchmarks/c/              portable C11 baselines
scripts/                   env.ps1 / env.sh / blood.cmd, build-benchmarks.*, compare.py, plot_*.py
docs/                      PROJECT.md, ROADMAP.md, SETUP.md, TESTS.md, notes/, results/, results/figures/
assets/                    repository banner
.github/workflows/         CI for Linux, macOS, and Windows (experimental)
results/tmp/               gitignored benchmark binaries and raw comparison JSON
```

Toolchains live outside the repository: Blood under `%LOCALAPPDATA%\Programs\Blood` (Windows) or `~/.local/blood` (Linux/macOS); LLVM under `%LOCALAPPDATA%\blood-lab\llvm` or wherever `BLOOD_LLVM_BIN` points. Full guide: [docs/SETUP.md](docs/SETUP.md).

## Quick start

Prerequisites: Git, Python 3.11+, `pip install -r requirements.txt`, Blood 0.0.25, and a platform toolchain (on Windows: Visual Studio Build Tools with the C++ x64 workload, Windows SDK, and LLVM 23.1.7; on Linux: Clang 16+; on macOS 15+ arm64: Xcode Command Line Tools). See [docs/SETUP.md](docs/SETUP.md) for exact versions and install commands.

```powershell
# Windows
. .\scripts\env.ps1
blood check
blood test                 # native tests through clang
blood test --engine vm     # VM tests, no clang needed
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
```

```sh
# Linux / macOS
. ./scripts/env.sh
blood check && blood test && blood test --engine vm && blood lint
sh scripts/build-benchmarks.sh
python scripts/compare.py linear_regression --runs 5
python scripts/plot_linear_regression.py
python scripts/compare.py descriptive_stats --runs 5
python scripts/plot_descriptive_stats.py
python scripts/compare.py logistic_regression --runs 5
python scripts/plot_logistic_regression.py
python scripts/compare.py k_nearest_neighbors --runs 5
python scripts/plot_k_nearest_neighbors.py
```

## Documentation

- [docs/PROJECT.md](docs/PROJECT.md) — project charter, layout, coding rules, test policy, benchmark methodology, portability rules
- [docs/ROADMAP.md](docs/ROADMAP.md) — algorithm ladder and comparison plan
- [docs/TESTS.md](docs/TESTS.md) — registered test inventory with IDs and levels
- [docs/SETUP.md](docs/SETUP.md) — reproducible setup on Windows, Linux, and macOS
- [docs/notes/2026-12-28-blood-setup-windows.md](docs/notes/2026-12-28-blood-setup-windows.md) — environment note: install log, syntax notes, pitfalls
- [docs/results/linear-regression.md](docs/results/linear-regression.md) — Report 1: linear regression, with plots
- [docs/results/descriptive-statistics.md](docs/results/descriptive-statistics.md) — Report 2: descriptive statistics and regression metrics
- [docs/results/logistic-regression.md](docs/results/logistic-regression.md) — Report 3: binary logistic regression with gradient descent
- [docs/results/k-nearest-neighbors.md](docs/results/k-nearest-neighbors.md) — Report 4: k-nearest-neighbours classification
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
