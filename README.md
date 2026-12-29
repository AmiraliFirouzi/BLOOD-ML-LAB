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
4. publish a report with reproducible commands, plots, and limitations.

The goal is not to replace NumPy or PyTorch. It is to measure, one algorithm at a time, how a pre-alpha systems language behaves on numerical and machine-learning code.

## Key results

**Benchmark setup.** Five-run medians on Windows 10 (19045) x64, Intel Core i7-1065G7 (4 cores / 8 threads), 15.7 GB RAM, with Blood 0.0.26 (`--release`), clang 23.1.7 (`-O3`), Python 3.11.9, and NumPy 2.4.6. Only the fit region is timed (or the 600-query batch for k-NN). Slowdowns are relative to the fastest median in each row. Rows 1–5 share one session; rows 6–9 are separate sessions on the same machine and toolchain.

| # | Algorithm | Blood | C (`-O3`) | NumPy | Python | Parity | Report |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| 1 | Linear regression, batch gradient descent (100k x 200 epochs) | 34.1 ms (1.05x) | 32.4 ms (1.00x) | 426.9 ms (13.17x) | 2633.1 ms (81.22x) | 3 fields identical | [Report 1](docs/results/linear-regression.md) |
| 2 | Descriptive statistics and regression metrics (8 quantities, 1,024,000 points) | 94.5 ms (1.26x) | 79.9 ms (1.07x) | 74.8 ms (1.00x) | 2488.9 ms (33.27x) | 8 fields within `2.8e-17` | [Report 2](docs/results/descriptive-statistics.md) |
| 3 | Binary logistic regression (2 features, 20k x 100 epochs) | 39.6 ms (1.02x) | 38.7 ms (1.00x) | 200.9 ms (5.19x) | 1228.5 ms (31.76x) | 5 fields within `4.4e-16` | [Report 3](docs/results/logistic-regression.md) |
| 4 | k-nearest neighbours (2,400 train / 600 queries, k = 5) | 169.3 ms (1.11x) | 276.4 ms (1.81x) | 153.0 ms (1.00x) | 1070.8 ms (7.00x) | `accuracy`, `predicted_true` identical | [Report 4](docs/results/k-nearest-neighbors.md) |
| 5 | k-means clustering (12,000 points, k = 6, 36 Lloyd iterations) | 11.2 ms (2.13x) | 5.3 ms (1.00x) | 263.0 ms (49.94x) | 2531.5 ms (480.72x) | 14 fields and 36 history values identical | [Report 5](docs/results/k-means.md) |
| 6 | Decision tree, CART with Gini impurity (10,000 train / 2,500 test, depth 6, leaf 5) | 14.0 ms (1.00x) | 13.9 ms (1.00x) | 93.0 ms (6.67x) | 127.9 ms (9.18x) | 8 fields identical; 10 depth rows identical | [Report 6](docs/results/decision-tree.md) |
| 7 | Gaussian naive Bayes (200k train / 50k test, variance floor `1e-6`) | 1.1 ms (1.02x) | 1.0 ms (1.00x) | 8.9 ms (8.45x) | 129.5 ms (123.37x) | 16 fields identical; 10 floor rows within `1.1e-16` | [Report 7](docs/results/naive-bayes.md) |
| 8 | PCA with power iteration (100k x 4, 2 components) | 2.8 ms (1.83x) | 1.5 ms (1.00x) | 5.2 ms (3.48x) | 495.0 ms (329.13x) | 28 fields within `8.9e-16`; 4-component sweep within `2.3e-16` | [Report 8](docs/results/pca.md) |
| 9 | Two-layer MLP with backpropagation (1,000 train / 400 test, 4 hidden, 300 epochs) | 32.0 ms (1.39x) | 23.0 ms (1.00x) | 81.2 ms (3.54x) | 1538.5 ms (66.97x) | 22 fields within `2.7e-15`; 301 history points within `6.7e-16` | [Report 9](docs/results/mlp.md) |

**What stands out**

- **Native speed:** Blood stays close to C across all workloads, within 2.13x and often within run-to-run noise; on k-NN Blood is faster than the C baseline because C's `qsort` comparator is called through a function pointer.
- **Vectorization trade-off:** NumPy is fastest for one-shot reductions (statistics) and k-NN (1.00x), but per-epoch or per-candidate work is 3.5x–50x slower than the fastest implementation. Pure Python is 7x–481x slower, with its largest gap on k-means.
- **Parity:** every reported output field agrees within `1e-12` across Blood, C, NumPy, and Python; histories and sweeps are checked at every point. Differences of a few percent in timing are noise, not a language ranking.

![Cross-algorithm benchmark summary](docs/results/figures/blood/benchmark_summary.png)

*Median time of each implementation divided by the fastest median in that benchmark (log scale; `1.0` = fastest), rendered in Blood with hemocharts. Loss/sweep histories, per-step parity, and run-to-run timing distributions are in the individual reports.*

## Verification at a glance

| Check | Result |
| --- | --- |
| Tests | **143 registered tests**: 95 unit, 39 comprehensive, 9 integration. All pass natively and on the VM engine (`--engine vm`); `blood lint` reports 0 findings. |
| Numerical parity | Every benchmark field agrees across Blood, C, Python, and NumPy within `1e-12` (largest observed spread `2.7e-15`, MLP). Histories, sweeps, and discrete predictions agree at every checked point. |
| Parity harness | `python scripts/test_harness.py` verifies rejection of non-finite tokens and the relative/absolute tolerance gate; CI runs it with the full pipeline. |
| Figures and registry | 48 figures: 27 matplotlib + 21 hemocharts. Registry names match `blood test ml tests/integration --list`. |
| Documentation checks | `python scripts/check_docs.py` validates relative links, disallowed math macros, test-registry counts, version agreement, and obsolete-claim guards. |
| CI | Linux is blocking; Windows is experimental (`continue-on-error`); macOS runs weekly and manually. All jobs fetch `hemocharts` from `package.lock` and regenerate the figures. |

See [docs/TESTS.md](docs/TESTS.md) for test IDs and [docs/README.md](docs/README.md) for every guide, report, and engineering note.

## Repository layout

```text
ml/                  pure-Blood algorithm library + unit/comprehensive tests
tests/integration/   end-to-end pipeline tests (data -> split -> fit -> evaluate)
benchmarks/          Blood packages and Python/NumPy/C baselines for all nine benchmarks
charts/              Blood charts package (hemocharts renderer)
scripts/             environment, build, compare/parity harness, and matplotlib plot scripts
docs/                guides, reports, figures, notes, test registry, and backlog (start at docs/README.md)
results/tmp/         gitignored build outputs, comparison JSON, and chart input data (generated)
workspace.blood      pinned Blood workspace; package.lock pins hemocharts dependencies
```

The full directory tree, coding rules, and benchmark methodology live in [docs/PROJECT.md](docs/PROJECT.md).

## Quick start

Prerequisites: Git, Python 3.11+, `pip install -r requirements.txt`, Blood 0.0.26, and a platform toolchain (Visual Studio Build Tools + LLVM 23.1.7 on Windows; Clang 16+ on Linux; Xcode Command Line Tools on macOS 15+ arm64). Exact installation steps are in [docs/SETUP.md](docs/SETUP.md).

```powershell
# Windows (PowerShell)
. .\scripts\env.ps1
blood pkg fetch
blood check
blood test ml tests/integration
blood test ml tests/integration --engine vm
blood lint
python scripts\test_harness.py
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\compare.py mlp --runs 5
python scripts\plot_mlp.py
```

```sh
# Linux / macOS
. ./scripts/env.sh
blood pkg fetch
blood check && blood test ml tests/integration && blood test ml tests/integration --engine vm && blood lint
python scripts/test_harness.py
sh scripts/build-benchmarks.sh
python scripts/compare.py mlp --runs 5
python scripts/plot_mlp.py
```

This runs the checks and one benchmark end to end. To reproduce all nine benchmarks, their histories/sweeps, and all 48 figures, follow [docs/SETUP.md — Reproduce all benchmarks and figures](docs/SETUP.md#reproduce-all-benchmarks-and-figures).

## Documentation

Start with [docs/README.md](docs/README.md) for the complete documentation map.

**Project guides**

- [docs/PROJECT.md](docs/PROJECT.md) — charter, layout, coding rules, test policy, benchmark methodology, portability rules
- [docs/ROADMAP.md](docs/ROADMAP.md) — algorithm ladder and comparison plan
- [docs/SETUP.md](docs/SETUP.md) — installation on Windows/Linux/macOS and the full reproduction pipeline
- [docs/TESTS.md](docs/TESTS.md) — registered test inventory with IDs, levels, and guarantees
- [docs/BACKLOG.md](docs/BACKLOG.md) — deferred work, known limitations, and follow-up experiments

**Algorithm reports**

| # | Report | Algorithm | Benchmark data |
| --- | --- | --- | --- |
| 1 | [Linear regression](docs/results/linear-regression.md) | Closed form and batch gradient descent | 100k points, 200 epochs |
| 2 | [Descriptive statistics](docs/results/descriptive-statistics.md) | Mean, variance, covariance, correlation, MSE, MAE, R² | 1,024,000 deterministic points |
| 3 | [Logistic regression](docs/results/logistic-regression.md) | Binary logistic regression, Kahan gradients | 20k points, 100 epochs |
| 4 | [k-Nearest neighbours](docs/results/k-nearest-neighbors.md) | Euclidean k-NN with deterministic ties | 2,400 train / 600 queries, k sweep 1–29 |
| 5 | [k-Means](docs/results/k-means.md) | Lloyd iterations with seeded k-means++ | 12,000 points, k = 6, 36 iterations |
| 6 | [Decision tree](docs/results/decision-tree.md) | CART with exact rational Gini comparisons | 10k train / 2.5k test, depth sweep 1–10 |
| 7 | [Gaussian naive Bayes](docs/results/naive-bayes.md) | Diagonal Gaussian classes, variance floor | 200k train / 50k test, 10-floor sweep |
| 8 | [PCA](docs/results/pca.md) | Population covariance, power iteration, deflation | 100k x 4 points, 4-component sweep |
| 9 | [MLP](docs/results/mlp.md) | Two-layer sigmoid network, backpropagation, Kahan gradients | 1,000 train / 400 test, 300 epochs |

**Engineering notes**

- Environment and tooling: [Windows setup](docs/notes/2026-12-28-blood-setup-windows.md), [hemocharts and chart pipeline](docs/notes/2026-12-28-hemocharts-and-cross-language-charts.md), [Blood 0.0.26 upgrade](docs/notes/2026-12-29-blood-0.0.26-upgrade.md).
- Implementation and audit: [decision tree](docs/notes/2026-12-29-decision-tree.md), [naive Bayes](docs/notes/2026-12-29-naive-bayes.md), [PCA](docs/notes/2026-12-29-pca.md), [MLP](docs/notes/2026-12-29-mlp.md), [evaluation remediation](docs/notes/2026-12-29-evaluation-fixes.md).

**Repository and community**

- [CONTRIBUTING.md](CONTRIBUTING.md) — how to add an algorithm or report an issue
- [CHANGELOG.md](CHANGELOG.md) — version history
- [CITATION.cff](CITATION.cff) — how to cite this work
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and [SECURITY.md](SECURITY.md) — community expectations and security reporting

## Contributing

Contributions and independent reproductions are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/PROJECT.md](docs/PROJECT.md); every algorithm must meet the same definition of done, including registered tests, numerical parity, plots, and a report.

## Citation

If you use these benchmarks or results, cite the repository as described in [CITATION.cff](CITATION.cff).

## License

MIT License. See [LICENSE](LICENSE).
