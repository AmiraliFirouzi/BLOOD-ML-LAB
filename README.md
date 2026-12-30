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

**Benchmark setup.** Each benchmark runs its core, peak-track, and optional safe-Rust implementations together in one randomized/interleaved invocation with 20 timed repetitions after two untimed warm-ups on Windows 10 (19045) x64, Intel Core i7-1065G7 (4 cores / 8 threads), 15.7 GB RAM, with Blood 0.0.26 (`--release`), clang 23.1.7 (`-O3`), Python 3.11.9, and NumPy 2.4.6. Only the fit region is timed (or the 600-query batch for k-NN). Implementation order is recorded per repetition together with a first-half/second-half drift diagnostic; slowdowns in the core comparison tables are relative to the fastest core implementation for that benchmark (JSON `slowdown` and paired fields use the fastest implementation overall, including peak/Rust rows), and per-report tables include Q1/Q3/IQR, standard deviation, Student-t 95% CI of the mean, paired bootstrap ratio/difference intervals, and drift diagnostics.

| # | Algorithm | Blood | C (`-O3`) | NumPy | Python | Parity | Report |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| 1 | Linear regression, batch gradient descent (100k x 200 epochs) | 24.9 ms (1.00x) | 25.0 ms (1.00x) | 295.3 ms (11.85x) | 1938.8 ms (77.78x) | 3 fields identical | [Report 1](docs/results/linear-regression.md) |
| 2 | Descriptive statistics and regression metrics (8 quantities, 1,024,000 points) | 85.8 ms (1.48x) | 65.8 ms (1.14x) | 57.8 ms (1.00x) | 1703.2 ms (29.47x) | 8 fields within `2.8e-17` | [Report 2](docs/results/descriptive-statistics.md) |
| 3 | Binary logistic regression (2 features, 20k x 100 epochs) | 24.0 ms (1.04x) | 23.2 ms (1.00x) | 93.2 ms (4.02x) | 1011.2 ms (43.65x) | 5 fields within `4.4e-16` | [Report 3](docs/results/logistic-regression.md) |
| 4 | k-nearest neighbours (2,400 train / 600 queries, k = 5) | 149.7 ms (1.57x) | 207.9 ms (2.18x) | 95.6 ms (1.00x) | 728.3 ms (7.62x) | `accuracy`, `predicted_true` identical | [Report 4](docs/results/k-nearest-neighbors.md) |
| 5 | k-means clustering (12,000 points, k = 6, 36 Lloyd iterations) | 7.8 ms (1.00x) | 9.0 ms (1.15x) | 146.0 ms (18.64x) | 1615.5 ms (206.28x) | 14 fields and 36 history values identical | [Report 5](docs/results/k-means.md) |
| 6 | Decision tree, CART with Gini impurity (10,000 train / 2,500 test, depth 6, leaf 5) | 14.6 ms (1.03x) | 14.2 ms (1.00x) | 95.8 ms (6.75x) | 134.2 ms (9.46x) | 8 fields identical; 10 depth rows identical | [Report 6](docs/results/decision-tree.md) |
| 7 | Gaussian naive Bayes (200k train / 50k test, variance floor `1e-6`) | 1.3 ms (1.00x) | 1.3 ms (1.01x) | 9.9 ms (7.84x) | 137.8 ms (108.63x) | 16 fields identical; 10 floor rows within `1.1e-16` | [Report 7](docs/results/naive-bayes.md) |
| 8 | PCA with power iteration (100k x 4, 2 components) | 2.4 ms (1.10x) | 2.2 ms (1.00x) | 5.7 ms (2.57x) | 419.9 ms (189.27x) | 28 fields within `8.9e-16`; 4-component sweep within `2.3e-16` | [Report 8](docs/results/pca.md) |
| 9 | Two-layer MLP with backpropagation (1,000 train / 400 test, 4 hidden, 300 epochs) | 28.3 ms (1.27x) | 22.4 ms (1.00x) | 70.4 ms (3.15x) | 1389.0 ms (62.12x) | 22 fields within `2.7e-15`; 301 history points within `6.7e-16` | [Report 9](docs/results/mlp.md) |

**What stands out**

- **Native speed:** Across the nine randomized/interleaved core tables, Blood/C ratios span linear `1.00x`, descriptive `1.30x`, logistic `1.04x`, kNN `0.72x` (Blood faster), k-means `0.87x` (Blood faster), decision tree `1.03x`, naive Bayes `0.99x`, PCA `1.10x`, and MLP `1.27x`. Blood is fastest on k-means (`7.83 ms`, ahead of C `9.04 ms` and Rust `10.13 ms` with runtime shape parameters aligned), linear regression, and naive Bayes; k-NN is `1.57x` NumPy exact (`66.6x` slower than bounded-heap C peak `2.25 ms`; NumPy `argpartition` is `28.93 ms`). Safe Rust leads PCA (`1.43 ms` vs C `2.22 ms` and Blood `2.43 ms`) and sits between C and Blood on MLP (`27.54` vs `22.36` and `28.32 ms`), so bounds checking alone does not explain the workload-specific ordering; the [system analysis](docs/results/system-analysis.md) documents validation checks, an explicit k-means check ablation, ISA-aligned C/Rust controls, and codegen.
- **Vectorization trade-off:** The fastest core implementation depends on the workload (linear: Blood `24.9 ms`; descriptive: NumPy `57.8 ms`; logistic: C `23.2 ms`; kNN: NumPy `95.6 ms`; k-means: Blood `7.8 ms`; decision tree: C `14.2 ms`; naive Bayes: Blood `1.3 ms`; PCA: C `2.2 ms`; MLP: C `22.4 ms`). NumPy core slowdowns range from `1.00x` to `18.64x` of the fastest core median, while pure Python is `7.62x–206.28x` slower with its largest gap on k-means. Vectorized NumPy in the [peak track](docs/results/peak-track.md) brings k-means to `85.05 ms` (`9.41x` C) and CART to `13.88 ms` (fastest row overall, `0.95x` Blood).
- **Parity and scope:** Every reported output field agrees within `1e-12` across Blood, C, NumPy, and Python; histories and sweeps are checked at every point. Differences of a few percent in timing are noise, not a language ranking. The [real-data study](docs/results/real-data.md) adds a two-PC Blood pipeline pilot on WDBC and Ionosphere (CC BY 4.0; 10 seeded stratified splits), and the [scaling study](docs/results/scaling.md) tracks k-NN, k-means, and PCA across `n` and `d`.

![Cross-algorithm benchmark summary](docs/results/figures/blood/benchmark_summary.png)

*Median time of each implementation divided by the fastest median in that benchmark (log scale; `1.0` = fastest), rendered in Blood with hemocharts. Loss/sweep histories, per-step parity, and run-to-run timing distributions are in the individual reports.*

## Verification at a glance

| Check | Result |
| --- | --- |
| Tests | **144 registered tests**: 95 unit, 40 comprehensive, 9 integration. All pass natively and on the VM engine (`--engine vm`); `blood lint` reports 0 findings. |
| Numerical parity | Every fixed-benchmark field agrees across Blood, C, Python, and NumPy within `1e-12`; each report records its observed spread and parity fields, and peak/large-input rows are checked under the same gate. Histories, sweeps, and discrete predictions agree at every checked point. |
| Parity harness | `python scripts/test_harness.py` verifies rejection of non-finite tokens, the relative/absolute tolerance gate, Student-t CIs, interleaved orders, paired bootstrap intervals, drift diagnostics, and dispersion statistics; CI runs it with the full pipeline. |
| Supplementary studies | Randomized/interleaved 20-run tables with Student-t CIs, paired bootstrap intervals, and drift diagnostics; large-input naive Bayes/PCA; peak baselines; safe Rust; warm/cold compile and system/codegen metrics; ISA-aligned and k-means validation ablation controls; 5-run scaling medians; two real CC BY 4.0 tabular datasets; and a full Linux supplementary session are reported in [docs/README.md](docs/README.md). |
| Figures and registry | 56 figures: 27 matplotlib report figures + 21 hemocharts figures + 7 supplementary figures + 1 Linux-supplement figure. Registry names match `blood test ml tests/integration --list`. |
| Documentation checks | `python scripts/check_docs.py` validates relative links, disallowed math macros, test-registry counts and `blood --list` names, version agreement, personal paths, and obsolete-claim guards; `scripts/check_reports.py` checks report/README timing tables and paired/drift provenance against the comparison JSONs. |
| CI | Linux is blocking; Windows is experimental (`continue-on-error`); macOS runs weekly and manually. All jobs fetch `hemocharts` from `package.lock`; Linux and macOS run the full comparison, study, and figure pipelines (Linux additionally runs the x86-64 ISA-flag control), while Windows runs checks, tests, lint, and the benchmark build. A manual `linux-benchmarks.yml` workflow runs a full 20-repetition Linux session and uploads JSON/environment artifacts. |

See [docs/TESTS.md](docs/TESTS.md) for test IDs and [docs/README.md](docs/README.md) for every guide, report, and engineering note.

## Repository layout

```text
ml/                  pure-Blood algorithm library + unit/comprehensive tests
tests/integration/   end-to-end pipeline tests (data -> split -> fit -> evaluate)
benchmarks/          Blood packages and Python/NumPy/C/Rust baselines, peak track, scaling, and real-data pipeline
charts/              Blood charts package (hemocharts renderer)
datasets/            committed CC BY 4.0 WDBC and Ionosphere CSVs with provenance and license notes
scripts/             environment, build, compare/parity/statistics harness, scaling/system/real-data drivers, and plot scripts
docs/                guides, reports (including supplementary studies), figures, notes, test registry, and backlog (start at docs/README.md)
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
python scripts\compare.py mlp --runs 20 --warmups 2
python scripts\plot_mlp.py
```

```sh
# Linux / macOS
. ./scripts/env.sh
blood pkg fetch
blood check && blood test ml tests/integration && blood test ml tests/integration --engine vm && blood lint
python scripts/test_harness.py
sh scripts/build-benchmarks.sh
python scripts/compare.py mlp --runs 20 --warmups 2
python scripts/plot_mlp.py
```

This runs the checks and one benchmark end to end. To reproduce all nine benchmarks, their histories/sweeps, the peak/Rust/system/scaling/real-data and ISA/ablation studies, and all 55 base figures (56 with the Linux supplement), follow [docs/SETUP.md — Reproduce all benchmarks and figures](docs/SETUP.md#reproduce-all-benchmarks-and-figures).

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

**Supplementary studies**

| Report | Focus |
| --- | --- |
| [Peak track](docs/results/peak-track.md) | Exact-parity vs idiomatic/optimized baselines (bounded-heap C k-NN, `argpartition` NumPy k-NN, vectorized k-means++ and CART scoring) |
| [Rust comparison](docs/results/rust-comparison.md) | Safe Rust vs C vs Blood on k-means, PCA, and MLP (default bounds checks, no `unsafe`) |
| [System analysis](docs/results/system-analysis.md) | Warm/cold compile time, binary size, peak RSS, LLVM IR/assembly evidence, ISA-aligned controls, k-means validation ablation |
| [Scaling study](docs/results/scaling.md) | k-NN, k-means, PCA across `n` and feature dimension `d`, five-run medians, cache/working-set levels, ISA control |
| [Real-data study](docs/results/real-data.md) | CC BY 4.0 WDBC and Ionosphere pipelines with PCA verified against NumPy eigenvalues |
| [Linux supplementary session](docs/results/linux-benchmarks.md) | Full 20-repetition Linux session with hardware/toolchain details and drift disclosure |

**Engineering notes**

- Environment and tooling: [Windows setup](docs/notes/2026-12-28-blood-setup-windows.md), [hemocharts and chart pipeline](docs/notes/2026-12-28-hemocharts-and-cross-language-charts.md), [Blood 0.0.26 upgrade](docs/notes/2026-12-29-blood-0.0.26-upgrade.md).
- Implementation and audit: [decision tree](docs/notes/2026-12-29-decision-tree.md), [naive Bayes](docs/notes/2026-12-29-naive-bayes.md), [PCA](docs/notes/2026-12-29-pca.md), [MLP](docs/notes/2026-12-29-mlp.md), [evaluation remediation](docs/notes/2026-12-29-evaluation-fixes.md), [reviewer-response additions](docs/notes/2026-12-30-reviewer-response.md), [Revision 2 remediation](docs/notes/2026-12-30-revision2-fixes.md), [Revision 3 remediation](docs/notes/2026-12-30-revision3-evaluator.md).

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
