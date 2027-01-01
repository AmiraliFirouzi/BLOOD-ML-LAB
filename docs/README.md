# Documentation Guide

This directory holds the public documentation for BLOOD ML LAB: project rules, setup and reproduction steps, the test registry, algorithm reports, figures, and dated engineering notes. Public documentation is English.

## Start here

| Document | What it covers |
| --- | --- |
| [PROJECT.md](PROJECT.md) | Charter, registered decisions, repository layout, coding and test rules, benchmark methodology, documentation standards, version-pinning policy, decision log |
| [ROADMAP.md](ROADMAP.md) | Algorithm ladder, comparison plan, and later experiments |
| [SETUP.md](SETUP.md) | Fresh-machine installation for Windows/Linux/macOS, full reproduction pipeline, CI overview, health checklist, troubleshooting |
| [TESTS.md](TESTS.md) | Complete test registry: ID, exact test name, level, and guarantee for all 159 tests |
| [BACKLOG.md](BACKLOG.md) | Living register of deferred work, known limitations, and follow-up experiments |
| [CONTRIBUTING.md](../CONTRIBUTING.md) | How to add an algorithm, test, benchmark, or report; reporting issues |
| [CHANGELOG.md](../CHANGELOG.md) | Version history |

## Algorithm reports

Each report follows the same structure: problem, mathematics, Blood implementation, verification, benchmark protocol, results, figures, discussion, limitations, reproducibility commands, and references.

| # | Report | Algorithm | Benchmark focus |
| --- | --- | --- | --- |
| 1 | [Linear regression](results/linear-regression.md) | Closed-form OLS (centered two-pass Kahan) and batch gradient descent | 100k points, 200 epochs |
| 2 | [Descriptive statistics and metrics](results/descriptive-statistics.md) | Mean, variance, covariance, correlation, MSE, MAE, R² | 1,024,000 deterministic points |
| 3 | [Binary logistic regression](results/logistic-regression.md) | Sigmoid model, cross-entropy, Kahan gradients, full-batch descent | 20k points, 100 epochs |
| 4 | [k-Nearest neighbours](results/k-nearest-neighbors.md) | Squared Euclidean distance, deterministic tie rules, k sweep | 2,400 train / 600 queries, k = 1–29 |
| 5 | [k-Means clustering](results/k-means.md) | Lloyd iterations, seeded k-means++, empty-cluster repair | 12,000 points, k = 6, 36 iterations |
| 6 | [Decision tree](results/decision-tree.md) | CART with Gini impurity, exact rational split comparison | 10k train / 2.5k test, depth 1–10 |
| 7 | [Gaussian naive Bayes](results/naive-bayes.md) | Diagonal class-conditional Gaussians, variance floor, log-space posterior | 200k train / 50k test, 10 floors |
| 8 | [PCA](results/pca.md) | Population covariance, power iteration, double Gram-Schmidt, Hotelling deflation | 100k x 4 points, 4-component sweep |
| 9 | [Two-layer MLP](results/mlp.md) | Sigmoid hidden layer, softplus cross-entropy, backpropagation, Kahan gradients | 1,000 train / 400 test, 300 epochs |
| 10 | [k-Medoids clustering](results/k-medoids.md) | PAM SWAP and Alternate, BUILD/Heuristic/k-medoids++/Random, multi-metric and precomputed distances | 600 points, k = 6, 10 PAM iterations |

All report figures live in [results/figures/blood/](results/figures/blood/).

## Supplementary studies

| Report | Focus | Key evidence |
| --- | --- | --- |
| [Peak track](results/peak-track.md) | Idiomatic/optimized baselines vs exact-parity baselines | C bounded-heap k-NN, NumPy `argpartition` k-NN, vectorized k-means++ and CART Gini scoring, same accuracy/tree outputs |
| [Rust comparison](results/rust-comparison.md) | Safe Rust (`rustc -C opt-level=3`) vs C and Blood | Same three workloads (k-means, PCA, MLP) with runtime-shape-aligned C/Rust `fit_*` functions, default bounds checks, parity gate |
| [System analysis](results/system-analysis.md) | Warm/cold compile time, binary size, peak RSS, LLVM IR/assembly, ISA and validation controls | Blood validation checks, extra PCA passes, bounds traps, `-ffp-contract=off`, aligned `x86-64-v3` C/Rust controls, k-means finite-check ablation, no `unsafe` in Rust |
| [Scaling study](results/scaling.md) | k-NN, k-means, PCA across `n` and `d` | Five-run medians per scenario/language with raw samples, cache/working-set crossing, ISA-aligned `d=256` control, algorithm-level k-NN gap |
| [Real-data study](results/real-data.md) | WDBC and Ionosphere (CC BY 4.0) | Blood two-PC pipeline pilot; systematic smoke split plus 10 seeded stratified 75/25 splits with mean ± SD and bootstrap CIs; PCA verified against NumPy eigenvalues; checksum provenance in [datasets/README.md](../datasets/README.md) |
| [Linux supplementary session](results/linux-benchmarks.md) | Full 20-repetition comparison on Ubuntu 26.04.1 / AMD EPYC 9V74 (Blood 0.0.30; recorded run covers the original nine benchmarks, `linux-benchmarks.yml` updated for ten) | Hardware/toolchain record, core/peak/Rust/large medians, drift diagnostics (all rows below the 20% threshold) |

## Engineering notes

Dated notes record environment details, Blood behavior and pitfalls, implementation decisions, and remediation work.

| Date | Note | Topic |
| --- | --- | --- |
| 2026-12-28 | [Blood setup on Windows](notes/2026-12-28-blood-setup-windows.md) | Toolchain discovery, Windows-specific setup notes, Blood 0.0.25 behavior |
| 2026-12-28 | [Hemocharts and cross-language charts](notes/2026-12-28-hemocharts-and-cross-language-charts.md) | Chart pipeline, pinned hemocharts dependency, chart rendering constraints |
| 2026-12-29 | [Blood 0.0.26 upgrade](notes/2026-12-29-blood-0.0.26-upgrade.md) | Dedicated upgrade record, checksum verification, verification results |
| 2026-12-30 | [Blood 0.0.28 upgrade](notes/2026-12-30-blood-0.0.28-upgrade.md) | Dedicated upgrade from 0.0.26 through 0.0.27/0.0.28, checksum verification, migration review, verification results |
| 2027-01-01 | [Blood 0.0.30 upgrade](notes/2027-01-01-blood-0.0.30-upgrade.md) | Upgrade from 0.0.28 through 0.0.29/0.0.30, migration review, performance recovery verification |
| 2026-12-29 | [Decision tree](notes/2026-12-29-decision-tree.md) | Exact rational scoring, recursive enum, Blood implementation notes |
| 2026-12-29 | [Naive Bayes](notes/2026-12-29-naive-bayes.md) | Kahan moments, variance floor, log-space stability, parity notes |
| 2026-12-29 | [PCA](notes/2026-12-29-pca.md) | Power iteration, deflation, deterministic signs, sweep parity |
| 2026-12-29 | [MLP](notes/2026-12-29-mlp.md) | Softplus tail, VM step budget, seed handling, backpropagation |
| 2026-12-29 | [Evaluation remediation](notes/2026-12-29-evaluation-fixes.md) | Exact constants, PCA rank checks, hash overflow, log tails, parity guards, model validation |
| 2026-12-30 | [Reviewer-response additions](notes/2026-12-30-reviewer-response.md) | 20-run protocol, peak/Rust baselines, system/codegen findings, scaling, real datasets |
| 2026-12-30 | [Revision 2 remediation](notes/2026-12-30-revision2-fixes.md) | PCA Frobenius rank criterion, interleaved timing harness with t-CI/paired bootstrap/drift diagnostics, repeated seeded real-data splits, dataset checksums, CI/report consistency |
| 2026-12-30 | [Revision 3 remediation](notes/2026-12-30-revision3-evaluator.md) | Runtime-shape alignment in C/Rust, warm vs cold Blood compile cache, dynamic labels, ISA controls, k-means check ablation, five-run scaling medians, Linux full session |

## Figures and benchmark artifacts

- Algorithm and data figures are drawn by `scripts/plot_<name>.py` using matplotlib; supplementary peak, Rust, system, scaling, and real-data figures are drawn by `scripts/plot_supplement.py`, and the Linux session summary by `scripts/plot_linux.py` from downloaded workflow artifacts.
- Cross-language histories, parity charts, sweeps, runtime distributions, and the summary chart are rendered in Blood by the `charts` package with hemocharts.
- Sixty-one figures in total live in `docs/results/figures/blood/` (30 matplotlib report figures, 23 hemocharts figures, 7 supplementary figures, 1 Linux supplement).
- Generated benchmark binaries, `compare.py` JSON files, and chart input data live in the gitignored `results/tmp/` directory.
- Every result report contains its own reproducibility block; the complete cross-benchmark pipeline is in [SETUP.md](SETUP.md#reproduce-all-benchmarks-and-figures).

## Documentation checks

Run `python scripts/check_docs.py` after editing docs. It checks relative links and image targets, disallowed `\operatorname` macros, test-registry summary counts and report counts, version agreement across `ml/package.blood`, `CITATION.cff`, and the top `CHANGELOG.md` entry, and guards against known obsolete claims. CI runs it on Linux and macOS.

## Reading order

1. **New to the project:** [README.md](../README.md) → [PROJECT.md](PROJECT.md) → [ROADMAP.md](ROADMAP.md).
2. **Setting up or reproducing:** [SETUP.md](SETUP.md) → reports of interest.
3. **Checking correctness:** [TESTS.md](TESTS.md) and the verification section of each report.
4. **Planning the next step:** [ROADMAP.md](ROADMAP.md) and [BACKLOG.md](BACKLOG.md).
