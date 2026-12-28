# Blood ML Lab

From-scratch machine-learning algorithms in [Blood](https://github.com/anomalyco/blood) (early pre-alpha), with honest, reproducible comparisons against Python, NumPy and C.

> **Status:** exploratory. Blood is early pre-alpha (`0.0.25`, December 2026): syntax and APIs change without notice and Windows support is experimental. Everything here is pinned to the compiler version in `workspace.blood`.

**Persian readers:** [README.fa.md](README.fa.md)

## Why this repo exists

Blood is a new native-compiling language (ownership without lifetime annotations, explicit effects, first-party `std` and packages). Nobody knows yet how it feels for data science and numerical code. This repo finds out in public: one small algorithm at a time, tested, benchmarked against other languages, plotted, with the friction written down.

## Results so far

Machine: Intel Core i7-1065G7 (4C/8T), 15.7 GB RAM, Windows 10 (19045), 2026-12-28. Timed region only (the fit), 5 runs, median.

| # | Algorithm | Blood | C (`-O3`) | Python + NumPy | Python | Parity | Report |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| 1 | Linear regression, batch gradient descent (100k points x 200 epochs) | 34.7 ms (1.1x) | 32.0 ms (1.0x) | 471.2 ms (14.7x) | 2315.3 ms (72.3x) | identical `w`, `b`, `mse` | [docs/results/linear-regression.md](docs/results/linear-regression.md) |

Run-to-run variance is a few percent: in the previous run on the same machine Blood and C were level (29.4 ms vs 29.7 ms). Treat them as "same class", not a precise ranking.

![MSE per epoch](docs/results/figures/linear_regression_loss.png)

## Tests

10 tests, all registered in [docs/TESTS.md](docs/TESTS.md): 6 `@tag("unit")`, 3 `@tag("comprehensive")`, and 1 `@tag("integration")` (noisy 140/60 train/test pipeline). All pass native and `--engine vm`; `blood lint` reports 0 findings.

## Layout

```text
workspace.blood        pinned Blood workspace (members: ml, benchmarks/blood/*, tests/integration)
requirements.txt       pinned Python deps for plots and baselines (numpy, matplotlib)
ml/                    Blood library package `ml`: <algorithm>.blood + <algorithm>_tests.blood
tests/integration/     end-to-end pipeline tests (data -> train/test split -> fit -> evaluate)
benchmarks/blood/      one workspace member per Blood benchmark binary (bench.<name>)
benchmarks/python/     pure-Python and NumPy baselines
benchmarks/c/          portable C11 baselines
scripts/               env.ps1/env.sh/blood.cmd, build-benchmarks.*, compare.py, plot_*.py
docs/                  PROJECT.md (rules), ROADMAP.md, SETUP.md, TESTS.md, HANDOFF.md, notes/, results/
.github/workflows/     CI for Linux, macOS and Windows (experimental)
results/tmp/           gitignored benchmark binaries and compare JSON
```

Toolchains live outside the repo: Blood under `%LOCALAPPDATA%\Programs\Blood` (Windows) or `~/.local/blood` (Linux/macOS); LLVM under `%LOCALAPPDATA%\blood-lab\llvm` or wherever `BLOOD_LLVM_BIN` points. Full guide: [docs/SETUP.md](docs/SETUP.md).

## Quick start (Windows)

Prerequisites: Windows 10/11 x64, Visual Studio Build Tools (C++ x64 workload + Windows SDK), Blood 0.0.25 installed per-user with the official installer, LLVM 23.1.7, and `pip install -r requirements.txt`.

```powershell
. .\scripts\env.ps1
blood check
blood test                 # native tests through clang
blood test --engine vm     # VM tests, no clang needed
blood lint

.\scripts\blood.cmd test   # one-shot wrapper, same environment

powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\compare.py linear_regression --runs 5
python scripts\plot_linear_regression.py
```

On Linux/macOS use `. ./scripts/env.sh`, `sh scripts/build-benchmarks.sh` and the same Python commands.

## Docs

- [docs/PROJECT.md](docs/PROJECT.md) — project rules, structure, test policy and benchmark methodology (Persian)
- [docs/HANDOFF.md](docs/HANDOFF.md) — live project state for continuing in a new chat (Persian)
- [docs/TESTS.md](docs/TESTS.md) — registered test inventory with IDs and levels (Persian)
- [docs/SETUP.md](docs/SETUP.md) — fresh-machine setup on Windows, Linux and macOS (Persian)
- [docs/ROADMAP.md](docs/ROADMAP.md) — algorithm ladder and comparison plan (Persian)
- [docs/notes/2026-12-28-blood-setup-windows.md](docs/notes/2026-12-28-blood-setup-windows.md) — install log, syntax notes and gotchas (Persian)
- [docs/results/linear-regression.md](docs/results/linear-regression.md) — first report with plots (Persian)
- [AGENTS.md](AGENTS.md) — working rules for coding agents (English)

## License

Not chosen yet; MIT is the suggestion. Open decisions are listed at the end of [docs/PROJECT.md](docs/PROJECT.md).
