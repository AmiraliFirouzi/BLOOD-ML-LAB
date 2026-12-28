# Blood ML Lab

From-scratch machine-learning algorithms in [Blood](https://github.com/anomalyco/blood) (early pre-alpha), with honest, reproducible comparisons against Python, NumPy and C.

> **Status:** exploratory. Blood is early pre-alpha (`0.0.25`, December 2026): syntax and APIs change without notice and Windows support is experimental. Everything here is pinned to the compiler version in `workspace.blood`.

**Persian readers:** [README.fa.md](README.fa.md)

## Why this repo exists

Blood is a new native-compiling language (ownership without lifetime annotations, explicit effects, first-party `std` and packages). Nobody knows yet how it feels for data science and numerical code. This repo finds out in public: one small algorithm at a time, tested, benchmarked against other languages, with the friction written down.

## Results so far

Machine: Intel Core i7-1065G7 (4C/8T), 15.7 GB RAM, Windows 10 (19045), 2026-12-28. Timed region only (the fit), 5 runs, median.

| # | Algorithm | Blood | C (`-O3`) | Python + NumPy | Python | Parity | Report |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| 1 | Linear regression, batch gradient descent (100k points x 200 epochs) | 29.4 ms (1.0x) | 29.7 ms (1.0x) | 478.3 ms (16.2x) | 2252.8 ms (76.5x) | bit-identical `w`, `b`, `mse` | [docs/results/linear-regression.md](docs/results/linear-regression.md) |

## Layout

```text
workspace.blood        pinned Blood workspace (members: ml, benchmarks/blood/*)
ml/                    Blood library package `ml`: one <algorithm>.blood + <algorithm>_tests.blood
benchmarks/blood/      one workspace member per Blood benchmark binary (bench.<name>)
benchmarks/python/     pure-Python and NumPy baselines
benchmarks/c/          C baselines
scripts/               env.ps1 / blood.cmd wrapper, build-benchmarks.ps1, compare.py
docs/                  PROJECT.md (rules), ROADMAP.md, notes/, results/
.tools/                gitignored local toolchains (LLVM 23.1.7, reference checkout, smoke)
results/tmp/           gitignored benchmark binaries
```

## Quick start (Windows)

Prerequisites: Windows 10/11 x64, Visual Studio Build Tools (C++ x64 workload + Windows SDK), Blood 0.0.25 installed per-user with the official installer, LLVM 23.1.7 unpacked under `.tools/llvm/`. Full install log: [docs/notes/2026-12-28-blood-setup-windows.md](docs/notes/2026-12-28-blood-setup-windows.md).

```powershell
# Option A: load the toolchain into this PowerShell session once
. .\scripts\env.ps1
blood check
blood test                 # native tests through clang
blood test --engine vm     # VM tests, no clang needed
blood lint

# Option B: one-shot wrapper (loads the same environment per call)
.\scripts\blood.cmd test

# Build and compare the linear-regression benchmark
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\compare.py linear_regression --runs 5
```

## Docs

- [docs/PROJECT.md](docs/PROJECT.md) — project rules, structure and benchmark methodology (Persian)
- [docs/ROADMAP.md](docs/ROADMAP.md) — algorithm ladder and comparison plan (Persian)
- [docs/notes/2026-12-28-blood-setup-windows.md](docs/notes/2026-12-28-blood-setup-windows.md) — install log, syntax notes and gotchas (Persian)
- [docs/results/linear-regression.md](docs/results/linear-regression.md) — first report (Persian)
- [AGENTS.md](AGENTS.md) — working rules for coding agents (English)

## License

Not chosen yet; MIT is the suggestion. Open decisions are listed at the end of [docs/PROJECT.md](docs/PROJECT.md).
