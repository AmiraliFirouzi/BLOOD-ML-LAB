# AGENTS.md — working rules for coding agents

Read [docs/PROJECT.md](docs/PROJECT.md) (Persian) before changing the repo. This file is the short English version.

## What this repo is

From-scratch ML algorithms in Blood 0.0.25 (early pre-alpha) plus reproducible cross-language benchmarks. Blood is pinned by `toolchain: "0.0.25"` in `workspace.blood`; do not bump it as a side effect of another task.

## Commands (Windows, from the repo root)

```powershell
. .\scripts\env.ps1                        # Blood + LLVM + MSVC env in this PowerShell session
.\scripts\blood.cmd check                  # one-shot wrapper, same environment
.\scripts\blood.cmd test                   # native tests (needs clang through env.ps1)
.\scripts\blood.cmd test --engine vm       # VM tests, no clang
.\scripts\blood.cmd lint
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\compare.py linear_regression --runs 5
```

`blood test` exits 2 on zero matches or refused definitions; that is a failure, not "no tests".

## Layout rules

- Algorithm code: `ml/<name>.blood` + `ml/<name>_tests.blood`, namespace `ml`, no FFI, no `needs` capabilities, only `std`.
- Every public item gets a `///` doc comment; failures are explicit `fails { LocalError }` enums.
- Blood benchmark: `benchmarks/blood/<name>/{package.blood,main.blood}`, package `bench.<name>`, entry `bench.<name>.main`, depending on `ml` via `.Path { path: "../../../ml" }`, `caps: [.Stdio]`. It prints one `key=value` line containing `fit_ns`.
- Baselines: `benchmarks/python/` and `benchmarks/c/` with the same data, hyperparameters and update rule, timing only the fit.
- Persian docs live in `docs/` (results in `docs/results/<name>.md`); README has an English `README.md` and a Persian `README.fa.md`. Code and code comments are English.
- Never commit `.tools/`, `results/tmp/`, binaries, `.venv/` or caches.

## Definition of done for an algorithm

1. `blood check`, `blood test` (native **and** `--engine vm`) and `blood lint` are clean (0 findings).
2. Tests cover the normal case with an analytic answer, edge cases (empty, bad options, degenerate, overflow), and name every error variant explicitly in `catch` arms (no `_ =>` wildcard: lint warns `silent_catch`).
3. Blood benchmark + Python/NumPy and C baselines exist and agree numerically (`|diff| <= 1e-12`); `compare.py` output is written into `docs/results/<name>.md` with date, machine and versions.
4. Anything surprising about Blood (API breaks, workarounds, compiler bugs) goes into a dated `docs/notes/` file.

## Blood 0.0.25 pitfalls (learned the hard way)

- Native link on Windows needs the MSVC/UCRT libs in the environment: `scripts/env.ps1` imports `vcvars64.bat` (`LIB`, `INCLUDE`, `LIBPATH`, `WindowsSdkDir`, ...). Without it: `lld-link: error: could not open 'msvcrt.lib'`. Plain `blood check` and `blood test --engine vm` work without clang.
- `catch` arms must name the error type: `FitError.Empty => ...`; a bare `.Empty` is rejected (`unsupported_pattern`). A catch on a fallible call must produce the call's success type; wrap in `try { let _ = f()?; false } catch { ... }` to map failures to another type.
- `blood show`, `blood map --sig 'std.*'`: use them to confirm std signatures before guessing (`std.f64.is_finite`, `std.f64.abs`, `std.perf.now_ns`).
- `blood build` release needs explicit `--release`; `-o` takes the output path.
- `blood guide <topic>` is the offline reference; `blood guide list` lists topics.
