# Environment Note: Blood 0.0.25 on Windows

Date: 2026-12-28

## Language summary from the official repository

- Blood is a general-purpose language that compiles to native code and WebAssembly; its compiler is self-hosting (written in Blood).
- The README and release notes state explicitly that the language is "early pre-alpha" and has no backward compatibility before 1.0. Cryptography and TLS are unaudited and not recommended for production.
- Windows (x86-64) support is experimental. Native builds on Windows require Clang 16 or newer, `lld-link`, Visual Studio Build Tools with the C++ workload, and the Windows SDK.
- The first public release `v0.0.19` was published on 22 December 2026 and `v0.0.25` on 27 December 2026: the language is only days old, so rapid changes are expected.
- Features highlighted in the README: incremental checks, explicit effects with `needs`, `fails`, and `provide`, ownership without lifetime annotations, structured concurrency, `@derive`, and bundled packages such as `ui`, `sql`, `http`, `csv`, `arrow`, `kmeans`, `math`, and `blas`.

## Test machine

| Item | Value |
| --- | --- |
| Operating system | Windows 10 (19045) x64 |
| CPU | Intel Core i7-1065G7, 4 physical cores / 8 threads |
| Memory | 15.7 GB |
| Build Tools | Visual Studio Build Tools 2022 (MSVC 14.43.34808) and 2026 (MSVC 14.51.36231) |
| Windows SDK | 10.0.22621.0 |
| LLVM | clang 23.1.7 (portable archive) |
| Python | 3.11.9, NumPy 2.4.6, matplotlib 3.11.2 |
| Not present initially | clang, Rust, and Go were not on PATH |

## Installation

1. **Blood compiler:** the official `tools/install/install.ps1` from the repository, together with `blood-0.0.25-windows-x86_64.zip` and `SHA256SUMS.txt` from the `v0.0.25` release. The installer verified the SHA-256 checksum, installed into `C:\Users\ASUS\AppData\Local\Programs\Blood`, and added `bin` to the user PATH. `blood --version` prints:

   ```text
   blood 0.0.25 (#02fef4fd, store vintage #e480e909)
   ```

2. **LLVM:** without administrator rights, the portable archive `clang+llvm-23.1.7-x86_64-pc-windows-msvc.tar.xz` (about 860 MB) was downloaded from the `llvm-project` releases on GitHub and unpacked into `%LOCALAPPDATA%\blood-lab\llvm\clang+llvm-23.1.7-x86_64-pc-windows-msvc`. Windows `tar.exe` stalled when it had to spawn an external xz filter; decompressing with Python's `lzma` library and then running `tar -xf` on the plain tar file worked.

3. **Environment:** `scripts/env.ps1` adds the Blood and LLVM paths to PATH, sets `BLOOD_CC` to `clang.exe`, and imports the environment variables from `vcvars64.bat` (`LIB`, `INCLUDE`, `LIBPATH`, ...).

## First health check

- A scratch `hello` project: `blood check` passed, `blood test --engine vm` passed, and after loading the environment `blood test` (native), `blood run`, `blood build`, and `blood lint` all passed.
- In this repository: `blood check` passes, all 10 `ml.linear_regression` / `tests.integration` tests pass in native and VM modes, and `blood lint` reports 0 findings.

## Language notes learned along the way

- Each `.blood` file belongs to one package; `namespace ml` runs to the end of the file or the next `namespace`. There are no imports; names use full paths (`ml.Point`, `ml.fit_closed_form`).
- A method on our own type is written `pub fn LinearRegression.predict(m: LinearRegression, x: f64) -> f64` and called as `m.predict(x)`.
- Stateful loop: `loop (epoch: u64 = 0, w: f64 = 0.0, b: f64 = 0.0) { ... continue(...) ... break ... }`. Every path must end in `continue`, `break`, or another exit.
- Failures: `fails { FitError }` in the function signature, `fail .Empty` to return a variant, `?` to propagate automatically.
- `catch` on a fallible call can only produce the call's success type. To map a failure to `bool` in tests, use the pattern `try { let _ = f()?; false } catch { FitError.Empty => true, ... }`.
- Every `catch` arm must name the error type (`FitError.Empty`), not a bare `.Empty`. Writing `_ =>` triggers the `silent_catch` lint warning, so all variants are named explicitly.
- `blood check` and `blood test --engine vm` do not need clang, but `blood test` (native), `blood run`, and `blood build` do.
- `///` doc comments, `@derive(Copy, Eq, Show)`, string interpolation `"$N"` and `"${model.w}"`, and `std.f64.is_finite`, `std.f64.abs`, `std.f64.NAN`, `std.perf.now_ns()`, and `i.to_f64()` all behaved as documented in `blood guide`.

## Problems and fixes

| Problem | Exact message | Fix |
| --- | --- | --- |
| Native link without the MSVC environment | `lld-link: error: could not open 'msvcrt.lib': no such file or directory` (also `vcruntime.lib` and `legacy_stdio_definitions.lib`) | Load the `vcvars64.bat` variables via `scripts/env.ps1` |
| Bare variant in `catch` | `unsupported_pattern: a catch arm must name its error type` | Write `FitError.Empty => ...` |
| `catch` arm type | `type_mismatch: expected ml.LinearRegression, found bool` | Wrap in `try { let _ = f()?; false } catch { ... }` |
| `_ =>` in `catch` | `lint[silent_catch]: catch-all arm drops the failure` | Name all error variants in the arms |
| Exit code 2 with no test run | `refused ... [lower] rejected emit` or zero tests | Fix the compile error or check the pattern; exit 2 means failure |
| `-o` parameter in the PowerShell wrapper | `Parameter cannot be processed because the parameter name 'o' is ambiguous` | Remove the `param` block and use `$args` in `scripts/blood-run.ps1` |
| Python benchmark divergence | output `w=nan b=nan` | Learning rate 0.05 was unstable for `x` in `[0, 100)`; the dataset moved to `[-1, 1)` with rate 0.5 |

## Standard library and packages observed

- Numeric functions in `std`: `std.f64.sqrt`, `exp`, `ln`, `pow`, `fma`, `abs`, `is_finite`, `std.f64.NAN`, and constants such as `std.f64.PI`. The vector type `std.simd.f64x4` also exists.
- Deterministic randomness: `std.rand.seeded(seed: u64) -> Rng` with methods such as `unit`, `normal`, and `range_f64`. This will be useful for k-means in later steps.
- Bundled Blood packages in the repository: `pkg/kmeans`, `pkg/math`, `pkg/blas`, `pkg/csv`, `pkg/arrow`, `pkg/parquet`, `pkg/gguf`, and more. We do not use any of them in `ml/` so the algorithms stay from scratch, but later steps will compare against `pkg/kmeans` and `pkg/blas`.

## Updates after the initial setup

- The `.tools` folder was removed from the repository to keep the project root clean. LLVM moved to `%LOCALAPPDATA%\blood-lab\llvm\clang+llvm-23.1.7-x86_64-pc-windows-msvc`, and `scripts/env.ps1` now resolves paths from `BLOOD_LLVM_BIN`, `%LOCALAPPDATA%\blood-lab\llvm`, `.tools\llvm`, `C:\Program Files\LLVM\bin`, and PATH. `scripts/env.sh` was added for Linux and macOS.
- Test tags `@tag("unit")`, `@tag("comprehensive")`, and `@tag("integration")` work, and `blood test --tag ...` runs only that level.
- `test` is a keyword in Blood and cannot be used as a variable name (`let test = ...` fails with `syntax_error`); use `holdout` or another name.
- The C baseline switched from `<windows.h>` to standard C11 `timespec_get` so it compiles unchanged on Linux and macOS.
- On a second benchmark run, median times were 34.69 ms for Blood and 32.02 ms for C; on the first run they were 29.44 ms and 29.74 ms. The report states this variance explicitly.
- An integration test was added in `tests/integration/`: 200 noisy points, 140/60 split, fit with the closed form and gradient descent, evaluation on the test slice.
- Figures are generated by `scripts/plot_linear_regression.py`, and Python dependencies are pinned in `requirements.txt`: `numpy==2.4.6` and `matplotlib==3.11.2`.

## References

- Blood repository: <https://github.com/anomalyco/blood>
- Releases: <https://github.com/anomalyco/blood/releases>
- Windows guide: `docs/windows-bootstrap.md` in that repository
- Agent guide: `skills/blood/SKILL.md` in that repository
- Website: <https://blood-lang.org>
