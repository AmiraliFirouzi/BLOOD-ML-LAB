# Setup on a Fresh Machine

This guide explains how to install the toolchain on a fresh machine (Windows, Linux, or macOS) and verify that everything works. Pinned versions: Blood 0.0.26, LLVM 23.1.7 (any clang 16 or newer is sufficient), Python 3.11 or newer.

## Common prerequisites

- Git and Python 3.11 or newer.
- Python packages at exact versions: `pip install -r requirements.txt` (for the matplotlib figures and the NumPy baselines).
- Blood packages: after cloning the repository, run `blood pkg fetch` once. It verifies and downloads `hemocharts` 0.1.0 and `hemocharts.svg` pinned in `package.lock` (the workspace `charts` member depends on them). Without this step every Blood command fails with a missing provenance receipt.

## Windows (Blood support is experimental)

1. **Visual Studio Build Tools:** install Visual Studio Build Tools 2022 with the "Desktop development with C++" workload and the Windows SDK. `scripts/env.ps1` checks for `vswhere.exe` and the toolchain later.

2. **Blood compiler:** download the official installer script and the 0.0.26 archive, verify the SHA-256, and install:

   ```powershell
   $tmp = "$env:TEMP\blood-setup"; New-Item -ItemType Directory -Force $tmp | Out-Null
   curl.exe -fsSL "https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.ps1" -o "$tmp\install.ps1"
   curl.exe -fsSL "https://github.com/anomalyco/blood/releases/download/v0.0.26/blood-0.0.26-windows-x86_64.zip" -o "$tmp\blood-0.0.26-windows-x86_64.zip"
   curl.exe -fsSL "https://github.com/anomalyco/blood/releases/download/v0.0.26/SHA256SUMS.txt" -o "$tmp\SHA256SUMS.txt"
   powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$tmp\install.ps1" -ArchivePath "$tmp\blood-0.0.26-windows-x86_64.zip" -ChecksumsPath "$tmp\SHA256SUMS.txt"
   ```

   The installer verifies the checksum first, installs Blood under `%LOCALAPPDATA%\Programs\Blood`, and adds `bin` to the user PATH. Open a new terminal and run `blood --version`.

3. **LLVM archive:** download the portable archive `clang+llvm-23.1.7-x86_64-pc-windows-msvc.tar.xz` from the `llvm-project` releases on GitHub and extract it under `%LOCALAPPDATA%\blood-lab\llvm\` so that this file exists:

   ```text
   %LOCALAPPDATA%\blood-lab\llvm\clang+llvm-23.1.7-x86_64-pc-windows-msvc\bin\clang.exe
   ```

   If Windows `tar.exe` fails to handle xz, extract with 7-Zip, or decompress with Python first and then run `tar -xf`:

   ```powershell
   python -c "import lzma,shutil; i=lzma.open(r'C:\path\llvm-23.1.7.tar.xz','rb'); o=open(r'C:\path\llvm-23.1.7.tar','wb'); shutil.copyfileobj(i,o,1<<23); o.close(); i.close()"
   tar -xf C:\path\llvm-23.1.7.tar -C "$env:LOCALAPPDATA\blood-lab\llvm"
   ```

   If LLVM lives elsewhere, set `BLOOD_LLVM_BIN` to its `bin` directory. `scripts/env.ps1` searches in this order: `BLOOD_LLVM_BIN`, `%LOCALAPPDATA%\blood-lab\llvm`, `.tools\llvm` inside the repository, `C:\Program Files\LLVM\bin`, and finally `clang.exe` on PATH.

4. **Verify:**

   ```powershell
   . .\scripts\env.ps1
   blood --version
   blood pkg fetch
   blood check
   blood test ml tests/integration
   blood test ml tests/integration --engine vm
   blood lint
   ```

## Linux (x86-64-v3 or arm64)

- Requirements: glibc 2.27 or newer, Clang 16 or newer, and on x86-64 a CPU with AVX2 (Haswell or Zen and later; for older CPUs set `BLOOD_CPU=generic`). On Ubuntu: `sudo apt-get install -y clang lld`.
- Install Blood with the official installer: `curl -fsSL https://blood-lang.org/install.sh | sh` (installs into `~/.blood/bin`), or use the manual archive `blood-0.0.26-linux-x86_64.tar.gz` together with `SHA256SUMS.txt` in `~/.local/blood`.
- Then:

  ```sh
  . ./scripts/env.sh
  blood --version
  blood pkg fetch
  blood check && blood test ml tests/integration && blood test ml tests/integration --engine vm && blood lint
  sh scripts/build-benchmarks.sh
  ```

## macOS (macOS 15 or newer on Apple Silicon)

- Requirements: Xcode Command Line Tools (`xcode-select --install`).
- Install Blood with the official `install.sh` or the `blood-0.0.26-macos-arm64.tar.gz` archive.
- Then:

  ```sh
  . ./scripts/env.sh
  blood --version
  blood pkg fetch
  blood check && blood test ml tests/integration && blood test ml tests/integration --engine vm && blood lint
  sh scripts/build-benchmarks.sh
  ```

## Reproduce all benchmarks and figures

After installing the toolchain and Python dependencies, run the checks and one benchmark with the short sequence in [README.md](../README.md#quick-start). The complete reproduction pipeline for all nine benchmarks is below. It writes build outputs and comparison data to the gitignored `results/tmp/`, then regenerates all 48 PNGs in `docs/results/figures/blood/`.

### Windows (PowerShell)

```powershell
. .\scripts\env.ps1
blood pkg fetch
blood check
blood test ml tests/integration
blood test ml tests/integration --engine vm
blood lint
python scripts\test_harness.py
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

### Linux / macOS

```sh
. ./scripts/env.sh
blood pkg fetch
blood check
blood test ml tests/integration
blood test ml tests/integration --engine vm
blood lint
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

## CI

`.github/workflows/ci.yml` runs on pushes to `main` and on pull requests: Linux is blocking and Windows (experimental in Blood 0.x) runs with `continue-on-error: true`. Each job installs the pinned Blood release with SHA-256 verification, fetches the Blood packages pinned in `package.lock` (`blood pkg fetch`), runs `blood check`, the native and VM test suites, `blood lint`, and builds the benchmark binaries. The Linux job also runs `scripts/test_harness.py`, `scripts/check_docs.py`, every `compare.py`, the matplotlib plot scripts, `prepare_chart_data.py`, and `blood run charts.main`. GitHub Actions are pinned to full commit SHAs. macOS checks live in a separate workflow, `.github/workflows/ci-macos.yml`, which runs weekly (Monday 06:00 UTC) and on demand (`workflow_dispatch`), because GitHub's arm64 macOS hosted runners can be unavailable for long periods; it runs the same checks and figure pipeline as Linux.

## Health checklist

- `blood --version` must print `blood 0.0.26`.
- `blood check` must print `ok: check`.
- `blood pkg fetch` must report two verified dependencies.
- `blood test ml tests/integration` and `blood test ml tests/integration --engine vm` must both pass 143 tests (the targets scope the run to project packages; bare `blood test` also runs 10 inline dependency tests from hemocharts).
- `blood lint` must report 0 findings.
- `python scripts/test_harness.py` must print `harness self-test: ok` (checks non-finite token rejection and the finite/relative parity tolerance helper).
- `python scripts/check_docs.py` must print `docs check: ok ...` (checks relative links, disallowed math macros, test-registry counts, version agreement, and obsolete-claim guards).
- The nine Python plot scripts (`plot_linear_regression.py`, `plot_descriptive_stats.py`, `plot_logistic_regression.py`, `plot_k_nearest_neighbors.py`, `plot_k_means.py`, `plot_decision_tree.py`, `plot_naive_bayes.py`, `plot_pca.py`, and `plot_mlp.py`) must write twenty-seven PNG files into `docs/results/figures/blood/`.
- After `python scripts/prepare_chart_data.py`, `blood run charts.main` must write twenty-one more PNG files into `docs/results/figures/blood/` (four histories, three parity charts, four sweep charts, nine runtime distributions, one summary), for 48 PNGs in total.

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `lld-link: error: could not open 'msvcrt.lib'` | MSVC variables missing from the environment | Load `scripts/env.ps1` (it imports `vcvars64.bat`) |
| `clang.exe not found` | LLVM not installed or not found | Install LLVM in the documented path or set `BLOOD_LLVM_BIN` |
| `blood: command not found` | Stale session PATH | Open a new terminal or load `env.ps1` / `env.sh` |
| `blood test` exits with code 2 | A test was refused or none matched | Read the error; it is usually a compile error or a wrong pattern |
| `tar.exe: Can't initialize filter; unable to run program "xz"` | Windows `tar` has no xz helper | Use 7-Zip or the Python decompression method above |
| `ModuleNotFoundError: numpy` or `matplotlib` | Python dependencies missing | `pip install -r requirements.txt` |
| `package.lock: hemocharts ... missing or invalid package provenance receipt` | Blood packages were never fetched on this machine | `blood pkg fetch` |
| `prepare_chart_data.py`: `missing .../compare_<name>.json` | `compare.py` was not run for all nine benchmarks | Run `compare.py` for linear_regression, descriptive_stats, logistic_regression, k_nearest_neighbors, k_means, decision_tree, naive_bayes, pca, and mlp first |
| `charts.main` fails reading `results/tmp/chart_data/...` | Chart inputs were not prepared | Run `python scripts/prepare_chart_data.py` before `blood run charts.main` |
