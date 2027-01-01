# Setup on a Fresh Machine

This guide explains how to install the toolchain on a fresh machine (Windows, Linux, or macOS) and verify that everything works. Pinned versions: Blood 0.0.30, LLVM 23.1.7 (clang 16+ on x86-64; clang 18+ on non-Windows AArch64, or Apple Clang 17+ on macOS arm64), Python 3.11 or newer. The optional safe Rust baselines were measured with rustc 1.101.0; `scripts/build-benchmarks.*` compiles them when `rustc` is on PATH (or in the standard rustup location loaded by `scripts/env.*`) and otherwise skips them with a message. Install Rust from <https://rustup.rs> (the toolchain lives outside this repository).

## Common prerequisites

- Git and Python 3.11 or newer.
- Python packages at exact versions: `pip install -r requirements.txt` (for the matplotlib figures and the NumPy baselines).
- Blood packages: after cloning the repository, run `blood pkg fetch` once. It verifies and downloads `hemocharts` 0.1.0 and `hemocharts.svg` pinned in `package.lock` (the workspace `charts` member depends on them). Without this step every Blood command fails with a missing provenance receipt.

## Windows (Blood support is experimental)

1. **Visual Studio Build Tools:** install Visual Studio Build Tools 2022 with the "Desktop development with C++" workload and the Windows SDK. `scripts/env.ps1` checks for `vswhere.exe` and the toolchain later.

2. **Blood compiler:** download the official installer script and the 0.0.30 archive, verify the SHA-256, and install:

   ```powershell
   $tmp = "$env:TEMP\blood-setup"; New-Item -ItemType Directory -Force $tmp | Out-Null
   curl.exe -fsSL "https://raw.githubusercontent.com/anomalyco/blood/v0.0.30/tools/install/install.ps1" -o "$tmp\install.ps1"
   curl.exe -fsSL "https://github.com/anomalyco/blood/releases/download/v0.0.30/blood-0.0.30-windows-x86_64.zip" -o "$tmp\blood-0.0.30-windows-x86_64.zip"
   curl.exe -fsSL "https://github.com/anomalyco/blood/releases/download/v0.0.30/SHA256SUMS.txt" -o "$tmp\SHA256SUMS.txt"
   powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$tmp\install.ps1" -ArchivePath "$tmp\blood-0.0.30-windows-x86_64.zip" -ChecksumsPath "$tmp\SHA256SUMS.txt"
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

- Requirements: glibc 2.27 or newer, Clang 16 or newer on x86-64 (Clang 18+ on arm64, as required by Blood 0.0.30), and on x86-64 a CPU with AVX2 (Haswell or Zen and later; for older CPUs set `BLOOD_CPU=generic`). On Ubuntu: `sudo apt-get install -y clang lld`.
- Install Blood with the official installer: `curl -fsSL https://blood-lang.org/install.sh | sh` (installs into `~/.blood/bin`), or use the manual archive `blood-0.0.30-linux-x86_64.tar.gz` together with `SHA256SUMS.txt` in `~/.local/blood`.
- Then:

  ```sh
  . ./scripts/env.sh
  blood --version
  blood pkg fetch
  blood check && blood test ml tests/integration && blood test ml tests/integration --engine vm && blood lint
  sh scripts/build-benchmarks.sh
  ```

## macOS (macOS 15 or newer on Apple Silicon)

- Requirements: Xcode Command Line Tools (`xcode-select --install`) providing Apple Clang 17+ (or upstream Clang 18+) on macOS arm64, as required by Blood 0.0.30.
- Install Blood with the official `install.sh` or the `blood-0.0.30-macos-arm64.tar.gz` archive.
- Then:

  ```sh
  . ./scripts/env.sh
  blood --version
  blood pkg fetch
  blood check && blood test ml tests/integration && blood test ml tests/integration --engine vm && blood lint
  sh scripts/build-benchmarks.sh
  ```

## Reproduce all benchmarks and figures

After installing the toolchain and Python dependencies, run the checks and one benchmark with the short sequence in [README.md](../README.md#quick-start). The complete reproduction pipeline for the ten fixed benchmarks (peak and optional Rust rows run in the same randomized/interleaved comparison JSON per benchmark), the large-input naive Bayes/PCA precision runs, the scaling, ISA-control, validation-ablation, system-metrics, and real-data studies, and all 60 base PNGs in `docs/results/figures/blood/` (61 with the Linux supplement) is below. It writes build outputs and comparison data to the gitignored `results/tmp/`. The full 20-run session takes roughly 20 minutes on the reference machine; CI uses 3 timed runs (and one scaling repeat) for quick parity checks. `scripts/system_metrics.py` reports both warm-cache and cold-cache Blood builds, and `scripts/scaling_study.py` defaults to five repeated fits per scenario/language with median `fit_ns` and raw samples stored in JSON.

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

foreach ($name in @("linear_regression","descriptive_stats","logistic_regression","k_nearest_neighbors","k_means","k_medoids","decision_tree","naive_bayes","pca","mlp")) {
  python scripts\compare.py $name --runs 20 --warmups 2
  python "scripts\plot_$name.py"
}
python scripts\compare.py naive_bayes_large --runs 20 --warmups 2
python scripts\compare.py pca_large --runs 20 --warmups 2
python scripts\check_reports.py
python scripts\test_pca_edges.py
python scripts\prepare_chart_data.py
blood run charts.main
python scripts\system_metrics.py --runs 3
python scripts\scaling_study.py --repeats 5
python scripts\ablation_kmeans.py --runs 20 --warmups 2
python scripts\isa_flags_study.py --runs 20 --warmups 2 --scaling-repeats 5
python scripts\real_data_study.py
python scripts\plot_supplement.py
```

For the separate full 20-repetition Linux session, trigger `.github/workflows/linux-benchmarks.yml`, download its `linux-full-benchmarks` artifact to `results/tmp/linux_artifact/`, and run `python scripts/plot_linux.py`; see `docs/results/linux-benchmarks.md`.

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

for name in linear_regression descriptive_stats logistic_regression k_nearest_neighbors k_means k_medoids decision_tree naive_bayes pca mlp; do
  python scripts/compare.py "$name" --runs 20 --warmups 2
  python "scripts/plot_${name}.py"
done
python scripts/compare.py naive_bayes_large --runs 20 --warmups 2
python scripts/compare.py pca_large --runs 20 --warmups 2
python scripts/check_reports.py
python scripts/test_pca_edges.py
python scripts/prepare_chart_data.py
blood run charts.main
python scripts/system_metrics.py --runs 3
python scripts/scaling_study.py --repeats 5
python scripts/ablation_kmeans.py --runs 20 --warmups 2
python scripts/isa_flags_study.py --runs 20 --warmups 2 --scaling-repeats 5
python scripts/real_data_study.py
python scripts/plot_supplement.py
```

## CI

`.github/workflows/ci.yml` runs on pushes to `main` and on pull requests: Linux is blocking and Windows (experimental in Blood 0.x) runs with `continue-on-error: true`. Each job installs the pinned Blood release with SHA-256 verification (Windows installs `install.ps1` from the pinned `v0.0.30` tag, not mutable `HEAD`), fetches the Blood packages pinned in `package.lock` (`blood pkg fetch`), runs `blood check`, the native and VM test suites, `blood lint`, and builds the benchmark binaries (including scaling, real-data, peak, and Rust when `rustc` is available). The Linux job also runs `scripts/test_harness.py`, `scripts/check_docs.py`, `scripts/test_pca_edges.py`, the ten consolidated `compare.py` runs (core + peak + Rust rows in one randomized interleaved invocation per benchmark; 3 timed runs, 0 warm-ups for CI speed), the two large-input parity runs, the matplotlib plot scripts, `real_data_study.py`, `scaling_study.py --repeats 1`, `ablation_kmeans.py`, `isa_flags_study.py` (with `--runs 3 --warmups 0 --scaling-repeats 1`; Linux x86-64 only), `system_metrics.py --runs 1`, `plot_supplement.py`, `prepare_chart_data.py`, and `blood run charts.main`. GitHub Actions are pinned to full commit SHAs. macOS checks live in a separate workflow, `.github/workflows/ci-macos.yml`, which runs weekly (Monday 06:00 UTC) and on demand (`workflow_dispatch`), because GitHub's arm64 macOS hosted runners can be unavailable for long periods; it runs the same checks and figure pipeline as Linux except the x86-64 ISA-control step. For a full 20-repetition session on a real Linux GitHub runner, the manual workflow `.github/workflows/linux-benchmarks.yml` runs all ten fixed benchmarks plus both large-input comparisons and uploads the JSONs and environment/hardware report as the `linux-full-benchmarks` artifact.

## Health checklist

- `blood --version` must print `blood 0.0.30`.
- `blood check` must print `ok: check`.
- `blood pkg fetch` must report two verified dependencies.
- `blood test ml tests/integration` and `blood test ml tests/integration --engine vm` must both pass 159 tests (the targets scope the run to project packages; bare `blood test` also runs 10 inline dependency tests from hemocharts).
- `blood lint` must report 0 findings.
- `python scripts/test_harness.py` must print `harness self-test: ok` (checks non-finite token rejection, the combined finite/relative tolerance helper, Student-t CI, randomized interleaved orders, paired bootstrap ratios, drift diagnostics, and dispersion statistics).
- `python scripts/check_docs.py` must print `docs check: ok ...` (checks relative links, disallowed math macros, test-registry counts and `blood --list` names when available, version agreement, personal-path guards, and obsolete-claim guards).
- `python scripts/test_pca_edges.py` must pass the Python/NumPy/scaling PCA edge cases and the C/Rust `--edge-check` modes (constant columns, rank deficiency, weak 4D/64D components).
- `python scripts/check_reports.py` (after the ten fixed `compare.py` runs and the two large-input runs) must report that the ten report timing tables, large-input tables, peak/Rust comparison tables, and the README summary table match `results/tmp/compare_*.json` (exact values for 20-run JSONs, schema/labels in CI's 3-run smoke mode). Optional Rust rows are skipped cleanly in the 3-run smoke mode; reproducing the committed 20-run reports and their Rust comparison tables requires a Rust toolchain (`rustc`).
- `python scripts/scaling_study.py` must print parity for every k-NN/k-means/PCA size and repetition and write `results/tmp/scaling.json` with median `fit_ns` plus raw `fit_samples_ns` for every scenario/language (default five repeats); `python scripts/ablation_kmeans.py` must report parity for Blood, C, and C-with-finite-check and write `results/tmp/ablation_kmeans.json`; `python scripts/isa_flags_study.py` (after scaling) must verify parity for the aligned x86-64-v3 C/Rust controls and write `results/tmp/isa_flags.json`; `python scripts/system_metrics.py` must report warm/incremental and cold-cache Blood compile medians; `python scripts/real_data_study.py` must verify both committed dataset SHA-256 checksums, the Blood PCA ratios against NumPy for the systematic smoke split and every seeded split, and write `results/tmp/real_data.json` with repeated-split mean ± SD/bootstrap CIs.
- The ten Python plot scripts (`plot_linear_regression.py`, `plot_descriptive_stats.py`, `plot_logistic_regression.py`, `plot_k_nearest_neighbors.py`, `plot_k_means.py`, `plot_k_medoids.py`, `plot_decision_tree.py`, `plot_naive_bayes.py`, `plot_pca.py`, and `plot_mlp.py`) must write thirty PNG files into `docs/results/figures/blood/`.
- After `python scripts/prepare_chart_data.py`, `blood run charts.main` must write twenty-three more PNG files into `docs/results/figures/blood/` (five histories, three parity charts, four sweep charts, ten runtime distributions, one summary).
- `python scripts/plot_supplement.py` must write seven supplementary PNGs (`peak_track.png`, `rust_comparison.png`, `system_metrics.png`, `scaling_knn.png`, `scaling_kmeans.png`, `scaling_pca.png`, `real_data_accuracy.png`), for 60 base PNGs in total; after downloading the `linux-full-benchmarks` artifact into `results/tmp/linux_artifact/`, `python scripts/plot_linux.py` writes `linux_summary.png` (61 PNGs total).
- The manual Linux full-session workflow `.github/workflows/linux-benchmarks.yml` must produce the `linux-full-benchmarks` artifact with 11 `compare_*.json` files and `linux_environment.txt`; the recorded run and hardware specs are summarized in `docs/results/linux-benchmarks.md`.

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
| `rustc not found; skipping optional Rust baselines` | Rust toolchain not on PATH or in the standard rustup location | Install Rust with rustup outside the repository if you need the Rust tables; Blood/C benchmarks still build |
| `prepare_chart_data.py`: `missing .../compare_<name>.json` | `compare.py` was not run for all ten benchmarks | Run `compare.py` for linear_regression, descriptive_stats, logistic_regression, k_nearest_neighbors, k_means, k_medoids, decision_tree, naive_bayes, pca, and mlp first |
| `charts.main` fails reading `results/tmp/chart_data/...` | Chart inputs were not prepared | Run `python scripts/prepare_chart_data.py` before `blood run charts.main` |
