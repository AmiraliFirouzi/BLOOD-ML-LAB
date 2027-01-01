# Linux Supplementary Benchmark Session (Full 20-Repetition Run)

**Date:** 2027-01-01 **Scope:** independent full 20-repetition comparison on a real
Linux x86-64 runner (Ubuntu 26.04.1 LTS, GitHub Actions runner) **Status:** complete;
all 159 registered tests pass natively and on the VM engine in the main suites.

## 1. Purpose and environment

All main report tables were collected on one Windows 10 laptop. This supplementary
session repeats the complete 20-repetition comparison on a Linux host so the paper and
reports include a second platform with its own hardware and toolchain record. The
session was executed by `.github/workflows/linux-benchmarks.yml` (workflow run
`53172385188`) on branch `blood-0.0.30-upgrade` at commit `55f603a` and its JSONs and
environment report were downloaded from the `linux-full-benchmarks` artifact.

| Item | Value |
| --- | --- |
| Host / provider | GitHub Actions hosted runner `GitHub Actions 1000000517`, image `ubuntu26` |
| Operating system | Ubuntu 26.04.1 LTS (Resolute Raccoon), x86_64 |
| Kernel | Linux `7.0.0-1024-azure` (Ubuntu SMP PREEMPT, x86_64) |
| CPU | AMD EPYC 9V74 80-Core Processor, 4 online logical CPUs (2 cores per socket, 2 threads per core, 1 socket) |
| Caches | L1d 64 KiB (2 instances), L1i 64 KiB (2 instances), L2 2 MiB (2 instances), L3 32 MiB (1 instance) |
| RAM / swap | 16,759,398,400 bytes (15.61 GiB) RAM, 3.00 GiB swap; virtualized (Microsoft hypervisor) |
| Blood | 0.0.30 (`#b47e811c`, store vintage `#0a10e4f8`); Windows reports use `#29ac5249` for the same pinned 0.0.30 release |
| C compiler | `clang version 21.1.8` (`clang -O3`, default x86-64 target) |
| Rust compiler | `rustc 1.100.1 (20ddd0171 2026-11-25)` (`-C opt-level=3`) |
| Python / NumPy | Python 3.11.18 / NumPy 2.4.6 |

Method: the same `scripts/compare.py` randomized/interleaved 20-repetition session
(order seed `20261230`, two untimed warm-ups), with C and Rust runtime shape parameters
hidden behind `volatile`/`std::hint::black_box` and non-inlined `fit_*` functions. Core, peak,
optional Rust, and both large-input comparisons ran in fresh invocations on the Linux
runner; every configured parity field passed the `1e-12` absolute/relative gate. The
machine, CPU model/caches, operating system, and tool versions differ from the Windows
reference laptop, so cross-platform ratios are descriptive, not a controlled A/B test.

## 2. Results

### 2.1 Nine fixed benchmarks (core rows)

All times are medians in milliseconds (20 randomized/interleaved repetitions after two
warm-ups, order seed `20261230`); slowdown ratios and full dispersion/paired statistics
are in the downloaded JSONs.

| Benchmark | Blood | C | NumPy | Python | Fastest core |
| --- | ---: | ---: | ---: | ---: | --- |
| Linear regression | 16.50 | 16.48 | 29.35 | 1559.32 | C |
| Descriptive statistics | 52.93 | 43.68 | 16.67 | 1316.75 | NumPy |
| Logistic regression | 16.67 | 13.01 | 57.44 | 649.65 | C |
| k-NN | 104.82 | 133.15 | 89.28 | 495.76 | NumPy |
| k-Means | 4.09 | 5.99 | 132.55 | 1078.46 | Blood |
| Decision tree | 10.21 | 9.68 | 75.72 | 83.82 | C |
| Naive Bayes | 0.69 | 0.66 | 4.78 | 93.28 | C |
| PCA | 1.66 | 1.63 | 6.97 | 300.17 | C |
| MLP | 19.58 | 14.03 | 55.08 | 926.73 | C |

### 2.2 Peak-track and safe-Rust rows

| Benchmark | Supplementary implementation | Median (ms) |
| --- | --- | ---: |
| k-NN | C peak (bounded heap) | 2.09 |
| k-NN | Python + NumPy peak (`argpartition`) | 29.40 |
| k-Means | Python + NumPy peak (vectorized k-means++) | 44.45 |
| k-Means | Rust safe | 7.81 |
| Decision tree | Python + NumPy peak (vectorized Gini) | 11.96 |
| PCA | Rust safe | 1.05 |
| MLP | Rust safe | 15.98 |

### 2.3 Large-input comparisons

| Workload | Blood | C | NumPy |
| --- | ---: | ---: | ---: |
| Naive Bayes large (10M train / 250k holdout) | 34.29 | 33.03 | 254.34 |
| PCA large (5M x 4) | 96.05 | 80.86 | 223.53 |

### 2.4 Timing diagnostics

| Benchmark | Max first/second-half drift | 20% warning |
| --- | ---: | --- |
| Linear regression | 0.7% | no |
| Descriptive statistics | 3.0% | no |
| Logistic regression | 3.4% | no |
| k-NN | 0.4% | no |
| k-Means | 1.1% | no |
| Decision tree | 0.3% | no |
| Naive Bayes | 2.8% | no |
| PCA | 0.5% | no |
| MLP | 1.6% | no |
| Naive Bayes large | 1.1% | no |
| PCA large | 0.3% | no |

All eleven rows stayed far below the 20% drift warning threshold in this session; the
largest drift was 3.4% in the logistic-regression Python row.

![Linux supplementary summary](figures/blood/linux_summary.png)

*Figure 1: median time of each core implementation divided by the fastest core median per
benchmark on the Linux 20-run session (log scale; `1.0` = fastest), from the downloaded
artifact JSONs (`scripts/plot_linux.py`).*

## 3. Observations

- The native ordering is workload-dependent on Linux as on Windows: C leads six fixed
  benchmarks (linear regression, logistic regression, decision tree, naive Bayes, PCA
  core, and MLP), NumPy leads descriptive statistics and k-NN, and Blood leads k-means
  (`4.09 ms` vs C `5.99 ms` and safe Rust `7.81 ms`). On PCA safe Rust is fastest overall
  (`1.05 ms` vs C `1.63 ms` and Blood `1.66 ms`); on MLP C `14.03 ms` beats Rust
  `15.98 ms` and Blood `19.58 ms`.
- The large-input naive Bayes gap is `1.04x` on Linux (`34.29 ms` Blood vs `33.03 ms` C)
  versus `1.11x` on Windows (`57.12 ms` vs `51.54 ms`); the PCA large Blood/C ratio is
  `1.19x` on Linux (`96.05` vs `80.86 ms`) versus `1.08x` on Windows (`169.22` vs
  `157.32 ms`), so these ratios are platform-sensitive.
- Linux absolute times are lower than the Windows laptop for most workloads, but the
  hardware differs (AMD EPYC 9V74 server vCPUs with different cache sizes versus a mobile
  i7-1065G7), so only within-run ratios and consistency of ordering should be compared.
- The large-input and peak/Rust parity checks passed on Linux; the same static-validation
  caveat applies to the C/Rust baselines (they mirror constant-column/rank checks but not
  Blood's full `NotFinite`/`Overflow` contracts).

## 4. Limitations

- One Linux runner instance, one VM/hypervisor, one toolchain set; shared-host frequency
  and scheduling are not controlled.
- Linux release asset reports Blood commit `#b47e811c` while the Windows release reports
  `#29ac5249`; both identify the pinned 0.0.30 release, but the exact commit difference
  is a platform/toolchain caveat.
- Only this fixed benchmark suite is repeated (the recorded run `53172385188` covers the original nine benchmarks; `.github/workflows/linux-benchmarks.yml` has since been updated to include `k_medoids` in subsequent runs); scaling, ISA-flag, and ablation studies
  remain on the Windows reference machine. No macOS full-suite 20-run session exists yet (Report 10 covers `k_medoids` on macOS).
- Artifact JSONs are not committed (consistent with the repository policy of keeping
  generated `results/tmp/` data out of Git); the workflow can regenerate them and the
  table/figure are derived from the retained artifact of run `53172385188`.

## 5. Reproducibility

```powershell
gh workflow run linux-benchmarks.yml -R AmiraliFirouzi/BLOOD-ML-LAB --ref main
gh run list -R AmiraliFirouzi/BLOOD-ML-LAB --workflow linux-benchmarks.yml
gh run download <run-id> -R AmiraliFirouzi/BLOOD-ML-LAB -n linux-full-benchmarks -D results/tmp/linux_artifact
python scripts\plot_linux.py
```
