# Linux Supplementary Benchmark Session (Full 20-Repetition Run)

**Date:** 2026-12-31 **Scope:** independent full 20-repetition comparison on a real
Linux x86-64 runner (Ubuntu 26.04.1 LTS, GitHub Actions runner) **Status:** complete;
all 144 registered tests pass natively and on the VM engine in the main suites.

## 1. Purpose and environment

All main report tables were collected on one Windows 10 laptop. This supplementary
session repeats the complete 20-repetition comparison on a Linux host so the paper and
reports include a second platform with its own hardware and toolchain record. The
session was executed by `.github/workflows/linux-benchmarks.yml` (workflow run
`52934293147`) on branch `blood-0.0.28-upgrade` at commit `9c7d6fe` and its JSONs and
environment report were downloaded from the `linux-full-benchmarks` artifact.

| Item | Value |
| --- | --- |
| Host / provider | GitHub Actions hosted runner `GitHub Actions 1000000511`, image `ubuntu26` |
| Operating system | Ubuntu 26.04.1 LTS (Resolute Raccoon), x86_64 |
| Kernel | Linux `7.0.0-1021-aws` (Ubuntu SMP PREEMPT, x86_64) |
| CPU | Intel Xeon 6975P-C, 4 online logical CPUs (2 cores per socket, 2 threads per core, 1 socket) |
| Caches | L1d 96 KiB (2 instances), L1i 128 KiB (2 instances), L2 4 MiB (2 instances), L3 480 MiB (1 instance) |
| RAM / swap | 16,463,364,096 bytes (15.33 GiB) RAM, 3.00 GiB swap; virtualized (KVM) |
| Blood | 0.0.28 (`#de7e0ab5`, store vintage `#b6a0044a`); Windows reports use `#905363dd` for the same pinned 0.0.28 release |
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
| Linear regression | 11.46 | 11.16 | 33.68 | 1060.30 | C |
| Descriptive statistics | 40.04 | 32.29 | 26.25 | 916.94 | NumPy |
| Logistic regression | 12.82 | 11.00 | 42.09 | 469.94 | C |
| k-NN | 122.86 | 128.84 | 73.37 | 429.62 | NumPy |
| k-Means | 9.91 | 5.73 | 115.48 | 866.97 | C |
| Decision tree | 11.84 | 9.26 | 67.62 | 69.10 | C |
| Naive Bayes | 1.41 | 0.82 | 5.34 | 67.15 | C |
| PCA | 4.29 | 1.43 | 6.12 | 234.08 | C |
| MLP | 17.53 | 11.04 | 46.24 | 735.34 | C |

### 2.2 Peak-track and safe-Rust rows

| Benchmark | Supplementary implementation | Median (ms) |
| --- | --- | ---: |
| k-NN | C peak (bounded heap) | 1.61 |
| k-NN | Python + NumPy peak (`argpartition`) | 17.68 |
| k-Means | Python + NumPy peak (vectorized k-means++) | 37.87 |
| k-Means | Rust safe | 6.97 |
| Decision tree | Python + NumPy peak (vectorized Gini) | 10.31 |
| PCA | Rust safe | 1.01 |
| MLP | Rust safe | 14.28 |

### 2.3 Large-input comparisons

| Workload | Blood | C | NumPy |
| --- | ---: | ---: | ---: |
| Naive Bayes large (10M train / 250k holdout) | 104.76 | 49.82 | 333.93 |
| PCA large (5M x 4) | 253.67 | 102.99 | 237.50 |

### 2.4 Timing diagnostics

| Benchmark | Max first/second-half drift | 20% warning |
| --- | ---: | --- |
| Linear regression | 1.1% | no |
| Descriptive statistics | 8.7% | no |
| Logistic regression | 0.4% | no |
| k-NN | 2.7% | no |
| k-Means | 0.4% | no |
| Decision tree | 0.6% | no |
| Naive Bayes | 9.1% | no |
| PCA | 11.5% | no |
| MLP | 0.7% | no |
| Naive Bayes large | 1.1% | no |
| PCA large | 3.6% | no |

All eleven rows stayed below the 20% drift warning threshold in this session; the
largest drift was 11.5% in the PCA safe-Rust row, and the Naive Bayes C row was 9.1%
(previously 31.6% in the 0.0.26 session).

![Linux supplementary summary](figures/blood/linux_summary.png)

*Figure 1: median time of each core implementation divided by the fastest core median per
benchmark on the Linux 20-run session (log scale; `1.0` = fastest), from the downloaded
artifact JSONs (`scripts/plot_linux.py`).*

## 3. Observations

- The native ordering is workload-dependent on Linux as on Windows: C leads seven fixed
  benchmarks, NumPy leads descriptive statistics and k-NN, and Blood's 0.0.28 slowdown
  leaves it behind C on k-means (`9.91 ms` vs C `5.73 ms`; safe Rust `6.97 ms`) and PCA
  (`4.29 ms` vs C `1.43 ms`; safe Rust `1.01 ms`). On MLP C `11.04 ms` beats Rust
  `14.28 ms` and Blood `17.53 ms`. On k-NN Blood `122.86 ms` is faster than C exact
  `128.84 ms`, while NumPy exact `73.37 ms` and C peak `1.61 ms` lead.
- The large-input naive Bayes gap is wider on Linux (`104.76 ms` Blood vs `49.82 ms` C,
  `2.10x`) than on Windows (`54.52 ms` vs `50.94 ms`, `1.07x`); the PCA large Blood/C
  ratio is `2.46x` on Linux versus `3.21x` on Windows, so these ratios are
  platform-sensitive.
- Linux absolute times are lower than the Windows laptop for most workloads, but the
  hardware differs (Xeon 6975P-C server vCPUs with large caches versus a mobile
  i7-1065G7), so only within-run ratios and consistency of ordering should be compared.
- The large-input and peak/Rust parity checks passed on Linux; the same static-validation
  caveat applies to the C/Rust baselines (they mirror constant-column/rank checks but not
  Blood's full `NotFinite`/`Overflow` contracts).

## 4. Limitations

- One Linux runner instance, one VM/hypervisor, one toolchain set; shared-host frequency
  and scheduling are not controlled.
- Linux release asset reports Blood commit `#de7e0ab5` while the Windows release reports
  `#905363dd`; both identify the pinned 0.0.28 release, but the exact commit difference
  is a platform/toolchain caveat.
- Only this fixed benchmark suite is repeated; scaling, ISA-flag, and ablation studies
  remain on the Windows reference machine. No macOS 20-run session exists yet.
- Artifact JSONs are not committed (consistent with the repository policy of keeping
  generated `results/tmp/` data out of Git); the workflow can regenerate them and the
  table/figure are derived from the retained artifact of run `52934293147`.

## 5. Reproducibility

```powershell
gh workflow run linux-benchmarks.yml -R AmiraliFirouzi/BLOOD-ML-LAB --ref main
gh run list -R AmiraliFirouzi/BLOOD-ML-LAB --workflow linux-benchmarks.yml
gh run download <run-id> -R AmiraliFirouzi/BLOOD-ML-LAB -n linux-full-benchmarks -D results/tmp/linux_artifact
python scripts\plot_linux.py
```
