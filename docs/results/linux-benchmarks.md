# Linux Supplementary Benchmark Session (Full 20-Repetition Run)

**Date:** 2026-12-30 **Scope:** independent full 20-repetition comparison on a real
Linux x86-64 runner (Ubuntu 26.04.1 LTS, GitHub Actions runner) **Status:** complete;
all 144 registered tests pass natively and on the VM engine in the main suites.

## 1. Purpose and environment

All main report tables were collected on one Windows 10 laptop. This supplementary
session repeats the complete 20-repetition comparison on a Linux host so the paper and
reports include a second platform with its own hardware and toolchain record. The
session was executed by `.github/workflows/linux-benchmarks.yml` (workflow run
`52769128481`) on commit `f0bce08` and its JSONs and environment report were downloaded
from the `linux-full-benchmarks` artifact.

| Item | Value |
| --- | --- |
| Host / provider | GitHub Actions hosted runner `GitHub Actions 1000000499`, image `ubuntu26` |
| Operating system | Ubuntu 26.04.1 LTS (Resolute Raccoon), x86_64 |
| Kernel | Linux `7.0.0-1024-azure` (Ubuntu SMP PREEMPT, x86_64) |
| CPU | Intel Xeon 6973P-C, 4 online logical CPUs (2 cores per socket, 2 threads per core, 1 socket), max 2.6 GHz |
| Caches | L1d 96 KiB (2 instances), L1i 128 KiB (2 instances), L2 4 MiB (2 instances), L3 480 MiB (1 instance) |
| RAM / swap | 16,758,362,112 bytes (15.61 GiB) RAM, 3.22 GB swap; virtualized (Microsoft hypervisor) |
| Blood | 0.0.26 (`#9278c48e`, store vintage `#33f2e756`); Windows reports use `#2be6ca2d` for the same pinned 0.0.26 release |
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
| Linear regression | 10.66 | 10.45 | 32.63 | 978.80 | C |
| Descriptive statistics | 36.57 | 30.56 | 26.11 | 898.21 | NumPy |
| Logistic regression | 11.81 | 10.14 | 42.15 | 433.44 | C |
| k-NN | 94.77 | 119.85 | 69.95 | 406.10 | NumPy |
| k-Means | 4.11 | 5.31 | 108.39 | 805.26 | Blood |
| Decision tree | 9.53 | 8.60 | 69.85 | 64.01 | C |
| Naive Bayes | 1.13 | 0.65 | 4.88 | 62.29 | C |
| PCA | 1.56 | 1.23 | 5.62 | 216.86 | C |
| MLP | 16.77 | 10.04 | 46.84 | 712.95 | C |

### 2.2 Peak-track and safe-Rust rows

| Benchmark | Supplementary implementation | Median (ms) |
| --- | --- | ---: |
| k-NN | C peak (bounded heap) | 1.50 |
| k-NN | Python + NumPy peak (`argpartition`) | 17.93 |
| k-Means | Python + NumPy peak (vectorized k-means++) | 36.25 |
| k-Means | Rust safe | 6.47 |
| Decision tree | Python + NumPy peak (vectorized Gini) | 10.00 |
| PCA | Rust safe | 0.97 |
| MLP | Rust safe | 13.29 |

### 2.3 Large-input comparisons

| Workload | Blood | C | NumPy |
| --- | ---: | ---: | ---: |
| Naive Bayes large (10M train / 250k holdout) | 114.49 | 48.90 | 303.72 |
| PCA large (5M x 4) | 146.83 | 100.13 | 230.12 |

### 2.4 Timing diagnostics

| Benchmark | Max first/second-half drift | 20% warning |
| --- | ---: | --- |
| Linear regression | 1.2% | no |
| Descriptive statistics | 9.8% | no |
| Logistic regression | 0.3% | no |
| k-NN | 11.8% | no |
| k-Means | 1.5% | no |
| Decision tree | 16.6% | no |
| Naive Bayes | 31.6% | **yes** (C row; drift warning reported) |
| PCA | 12.2% | no |
| MLP | 8.3% | no |
| Naive Bayes large | 1.8% | no |
| PCA large | 4.6% | no |

The `naive_bayes` row hit the 20% drift threshold at 31.6% (the C row shifted by that
amount), so its marginal timing is flagged noisier; parity remained exact and all other
benchmarks stayed below the warning threshold.

![Linux supplementary summary](figures/blood/linux_summary.png)

*Figure 1: median time of each core implementation divided by the fastest core median per
benchmark on the Linux 20-run session (log scale; `1.0` = fastest), from the downloaded
artifact JSONs (`scripts/plot_linux.py`).*

## 3. Observations

- The native ordering is workload-dependent on Linux as on Windows: C leads most fixed
  benchmarks, NumPy leads descriptive statistics and k-NN, and Blood leads k-means
  (`4.11 ms` vs C `5.31 ms`). Safe Rust leads PCA (`0.97 ms` vs C `1.23 ms` and Blood
  `1.56 ms`); on k-means Blood `4.11 ms` beats C `5.31 ms` and Rust `6.47 ms`, while on
  MLP C `10.04 ms` beats Rust `13.29 ms` and Blood `16.77 ms`. The large-input naive Bayes
  gap is wider on Linux (`114.49 ms` Blood vs `48.90 ms` C, `2.34x`) than on Windows
  (`63.76 ms` vs `61.66 ms`, `1.03x`), so that ratio is platform-sensitive.
- Linux absolute times are lower than the Windows laptop for most workloads, but the
  hardware differs (Xeon 6973P-C server vCPUs with large caches versus a mobile
  i7-1065G7), so only within-run ratios and consistency of ordering should be compared.
- The large-input and peak/Rust parity checks passed on Linux; the same static-validation
  caveat applies to the C/Rust baselines (they mirror constant-column/rank checks but not
  Blood's full `NotFinite`/`Overflow` contracts).

## 4. Limitations

- One Linux runner instance, one VM/hypervisor, one toolchain set; shared-host frequency
  and scheduling are not controlled. The naive-Bayes drift warning above is retained.
- Linux release asset reports Blood commit `#9278c48e` while the Windows release reports
  `#2be6ca2d`; both identify the pinned 0.0.26 release, but the exact commit difference
  is a platform/toolchain caveat.
- Only this fixed benchmark suite is repeated; scaling, ISA-flag, and ablation studies
  remain on the Windows reference machine. No macOS 20-run session exists yet.
- Artifact JSONs are not committed (consistent with the repository policy of keeping
  generated `results/tmp/` data out of Git); the workflow can regenerate them and the
  table/figure are derived from the retained artifact of run `52769128481`.

## 5. Reproducibility

```powershell
gh workflow run linux-benchmarks.yml -R AmiraliFirouzi/BLOOD-ML-LAB --ref main
gh run list -R AmiraliFirouzi/BLOOD-ML-LAB --workflow linux-benchmarks.yml
gh run download <run-id> -R AmiraliFirouzi/BLOOD-ML-LAB -n linux-full-benchmarks -D results/tmp/linux_artifact
python scripts\plot_linux.py
```
