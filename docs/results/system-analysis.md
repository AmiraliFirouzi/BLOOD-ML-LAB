# System Analysis: Compile Time, Memory, and Code Generation

**Date:** 2026-12-30 **Scope:** compile time, executable size, peak resident memory, and
disassembly/IR evidence for the three workloads where Blood trails C (`k-means`, `PCA`,
`MLP`) **Status:** complete; all 143 registered tests pass natively and on the VM engine,
and `python scripts/check_docs.py` passes.

## 1. Questions

The initial paper reports Blood/C ratios of `2.13x` (k-means), `1.83x` (PCA), and `1.39x`
(MLP) and attributes the gap partly to bounds checks and generic loops. This study replaces
that conjecture with measurements:

1. How do Blood, C, and safe Rust compare in compile time, executable size, and peak RSS?
2. What do the generated loops actually contain (bounds checks, finite/overflow validation,
   vector width, FMA, extra passes)?
3. Does a memory-safe peer language with default bounds checks (`rustc`, safe Rust) show
   the same slowdown as Blood?

## 2. Method

- Toolchains: Blood 0.0.26 (`#2be6ca2d`), clang 23.1.7, rustc 1.101.0
  (`4fe83d837 2026-12-22`), Python 3.11.9, NumPy 2.4.6.
- Machine: Windows 10 (19045) x64, Intel Core i7-1065G7 (4 cores / 8 threads), 15.7 GB RAM,
  WMI cache report 2,048 KB L2 total (512 KB per core) and 8,192 KB L3.
- Compile time: one untimed warm-up followed by three timed fresh compiler invocations
  per language/workload; median wall time is reported (`scripts/system_metrics.py --runs 3`).
  Blood uses `blood build bench.<name>.main --release`; C uses `clang -O3`; Rust uses
  `rustc -C opt-level=3`.
- Binary size: bytes of the resulting executable.
- Peak RSS: maximum resident set of the whole benchmark process (dataset construction,
  timed fit, and post-fit evaluation included; the timed region is only the fit). On Windows
  the process is polled through `GetProcessMemoryInfo`; on POSIX a fresh
  `RUSAGE_CHILDREN` wrapper is used.
- Code generation: Blood `--emit ir` shards were compiled with the exact flags recorded in
  the build manifest (`-O3 -march=x86-64-v3 -ffp-contract=off ...`); C and Rust were
  compiled to assembly with their benchmark flags (`clang -O3 -S`, `rustc -C opt-level=3
  --emit asm`). Functions were extracted by symbol and inspected with `llvm-objdump`,
  `llvm-nm`, and the assembly text. Disassembly counts below are static counts of
  instructions/call sites in the hot function, not dynamic execution counts.

## 3. Compile time, binary size, and peak RSS

| Workload | Language | Compile median (ms) | Binary (KB) | Peak RSS (MB) |
| --- | --- | ---: | ---: | ---: |
| k-means | Blood | 638.2 | 172 | 3.64 |
| k-means | C | 287.0 | 150 | 3.23 |
| k-means | Rust | 550.8 | 174 | 3.48 |
| PCA | Blood | 629.4 | 174 | 6.01 |
| PCA | C | 297.7 | 151 | 5.70 |
| PCA | Rust | 572.5 | 172 | 6.02 |
| MLP | Blood | 626.2 | 188 | 3.48 |
| MLP | C | 326.6 | 162 | 3.14 |
| MLP | Rust | 553.7 | 172 | 3.46 |
| k-means | Python + NumPy | - | - | 28.34 |
| k-means | Python | - | - | 11.43 |
| PCA | Python + NumPy | - | - | 36.06 |
| PCA | Python | - | - | 26.61 |
| MLP | Python + NumPy | - | - | 23.66 |
| MLP | Python | - | - | 9.75 |
| naive Bayes large (10M train) | Blood / C / NumPy | - | - | 237.55 / 237.26 / 818.86 |
| PCA large (5M x 4) | Blood / C / NumPy | - | - | 155.55 / 155.24 / 633.43 |

Blood's compile time is about `2.1x` C's and `1.13x` Rust's; its executable is about
`15-16%` larger than C's (Rust's is `6-16%` larger than C's). Native peak RSS is essentially
identical across Blood, C, and Rust on the fixed-size workloads. On the larger inputs the
two native implementations again match (within `0.4 MB`), while NumPy's process peak is
`3.4x` (naive Bayes) and `4.1x` (PCA) the native peak because of the interpreter plus
full-array temporaries; this includes data generation outside the timed fit region.

![Compile time and peak RSS](figures/blood/system_metrics.png)

*Figure 1: left, median fresh compile time (3 timed runs after one warm-up); right, whole-process peak RSS on a logarithmic axis (`scripts/plot_supplement.py`).*

## 4. What is inside the Blood hot functions

### 4.1 Compiler flags

The Blood IR manifest records that the backend invokes clang with

```text
-O3 -march=x86-64-v3 -ffp-contract=off -Wno-override-module ...
```

The C baseline is compiled with plain `clang -O3` (default x86-64 target) and safe Rust with
`rustc -C opt-level=3` (default x86-64 target). Blood therefore enables AVX2/BMI/FMA-capable
code generation while disabling floating-point contraction; the C and Rust baselines do
not enable a wider vector target. Despite the wider Blood target, its hot functions have
zero `vfmadd` instructions (`-ffp-contract=off` prevents contraction), and most packed
operations are 128-bit VEX (`xmm`) sequences. Blood's loops are not uniformly scalar, but
vector width and contraction do not explain the gap on their own.

### 4.2 k-means: validation inside the inner loop

Blood's `ml/k_means.blood` calls `row_squared_distance` for every point-centroid pair and
that helper ends with

```blood
if !std.f64.is_finite(d) { fail .Overflow }
```

so the timed fit performs a finite/overflow check per distance (`n * k` per Lloyd iteration
times 36 iterations on the benchmark; roughly 2.6 million checks). The generated
`fit_kmeans` assembly contains 13 `bzhiq` mask/check instructions, 25
`__blood_trap_bounds` call sites, and 4 `__blood_trap_integer_overflow` call sites across
3,168 assembly lines; the C `fit_kmeans` has 1,214 assembly lines and no trap calls, and does
no per-distance validation. Safe Rust's `fit_kmeans` is 2,497 assembly lines with 13 cold
`panic_bounds_check` sites, yet its median time is within noise of C (see the
[Rust comparison](rust-comparison.md)); bounds checks alone clearly do not reproduce
Blood's `~2x` gap on this workload, while the explicit Blood finite checks and residual
bounds traps in indexed loops are concrete additional costs.

### 4.3 PCA: extra passes before the covariance

On `fit_pca`, Blood performs, before covariance accumulation:

1. a full `NotFinite` scan of all `n * d` inputs (`for x in data { if !is_finite(x) ... }`);
2. a per-column constant-column scan (`n * d` strided reads);
3. the Kahan mean pass;
4. the Kahan covariance pass over the upper triangle.

The C and Rust baselines do only steps 3 and 4 (two passes). Blood therefore adds two
extra scans over the data (a finiteness check and a column-wise constant check) before
the same mean/covariance work, before any bounds/validation overhead in the power
iteration. Blood's `fit_pca` assembly has 2,232 lines, 46 `bzhiq` checks, 10 bounds-trap
call sites, and no FMA. This extra work is a deliberate library contract (exact
constant-column detection and explicit failure variants), not simply an optimizer
deficiency; the fair comparison should state that the current C/Rust baselines do not
implement those validations.

### 4.4 MLP: per-sample finite checks and repeated model validation

`mlp_gradient` checks finiteness of sample features, each of the four hidden preactivations,
and the output logit for every training sample in every epoch (`300 * 1,000` samples), and
`mlp_gradient` calls `mlp_validate(m)` each epoch. On the benchmark that is roughly
1.2 million explicit finiteness checks in the hidden loop plus the update checks. The
compiled Blood `mlp_gradient` contains 10 `bzhiq` checks and 11 bounds-trap call sites;
C has no bounds/validation checks in the gradient body, and safe Rust has one cold
`panic_bounds_check` site (both have 10 `exp` calls). The MLP gap is the smallest of the
three because `exp` dominates both sides.

## 5. Interpretation and limits

- **Not a complete explanation:** memory safety/default bounds checking. Safe Rust matches
  C on k-means and MLP in the paired runs; on PCA safe Rust (`2.81 ms`) trails C
  (`1.66 ms`) but still beats Blood (`3.78 ms`) — see
  [`rust-comparison.md`](rust-comparison.md). Default bounds checks alone do not force
  Blood's `1.8x–2.0x` gaps on k-means/PCA or its `1.5x` gap on MLP, although generic
  indexed loops still impose some cost in Rust's small-`d` PCA loops.
- **Supported by source and assembly:** (i) Blood's explicit `is_finite`/overflow checks
  embedded in hot loops and repeated model/input validation; (ii) extra full passes in
  PCA (input validation and constant-column scan); (iii) residual bounds traps in indexed
  loops; (iv) lack of FMA contraction and modest loop vectorization despite the
  `x86-64-v3` target; (v) algorithm-level choices in some benchmarks (k-NN sorts every
  neighbour instead of partial selection; see [`peak-track.md`](peak-track.md)).
- **Not measured:** an ablation that compiles a validation-free Blood variant (the
  library's public API deliberately checks inputs and errors), dynamic instruction counts
  per loop, or other compilers/architectures. The relative share of each cause is
  therefore not quantified beyond the static evidence and the Rust comparison.
- One machine (Windows, i7-1065G7); compile times include process startup; NumPy RSS is
  dominated by interpreter and full-array temporaries and is not a claim about minimal
  NumPy memory use.

## 6. Reproducibility

```powershell
. .\scripts\env.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\system_metrics.py --runs 3
python scripts\plot_supplement.py

# IR / assembly inspection (example: k-means)
blood build bench.k_means.main --release --emit ir -o results\tmp\sys\k_means_blood.ll
clang -O3 -march=x86-64-v3 -ffp-contract=off -Wno-override-module -S -x ir `
  results\tmp\sys\k_means_blood.ll\0022-shard_0.ll -o results\tmp\sys\k_means_blood_ir.s
clang -O3 -S -o results\tmp\sys\k_means_c.s benchmarks\c\k_means.c
rustc -C opt-level=3 --emit asm -o results\tmp\sys\k_means_rust.s benchmarks\rust\k_means.rs
```

The same commands with `pca` and `mlp` produce the other assembly files; `results/tmp/` is
gitignored. `scripts/system_metrics.py` writes `results/tmp/system_metrics.json`, which
`scripts/plot_supplement.py` reads for Figure 1.
