# System Analysis: Compile Time, Memory, Code Generation, ISA Controls, and Validation Cost

**Date:** 2026-12-30 **Scope:** compile time, executable size, peak resident memory,
disassembly/IR evidence, ISA-flag controls, and a validation-cost ablation for the three
small-`d` native workloads (`k-means`, `PCA`, `MLP`) **Status:** complete; all 144 registered tests pass natively and on the VM engine, and `python scripts/check_docs.py` passes.

## 1. Questions

The initial report recorded Blood/C ratios of `2.13x` (k-means), `1.83x` (PCA), and
`1.39x` (MLP) and attributed the gap partly to bounds checks and generic loops. After the
Revision 3 runtime-shape alignment of the C and Rust baselines, the ordering changed:
Blood is fastest on k-means, C leads MLP, and safe Rust leads PCA. This study replaces
conjecture with measurements:

1. How do Blood, C, and safe Rust compare in warm and cold compile time, executable size,
   and peak RSS?
2. What do the generated loops actually contain (bounds checks, finite/overflow validation,
   vector width, FMA, extra passes)?
3. Does a memory-safe peer language with default bounds checks (`rustc`, safe Rust) show
   the same ordering as Blood?
4. How much of the remaining ordering is explained by ISA flags (`-march=x86-64-v3`) or
   explicit validation checks?

## 2. Method

- Toolchains: Blood 0.0.26 (`#2be6ca2d`), clang 23.1.7, rustc 1.101.0
  (`4fe83d837 2026-12-22`), Python 3.11.9, NumPy 2.4.6.
- Machine: Windows 10 (19045) x64, Intel Core i7-1065G7 (4 cores / 8 threads), 15.7 GB RAM,
  WMI cache report 2,048 KB L2 total (512 KB per core) and 8,192 KB L3.
- Compile time: one untimed warm-up followed by three timed fresh compiler invocations
  per language/workload (`scripts/system_metrics.py --runs 3`). **Blood build caching:**
  repeated `blood build` invocations reuse `%LOCALAPPDATA%\blood\cache` (warm cache about
  0.45-0.46 s); to measure true clean-cache builds, each cold sample is run with a fresh
  external `BLOOD_CACHE_DIR` (`tempfile.mkdtemp` outside the checkout). Both warm/incremental
  and cold-cache medians are reported separately. C (`clang -O3`) and Rust
  (`rustc -C opt-level=3`) have no persistent object cache, so their fresh compiler-process
  times are identical for both columns. Blood uses `blood build bench.<name>.main
  --release`; C uses `clang -O3`; Rust uses `rustc -C opt-level=3`.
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
- Fixed-benchmark timings: main reports use 20 randomized/interleaved repetitions after two
  warm-ups (order seed `20261230`). The C and Rust benchmark `fit_*` functions are
  non-inlined and receive their shape parameters (`n`, `dims`, `k`, `hidden`, `epochs`)
  through run-time values hidden with `volatile`/`std::hint::black_box` so all three
  languages see equivalent run-time dimensions.
- ISA controls: `scripts/isa_flags_study.py` recompiles C with
  `-O3 -march=x86-64-v3 -ffp-contract=off` and Rust with
  `-C opt-level=3 -C target-cpu=x86-64-v3`, then runs 20 randomized/interleaved
  repetitions after two warm-ups against default C/Rust and Blood for k-means, PCA, and
  MLP. For scaling PCA `d=256`, it uses the 5-run scaling medians and an aligned C scaling
  binary.
- Validation-cost ablation: `scripts/ablation_kmeans.py` compiles
  `benchmarks/c/k_means.c` with `-DKMEANS_FINITE_CHECK`, which inserts the same
  `if (!isfinite(d))` check as Blood's `row_squared_distance` inside C's `row_d2`, and runs
  20 randomized/interleaved repetitions of Blood, default C, and checked C in one session.

## 3. Compile time, binary size, and peak RSS

| Workload | Language | Compile warm median (ms) | Compile cold-cache median (ms) | Binary (KB) | Peak RSS (MB) |
| --- | --- | ---: | ---: | ---: | ---: |
| k-means | Blood | 462.4 | 14165.5 | 172 | 3.51 |
| k-means | C | 241.9 | 241.9 | 150 | 3.22 |
| k-means | Rust | 524.4 | 524.4 | 175 | 3.46 |
| PCA | Blood | 460.7 | 14310.2 | 174 | 5.99 |
| PCA | C | 302.1 | 302.1 | 158 | 5.71 |
| PCA | Rust | 614.7 | 614.7 | 182 | 6.02 |
| MLP | Blood | 450.1 | 14673.2 | 188 | 3.47 |
| MLP | C | 263.6 | 263.6 | 165 | 3.14 |
| MLP | Rust | 521.9 | 521.9 | 176 | 3.44 |
| k-means | Python + NumPy | - | - | - | 28.02 |
| k-means | Python | - | - | - | 11.50 |
| PCA | Python + NumPy | - | - | - | 36.23 |
| PCA | Python | - | - | - | 27.98 |
| MLP | Python + NumPy | - | - | - | 23.79 |
| MLP | Python | - | - | - | 9.74 |
| naive Bayes large (10M train) | Blood / C / NumPy | - | - | - | 237.53 / 237.25 / 818.93 |
| PCA large (5M x 4) | Blood / C / NumPy | - | - | - | 155.55 / 155.24 / 633.43 |

With Blood's build cache warm, its compile time is about `1.5-1.9x` C's and about
`0.75-0.88x` Rust's (Blood compiles faster than Rust on this host in incremental builds).
With a fresh empty cache for every invocation, Blood's clean-cache build takes about
`14.2-14.7 s`, roughly `47-59x` C's fresh compiler time and `23-28x` Rust's; the cached
build is therefore a build-system property, not a fair like-for-like clean-build number.
Blood's executable is about `10-15%` larger than C's (Rust's is `7-17%` larger than C's).
Native peak RSS is essentially identical across Blood, C, and Rust on the fixed-size
workloads (largest spread `0.33 MB`). On the larger inputs the two native implementations
again match (within `0.31 MB`), while NumPy's process peak is `3.4x` (naive Bayes) and
`4.1x` (PCA) the native peak because of the interpreter plus full-array temporaries; this
includes data generation outside the timed fit region.

![Compile time and peak RSS](figures/blood/system_metrics.png)

*Figure 1: left, median fresh compile time; Blood bars are labelled `(warm cache)` (3 timed runs after one warm-up; cold-cache Blood values are in the table above); right, whole-process peak RSS on a logarithmic axis (`scripts/plot_supplement.py`).*

## 4. What is inside the Blood hot functions

### 4.1 Compiler flags

The Blood IR manifest records that the backend invokes clang with

```text
-O3 -march=x86-64-v3 -ffp-contract=off -Wno-override-module ...
```

The default C baseline is compiled with plain `clang -O3` (default x86-64 target) and
default safe Rust with `rustc -C opt-level=3` (default x86-64 target). Blood therefore
enables AVX2/BMI/FMA-capable code generation while disabling floating-point contraction;
the default C and Rust baselines do not enable a wider vector target. Despite the wider
Blood target, its hot functions have zero `vfmadd` instructions (`-ffp-contract=off`
prevents contraction), and most packed operations are 128-bit VEX (`xmm`) sequences.
Section 5 reports aligned-ISA controls to separate this target difference from language
codegen.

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
3,168 assembly lines; the C baseline has no trap calls and does no per-distance validation,
and safe Rust's `fit_kmeans` has cold `panic_bounds_check` sites. With runtime shape
parameters hidden from the compiler in C and Rust, Blood is fastest on this workload
(`7.83 ms` vs C `9.04 ms` and Rust `10.13 ms` in the main session); thus this workload no
longer has a Blood/C gap to explain. Section 5.2 quantifies the cost of inserting the same
finiteness check into C.

### 4.3 PCA: extra passes before the covariance

On `fit_pca`, Blood performs, before covariance accumulation:

1. a full `NotFinite` scan of all `n * d` inputs (`for x in data { if !is_finite(x) ... }`);
2. a per-column constant-column scan (`n * d` strided reads);
3. the Kahan mean pass;
4. the Kahan covariance pass over the upper triangle.

The C and Rust baselines now mirror step 2 (constant-column detection) and the residual
Frobenius/eigenvalue rank rules, but they omit the full `NotFinite` scan and checked
`Overflow` error paths. All three implementations therefore perform the constant-column
scan plus mean/covariance passes, while Blood adds one extra full finite scan before the
same numerical work and checked arithmetic in the power iteration. Blood's `fit_pca`
assembly has 2,275 lines, 47 `bzhiq` checks, 10 bounds-trap call sites, 1 integer-overflow
trap call site, and no FMA (counts refreshed after the Revision 2 Frobenius rank-criterion
edit). In the Revision 3 main session, core PCA medians are Rust `1.43 ms`, C `2.22 ms`,
and Blood `2.43 ms` (`1.09x` C), and at 5M x 4 the values are Blood `137.11 ms`, C
`114.69 ms` (`1.20x`), and NumPy `253.07 ms`; the extra contract work is visible but no
longer explains a large gap.

### 4.4 MLP: per-sample finite checks and repeated model validation

`mlp_gradient` checks finiteness of sample features, each of the four hidden preactivations,
and the output logit for every training sample in every epoch (`300 * 1,000` samples), and
`mlp_gradient` calls `mlp_validate(m)` each epoch. On the benchmark that is roughly
1.2 million explicit finiteness checks in the hidden loop plus the update checks. The
compiled Blood `mlp_gradient` contains 10 `bzhiq` checks and 11 bounds-trap call sites;
C has no bounds/validation checks in the gradient body, and safe Rust has one cold
`panic_bounds_check` site. MLP is now Blood's largest core relative gap among the three
small-`d` workloads studied here (`28.32 ms` vs C `22.36 ms`, `1.27x`; Rust `27.54 ms`,
between them), consistent with `exp` work dominating
both sides while explicit validation and repeated model checks remain in Blood's epoch
loop.

## 5. ISA-flag control and validation-cost ablation

### 5.1 Aligned ISA flags (`-march=x86-64-v3`)

| Implementation | k-means (ms) | PCA (ms) | MLP (ms) |
| --- | ---: | ---: | ---: |
| Blood (v3 flags) | 8.13 | 2.54 | 32.00 |
| C default (`clang -O3`) | 9.66 | 2.22 | 24.51 |
| C aligned (`-march=x86-64-v3 -ffp-contract=off`) | 10.36 | 2.34 | 22.21 |
| Rust default (`-C opt-level=3`) | 10.49 | 1.50 | 30.09 |
| Rust aligned (`-C target-cpu=x86-64-v3`) | 11.39 | 1.46 | 29.69 |

Medians of 20 randomized/interleaved repetitions after two warm-ups (`scripts/isa_flags_study.py`;
order seed `20261230`, same session per workload). Aligned flags do not materially change
k-means or fixed-size PCA rankings (all within noise), but C MLP improves from `24.51` to
`22.21 ms`; safe Rust remains fastest on PCA. For the scaling PCA `d=256` point (5-run
medians), Blood (`225.32 ms`, v3 flags) beats default C (`280.85 ms`) but loses narrowly to
aligned C (`221.61 ms`). The default-flag scaling comparison therefore conflates codegen with
ISA width, and the aligned control removes that confound.

### 5.2 k-means finiteness-check ablation

| Implementation | Median (ms) | IQR (ms) | 95% t-CI (ms) |
| --- | ---: | ---: | ---: |
| Blood 0.0.26 (with `is_finite` check) | 8.31 | 0.59 | [7.97, 8.40] |
| C default (`clang -O3`) | 9.45 | 0.87 | [9.10, 9.64] |
| C + `isfinite(d)` in `row_d2` | 17.09 | 0.73 | [16.74, 17.32] |

Medians of 20 randomized/interleaved repetitions after two warm-ups
(`scripts/ablation_kmeans.py`). Adding the same per-distance finiteness check to C increases
its median by `7.64 ms`, or `80.9%` of default C, while Blood's checked implementation is
still faster (`8.31 ms`). The check is therefore a real cost in this scalar C code shape,
but it does not by itself explain the Blood/C/Rust ordering; the compiler's code generation
and loop structure matter as much or more. The ablation checks C sensitivity to the
validation pattern; it is not a validation-free Blood build (see limitations).

## 6. Interpretation and limits

- **Not a complete explanation:** memory safety/default bounds checking. With runtime shape
  parameters aligned, Blood is fastest on k-means (`7.83` vs C `9.04` and Rust `10.13 ms`),
  C is fastest on MLP (`22.36` vs Rust `27.54` and Blood `28.32 ms`), and Rust is fastest on
  PCA (`1.43` vs C `2.22` and Blood `2.43 ms`); see
  [`rust-comparison.md`](rust-comparison.md). Generic indexed loops do not impose a dominant
  PCA penalty: safe Rust is fastest on PCA on both Windows (`1.43 ms`) and Linux (`0.97 ms`),
  and default bounds checks do not prevent Rust/C from leading MLP/PCA.
- **Supported by source and assembly:** (i) Blood's explicit `is_finite`/overflow checks
  embedded in hot loops and repeated model/input validation; (ii) an extra full finite
  validation pass and checked arithmetic in PCA (the constant-column scan is mirrored in
  C/Rust); (iii) residual bounds traps in indexed loops; (iv) lack of FMA contraction and
  modest loop vectorization despite the `x86-64-v3` target; (v) algorithm-level choices in
  some benchmarks (k-NN sorts every neighbour instead of partial selection; see
  [`peak-track.md`](peak-track.md)); (vi) the aligned-ISA and C-check ablation controls in
  Section 5.
- **Not measured:** a validation-free Blood build variant (the library's public API
  deliberately checks inputs and errors; the ablation instead adds the check to C), dynamic
  instruction counts per loop, or other compilers/architectures beyond the x86-64 ISA-flag
  control. The relative share of each cause is therefore not a full decomposition.
- One machine (Windows, i7-1065G7) for the compile/ISA/ablation measurements; compile times
  include process startup; Blood cold-build numbers use fresh external `BLOOD_CACHE_DIR`
  directories; NumPy RSS is dominated by interpreter and full-array temporaries and is not a
  claim about minimal NumPy memory use. A separate full 20-repetition Linux x86-64 session
  on a Xeon 6973P-C runner is reported in
  [`linux-benchmarks.md`](linux-benchmarks.md).

## 7. Reproducibility

```powershell
. .\scripts\env.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\system_metrics.py --runs 3
python scripts\scaling_study.py --repeats 5
python scripts\ablation_kmeans.py --runs 20 --warmups 2
python scripts\isa_flags_study.py --runs 20 --warmups 2 --scaling-repeats 5
python scripts\plot_supplement.py

# IR / assembly inspection (example: k-means)
blood build bench.k_means.main --release --emit ir -o results\tmp\sys\k_means_blood.ll
clang -O3 -march=x86-64-v3 -ffp-contract=off -Wno-override-module -S -x ir `
  results\tmp\sys\k_means_blood.ll\0022-shard_0.ll -o results\tmp\sys\k_means_blood_ir.s
clang -O3 -S -o results\tmp\sys\k_means_c.s benchmarks\c\k_means.c
rustc -C opt-level=3 --emit asm -o results\tmp\sys\k_means_rust.s benchmarks\rust\k_means.rs
```

The same commands with `pca` and `mlp` produce the other assembly files; `results/tmp/` is
gitignored. `scripts/system_metrics.py` writes `results/tmp/system_metrics.json`,
`scripts/isa_flags_study.py` writes `results/tmp/isa_flags.json`,
`scripts/ablation_kmeans.py` writes `results/tmp/ablation_kmeans.json`, and
`scripts/plot_supplement.py` reads the system-metrics JSON for Figure 1.
