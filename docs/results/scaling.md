# Scaling Study: Working-Set Size and Feature Dimension

**Date:** 2026-12-30 **Scope:** k-NN, k-means, and PCA across `n` and feature dimension
`d`, crossing cache/working-set levels **Status:** complete; all 144 registered tests pass
natively and on the VM engine.

## 1. Purpose

The nine main benchmarks use one fixed small dataset per algorithm (for example 2,400
training points for k-NN and 100,000 x 4 for PCA). This study asks how the three
cache-sensitive workloads scale when the data no longer fit in L1/L2/L3, and whether the
Blood/C ranking is stable across sizes. It is a systems-scaling study, not a replacement
for the fixed-size parity benchmarks.

## 2. Protocol

- Implementations: Blood (`bench.scaling.main`), C (`benchmarks/c/scaling.c`, clang
  `-O3`), and NumPy (`benchmarks/python/scaling.py`). Each prints one `key=value` line per
  scenario with `fit_ns` for the timed region only; dataset construction and post-fit
  scoring are outside the clock.
- k-NN: 200 fixed queries generated at indices `9,000,000..9,000,199`, `k = 5`; training
  `n_train` in `{1,000, 4,000, 16,000, 64,000, 256,000, 512,000}` from the k-NN generator.
  C uses a bounded max-heap and NumPy uses per-query `argpartition` with exact tie
  fallback (the peak-track implementations); Blood uses its public
  `ml.predict_all`, which sorts all neighbours per query. Blood/C point struct is 24 bytes.
- k-means: `d = 2`, `k = 6`, `max_iter = 50`, `seed = 7`, same generator and Lloyd update
  as the main benchmark; `n` in `{12,000, 48,000, 192,000, 768,000, 3,072,000}`. NumPy uses
  the vectorized peak implementation (`np.cumsum`/`searchsorted`, matrix-multiply distances).
  Unlike the runtime-shape-aligned fixed-size `benchmarks/c/k_means.c`, `benchmarks/c/scaling.c`
  keeps `d = 2` and `k = 6` as compile-time constants, so `clang -O3` specializes its k-means
  loops for these shapes. C allocates, generates, and frees the k-means input array in
  `run_kmeans` outside the timed `run_kmeans_one` call (matching Blood and NumPy, whose
  dataset construction is outside the clock).
- PCA: the scaling generator mixes two deterministic signal directions with isotropic
  noise (seedless integer-mixer formula in the scaling sources), `components = 2`,
  `max_iter = 500`, `tol = 1e-10`. Two sweeps: `n` in
  `{25,000, 100,000, 400,000, 1,600,000, 6,400,000}` at `d = 4`; and `d` in
  `{4, 16, 64, 256}` at `n = 10,000`. PCA data are row-major `f64`.
- Cache reference: the Windows WMI report for this machine gives 2,048 KB total L2
  (512 KB per core) and 8,192 KB L3. The vertical lines in the figures are approximate
  working-set markers (`bytes per point` times `n` equals 512 KB or 8 MB; for PCA at
  `d = 4`, 32 bytes per sample). Only the input data working set is estimated; vectors,
  allocator overhead, and NumPy temporaries are not included.
- Timing: each scenario/language is repeated 5 times after data generation (`--repeats 5`
  default; every sub-50 ms point is therefore covered by at least five runs), and the
  table stores the median `fit_ns` while all raw samples stay in `results/tmp/scaling.json`.
  Use the table for shape and order of magnitude; small differences are not statistically
  resolved by these single-machine medians. Blood is compiled with
  `-O3 -march=x86-64-v3 -ffp-contract=off`, C with `clang -O3` and NumPy uses its default
  kernels; Section 4 reports the ISA-aligned `d=256` control. `scripts/scaling_study.py`
  checks parity at every size and repetition: k-NN accuracy maximum absolute difference `0` and identical `predicted_true`; k-means iterations identical and maximum relative inertia difference `2.64e-14`; PCA iterations identical and maximum relative `ratio_0` difference `1.53e-15` (total variance `1.14e-15`).

## 3. Results

All times are milliseconds for the timed fit/query batch.

| Scenario | Size | Blood | C | NumPy |
| --- | ---: | ---: | ---: | ---: |
| k-NN | 1,000 | 22.549 | 0.470 | 4.384 |
| k-NN | 4,000 | 113.366 | 1.655 | 7.957 |
| k-NN | 16,000 | 540.668 | 5.579 | 19.029 |
| k-NN | 64,000 | 2833.843 | 17.937 | 201.611 |
| k-NN | 256,000 | 15750.670 | 102.148 | 1022.220 |
| k-NN | 512,000 | 36711.442 | 212.609 | 2234.745 |
| k-means | 12,000 | 6.991 | 3.762 | 100.442 |
| k-means | 48,000 | 40.841 | 20.279 | 479.655 |
| k-means | 192,000 | 164.189 | 93.741 | 2175.496 |
| k-means | 768,000 | 717.949 | 404.483 | 8983.979 |
| k-means | 3,072,000 | 3238.211 | 1702.225 | 36440.338 |
| PCA, n sweep (d=4) | 25,000 | 2.479 | 0.893 | 2.747 |
| PCA, n sweep (d=4) | 100,000 | 6.862 | 3.389 | 10.892 |
| PCA, n sweep (d=4) | 400,000 | 32.032 | 10.421 | 33.090 |
| PCA, n sweep (d=4) | 1,600,000 | 136.310 | 38.486 | 112.362 |
| PCA, n sweep (d=4) | 6,400,000 | 541.833 | 174.325 | 410.559 |
| PCA, d sweep (n=10k) | d=4 | 0.942 | 0.234 | 1.276 |
| PCA, d sweep (n=10k) | d=16 | 4.549 | 1.724 | 2.464 |
| PCA, d sweep (n=10k) | d=64 | 31.549 | 16.260 | 6.902 |
| PCA, d sweep (n=10k) | d=256 | 259.175 | 286.437 | 27.776 |

![k-NN scaling](figures/blood/scaling_knn.png)

*Figure 1: k-NN query-batch time versus `n_train` (log-log). Approximate working-set markers at 512 KB L2 and 8 MB L3 for 24-byte samples.*

![k-means scaling](figures/blood/scaling_kmeans.png)

*Figure 2: k-means fit time versus `n` (log-log). Approximate working-set markers at 512 KB L2 and 8 MB L3 for 16-byte 2D rows.*

![PCA scaling](figures/blood/scaling_pca.png)

*Figure 3: PCA fit time versus `n` at `d = 4` (left) and versus feature dimension `d` at `n = 10,000` (right); log-log axes.*

## 4. Discussion

- **k-NN is algorithm-dominated, not just cache-dominated.** Blood's `ml.predict_all`
  builds and sorts all `n_train` neighbours per query with a comparison closure, whereas
  the C peak baseline keeps only `k = 5` in a heap and NumPy uses `argpartition`. Blood
  therefore grows roughly with `n log n` per query and is `48x` slower than C even at
  `n_train = 1,000` (data far below L2), widening to `173x` at 512,000. C's per-query time
  grows `452x` while `n` grows `512x` (near-linear, at roughly `2.35 ns` and
  `2.08 ns` per training point per query: `0.470 ms / (200 × 1,000)` and
  `212.609 ms / (200 × 512,000)`), so its peak-heap loop is dominated by steady distance
  evaluation rather than a sharp cache cliff. NumPy jumps from `19 ms` at 16,000 (about
  384 KB of data at 24 bytes/point) to `202 ms` at 64,000 (about 1.54 MB, beyond L2) and
  then scales near-linearly (`1022 ms` at 256,000, `2235 ms` at 512,000); part of that
  jump is the known cost of `argpartition` plus per-query temporary allocation, so cache
  attribution is not isolated. This also explains why the original k-NN benchmark showed
  Blood faster than C only because the C exact-parity baseline also sorted all neighbours
  with `qsort`; see the peak-track report.
- **k-means scales linearly for all three implementations; the C baseline is shape-specialized.**
  Blood is about `1.75–2.01x` C across two orders of magnitude in `n` (for example
  `1,702 ms` C vs `3,238 ms` Blood at 3.07M points), and `benchmarks/c/scaling.c` keeps
  `d = 2` and `k = 6` as compile-time constants so `clang -O3` inlines and specializes its
  distance/Lloyd loops. The fixed-size runtime-shape-aligned `benchmarks/c/k_means.c` on
  the same `n = 12,000` is much slower (`11.43 ms` vs scaling C `3.762 ms`), while the
  fixed-size Blood binary is `20.42 ms` in the current 0.0.28 main session versus `6.991 ms`
  here for the same `ml.fit_kmeans` call. The 0.0.28 compiler therefore generates different
  code for the two Blood entry points (see the [upgrade note](../notes/2026-12-30-blood-0.0.28-upgrade.md)),
  and this scaling Blood/C ratio should not be attributed to validation/bounds overhead
  alone. In the refreshed system-analysis ablation, adding the per-distance `isfinite` check
  to C raises C from `13.54` to `24.92 ms` (+`11.38 ms`, `84.0%`), while Blood's checked fit
  is `22.81 ms`. NumPy is `~21.4x` slower than C at the largest size (`36.4 s` vs `1.70 s`):
  its per-iteration Python/NumPy dispatch and large temporaries scale with `n` and dominate
  despite vectorized arithmetic.
- **PCA scales linearly in `n` and quadratically in `d`.** The `n` sweep stays around
  `2.0–3.5x` Blood/C (extra finite-validation pass and checked arithmetic; the constant-column
  scan is now mirrored in the baselines), while NumPy tracks C within `~2.4–3.2x` depending
  on size thanks to a fast covariance matrix product. The `d` sweep shows the `O(n d^2)`
  covariance cost: at `d = 256` Blood takes `0.26 s` and C takes `0.29 s` while NumPy takes
  `27.8 ms`, because NumPy's matrix multiplication uses optimized BLAS kernels; at this
  dimension Blood (AVX2 target) edges out the default plain `clang -O3` C baseline
  (`259.17 ms` vs `286.44 ms`). The refreshed ISA-aligned control (`scripts/isa_flags_study.py`)
  gives aligned C `273.02 ms` versus Blood `259.17 ms` on the same 5-run median, narrowing
  the gap without reversing it in this session; the aligned control still removes much of
  the default-flag target advantage. Thus the Blood/C gap is workload-, ISA-, and
  dimension-dependent, not a universal constant.
- **Cache-level effects are only weakly visible in these end-to-end timings.** The `n`
  sweeps cross the nominal 512 KB L2 and 8 MB L3 working-set markers; NumPy k-NN has a
  visible jump around 16k→64k, but C's per-point cost stays nearly flat and Blood's
  superlinear growth is algorithmic (`n log n` full sort plus validation), so a controlled
  microbenchmark fixing arithmetic and varying only working-set size would be needed to
  attribute exact cache coefficients.

## 5. Limitations

- Median of 5 timed fits per size/language (all raw samples in `results/tmp/scaling.json`),
  single machine, single thread; no confidence intervals in this scaling study (the
  fixed-size reports use randomized/interleaved 20-run distributions).
- Generators differ from the main fixed-size benchmarks for PCA (two synthetic signals
  plus isotropic noise) and k-NN uses 200 queries instead of 600 to keep total runtime
  reasonable; comparisons are intended within each scenario, not against the fixed-size
  tables.
- Blood k-NN's full sort is a library algorithm choice; the scaling study does not add a
  separate Blood partial-selection implementation.
- Only Blood, C, and NumPy are included; safe Rust appears in the fixed-size Rust
  comparison, not in every size.
- Cache markers use nominal WMI capacity and a simple bytes-per-point estimate; allocator
  metadata, vectorization, and NumPy temporaries change the true footprint.

## 6. Reproducibility

```powershell
. .\scripts\env.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\scaling_study.py
python scripts\plot_supplement.py
```

`scripts/scaling_study.py` writes `results/tmp/scaling.json`, verifying parity at every
size before plotting; the study takes roughly one minute on the reference machine.
