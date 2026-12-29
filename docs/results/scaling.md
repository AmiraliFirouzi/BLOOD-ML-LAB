# Scaling Study: Working-Set Size and Feature Dimension

**Date:** 2026-12-30 **Scope:** k-NN, k-means, and PCA across `n` and feature dimension
`d`, crossing cache/working-set levels **Status:** complete; all 143 registered tests pass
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
- Timing: one in-process timed fit per size after data generation (no separate repeated
  trials in this study). Use the table for shape and order of magnitude; small differences
  are not statistically resolved. `scripts/scaling_study.py` checks parity at every size:
  k-NN accuracy maximum absolute difference `0` and identical `predicted_true`; k-means
  iterations identical and maximum relative inertia difference `2.64e-14`; PCA iterations
  identical and maximum relative `ratio_0` difference `1.53e-15` (total variance
  `1.14e-15`).

## 3. Results

All times are milliseconds for the timed fit/query batch.

| Scenario | Size | Blood | C | NumPy |
| --- | ---: | ---: | ---: | ---: |
| k-NN | 1,000 | 17.634 | 0.394 | 4.523 |
| k-NN | 4,000 | 93.391 | 1.302 | 7.940 |
| k-NN | 16,000 | 428.914 | 4.427 | 18.347 |
| k-NN | 64,000 | 2,314.545 | 17.730 | 196.889 |
| k-NN | 256,000 | 13,604.763 | 79.221 | 1,087.449 |
| k-NN | 512,000 | 27,086.233 | 199.119 | 2,111.216 |
| k-means | 12,000 | 7.764 | 3.394 | 85.082 |
| k-means | 48,000 | 48.054 | 20.183 | 496.252 |
| k-means | 192,000 | 184.131 | 82.478 | 1,915.310 |
| k-means | 768,000 | 754.495 | 376.241 | 7,663.607 |
| k-means | 3,072,000 | 3,047.026 | 1,462.091 | 30,828.492 |
| PCA, n sweep (d=4) | 25,000 | 1.669 | 0.574 | 1.455 |
| PCA, n sweep (d=4) | 100,000 | 5.659 | 3.220 | 3.492 |
| PCA, n sweep (d=4) | 400,000 | 25.058 | 8.939 | 12.505 |
| PCA, n sweep (d=4) | 1,600,000 | 102.704 | 37.914 | 51.816 |
| PCA, n sweep (d=4) | 6,400,000 | 402.383 | 151.687 | 201.209 |
| PCA, d sweep (n=10k) | d=4 | 0.527 | 0.223 | 0.842 |
| PCA, d sweep (n=10k) | d=16 | 2.793 | 1.589 | 1.308 |
| PCA, d sweep (n=10k) | d=64 | 19.985 | 14.359 | 4.836 |
| PCA, d sweep (n=10k) | d=256 | 241.717 | 256.081 | 22.436 |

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
  therefore grows roughly with `n log n` per query and is `45x` slower than C even at
  `n_train = 1,000` (data far below L2), widening to `136x` at 512,000. C's per-query time
  grows `505x` while `n` grows `512x` (near-linear, at roughly `0.39 ns` per training
  point per query across sizes), so its peak-heap loop is dominated by steady distance
  evaluation rather than a sharp cache cliff. NumPy jumps from `18 ms` at 16,000 (about
  272 KB of data) to `197 ms` at 64,000 (about 1.1 MB, beyond L2) and then scales
  near-linearly; part of that jump is the known cost of `argpartition` plus per-query
  temporary allocation, so cache attribution is not isolated. This also explains why the
  original k-NN benchmark showed Blood faster than C only because the C exact-parity
  baseline also sorted all neighbours with `qsort`; see the peak-track report.
- **k-means scales linearly for all three implementations, with a stable Blood/C ratio.**
  Blood is about `2.0-2.4x` C across two orders of magnitude in `n` (for example
  `1,462 ms` C vs `3,047 ms` Blood at 3.07M points), consistent with the per-distance
  validation and bounds-trap overhead documented in the system analysis. NumPy is
  `~21x` slower than C at the largest size (`30.8 s` vs `1.46 s`): its per-iteration
  Python/NumPy dispatch and large temporaries scale with `n` and dominate despite
  vectorized arithmetic.
- **PCA scales linearly in `n` and quadratically in `d`.** The `n` sweep stays around
  `1.8-2.9x` Blood/C (extra validation passes), while NumPy tracks C within
  `~1.1-2.5x` depending on size thanks to a fast covariance matrix product. The `d` sweep shows the
  `O(n d^2)` covariance cost: at `d = 256` C and Blood both take about `0.25 s` while
  NumPy takes `22 ms`, because NumPy's matrix multiplication uses optimized BLAS kernels;
  at this dimension Blood (AVX2 target) actually edges out the plain `clang -O3` C
  baseline (`242 ms` vs `256 ms`). Thus the Blood/C gap is workload- and dimension-dependent,
  not a universal constant.
- **Cache-level effects are only weakly visible in these end-to-end timings.** The `n`
  sweeps cross the nominal 512 KB L2 and 8 MB L3 working-set markers; NumPy k-NN has a
  visible jump around 16k→64k, but C's per-point cost stays nearly flat and Blood's
  superlinear growth is algorithmic (`n log n` full sort plus validation), so a controlled
  microbenchmark fixing arithmetic and varying only working-set size would be needed to
  attribute exact cache coefficients.

## 5. Limitations

- One timed fit per size, single machine, single thread; no confidence intervals in this
  scaling study (the fixed-size reports use 20-run distributions).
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
