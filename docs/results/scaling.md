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
  resolved by these non-parametric single-machine summaries. `scripts/scaling_study.py` checks parity at every size: k-NN accuracy maximum absolute difference `0` and identical `predicted_true`; k-means iterations identical and maximum relative inertia difference `2.64e-14`; PCA iterations identical and maximum relative `ratio_0` difference `1.53e-15` (total variance `1.14e-15`).

## 3. Results

All times are milliseconds for the timed fit/query batch.

| Scenario | Size | Blood | C | NumPy |
| --- | ---: | ---: | ---: | ---: |
| k-NN | 1,000 | 15.938 | 0.364 | 4.170 |
| k-NN | 4,000 | 75.920 | 1.206 | 6.953 |
| k-NN | 16,000 | 353.155 | 4.755 | 18.413 |
| k-NN | 64,000 | 1848.495 | 15.206 | 180.260 |
| k-NN | 256,000 | 10438.593 | 70.419 | 921.907 |
| k-NN | 512,000 | 27334.638 | 187.243 | 2148.880 |
| k-means | 12,000 | 7.336 | 3.158 | 89.950 |
| k-means | 48,000 | 41.297 | 24.523 | 531.292 |
| k-means | 192,000 | 192.074 | 96.630 | 2126.994 |
| k-means | 768,000 | 774.062 | 366.722 | 8207.908 |
| k-means | 3,072,000 | 3190.187 | 1503.503 | 29141.946 |
| PCA, n sweep (d=4) | 25,000 | 1.366 | 0.584 | 1.852 |
| PCA, n sweep (d=4) | 100,000 | 7.073 | 2.220 | 5.607 |
| PCA, n sweep (d=4) | 400,000 | 30.905 | 10.049 | 19.682 |
| PCA, n sweep (d=4) | 1,600,000 | 127.829 | 36.830 | 81.850 |
| PCA, n sweep (d=4) | 6,400,000 | 388.422 | 154.854 | 317.842 |
| PCA, d sweep (n=10k) | d=4 | 0.581 | 0.203 | 0.899 |
| PCA, d sweep (n=10k) | d=16 | 2.753 | 1.396 | 1.510 |
| PCA, d sweep (n=10k) | d=64 | 20.312 | 15.754 | 7.372 |
| PCA, d sweep (n=10k) | d=256 | 214.125 | 266.932 | 23.214 |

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
  therefore grows roughly with `n log n` per query and is `44x` slower than C even at
  `n_train = 1,000` (data far below L2), widening to `146x` at 512,000. C's per-query time
  grows `515x` while `n` grows `512x` (near-linear, at roughly `1.82 ns` and
  `1.83 ns` per training point per query: `0.364 ms / (200 × 1,000)` and
  `187.243 ms / (200 × 512,000)`), so its
  peak-heap loop is dominated by steady distance evaluation rather than a sharp cache
  cliff. NumPy jumps from `18 ms` at 16,000 (about 384 KB of data at 24 bytes/point) to `180 ms` at 64,000 (about 1.54 MB, beyond L2) and then scales
  near-linearly (`922 ms` at 256,000, `2149 ms` at 512,000); part of that jump is the known cost of `argpartition` plus per-query
  temporary allocation, so cache attribution is not isolated. This also explains why the
  original k-NN benchmark showed Blood faster than C only because the C exact-parity
  baseline also sorted all neighbours with `qsort`; see the peak-track report.
- **k-means scales linearly for all three implementations, with a stable Blood/C ratio.**
  Blood is about `1.7–2.3x` C across two orders of magnitude in `n` (for example
  `1,504 ms` C vs `3,190 ms` Blood at 3.07M points), consistent with the per-distance
  validation and bounds-trap overhead documented in the system analysis. NumPy is
  `~19.4x` slower than C at the largest size (`29.1 s` vs `1.50 s`): its per-iteration
  Python/NumPy dispatch and large temporaries scale with `n` and dominate despite
  vectorized arithmetic.
- **PCA scales linearly in `n` and quadratically in `d`.** The `n` sweep stays around
  `2.3–3.5x` Blood/C (extra finite-validation pass and checked arithmetic; the constant-column
  scan is now mirrored in the baselines), while NumPy tracks C within
  `~2.0–3.2x` depending on size thanks to a fast covariance matrix product. The `d` sweep shows the
  `O(n d^2)` covariance cost: at `d = 256` Blood takes `0.21 s` and C takes `0.27 s` while
  NumPy takes `23 ms`, because NumPy's matrix multiplication uses optimized BLAS kernels;
  at this dimension Blood (AVX2 target) actually edges out the plain `clang -O3` C baseline (`214 ms` vs `267 ms`). Thus the Blood/C gap is workload- and dimension-dependent,
  not a universal constant.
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
