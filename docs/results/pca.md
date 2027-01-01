# Report 8: Principal Component Analysis with Power Iteration

**Date:** 2027-01-01 · **Algorithm:** PCA via population covariance, deterministic power iteration, orthogonalization, and Hotelling deflation · **Status:** complete (unit, comprehensive, and integration tests passing; benchmarked in Blood, C, Python, and NumPy)

## 1. Problem

The eighth algorithm is principal component analysis (PCA) on `n` samples in `d` features stored in row-major order. It centers the data, estimates the population covariance matrix, and finds the leading `k` orthonormal eigenvectors (principal directions) by power iteration, ordered by decreasing variance. It also projects data onto the retained subspace.

## 2. Mathematics

**Center and covariance.** Let `x_i ∈ R^d` and `μ = (1/n) Σ_i x_i`. Using the population covariance convention of Bishop (2006, eq. 12.3; pp. 561–563),

$$ S = \frac{1}{n} \sum_{i=1}^{n} (x_i - \mu)(x_i - \mu)^T \in \mathbb{R}^{d \times d}. $$

The implementation uses two passes and compensated (Kahan) summation for the mean and the upper-triangle covariance entries, mirroring the lower triangle so `S` is exactly symmetric in storage.

**Principal components.** The leading component direction `u_1` maximizes projected variance `u^T S u` subject to `||u|| = 1`; its variance is `λ_1` (Bishop 2006, eqs. 12.2–12.6). Equivalently, PCA is the best rank-`k` affine reconstruction minimizing `Σ_i ||x_i - μ - V_k V_k^T (x_i - μ)||^2` (Hastie et al. 2009, Section 14.5.1, eqs. 14.49–14.54). The retained eigenvectors `u_1, …, u_k` are orthonormal, and the eigenvalue spectrum is sorted non-increasingly.

**Power iteration with deflation.** For a symmetric covariance matrix, power iteration starts from a vector `v^(0)` and repeats (Trefethen and Bau 1997, Algorithm 27.1)

$$ w = S v^{(t)}, \qquad v^{(t+1)} = \frac{w}{\|w\|_2}, \qquad \lambda = \frac{(v^{(t+1)})^T S v^{(t+1)}}{(v^{(t+1)})^T v^{(t+1)}} = (v^{(t+1)})^T S v^{(t+1)}. $$

The implementation uses a deterministic hash-derived unit starting vector, applies double modified Gram-Schmidt orthogonalization against previously found eigenvectors, stops when the step change `||v^(t+1) - v^(t)||_2 <= tol`, and forms the Rayleigh quotient against the original covariance. Here `tol` bounds the step change, not the eigenvector residual or angle error. Before each component the residual covariance is measured by its Frobenius norm `||S_res||_F` (scale-consistent with eigenvalues, unlike an entrywise maximum that shrinks as `1/d` for spread eigenvectors) and compared with the documented numerical-rank threshold `total_variance * tol`; a computed eigenvalue at or below the same threshold also fails. The same `tol` is intentionally used for both the step criterion and the numerical-rank threshold, and this coupling is part of the public contract. Rank-deficient extra components fail with `Degenerate` rather than returning duplicated directions. After each component it applies Hotelling deflation

$$ S \leftarrow S - \lambda_k u_k u_k^T, $$

so the next power iteration targets the next-largest eigenvalue. The retained eigenvectors are canonicalized to unit length with the largest-magnitude entry (lowest index on a tie) positive. The convergence rate is linear with ratio `|λ_2|/|λ_1|`; `max_iter` bounds the iterations per component. The variance ratios are

$$ r_k = \frac{\lambda_k}{\mathrm{tr}(S)}, \qquad \sum_{k=1}^{d} r_k = 1. $$

**Projection and reconstruction.** For row-major data `X`, the score matrix is `Z = (X - 1 μ^T) V_k`, i.e. `z_{ic} = u_c^T (x_i - μ)` (Hastie et al. 2009, eq. 14.52), and the rank-`k` reconstruction error per sample is `Σ_i ||x_i - x̂_i||^2 / n = tr(S) - Σ_{c=1}^k λ_c` (Bishop 2006, eqs. 12.15–12.18).

**Complexity.** Building the full covariance matrix costs `O(n d^2)` arithmetic (the upper triangle is `d(d+1)/2` entries), and each power iteration step costs `O(d^2)` plus orthogonalization within `O(k d)`; memory is `O(d^2 + n d)` for the input and small scratch vectors.

## 3. Blood implementation

- Implementation: [`ml/pca.blood`](../../ml/pca.blood)
- Unit and comprehensive tests: [`ml/pca_tests.blood`](../../ml/pca_tests.blood)
- Integration test: [`tests/integration/pca_pipeline_tests.blood`](../../tests/integration/pca_pipeline_tests.blood)
- Blood benchmark: [`benchmarks/blood/pca/main.blood`](../../benchmarks/blood/pca/main.blood)

Public API:

```text
ml.fit_pca(data: [f64], dims: u64, components: u64, max_iter: u64, tol: f64) -> Pca fails { PcaError }
m.project(data: [f64]) -> Vec<f64> fails { PcaError }
```

`Pca` exposes `dims`, `components`, `mean` (`d` values), `covariance` (`d * d`, row-major), `eigenvalues` (`k`), `eigenvectors` (`k * d`, row-major), `explained_variance_ratio` (`k`), `total_variance`, and `iterations` (total power-iteration steps across components). `PcaError` has `Empty`, `TooFew`, `BadDims`, `BadOption`, `NotFinite`, `Degenerate`, `NoConvergence`, and `Overflow`. `fit_pca` validates in the order Empty, BadDims, TooFew, BadOption, NotFinite; exactly constant columns use their exact value as mean and contribute zero covariance; zero covariance, residual Frobenius norm at/below `total_variance * tol`, a computed eigenvalue at/below that threshold, or a zero-norm power step is `Degenerate`; a non-converged component is `NoConvergence`. The same `tol` is used for the step tolerance and rank threshold (documented coupling). `project` returns an `(rows * components)` row-major score matrix and refuses empty (`Empty`), malformed (`BadDims`), non-finite (`NotFinite`), and overflowing (`Overflow`) inputs. The C, Rust, NumPy, and pure-Python baselines mirror the constant-column detection, Frobenius residual criterion, and eigenvalue cutoff; `scripts/test_pca_edges.py` checks constant/rank/weak-component edges across the Python/NumPy/scaling baselines and the C/Rust `--edge-check` modes, while Blood has the 64D weak-component test `PC-C6`.

Core of the power step and deflation:

```blood
for i in 0..dims {
    let acc: f64 = 0.0
    for j in 0..dims { acc += residual[i * dims + j] * v[j] }
    w.push(acc)
}
// orthogonalize w against previous eigenvectors, normalize, and check ||next - v|| <= tol
let lambda: f64 = 0.0
for i in 0..dims {
    let row: f64 = 0.0
    for j in 0..dims { row += covariance[i * dims + j] * v[j] }
    lambda += v[i] * row
}
residual[i * dims + j] = residual[i * dims + j] - lambda * v[i] * v[j]
```

The covariance entries use Kahan summation in the upper triangle (indices `a <= b`) and are mirrored to the lower triangle.

## 4. Verification

This module has 19 tests: 12 unit, 6 comprehensive, and 1 integration. The project now has **159 registered tests** ([`docs/TESTS.md`](../TESTS.md)): 104 unit, 45 comprehensive, and 10 integration.

- **Unit (12):**
  - diagonal 2D covariance: eigenvalues `2.0` and `0.5`, ratios `0.8`/`0.2`, eigenvectors `(0,1)` and `(1,0)`, and `project([2,3]) = [3,2]` all match hand computation;
  - collinear points on `y = x` recover the dominant unit direction `(1/√2, 1/√2)` with eigenvalue `4.0` and ratio `1.0`, and project `(2,2)` to `2√2`;
  - 3D axis-aligned data with amplitudes `3,2,1` give eigenvalues `3, 4/3, 1/3`, ratios `9/14, 4/14, 1/14` summing to one, and canonical coordinate eigenvectors;
  - projection scores on a `±2 × ±1` grid have zero mean and variances equal to eigenvalues (`4`, `1`); rank-1 reconstruction MSE equals `total_variance - λ_1 = 1`;
  - `fit_pca` refuses empty data (`Empty`), malformed shapes (`BadDims`), a single sample (`TooFew`), and zero/too-many components, zero iterations, or non-positive/non-finite tolerance (`BadOption`);
  - non-finite data returns `NotFinite`, constant data returns `Degenerate`, and `1e308` inputs overflow the means (`Overflow`);
  - `max_iter = 1` on non-diagonal-convergence data returns `NoConvergence`;
  - `project` returns `Empty` for an empty matrix, `BadDims` for a partial row, `NotFinite` for NaN, and `Overflow` for a `1e308` query against a fitted 4D model;
  - deterministic repeated fits on negative-slope collinear data produce identical eigenvalues, eigenvectors, covariance, and iteration counts with canonical first component `(1/√2, -1/√2)`;
  - a full-rank 2D dataset projected with both components reconstructs every point to within `1e-20` squared error, and the scores have zero mean and diagonal covariance equal to the eigenvalues;
  - constant non-exact `0.1`/`1/3` data return `Degenerate`, constant columns contribute exact zero covariance/mean and a second component on a rank-one mixed dataset returns `Degenerate`; and `project` rejects malformed models with `BadDims` and NaN `mean`/`eigenvectors` with `NotFinite`.
- **Comprehensive (6):**
  - *4D reference dataset:* 400 deterministic points give `iterations = 57`, total variance `4.929341271572937`, means `(-0.028630425193114206, -0.007224479799624532, -0.034484408447751774, -0.01926804051036015)`, eigenvalues `(3.110035809862228, 1.4156564273035683)`, ratios `(0.6309232082991537, 0.28718977837211845)`, and eigenvectors pinned to `1e-12`, with unit norms and zero dot product;
  - *spectrum nesting:* fitting 1, 2, 3, and 4 components returns the same leading eigenvalues/ratios at every `k`, strictly decreasing positive eigenvalues, increasing cumulative variance, and cumulative ratio `1.0` at `k = 4`;
  - *order invariance:* reversing 200 rows leaves means, covariance within `1e-12`, eigenvalues/eigenvectors/ratios within `1e-10`, and 100 holdout projections within `1e-10`;
  - *reconstruction:* on 400 points, rank `k = 1, 2, 3` reconstructions have mean squared error equal to `total_variance - Σ_{c<=k} λ_c` within `1e-10`, and error decreases strictly with `k`;
  - *rank deficiency:* diagonal and axis-aligned rank-one data with `components = 2` return `Degenerate` instead of duplicated eigenvectors; a rank-two plane in 3D gives two eigenvalues `0.5`, orthonormal eigenvectors within `1e-12`, ratio sum `<= 1 + 1e-12`, and `Degenerate` for `components = 3`;
  - *weak high-dimensional component:* a 64D four-row rank-two dataset with eigenvalues `1` and `3.9e-12` spread over `±1/8` Hadamard directions returns two components (the Frobenius residual `3.9e-12` exceeds `total_variance * tol`, whereas an entrywise-maximum check would have rejected it), with eigenvalues `1`/`3.9e-12`, orthonormal eigenvectors within `1e-12`, and ratio sum `<= 1 + 1e-12`.
- **Integration (1):** on 400 training and 100 holdout 4D points, `fit_pca(train, 4, 2, 500, 1e-12)` returns 57 iterations, the pinned mean/variance/eigenvalues-eigenvectors ratios, and projects all 100 holdout points; rank-2 reconstruction MSE on holdout is `0.439669078390605` (within `1e-9`), below `0.5`.

All 159 project tests pass natively and on the VM engine; `blood lint` reports 0 findings.

## 5. Benchmark protocol

The protocol follows [docs/PROJECT.md](../PROJECT.md): identical data, covariance convention, deterministic initialization, deflation, sign rule, and tolerance in every language; only the fit is timed; release builds; 20 timed repetitions after 2 untimed warm-ups in one randomized/interleaved invocation (order seed, per-repetition order/timeline, Student-t 95% CIs, paired bootstrap intervals, and drift diagnostics are in the JSON/report).

- `100,000` points in `d = 4` dimensions. Four independent uniform `[-1, 1]` streams come from the integer mixer `hash32(i + offset)` (`offsets = 17, 100020, 200023, 300026`; `hash32` is the same mixer as previous reports), scaled by `[3, 2, 1, 0.5]`, and mixed by the orthogonal Hadamard matrix `Q = H/2`, where `H` has entries `±1`:
  `x0 = 0.5(w0+w1+w2+w3)`, `x1 = 0.5(w0-w1+w2-w3)`, `x2 = 0.5(w0+w1-w2-w3)`, `x3 = 0.5(w0-w1-w2+w3)`.
  The exact population covariance of this construction is `S = (1/3) Q diag(9, 4, 1, 0.25) Q^T = (1/12) H diag(9, 4, 1, 0.25) H^T`, with eigenvalues `3, 4/3, 1/3, 1/12` and eigenvectors the columns of `Q = H/2`.
- `components = 2`, `max_iter = 500`, `tol = 1e-12`. Only `fit_pca` is inside the clock; data construction, projections, and printing are outside.
- Output fields checked for parity: `iterations`, `total_variance`, four means, ten upper-triangle covariance entries, two eigenvalues, two explained ratios, and eight eigenvector entries (28 fields, tolerance `1e-12`).
- `--sweep` is an untimed mode printing `components,cumulative_explained_variance` for `components = 1..4` with the same fit settings.

| Item | Value |
| --- | --- |
| Date | 2027-01-01 |
| CPU | Intel Core i7-1065G7 (4 cores, 8 threads) |
| Memory | 15.7 GB |
| Operating system | Windows 10 (19045) x64 |
| Blood | 0.0.30 (`#29ac5249`) |
| clang | 23.1.7 |
| Python / NumPy / matplotlib | 3.11.9 / 2.4.6 / 3.11.2 |

## 6. Results

Timing (20 randomized/interleaved repetitions after 2 warm-ups, milliseconds; 95% t-CI = Student-t 95% confidence interval of the mean):

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `iterations` | `eigenvalue_0` | `eigenvalue_1` | `explained_ratio_0` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.30 (--release) | 2.21 | 2.29 | 2.47 | 2.76 | 0.47 | 2.58 | 0.33 | [2.42, 2.74] | 1.13x | 58 | 3.0057431409468673 | 1.335850358640677 | 0.631560531013613 |
| C (clang 23.1.7, -O3) | 2.11 | 2.15 | 2.19 | 2.30 | 0.15 | 2.26 | 0.19 | [2.17, 2.35] | 1.00x | 58 | 3.0057431409468673 | 1.335850358640677 | 0.631560531013613 |
| Python + NumPy | 5.04 | 5.41 | 5.71 | 6.26 | 0.85 | 5.87 | 0.56 | [5.61, 6.13] | 2.60x | 58 | 3.005743140946868 | 1.3358503586406771 | 0.6315605310136131 |
| Python (CPython 3.11) | 416.62 | 426.82 | 435.41 | 446.30 | 19.47 | 438.91 | 18.78 | [430.12, 447.70] | 198.42x | 58 | 3.0057431409468673 | 1.335850358640677 | 0.631560531013613 |

Output values: all 28 fields agree across the four implementations within `1e-12` (observed maximum spread `8.88e-16` in `cov_11`); the two eigenvectors are unit length and orthogonal to `1e-12`:

| Quantity | Value |
| --- | ---: |
| `iterations` | `58` |
| `total_variance` | `4.759232082034715` |
| `mean_0 … mean_3` | `0.004073819182027364, -0.0007442987621354405, 0.0012853005178587046, -0.001093330253692111` |
| `cov_00, cov_11, cov_22, cov_33` | `1.1899625541247694, 1.1888341411552807, 1.1902738184768282, 1.1901615682778368` |
| `cov_01, cov_02, cov_03, cov_12, cov_13, cov_23` | `0.4806239504783377, 0.9813389952427227, 0.35423474576361286, 0.35522499847396277, 0.980637350385574, 0.4798096373713944` |
| `eigenvalue_0, eigenvalue_1` | `3.0057431409468673, 1.335850358640677` |
| `explained_ratio_0, explained_ratio_1` | `0.631560531013613, 0.28068611398113635` |
| eigenvector 0 | `(0.5001561745007773, 0.49984291407092346, 0.5002396102801885, 0.49976113761332075)` |
| eigenvector 1 | `(-0.49984972562172875, 0.4994976057600978, -0.49975378400318776, 0.5008977430676921)` |

The observed eigenvalues and ratios are close to the analytic construction values `3, 4/3` and ratios `3/4.75 = 0.6316`, `(4/3)/4.75 = 0.2807`; finite-sample covariance noise accounts for the small differences. The two components capture `91.22%` of the sample variance.

The untimed component sweep agrees across languages (maximum cumulative-ratio spread `2.22e-16`):

| Components | Cumulative explained variance |
| ---: | ---: |
| 1 | `0.631560531013613` |
| 2 | `0.9122466449947493` |
| 3 | `0.9824903754407922` |
| 4 | `1.0` |

**Timing design and dispersion.** Twenty randomized/interleaved repetitions after two untimed warm-ups (order seed `20261230`; per-repetition orders and timeline in `results/tmp/compare_pca.json`). Maximum absolute first-half/second-half median drift is `17.6%` (20% threshold; no warning). Marginal dispersion: Blood 0.0.30 (--release) median `2.47 ms` (IQR `0.47`, 95% t-CI `[2.42, 2.74]`, samples `0.894x–1.405x` its median); C (clang 23.1.7, -O3) median `2.19 ms` (IQR `0.15`, 95% t-CI `[2.17, 2.35]`, samples `0.962x–1.332x` its median); Python + NumPy median `5.71 ms` (IQR `0.85`, 95% t-CI `[5.61, 6.13]`, samples `0.882x–1.241x` its median); Python (CPython 3.11) median `435.41 ms` (IQR `19.47`, 95% t-CI `[430.12, 447.70]`, samples `0.957x–1.150x` its median). Paired bootstrap median ratios vs the fastest implementation overall in the JSON (`Rust safe (rustc 1.101.0, -C opt-level=3)`, candidate/reference, 95% CI, stored per row in JSON; paired differences are also in JSON): Blood 0.0.30 (--release) `1.69x [1.56, 2.01]`; C (clang 23.1.7, -O3) `1.55x [1.47, 1.64]`; Python + NumPy `3.97x [3.78, 4.38]`; Python (CPython 3.11) `312.44x [296.24, 322.11]`.

## Large-Input Precision Run

The standard 100k x 4 PCA fit takes only a few milliseconds in native code. A supplementary randomized/interleaved 20-repetition run after 2 warm-ups uses 5,000,000 x 4 points (`--large`) for Blood, C, and NumPy so the fits are in the hundreds-of-milliseconds range (median `157.32–349.69 ms` across the three languages, with Blood `169.22 ms` between C and NumPy). Pure Python is omitted from this large track because its standard-size fit is already ~0.4 s. All 28 parity fields (iterations, moments, covariance, eigenvalues/eigenvectors, ratios) agree within the `1e-12` gate; the C row raised the 20% first/second-half drift warning (`26.4%`; NumPy `19.9%`, Blood `10.1%`), so the large-input ordering should be read with that session caution.

| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | `iterations` | `eigenvalue_0` | `eigenvalue_1` | `explained_ratio_0` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood 0.0.30 (--release) | 137.45 | 161.73 | 169.22 | 180.62 | 18.90 | 170.35 | 21.70 | [160.19, 180.50] | 1.08x | 58 | 3.001453798028157 | 1.333905774273242 | 0.6315983553217634 |
| C (clang 23.1.7, -O3) | 117.14 | 141.94 | 157.32 | 174.38 | 32.44 | 157.86 | 24.79 | [146.26, 169.46] | 1.00x | 58 | 3.001453798028157 | 1.333905774273242 | 0.6315983553217634 |
| Python + NumPy | 246.68 | 308.36 | 349.69 | 367.89 | 59.53 | 336.61 | 47.77 | [314.25, 358.97] | 2.22x | 58 | 3.001453798028158 | 1.3339057742732432 | 0.6315983553217641 |

Medians: Blood `169.22 ms` (IQR `18.90`, 95% t-CI `[160.19, 180.50]`), C `157.32 ms` (IQR `32.44`, 95% t-CI `[146.26, 169.46]`), NumPy `349.69 ms` (IQR `59.53`, 95% t-CI `[314.25, 358.97]`). Blood/C = `1.08x`, NumPy/C = `2.22x`. Paired bootstrap median ratios vs fastest (`C (clang 23.1.7, -O3)`): Blood `1.07x [1.02, 1.18]`, NumPy `2.17x [2.01, 2.29]` (stored in JSON). All parity fields pass the `1e-12` absolute/relative gate on every one of the 20 runs. Design: randomized/interleaved order (seed `20261230`), max drift `26.4%` (warning raised).

## 7. Figures

Figure 1: scree plot of the 4D benchmark data: individual explained variance ratios (`63.2%`, `28.1%`, `7.0%`, `1.7%`) and cumulative ratio reaching `100%` at four components; rendered by `scripts/plot_pca.py`.

![PCA scree plot](figures/blood/pca_scree.png)

Figure 2: projection of every eighth benchmark point onto the first two principal components; the transformed cloud is nearly rectangular because the source streams are independent uniform variables, and PC1/PC2 carry `63.2%` and `28.1%` of variance.

![PCA projection](figures/blood/pca_projection.png)

Figure 3: median fit time per implementation (logarithmic horizontal axis, from `results/tmp/compare_pca.json`).

![Median fit time comparison](figures/blood/pca_timing.png)

Figure 4: cumulative explained variance for `components = 1..4` across the four implementations, rendered in Blood with hemocharts (`--sweep` mode). The four curves coincide within `2.22e-16` at every point.

![Component sweep for all implementations](figures/blood/pca_sweep.png)

Figure 5: run-to-run timing distribution (each timed sample divided by that implementation's median; `1.0` = median). Normalized sample ranges: Blood `0.894x–1.405x`, C `0.962x–1.332x`, NumPy `0.882x–1.241x`, Python `0.957x–1.150x`. Order seed `20261230`, max first/second-half drift `17.6%` (no warning); raw samples and the per-repetition timeline are in `results/tmp/compare_pca.json`.

![Run-to-run timing distribution](figures/blood/runtime_pca.png)

Figures 1–3 are drawn by `scripts/plot_pca.py` with matplotlib 3.11.2; Figures 4–5 are rendered in Blood by the `charts` package with hemocharts 0.1.0 (commit `82cee46`, MIT, pinned in `package.lock`). The cross-algorithm summary chart in the [README](../../README.md) now includes PCA as its eighth benchmark.

## 8. Discussion

- **Rust is fastest overall (`1.41 ms`); among the core exact-parity rows C leads at `2.19 ms` and Blood follows at `2.47 ms` (`1.13x` C).** Paired ratios vs Rust (stored in JSON) are C `1.55x [1.47, 1.64]` and Blood `1.69x [1.56, 2.01]`. Blood runs a full finiteness scan plus the shared constant-column scan before the Kahan mean/covariance passes (four passes versus three in C/Rust) and checked overflow paths in the iteration; its core ratio to C is `1.13x`, down from `3.11x` in the 0.0.28 session and close to `1.10x` on 0.0.26. At 5M points the Blood/C ratio is `1.08x` (`169.22` vs `157.32 ms`) while NumPy takes `349.69 ms` (`2.22x` C); the large-input session raised a `26.4%` drift warning in the C row (NumPy `19.9%`), so it should be read with that caution. In the same core invocation safe Rust took `1.41 ms` vs C `2.19 ms` and Blood `2.47 ms`. The 0.0.28 slowdown was consistent with the compiler-version effect noted in the [system analysis](system-analysis.md) and [upgrade note](../notes/2026-12-30-blood-0.0.28-upgrade.md), and the 0.0.30 recovery is recorded in the [0.0.30 upgrade note](../notes/2027-01-01-blood-0.0.30-upgrade.md).
- **NumPy is `2.60x` slower than C (`5.71 ms`) and pure Python `198.42x` slower (`435.41 ms`).** The NumPy baseline vectorizes the covariance product but still runs the per-component power loop in Python/NumPy dispatch; the pure Python baseline performs the `100,000 × 10` upper-triangle Kahan updates in the interpreter, which dominates its fit.
- **The power iteration is deterministic and accurate.** All four languages take the same 58 total steps (with `max_iter = 500` and `tol = 1e-12`), recover the same top eigenspace to within `1e-12`, and agree on component ordering, signs, and cumulative variance. Hotelling deflation plus re-orthogonalization keeps the second eigenvector orthogonal to the first.
- **The synthetic benchmark has an analytic reference.** The Hadamard mixing of four independent uniform streams yields the exact covariance `(1/3) Q diag(9, 4, 1, 0.25) Q^T` with orthogonal `Q = H/2`; the observed eigenvalues `3.0057` and `1.3359` bracket the expected `3` and `1.3333`, and the observed total variance `4.759` is close to `4.75`. The cumulative ratios match the expected `63.2%, 91.2%, 98.2%, 100%`.
- **PCA is sensitive to the covariance convention and to scaling.** This implementation uses population covariance `1/n` (matching Bishop 2006 eq. 12.3), centers features, and does not standardize them; scaling units changes the principal directions. Eigenvectors are defined up to sign except for the deterministic canonical rule used here, and repeated eigenvalues make the individual directions non-unique.

## 9. Limitations

- Only dense covariance PCA with power iteration and Hotelling deflation is implemented; SVD-based PCA, QR/Jacobi eigensolvers, incremental/streaming PCA, probabilistic PCA/EM, kernel PCA, sparse PCA, whitening, and correlation-matrix scaling are not implemented.
- Requesting more components than the numerical positive rank of the covariance fails with `Degenerate` when the residual Frobenius norm or eigenvalue is at or below `total_variance * tol` (or `NoConvergence` if `max_iter` is exhausted first) rather than returning arbitrary zero-eigenvalue directions; `tol` is shared with the iteration step criterion, and the covariance `d × d` matrix is stored densely, so very high-dimensional data are not addressed.
- Power iteration converges slowly when the top two eigenvalues are close; `max_iter` and `tol` are fixed at 500 and `1e-12` for the benchmark, with no adaptive restart or acceleration.
- The main benchmark uses one synthetic 4D uniform-Hadamard dataset; the large-input section adds 5M x 4, the [scaling study](scaling.md) adds `n` and `d` sweeps, and the [real-data study](real-data.md) standardizes and projects two 30+/34-feature tabular datasets. Missing values and other real-data preprocessing are not studied. One Windows machine; 20 randomized/interleaved repetitions after 2 warm-ups are reported with Student-t 95% CIs, paired bootstrap intervals, and drift diagnostics (Figure 5).
- Compile time, binary size, peak RSS, and Rust/safe-codegen comparisons are in the [system analysis](system-analysis.md), [Rust comparison](rust-comparison.md), and [peak track](peak-track.md); cross-platform timings remain future work. Deferred work and known limitations across all steps are tracked in [`docs/BACKLOG.md`](../BACKLOG.md).

## 10. Reproducibility

```powershell
. .\scripts\env.ps1
blood pkg fetch
blood check
blood test ml tests/integration
blood test ml tests/integration --engine vm
blood lint
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\compare.py pca --runs 20 --warmups 2
python scripts\plot_pca.py
# after compare.py has been run for all ten benchmarks (see docs/SETUP.md, "Reproduce all benchmarks and figures"):
python scripts\prepare_chart_data.py
blood run charts.main
```

Baseline implementations:

- [`benchmarks/blood/pca/main.blood`](../../benchmarks/blood/pca/main.blood)
- [`benchmarks/python/pca.py`](../../benchmarks/python/pca.py)
- [`benchmarks/python/pca_numpy.py`](../../benchmarks/python/pca_numpy.py)
- [`benchmarks/c/pca.c`](../../benchmarks/c/pca.c)

## References

- T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*, 2nd ed., Springer, 2009: Section 14.5.1 (Principal Components, pp. 534–541), equations (14.49)–(14.54), DOI: <https://doi.org/10.1007/978-0-387-84858-7>.
- C. M. Bishop, *Pattern Recognition and Machine Learning*, Springer, 2006: Section 12.1 (Principal Component Analysis, pp. 561–565), equations (12.1)–(12.6), population covariance and power-method mention p. 563, DOI: <https://doi.org/10.1007/978-0-387-45528-0>.
- L. N. Trefethen and D. Bau, III, *Numerical Linear Algebra*, SIAM, 1997: Lecture 27 (Rayleigh Quotient, Inverse Iteration), Algorithm 27.1 (Power Iteration), pp. 202–209, DOI: <https://doi.org/10.1137/1.9780898719574>.
- W. Kahan, "Pracniques: Further Remarks on Reducing Truncation Errors," *Communications of the ACM* 8(1), 1965, p. 40. DOI: <https://doi.org/10.1145/363707.363723>.
- Blood language repository and documentation: <https://github.com/anomalyco/blood>.
