# Roadmap: Algorithm Ladder and Comparison Plan

Each step is one algorithm implemented from scratch in `ml/`, with tests, a Blood benchmark, comparison baselines, figures, and a report. Steps are ordered by difficulty; a step starts only when the previous one meets the definition of done in [PROJECT.md](PROJECT.md).

| Step | Algorithm | Blood features exercised | Compared with | Status |
| --- | --- | --- | --- | --- |
| 0 | Setup, language survey, hello project | install, `check`, `test` (native and VM), `lint`, package layout | — | done |
| 1 | Simple linear regression: closed form and gradient descent | stateful `loop`, `fails`, error enums, numerical tests | C, Python, NumPy | done |
| 2 | Descriptive statistics and metrics: mean, variance, covariance, correlation, MSE, MAE, R² | slices, stable summation (Kahan), generics | C, Python, NumPy | done |
| 3 | Binary logistic regression: sigmoid, cross-entropy, accuracy | `std.f64.exp`, `Option`, structured data | C, Python, NumPy | done |
| 4 | k-nearest neighbours | sorting, distances, tie handling | C, Python, NumPy | done |
| 5 | k-means clustering (Lloyd with a fixed seed) | `std.rand.seeded`, vector data; later compare with Blood's own `pkg/kmeans` | C, Python, NumPy | done |
| 6 | Decision tree (CART with Gini impurity) | recursive enums, sorting, exact rational comparisons | C, Python, NumPy | done |
| 7 | Gaussian Naive Bayes | classes, two-pass moments, Kahan sums, log-space posterior | C, Python, NumPy | done |
| 8 | Principal component analysis (PCA) with power iteration | numerical linear algebra, convergence and accuracy | C, Python, NumPy | done |
| 9 | Small neural network (MLP) with backpropagation | structs, vector parameters, finite-difference checks | C, Python, NumPy | done |
| 10 | Optimization: SIMD with `std.simd`, `blood bench` and `blood profile` | `@budget`, memory, hidden clones | C, NumPy, plain Blood | next |
| 11 | Data pipeline on a real dataset with `pkg/csv` | Blood's bundled packages | Python (pandas/NumPy) | planned |
| 12 | FFI comparison: BLAS-backed version versus pure Blood | `ffi`, cost of the language boundary | C (BLAS) | idea |

## Comparison dimensions

For every algorithm, besides runtime, record the following so the picture is complete:

- Runtime: minimum, median, and mean over several runs (computation region only), plus the raw per-run samples as a normalized distribution chart.
- Numerical parity of outputs with an explicit tolerance, checked at the final output and (for iterative or sweep algorithms) at every epoch or parameter value.
- Lines of algorithm code per language (excluding tests and comments).
- Build time and executable size for Blood and C.
- Peak memory (added in later steps).
- Qualitative notes: syntax, compiler diagnostics, ownership friction, tooling.

## Ideas for later comparison work

- Add Rust and Go baselines once their toolchains are available on the test machine.
- Measure the effect of `--release` versus `--dev` and of `--lto` on Blood.
- Run the same algorithms on Linux or WSL to compare platforms.
- Test memory limits and `@budget` on allocation-heavy algorithms.
- Publish failures: every Blood version change that breaks code gets a dated note with the exact error and workaround.
