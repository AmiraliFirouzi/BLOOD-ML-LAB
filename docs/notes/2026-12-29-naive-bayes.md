# 2026-12-29: Gaussian Naive Bayes Implementation Notes on Blood 0.0.26

Notes from implementing `ml/naive_bayes.blood`, its tests, and the four-language benchmark.

- **Large-struct `Copy` lint.** A first draft derived `Copy` on `NaiveBayes`
  (two 40-byte `GaussianClass` values plus counts and floor = 104 bytes). `blood lint`
  reported `large_copy_struct` against the 64-byte limit and suggested removing `Copy`;
  removing it kept every test and benchmark call site working because parameters are
  borrowed by default and the smaller `GaussianClass` (40 bytes) remains `Copy`.
- **Math helpers available in `std.f64`.** `std.f64.PI`, `std.f64.ln`, `std.f64.log1p`,
  and `std.f64.exp` are available and were used for stable Gaussian log densities and
  log-sum-exp loss evaluation. The same formulas with C `log`/`log1p`/`exp` and Python
  `math` matched to within `1.11e-16` across the 10-floor sweep.
- **Deterministic quasi-Gaussian data.** The benchmark builds standardized Irwin-Hall
  variables from 12 hash-mixer uniforms (`sum - 6`) scaled by `1.25`; this avoids
  transcendental functions in data generation so all four languages see bit-identical
  inputs, while giving mean 0 and variance 1 per feature.
- **Parity.** All 98 project tests (62 unit, 29 comprehensive, 7 integration) pass natively
  and on the VM engine; `blood lint` reports 0 findings. All 16 benchmark fields agree
  across Blood, C, Python, and NumPy (spread 0); the sweep's maximum log-loss spread is
  `1.11e-16` and discrete predictions are identical at all ten floors.
