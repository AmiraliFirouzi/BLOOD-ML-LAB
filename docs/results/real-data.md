# Real Tabular Datasets: WDBC and Ionosphere

**Date:** 2026-12-30 **Scope:** real-data training and evaluation of the Blood library
(PCA plus logistic regression, Gaussian naive Bayes, k-NN, CART, and MLP)
**Status:** complete; all 143 registered tests pass natively and on the VM engine.

## 1. Data and provenance

Two small public binary-classification datasets are committed under
[`datasets/`](../../datasets/README.md), each under the Creative Commons Attribution 4.0
International license (CC BY 4.0):

- **Breast Cancer Wisconsin (Diagnostic)** — `datasets/wdbc.csv`, 569 rows, 30 numeric
  features, 357 benign / 212 malignant. UCI Machine Learning Repository dataset 17,
  DOI [10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B); creators Wolberg, Mangasarian,
  Street, and Street (1993).
- **Johns Hopkins Ionosphere** — `datasets/ionosphere.csv`, 351 rows, 34 numeric features,
  225 `g` (good radar return) / 126 `b` (bad). UCI dataset 52,
  DOI [10.24432/C5W01B](https://doi.org/10.24432/C5W01B); creators Sigillito, Wing, Hutton,
  and Baker (1989).

Exact download URLs, raw and committed SHA-256 checksums, transformations (WDBC drops the
ID column, header added, label moved last), and license attribution are recorded in
[`datasets/README.md`](../../datasets/README.md).

## 2. Protocol

The Blood package `bench.real_data` (`benchmarks/blood/real_data/main.blood`) reads the CSV,
performs no external-library calls, and runs the full in-language pipeline:

1. **Deterministic stratified split:** samples are scanned in file order; every fourth
   sample of each class (counts per class `0, 4, 8, ...`) goes to the holdout set, the rest
   to training. This gives 426/143 train/holdout for WDBC and 262/89 for Ionosphere with
   preserved class proportions.
2. **Standardization:** training mean and population standard deviation per feature
   (standard deviation floored at `1e-12`); both splits are transformed with training
   statistics.
3. **PCA:** `ml.fit_pca` on the standardized training matrix with `components = 2`,
   `max_iter = 1000`, `tol = 1e-10`; training and holdout projections use the training
   eigenvectors. The two scores are whitened by dividing by `sqrt(eigenvalue)`.
4. **Two-feature classifiers:** the current library classifiers take two features
   (`ml.Sample { x1, x2, label }`), so they are trained on the two PCA scores:
   logistic regression (300 epochs, learning rate `1.0`), Gaussian naive Bayes (variance
   floor `1e-6`), k-NN (`k = 5`), CART (`max_depth = 5`, `min_samples_leaf = 5`), and MLP
   (`hidden = 8`, 500 epochs, learning rate `1.0`, seed `7`).
5. **Verification:** `scripts/real_data_study.py` independently recomputes the split,
   standardization, covariance eigenvalues, explained-variance ratios, and majority
   accuracy with NumPy. Blood's PCA ratios agree with the NumPy eigenvalue reference to
   `3.05e-16` (WDBC) and `1.11e-16` (Ionosphere).

Hyperparameters are fixed a priori, not tuned on the holdout set. No timings are claimed
from this small study; it tests that the Blood implementations train, converge, and
classify real, correlated, non-synthetic data.

## 3. Results

| Dataset | Train / holdout | PCA variance PC1 / PC2 | Majority | Logistic | Gaussian NB | k-NN | CART | MLP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WDBC | 426 / 143 | 43.75% / 19.18% | 0.6294 | 0.9371 | 0.8951 | 0.9301 | 0.9231 | 0.9510 |
| Ionosphere | 262 / 89 | 27.28% / 12.87% | 0.6404 | 0.5843 | 0.6854 | 0.8427 | 0.8652 | 0.7753 |

Holdout log losses (nats):

| Dataset | Logistic | Gaussian NB | MLP |
| --- | ---: | ---: | ---: |
| WDBC | 0.14175 | 0.25854 | 0.14226 |
| Ionosphere | 0.60049 | 0.57910 | 0.51649 |

PCA ran 61 power iterations on WDBC and 93 on Ionosphere (total across both components).
The two leading components retain 62.93% of standardized WDBC variance and 40.15% of
standardized Ionosphere variance.

![Real-data holdout accuracy](figures/blood/real_data_accuracy.png)

*Figure 1: holdout accuracy of the majority baseline and five classifiers on the two real datasets, each using the first two whitened PCA components.*

## 4. Discussion

- **Both datasets are genuinely non-trivial.** WDBC has 30 highly correlated morphometric
  features; every classifier beats the `0.6294` majority baseline, with MLP (`0.9510`),
  logistic regression (`0.9371`), and k-NN (`0.9301`) closest; CART reaches `0.9231` and
  NB `0.8951`. The pipeline therefore works end to end on a real medical table, including
  parsing, standardization, PCA convergence, and backpropagation on 30-dimensional data
  reduced to the two-feature API.
- **Ionosphere is harder in a two-dimensional linear subspace.** The 34 radar features are
  only `40%` explained by two components; k-NN (`0.8427`) and CART (`0.8652`) beat majority
  clearly, while NB is `0.6854`, MLP `0.7753`, and logistic regression falls below majority
  at `0.5843`. This is an honest limitation of projecting 34 features to two dimensions
  (forced by the library's two-feature classifier interface), not a parsing or convergence
  failure: PCA ratios match the independent NumPy reference to `1e-16`, and the nonlinear
  classifiers exploit local structure the linear model misses. A future version with
  d-dimensional `Sample` support would allow all 34 features directly; this is recorded in
  the backlog.
- **Accuracy is not the whole story.** WDBC log loss is about `0.14` nats for logistic
  regression and MLP but `0.26` for Gaussian NB; among the components, the linear/MLP
  models are well calibrated on this dataset. On Ionosphere all probability losses remain
  near `0.5-0.6` nats, consistent with the weak two-component representation.
- **Reproducibility is deterministic.** The committed CSV files, fixed split rule, fixed
  seeds, and fixed hyperparameters reproduce every number; there is no random shuffle or
  cross-validation.

## 5. Limitations

- Small datasets (569 and 351 rows) and a single fixed split; no confidence intervals or
  cross-validation, so accuracy differences of a few percentage points are not resolved
  statistically.
- The library's classifiers expose only two features; reducing 30/34 features to two PCA
  components discards variance (especially on Ionosphere) and is not a claim about each
  classifier's ceiling on the full feature space.
- No categorical features, missing-value handling, feature scaling beyond standardization,
  or hyperparameter search are exercised.
- Only Blood is run on the real datasets here; the fixed-size parity benchmarks establish
  cross-language numerical agreement on deterministic data, but there is no head-to-head
  wall-clock comparison on these CSVs.
- Licenses checked on the UCI pages on 2026-12-30; redistribution should retain the
  attribution in [`datasets/README.md`](../../datasets/README.md).

## 6. Reproducibility

```powershell
. .\scripts\env.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\real_data_study.py
python scripts\plot_supplement.py
```

The script writes `results/tmp/real_data.json`, verifies the Blood PCA ratios and majority
baseline against NumPy, and prints the table above. The Blood binary can also be run
directly from the repository root:

```powershell
.\results\tmp\real_data_blood.exe datasets\wdbc.csv 30 M wdbc
.\results\tmp\real_data_blood.exe datasets\ionosphere.csv 34 g ionosphere
```
