# Real Tabular Datasets: WDBC and Ionosphere (Two-PC Pipeline Pilot)

**Date:** 2026-12-30 **Scope:** real-data training and evaluation of the Blood library
(two-component PCA plus logistic regression, Gaussian naive Bayes, k-NN, CART, and MLP)
**Status:** complete; all 144 registered tests pass natively and on the VM engine.

## 1. Data and provenance

Two small public binary-classification datasets are committed under
[`datasets/`](../../datasets/README.md), each under the Creative Commons Attribution 4.0
International license (CC BY 4.0):

- **Breast Cancer Wisconsin (Diagnostic)** — `datasets/wdbc.csv`, 569 rows, 30 numeric
  features, 357 benign / 212 malignant. UCI Machine Learning Repository dataset 17,
  DOI [10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B); creators Wolberg, Mangasarian,
  Street, and Street (1993). Committed SHA-256 (canonical LF bytes):
  `9dc3ead392926fbfab60899eb1d77efc3bd03afe10b3d8d9800319ae64866896`.
- **Johns Hopkins Ionosphere** — `datasets/ionosphere.csv`, 351 rows, 34 numeric features,
  225 `g` (good radar return) / 126 `b` (bad). UCI dataset 52,
  DOI [10.24432/C5W01B](https://doi.org/10.24432/C5W01B); creators Sigillito, Wing, Hutton,
  and Baker (1989). Committed SHA-256 (canonical LF bytes):
  `a0fc5e23b417f45b099955915a3d246d9731a68cf6792e5e8538fb2f14f8c6e0`.

Exact download URLs, raw and committed SHA-256 checksums, transformations (WDBC drops the
ID column, header added, label moved last), and license attribution are recorded in
[`datasets/README.md`](../../datasets/README.md). `scripts/real_data_study.py` verifies both
committed checksums before every run (normalizing a CRLF Windows checkout to canonical LF
bytes and rejecting mixed line endings).

## 2. Protocol: two-PC pipeline pilot

The Blood package `bench.real_data` (`benchmarks/blood/real_data/main.blood`) reads the CSV,
performs no external-library calls, and runs the following pipeline in Blood:

1. **Splits.** Without a seed argument it uses a deterministic systematic split (every
   fourth sample of each class in file order to the holdout set) as a reproducibility smoke
   test: 426/143 train/holdout for WDBC and 262/89 for Ionosphere. With a seed argument it
   performs a seeded stratified 75/25 split: each class is shuffled with
   `std.rand.seeded(seed)` (SplitMix64; false class seeded with `seed`, true class with
   `seed + 1000003`) and its last floor-quarter goes to holdout. All reported accuracy/log-loss
   evidence uses **10 seeds, 1..10**, and reports mean ± sample standard deviation with
   percentile-bootstrap 95% confidence intervals of the mean (2000 resamples).
2. **Standardization.** Training mean and population standard deviation per feature
   (standard deviation floored at `1e-12`); both splits are transformed with training
   statistics.
3. **PCA.** `ml.fit_pca` on the standardized training matrix with `components = 2`,
   `max_iter = 1000`, `tol = 1e-10`; training and holdout projections use the training
   eigenvectors, and the two scores are whitened by dividing by `sqrt(eigenvalue)`.
4. **Two-feature classifiers.** Because the current library classifiers accept two features
   (`ml.Sample { x1, x2, label }`), they are trained on the two whitened PCA scores:
   logistic regression (300 epochs, learning rate `1.0`), Gaussian naive Bayes (variance
   floor `1e-6`), k-NN (`k = 5`), CART (`max_depth = 5`, `min_samples_leaf = 5`), and MLP
   (`hidden = 8`, 500 epochs, learning rate `1.0`, seed `7`).
5. **Verification.** For the systematic smoke split and for every one of the 10 seeded
   splits, `scripts/real_data_study.py` independently recomputes the split (including the
   same SplitMix64 shuffle), standardization, covariance eigenvalues, explained-variance
   ratios, and majority accuracy with NumPy. Blood's PCA ratios agree with the NumPy
   eigenvalue reference to `3.05e-16` (WDBC systematic), `1.11e-16` (Ionosphere systematic),
   and below `1e-9` on every seeded split.

Hyperparameters are fixed a priori, not tuned on holdout data. This is explicitly a
**two-principal-component pipeline pilot**, not a claim about each classifier's ceiling on
the full 30/34 features; d-dimensional classifier APIs are tracked as `GEN-09` in the
backlog. No timings are claimed from this small study.

## 3. Results

### 3.1 Systematic smoke split (reproducibility reference)

| Dataset | Train / holdout | PCA variance PC1 / PC2 | Majority | Logistic | Gaussian NB | k-NN | CART | MLP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WDBC | 426 / 143 | 43.75% / 19.18% | 0.6294 | 0.9371 | 0.8951 | 0.9301 | 0.9231 | 0.9510 |
| Ionosphere | 262 / 89 | 27.28% / 12.87% | 0.6404 | 0.5843 | 0.6854 | 0.8427 | 0.8652 | 0.7753 |

PCA ran 61 power iterations on WDBC smoke data and 93 on Ionosphere (total across both
components). The two leading components retain 62.93% of standardized WDBC variance and
40.15% of standardized Ionosphere variance.

### 3.2 Repeated seeded stratified 75/25 splits (10 seeds)

Holdout accuracy, mean ± sample standard deviation across seeds (bootstrap 95% CI of the
mean in brackets):

| Dataset | Majority | Logistic | Gaussian NB | k-NN | CART | MLP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WDBC | 0.6268 ± 0.0000 [0.6268, 0.6268] | 0.9430 ± 0.0167 [0.9331, 0.9535] | 0.9113 ± 0.0153 [0.9014, 0.9197] | 0.9246 ± 0.0156 [0.9155, 0.9338] | 0.9338 ± 0.0101 [0.9282, 0.9395] | 0.9479 ± 0.0167 [0.9380, 0.9577] |
| Ionosphere | 0.6437 ± 0.0000 [0.6437, 0.6437] | 0.5908 ± 0.0261 [0.5747, 0.6057] | 0.6724 ± 0.0312 [0.6540, 0.6908] | 0.7793 ± 0.0605 [0.7494, 0.8196] | 0.7816 ± 0.0347 [0.7609, 0.8023] | 0.7333 ± 0.0516 [0.7011, 0.7598] |

Holdout log loss (nats), mean ± standard deviation [bootstrap 95% CI]:

| Dataset | Logistic | Gaussian NB | MLP |
| --- | ---: | ---: | ---: |
| WDBC | 0.1466 ± 0.0235 [0.1339, 0.1609] | 0.2652 ± 0.1473 [0.2105, 0.3612] | 0.1485 ± 0.0299 [0.1314, 0.1657] |
| Ionosphere | 0.6271 ± 0.0285 [0.6103, 0.6432] | 0.6219 ± 0.0393 [0.5979, 0.6426] | 0.5587 ± 0.0329 [0.5402, 0.5791] |

![Real-data holdout accuracy](figures/blood/real_data_accuracy.png)

*Figure 1: mean holdout accuracy across 10 seeded stratified 75/25 splits with 95% bootstrap CIs of the mean, for two-PC pipeline classifiers on WDBC and Ionosphere (`scripts/plot_supplement.py`).*

## 4. Discussion

- **Both datasets are genuinely non-trivial, and repeated splits confirm the WDBC ordering.**
  WDBC has 30 highly correlated morphometric features. Across 10 seeds every classifier beats
  the `0.6268` majority baseline with non-overlapping bootstrap CIs; MLP (`0.9479`) and
  logistic regression (`0.9430`) have the highest means, CART `0.9338`, k-NN `0.9246`, and
  NB `0.9113`. WDBC log loss is about `0.15` nats for logistic/MLP and `0.27` for NB.
- **Ionosphere is harder in a two-dimensional linear subspace, and the repeated splits expose
  variance.** The 34 radar features are only about 40% explained by two PCs. k-NN (`0.7793`
  but large seed SD `0.0605`) and CART (`0.7816 ± 0.0347`) lead; MLP `0.7333`, NB `0.6724`,
  and logistic regression `0.5908` (CI `[0.5747, 0.6057]`, below majority `0.6437`) show the
  weakness of a linear boundary on a truncated two-component representation. This is a
  limitation of the two-feature classifier interface, not a parsing or PCA convergence
  failure: PCA ratios match the independent NumPy reference on every split.
- **The deterministic smoke split is retained only for reproducible telemetry.** Its
  systematic every-fourth-sample rule interleaves labels in file order but is not a random
  sample; the 10-seed repeated stratified splits with bootstrap CIs are the evidence used
  for accuracy statements. With only 10 seeds the bootstrap intervals are coarse and are
  reported as such; nested cross-validation and full-feature classifiers remain future work.

## 5. Limitations

- This is a **two-PC pipeline pilot**, not a full-feature comparison: the classifiers expose
  only two features, reducing 30/34 features to two whitened components discards substantial
  variance (especially on Ionosphere). Implement d-dimensional classifier inputs before
  making broad dataset-level accuracy claims (`GEN-09`).
- Small datasets (569 and 351 rows), 10 seeds, one fixed set of hyperparameters, and no
  calibration/ROC analysis or nested cross-validation; the bootstrap CIs quantify seed-level
  uncertainty only.
- The deterministic systematic split is retained for smoke reproducibility and is not a
  random sample; the seeded splits use a Python-recomputed SplitMix64 shuffle matching the
  Blood implementation.
- No categorical features, missing-value handling, feature selection, or hyperparameter
  search are exercised.
- Only Blood is run on the real datasets here; the fixed-size parity benchmarks establish
  cross-language numerical agreement on deterministic synthetic data, but there is no
  head-to-head wall-clock comparison on these CSVs.
- Licenses were checked on the UCI dataset pages on 2026-12-30; redistribution should retain
  the attribution in [`datasets/README.md`](../../datasets/README.md).

## 6. Reproducibility

```powershell
. .\scripts\env.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\real_data_study.py --seeds 10
python scripts\plot_supplement.py
```

The script verifies both committed dataset checksums, runs the systematic smoke split plus
10 seeded stratified splits per dataset, checks Blood PCA ratios against NumPy on every
split, writes `results/tmp/real_data.json`, and prints the tables above. The Blood binary
can also be run directly from the repository root:

```powershell
.\results\tmp\real_data_blood.exe datasets\wdbc.csv 30 M wdbc 1
.\results\tmp\real_data_blood.exe datasets\ionosphere.csv 34 g ionosphere 1
```
