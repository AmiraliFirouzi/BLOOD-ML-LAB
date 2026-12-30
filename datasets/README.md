# Real Tabular Datasets

Two small public binary-classification datasets are committed here for the real-data
study in [`docs/results/real-data.md`](../docs/results/real-data.md). Both are distributed
by the UCI Machine Learning Repository under the Creative Commons Attribution 4.0
International license (CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>).
Downloaded on 2026-12-30; the license statements were checked on the UCI dataset pages
on the same date.

## Breast Cancer Wisconsin (Diagnostic) — `wdbc.csv`

- Source: UCI Machine Learning Repository, dataset 17,
  <https://archive.ics.uci.edu/dataset/17/breast-cancer-wisconsin-diagnostic>
- Citation: Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993).
  *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository.
  <https://doi.org/10.24432/C5DW2B>
- License: CC BY 4.0.
- Raw file: `wdbc.data` from
  <https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data>
  (SHA-256 `d606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a`).
- Transformation: dropped the first ID column; the 30 numeric features keep their
  original order and are renamed `f0`..`f29`; the diagnosis column (`M` = malignant,
  `B` = benign) is moved to the last column `label`; a header row was added. No values
  were changed. 569 rows (357 benign, 212 malignant).
- Committed file SHA-256:
  `17abf6ebcae4f43c4637259d4c12630b5e83a70b8e081e57692ae252c6e230c0`.

## Johns Hopkins Ionosphere — `ionosphere.csv`

- Source: UCI Machine Learning Repository, dataset 52,
  <https://archive.ics.uci.edu/dataset/52/ionosphere>
- Citation: Sigillito, V., Wing, S., Hutton, L., & Baker, K. (1989).
  *Ionosphere* [Dataset]. UCI Machine Learning Repository.
  <https://doi.org/10.24432/C5W01B>
- License: CC BY 4.0.
- Raw file: `ionosphere.data` from
  <https://archive.ics.uci.edu/ml/machine-learning-databases/ionosphere/ionosphere.data>
  (SHA-256 `46d52186b84e20be52918adb93e8fb9926b34795ff7504c24350ae0616a04bbd`).
- Transformation: the 34 numeric features keep their original order and are named
  `f0`..`f33`; the final `g`/`b` label column is named `label`; a header row was added.
  No values were changed. 351 rows (225 `g`, 126 `b`).
- Committed file SHA-256:
  `648e4c1c1bb9777d27cf50438c2355e44404cbb594e80f0c2178a06acc4c110a`.

## Processing notes

The Blood real-data runner uses no external ML library: it parses the CSV, splits each
class deterministically for the reproducibility smoke test (every fourth sample per class
to the holdout set) or with a seeded stratified 75/25 shuffle for repeated evaluation,
standardizes features with training mean and population standard deviation (floored at
`1e-12`), fits PCA on the training split, whitens the first two component scores, and then
fits the two-feature classifiers (logistic regression, Gaussian naive Bayes, k-NN, decision
tree, MLP). `scripts/real_data_study.py` verifies both committed SHA-256 checksums before
running. See [`docs/results/real-data.md`](../docs/results/real-data.md) for the protocol
and results.
