# Registered Test Inventory

Last updated: 2026-12-29, Blood 0.0.26

This is the official registry of project tests. Every new test must be registered here, and its name must exactly match the output of `blood test ml tests/integration --list`. There are three levels: `unit`, `comprehensive`, and `integration`. Full rules are in Section 5 of [PROJECT.md](PROJECT.md).

## Status summary

| Level | Count | Command | Status |
| --- | ---: | --- | --- |
| Unit (`unit`) | 44 | `blood test ml tests/integration --tag unit` | all pass |
| Comprehensive (`comprehensive`) | 21 | `blood test ml tests/integration --tag comprehensive` | all pass |
| Integration (`integration`) | 5 | `blood test ml tests/integration --tag integration` | all pass |
| Total | 70 | `blood test ml tests/integration` and `blood test ml tests/integration --engine vm` | 70 of 70 in both modes; `blood lint` reports 0 findings |

## Linear regression (`LR`)

Unit and comprehensive test file: `ml/linear_regression_tests.blood`

| ID | Test name | Level | What it guarantees |
| --- | --- | --- | --- |
| LR-U1 | `closed form recovers y = 2x + 1` | unit | The closed form on five noiseless points returns exactly `w = 2` and `b = 1`, and `predict(10) = 21` (tolerance `1e-12`). |
| LR-U2 | `closed form matches hand-computed least squares` | unit | The closed form on four points matches the hand-computed `w = 0.8` and `b = 1.5`, and `predict(5) = 5.5`. |
| LR-U3 | `mse is zero on a perfect fit and exact on the zero model` | unit | `mse` is zero on a perfect fit, exactly 33 on the zero model for `y = 2x + 1`, and zero on an empty slice. |
| LR-U4 | `empty data is refused by both fitters` | unit | Both fitters return `FitError.Empty` for empty data. |
| LR-U5 | `bad options are refused` | unit | Gradient descent returns `FitError.BadOption` for `epochs = 0`, zero rate, negative rate, and `NaN` rate. |
| LR-U6 | `overflowing descent is reported, not returned` | unit | With rate `1e308` and 10 epochs, `FitError.Overflow` is returned instead of an invalid model. |
| LR-U7 | `linear batch gradient matches hand computation and refuses invalid input` | unit | `linear_batch_gradient` on five points gives `(-14, -5)` at the zero model, `(-11.5, -4.25)` at `w = 0.5, b = -0.25`, and `(0, 0)` on the exact fit (tolerance `1e-12`); empty data returns `FitError.Empty` and a `NaN` feature returns `FitError.Overflow`. |
| LR-C1 | `gradient descent converges to the closed form on clean data` | comprehensive | Gradient descent (2000 epochs, rate `0.05`) on clean data matches the closed form and reaches `w = 2`, `b = 1` within `1e-6`. |
| LR-C2 | `gradient descent converges to the closed form on noisy data` | comprehensive | On four noisy points (5000 epochs, rate `0.05`) it matches the closed-form `w = 0.8`, `b = 1.5` within `1e-6`. |
| LR-C3 | `constant x is degenerate for the closed form but predictable by descent` | comprehensive | For constant `x`, the closed form returns `FitError.Degenerate`, while gradient descent predicts the mean of `y` (tolerance `1e-6`). |

Integration test file: `tests/integration/linear_regression_pipeline_tests.blood`

| ID | Test name | Level | What it guarantees |
| --- | --- | --- | --- |
| LR-I1 | `train/test pipeline: closed form and descent generalize to the held-out slice` | integration | On 200 deterministic noisy points split 140 train / 60 test: the closed form returns `w = 2.002853644136363` and `b = 1.4997989328901622`, gradient descent (3000 epochs, rate `0.5`) agrees within `1e-6`, train `mse = 0.008978236324531342`, test `mse = 0.009142985041602781`, and the generalization gap stays below `0.001`. |

## Descriptive statistics and metrics (`DS`)

Statistics test file: `ml/stats_tests.blood`

| ID | Test name | Level | What it guarantees |
| --- | --- | --- | --- |
| DS-U1 | `mean of small samples matches hand computation` | unit | `mean` returns 2.5 and 5.0 on two hand-computed samples and 7.0 on a single value (tolerance `1e-15`). |
| DS-U2 | `variance, sample variance and std_dev match hand computation` | unit | `variance`, `sample_variance` and `std_dev` match hand-computed values (`1.25`, `1.6666666666666667`, `1.118033988749895` and `4.0`, `4.571428571428571`, `2.0`); a single value has zero variance and zero deviation. |
| DS-U3 | `covariance and correlation match hand computation` | unit | `covariance` is 1.2 and `correlation` is 0.7745966692414834 on a five-point pair; reversing one sample negates the correlation; a flat sample has zero covariance. |
| DS-U4 | `perfect linear relationships have correlation 1 and -1` | unit | Pearson correlation is `1.0` for `y = 2x + 1` and `-1.0` for a decreasing line (tolerance `1e-12`). |
| DS-U5 | `empty and too-short inputs are refused` | unit | Empty input returns `StatsError.Empty` for all six statistics; `sample_variance` on one value returns `StatsError.TooFew`. |
| DS-U6 | `mismatched lengths are refused` | unit | `covariance` and `correlation` return `StatsError.LengthMismatch` when input lengths differ. |
| DS-U7 | `constant input has zero variance and undefined correlation` | unit | A constant sample has zero variance; `correlation` with a constant input (or two single values) returns `StatsError.ZeroVariance`. |
| DS-U8 | `non-finite inputs or results are refused` | unit | Overflowing sums, squared deviations, `NaN` values and `INFINITY` produce `StatsError.NotFinite` instead of a value. |
| DS-U9 | `mse, mae and r2 match hand computation` | unit | On four points, `mse = 0.375`, `mae = 0.5`, `r2 = -0.2`. |
| DS-U10 | `perfect predictions give zero error and r2 of one` | unit | Exact predictions give `mse = 0`, `mae = 0`, `r2 = 1`; a constant shift of +1 on five values gives `mse = 1`, `mae = 1`, `r2 = 0.5`. |
| DS-U11 | `predicting the target mean gives r2 of zero` | unit | Predicting the target mean gives `mse = 1.25`, `mae = 1.0`, `r2 = 0.0`. |
| DS-U12 | `empty and mismatched inputs are refused` | unit | `mse`, `mae` and `r2` return `MetricError.Empty` on empty input and `MetricError.LengthMismatch` on unequal lengths. |
| DS-U13 | `constant targets are refused by r2 but accepted by mse and mae` | unit | Constant targets still give `mse = mae = 0.6666666666666666`, while `r2` returns `MetricError.ConstantTarget`. |
| DS-U14 | `non-finite metric inputs or results are refused` | unit | `NaN` inputs, overflowing squared errors and a non-finite `SS_tot` produce `MetricError.NotFinite`. |
| DS-C1 | `large offsets do not destroy variance accuracy` | comprehensive | Values around `1e9` with unit spacing keep `variance = 1.25`, `sample_variance = 1.6666666666666667` and `std_dev = 1.118033988749895` (tolerance `1e-12`); constant offset data has zero variance and undefined correlation. |
| DS-C2 | `correlation is invariant under positive affine transforms` | comprehensive | On an eight-point pair with `r = 0.9511897312113419`, `10y − 7` leaves `r` unchanged and `−2y + 1` negates it (tolerance `1e-12`). |
| DS-C3 | `population and sample statistics satisfy their identities on a longer series` | comprehensive | On 100 symmetric values (`−12.375 … 12.375`): `mean = 0`, `variance = 52.078125`, `sample_variance = variance·100/99`, scaling by 2 quadruples variance, doubles covariance, and keeps correlation 1. |
| DS-C4 | `mse and mae are symmetric and r2 is scale-free` | comprehensive | `mse` and `mae` are symmetric in their arguments; scaling targets and predictions by `3x − 5` leaves `r2` unchanged and multiplies `mse` by 9 (tolerance `1e-12`). |
| DS-C5 | `r2 equals one minus mse over target variance` | comprehensive | On 200 deterministic points, `r2 = 1 − mse / variance(targets)` within `1e-12`, and `0.99 < r2 < 1.0`. |

Integration test file: `tests/integration/descriptive_stats_pipeline_tests.blood`

| ID | Test name | Level | What it guarantees |
| --- | --- | --- | --- |
| DS-I1 | `fit, predict and score pipeline on the held-out slice` | integration | On 240 deterministic noisy points (`y = -1.5x + 4 + noise`) split 160 train / 80 test: closed-form `w = -1.496166842454782` and `b = 3.9993548576116247` (tolerance `1e-9`), held-out `mse = 0.015309942128952325`, `mae = 0.10689845306457299`, `r2 = 0.969735544450447`; the model's own `mse` equals `ml.mse` within `1e-12`; training target mean `5.211249999999998`, standard deviation `1.387754418616237`, and correlation with features `-0.9959058417334151`. |

## Binary logistic regression (`LG`)

Unit and comprehensive test file: `ml/logistic_regression_tests.blood`

| ID | Test name | Level | What it guarantees |
| --- | --- | --- | --- |
| LG-U1 | `sigmoid matches known values` | unit | `sigmoid(0) = 0.5`, known values at `±1` and `±2` within `1e-15`, and `sigmoid(1.5) + sigmoid(-1.5) = 1`. |
| LG-U2 | `sigmoid is stable for large inputs and refuses non-finite values` | unit | `sigmoid(±1000)` is exactly `1.0` and `0.0`, `sigmoid(-40)` is positive and below `1e-16`, and `±∞`/`NaN` return `LogisticError.NotFinite`. |
| LG-U3 | `batch gradient matches hand computation at the zero model` | unit | On two samples with the zero model, the gradient is exactly `(-0.25, 0.5, 0.0)`. |
| LG-U4 | `batch gradient matches hand computation at a non-zero model` | unit | On four samples with `w1 = 0.5, w2 = -0.25, b = 0.1`, the gradient is `(-0.30757406737828125, -0.10334560527066747, 0.03935354861390661)`. |
| LG-U5 | `probability, log loss and accuracy match hand computation` | unit | Probabilities `0.6456563062257954`, `0.46257015465625045`, `0.5866175789173301`, threshold predictions, `log_loss = 0.5531960503709317` and `accuracy = 1.0` on four hand-computed samples. |
| LG-U6 | `the 0.5 threshold classifies a tie as positive` | unit | A zero model on `(0, 0)` gives probability exactly `0.5`, predicts true, and scores 1.0 / 0.0 against true / false labels. |
| LG-U7 | `empty data is refused` | unit | `batch_gradient`, fit, `log_loss` and `accuracy` return `LogisticError.Empty` on empty input. |
| LG-U8 | `logistic bad options are refused` | unit | Fit returns `LogisticError.BadOption` for `epochs = 0`, zero rate, negative rate and `NaN` rate. |
| LG-U9 | `logistic non-finite inputs or results are refused` | unit | `NaN` samples, overflowing scores and overflowing updates return `LogisticError.NotFinite` instead of a value. |
| LG-C1 | `batch gradient matches central finite differences of log loss` | comprehensive | On 12 deterministic samples the analytic gradient matches the central difference `(L(θ+h) − L(θ−h)) / 2h` with `h = 1e-5` in all three components within `1e-6`; gradient `w1 = 0.03872425235684429` and loss `0.6617269328787071` are pinned to `1e-12`. |
| LG-C2 | `gradient descent converges on linearly separable data` | comprehensive | On 80 points in two clean clusters, 300 epochs (rate `0.5`) reach accuracy `1.0`, loss `0.0025759088843933142`, `w1 = 2.562839212805907`, `w2 = 2.562530783016317`, `b = 0.005528040892714558` (tolerance `1e-6`); zero-model loss is `ln 2`. |
| LG-C3 | `gradient descent cannot fit XOR` | comprehensive | On a five-point non-separable XOR set (one corner duplicated), 1000 epochs reach only accuracy `0.4` and loss `0.6490719764115097` (tolerance `1e-6`); the loss stays between `0.6` and `0.7`. |
| LG-C4 | `constant labels converge to that class` | comprehensive | With ten all-true samples, 500 epochs reach accuracy `1.0`, loss `0.003500933441266875` (tolerance `1e-6`) and every predicted probability exceeds `0.99`. |

Integration test file: `tests/integration/logistic_regression_pipeline_tests.blood`

| ID | Test name | Level | What it guarantees |
| --- | --- | --- | --- |
| LG-I1 | `logistic pipeline: fit, threshold and score on the held-out slice` | integration | On 300 deterministic overlapping points split 200 train / 100 test, after 100 epochs (rate `0.5`): `w1 = 2.564074731145848`, `w2 = 2.7183001793905857`, `b = 0.06718638617350453` (tolerance `1e-9`), train loss `0.0858045475666086` with accuracy `0.975`, holdout loss `0.1202953970557777` with accuracy `0.96`, generalization gap `0.0345` below `0.05`, zero-model train loss `ln 2`, and holdout accuracy above `0.9`. |

## k-Nearest Neighbours (`KN`)

Unit and comprehensive test file: `ml/k_nearest_neighbors_tests.blood`

| ID | Test name | Level | What it guarantees |
| --- | --- | --- | --- |
| KN-U1 | `squared distance and distance match the 3-4-5 triangle` | unit | `squared_distance((0,0),(3,4)) = 25` and `distance = 5`, with zero distance for identical points. |
| KN-U2 | `k=1 returns the nearest neighbor and breaks distance ties by lower index` | unit | Two equidistant training points at distance 1: the label of the lower index wins, and swapping their order swaps the prediction. |
| KN-U3 | `odd k uses majority vote and an even-k vote tie takes the nearest label` | unit | On five hand-placed neighbours: `k = 3` gives true (2–1), `k = 5` gives false (2–3), and `k = 4` resolves a 2–2 tie with the nearest neighbour's label (true). |
| KN-U4 | `accuracy and predict_all match hand computation` | unit | Three queries on four hand-placed points give predictions `[true, false, true]` and accuracy `0.6666666666666666` for both `k = 1` and `k = 3` (tolerance `1e-15`). |
| KN-U5 | `k equal to the training size uses the global majority label` | unit | With 2 true and 3 false training labels and `k = 5`, far-away queries are predicted false. |
| KN-U6 | `empty training or query input is refused` | unit | `predict`, `predict_all` and `accuracy` return `KnnError.Empty` when the training set or the query slice is empty. |
| KN-U7 | `k of zero or larger than the training set is refused` | unit | `k = 0` and `k = n + 1` return `KnnError.BadK` for `predict`, `predict_all` and `accuracy`. |
| KN-U8 | `non-finite coordinates and overflowing distances are refused` | unit | NaN coordinates in a training or query sample, and `±1e308` distances that overflow to infinity, return `KnnError.NotFinite`. |
| KN-C1 | `k=1 memorizes XOR while k=3 fails on the same four points` | comprehensive | On the four XOR points, training accuracy is `1.0` with `k = 1` and `0.0` with `k = 3`. |
| KN-C2 | `cleanly separated clusters stay fully accurate for k=1, 3 and 5` | comprehensive | Two clusters around `(2,2)` and `(-2,-2)` (40 train, 20 queries) are classified with accuracy `1.0` for `k = 1, 3, 5`. |
| KN-C3 | `predictions do not depend on training order when there are no ties` | comprehensive | Reversing 120 training points leaves all 40 `predict_all(..., 5)` predictions unchanged. |
| KN-C4 | `holdout accuracy matches reference values across k` | comprehensive | On 300 deterministic points (200 train / 100 queries, spread 1.4): accuracy `0.90` (`k = 1`), `0.91` (`k = 3`), `0.91` (`k = 5`), `0.89` (`k = 7`), `0.89` (`k = 9`) within `1e-12`; `k = 5` predicts 51 positives and `predict_all[0]` equals `predict` for the first query. |

Integration test file: `tests/integration/k_nearest_neighbors_pipeline_tests.blood`

| ID | Test name | Level | What it guarantees |
| --- | --- | --- | --- |
| KN-I1 | `k-NN pipeline: train/test split and accuracy across k` | integration | On 300 deterministic overlapping points split 200 train / 100 queries: accuracy `0.90` (`k = 1`), `0.91` (`k = 3`), `0.91` (`k = 5`), accuracy above `0.85` for `k = 5`, 51 predicted positives, and agreement between `predict_all` and `predict` on the first query. |

## k-Means clustering (`KM`)

Unit and comprehensive test file: `ml/k_means_tests.blood`

| ID | Test name | Level | What it guarantees |
| --- | --- | --- | --- |
| KM-U1 | `Lloyd with given centroids matches a hand-computed clustering` | unit | On four 2D points with initial centroids `(0,0)` and `(4,4)`, `fit_kmeans_from` returns centroids `(0,0.5)` and `(4,4.5)`, labels `[0,0,1,1]`, counts `[2,2]`, inertia `1.0`, 2 iterations and history `[1.0, 1.0]` (tolerance `1e-12`). |
| KM-U2 | `k=1 recovers the global mean and total squared deviation` | unit | On 1D points `[0,2,4]`, `k = 1` returns centroid `2.0`, labels `[0,0,0]`, inertia `8.0`, 2 iterations and history `[8.0, 8.0]`. |
| KM-U3 | `nearest-centroid ties go to the lower index and assign_kmeans agrees` | unit | On points `[0,4,2]` with initial centroids `[0,4]`, the tie point joins cluster 0: final centroids `[1,4]`, labels `[0,1,0]`, counts `[2,1]`, inertia `2.0`; `assign_kmeans` on `[0.9,2.5,3.1]` gives `[0,0,1]` (2.5 is a tie). |
| KM-U4 | `empty clusters are refilled deterministically from the farthest sample` | unit | On points `[0,2,2]` with initial centroids `[0,5]`, cluster 1 is emptied then refilled from the farthest tie at the lower index; final centroids `[0,2]`, labels `[0,1,1]`, counts `[1,2]`, inertia `0.0`, 3 iterations and history `[2.0,0.0,0.0]`. |
| KM-U5 | `fit_kmeans refuses invalid input with explicit error variants` | unit | `fit_kmeans` returns `Empty` on empty data, `BadDims` for `dims = 0` or a length not divisible by `dims`, `BadK` for `k = 0` or `k > n`, `BadOption` for `max_iter = 0`, `NotFinite` for a NaN feature, and `Overflow` for `±1e308` coordinates whose distance overflows. |
| KM-U6 | `fit_kmeans_from and assign_kmeans refuse invalid input` | unit | `fit_kmeans_from` returns `BadCentroids` for empty or wrong-length centroid blocks, `BadOption` for zero iterations, `NotFinite` for an infinite centroid and `BadK` when there are more centroids than points; `assign_kmeans` returns `BadCentroids` for an inconsistent model, `Empty` on empty data, `BadDims` on a partial row and `NotFinite` for a NaN row. |
| KM-C1 | `seeded fit recovers three well-separated blobs deterministically` | comprehensive | On 120 deterministic 2D points (40 around each of `(0,0)`, `(10,0)`, `(0,10)`), `fit_kmeans(..., 2, 3, 50, 42)` gives counts `[40,40,40]`, 2 iterations, inertia `79.19782520594266` (tolerance `1e-9`), centroids within `0.1` of the true centers, and a repeated call returns bit-identical centroids, labels, inertia, and history. |
| KM-C2 | `Lloyd from given centroids is invariant to sample order` | comprehensive | Reversing the 1D points `[0,0.5,1,10,10.5,11]` with given centroids `[0,10]` produces the same centroids `[0.5,10.5]`, counts, iteration count (2), and inertia `1.0` within `1e-12`; labels are reversed accordingly. |
| KM-C3 | `all-equal points converge with zero inertia and no empty cluster division` | comprehensive | Ten copies of `(2,3)` with `k = 3`, seed 7 and 10 iterations converge to three identical centroids `(2,3)`, positive counts summing to 10, inertia `0.0`, 2 iterations and history `[0.0,0.0]`. |
| KM-C4 | `k equal to the sample count gives one point per centroid and zero inertia` | comprehensive | Six distinct 2D points with `k = 6` and seed 5 give counts `[1,1,1,1,1,1]`, inertia `0.0`, 2 iterations, and every centroid equals an input row. |
| KM-C5 | `inertia history is non-increasing and ends at the final objective` | comprehensive | On 90 overlapping deterministic points with `k = 3`, seed 11 and 50 iterations, `iterations > 2`, `history.len() == iterations`, consecutive inertias never increase (tolerance `1e-9`), the last history entry equals `inertia` within `1e-12`, inertia is positive, all counts are positive and sum to 90. |

Integration test file: `tests/integration/k_means_pipeline_tests.blood`

| ID | Test name | Level | What it guarantees |
| --- | --- | --- | --- |
| KM-I1 | `k-means pipeline: fit, assign holdout and score against a baseline` | integration | On 240 deterministic 2D points around `(0,0)`, `(3,0)`, `(0,3)` with spread 1.4, split 160 train / 80 holdout: `fit_kmeans(train, 2, 3, 50, 19)` returns 7 iterations, counts `[54,53,53]`, inertia `204.66586068287424` (tolerance `1e-9`); holdout assignment gives mean squared distance `1.4711493246427956` versus `5.821935187448171` for the single-centroid baseline (tolerance `1e-9`), below `0.5 * baseline`, and all 80 holdout points map to their generator cluster. |

## How to register a new test

1. Write the test in the `*_tests.blood` file of the algorithm (or in `tests/integration/` for integration) and tag it above the `test` block: `@tag("unit")`, `@tag("comprehensive")`, or `@tag("integration")`.
2. Choose the next ID with the algorithm prefix (for example `DS-U15`).
3. Add its row with the exact test name to the table in this document.
4. Run `blood test ml tests/integration --list` and confirm the test name appears in the list.
5. Run `blood test ml tests/integration`, `blood test ml tests/integration --engine vm`, and `blood lint`, and update the status in this document.
