# Registered Test Inventory

Last updated: 2027-01-01, Blood 0.0.30

This is the official registry of project tests. Every new test must be registered here, and its name must exactly match the output of `blood test ml tests/integration --list`. There are three levels: `unit`, `comprehensive`, and `integration`. Full rules are in Section 5 of [PROJECT.md](PROJECT.md).

## Status summary

| Level | Count | Command | Status |
| --- | ---: | --- | --- |
| Unit (`unit`) | 104 | `blood test ml tests/integration --tag unit` | all pass |
| Comprehensive (`comprehensive`) | 45 | `blood test ml tests/integration --tag comprehensive` | all pass |
| Integration (`integration`) | 10 | `blood test ml tests/integration --tag integration` | all pass |
| Total | 159 | `blood test ml tests/integration` and `blood test ml tests/integration --engine vm` | 159 of 159 in both modes; `blood lint` reports 0 findings |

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
| LR-U8 | `closed form refuses non-exact constant x and validates inputs before degeneracy` | unit | Repeated `x = 0.1`, `1/3`, and `1000000000.1` return `FitError.Degenerate`; `NaN`/infinite `y` on constant `x` and non-finite `x` return `FitError.Overflow` instead of being masked as degenerate. |
| LR-C1 | `gradient descent converges to the closed form on clean data` | comprehensive | Gradient descent (2000 epochs, rate `0.05`) on clean data matches the closed form and reaches `w = 2`, `b = 1` within `1e-6`. |
| LR-C2 | `gradient descent converges to the closed form on noisy data` | comprehensive | On four noisy points (5000 epochs, rate `0.05`) it matches the closed-form `w = 0.8`, `b = 1.5` within `1e-6`. |
| LR-C3 | `constant x is degenerate for the closed form but predictable by descent` | comprehensive | For constant `x`, the closed form returns `FitError.Degenerate`, while gradient descent predicts the mean of `y` (tolerance `1e-6`). |

| LR-C4 | `centered closed form is accurate at a large offset and mse_checked validates inputs` | comprehensive | On `x` near `1e9`, the centered closed form recovers `w = 2` within `1e-9` and `b = 1` within `1e-6`; `mse_checked` matches `mse`, returns `0` for empty data, and returns `FitError.Overflow` for non-finite model/data or overflowing predictions. |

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
| DS-U8 | `non-finite inputs or results are refused` | unit | Overflowing sums, squared deviations, correlation variance sums and `NaN`/`INFINITY` values produce `StatsError.NotFinite` instead of a value. |
| DS-U9 | `mse, mae and r2 match hand computation` | unit | On four points, `mse = 0.375`, `mae = 0.5`, `r2 = -0.2`. |
| DS-U10 | `perfect predictions give zero error and r2 of one` | unit | Exact predictions give `mse = 0`, `mae = 0`, `r2 = 1`; a constant shift of +1 on five values gives `mse = 1`, `mae = 1`, `r2 = 0.5`. |
| DS-U11 | `predicting the target mean gives r2 of zero` | unit | Predicting the target mean gives `mse = 1.25`, `mae = 1.0`, `r2 = 0.0`. |
| DS-U12 | `empty and mismatched inputs are refused` | unit | `mse`, `mae` and `r2` return `MetricError.Empty` on empty input and `MetricError.LengthMismatch` on unequal lengths. |
| DS-U13 | `constant targets are refused by r2 but accepted by mse and mae` | unit | Constant targets still give `mse = mae = 0.6666666666666666`, while `r2` returns `MetricError.ConstantTarget`. |
| DS-U14 | `non-finite metric inputs or results are refused` | unit | `NaN` inputs, overflowing squared errors and a non-finite `SS_tot` produce `MetricError.NotFinite`. |
| DS-U15 | `non-exact constant samples have exact zero variance and undefined correlation` | unit | Repeated `0.1` and `1/3` samples give exact `0.0` for `variance`, `sample_variance`, `std_dev`, and `covariance`; `correlation` with either constant input returns `StatsError.ZeroVariance`; non-finite constant inputs still return `NotFinite`. |
| DS-U16 | `r2 refuses non-exact constant targets and checks finiteness first` | unit | Repeated `0.1` and `1/3` targets return `MetricError.ConstantTarget`; a `NaN` target or prediction with otherwise constant targets returns `MetricError.NotFinite`. |
| DS-C1 | `large offsets do not destroy variance accuracy` | comprehensive | Values around `1e9` with unit spacing keep `variance = 1.25`, `sample_variance = 1.6666666666666667` and `std_dev = 1.118033988749895` (tolerance `1e-12`); constant offset data has zero variance and undefined correlation. |
| DS-C2 | `correlation is invariant under positive affine transforms` | comprehensive | On an eight-point pair with `r = 0.9511897312113419`, `10y − 7` leaves `r` unchanged and `−2y + 1` negates it; at scale `1e153` the correlations are `+1` and `−1` without cross-product overflow (tolerance `1e-12`). |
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
| LG-U5 | `probability, log loss and accuracy match hand computation` | unit | Probabilities `0.6456563062257954`, `0.46257015465625045`, `0.5866175789173301`, logit-sign predictions, `log_loss = 0.5531960503709317` and `accuracy = 1.0` on four hand-computed samples. |
| LG-U6 | `the 0.5 threshold classifies a tie as positive` | unit | A zero model on `(0, 0)` gives probability exactly `0.5`, predicts true, and scores 1.0 / 0.0 against true / false labels. |
| LG-U7 | `empty data is refused` | unit | `batch_gradient`, fit, `log_loss` and `accuracy` return `LogisticError.Empty` on empty input. |
| LG-U8 | `logistic bad options are refused` | unit | Fit returns `LogisticError.BadOption` for `epochs = 0`, zero rate, negative rate and `NaN` rate. |
| LG-U9 | `logistic non-finite inputs or results are refused` | unit | `NaN` samples, overflowing scores and overflowing updates return `LogisticError.NotFinite` instead of a value. |
| LG-U10 | `large-logit loss keeps its tail and predict uses the logit sign` | unit | Logit `±100` gives matching-label loss positive and below `1e-40` and opposite-label loss `100.0`; at `b = -1e-17`, `0`, `+1e-17`, probability is `0.5` while `predict` is `false`, `true`, `true`. |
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

## Decision tree classification (`DT`)

Unit and comprehensive test file: `ml/decision_tree_tests.blood`

| ID | Test name | Level | What it guarantees |
| --- | --- | --- | --- |
| DT-U1 | `a hand-computed split chooses the midpoint threshold` | unit | On four separable points, feature 0 with midpoint threshold `3.0` gives 3 nodes, 2 leaves, depth 2, two pure leaves (2 samples each) and accuracy `1.0`. |
| DT-U2 | `majority leaves break ties toward false and pure nodes stop early` | unit | A depth-1 2–2 node predicts `false`, a depth-1 3–1 node predicts `true`, and a pure 3-point node stops as a leaf with its sample count (`1` node, `1` leaf). |
| DT-U3 | `equal scores keep the lower feature and lower threshold` | unit | On the four-point XOR set a depth-2 tree picks root feature 0 threshold `0.5` with 3 nodes, 2 leaves, both leaves `false` and accuracy `0.5`; on `[0F,1T,2T,3F]` the tied best scores keep threshold `0.5` (accuracy `0.75`). |
| DT-U4 | `min_samples_leaf and max_depth bound the fitted tree` | unit | With `min_samples_leaf = 2` the pure `0,1` vs `2,3,4` split at threshold `1.5` gives 3 nodes and accuracy `1.0`; `min_samples_leaf = 3` or `max_depth = 1` leaves a `true` root leaf with accuracy `0.6`. |
| DT-U5 | `duplicate values stay together and adjacent floats split at the lower value` | unit | Repeated `0` and `1` values split only at `0.5` (both leaves `false`, accuracy `0.5`); adjacent floats `2.0` and `2.0000000000000004` split at threshold `2.0` and separate both samples with accuracy `1.0`. |
| DT-U6 | `fit_decision_tree refuses empty data, bad options and non-finite features` | unit | `fit_decision_tree` returns `Empty` on empty data, `BadOption` for `max_depth = 0`, `min_samples_leaf = 0`, or `min_samples_leaf > n`, and `NotFinite` for NaN, `+inf`, and `-inf` features. |
| DT-U7 | `predict and accuracy refuse non-finite or empty evaluation data` | unit | `predict` returns `NotFinite` for NaN/`inf` samples; `accuracy` returns `Empty` for an empty slice and `NotFinite` for any non-finite evaluation sample. |
| DT-U8 | `exact rational ordering and checked split scores handle extreme values` | unit | `ratio_less` orders small fractions and the 53-bit values `(2^53+2)/(2^53+1) < (2^53+1)/2^53` where `f64` loses the difference; `split_numerator` gives `2` and `8` on normal counts and raises `std.Overflow` on `2^32` factors. |
| DT-U9 | `predictions send the threshold to the left branch and accuracy counts matches` | unit | For threshold `3.0`, queries `2.999` and `3.0` predict `false`, `3.0000001` and `100.0` predict `true`, and accuracy on the four queries is `0.75`. |
| DT-C1 | `XOR needs depth three and reaches full training accuracy` | comprehensive | On four XOR points, depth 1 and depth 2 give accuracy `0.5`; depth 3 gives 7 nodes, 4 leaves, depth 3, accuracy `1.0`, and every point is classified correctly. |
| DT-C2 | `reference diagonal dataset tracks train and holdout accuracy by depth` | comprehensive | On 320 deterministic diagonal points split 240/80, depths 1..6 match reference nodes `[1,3,7,15,23,29]`, leaves `[1,2,4,8,12,15]`, train accuracies `[0.5291666666666667,0.7875,0.8916666666666667,0.9208333333333333,0.9791666666666666,0.9875]`, holdout accuracies `[0.475,0.775,0.9125,0.925,0.9875,0.975]`, positive counts `[0,28,35,38,43,42]`, and root threshold `0.9207832049578428` when split. |
| DT-C3 | `training order does not change the fitted tree or predictions` | comprehensive | Reversing 200 points and permuting them (even indices then odd) produce the identical tree (structure, thresholds, leaf labels and sample counts), node/leaf/depth counts, accuracy, and 20 query predictions. |
| DT-C4 | `a fully grown tree memorizes a non-singular training set` | comprehensive | On 80 diagonal training points, a depth-1 stump gives train/holdout accuracy `0.625`/`0.45`, while a depth-16 fit stops at actual depth 5 with 13 nodes and 7 leaves, reaches `1.0` training and `0.85` holdout accuracy, and has a gap above `0.1`. |

Integration test file: `tests/integration/decision_tree_pipeline_tests.blood`

| ID | Test name | Level | What it guarantees |
| --- | --- | --- | --- |
| DT-I1 | `decision tree pipeline: fit on train, evaluate holdout and beat majority baseline` | integration | On 400 deterministic diagonal points split 300 train / 100 holdout, `fit_decision_tree(train, 4, 2)` returns 15 nodes, 8 leaves, depth 4, root feature 0 threshold `0.9207832049578428`, train accuracy `0.93`, holdout accuracy `0.92` (92 correct, 57 predicted positives vs 61 true), above `0.85` and above the majority-class baseline `0.39`. |

## Gaussian Naive Bayes (`NB`)

Unit and comprehensive test file: `ml/naive_bayes_tests.blood`

| ID | Test name | Level | What it guarantees |
| --- | --- | --- | --- |
| NB-U1 | `fit computes hand-computed Gaussian class parameters` | unit | On 4 false and 4 true points, `fit_naive_bayes(data, 1e-6)` gives counts 4/4, priors `0.5`/`0.5`, false mean `(1,1)`, true mean `(11,2)`, and all four variances equal to `1.0` (tolerance `1e-12`). |
| NB-U2 | `variance floor clamps zero variances` | unit | Repeated points with zero within-class variance are clamped to `0.25` or `1.5` for every feature while the means `(1,2)` and `(5,6)` stay exact. |
| NB-U3 | `predict and probability follow the symmetric Gaussian posterior` | unit | Symmetric training data give means `(-1,-1)` and `(1,1)`, origin probability `0.5` with `true` tie prediction, mirrored queries whose probabilities sum to `1`, and the expected classes at `(2,2)` and `(-2,-2)`. |
| NB-U4 | `identical class distributions give uniform posterior and ln 2 loss` | unit | With identical `GaussianClass` distributions and priors `0.5`, probability is `0.5` everywhere, prediction is `true`, accuracy is `0.5`, and `log_loss = ln 2` within `1e-12`. |
| NB-U5 | `unequal class variances produce a quadratic decision rule` | unit | With both class means at `(0,0)` and variances `0.5` (false) vs `2.0` (true), the narrow class wins at the origin and `(0.5,0)`, while the wide class wins at `(3,0)`, `(0,3)`, and `(-3,0)`. |
| NB-U6 | `fit refuses empty data, bad options, one class and non-finite features` | unit | `fit_naive_bayes` returns `Empty` on empty input, `BadOption` for zero/negative/NaN/infinite floor, `OneClass` when only one label is present, `NotFinite` for NaN/`±inf` features, and `Overflow` for overflowing sums and squared deviations. |
| NB-U7 | `evaluation refuses invalid input and overflowing log densities` | unit | `accuracy` and `log_loss` return `Empty` on empty input; `predict`/`probability`/`accuracy`/`log_loss` return `NotFinite` for NaN or infinite samples and `Overflow` when a far query overflows a `1e-300` variance floor. |
| NB-U8 | `separated clusters are classified perfectly with small log loss` | unit | Four copies each of `(-2,-2)` and `(2,2)` with floor `1.0` give accuracy `1.0` and log loss between `0` and `1e-5`. |
| NB-U9 | `accuracy and log loss agree with direct probabilities` | unit | On 50 deterministic queries, `predict` matches `probability >= 0.5` whenever the probability is not exactly `0.5`, and `accuracy` and `log_loss` match direct probability-based sums within `1e-12`/`1e-15`. |
| NB-U10 | `non-exact constant features are clamped to the variance floor` | unit | Classes with repeated `0.1`/`0.2` coordinates return variances exactly equal to the floor for floors `1e-100`, `1e-6`, and `2.0`; a mixed constant/varying feature clamps only the constant feature to `1e-6` and leaves the varying variance at `1.0`. |
| NB-U11 | `log_loss avoids cancellation at extreme finite log joints` | unit | With identical classes (`prior = 0.5`, unit variances) and sample `(1e154, 1e154)`, both finite log joints are about `-1e308`; `log_loss` returns `ln 2` within `1e-12` for either label and their average. |
| NB-U12 | `predict uses the log-score sign when probability rounds to 0.5` | unit | A manually constructed two-class model with finite log scores differing by one ulp has `probability == 0.5` but `predict == false`. |
| NB-U13 | `evaluation refuses malformed NaiveBayes models` | unit | A valid manual model predicts normally; zero variance or zero prior returns `BadOption`; NaN mean returns `NotFinite`; zero `variance_floor` returns `BadOption` from `log_loss`. |
| NB-C1 | `reference Gaussian dataset matches fitted parameters and holdout metrics` | comprehensive | On 400 train / 100 holdout deterministic points, class counts `200`/`200`, priors `0.5`, eight means/variances, train accuracy `0.865`, holdout accuracy `0.88`, log losses `0.3193337484897338`/`0.26349859514059665`, holdout positives `54`, and proximity to Bayes accuracy `0.8710504823538303` are checked. |
| NB-C2 | `variance floors preserve the symmetric boundary and increase log loss` | comprehensive | Floors `1e-6`, `2.0`, and `8.0` keep holdout accuracy `0.88` and the same predictions while holdout log loss rises through `0.26349859514059665`, `0.2761158243381587`, and `0.48849347248935915`; variances equal the floor when it dominates. |
| NB-C3 | `training order does not change predictions or metrics` | comprehensive | Reversing 200 training points preserves all fitted means/variances within `1e-12`, all holdout predictions, accuracy, and log loss within `1e-12`. |
| NB-C4 | `tiny and large floors handle zero-variance classes` | comprehensive | Zero-variance classes with floors `1e-100` and `2.0` keep probabilities finite in `[0,1]`, predict origin `false` and midpoint `(1,0)` as a `0.5` tie (`true`), and return finite non-negative log loss. |

Integration test file: `tests/integration/naive_bayes_pipeline_tests.blood`

| ID | Test name | Level | What it guarantees |
| --- | --- | --- | --- |
| NB-I1 | `Gaussian naive Bayes pipeline: fit train, evaluate holdout and match Bayes accuracy` | integration | On 400 train / 200 holdout deterministic points, `fit_naive_bayes(train, 1e-6)` returns counts `200`/`200`, priors `0.5`, pinned means/variances, train accuracy `0.865` with log loss `0.3193337484897338`, holdout accuracy `0.875` with log loss `0.3057773593853605` and 103 positives; holdout accuracy exceeds `0.80`, exceeds the majority baseline `0.5`, and is within `0.05` of Bayes accuracy `0.8710504823538303`. |

## PCA with power iteration (`PC`)

Unit and comprehensive test file: `ml/pca_tests.blood`

| ID | Test name | Level | What it guarantees |
| --- | --- | --- | --- |
| PC-U1 | `fit recovers diagonal covariance eigensystem and project scores` | unit | Diagonal 2D covariance gives eigenvalues `2.0`/`0.5`, ratios `0.8`/`0.2`, eigenvectors `(0,1)`/`(1,0)`, covariance `(0.5,0,0,2)`, and `project([2,3]) = [3,2]`. |
| PC-U2 | `PCA finds the dominant direction of collinear data` | unit | Collinear points on `y = x` give eigenvalue `4`, eigenvector `(1/sqrt(2), 1/sqrt(2))`, ratio `1.0`, and projection of `(2,2)` equal to `2*sqrt(2)` within `1e-12`. |
| PC-U3 | `three-dimensional diagonal dataset returns ordered spectrum and ratios summing to one` | unit | 3D axis amplitudes `3,2,1` give eigenvalues `3, 4/3, 1/3`, ratios `9/14, 4/14, 1/14` summing to `1`, and canonical axis eigenvectors. |
| PC-U4 | `projection scores have eigenvalue variances and reconstruction error equals discarded variance` | unit | On a `±2 × ±1` grid, scores are `[2,2,-2,-2]`, variance of two-component scores equals eigenvalues `4` and `1`, and rank-1 reconstruction MSE equals `1 = total_variance - eigenvalue_0`. |
| PC-U5 | `fit refuses empty, malformed, too-small and bad-option inputs` | unit | Empty data returns `Empty`, zero/non-divisible dims `BadDims`, a single sample `TooFew`, and components `0`/`>dims`, `max_iter = 0`, non-positive/NaN/infinite tolerance `BadOption`. |
| PC-U6 | `fit refuses non-finite data and reports degenerate or overflowing covariance` | unit | NaN/`inf` data returns `NotFinite`, constant data returns `Degenerate`, and `1e308` samples overflow the means (`Overflow`). |
| PC-U7 | `non-convergence is reported when max_iter is too small` | unit | On 2D diagonal covariance data with `max_iter = 1` and `tol = 1e-12`, `fit_pca` returns `NoConvergence`. |
| PC-U8 | `project refuses empty, malformed and non-finite data and reports overflow` | unit | `project` returns `Empty` on empty data, `BadDims` on a partial row, `NotFinite` on NaN, and `Overflow` for a `1e308` query against a fitted 4D model. |
| PC-U9 | `sign convention and repeated fits are deterministic` | unit | Negative-slope collinear data give canonical eigenvector `(1/sqrt(2), -1/sqrt(2))`; a repeated fit gives identical eigenvalues, eigenvectors, covariance, and iteration count. |
| PC-U10 | `all-components projection reconstructs a full-rank dataset` | unit | On a full-rank 2D dataset, two-component projection reconstructs every point within `1e-20` squared error; scores have zero mean, diagonal covariance equal to eigenvalues, and zero cross-covariance. |
| PC-U11 | `constant non-exact data is degenerate and constant columns contribute zero covariance` | unit | Constant `0.1` and `1/3` data return `PcaError.Degenerate`; a mixed constant/varying dataset preserves `mean = 0.1` exactly, zero covariance row/column, variance `2/3`, and returns `Degenerate` when requesting the second component. |
| PC-U12 | `project rejects malformed or non-finite PCA models` | unit | A model with a truncated mean returns `BadDims`; NaN in `mean` or `eigenvectors` returns `NotFinite` before scoring. |
| PC-C1 | `reference 4D dataset matches eigenvalues, eigenvectors and ratios` | comprehensive | On 400 deterministic 4D points, 57 iterations, total variance `4.929341271572937`, four means, eigenvalues `3.110035809862228`/`1.4156564273035683`, ratios `0.6309232082991537`/`0.28718977837211845`, and eight eigenvector entries match within `1e-12` with unit norm and orthogonality. |
| PC-C2 | `component sweep is nested, ordered and reaches full variance` | comprehensive | Fits with `components = 1..4` have identical leading eigenvalues/ratios across `k`, strictly decreasing positive eigenvalues, increasing cumulative variance, and cumulative ratio `1` at `k = 4`. |
| PC-C3 | `row order does not change the fitted PCA model or projections` | comprehensive | Reversing 200 rows preserves means and covariance within `1e-12`, eigenvalues/eigenvectors/ratios within `1e-10`, and 100 holdout projections within `1e-10`. |
| PC-C4 | `reconstruction error matches discarded variance for one to three components` | comprehensive | On 400 4D points, rank `1,2,3` reconstruction MSE equals `total_variance - sum(lambda)` within `1e-10` and strictly decreases with `k`. |

| PC-C5 | `rank-deficient data does not return duplicate eigenvectors` | comprehensive | Diagonal and axis-aligned rank-1 data with `components = 2` return `PcaError.Degenerate`; rank-1 data with `components = 1` succeeds; a rank-2 plane in 3D returns two eigenvalues `0.5`, orthonormal eigenvectors within `1e-12`, ratio sum `<= 1 + 1e-12`, and fails with `Degenerate` for `components = 3`. |
| PC-C6 | `weak high-dimensional component survives Frobenius rank check` | comprehensive | On a 64D four-row rank-2 dataset with eigenvalues `1` and `3.9e-12` spread over `±1/8` Hadamard directions, `fit_pca(..., 64, 2, 500, 1e-12)` returns two components (Frobenius residual `3.9e-12 > total_variance * tol`), eigenvalues `1`/`3.9e-12`, orthonormal eigenvectors within `1e-12`, and ratio sum `<= 1 + 1e-12`; the old entrywise-max threshold would have rejected the second component. |

Integration test file: `tests/integration/pca_pipeline_tests.blood`

| ID | Test name | Level | What it guarantees |
| --- | --- | --- | --- |
| PC-I1 | `PCA pipeline: fit, project holdout and measure reconstruction error` | integration | On 400 train / 100 holdout 4D points, `fit_pca(train, 4, 2, 500, 1e-12)` returns 57 iterations, pinned mean/eigenvalues/ratios/eigenvectors, projects all 100 holdout points, and yields rank-2 reconstruction MSE `0.439669078390605` (within `1e-9`, below `0.5`). |

## Small neural network / MLP (`MLP`)

Unit and comprehensive test file: `ml/mlp_tests.blood`

| ID | Test name | Level | What it guarantees |
| --- | --- | --- | --- |
| MLP-U1 | `init_mlp is deterministic, bounded, and refuses zero hidden units` | unit | Repeated initialization with the same seed gives identical vectors in `[-0.5, 0.5)` and zero biases, a different seed changes the weights, and `hidden = 0` returns `MlpError.BadOption`. |
| MLP-U2 | `tiny hand-built network matches probability, log loss and accuracy` | unit | A one-hidden-unit model with `w2 = 2`, zero biases and zero incoming weights gives probability `0.7310585786300049`, `log_loss = 0.8132616875182228`, and accuracy `0.5` on two samples. |
| MLP-U3 | `zero-logit network predicts true and scores the threshold tie as ln 2` | unit | A zero-output model has probability exactly `0.5`, predicts `true`, scores `ln 2 = 0.6931471805599453` on either label, and gives accuracy `1.0` for true labels and `0.0` for false labels. |
| MLP-U4 | `one-hidden-unit gradient matches hand computation` | unit | On two samples with `w2 = 1` and zero other weights, gradients are `(-0.047192583599768176, 0.07780741640023182)` for incoming weights, `0.03061483280046365` for hidden bias, `0.0612296656009273` for output weight, and `0.1224593312018546` for output bias. |
| MLP-U5 | `one epoch of fit_mlp equals one simultaneous gradient step` | unit | After one epoch, every parameter of `fit_mlp(..., lr = 0.5)` equals `init_mlp` minus `0.5 * mlp_gradient` at the initial model within `1e-15`. |
| MLP-U6 | `softplus loss stays finite and nonnegative for large logits` | unit | At logits `±100`, probabilities saturate, the matching-label loss is positive and below `1e-40`, and the opposite-label loss is `100.0` within `1e-12` on both sides. |
| MLP-U7 | `MLP empty inputs are refused by every data entry point` | unit | `fit_mlp`, `mlp_gradient`, `log_loss`, and `accuracy` return `MlpError.Empty` on empty slices; validation checks emptiness before options. |
| MLP-U8 | `MLP bad options are refused` | unit | `fit_mlp` returns `MlpError.BadOption` for `hidden = 0`, `epochs = 0`, zero/negative/NaN/infinite `lr`. |
| MLP-U9 | `MLP non-finite inputs and overflowing evaluations are refused` | unit | NaN/infinite samples return `NotFinite` across fit, gradient, probability, predict, loss and accuracy; a constructed `w1x1 = 2` model on `x1 = 1e308` returns `Overflow` in probability, predict, loss, accuracy and gradient. |
| MLP-U10 | `overflowing MLP updates are reported instead of returning a model` | unit | `fit_mlp` with `x = 100`, four hidden units, `lr = 1e308`, and two epochs returns `MlpError.Overflow` instead of a non-finite model. |
| MLP-U11 | `init_mlp wraps large seeds modulo 2^32 without overflow` | unit | Seeds `10000`, `10000 + 2^32`, and `u64::MAX` initialize without trapping; `10000` and `10000 + 2^32` produce identical weights, pinned values match the modulo-`2^32` reference, and `fit_mlp(..., seed = 10000)` succeeds. |
| MLP-U12 | `predict uses the logit sign when probability rounds to 0.5` | unit | At output biases `-1e-17`, `0`, `+1e-17`, the network probability is `0.5` while `predict` is `false`, `true`, `true`. |
| MLP-U13 | `malformed MLP models are refused without trapping` | unit | `hidden = 0` or truncated weight vectors return `BadOption` from gradient, probability, predict, loss and accuracy; a NaN weight returns `NotFinite`. |
| MLP-C1 | `MLP gradient matches central finite differences of log loss` | comprehensive | On eight deterministic points with a two-hidden-unit model, all nine analytic gradient components match central differences (`h = 1e-5`) within `1e-6` and pinned analytic gradients within `1e-12`; loss is `0.6840013682575068`. |
| MLP-C2 | `XOR-like four-cluster data trains monotonically and generalizes` | comprehensive | On 80 training / 50 holdout points, 200 full-batch epochs (`lr = 2`, four hidden units) decrease loss monotonically from `0.6936938764313485` to `0.1621330670919284`, reach accuracy `1.0` on both slices, holdout loss `0.15094336331946112`, 25 positive predictions, and match pinned weights/`fit_mlp` output. |
| MLP-C3 | `duplicating every training row leaves gradient and fitted model unchanged` | comprehensive | Duplicating each of five points leaves all nine gradient components within `1e-15`, fitted parameters after 50 epochs within `1e-12`, and loss `0.6710403509448748` unchanged. |
| MLP-C4 | `one hidden unit is capped at 3/4 on XOR while four units fit it` | comprehensive | On the four XOR corners after 1000 epochs, one hidden unit reaches accuracy `0.75` and loss `0.6894165210161667`, while four hidden units reach accuracy `1.0` and loss `0.013372837723597378`. |

Integration test file: `tests/integration/mlp_pipeline_tests.blood`

| ID | Test name | Level | What it guarantees |
| --- | --- | --- | --- |
| MLP-I1 | `MLP pipeline: train on four clusters and evaluate on the held-out slice` | integration | On 200 train / 100 holdout four-cluster points, `fit_mlp(train, 4, 200, 2.0, 7)` returns pinned weights and output bias `-1.4460533382082617`, train loss `0.2434067874759399` with accuracy `0.99`, holdout loss `0.22758091117310264` with accuracy `1.0`, and 50 predicted positives. |

## k-Medoids clustering (`KMD`)

Unit and comprehensive test file: `ml/k_medoids_tests.blood`

| ID | Test name | Level | What it guarantees |
| --- | --- | --- | --- |
| KMD-U1 | `k-medoids with given medoids matches hand-computed Euclidean and Manhattan clustering` | unit | On six 2D points around `(0,0)` and `(10,10)`, `fit_kmedoids_from` with Manhattan, Euclidean (Alternate/PAM), and SquaredEuclidean recovers medoids `[0, 3]`, labels `[0,0,0,1,1,1]`, counts `[3,3]`, and inertias `6.0` (L1/L2) and `10.0` (L2^2) within `1e-12`. |
| KMD-U2 | `k=1 k-medoids recovers geometric median and resists an extreme outlier` | unit | On `[0, 1, 2, 100]`, `fit_kmedoids(..., k=1, PAM, Build)` selects index `1` (`x = 1.0`) with inertia `101.0` and history `[101.0]`, resisting the `100.0` outlier. |
| KMD-U3 | `predict, transform and score k-medoids match hand computation and tie rules` | unit | For medoids `(0,0)` and `(4,0)`, queries `(0,0)`, `(2,0)` (tie to lower slot `0`), and `(3,4)` give predictions `[0, 0, 1]`, distances `[0, 4, 2, 2, 5, sqrt(17)]`, and `score = -(2 + sqrt(17))` within `1e-12`. |
| KMD-U4 | `all four k-medoids initializers produce valid deterministic medoid indices` | unit | `Heuristic`, `Build`, `KMedoidsPlusPlus`, and `Random` with `max_iter = 0` return distinct in-range medoid indices matching `medoids`, and seeded initializers repeat identically for the same seed. |
| KMD-U5 | `max_iter zero performs k-medoids initialization only` | unit | `fit_kmedoids_from(..., max_iter = 0)` returns `iterations = 0`, empty `history`, valid labels `[0, 0, 1, 1]`, and inertia `2.0`. |
| KMD-U6 | `precomputed distance matrix matches feature-space fit and validates symmetry` | unit | `fit_kmedoids_precomputed` matches Euclidean `fit_kmedoids` in medoids, labels, counts, iterations, inertia, and history within `1e-12` while storing `dims = 0` and empty `medoids`, and refuses empty, wrong-size, bad-k, non-zero diagonal, negative, asymmetric, and `NaN` matrices. |
| KMD-U7 | `fit_kmedoids refuses invalid inputs with explicit error variants` | unit | `fit_kmedoids` returns `Empty`, `BadDims` (`dims = 0` or partial row), `BadK` (`k = 0` or `k > n`), `NotFinite` (`NaN`/`inf`), and `Overflow` (`±1e308` distances). |
| KMD-U8 | `fit_kmedoids_from refuses invalid medoid index lists` | unit | `fit_kmedoids_from` returns `BadMedoids` for empty, out-of-range, or duplicate medoid indices and `BadK` when `initial_medoids.len() > n`. |
| KMD-U9 | `predict, transform and score refuse malformed models and invalid queries` | unit | Precomputed (`dims = 0`) and truncated models return `BadMedoids`, `NaN` medoids return `NotFinite`, and empty/wrong-dim/non-finite/overflowing queries return `Empty`/`BadDims`/`NotFinite`/`Overflow`. |
| KMD-C1 | `PAM with BUILD recovers three separated 2D blobs deterministically` | comprehensive | On 90 deterministic 2D points around `(0,0)`, `(10,0)`, `(0,10)`, `fit_kmedoids(..., Euclidean, Pam, Build)` returns counts `[30, 30, 30]`, 2 iterations, one medoid per cluster, and bit-identical repeats. |
| KMD-C2 | `PAM achieves lower inertia than Alternate from poor initial medoids` | comprehensive | On `[0.0, 0.1, 10.0, 10.1, 20.0, 20.1]` starting from `[0, 1, 2]`, `Alternate` stalls at inertia `20.0` while `Pam` escapes to inertia `0.3` with counts `[2, 2, 2]`. |
| KMD-C3 | `all-equal points converge with zero inertia and distinct medoids` | comprehensive | Ten copies of `(2,3)` with `k = 3` converge under both `Pam` and `Alternate` to inertia `0.0`, distinct medoid indices, and counts summing to `10`. |
| KMD-C4 | `k equal to sample count assigns one point per medoid with zero inertia` | comprehensive | Six distinct 2D points with `k = 6` yield counts `[1,1,1,1,1,1]`, inertia `0.0`, and six distinct medoid indices under both `Pam` and `Alternate`. |
| KMD-C5 | `k-medoids inertia history is non-increasing and matches final inertia` | comprehensive | On 90 overlapping 2D points (`k = 4`, `Pam`, `KMedoidsPlusPlus`, seed 11), `history.len() == iterations`, consecutive entries never increase (`<= 1e-12`), `history[last] == inertia`, and positive counts sum to `90`. |

Integration test file: `tests/integration/k_medoids_pipeline_tests.blood`

| ID | Test name | Level | What it guarantees |
| --- | --- | --- | --- |
| KMD-I1 | `k-medoids pipeline: fit, predict, transform and score holdout against single medoid` | integration | On 240 deterministic 2D points around `(0,0)`, `(3,0)`, `(0,3)` split 160 train / 80 holdout, `fit_kmedoids(train, 2, 3, Euclidean, Pam, Build, 50, 0)` evaluates `predict_kmedoids`, `transform_kmedoids`, and `score_kmedoids` consistently (`score == -sum_min_dist` within `1e-12`), beats the `k=1` baseline (`< 0.6 * baseline`), and achieves at least 75/80 holdout cluster purity. |

## How to register a new test

1. Write the test in the `*_tests.blood` file of the algorithm (or in `tests/integration/` for integration) and tag it above the `test` block: `@tag("unit")`, `@tag("comprehensive")`, or `@tag("integration")`.
2. Choose the next ID with the algorithm prefix (for example `DS-U15`).
3. Add its row with the exact test name to the table in this document.
4. Run `blood test ml tests/integration --list` and confirm the test name appears in the list.
5. Run `blood test ml tests/integration`, `blood test ml tests/integration --engine vm`, and `blood lint`, and update the status in this document.
