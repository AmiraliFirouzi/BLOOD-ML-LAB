# Registered Test Inventory

Last updated: 2026-12-28, Blood 0.0.25

This is the official registry of project tests. Every new test must be registered here, and its name must exactly match the output of `blood test --list`. There are three levels: `unit`, `comprehensive`, and `integration`. Full rules are in Section 5 of [PROJECT.md](PROJECT.md).

## Status summary

| Level | Count | Command | Status |
| --- | ---: | --- | --- |
| Unit (`unit`) | 20 | `blood test --tag unit` | all pass |
| Comprehensive (`comprehensive`) | 8 | `blood test --tag comprehensive` | all pass |
| Integration (`integration`) | 2 | `blood test --tag integration` | all pass |
| Total | 30 | `blood test` and `blood test --engine vm` | 30 of 30 in both modes; `blood lint` reports 0 findings |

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

## How to register a new test

1. Write the test in the `*_tests.blood` file of the algorithm (or in `tests/integration/` for integration) and tag it above the `test` block: `@tag("unit")`, `@tag("comprehensive")`, or `@tag("integration")`.
2. Choose the next ID with the algorithm prefix (for example `DS-U15`).
3. Add its row with the exact test name to the table in this document.
4. Run `blood test --list` and confirm the test name appears in the list.
5. Run `blood test`, `blood test --engine vm`, and `blood lint`, and update the status in this document.
