# Registered Test Inventory

Last updated: 2026-12-28, Blood 0.0.25

This is the official registry of project tests. Every new test must be registered here, and its name must exactly match the output of `blood test --list`. There are three levels: `unit`, `comprehensive`, and `integration`. Full rules are in Section 5 of [PROJECT.md](PROJECT.md).

## Status summary

| Level | Count | Command | Status |
| --- | ---: | --- | --- |
| Unit (`unit`) | 6 | `blood test --tag unit` | all pass |
| Comprehensive (`comprehensive`) | 3 | `blood test --tag comprehensive` | all pass |
| Integration (`integration`) | 1 | `blood test --tag integration` | pass |
| Total | 10 | `blood test` and `blood test --engine vm` | 10 of 10 in both modes; `blood lint` reports 0 findings |

## Linear regression (`LR`)

Test files for unit and comprehensive levels: `ml/linear_regression_tests.blood`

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

## How to register a new test

1. Write the test in the `*_tests.blood` file of the algorithm (or in `tests/integration/` for integration) and tag it above the `test` block: `@tag("unit")`, `@tag("comprehensive")`, or `@tag("integration")`.
2. Choose the next ID with the algorithm prefix (for example `LR-U7`).
3. Add its row with the exact test name to the table in this document.
4. Run `blood test --list` and confirm the test name appears in the list.
5. Run `blood test`, `blood test --engine vm`, and `blood lint`, and update the status in this document.
