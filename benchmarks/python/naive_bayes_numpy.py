"""NumPy baseline for the Gaussian naive Bayes benchmark.

Same dataset, two-pass compensated moment estimates, variance floor, stable log-posterior
and log-loss evaluation as benchmarks/blood/naive_bayes/main.blood. Data generation,
statistics, log scores, and log-loss summation are vectorized with NumPy; predictions use
the same stable branch. Only the fit is timed.
Run: python benchmarks/python/naive_bayes_numpy.py
     python benchmarks/python/naive_bayes_numpy.py --sweep
"""

import sys
import time

import numpy as np

N_TRAIN = 200000
N_TEST = 50000
FLOOR = 1e-6
SIGMA = 1.25
FLOORS = [0.25, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0, 64.0]


def hash32(ii):
    h0 = (ii * np.int64(2654435761) + np.int64(1013904223)) % np.int64(4294967296)
    h1 = h0 ^ (h0 // np.int64(65536))
    h2 = (h1 * np.int64(1597334677) + np.int64(3812015801)) % np.int64(4294967296)
    return h2 ^ (h2 // np.int64(8192))


def make_points(start, n):
    ii = np.arange(start, start + n, dtype=np.int64)
    label = (ii % 2) == 0
    center = np.where(label, 1.0, -1.0)
    z1 = np.full(n, -6.0, dtype=np.float64)
    z2 = np.full(n, -6.0, dtype=np.float64)
    for j in range(12):
        z1 = z1 + hash32(ii + np.int64(101 * j + 17)).astype(np.float64) / 4294967296.0
        z2 = z2 + hash32(ii + np.int64(100003 + 101 * j + 17)).astype(np.float64) / 4294967296.0
    x1 = center + SIGMA * z1
    x2 = center + SIGMA * z2
    return x1, x2, label


def fit_naive_bayes(x1, x2, labels, variance_floor):
    n = len(labels)
    n_true = int(labels.sum())
    n_false = n - n_true
    false_mask = ~labels
    true_mask = labels
    f1 = float(x1[false_mask].sum())
    f2 = float(x2[false_mask].sum())
    t1 = float(x1[true_mask].sum())
    t2 = float(x2[true_mask].sum())
    mf1 = f1 / n_false
    mf2 = f2 / n_false
    mt1 = t1 / n_true
    mt2 = t2 / n_true
    sf1 = float(np.sum((x1[false_mask] - mf1) ** 2))
    sf2 = float(np.sum((x2[false_mask] - mf2) ** 2))
    st1 = float(np.sum((x1[true_mask] - mt1) ** 2))
    st2 = float(np.sum((x2[true_mask] - mt2) ** 2))
    nf = float(n)
    return {
        "count_false": n_false,
        "count_true": n_true,
        "class_false": (
            float(n_false) / nf,
            mf1,
            mf2,
            max(sf1 / n_false, variance_floor),
            max(sf2 / n_false, variance_floor),
        ),
        "class_true": (
            float(n_true) / nf,
            mt1,
            mt2,
            max(st1 / n_true, variance_floor),
            max(st2 / n_true, variance_floor),
        ),
        "variance_floor": variance_floor,
    }


def log_joint(c, x1, x2):
    prior, m1, m2, v1, v2 = c
    d1 = x1 - m1
    d2 = x2 - m2
    return (
        np.log(prior)
        - 0.5 * (np.log(2.0 * np.pi * v1) + (d1 * d1) / v1)
        - 0.5 * (np.log(2.0 * np.pi * v2) + (d2 * d2) / v2)
    )


def evaluate(model, x1, x2, labels):
    lf = log_joint(model["class_false"], x1, x2)
    lt = log_joint(model["class_true"], x1, x2)
    pred = lt >= lf
    correct = int(np.sum(pred == labels))
    positive = int(np.sum(pred))
    hi = np.maximum(lt, lf)
    lo = np.minimum(lt, lf)
    chosen = np.where(labels, lt, lf)
    tail = np.log1p(np.exp(lo - hi))
    loss = float(np.mean(np.where(chosen == hi, tail, (hi - chosen) + tail)))
    return correct / len(labels), loss, positive


def main():
    large = len(sys.argv) > 1 and sys.argv[1] == "--large"
    n_train = 10_000_000 if large else N_TRAIN
    n_test = 250_000 if large else N_TEST
    train_x1, train_x2, train_y = make_points(0, n_train)
    test_x1, test_x2, test_y = make_points(n_train, n_test)
    if len(sys.argv) > 1 and sys.argv[1] == "--sweep":
        for floor in FLOORS:
            m = fit_naive_bayes(train_x1, train_x2, train_y, floor)
            train_acc, train_loss, train_pos = evaluate(m, train_x1, train_x2, train_y)
            test_acc, test_loss, test_pos = evaluate(m, test_x1, test_x2, test_y)
            print(f"{floor!r},{train_acc!r},{test_acc!r},{test_loss!r},{test_pos}")
        return

    t0 = time.perf_counter_ns()
    m = fit_naive_bayes(train_x1, train_x2, train_y, FLOOR)
    t1 = time.perf_counter_ns()
    train_acc, train_loss, train_pos = evaluate(m, train_x1, train_x2, train_y)
    test_acc, test_loss, test_pos = evaluate(m, test_x1, test_x2, test_y)
    pf, mf1, mf2, vf1, vf2 = m["class_false"]
    pt, mt1, mt2, vt1, vt2 = m["class_true"]
    print(
        f"lang=numpy n_train={n_train} n_test={n_test} variance_floor={FLOOR!r} "
        f"count_false={m['count_false']} count_true={m['count_true']} "
        f"prior_false={pf!r} prior_true={pt!r} "
        f"mean_false_x1={mf1!r} mean_false_x2={mf2!r} "
        f"mean_true_x1={mt1!r} mean_true_x2={mt2!r} "
        f"var_false_x1={vf1!r} var_false_x2={vf2!r} "
        f"var_true_x1={vt1!r} var_true_x2={vt2!r} "
        f"train_accuracy={train_acc!r} test_accuracy={test_acc!r} "
        f"test_log_loss={test_loss!r} predicted_true={test_pos} fit_ns={t1 - t0}"
    )


if __name__ == "__main__":
    main()
