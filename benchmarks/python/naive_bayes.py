"""Pure-Python baseline for the Gaussian naive Bayes benchmark.

Same dataset, two-pass compensated moment estimates, variance floor, stable log-posterior
and log-loss evaluation as benchmarks/blood/naive_bayes/main.blood. Only the fit is timed.
Run: python benchmarks/python/naive_bayes.py
     python benchmarks/python/naive_bayes.py --sweep
"""

import math
import sys
import time

N_TRAIN = 200000
N_TEST = 50000
FLOOR = 1e-6
SIGMA = 1.25
FLOORS = [0.25, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0, 64.0]
TWO_PI = 2.0 * math.pi


def hash32(i):
    h0 = (i * 2654435761 + 1013904223) % 4294967296
    h1 = h0 ^ (h0 >> 16)
    h2 = (h1 * 1597334677 + 3812015801) % 4294967296
    return h2 ^ (h2 >> 13)


def make_points(start, n):
    points = []
    for k in range(n):
        i = start + k
        label = (i % 2) == 0
        center = 1.0 if label else -1.0
        z1 = -6.0
        z2 = -6.0
        for j in range(12):
            z1 += hash32(i + 101 * j + 17) / 4294967296.0
            z2 += hash32(i + 100003 + 101 * j + 17) / 4294967296.0
        points.append((center + SIGMA * z1, center + SIGMA * z2, label))
    return points


def kahan_add(total, comp, x):
    y = x - comp
    t = total + y
    return t, (t - total) - y


def fit_naive_bayes(data, variance_floor):
    n_false = 0
    n_true = 0
    f1 = f2 = t1 = t2 = 0.0
    cf1 = cf2 = ct1 = ct2 = 0.0
    for x1, x2, label in data:
        if label:
            n_true += 1
            t1, ct1 = kahan_add(t1, ct1, x1)
            t2, ct2 = kahan_add(t2, ct2, x2)
        else:
            n_false += 1
            f1, cf1 = kahan_add(f1, cf1, x1)
            f2, cf2 = kahan_add(f2, cf2, x2)
    nf = float(n_false)
    nt = float(n_true)
    mf1 = f1 / nf
    mf2 = f2 / nf
    mt1 = t1 / nt
    mt2 = t2 / nt

    sf1 = sf2 = st1 = st2 = 0.0
    csf1 = csf2 = cst1 = cst2 = 0.0
    for x1, x2, label in data:
        if label:
            d1 = x1 - mt1
            d2 = x2 - mt2
            st1, cst1 = kahan_add(st1, cst1, d1 * d1)
            st2, cst2 = kahan_add(st2, cst2, d2 * d2)
        else:
            d1 = x1 - mf1
            d2 = x2 - mf2
            sf1, csf1 = kahan_add(sf1, csf1, d1 * d1)
            sf2, csf2 = kahan_add(sf2, csf2, d2 * d2)
    n = float(len(data))
    return {
        "count_false": n_false,
        "count_true": n_true,
        "class_false": (
            nf / n,
            mf1,
            mf2,
            max(sf1 / nf, variance_floor),
            max(sf2 / nf, variance_floor),
        ),
        "class_true": (
            nt / n,
            mt1,
            mt2,
            max(st1 / nt, variance_floor),
            max(st2 / nt, variance_floor),
        ),
        "variance_floor": variance_floor,
    }


def gaussian_log_density(x, mean, var):
    d = x - mean
    return -0.5 * (math.log(TWO_PI * var) + (d * d) / var)


def class_log_joint(c, x1, x2):
    prior, m1, m2, v1, v2 = c
    return math.log(prior) + gaussian_log_density(x1, m1, v1) + gaussian_log_density(x2, m2, v2)


def evaluate(model, data):
    cf = model["class_false"]
    ct = model["class_true"]
    correct = 0
    positive = 0
    total = 0.0
    comp = 0.0
    for x1, x2, label in data:
        lf = class_log_joint(cf, x1, x2)
        lt = class_log_joint(ct, x1, x2)
        pred = lt >= lf
        if pred:
            positive += 1
        if pred == label:
            correct += 1
        hi = lt if lt > lf else lf
        lo = lf if lt > lf else lt
        chosen = lt if label else lf
        tail = math.log1p(math.exp(lo - hi))
        loss = tail if chosen == hi else (hi - chosen) + tail
        total, comp = kahan_add(total, comp, loss)
    n = float(len(data))
    return correct / n, total / n, positive


def main():
    large = len(sys.argv) > 1 and sys.argv[1] == "--large"
    n_train = 10_000_000 if large else N_TRAIN
    n_test = 250_000 if large else N_TEST
    train = make_points(0, n_train)
    test = make_points(n_train, n_test)
    if len(sys.argv) > 1 and sys.argv[1] == "--sweep":
        for floor in FLOORS:
            m = fit_naive_bayes(train, floor)
            train_acc, train_loss, train_pos = evaluate(m, train)
            test_acc, test_loss, test_pos = evaluate(m, test)
            print(f"{floor!r},{train_acc!r},{test_acc!r},{test_loss!r},{test_pos}")
        return

    t0 = time.perf_counter_ns()
    m = fit_naive_bayes(train, FLOOR)
    t1 = time.perf_counter_ns()
    train_acc, train_loss, train_pos = evaluate(m, train)
    test_acc, test_loss, test_pos = evaluate(m, test)
    pf, mf1, mf2, vf1, vf2 = m["class_false"]
    pt, mt1, mt2, vt1, vt2 = m["class_true"]
    print(
        f"lang=python n_train={n_train} n_test={n_test} variance_floor={FLOOR!r} "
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
