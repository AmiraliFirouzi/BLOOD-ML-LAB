"""Pure-Python baseline for the descriptive-statistics and regression-metrics benchmark.

Same dataset, formulas, evaluation order and Kahan summation as
benchmarks/blood/descriptive_stats/main.blood. Only the statistic calls are timed.
Run: python benchmarks/python/descriptive_stats.py
"""

import math
import time

N = 1_024_000


def stable_sum(values):
    total = 0.0
    c = 0.0
    for v in values:
        y = v - c
        t = total + y
        c = (t - total) - y
        total = t
    return total


def mean(values):
    return stable_sum(values) / len(values)


def variance(values):
    m = mean(values)
    total = 0.0
    c = 0.0
    for v in values:
        d = v - m
        term = d * d - c
        t = total + term
        c = (t - total) - term
        total = t
    return total / len(values)


def std_dev(values):
    return math.sqrt(variance(values))


def covariance(a, b):
    ma = mean(a)
    mb = mean(b)
    total = 0.0
    c = 0.0
    for x, y in zip(a, b):
        term = (x - ma) * (y - mb) - c
        t = total + term
        c = (t - total) - term
        total = t
    return total / len(a)


def correlation(a, b):
    ma = mean(a)
    mb = mean(b)
    sxy = cxy = sxx = cxx = syy = cyy = 0.0
    for x, y in zip(a, b):
        dx = x - ma
        dy = y - mb
        term = dx * dy - cxy
        t = sxy + term
        cxy = (t - sxy) - term
        sxy = t
        term = dx * dx - cxx
        t = sxx + term
        cxx = (t - sxx) - term
        sxx = t
        term = dy * dy - cyy
        t = syy + term
        cyy = (t - syy) - term
        syy = t
    return sxy / (math.sqrt(sxx) * math.sqrt(syy))


def mse(predictions, targets):
    total = 0.0
    c = 0.0
    for p, y in zip(predictions, targets):
        e = p - y
        term = e * e - c
        t = total + term
        c = (t - total) - term
        total = t
    return total / len(predictions)


def mae(predictions, targets):
    total = 0.0
    c = 0.0
    for p, y in zip(predictions, targets):
        term = abs(p - y) - c
        t = total + term
        c = (t - total) - term
        total = t
    return total / len(predictions)


def r2(predictions, targets):
    mean_target = mean(targets)
    ss_res = 0.0
    c_res = 0.0
    ss_tot = 0.0
    c_tot = 0.0
    for p, y in zip(predictions, targets):
        e = p - y
        term = e * e - c_res
        t = ss_res + term
        c_res = (t - ss_res) - term
        ss_res = t
        d = y - mean_target
        term = d * d - c_tot
        t = ss_tot + term
        c_tot = (t - ss_tot) - term
        ss_tot = t
    return 1.0 - ss_res / ss_tot


def main():
    xs = []
    ys = []
    preds = []
    for i in range(N):
        x = ((i % 1024) - 511.5) / 512.0
        noise = (((i * 37) % 11) / 10.0) - 0.5
        pred = 2.0 * x + 1.5
        xs.append(x)
        ys.append(pred + 0.25 * noise)
        preds.append(pred)

    t0 = time.perf_counter_ns()
    mean_x = mean(xs)
    var_x = variance(xs)
    std_x = std_dev(xs)
    cov_xy = covariance(xs, ys)
    corr_xy = correlation(xs, ys)
    mse_v = mse(preds, ys)
    mae_v = mae(preds, ys)
    r2_v = r2(preds, ys)
    t1 = time.perf_counter_ns()

    print(
        f"lang=python n={N} mean_x={mean_x!r} var_x={var_x!r} std_x={std_x!r} "
        f"cov_xy={cov_xy!r} corr_xy={corr_xy!r} mse={mse_v!r} mae={mae_v!r} r2={r2_v!r} "
        f"fit_ns={t1 - t0}"
    )


if __name__ == "__main__":
    main()
