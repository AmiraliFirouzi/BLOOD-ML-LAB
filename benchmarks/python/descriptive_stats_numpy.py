"""NumPy baseline for the descriptive-statistics and regression-metrics benchmark.

Same dataset and formulas as benchmarks/blood/descriptive_stats/main.blood, computed with
vectorized NumPy reductions instead of Kahan loops. Only the statistic calls are timed.
Run: python benchmarks/python/descriptive_stats_numpy.py
"""

import time

import numpy as np

N = 1_024_000


def main():
    ii = np.arange(N, dtype=np.int64)
    xs = (ii % 1024 - 511.5) / 512.0
    noise = ((ii * 37) % 11) / 10.0 - 0.5
    preds = 2.0 * xs + 1.5
    ys = preds + 0.25 * noise

    t0 = time.perf_counter_ns()
    mean_x = float(xs.mean())
    var_x = float(xs.var())
    std_x = float(xs.std())
    mx = float(xs.mean())
    my = float(ys.mean())
    cov_xy = float(np.mean((xs - mx) * (ys - my)))
    corr_xy = float(np.corrcoef(xs, ys)[0, 1])
    mse_v = float(np.mean((preds - ys) ** 2))
    mae_v = float(np.mean(np.abs(preds - ys)))
    ss_res = float(np.sum((preds - ys) ** 2))
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    r2_v = 1.0 - ss_res / ss_tot
    t1 = time.perf_counter_ns()

    print(
        f"lang=python+numpy n={N} mean_x={mean_x!r} var_x={var_x!r} std_x={std_x!r} "
        f"cov_xy={cov_xy!r} corr_xy={corr_xy!r} mse={mse_v!r} mae={mae_v!r} r2={r2_v!r} "
        f"fit_ns={t1 - t0}"
    )


if __name__ == "__main__":
    main()
