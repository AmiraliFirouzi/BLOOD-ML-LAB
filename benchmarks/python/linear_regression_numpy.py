"""NumPy baseline for the linear-regression gradient-descent benchmark.

Same dataset, update rule and hyperparameters as
benchmarks/blood/linear_regression/main.blood; the per-epoch gradient is two
vectorized dot products instead of a Python loop. Only the fit loop is timed.
Run: python benchmarks/python/linear_regression_numpy.py
      python benchmarks/python/linear_regression_numpy.py --history
"""

import sys
import time

import numpy as np

N = 100_000
EPOCHS = 200
LR = 0.5


def print_history(xs, ys, epochs, lr):
    w = 0.0
    b = 0.0
    for epoch in range(epochs + 1):
        err = w * xs + b - ys
        loss = float(np.dot(err, err)) / N
        print(f"{epoch},{loss!r}")
        if epoch == epochs:
            break
        gw = float(np.dot(err, xs)) / N
        gb = float(err.mean())
        w -= LR * gw
        b -= LR * gb


def main():
    xs = np.arange(N, dtype=np.float64) * 0.00002 - 1.0
    ys = 2.0 * xs + 1.5
    if len(sys.argv) > 1 and sys.argv[1] == "--history":
        print_history(xs, ys, EPOCHS, LR)
        return

    t0 = time.perf_counter_ns()
    w = 0.0
    b = 0.0
    for _ in range(EPOCHS):
        err = w * xs + b - ys
        gw = float(np.dot(err, xs)) / N
        gb = float(err.mean())
        w -= LR * gw
        b -= LR * gb
    t1 = time.perf_counter_ns()

    err = w * xs + b - ys
    loss = float(np.dot(err, err)) / N
    print(
        f"lang=python+numpy n={N} epochs={EPOCHS} lr={LR} "
        f"w={w!r} b={b!r} mse={loss!r} fit_ns={t1 - t0}"
    )


if __name__ == "__main__":
    main()
