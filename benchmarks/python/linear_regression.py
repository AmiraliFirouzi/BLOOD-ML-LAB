"""Pure-Python baseline for the linear-regression gradient-descent benchmark.

Same dataset, update rule and hyperparameters as
benchmarks/blood/linear_regression/main.blood. Only the fit loop is timed.
Run: python benchmarks/python/linear_regression.py
      python benchmarks/python/linear_regression.py --history
"""

import sys
import time

N = 100_000
EPOCHS = 200
LR = 0.5


def make_data(n):
    xs = [i * 0.00002 - 1.0 for i in range(n)]
    ys = [2.0 * x + 1.5 for x in xs]
    return xs, ys


def fit_gradient_descent(xs, ys, epochs, lr):
    n = len(xs)
    w = 0.0
    b = 0.0
    for _ in range(epochs):
        gw = 0.0
        gb = 0.0
        for x, y in zip(xs, ys):
            err = w * x + b - y
            gw += err * x
            gb += err
        w -= lr * (gw / n)
        b -= lr * (gb / n)
    return w, b


def mse(xs, ys, w, b):
    total = 0.0
    for x, y in zip(xs, ys):
        err = w * x + b - y
        total += err * err
    return total / len(xs)


def print_history(xs, ys, epochs, lr):
    n = len(xs)
    w = 0.0
    b = 0.0
    for epoch in range(epochs + 1):
        print(f"{epoch},{mse(xs, ys, w, b)!r}")
        if epoch == epochs:
            break
        gw = 0.0
        gb = 0.0
        for x, y in zip(xs, ys):
            err = w * x + b - y
            gw += err * x
            gb += err
        w -= lr * (gw / n)
        b -= lr * (gb / n)


def main():
    xs, ys = make_data(N)
    if len(sys.argv) > 1 and sys.argv[1] == "--history":
        print_history(xs, ys, EPOCHS, LR)
        return
    t0 = time.perf_counter_ns()
    w, b = fit_gradient_descent(xs, ys, EPOCHS, LR)
    t1 = time.perf_counter_ns()
    loss = mse(xs, ys, w, b)
    print(
        f"lang=python n={N} epochs={EPOCHS} lr={LR} "
        f"w={w!r} b={b!r} mse={loss!r} fit_ns={t1 - t0}"
    )


if __name__ == "__main__":
    main()
