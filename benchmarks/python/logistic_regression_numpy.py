"""NumPy baseline for the binary logistic-regression benchmark.

Same dataset, formulas and hyperparameters as
benchmarks/blood/logistic_regression/main.blood, with vectorized gradients instead of
Kahan loops. Only the fit is timed.
Run: python benchmarks/python/logistic_regression_numpy.py
      python benchmarks/python/logistic_regression_numpy.py --history
"""

import sys
import time

import numpy as np

N = 20_000
EPOCHS = 100
LR = 0.5


def sigmoid(z):
    out = np.empty_like(z)
    pos = z >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def cross_entropy(label, z):
    return float(np.mean(np.where(label, np.logaddexp(0.0, -z), np.logaddexp(0.0, z))))


def main():
    ii = np.arange(N, dtype=np.int64)
    label = ii % 2 == 0
    h1 = (ii * 2654435761) % 4294967296
    h2 = ((ii + 1) * 2246822519) % 4294967296
    u1 = h1.astype(np.float64) / 4294967296.0
    u2 = h2.astype(np.float64) / 4294967296.0
    c = np.where(label, 0.75, -0.75)
    x1 = c + (2.0 * u1 - 1.0)
    x2 = c + (2.0 * u2 - 1.0)
    y = label.astype(np.float64)

    if len(sys.argv) > 1 and sys.argv[1] == "--history":
        w1 = 0.0
        w2 = 0.0
        b = 0.0
        for epoch in range(EPOCHS + 1):
            z = w1 * x1 + w2 * x2 + b
            print(f"{epoch},{cross_entropy(label, z)!r}")
            if epoch == EPOCHS:
                break
            p = sigmoid(z)
            err = p - y
            w1 -= LR * (float(np.dot(err, x1)) / N)
            w2 -= LR * (float(np.dot(err, x2)) / N)
            b -= LR * float(err.mean())
        return

    t0 = time.perf_counter_ns()
    w1 = 0.0
    w2 = 0.0
    b = 0.0
    for _ in range(EPOCHS):
        p = sigmoid(w1 * x1 + w2 * x2 + b)
        err = p - y
        w1 -= LR * float(np.dot(err, x1)) / N
        w2 -= LR * float(np.dot(err, x2)) / N
        b -= LR * float(err.mean())
    t1 = time.perf_counter_ns()

    z = w1 * x1 + w2 * x2 + b
    loss = cross_entropy(label, z)
    acc = float(np.mean((sigmoid(z) >= 0.5) == label))
    print(
        f"lang=python+numpy n={N} epochs={EPOCHS} lr={LR} w1={w1!r} w2={w2!r} b={b!r} "
        f"log_loss={loss!r} accuracy={acc!r} fit_ns={t1 - t0}"
    )


if __name__ == "__main__":
    main()
