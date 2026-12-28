"""Pure-Python baseline for the binary logistic-regression benchmark.

Same dataset, formulas, evaluation order and Kahan summation as
benchmarks/blood/logistic_regression/main.blood. Only the fit is timed.
Run: python benchmarks/python/logistic_regression.py
      python benchmarks/python/logistic_regression.py --history
"""

import math
import sys
import time

N = 20_000
EPOCHS = 100
LR = 0.5


def sigmoid(z):
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def softplus(z):
    return max(z, 0.0) + math.log(1.0 + math.exp(-abs(z)))


def make_data():
    xs1 = []
    xs2 = []
    ys = []
    for i in range(N):
        label = i % 2 == 0
        h1 = (i * 2654435761) % 4294967296
        h2 = ((i + 1) * 2246822519) % 4294967296
        u1 = h1 / 4294967296.0
        u2 = h2 / 4294967296.0
        c = 0.75 if label else -0.75
        xs1.append(c + (2.0 * u1 - 1.0))
        xs2.append(c + (2.0 * u2 - 1.0))
        ys.append(label)
    return xs1, xs2, ys


def gradient(xs1, xs2, ys, w1, w2, b):
    gw1 = c1 = gw2 = c2 = gb = cb = 0.0
    for x1, x2, y in zip(xs1, xs2, ys):
        p = sigmoid(w1 * x1 + w2 * x2 + b)
        err = p - (1.0 if y else 0.0)
        term = err * x1 - c1
        t = gw1 + term
        c1 = (t - gw1) - term
        gw1 = t
        term = err * x2 - c2
        t = gw2 + term
        c2 = (t - gw2) - term
        gw2 = t
        term = err - cb
        t = gb + term
        cb = (t - gb) - term
        gb = t
    n = len(xs1)
    return gw1 / n, gw2 / n, gb / n


def fit(xs1, xs2, ys, epochs, lr):
    w1 = 0.0
    w2 = 0.0
    b = 0.0
    n = len(xs1)
    for _ in range(epochs):
        gw1 = c1 = gw2 = c2 = gb = cb = 0.0
        for x1, x2, y in zip(xs1, xs2, ys):
            p = sigmoid(w1 * x1 + w2 * x2 + b)
            err = p - (1.0 if y else 0.0)
            term = err * x1 - c1
            t = gw1 + term
            c1 = (t - gw1) - term
            gw1 = t
            term = err * x2 - c2
            t = gw2 + term
            c2 = (t - gw2) - term
            gw2 = t
            term = err - cb
            t = gb + term
            cb = (t - gb) - term
            gb = t
        w1 -= lr * gw1 / n
        w2 -= lr * gw2 / n
        b -= lr * gb / n
    return w1, w2, b


def log_loss(xs1, xs2, ys, w1, w2, b):
    total = 0.0
    c = 0.0
    for x1, x2, y in zip(xs1, xs2, ys):
        z = w1 * x1 + w2 * x2 + b
        li = softplus(-z) if y else softplus(z)
        term = li - c
        t = total + term
        c = (t - total) - term
        total = t
    return total / len(xs1)


def accuracy(xs1, xs2, ys, w1, w2, b):
    correct = 0
    for x1, x2, y in zip(xs1, xs2, ys):
        predicted = sigmoid(w1 * x1 + w2 * x2 + b) >= 0.5
        if predicted == y:
            correct += 1
    return correct / len(xs1)


def print_history(xs1, xs2, ys, epochs, lr):
    w1 = 0.0
    w2 = 0.0
    b = 0.0
    for epoch in range(epochs + 1):
        print(f"{epoch},{log_loss(xs1, xs2, ys, w1, w2, b)!r}")
        if epoch == epochs:
            break
        gw1, gw2, gb = gradient(xs1, xs2, ys, w1, w2, b)
        w1 -= lr * gw1
        w2 -= lr * gw2
        b -= lr * gb


def main():
    xs1, xs2, ys = make_data()
    if len(sys.argv) > 1 and sys.argv[1] == "--history":
        print_history(xs1, xs2, ys, EPOCHS, LR)
        return
    t0 = time.perf_counter_ns()
    w1, w2, b = fit(xs1, xs2, ys, EPOCHS, LR)
    t1 = time.perf_counter_ns()
    loss = log_loss(xs1, xs2, ys, w1, w2, b)
    acc = accuracy(xs1, xs2, ys, w1, w2, b)
    print(
        f"lang=python n={N} epochs={EPOCHS} lr={LR} w1={w1!r} w2={w2!r} b={b!r} "
        f"log_loss={loss!r} accuracy={acc!r} fit_ns={t1 - t0}"
    )


if __name__ == "__main__":
    main()
