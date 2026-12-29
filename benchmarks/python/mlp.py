"""Pure-Python baseline for the two-layer MLP backpropagation benchmark.

Same four-cluster XOR dataset, deterministic initialization, sigmoid and softplus
cross-entropy, Kahan-compensated gradient sums, full-batch update rule, and
hyperparameters as benchmarks/blood/mlp/main.blood. Only the fit is timed.
Run: python benchmarks/python/mlp.py
     python benchmarks/python/mlp.py --history
"""

import math
import sys
import time

N_TRAIN = 1000
N_TEST = 400
HIDDEN = 4
EPOCHS = 300
LR = 2.0
SEED = 7
SPREAD = 0.6


def hash32(i):
    h0 = (i * 2654435761 + 1013904223) % 4294967296
    h1 = h0 ^ (h0 >> 16)
    h2 = (h1 * 1597334677 + 3812015801) % 4294967296
    return h2 ^ (h2 >> 13)


def make_data(start, n):
    xs1, xs2, ys = [], [], []
    for k in range(n):
        i = start + k
        q = i % 4
        cx = 1.0 if q == 1 or q == 3 else -1.0
        cy = 1.0 if q >= 2 else -1.0
        label = q == 0 or q == 3
        u1 = hash32(i) / 4294967296.0
        u2 = hash32(i + 100003) / 4294967296.0
        xs1.append(cx + SPREAD * (2.0 * u1 - 1.0))
        xs2.append(cy + SPREAD * (2.0 * u2 - 1.0))
        ys.append(label)
    return xs1, xs2, ys


def weight(seed, index):
    base = (seed % 4294967296) * 1000003
    return hash32(base + index * 7919 + 12345) / 4294967296.0 - 0.5


def sigmoid(z):
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def softplus(z):
    return max(z, 0.0) + math.log1p(math.exp(-abs(z)))


def kahan_add(total, comp, value):
    y = value - comp
    t = total + y
    return t, (t - total) - y


def init_model():
    w1x1 = [weight(SEED, j) for j in range(HIDDEN)]
    w1x2 = [weight(SEED, HIDDEN + j) for j in range(HIDDEN)]
    b1 = [0.0] * HIDDEN
    w2 = [weight(SEED, 2 * HIDDEN + j) for j in range(HIDDEN)]
    return w1x1, w1x2, b1, w2, 0.0


def gradient(xs1, xs2, ys, w1x1, w1x2, b1, w2, b2):
    n = len(xs1)
    g = [0.0] * (4 * HIDDEN + 1)
    c = [0.0] * (4 * HIDDEN + 1)
    for x1, x2, y in zip(xs1, xs2, ys):
        hs = [
            sigmoid(w1x1[j] * x1 + w1x2[j] * x2 + b1[j])
            for j in range(HIDDEN)
        ]
        z = b2
        for j in range(HIDDEN):
            z += w2[j] * hs[j]
        p = sigmoid(z)
        delta = p - (1.0 if y else 0.0)

        i0 = 4 * HIDDEN
        y0 = delta - c[i0]
        t0 = g[i0] + y0
        c[i0] = (t0 - g[i0]) - y0
        g[i0] = t0

        for j in range(HIDDEN):
            hj = hs[j]
            iw2 = 3 * HIDDEN + j
            d_out = delta * hj
            yw = d_out - c[iw2]
            tw = g[iw2] + yw
            c[iw2] = (tw - g[iw2]) - yw
            g[iw2] = tw

            d_h = delta * w2[j] * hj * (1.0 - hj)
            ib1 = 2 * HIDDEN + j
            yb = d_h - c[ib1]
            tb = g[ib1] + yb
            c[ib1] = (tb - g[ib1]) - yb
            g[ib1] = tb

            dx1 = d_h * x1
            y1 = dx1 - c[j]
            t1 = g[j] + y1
            c[j] = (t1 - g[j]) - y1
            g[j] = t1

            idx2 = HIDDEN + j
            dx2 = d_h * x2
            y2 = dx2 - c[idx2]
            t2 = g[idx2] + y2
            c[idx2] = (t2 - g[idx2]) - y2
            g[idx2] = t2

    gw1x1 = [g[j] / n for j in range(HIDDEN)]
    gw1x2 = [g[HIDDEN + j] / n for j in range(HIDDEN)]
    gb1 = [g[2 * HIDDEN + j] / n for j in range(HIDDEN)]
    gw2 = [g[3 * HIDDEN + j] / n for j in range(HIDDEN)]
    gb2 = g[4 * HIDDEN] / n
    return gw1x1, gw1x2, gb1, gw2, gb2


def fit(xs1, xs2, ys, record=False):
    w1x1, w1x2, b1, w2, b2 = init_model()
    history = []
    for epoch in range(EPOCHS + 1):
        if record:
            history.append(log_loss(xs1, xs2, ys, w1x1, w1x2, b1, w2, b2))
        if epoch == EPOCHS:
            break
        gw1x1, gw1x2, gb1, gw2, gb2 = gradient(
            xs1, xs2, ys, w1x1, w1x2, b1, w2, b2
        )
        for j in range(HIDDEN):
            w1x1[j] -= LR * gw1x1[j]
            w1x2[j] -= LR * gw1x2[j]
            b1[j] -= LR * gb1[j]
            w2[j] -= LR * gw2[j]
        b2 -= LR * gb2
    return w1x1, w1x2, b1, w2, b2, history


def score(x1, x2, w1x1, w1x2, b1, w2, b2):
    z = b2
    for j in range(HIDDEN):
        z += w2[j] * sigmoid(w1x1[j] * x1 + w1x2[j] * x2 + b1[j])
    return z


def log_loss(xs1, xs2, ys, w1x1, w1x2, b1, w2, b2):
    total = 0.0
    comp = 0.0
    for x1, x2, y in zip(xs1, xs2, ys):
        z = score(x1, x2, w1x1, w1x2, b1, w2, b2)
        loss = softplus(-z) if y else softplus(z)
        total, comp = kahan_add(total, comp, loss)
    return total / len(xs1)


def evaluate(xs1, xs2, ys, w1x1, w1x2, b1, w2, b2):
    correct = 0
    positives = 0
    for x1, x2, y in zip(xs1, xs2, ys):
        predicted = score(x1, x2, w1x1, w1x2, b1, w2, b2) >= 0.0
        if predicted == y:
            correct += 1
        if predicted:
            positives += 1
    return correct / len(xs1), positives


def main():
    tr1, tr2, try_ = make_data(0, N_TRAIN)
    te1, te2, tey = make_data(N_TRAIN, N_TEST)
    if len(sys.argv) > 1 and sys.argv[1] == "--history":
        _, _, _, _, _, history = fit(tr1, tr2, try_, record=True)
        for epoch, loss in enumerate(history):
            print(f"{epoch},{loss!r}")
        return

    t0 = time.perf_counter_ns()
    w1x1, w1x2, b1, w2, b2, _ = fit(tr1, tr2, try_)
    t1 = time.perf_counter_ns()

    train_loss = log_loss(tr1, tr2, try_, w1x1, w1x2, b1, w2, b2)
    train_accuracy, _ = evaluate(tr1, tr2, try_, w1x1, w1x2, b1, w2, b2)
    test_loss = log_loss(te1, te2, tey, w1x1, w1x2, b1, w2, b2)
    test_accuracy, positives = evaluate(te1, te2, tey, w1x1, w1x2, b1, w2, b2)
    print(
        f"lang=python n={N_TRAIN} test_n={N_TEST} hidden={HIDDEN} epochs={EPOCHS} "
        f"lr={LR!r} seed={SEED} spread={SPREAD!r} "
        f"w1x1_0={w1x1[0]!r} w1x1_1={w1x1[1]!r} w1x1_2={w1x1[2]!r} w1x1_3={w1x1[3]!r} "
        f"w1x2_0={w1x2[0]!r} w1x2_1={w1x2[1]!r} w1x2_2={w1x2[2]!r} w1x2_3={w1x2[3]!r} "
        f"b1_0={b1[0]!r} b1_1={b1[1]!r} b1_2={b1[2]!r} b1_3={b1[3]!r} "
        f"w2_0={w2[0]!r} w2_1={w2[1]!r} w2_2={w2[2]!r} w2_3={w2[3]!r} b2={b2!r} "
        f"train_loss={train_loss!r} train_accuracy={train_accuracy!r} "
        f"test_loss={test_loss!r} test_accuracy={test_accuracy!r} "
        f"predicted_true={positives} fit_ns={t1 - t0}"
    )


if __name__ == "__main__":
    main()
