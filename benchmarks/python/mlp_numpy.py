"""NumPy baseline for the two-layer MLP backpropagation benchmark.

Same four-cluster XOR dataset, deterministic initialization, sigmoid and softplus
cross-entropy, and full-batch update rule as benchmarks/blood/mlp/main.blood, with
vectorized NumPy matrix products and gradients. Only the fit is timed.
Run: python benchmarks/python/mlp_numpy.py
     python benchmarks/python/mlp_numpy.py --history
"""

import sys
import time

import numpy as np

N_TRAIN = 1000
N_TEST = 400
HIDDEN = 4
EPOCHS = 300
LR = 2.0
SEED = 7
SPREAD = 0.6


def hash32(ii):
    h0 = (ii * np.int64(2654435761) + np.int64(1013904223)) % np.int64(4294967296)
    h1 = h0 ^ (h0 // np.int64(65536))
    h2 = (h1 * np.int64(1597334677) + np.int64(3812015801)) % np.int64(4294967296)
    return h2 ^ (h2 // np.int64(8192))


def hash32_scalar(i):
    h0 = (i * 2654435761 + 1013904223) % 4294967296
    h1 = h0 ^ (h0 >> 16)
    h2 = (h1 * 1597334677 + 3812015801) % 4294967296
    return h2 ^ (h2 >> 13)


def weight(seed, index):
    base = (seed % 4294967296) * 1000003
    return hash32_scalar(base + index * 7919 + 12345) / 4294967296.0 - 0.5


def make_data(start, n):
    ii = np.arange(start, start + n, dtype=np.int64)
    q = ii % np.int64(4)
    cx = np.where((q == np.int64(1)) | (q == np.int64(3)), 1.0, -1.0)
    cy = np.where(q >= np.int64(2), 1.0, -1.0)
    label = (q == np.int64(0)) | (q == np.int64(3))
    u1 = hash32(ii).astype(np.float64) / 4294967296.0
    u2 = hash32(ii + np.int64(100003)).astype(np.float64) / 4294967296.0
    x1 = cx + SPREAD * (2.0 * u1 - 1.0)
    x2 = cy + SPREAD * (2.0 * u2 - 1.0)
    return x1, x2, label


def sigmoid(z):
    out = np.empty_like(z)
    pos = z >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def softplus(z):
    return np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z)))


def init_model():
    w1x1 = np.array([weight(SEED, j) for j in range(HIDDEN)], dtype=np.float64)
    w1x2 = np.array([weight(SEED, HIDDEN + j) for j in range(HIDDEN)], dtype=np.float64)
    b1 = np.zeros(HIDDEN, dtype=np.float64)
    w2 = np.array([weight(SEED, 2 * HIDDEN + j) for j in range(HIDDEN)], dtype=np.float64)
    return w1x1, w1x2, b1, w2, 0.0


def log_loss(x1, x2, y, w1x1, w1x2, b1, w2, b2):
    h = sigmoid(np.outer(x1, w1x1) + np.outer(x2, w1x2) + b1)
    z = h @ w2 + b2
    losses = np.where(y, softplus(-z), softplus(z))
    return float(np.mean(losses))


def fit(x1, x2, y, record=False):
    n = x1.shape[0]
    yf = y.astype(np.float64)
    w1x1, w1x2, b1, w2, b2 = init_model()
    history = []
    for epoch in range(EPOCHS + 1):
        if record:
            history.append(log_loss(x1, x2, y, w1x1, w1x2, b1, w2, b2))
        if epoch == EPOCHS:
            break
        z1 = np.outer(x1, w1x1) + np.outer(x2, w1x2) + b1
        h = sigmoid(z1)
        z2 = h @ w2 + b2
        p = sigmoid(z2)
        d = p - yf
        gw2 = h.T @ d / n
        gb2 = float(d.mean())
        dh = np.outer(d, w2) * h * (1.0 - h)
        gw1x1 = dh.T @ x1 / n
        gw1x2 = dh.T @ x2 / n
        gb1 = dh.mean(axis=0)
        w1x1 -= LR * gw1x1
        w1x2 -= LR * gw1x2
        b1 -= LR * gb1
        w2 -= LR * gw2
        b2 -= LR * gb2
    return w1x1, w1x2, b1, w2, b2, history


def evaluate(x1, x2, y, w1x1, w1x2, b1, w2, b2):
    h = sigmoid(np.outer(x1, w1x1) + np.outer(x2, w1x2) + b1)
    z = h @ w2 + b2
    predicted = z >= 0.0
    return float(np.mean(predicted == y)), int(np.sum(predicted))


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
        f"lang=numpy n={N_TRAIN} test_n={N_TEST} hidden={HIDDEN} epochs={EPOCHS} "
        f"lr={LR!r} seed={SEED} spread={SPREAD!r} "
        f"w1x1_0={float(w1x1[0])!r} w1x1_1={float(w1x1[1])!r} "
        f"w1x1_2={float(w1x1[2])!r} w1x1_3={float(w1x1[3])!r} "
        f"w1x2_0={float(w1x2[0])!r} w1x2_1={float(w1x2[1])!r} "
        f"w1x2_2={float(w1x2[2])!r} w1x2_3={float(w1x2[3])!r} "
        f"b1_0={float(b1[0])!r} b1_1={float(b1[1])!r} "
        f"b1_2={float(b1[2])!r} b1_3={float(b1[3])!r} "
        f"w2_0={float(w2[0])!r} w2_1={float(w2[1])!r} "
        f"w2_2={float(w2[2])!r} w2_3={float(w2[3])!r} b2={b2!r} "
        f"train_loss={train_loss!r} train_accuracy={train_accuracy!r} "
        f"test_loss={test_loss!r} test_accuracy={test_accuracy!r} "
        f"predicted_true={positives} fit_ns={t1 - t0}"
    )


if __name__ == "__main__":
    main()
