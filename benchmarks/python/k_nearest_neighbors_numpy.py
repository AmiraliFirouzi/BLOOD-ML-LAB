"""NumPy baseline for the k-nearest-neighbours benchmark.

Same dataset, squared Euclidean distances, stable argsort (ties by lower index), tie rules
and k = 5 as benchmarks/blood/k_nearest_neighbors/main.blood. Only the 600 query
predictions are timed.
Run: python benchmarks/python/k_nearest_neighbors_numpy.py
"""

import time

import numpy as np

N_TRAIN = 2400
N_QUERY = 600
K = 5
SPREAD = 1.4


def hash32(ii):
    h0 = (ii * np.int64(2654435761) + np.int64(1013904223)) % np.int64(4294967296)
    h1 = h0 ^ (h0 // np.int64(65536))
    h2 = (h1 * np.int64(1597334677) + np.int64(3812015801)) % np.int64(4294967296)
    return h2 ^ (h2 // np.int64(8192))


def make_data(start, n):
    ii = np.arange(start, start + n, dtype=np.int64)
    label = ii % 2 == 0
    u1 = hash32(ii).astype(np.float64) / 4294967296.0
    u2 = hash32(ii + np.int64(100003)).astype(np.float64) / 4294967296.0
    c = np.where(label, 0.75, -0.75)
    x1 = c + SPREAD * (2.0 * u1 - 1.0)
    x2 = c + SPREAD * (2.0 * u2 - 1.0)
    return x1, x2, label


def main():
    tx1, tx2, ty = make_data(0, N_TRAIN)
    qx1, qx2, qy = make_data(N_TRAIN, N_QUERY)
    preds = np.empty(N_QUERY, dtype=bool)

    t0 = time.perf_counter_ns()
    for i in range(N_QUERY):
        d = (tx1 - qx1[i]) ** 2 + (tx2 - qx2[i]) ** 2
        order = np.argsort(d, kind="stable")[:K]
        votes = ty[order]
        votes_true = int(votes.sum())
        votes_false = K - votes_true
        if votes_true > votes_false:
            preds[i] = True
        elif votes_false > votes_true:
            preds[i] = False
        else:
            preds[i] = bool(votes[0])
    t1 = time.perf_counter_ns()

    accuracy = float(np.mean(preds == qy))
    predicted_true = int(preds.sum())
    print(
        f"lang=python+numpy n_train={N_TRAIN} n_query={N_QUERY} k={K} "
        f"accuracy={accuracy!r} predicted_true={predicted_true} fit_ns={t1 - t0}"
    )


if __name__ == "__main__":
    main()
