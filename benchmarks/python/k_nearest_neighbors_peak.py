"""Optimized ("peak") NumPy baseline for the k-nearest-neighbours benchmark.

Same dataset, squared Euclidean distances, tie rules and k = 5 as
benchmarks/blood/k_nearest_neighbors/main.blood. Instead of sorting every query's
distance vector, this baseline computes all query distances at once, uses
`np.argpartition` for O(n) selection, and falls back to a stable lexicographic sort only
for rows whose k-th distance has ties across the selection boundary. Only the 600 query
predictions are timed.
Run: python benchmarks/python/k_nearest_neighbors_peak.py
      python benchmarks/python/k_nearest_neighbors_peak.py --sweep
"""

import sys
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


def predict_all(tx1, tx2, ty, qx1, qx2, k):
    d = (qx1[:, None] - tx1[None, :]) ** 2 + (qx2[:, None] - tx2[None, :]) ** 2
    n_query = d.shape[0]
    rows = np.arange(n_query)
    part = np.argpartition(d, k - 1, axis=1)[:, :k]
    cand_d = d[rows[:, None], part]
    order = np.lexsort((part, cand_d), axis=1)
    selected = np.take_along_axis(part, order, axis=1)
    selected_d = np.take_along_axis(d, selected, axis=1)
    boundary = selected_d[:, -1]
    tied_rows = np.flatnonzero(np.sum(d <= boundary[:, None], axis=1) > k)
    train_index = np.arange(d.shape[1])
    for row in tied_rows:
        selected[row] = np.lexsort((train_index, d[row]))[:k]
    votes = ty[selected]
    votes_true = votes.sum(axis=1, dtype=np.int64)
    votes_false = k - votes_true
    preds = votes_true > votes_false
    tied_vote = votes_true == votes_false
    if np.any(tied_vote):
        preds[tied_vote] = votes[tied_vote, 0]
    return preds


def main():
    tx1, tx2, ty = make_data(0, N_TRAIN)
    qx1, qx2, qy = make_data(N_TRAIN, N_QUERY)

    if len(sys.argv) > 1 and sys.argv[1] == "--sweep":
        for k in range(1, 30, 2):
            preds = predict_all(tx1, tx2, ty, qx1, qx2, k)
            accuracy = float(np.mean(preds == qy))
            predicted_true = int(preds.sum())
            print(f"{k},{accuracy!r},{predicted_true}")
        return

    t0 = time.perf_counter_ns()
    preds = predict_all(tx1, tx2, ty, qx1, qx2, K)
    t1 = time.perf_counter_ns()

    accuracy = float(np.mean(preds == qy))
    predicted_true = int(preds.sum())
    print(
        f"lang=python+numpy-peak n_train={N_TRAIN} n_query={N_QUERY} k={K} "
        f"accuracy={accuracy!r} predicted_true={predicted_true} fit_ns={t1 - t0}"
    )


if __name__ == "__main__":
    main()
