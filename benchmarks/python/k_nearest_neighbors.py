"""Pure-Python baseline for the k-nearest-neighbours benchmark.

Same dataset, squared Euclidean distances, full sort, tie rules and k = 5 as
benchmarks/blood/k_nearest_neighbors/main.blood. Only the 600 query predictions are timed.
Run: python benchmarks/python/k_nearest_neighbors.py
      python benchmarks/python/k_nearest_neighbors.py --sweep
"""

import sys
import time

N_TRAIN = 2400
N_QUERY = 600
K = 5
SPREAD = 1.4


def hash32(i):
    h0 = (i * 2654435761 + 1013904223) % 4294967296
    h1 = h0 ^ (h0 // 65536)
    h2 = (h1 * 1597334677 + 3812015801) % 4294967296
    return h2 ^ (h2 // 8192)


def make_data(start, n):
    pts = []
    for k in range(n):
        i = start + k
        label = i % 2 == 0
        u1 = hash32(i) / 4294967296.0
        u2 = hash32(i + 100003) / 4294967296.0
        c = 0.75 if label else -0.75
        pts.append((c + SPREAD * (2.0 * u1 - 1.0), c + SPREAD * (2.0 * u2 - 1.0), label))
    return pts


def predict(train, query, k):
    qx1, qx2 = query[0], query[1]
    neighbors = []
    for idx, (x1, x2, label) in enumerate(train):
        dx = x1 - qx1
        dy = x2 - qx2
        neighbors.append((dx * dx + dy * dy, idx, label))
    neighbors.sort(key=lambda item: (item[0], item[1]))
    votes_true = 0
    for j in range(k):
        if neighbors[j][2]:
            votes_true += 1
    votes_false = k - votes_true
    if votes_true > votes_false:
        return True
    if votes_false > votes_true:
        return False
    return neighbors[0][2]


def print_sweep(train, queries):
    for k in range(1, 30, 2):
        preds = [predict(train, q, k) for q in queries]
        correct = sum(1 for p, q in zip(preds, queries) if p == q[2])
        accuracy = correct / len(queries)
        predicted_true = sum(1 for p in preds if p)
        print(f"{k},{accuracy!r},{predicted_true}")


def main():
    train = make_data(0, N_TRAIN)
    queries = make_data(N_TRAIN, N_QUERY)
    if len(sys.argv) > 1 and sys.argv[1] == "--sweep":
        print_sweep(train, queries)
        return

    t0 = time.perf_counter_ns()
    preds = [predict(train, q, K) for q in queries]
    t1 = time.perf_counter_ns()

    correct = sum(1 for p, q in zip(preds, queries) if p == q[2])
    accuracy = correct / N_QUERY
    predicted_true = sum(1 for p in preds if p)
    print(
        f"lang=python n_train={N_TRAIN} n_query={N_QUERY} k={K} "
        f"accuracy={accuracy!r} predicted_true={predicted_true} fit_ns={t1 - t0}"
    )


if __name__ == "__main__":
    main()
