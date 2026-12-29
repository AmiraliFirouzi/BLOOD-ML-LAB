"""Optimized ("peak") NumPy baseline for the k-means benchmark.

Same dataset, SplitMix64 seeded k-means++ initialization, Lloyd iterations, tie rules and
empty-cluster recovery as benchmarks/blood/k_means/main.blood. The exact-parity NumPy
baseline reproduces the scalar left-to-right sums and weighted scan in Python loops;
this version computes the weighted cumulative distribution with `np.cumsum`/`searchsorted`
and the inertia with `np.sum`, keeping the per-iteration distance, assignment, and
centroid updates vectorized. Only the fit is timed.
Run: python benchmarks/python/k_means_peak.py
      python benchmarks/python/k_means_peak.py --history
"""

import sys
import time

import numpy as np

N = 12000
DIMS = 2
K = 6
MAX_ITER = 50
SEED = 7
SPREAD = 4.0

MASK = (1 << 64) - 1
GAMMA = 11400714819323198485
MIX1 = 13787848793156543929
MIX2 = 10723151780598845931
UNIT_SCALE = 0.00000000000000011102230246251565


class SplitMix64:
    """Matches std.rand.seeded: SplitMix64 with the same rejection rule for below(n)."""

    def __init__(self, seed):
        self.state = seed & MASK

    def next(self):
        self.state = (self.state + GAMMA) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * MIX1) & MASK
        z = ((z ^ (z >> 27)) * MIX2) & MASK
        return z ^ (z >> 31)

    def below(self, n):
        skip = (1 << 64) % n
        while True:
            x = self.next()
            if x >= skip:
                return x % n

    def unit(self):
        return (self.next() >> 11) * UNIT_SCALE


def hash32(ii):
    h0 = (ii * np.int64(2654435761) + np.int64(1013904223)) % np.int64(4294967296)
    h1 = h0 ^ (h0 // np.int64(65536))
    h2 = (h1 * np.int64(1597334677) + np.int64(3812015801)) % np.int64(4294967296)
    return h2 ^ (h2 // np.int64(8192))


def make_data():
    ii = np.arange(N, dtype=np.int64)
    c = ii % K
    cx = (c % 3).astype(np.float64) * 8.0
    cy = (c // 3).astype(np.float64) * 8.0
    u1 = hash32(ii).astype(np.float64) / 4294967296.0
    u2 = hash32(ii + np.int64(100003)).astype(np.float64) / 4294967296.0
    x = cx + SPREAD * (2.0 * u1 - 1.0)
    y = cy + SPREAD * (2.0 * u2 - 1.0)
    return np.column_stack((x, y))


def squared_distances(data, centroids, data_sq):
    centroid_sq = (centroids * centroids).sum(axis=1)
    d2 = data_sq[:, None] + centroid_sq[None, :] - 2.0 * (data @ centroids.T)
    return np.maximum(d2, 0.0)


def kmeans_plus_plus(data, k, seed):
    n = data.shape[0]
    data_sq = (data * data).sum(axis=1)
    rng = SplitMix64(seed)
    chosen = np.zeros(n, dtype=bool)
    first = rng.below(n)
    chosen[first] = True
    centroids = data[first].reshape(1, DIMS).copy()
    placed = 1
    while placed < k:
        d2 = squared_distances(data, centroids, data_sq)
        nearest = d2.min(axis=1)
        cumulative = np.cumsum(nearest)
        total = float(cumulative[-1])
        pick = n
        if total > 0.0:
            rem = rng.unit() * total
            pick = int(np.searchsorted(cumulative, rem, side="right"))
            if pick >= n:
                positive = np.flatnonzero(nearest > 0.0)
                pick = int(positive[-1]) if positive.size else n
        if pick == n:
            unchosen = np.flatnonzero(~chosen)
            pick = int(unchosen[0]) if unchosen.size else n
        if pick == n:
            raise RuntimeError("k-means++ could not choose a point")
        chosen[pick] = True
        centroids = np.vstack((centroids, data[pick]))
        placed += 1
    return centroids


def fit_kmeans(data, k, max_iter, seed):
    n, dims = data.shape
    data_sq = (data * data).sum(axis=1)
    centroids = kmeans_plus_plus(data, k, seed)
    labels = np.zeros(n, dtype=np.int64)
    counts = np.zeros(k, dtype=np.int64)
    history = []
    has_prev = False
    iterations = 0
    final_inertia = 0.0
    rows = np.arange(n)
    for it in range(1, max_iter + 1):
        d2 = squared_distances(data, centroids, data_sq)
        new_labels = np.argmin(d2, axis=1)
        distances = d2[rows, new_labels]
        new_counts = np.bincount(new_labels, minlength=k).astype(np.int64)
        for e in range(k):
            if new_counts[e] == 0:
                eligible = new_counts[new_labels] > 1
                masked = np.where(eligible, distances, -1.0)
                pick = int(np.argmax(masked))
                old = int(new_labels[pick])
                new_counts[old] -= 1
                new_labels[pick] = e
                new_counts[e] = 1
        sums = np.zeros((k, dims), dtype=np.float64)
        for j in range(dims):
            sums[:, j] = np.bincount(new_labels, weights=data[:, j], minlength=k)
        new_centroids = sums / new_counts.astype(np.float64)[:, None]
        residual = data - new_centroids[new_labels]
        row_d2 = (residual * residual).sum(axis=1)
        inertia = float(row_d2.sum())
        history.append(inertia)
        same = has_prev and np.array_equal(new_labels, labels)
        labels = new_labels
        centroids = new_centroids
        counts = new_counts
        iterations = it
        final_inertia = inertia
        if same and has_prev:
            break
        has_prev = True
    return {
        "centroids": centroids,
        "labels": labels,
        "counts": counts,
        "inertia": final_inertia,
        "iterations": iterations,
        "history": history,
    }


def main():
    data = make_data()
    if len(sys.argv) > 1 and sys.argv[1] == "--history":
        m = fit_kmeans(data, K, MAX_ITER, SEED)
        for t, value in enumerate(m["history"], start=1):
            print(f"{t},{value!r}")
        return

    t0 = time.perf_counter_ns()
    m = fit_kmeans(data, K, MAX_ITER, SEED)
    t1 = time.perf_counter_ns()
    cents = m["centroids"].ravel()
    fields = " ".join(f"c{i}={float(v)!r}" for i, v in enumerate(cents))
    print(
        f"lang=python+numpy-peak n={N} dims={DIMS} k={K} seed={SEED} iterations={m['iterations']} "
        f"inertia={m['inertia']!r} {fields} fit_ns={t1 - t0}"
    )


if __name__ == "__main__":
    main()
