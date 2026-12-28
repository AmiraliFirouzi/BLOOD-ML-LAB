"""Pure-Python baseline for the k-means benchmark.

Same dataset, SplitMix64 seeded k-means++ initialization, Lloyd iterations, tie rules and
empty-cluster recovery as benchmarks/blood/k_means/main.blood. Only the fit is timed.
Run: python benchmarks/python/k_means.py
     python benchmarks/python/k_means.py --history
"""

import sys
import time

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
        return (z ^ (z >> 31)) & MASK

    def below(self, n):
        skip = (1 << 64) % n
        while True:
            x = self.next()
            if x >= skip:
                return x % n

    def unit(self):
        return (self.next() >> 11) * UNIT_SCALE


def hash32(i):
    h0 = (i * 2654435761 + 1013904223) % 4294967296
    h1 = h0 ^ (h0 // 65536)
    h2 = (h1 * 1597334677 + 3812015801) % 4294967296
    return h2 ^ (h2 // 8192)


def make_data():
    data = []
    for i in range(N):
        c = i % K
        cx = float(c % 3) * 8.0
        cy = float(c // 3) * 8.0
        u1 = hash32(i) / 4294967296.0
        u2 = hash32(i + 100003) / 4294967296.0
        data.append(cx + SPREAD * (2.0 * u1 - 1.0))
        data.append(cy + SPREAD * (2.0 * u2 - 1.0))
    return data


def row_d2(data, i, centroids, c, dims):
    base = i * dims
    cb = c * dims
    d = 0.0
    for j in range(dims):
        diff = data[base + j] - centroids[cb + j]
        d += diff * diff
    return d


def kmeans_plus_plus(data, dims, k, seed):
    n = len(data) // dims
    rng = SplitMix64(seed)
    centroids = []
    chosen = [False] * n
    first = rng.below(n)
    chosen[first] = True
    for j in range(dims):
        centroids.append(data[first * dims + j])
    placed = 1
    while placed < k:
        nearest = []
        total = 0.0
        for i in range(n):
            best = row_d2(data, i, centroids, 0, dims)
            for c in range(1, placed):
                d = row_d2(data, i, centroids, c, dims)
                if d < best:
                    best = d
            nearest.append(best)
            total += best
        pick = n
        if total > 0.0:
            rem = rng.unit() * total
            for i in range(n):
                if rem < nearest[i]:
                    pick = i
                    break
                rem -= nearest[i]
            if pick == n:
                for i in range(n):
                    if nearest[i] > 0.0:
                        pick = i
        if pick == n:
            for i in range(n):
                if not chosen[i]:
                    pick = i
                    break
        if pick == n:
            raise RuntimeError("k-means++ could not choose a point")
        chosen[pick] = True
        for j in range(dims):
            centroids.append(data[pick * dims + j])
        placed += 1
    return centroids


def fit_kmeans(data, dims, k, max_iter, seed):
    n = len(data) // dims
    centroids = kmeans_plus_plus(data, dims, k, seed)
    labels = [0] * n
    counts = [0] * k
    history = []
    has_prev = False
    iterations = 0
    final_inertia = 0.0
    for it in range(1, max_iter + 1):
        new_labels = []
        distances = []
        for i in range(n):
            best = 0
            best_d = row_d2(data, i, centroids, 0, dims)
            for c in range(1, k):
                d = row_d2(data, i, centroids, c, dims)
                if d < best_d:
                    best_d = d
                    best = c
            new_labels.append(best)
            distances.append(best_d)
        new_counts = [0] * k
        for i in range(n):
            new_counts[new_labels[i]] += 1
        for e in range(k):
            if new_counts[e] == 0:
                pick = n
                pick_d = 0.0
                for i in range(n):
                    if new_counts[new_labels[i]] > 1:
                        if pick == n or distances[i] > pick_d:
                            pick = i
                            pick_d = distances[i]
                if pick == n:
                    raise RuntimeError("no donor sample for an empty cluster")
                old = new_labels[pick]
                new_counts[old] -= 1
                new_labels[pick] = e
                new_counts[e] = 1
        sums = [0.0] * (k * dims)
        out_counts = [0] * k
        for i in range(n):
            lab = new_labels[i]
            out_counts[lab] += 1
            for j in range(dims):
                sums[lab * dims + j] += data[i * dims + j]
        new_centroids = []
        for c in range(k):
            cnt = out_counts[c]
            for j in range(dims):
                new_centroids.append(sums[c * dims + j] / cnt)
        inertia = 0.0
        for i in range(n):
            inertia += row_d2(data, i, new_centroids, new_labels[i], dims)
        history.append(inertia)
        same = has_prev and new_labels == labels
        labels = new_labels
        centroids = new_centroids
        counts = out_counts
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
        m = fit_kmeans(data, DIMS, K, MAX_ITER, SEED)
        for t, value in enumerate(m["history"], start=1):
            print(f"{t},{value!r}")
        return

    t0 = time.perf_counter_ns()
    m = fit_kmeans(data, DIMS, K, MAX_ITER, SEED)
    t1 = time.perf_counter_ns()
    cents = " ".join(f"c{i}={v!r}" for i, v in enumerate(m["centroids"]))
    print(
        f"lang=python n={N} dims={DIMS} k={K} seed={SEED} iterations={m['iterations']} "
        f"inertia={m['inertia']!r} {cents} fit_ns={t1 - t0}"
    )


if __name__ == "__main__":
    main()
