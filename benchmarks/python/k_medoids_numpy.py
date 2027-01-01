"""NumPy baseline for the k-medoids benchmark.

Same dataset, Euclidean pairwise distances, PAM BUILD initialization, SWAP loop,
and tie rules as benchmarks/blood/k_medoids/main.blood, using vectorized NumPy matrix
and reduction operations. Only the fit is timed.
Run: python benchmarks/python/k_medoids_numpy.py
     python benchmarks/python/k_medoids_numpy.py --history
"""

import sys
import time

import numpy as np

N = 600
DIMS = 2
K = 6
MAX_ITER = 50
SPREAD = 3.5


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


def assign_from_dist(dist, medoids):
    d_med = dist[:, medoids]
    labels = np.argmin(d_med, axis=1)
    n = dist.shape[0]
    row_idx = np.arange(n)
    d1 = d_med[row_idx, labels]
    if len(medoids) > 1:
        masked = d_med.copy()
        masked[row_idx, labels] = np.inf
        d2 = masked.min(axis=1)
    else:
        d2 = np.full(n, np.inf)
    inertia = float(d1.sum())
    return labels, d1, d2, inertia


def fit_kmedoids(data, k, max_iter):
    n = data.shape[0]
    diff = data[:, None, :] - data[None, :, :]
    dist = np.sqrt((diff * diff).sum(axis=2))

    # PAM BUILD initialization
    row_sums = dist.sum(axis=1)
    first = int(np.argmin(row_sums))
    chosen = np.zeros(n, dtype=bool)
    chosen[first] = True
    medoids = [first]
    nearest = dist[first].copy()

    for _ in range(1, k):
        gains = np.maximum(0.0, nearest[None, :] - dist).sum(axis=1)
        gains[chosen] = -np.inf
        best_h = int(np.argmax(gains))
        chosen[best_h] = True
        medoids.append(best_h)
        nearest = np.minimum(nearest, dist[best_h])

    # PAM SWAP optimization
    is_medoid = np.zeros(n, dtype=bool)
    is_medoid[medoids] = True
    labels, d1, d2, inertia = assign_from_dist(dist, medoids)
    history = []
    iterations = 0

    for it in range(1, max_iter + 1):
        candidates = np.flatnonzero(~is_medoid)
        d_cand = dist[:, candidates]  # (n, n - k)
        gain_nonmember = np.minimum(0.0, d_cand - d1[:, None])
        best_delta = 0.0
        best_m = k
        best_h = n
        for m in range(k):
            in_m = labels == m
            deltas = gain_nonmember.sum(axis=0)
            # Replace rows in cluster m with max(dh, d2) - d1 contribution
            if k == 1:
                repl = d_cand[in_m] - d1[in_m, None]
            else:
                repl = np.minimum(d_cand[in_m], d2[in_m, None]) - d1[in_m, None]
            deltas = deltas - gain_nonmember[in_m].sum(axis=0) + repl.sum(axis=0)
            idx_local = int(np.argmin(deltas))
            val = float(deltas[idx_local])
            if val < best_delta:
                best_delta = val
                best_m = m
                best_h = int(candidates[idx_local])
        if best_delta < -1e-12 and best_m < k and best_h < n:
            is_medoid[medoids[best_m]] = False
            medoids[best_m] = best_h
            is_medoid[best_h] = True
            labels, d1, d2, inertia = assign_from_dist(dist, medoids)
            history.append(inertia)
            iterations = it
        else:
            history.append(inertia)
            iterations = it
            break

    coords = data[medoids].reshape(-1)
    return iterations, inertia, medoids, coords, history


def main():
    data = make_data()
    if len(sys.argv) > 1 and sys.argv[1] == "--history":
        _, _, _, _, history = fit_kmedoids(data, K, MAX_ITER)
        for t, val in enumerate(history, 1):
            print(f"{t},{val!r}")
    else:
        t0 = time.perf_counter_ns()
        iterations, inertia, medoids, coords, _ = fit_kmedoids(data, K, MAX_ITER)
        t1 = time.perf_counter_ns()
        m_fields = " ".join(f"m{i}={medoids[i]}" for i in range(K))
        c_fields = " ".join(f"c{i}={float(coords[i])!r}" for i in range(K * DIMS))
        print(
            f"lang=numpy n={N} dims={DIMS} k={K} iterations={iterations} "
            f"inertia={inertia!r} {m_fields} {c_fields} fit_ns={t1 - t0}"
        )


if __name__ == "__main__":
    main()
