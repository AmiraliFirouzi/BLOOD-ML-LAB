"""Pure Python baseline for the k-medoids benchmark.

Same dataset, Euclidean pairwise distances, PAM BUILD initialization, SWAP loop,
and tie rules as benchmarks/blood/k_medoids/main.blood. Only the fit is timed.
Run: python benchmarks/python/k_medoids.py
     python benchmarks/python/k_medoids.py --history
"""

import math
import sys
import time

N = 600
DIMS = 2
K = 6
MAX_ITER = 50
SPREAD = 3.5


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
        data.append((cx + SPREAD * (2.0 * u1 - 1.0), cy + SPREAD * (2.0 * u2 - 1.0)))
    return data


def assign_from_dist(dist, n, medoids, k):
    labels = [0] * n
    d1 = [0.0] * n
    d2 = [0.0] * n
    inertia = 0.0
    inf = float("inf")
    m0 = medoids[0]
    for i in range(n):
        row = dist[i]
        best = 0
        best_d = row[m0]
        second_d = inf
        for c in range(1, k):
            d = row[medoids[c]]
            if d < best_d:
                second_d = best_d
                best_d = d
                best = c
            elif d < second_d:
                second_d = d
        labels[i] = best
        d1[i] = best_d
        d2[i] = second_d
        inertia += best_d
    return labels, d1, d2, inertia


def fit_kmedoids(data, k, max_iter):
    n = len(data)
    sqrt = math.sqrt
    dist = [[0.0] * n for _ in range(n)]
    for i in range(n):
        xi, yi = data[i]
        row_i = dist[i]
        for j in range(i + 1, n):
            xj, yj = data[j]
            dx = xi - xj
            dy = yi - yj
            d = sqrt(dx * dx + dy * dy)
            row_i[j] = d
            dist[j][i] = d

    # PAM BUILD initialization
    chosen = [False] * n
    first = 0
    first_sum = 0.0
    for i in range(n):
        s = 0.0
        for v in dist[i]:
            s += v
        if i == 0 or s < first_sum:
            first = i
            first_sum = s
    chosen[first] = True
    medoids = [first]
    nearest = list(dist[first])

    for _ in range(1, k):
        best_h = n
        best_gain = 0.0
        for h in range(n):
            if not chosen[h]:
                gain = 0.0
                row_h = dist[h]
                for j in range(n):
                    diff = nearest[j] - row_h[j]
                    if diff > 0.0:
                        gain += diff
                if best_h == n or gain > best_gain:
                    best_h = h
                    best_gain = gain
        chosen[best_h] = True
        medoids.append(best_h)
        row_b = dist[best_h]
        for j in range(n):
            if row_b[j] < nearest[j]:
                nearest[j] = row_b[j]

    # PAM SWAP optimization
    is_medoid = [False] * n
    for m in medoids:
        is_medoid[m] = True
    labels, d1, d2, inertia = assign_from_dist(dist, n, medoids, k)
    history = []
    iterations = 0

    for it in range(1, max_iter + 1):
        best_delta = 0.0
        best_m = k
        best_h = n
        for m in range(k):
            for h in range(n):
                if not is_medoid[h]:
                    delta = 0.0
                    col_h = dist[h]
                    for i in range(n):
                        dh = col_h[i]
                        if labels[i] == m:
                            new_d = dh if k == 1 else (dh if dh < d2[i] else d2[i])
                            delta += new_d - d1[i]
                        elif dh < d1[i]:
                            delta += dh - d1[i]
                    if delta < best_delta:
                        best_delta = delta
                        best_m = m
                        best_h = h
        if best_delta < -1e-12 and best_m < k and best_h < n:
            is_medoid[medoids[best_m]] = False
            medoids[best_m] = best_h
            is_medoid[best_h] = True
            labels, d1, d2, inertia = assign_from_dist(dist, n, medoids, k)
            history.append(inertia)
            iterations = it
        else:
            history.append(inertia)
            iterations = it
            break

    coords = []
    for idx in medoids:
        coords.extend(data[idx])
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
        c_fields = " ".join(f"c{i}={coords[i]!r}" for i in range(K * DIMS))
        print(
            f"lang=python n={N} dims={DIMS} k={K} iterations={iterations} "
            f"inertia={inertia!r} {m_fields} {c_fields} fit_ns={t1 - t0}"
        )


if __name__ == "__main__":
    main()
