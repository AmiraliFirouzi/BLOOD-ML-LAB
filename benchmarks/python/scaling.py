"""NumPy scaling study: k-NN, k-means, and PCA across input sizes.

Same generated datasets and scenarios as benchmarks/blood/scaling/main.blood and
benchmarks/c/scaling.c. k-NN uses per-query argpartition with exact tie fallback;
k-means uses the vectorized peak NumPy baseline; PCA uses covariance plus power
iteration. Only the fit region is timed with perf_counter_ns.
Run: python benchmarks/python/scaling.py
"""

import math
import sys
import time

import numpy as np

KNN_QUERY_START = 9_000_000
KNN_N_QUERY = 200
KNN_K = 5
KMEANS_DIMS = 2
KMEANS_K = 6
KMEANS_MAX_ITER = 50
KMEANS_SEED = 7
PCA_COMPONENTS = 2
PCA_MAX_ITER = 500
PCA_TOL = 1e-10
PCA_D_SIZE_N = 10000

MASK = (1 << 64) - 1
GAMMA = 11400714819323198485
MIX1 = 13787848793156543929
MIX2 = 10723151780598845931
UNIT_SCALE = 0.00000000000000011102230246251565


def hash32_array(ii):
    h0 = (ii * np.int64(2654435761) + np.int64(1013904223)) % np.int64(4294967296)
    h1 = h0 ^ (h0 // np.int64(65536))
    h2 = (h1 * np.int64(1597334677) + np.int64(3812015801)) % np.int64(4294967296)
    return h2 ^ (h2 // np.int64(8192))


def hash32_scalar(i):
    h0 = (i * 2654435761 + 1013904223) % 4294967296
    h1 = h0 ^ (h0 // 65536)
    h2 = (h1 * 1597334677 + 3812015801) % 4294967296
    return h2 ^ (h2 // 8192)


class SplitMix64:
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


def make_knn_points(start, n):
    ii = np.arange(start, start + n, dtype=np.int64)
    label = ii % 2 == 0
    c = np.where(label, 0.75, -0.75)
    u1 = hash32_array(ii).astype(np.float64) / 4294967296.0
    u2 = hash32_array(ii + np.int64(100003)).astype(np.float64) / 4294967296.0
    x1 = c + 1.4 * (2.0 * u1 - 1.0)
    x2 = c + 1.4 * (2.0 * u2 - 1.0)
    return x1, x2, label


def predict_knn(tx1, tx2, ty, qx1, qx2, k):
    preds = np.empty(len(qx1), dtype=bool)
    train_index = np.arange(len(tx1))
    for i in range(len(qx1)):
        d = (tx1 - qx1[i]) ** 2 + (tx2 - qx2[i]) ** 2
        part = np.argpartition(d, k - 1)[:k]
        order = np.lexsort((part, d[part]))
        selected = part[order]
        boundary = d[selected[-1]]
        if np.count_nonzero(d <= boundary) > k:
            selected = np.lexsort((train_index, d))[:k]
        votes = ty[selected]
        votes_true = int(votes.sum())
        votes_false = k - votes_true
        if votes_true > votes_false:
            preds[i] = True
        elif votes_false > votes_true:
            preds[i] = False
        else:
            preds[i] = bool(votes[0])
    return preds


def run_knn():
    qx1, qx2, qy = make_knn_points(KNN_QUERY_START, KNN_N_QUERY)
    for n in (1000, 4000, 16000, 64000, 256000, 512000):
        tx1, tx2, ty = make_knn_points(0, n)
        t0 = time.perf_counter_ns()
        preds = predict_knn(tx1, tx2, ty, qx1, qx2, KNN_K)
        t1 = time.perf_counter_ns()
        accuracy = float(np.mean(preds == qy))
        predicted_true = int(preds.sum())
        print(
            f"lang=numpy algo=knn n_train={n} n_query={KNN_N_QUERY} k={KNN_K} "
            f"accuracy={accuracy!r} predicted_true={predicted_true} fit_ns={t1 - t0}"
        )


def make_kmeans_data(n):
    ii = np.arange(n, dtype=np.int64)
    c = ii % KMEANS_K
    cx = (c % 3).astype(np.float64) * 8.0
    cy = (c // 3).astype(np.float64) * 8.0
    u1 = hash32_array(ii).astype(np.float64) / 4294967296.0
    u2 = hash32_array(ii + np.int64(100003)).astype(np.float64) / 4294967296.0
    x = cx + 4.0 * (2.0 * u1 - 1.0)
    y = cy + 4.0 * (2.0 * u2 - 1.0)
    return np.column_stack((x, y))


def squared_distances(data, centroids, data_sq):
    centroid_sq = (centroids * centroids).sum(axis=1)
    d2 = data_sq[:, None] + centroid_sq[None, :] - 2.0 * (data @ centroids.T)
    return np.maximum(d2, 0.0)


def fit_kmeans(data, k, max_iter, seed):
    n, dims = data.shape
    data_sq = (data * data).sum(axis=1)
    rng = SplitMix64(seed)
    chosen = np.zeros(n, dtype=bool)
    first = rng.below(n)
    chosen[first] = True
    centroids = data[first].reshape(1, dims).copy()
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
    labels = np.zeros(n, dtype=np.int64)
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
        same = has_prev and np.array_equal(new_labels, labels)
        labels = new_labels
        centroids = new_centroids
        iterations = it
        final_inertia = inertia
        if same and has_prev:
            break
        has_prev = True
    return iterations, final_inertia


def run_kmeans():
    for n in (12000, 48000, 192000, 768000, 3072000):
        data = make_kmeans_data(n)
        t0 = time.perf_counter_ns()
        iterations, inertia = fit_kmeans(data, KMEANS_K, KMEANS_MAX_ITER, KMEANS_SEED)
        t1 = time.perf_counter_ns()
        print(
            f"lang=numpy algo=kmeans n={n} dims={KMEANS_DIMS} k={KMEANS_K} "
            f"iterations={iterations} inertia={inertia!r} fit_ns={t1 - t0}"
        )


def make_pca_data(n, dims):
    ii = np.arange(n, dtype=np.int64)
    inv_sqrt = 1.0 / math.sqrt(dims)
    z0 = 2.0 * (hash32_array(ii + np.int64(17)).astype(np.float64) / 4294967296.0) - 1.0
    z1 = 2.0 * (hash32_array(ii + np.int64(100020)).astype(np.float64) / 4294967296.0) - 1.0
    data = np.empty((n, dims), dtype=np.float64)
    for j in range(dims):
        e = 2.0 * (
            hash32_array(ii + np.int64((j + 1) * 100003 + 37)).astype(np.float64)
            / 4294967296.0
        ) - 1.0
        v = inv_sqrt if j % 2 == 0 else -inv_sqrt
        data[:, j] = 3.0 * inv_sqrt * z0 + 2.0 * v * z1 + 0.5 * e
    return data


def initial_vector(component, dims):
    seed = component + 1
    v = np.empty(dims, dtype=np.float64)
    for j in range(dims):
        h = hash32_scalar(seed * 1000003 + j * 7919 + 12345)
        v[j] = h / 4294967296.0 - 0.5
    norm = math.sqrt(float(v @ v))
    return v / norm


def fit_pca(x, components, max_iter, tol):
    n, dims = x.shape
    mean = x.mean(axis=0)
    constant = np.all(x == x[0], axis=0)
    if np.any(constant):
        mean = np.where(constant, x[0], mean)
    xc = x - mean
    cov = (xc.T @ xc) / n
    total = float(np.trace(cov))
    if not (total > 0.0):
        raise RuntimeError("degenerate PCA covariance")
    residual = cov.copy()
    eigenvectors = []
    ratios = []
    iterations = 0
    for comp in range(components):
        if math.sqrt(float(np.sum(residual * residual))) <= total * tol:
            raise RuntimeError("degenerate PCA residual")
        v = initial_vector(comp, dims)
        converged = False
        for _ in range(max_iter):
            iterations += 1
            w = residual @ v
            for _pass in range(2):
                for prev in range(comp):
                    q = eigenvectors[prev]
                    w = w - float(w @ q) * q
            norm = math.sqrt(float(w @ w))
            nxt = w / norm
            diff = nxt - v
            v = nxt
            if math.sqrt(float(diff @ diff)) <= tol:
                converged = True
                break
        if not converged:
            raise RuntimeError("PCA did not converge")
        sign_idx = int(np.argmax(np.abs(v)))
        if v[sign_idx] < 0.0:
            v = -v
        row = cov @ v
        lam = float(v @ row)
        if lam < 0.0 or lam <= total * tol:
            raise RuntimeError("degenerate PCA eigenvalue")
        ratios.append(lam / total)
        eigenvectors.append(v.copy())
        residual = residual - lam * np.outer(v, v)
    return iterations, total, ratios[0]


def run_pca():
    for dims in (4,):
        for n in (25000, 100000, 400000, 1600000, 6400000):
            data = make_pca_data(n, dims)
            t0 = time.perf_counter_ns()
            iterations, total, ratio0 = fit_pca(data, PCA_COMPONENTS, PCA_MAX_ITER, PCA_TOL)
            t1 = time.perf_counter_ns()
            print(
                f"lang=numpy algo=pca_n n={n} dims={dims} components={PCA_COMPONENTS} "
                f"iterations={iterations} total_variance={total!r} ratio_0={ratio0!r} "
                f"fit_ns={t1 - t0}"
            )
    for dims in (4, 16, 64, 256):
        n = PCA_D_SIZE_N
        data = make_pca_data(n, dims)
        t0 = time.perf_counter_ns()
        iterations, total, ratio0 = fit_pca(data, PCA_COMPONENTS, PCA_MAX_ITER, PCA_TOL)
        t1 = time.perf_counter_ns()
        print(
            f"lang=numpy algo=pca_d n={n} dims={dims} components={PCA_COMPONENTS} "
            f"iterations={iterations} total_variance={total!r} ratio_0={ratio0!r} "
            f"fit_ns={t1 - t0}"
        )


def main():
    run_knn()
    run_kmeans()
    run_pca()


if __name__ == "__main__":
    main()
