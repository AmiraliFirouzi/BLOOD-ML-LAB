"""NumPy baseline for the PCA benchmark.

Same 4D dataset, population covariance, deterministic power iteration with
orthogonalization and Hotelling deflation, canonical eigenvector signs, and convergence
tolerance as benchmarks/blood/pca/main.blood. Data generation, covariance, and
matrix-vector products are vectorized with NumPy. Only the fit is timed.
Run: python benchmarks/python/pca_numpy.py
     python benchmarks/python/pca_numpy.py --sweep
"""

import math
import sys
import time

import numpy as np

N = 100000
DIMS = 4
COMPONENTS = 2
MAX_ITER = 500
TOL = 1e-12


def hash32(ii):
    h0 = (ii * np.int64(2654435761) + np.int64(1013904223)) % np.int64(4294967296)
    h1 = h0 ^ (h0 // np.int64(65536))
    h2 = (h1 * np.int64(1597334677) + np.int64(3812015801)) % np.int64(4294967296)
    return h2 ^ (h2 // np.int64(8192))


def make_data(n=N):
    ii = np.arange(n, dtype=np.int64)
    z0 = 2.0 * (hash32(ii + np.int64(17)).astype(np.float64) / 4294967296.0) - 1.0
    z1 = 2.0 * (hash32(ii + np.int64(100020)).astype(np.float64) / 4294967296.0) - 1.0
    z2 = 2.0 * (hash32(ii + np.int64(200023)).astype(np.float64) / 4294967296.0) - 1.0
    z3 = 2.0 * (hash32(ii + np.int64(300026)).astype(np.float64) / 4294967296.0) - 1.0
    w0 = 3.0 * z0
    w1 = 2.0 * z1
    w2 = z2
    w3 = 0.5 * z3
    return np.column_stack((
        0.5 * (w0 + w1 + w2 + w3),
        0.5 * (w0 - w1 + w2 - w3),
        0.5 * (w0 + w1 - w2 - w3),
        0.5 * (w0 - w1 - w2 + w3),
    ))


def initial_vector(component):
    seed = component + 1
    v = np.empty(DIMS, dtype=np.float64)
    for j in range(DIMS):
        h = int(hash32(np.int64(seed * 1000003 + j * 7919 + 12345)))
        v[j] = h / 4294967296.0 - 0.5
    norm = math.sqrt(float(v @ v))
    return v / norm


def fit_pca(x, components):
    n = x.shape[0]
    mean = x.mean(axis=0)
    constant = np.all(x == x[0], axis=0)
    if np.any(constant):
        mean = np.where(constant, x[0], mean)
    xc = x - mean
    cov = (xc.T @ xc) / n
    total = float(np.trace(cov))
    if not (total > 0.0):
        raise RuntimeError("degenerate covariance")
    residual = cov.copy()
    eigenvalues = []
    eigenvectors = []
    ratios = []
    iterations = 0
    for comp in range(components):
        if math.sqrt(float(np.sum(residual * residual))) <= total * TOL:
            raise RuntimeError("degenerate residual covariance")
        v = initial_vector(comp)
        converged = False
        for _ in range(MAX_ITER):
            iterations += 1
            w = residual @ v
            for _pass in range(2):
                for prev in range(comp):
                    q = eigenvectors[prev]
                    w = w - float(w @ q) * q
            norm = math.sqrt(float(w @ w))
            nv = w / norm
            diff = math.sqrt(float((nv - v) @ (nv - v)))
            v = nv
            if diff <= TOL:
                converged = True
                break
        if not converged:
            raise RuntimeError("power iteration did not converge")
        sign_idx = 0
        best_abs = abs(float(v[0]))
        for j in range(1, DIMS):
            a = abs(float(v[j]))
            if a > best_abs:
                best_abs = a
                sign_idx = j
        if v[sign_idx] < 0.0:
            v = -v
        lam = float(v @ cov @ v)
        if lam < 0.0 or lam <= total * TOL:
            raise RuntimeError("degenerate eigenvalue")
        eigenvalues.append(lam)
        ratios.append(lam / total)
        eigenvectors.append(v)
        residual = residual - lam * np.outer(v, v)
    return {
        "mean": mean,
        "cov": cov,
        "total": total,
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "ratios": ratios,
        "iterations": iterations,
    }


def main():
    large = len(sys.argv) > 1 and sys.argv[1] == "--large"
    n = 5_000_000 if large else N
    x = make_data(n)
    if len(sys.argv) > 1 and sys.argv[1] == "--sweep":
        for k in range(1, DIMS + 1):
            m = fit_pca(x, k)
            print(f"{k},{sum(m['ratios'])!r}")
        return
    t0 = time.perf_counter_ns()
    m = fit_pca(x, COMPONENTS)
    t1 = time.perf_counter_ns()
    mean = m["mean"]
    cov = m["cov"]
    ev = m["eigenvectors"]
    print(
        f"lang=numpy n={n} dims={DIMS} components={COMPONENTS} max_iter={MAX_ITER} "
        f"tol={TOL!r} iterations={m['iterations']} total_variance={m['total']!r} "
        f"mean_0={float(mean[0])!r} mean_1={float(mean[1])!r} "
        f"mean_2={float(mean[2])!r} mean_3={float(mean[3])!r} "
        f"cov_00={float(cov[0,0])!r} cov_01={float(cov[0,1])!r} "
        f"cov_02={float(cov[0,2])!r} cov_03={float(cov[0,3])!r} "
        f"cov_11={float(cov[1,1])!r} cov_12={float(cov[1,2])!r} "
        f"cov_13={float(cov[1,3])!r} cov_22={float(cov[2,2])!r} "
        f"cov_23={float(cov[2,3])!r} cov_33={float(cov[3,3])!r} "
        f"eigenvalue_0={m['eigenvalues'][0]!r} eigenvalue_1={m['eigenvalues'][1]!r} "
        f"explained_ratio_0={m['ratios'][0]!r} explained_ratio_1={m['ratios'][1]!r} "
        f"eigenvector_0_0={float(ev[0][0])!r} eigenvector_0_1={float(ev[0][1])!r} "
        f"eigenvector_0_2={float(ev[0][2])!r} eigenvector_0_3={float(ev[0][3])!r} "
        f"eigenvector_1_0={float(ev[1][0])!r} eigenvector_1_1={float(ev[1][1])!r} "
        f"eigenvector_1_2={float(ev[1][2])!r} eigenvector_1_3={float(ev[1][3])!r} "
        f"fit_ns={t1 - t0}"
    )


if __name__ == "__main__":
    main()
