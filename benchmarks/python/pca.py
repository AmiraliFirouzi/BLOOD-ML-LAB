"""Pure-Python baseline for the PCA benchmark.

Same 4D dataset, population covariance with Kahan sums, deterministic power iteration
with orthogonalization and Hotelling deflation, canonical eigenvector signs, and
convergence tolerance as benchmarks/blood/pca/main.blood. Only the fit is timed.
Run: python benchmarks/python/pca.py
     python benchmarks/python/pca.py --sweep
"""

import math
import sys
import time

N = 100000
DIMS = 4
COMPONENTS = 2
MAX_ITER = 500
TOL = 1e-12


def hash32(i):
    h0 = (i * 2654435761 + 1013904223) % 4294967296
    h1 = h0 ^ (h0 >> 16)
    h2 = (h1 * 1597334677 + 3812015801) % 4294967296
    return h2 ^ (h2 >> 13)


def make_data(n=N):
    data = []
    for i in range(n):
        z0 = 2.0 * (hash32(i + 17) / 4294967296.0) - 1.0
        z1 = 2.0 * (hash32(i + 100020) / 4294967296.0) - 1.0
        z2 = 2.0 * (hash32(i + 200023) / 4294967296.0) - 1.0
        z3 = 2.0 * (hash32(i + 300026) / 4294967296.0) - 1.0
        w0 = 3.0 * z0
        w1 = 2.0 * z1
        w2 = z2
        w3 = 0.5 * z3
        data.extend([
            0.5 * (w0 + w1 + w2 + w3),
            0.5 * (w0 - w1 + w2 - w3),
            0.5 * (w0 + w1 - w2 - w3),
            0.5 * (w0 - w1 - w2 + w3),
        ])
    return data


def kahan_add(total, comp, x):
    y = x - comp
    t = total + y
    return t, (t - total) - y


def initial_vector(component):
    seed = component + 1
    v = []
    ss = 0.0
    for j in range(DIMS):
        h = hash32(seed * 1000003 + j * 7919 + 12345)
        x = h / 4294967296.0 - 0.5
        v.append(x)
        ss += x * x
    norm = math.sqrt(ss)
    return [x / norm for x in v]


def fit_pca(data, components):
    n = len(data) // DIMS
    constant = []
    for j in range(DIMS):
        first = data[j]
        constant.append(all(data[i * DIMS + j] == first for i in range(1, n)))
    mean = [0.0] * DIMS
    mean_c = [0.0] * DIMS
    for i in range(n):
        base = i * DIMS
        for j in range(DIMS):
            mean[j], mean_c[j] = kahan_add(mean[j], mean_c[j], data[base + j])
    mean = [data[j] if constant[j] else x / n for j, x in enumerate(mean)]

    cov_sum = [0.0] * (DIMS * DIMS)
    cov_comp = [0.0] * (DIMS * DIMS)
    for i in range(n):
        base = i * DIMS
        for a in range(DIMS):
            da = data[base + a] - mean[a]
            for b in range(a, DIMS):
                idx = a * DIMS + b
                prod = da * (data[base + b] - mean[b])
                cov_sum[idx], cov_comp[idx] = kahan_add(cov_sum[idx], cov_comp[idx], prod)
    cov = [0.0] * (DIMS * DIMS)
    for a in range(DIMS):
        for b in range(a, DIMS):
            value = cov_sum[a * DIMS + b] / n
            cov[a * DIMS + b] = value
            cov[b * DIMS + a] = value
    total = sum(cov[j * DIMS + j] for j in range(DIMS))
    if not (total > 0.0):
        raise RuntimeError("degenerate covariance")

    residual = cov[:]
    eigenvalues = []
    eigenvectors = []
    ratios = []
    iterations = 0
    for comp in range(components):
        if math.sqrt(sum(value * value for value in residual)) <= total * TOL:
            raise RuntimeError("degenerate residual covariance")
        v = initial_vector(comp)
        converged = False
        for _ in range(MAX_ITER):
            iterations += 1
            w = []
            for i in range(DIMS):
                acc = 0.0
                for j in range(DIMS):
                    acc += residual[i * DIMS + j] * v[j]
                w.append(acc)
            for _pass in range(2):
                for prev in range(comp):
                    q = eigenvectors[prev]
                    dot = sum(w[i] * q[i] for i in range(DIMS))
                    for i in range(DIMS):
                        w[i] -= dot * q[i]
            norm = math.sqrt(sum(x * x for x in w))
            nv = [x / norm for x in w]
            diff = math.sqrt(sum((nv[i] - v[i]) ** 2 for i in range(DIMS)))
            v = nv
            if diff <= TOL:
                converged = True
                break
        if not converged:
            raise RuntimeError("power iteration did not converge")
        sign_idx = 0
        best_abs = abs(v[0])
        for j in range(1, DIMS):
            a = abs(v[j])
            if a > best_abs:
                best_abs = a
                sign_idx = j
        if v[sign_idx] < 0.0:
            v = [-x for x in v]
        lam = 0.0
        for i in range(DIMS):
            row = 0.0
            for j in range(DIMS):
                row += cov[i * DIMS + j] * v[j]
            lam += v[i] * row
        if lam < 0.0 or lam <= total * TOL:
            raise RuntimeError("degenerate eigenvalue")
        eigenvalues.append(lam)
        ratios.append(lam / total)
        eigenvectors.append(v)
        for i in range(DIMS):
            for j in range(DIMS):
                residual[i * DIMS + j] -= lam * v[i] * v[j]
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
    data = make_data(n)
    if len(sys.argv) > 1 and sys.argv[1] == "--sweep":
        for k in range(1, DIMS + 1):
            m = fit_pca(data, k)
            cumulative = sum(m["ratios"])
            print(f"{k},{cumulative!r}")
        return
    t0 = time.perf_counter_ns()
    m = fit_pca(data, COMPONENTS)
    t1 = time.perf_counter_ns()
    mean = m["mean"]
    cov = m["cov"]
    ev = m["eigenvectors"]
    print(
        f"lang=python n={n} dims={DIMS} components={COMPONENTS} max_iter={MAX_ITER} "
        f"tol={TOL!r} iterations={m['iterations']} total_variance={m['total']!r} "
        f"mean_0={mean[0]!r} mean_1={mean[1]!r} mean_2={mean[2]!r} mean_3={mean[3]!r} "
        f"cov_00={cov[0]!r} cov_01={cov[1]!r} cov_02={cov[2]!r} cov_03={cov[3]!r} "
        f"cov_11={cov[5]!r} cov_12={cov[6]!r} cov_13={cov[7]!r} "
        f"cov_22={cov[10]!r} cov_23={cov[11]!r} cov_33={cov[15]!r} "
        f"eigenvalue_0={m['eigenvalues'][0]!r} eigenvalue_1={m['eigenvalues'][1]!r} "
        f"explained_ratio_0={m['ratios'][0]!r} explained_ratio_1={m['ratios'][1]!r} "
        f"eigenvector_0_0={ev[0][0]!r} eigenvector_0_1={ev[0][1]!r} "
        f"eigenvector_0_2={ev[0][2]!r} eigenvector_0_3={ev[0][3]!r} "
        f"eigenvector_1_0={ev[1][0]!r} eigenvector_1_1={ev[1][1]!r} "
        f"eigenvector_1_2={ev[1][2]!r} eigenvector_1_3={ev[1][3]!r} "
        f"fit_ns={t1 - t0}"
    )


if __name__ == "__main__":
    main()
