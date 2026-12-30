"""Cross-language PCA edge checks: constant columns, rank deficiency, weak components.

Run after building benchmark binaries:
    python scripts/test_pca_edges.py

Exercises the Python/NumPy/scaling PCA baselines in-process and the C/Rust
`--edge-check` modes. Blood's 64-dimensional weak-component regression test lives in
`ml/pca_tests.blood` (PC-C6) and runs with the Blood test suite.
"""

import importlib.util
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EXE = ".exe" if os.name == "nt" else ""


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def weak_rows(dims, lam2):
    b = math.sqrt(lam2)
    rows = []
    for row in range(4):
        su = 1.0 if row in (0, 1) else -1.0
        sv = 1.0 if row in (0, 2) else -1.0
        line = []
        for j in range(dims):
            if dims == 4:
                u = 0.5
                v = 0.5 if j % 2 == 0 else -0.5
            else:
                u = 0.125 if j % 2 == 0 else -0.125
                v = 0.125 if (j // 2) % 2 == 0 else -0.125
            line.append(su * u + sv * b * v)
        rows.append(line)
    return rows


def expect_runtime_error(fn, label):
    try:
        fn()
    except RuntimeError:
        return
    raise AssertionError(f"{label}: expected RuntimeError")


def check_python_baselines():
    pca = load_module("baseline_pca", ROOT / "benchmarks/python/pca.py")
    pca_np = load_module("baseline_pca_numpy", ROOT / "benchmarks/python/pca_numpy.py")
    scaling = load_module("baseline_scaling", ROOT / "benchmarks/python/scaling.py")

    constant = [0.1] * 16
    expect_runtime_error(lambda: pca.fit_pca(constant, 1), "pca.py constant")
    expect_runtime_error(
        lambda: pca_np.fit_pca(np.full((4, 4), 0.1), 1), "pca_numpy.py constant"
    )

    collinear = [1.0, 1.0, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0,
                 -1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    expect_runtime_error(lambda: pca.fit_pca(collinear, 2), "pca.py rank")
    expect_runtime_error(
        lambda: pca_np.fit_pca(np.array(collinear).reshape(4, 4), 2),
        "pca_numpy.py rank",
    )

    weak = weak_rows(4, 3.9e-12)
    weak_flat = [value for row in weak for value in row]
    m = pca.fit_pca(weak_flat, 2)
    assert abs(m["eigenvalues"][0] - 1.0) < 1e-9
    assert abs(m["eigenvalues"][1] - 3.9e-12) < 1e-14
    m_np = pca_np.fit_pca(np.array(weak), 2)
    assert abs(m_np["eigenvalues"][0] - 1.0) < 1e-9
    assert abs(m_np["eigenvalues"][1] - 3.9e-12) < 1e-14
    for model, label in ((m, "pca.py"), (m_np, "pca_numpy.py")):
        v0, v1 = model["eigenvectors"][0], model["eigenvectors"][1]
        n0 = sum(x * x for x in v0)
        n1 = sum(x * x for x in v1)
        dot = sum(a * b for a, b in zip(v0, v1))
        assert abs(n0 - 1.0) < 1e-9 and abs(n1 - 1.0) < 1e-9, label
        assert abs(dot) < 1e-7, label

    very_weak = [value for row in weak_rows(4, 0.5e-12) for value in row]
    expect_runtime_error(lambda: pca.fit_pca(very_weak, 2), "pca.py weak cutoff")
    expect_runtime_error(
        lambda: pca_np.fit_pca(np.array(very_weak).reshape(4, 4), 2),
        "pca_numpy.py weak cutoff",
    )

    expect_runtime_error(
        lambda: scaling.fit_pca(np.full((4, 4), 0.1), 1, 500, 1e-12),
        "scaling.py constant",
    )
    weak64 = np.array(weak_rows(64, 3.9e-12), dtype=np.float64)
    m_scale = scaling.fit_pca(weak64, 2, 500, 1e-12)
    iterations, total, ratio0 = m_scale
    assert iterations > 0 and total > 1.0
    assert ratio0 > 0.0
    print("python/NumPy/scaling PCA edge checks: ok")


def check_binary(name, flag, optional=False):
    path = ROOT / f"results/tmp/{name}{EXE}"
    if not path.exists():
        if optional:
            print(f"{path.name}: not built (optional); skipping {flag}")
            return
        raise SystemExit(f"missing {path}; build benchmarks first")
    proc = subprocess.run(
        [str(path), flag], cwd=ROOT, capture_output=True, text=True
    )
    if proc.returncode != 0:
        raise SystemExit(
            f"{path.name} {flag} failed ({proc.returncode}): "
            f"{proc.stdout.strip()} {proc.stderr.strip()}"
        )
    print(f"{path.name} {flag}: ok")


def main():
    check_python_baselines()
    check_binary("pca_c", "--edge-check")
    check_binary("scaling_c", "--edge-check")
    check_binary("pca_rust", "--edge-check", optional=True)


if __name__ == "__main__":
    main()
