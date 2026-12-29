"""Plots for the PCA benchmark report.

The scree and projection charts are computed from the same 4D dataset and power-iteration
PCA as the benchmark. The timing chart reads results/tmp/compare_pca.json (written by
scripts/compare.py).

Outputs (docs/results/figures/blood/):
  pca_scree.png       individual and cumulative explained variance for 1..4 components
  pca_projection.png  projection of the data onto the first two principal components
  pca_timing.png      median fit time per implementation

Usage:
    python scripts/compare.py pca --runs 20 --warmups 2
    python scripts/plot_pca.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_style import (
    BG, CREAM, RED, TEXT, plot_timing_chart, save_figure, style_axes, style_legend,
    title_left,
)

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs/results/figures/blood"
N = 100000
DIMS = 4
MAX_ITER = 500
TOL = 1e-12


def hash32(ii):
    h0 = (ii * np.int64(2654435761) + np.int64(1013904223)) % np.int64(4294967296)
    h1 = h0 ^ (h0 // np.int64(65536))
    h2 = (h1 * np.int64(1597334677) + np.int64(3812015801)) % np.int64(4294967296)
    return h2 ^ (h2 // np.int64(8192))


def make_data():
    ii = np.arange(N, dtype=np.int64)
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
    return v / np.sqrt(np.float64(v @ v))


def fit_pca(x, components):
    n = x.shape[0]
    mean = x.mean(axis=0)
    xc = x - mean
    cov = (xc.T @ xc) / n
    total = float(np.trace(cov))
    residual = cov.copy()
    eigenvalues, eigenvectors, ratios = [], [], []
    iterations = 0
    for comp in range(components):
        if float(np.max(np.abs(residual))) <= total * TOL:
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
            norm = float(np.sqrt(w @ w))
            nv = w / norm
            diff = float(np.sqrt((nv - v) @ (nv - v)))
            v = nv
            if diff <= TOL:
                converged = True
                break
        assert converged
        idx = 0
        best = abs(float(v[0]))
        for j in range(1, DIMS):
            a = abs(float(v[j]))
            if a > best:
                best = a
                idx = j
        if v[idx] < 0.0:
            v = -v
        lam = float(v @ cov @ v)
        eigenvalues.append(lam)
        eigenvalues_ratio = lam / total
        ratios.append(eigenvalues_ratio)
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


def plot_scree(full):
    ratios = full["ratios"]
    cumulative = np.cumsum(ratios)
    comps = np.arange(1, len(ratios) + 1)
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    ax.bar(comps, ratios, width=0.52, color=RED, alpha=0.78, edgecolor="none",
           label="individual variance ratio", zorder=2)
    ax.plot(comps, cumulative, color=CREAM, linewidth=2.2, marker="o", markersize=6,
            markerfacecolor=CREAM, markeredgecolor=BG, markeredgewidth=0.8,
            label="cumulative variance ratio", zorder=3)
    for k, (ind, cum) in enumerate(zip(ratios, cumulative), start=1):
        ax.annotate(f"{ind * 100:.1f}%", (k, ind), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=8.5, color=TEXT)
        if k >= 2:
            ax.annotate(f"{cum * 100:.1f}%", (k, cum), textcoords="offset points",
                        xytext=(0, 9), ha="center", fontsize=8.5, color=CREAM)
    ax.set_xticks(comps)
    ax.set_xlabel("number of principal components")
    ax.set_ylabel("explained variance ratio")
    ax.set_ylim(0.0, 1.08)
    title_left(ax, "PCA scree · 4D benchmark data (100,000 points)", fontsize=11.5)
    style_legend(ax, loc="center right", fontsize=8.2)
    style_axes(ax)
    save_figure(fig, FIG_DIR / "pca_scree.png")


def plot_projection(x, model):
    xc = x - model["mean"]
    v = np.array(model["eigenvectors"])
    scores = xc @ v.T
    sub = scores[::8]
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    ax.scatter(sub[:, 0], sub[:, 1], s=5, alpha=0.26, color=RED, edgecolors="none", zorder=2)
    ax.set_xlabel(f"PC1 ({model['ratios'][0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({model['ratios'][1] * 100:.1f}% variance)")
    title_left(ax, "PCA projection · first two components (100,000 points)", fontsize=11.5)
    style_axes(ax)
    save_figure(fig, FIG_DIR / "pca_projection.png")


def plot_timing():
    plot_timing_chart(
        ROOT / "results/tmp/compare_pca.json",
        FIG_DIR / "pca_timing.png",
        "median fit time (ms, log scale)",
        "PCA benchmark · median of {runs} runs (fit only, 100,000 x 4 points)",
    )


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    x = make_data()
    full = fit_pca(x, DIMS)
    model = fit_pca(x, 2)
    print(
        f"check: iterations={model['iterations']} total={model['total']!r} "
        f"eigs={model['eigenvalues']!r} ratios={model['ratios']!r} "
        f"cumulative4={float(np.sum(full['ratios']))!r}"
    )
    assert model["iterations"] == 58
    assert abs(model["total"] - 4.759232082034715) < 1e-10
    assert abs(model["eigenvalues"][0] - 3.0057431409468673) < 1e-10
    assert abs(model["eigenvalues"][1] - 1.335850358640677) < 1e-10
    assert abs(model["ratios"][0] - 0.631560531013613) < 1e-10
    assert abs(model["ratios"][1] - 0.28068611398113635) < 1e-10
    assert abs(sum(full["ratios"]) - 1.0) < 1e-12
    plot_scree(full)
    plot_projection(x, model)
    plot_timing()
    for name in ("pca_scree.png", "pca_projection.png", "pca_timing.png"):
        path = FIG_DIR / name
        if path.exists():
            print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
