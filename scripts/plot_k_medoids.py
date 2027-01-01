"""Plots for the k-medoids benchmark report.

The cluster and inertia charts are computed from the same dataset, BUILD
initialization, and PAM SWAP iterations as the benchmark. The timing chart reads
results/tmp/compare_k_medoids.json (written by scripts/compare.py).

Outputs (docs/results/figures/blood/):
  k_medoids_clusters.png  six clusters with their learned medoids
  k_medoids_inertia.png   inertia after each PAM iteration
  k_medoids_timing.png    median fit time per implementation

Usage:
    python scripts/compare.py k_medoids --runs 20 --warmups 2
    python scripts/plot_k_medoids.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_style import (
    BG, CLUSTER_COLORS, CREAM, RED, plot_timing_chart, save_figure, style_axes,
    style_legend, title_left,
)

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs/results/figures/blood"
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
    return np.column_stack((cx + SPREAD * (2.0 * u1 - 1.0), cy + SPREAD * (2.0 * u2 - 1.0)))


def assign_from_dist(dist, medoids):
    d_med = dist[:, medoids]
    labels = np.argmin(d_med, axis=1)
    n = dist.shape[0]
    row_idx = np.arange(n)
    d1 = d_med[row_idx, labels]
    masked = d_med.copy()
    masked[row_idx, labels] = np.inf
    d2 = masked.min(axis=1)
    inertia = float(d1.sum())
    return labels, d1, d2, inertia


def fit_reference(data):
    n = data.shape[0]
    diff = data[:, None, :] - data[None, :, :]
    dist = np.sqrt((diff * diff).sum(axis=2))

    row_sums = dist.sum(axis=1)
    first = int(np.argmin(row_sums))
    chosen = np.zeros(n, dtype=bool)
    chosen[first] = True
    medoids = [first]
    nearest = dist[first].copy()

    for _ in range(1, K):
        gains = np.maximum(0.0, nearest[None, :] - dist).sum(axis=1)
        gains[chosen] = -np.inf
        best_h = int(np.argmax(gains))
        chosen[best_h] = True
        medoids.append(best_h)
        nearest = np.minimum(nearest, dist[best_h])

    is_medoid = np.zeros(n, dtype=bool)
    is_medoid[medoids] = True
    labels, d1, d2, inertia = assign_from_dist(dist, medoids)
    history = []

    for _ in range(1, MAX_ITER + 1):
        candidates = np.flatnonzero(~is_medoid)
        d_cand = dist[:, candidates]
        gain_nonmember = np.minimum(0.0, d_cand - d1[:, None])
        best_delta = 0.0
        best_m = K
        best_h = n
        for m in range(K):
            in_m = labels == m
            deltas = gain_nonmember.sum(axis=0)
            repl = np.minimum(d_cand[in_m], d2[in_m, None]) - d1[in_m, None]
            deltas = deltas - gain_nonmember[in_m].sum(axis=0) + repl.sum(axis=0)
            idx_local = int(np.argmin(deltas))
            val = float(deltas[idx_local])
            if val < best_delta:
                best_delta = val
                best_m = m
                best_h = int(candidates[idx_local])
        if best_delta < -1e-12 and best_m < K and best_h < n:
            is_medoid[medoids[best_m]] = False
            medoids[best_m] = best_h
            is_medoid[best_h] = True
            labels, d1, d2, inertia = assign_from_dist(dist, medoids)
            history.append(inertia)
        else:
            history.append(inertia)
            break

    return data[medoids], labels, history


def plot_clusters(data, medoids, labels, inertia):
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    for c in range(K):
        pts = data[labels == c]
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            s=18,
            alpha=0.72,
            color=CLUSTER_COLORS[c],
            edgecolors="none",
            label=f"cluster {c}",
            zorder=2,
        )
    ax.scatter(
        medoids[:, 0],
        medoids[:, 1],
        s=170,
        marker="X",
        color="#ffffff",
        edgecolors=BG,
        linewidths=1.4,
        zorder=5,
        label="learned medoid",
    )
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    title_left(ax, f"k-medoids clusters · 600 points, k = 6 (inertia = {inertia:,.2f})")
    style_legend(ax, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, borderpad=0.2)
    style_axes(ax)
    save_figure(fig, FIG_DIR / "k_medoids_clusters.png", bbox_inches="tight")


def plot_inertia(history):
    iterations = np.arange(1, len(history) + 1)
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.plot(
        iterations,
        history,
        color=RED,
        linewidth=2.2,
        marker="o",
        markersize=5.0,
        markerfacecolor=CREAM,
        markeredgecolor=BG,
        markeredgewidth=0.6,
        label="inertia after each PAM swap",
        zorder=3,
    )
    ax.fill_between(iterations, history, min(history) - 30, color=RED, alpha=0.10, linewidth=0, zorder=1)
    ax.plot(
        iterations[-1],
        history[-1],
        marker="o",
        markersize=8,
        color=CREAM,
        markeredgecolor=BG,
        markeredgewidth=1.2,
        label=f"final inertia = {history[-1]:,.2f}",
        zorder=4,
    )
    ax.set_xlabel("iteration")
    ax.set_ylabel("inertia (sum of Euclidean distances)")
    title_left(ax, "PAM SWAP iterations · inertia per iteration (600 points, k = 6)")
    style_legend(ax, loc="upper right")
    style_axes(ax)
    save_figure(fig, FIG_DIR / "k_medoids_inertia.png")


def plot_timing():
    plot_timing_chart(
        ROOT / "results/tmp/compare_k_medoids.json",
        FIG_DIR / "k_medoids_timing.png",
        "median fit time (ms, log scale)",
        "k-medoids benchmark · median of {runs} runs (fit only)",
    )


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = make_data()
    medoids, labels, history = fit_reference(data)
    inertia = history[-1]
    counts = np.bincount(labels, minlength=K).tolist()
    print(f"check: iterations={len(history)} inertia={inertia!r} counts={counts}")
    assert len(history) == 10
    assert abs(inertia - 1607.2004786742273) < 1e-6
    assert abs(history[0] - 1854.1264841709406) < 1e-6
    plot_clusters(data, medoids, labels, inertia)
    plot_inertia(history)
    plot_timing()
    for name in ("k_medoids_clusters.png", "k_medoids_inertia.png", "k_medoids_timing.png"):
        path = FIG_DIR / name
        if path.exists():
            print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
