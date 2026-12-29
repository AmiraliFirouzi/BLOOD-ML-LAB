"""Plots for the k-means benchmark report.

The cluster and inertia charts are computed from the same dataset, seeded k-means++
initialization and Lloyd iterations as the benchmark. The timing chart reads
results/tmp/compare_k_means.json (written by scripts/compare.py).

Outputs (docs/results/figures/blood/):
  k_means_clusters.png  six clusters with their learned centroids
  k_means_inertia.png   inertia after each Lloyd iteration
  k_means_timing.png    median fit time per implementation

Usage:
    python scripts/compare.py k_means --runs 20 --warmups 2
    python scripts/plot_k_means.py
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


def squared_distances(data, centroids):
    diff = data[:, None, :] - centroids[None, :, :]
    return (diff * diff).sum(axis=2)


def kmeans_plus_plus(data):
    n = data.shape[0]
    rng = SplitMix64(SEED)
    chosen = np.zeros(n, dtype=bool)
    first = rng.below(n)
    chosen[first] = True
    centroids = data[first].reshape(1, DIMS).copy()
    placed = 1
    while placed < K:
        nearest = squared_distances(data, centroids).min(axis=1)
        total = 0.0
        for value in nearest:
            total += float(value)
        pick = n
        if total > 0.0:
            rem = rng.unit() * total
            for i in range(n):
                if rem < nearest[i]:
                    pick = i
                    break
                rem -= float(nearest[i])
            if pick == n:
                for i in range(n):
                    if nearest[i] > 0.0:
                        pick = i
        if pick == n:
            for i in range(n):
                if not chosen[i]:
                    pick = i
                    break
        chosen[pick] = True
        centroids = np.vstack((centroids, data[pick]))
        placed += 1
    return centroids


def fit_reference(data):
    n = data.shape[0]
    centroids = kmeans_plus_plus(data)
    labels = np.zeros(n, dtype=np.int64)
    history = []
    has_prev = False
    for iteration in range(1, MAX_ITER + 1):
        d2 = squared_distances(data, centroids)
        new_labels = np.argmin(d2, axis=1)
        distances = d2[np.arange(n), new_labels]
        counts = np.bincount(new_labels, minlength=K).astype(np.int64)
        for e in range(K):
            if counts[e] == 0:
                eligible = counts[new_labels] > 1
                pick = int(np.argmax(np.where(eligible, distances, -1.0)))
                old = int(new_labels[pick])
                counts[old] -= 1
                new_labels[pick] = e
                counts[e] = 1
        sums = np.zeros((K, DIMS), dtype=np.float64)
        for j in range(DIMS):
            sums[:, j] = np.bincount(new_labels, weights=data[:, j], minlength=K)
        new_centroids = sums / counts.astype(np.float64)[:, None]
        residual = data - new_centroids[new_labels]
        inertia = 0.0
        for value in (residual * residual).sum(axis=1):
            inertia += float(value)
        history.append(inertia)
        same = has_prev and np.array_equal(new_labels, labels)
        labels = new_labels
        centroids = new_centroids
        if same and has_prev:
            break
        has_prev = True
    return centroids, labels, history


def plot_clusters(data, centroids, labels, inertia):
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    for c in range(K):
        pts = data[labels == c]
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            s=5,
            alpha=0.52,
            color=CLUSTER_COLORS[c],
            edgecolors="none",
            label=f"cluster {c}",
            zorder=2,
        )
    ax.scatter(
        centroids[:, 0],
        centroids[:, 1],
        s=150,
        marker="X",
        color="#ffffff",
        edgecolors=BG,
        linewidths=1.4,
        zorder=5,
        label="learned centroid",
    )
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    title_left(ax, f"k-means clusters · 12,000 points, k = 6 (inertia = {inertia:,.2f})")
    style_legend(ax, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, borderpad=0.2)
    style_axes(ax)
    save_figure(fig, FIG_DIR / "k_means_clusters.png", bbox_inches="tight")


def plot_inertia(history):
    iterations = np.arange(1, len(history) + 1)
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.plot(iterations, history, color=RED, linewidth=2.2, marker="o", markersize=3.5, markerfacecolor=CREAM,
            markeredgecolor=BG, markeredgewidth=0.5, label="inertia after each Lloyd iteration", zorder=3)
    ax.fill_between(iterations, history, min(history) - 4000, color=RED, alpha=0.10, linewidth=0, zorder=1)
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
    ax.set_ylabel("inertia (within-cluster sum of squares)")
    title_left(ax, "Lloyd iterations · inertia per iteration (12,000 points, k = 6)")
    style_legend(ax, loc="upper right")
    style_axes(ax)
    save_figure(fig, FIG_DIR / "k_means_inertia.png")


def plot_timing():
    plot_timing_chart(
        ROOT / "results/tmp/compare_k_means.json",
        FIG_DIR / "k_means_timing.png",
        "median fit time (ms, log scale)",
        "k-means benchmark · median of {runs} runs (fit only)",
    )


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = make_data()
    centroids, labels, history = fit_reference(data)
    inertia = history[-1]
    counts = np.bincount(labels, minlength=K).tolist()
    print(f"check: iterations={len(history)} inertia={inertia!r} counts={counts}")
    assert len(history) == 36
    assert abs(inertia - 127698.20244749759) < 1e-6
    assert abs(history[0] - 186480.9156760544) < 1e-6
    plot_clusters(data, centroids, labels, inertia)
    plot_inertia(history)
    plot_timing()
    for name in ("k_means_clusters.png", "k_means_inertia.png", "k_means_timing.png"):
        path = FIG_DIR / name
        if path.exists():
            print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
