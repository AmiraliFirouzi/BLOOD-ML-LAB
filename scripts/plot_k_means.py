"""Plots for the k-means benchmark report.

The cluster and inertia charts are computed from the same dataset, seeded k-means++
initialization and Lloyd iterations as the benchmark. The timing chart reads
results/tmp/compare_k_means.json (written by scripts/compare.py).

Outputs (docs/results/figures/):
  k_means_clusters.png  six clusters with their learned centroids
  k_means_inertia.png   inertia after each Lloyd iteration
  k_means_timing.png    median fit time per implementation

Usage:
    python scripts/compare.py k_means --runs 5
    python scripts/plot_k_means.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs/results/figures"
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
    colors = ["#4c72b0", "#d1495b", "#2a9d8f", "#e9a23b", "#7b5ea7", "#8c8c8c"]
    fig, ax = plt.subplots(figsize=(7, 5.2), dpi=120)
    for c in range(K):
        pts = data[labels == c]
        ax.scatter(pts[:, 0], pts[:, 1], s=5, alpha=0.45, color=colors[c], label=f"cluster {c}")
    ax.scatter(
        centroids[:, 0],
        centroids[:, 1],
        s=130,
        marker="X",
        color="#111111",
        edgecolors="white",
        linewidths=1.2,
        zorder=5,
        label="learned centroid",
    )
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title(f"k-means clusters (12,000 points, k = 6, inertia = {inertia:,.2f})")
    ax.legend(fontsize=8, loc="upper right", ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "k_means_clusters.png")
    plt.close(fig)


def plot_inertia(history):
    iterations = np.arange(1, len(history) + 1)
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
    ax.plot(iterations, history, color="#2a9d8f", linewidth=1.8, marker="o", markersize=3, label="inertia after each Lloyd iteration")
    ax.plot(iterations[-1], history[-1], marker="o", markersize=7, color="#d1495b", label=f"final inertia = {history[-1]:,.2f}")
    ax.set_xlabel("iteration")
    ax.set_ylabel("inertia (within-cluster sum of squares)")
    ax.set_title("Lloyd iterations: inertia per iteration (12,000 points, k = 6)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "k_means_inertia.png")
    plt.close(fig)


def plot_timing():
    src = ROOT / "results/tmp/compare_k_means.json"
    if not src.exists():
        print(f"skip timing chart: {src} not found (run scripts/compare.py k_means first)")
        return
    data = json.loads(src.read_text(encoding="utf-8"))
    rows = sorted(data["results"], key=lambda r: r["median_ms"])
    labels = [r["label"] for r in rows]
    medians = [r["median_ms"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=120)
    bars = ax.barh(labels, medians, color="#4c72b0")
    ax.set_xscale("log")
    ax.set_xlabel("median fit time (ms, log scale)")
    ax.set_title(f"k-means benchmark: median of {data['runs']} runs (fit only)")
    for bar, value in zip(bars, medians):
        ax.text(value * 1.12, bar.get_y() + bar.get_height() / 2, f"{value:.1f} ms", va="center", fontsize=8)
    ax.set_xlim(right=max(medians) * 3.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "k_means_timing.png")
    plt.close(fig)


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
