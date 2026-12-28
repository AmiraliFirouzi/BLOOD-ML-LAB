"""Plots for the k-nearest-neighbours benchmark report.

The decision-map and accuracy-vs-k charts are computed from the same dataset and algorithm
as the benchmark. The timing chart reads results/tmp/compare_k_nearest_neighbors.json
(written by scripts/compare.py).

Outputs (docs/results/figures/):
  k_nearest_neighbors_boundary.png  decision regions for k = 5 with training points
  k_nearest_neighbors_accuracy.png  holdout accuracy as k grows
  k_nearest_neighbors_timing.png    median prediction time per implementation

Usage:
    python scripts/compare.py k_nearest_neighbors --runs 5
    python scripts/plot_k_nearest_neighbors.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs/results/figures"
N_TRAIN = 2400
N_QUERY = 600
K = 5
SPREAD = 1.4
K_VALUES = [1, 3, 5, 7, 9, 15, 25]


def hash32(ii):
    h0 = (ii * np.int64(2654435761) + np.int64(1013904223)) % np.int64(4294967296)
    h1 = h0 ^ (h0 // np.int64(65536))
    h2 = (h1 * np.int64(1597334677) + np.int64(3812015801)) % np.int64(4294967296)
    return h2 ^ (h2 // np.int64(8192))


def make_data(start, n):
    ii = np.arange(start, start + n, dtype=np.int64)
    label = ii % 2 == 0
    u1 = hash32(ii).astype(np.float64) / 4294967296.0
    u2 = hash32(ii + np.int64(100003)).astype(np.float64) / 4294967296.0
    c = np.where(label, 0.75, -0.75)
    return c + SPREAD * (2.0 * u1 - 1.0), c + SPREAD * (2.0 * u2 - 1.0), label


def vote_predict(votes_true, k, nearest_label):
    votes_false = k - votes_true
    return np.where(votes_true > votes_false, True, np.where(votes_false > votes_true, False, nearest_label))


def predict_k5(tx1, tx2, ty, qx1, qx2):
    preds = np.empty(len(qx1), dtype=bool)
    for i in range(len(qx1)):
        d = (tx1 - qx1[i]) ** 2 + (tx2 - qx2[i]) ** 2
        order = np.argsort(d, kind="stable")[:K]
        votes = ty[order]
        votes_true = int(votes.sum())
        votes_false = K - votes_true
        if votes_true > votes_false:
            preds[i] = True
        elif votes_false > votes_true:
            preds[i] = False
        else:
            preds[i] = bool(votes[0])
    return preds


def plot_boundary(tx1, tx2, ty, acc):
    grid = np.linspace(-2.6, 2.6, 131)
    gx, gy = np.meshgrid(grid, grid)
    flat_x = gx.ravel()
    flat_y = gy.ravel()
    labels = np.empty(flat_x.shape[0], dtype=np.float64)
    chunk = 100
    for start in range(0, flat_x.shape[0], chunk):
        dx = flat_x[start:start + chunk, None] - tx1[None, :]
        dy = flat_y[start:start + chunk, None] - tx2[None, :]
        d = dx * dx + dy * dy
        order = np.argsort(d, axis=1, kind="stable")[:, :K]
        votes = ty[order]
        vt = votes.sum(axis=1)
        pred = vote_predict(vt, K, votes[:, 0])
        labels[start:start + pred.shape[0]] = pred.astype(np.float64)
    z = labels.reshape(gx.shape)

    fig, ax = plt.subplots(figsize=(7, 5.2), dpi=120)
    ax.contourf(gx, gy, z, levels=[-0.5, 0.5, 1.5], colors=["#dce6f2", "#f6dde0"])
    ax.contour(gx, gy, z, levels=[0.5], colors=["#222222"], linewidths=1.5)
    ax.scatter(tx1[~ty], tx2[~ty], s=7, alpha=0.55, color="#4c72b0", label="class 0 (training)")
    ax.scatter(tx1[ty], tx2[ty], s=7, alpha=0.55, color="#d1495b", label="class 1 (training)")
    ax.plot([], [], color="#222222", linewidth=1.5, label="decision boundary (k = 5)")
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-2.6, 2.6)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title(f"k-NN decision regions, k = 5 (holdout accuracy = {acc:.4f})")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "k_nearest_neighbors_boundary.png")
    plt.close(fig)


def plot_accuracy(tx1, tx2, ty, qx1, qx2, qy):
    kmax = max(K_VALUES)
    votes_true_at = {k: np.empty(len(qx1), dtype=np.int64) for k in K_VALUES}
    nearest_label = np.empty(len(qx1), dtype=bool)
    for i in range(len(qx1)):
        d = (tx1 - qx1[i]) ** 2 + (tx2 - qx2[i]) ** 2
        order = np.argsort(d, kind="stable")[:kmax]
        votes = ty[order].astype(np.int64)
        cumulative = np.cumsum(votes)
        nearest_label[i] = ty[order[0]]
        for k in K_VALUES:
            votes_true_at[k][i] = cumulative[k - 1]
    accuracies = []
    for k in K_VALUES:
        pred = vote_predict(votes_true_at[k], k, nearest_label)
        accuracies.append(float(np.mean(pred == qy)))

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
    ax.plot(K_VALUES, accuracies, marker="o", color="#2a9d8f", linewidth=1.8)
    for k, acc in zip(K_VALUES, accuracies):
        ax.annotate(f"{acc:.3f}", (k, acc), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax.set_xticks(K_VALUES)
    ax.set_xlabel("k (number of neighbours)")
    ax.set_ylabel("holdout accuracy (600 queries)")
    ax.set_title("k-NN holdout accuracy as k grows (2,400 training points)")
    ax.set_ylim(min(accuracies) - 0.03, max(accuracies) + 0.03)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "k_nearest_neighbors_accuracy.png")
    plt.close(fig)
    return accuracies


def plot_timing():
    src = ROOT / "results/tmp/compare_k_nearest_neighbors.json"
    if not src.exists():
        print(f"skip timing chart: {src} not found (run scripts/compare.py k_nearest_neighbors first)")
        return
    data = json.loads(src.read_text(encoding="utf-8"))
    rows = sorted(data["results"], key=lambda r: r["median_ms"])
    labels = [r["label"] for r in rows]
    medians = [r["median_ms"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=120)
    bars = ax.barh(labels, medians, color="#4c72b0")
    ax.set_xscale("log")
    ax.set_xlabel("median prediction time (ms, log scale)")
    ax.set_title(f"k-NN benchmark: median of {data['runs']} runs (600 queries, k = 5)")
    for bar, value in zip(bars, medians):
        ax.text(value * 1.12, bar.get_y() + bar.get_height() / 2, f"{value:.1f} ms", va="center", fontsize=8)
    ax.set_xlim(right=max(medians) * 3.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "k_nearest_neighbors_timing.png")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    tx1, tx2, ty = make_data(0, N_TRAIN)
    qx1, qx2, qy = make_data(N_TRAIN, N_QUERY)
    preds = predict_k5(tx1, tx2, ty, qx1, qx2)
    acc = float(np.mean(preds == qy))
    pos = int(preds.sum())
    print(f"check: accuracy={acc!r} predicted_true={pos}")
    assert abs(acc - 0.8666666666666667) < 1e-12 and pos == 284
    plot_boundary(tx1, tx2, ty, acc)
    accuracies = plot_accuracy(tx1, tx2, ty, qx1, qx2, qy)
    print("accuracy vs k:", [round(a, 4) for a in accuracies])
    plot_timing()
    for name in (
        "k_nearest_neighbors_boundary.png",
        "k_nearest_neighbors_accuracy.png",
        "k_nearest_neighbors_timing.png",
    ):
        path = FIG_DIR / name
        if path.exists():
            print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
