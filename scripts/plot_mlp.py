"""Plots for the two-layer MLP benchmark report.

The loss and decision-surface charts use the same deterministic XOR-like dataset,
initialization, and full-batch backpropagation as benchmarks/blood/mlp/main.blood.
The timing chart reads results/tmp/compare_mlp.json (written by scripts/compare.py).

Outputs (docs/results/figures/blood/):
  mlp_loss.png              training and holdout cross-entropy per epoch
  mlp_decision_boundary.png predicted probability surface and holdout points
  mlp_timing.png            median fit time per implementation

Usage:
    python scripts/compare.py mlp --runs 20 --warmups 2
    python scripts/plot_mlp.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np

from plot_style import (
    BG, CREAM, INK, PANEL, RED, STONE, TEXT, plot_timing_chart, save_figure,
    style_axes, style_legend, title_left,
)

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs/results/figures/blood"
N_TRAIN = 1000
N_TEST = 400
HIDDEN = 4
EPOCHS = 300
LR = 2.0
SEED = 7
SPREAD = 0.6


def hash32(ii):
    h0 = (ii * np.int64(2654435761) + np.int64(1013904223)) % np.int64(4294967296)
    h1 = h0 ^ (h0 // np.int64(65536))
    h2 = (h1 * np.int64(1597334677) + np.int64(3812015801)) % np.int64(4294967296)
    return h2 ^ (h2 // np.int64(8192))


def hash32_scalar(i):
    h0 = (i * 2654435761 + 1013904223) % 4294967296
    h1 = h0 ^ (h0 >> 16)
    h2 = (h1 * 1597334677 + 3812015801) % 4294967296
    return h2 ^ (h2 >> 13)


def make_data(start, n):
    ii = np.arange(start, start + n, dtype=np.int64)
    q = ii % np.int64(4)
    cx = np.where((q == np.int64(1)) | (q == np.int64(3)), 1.0, -1.0)
    cy = np.where(q >= np.int64(2), 1.0, -1.0)
    label = (q == np.int64(0)) | (q == np.int64(3))
    u1 = hash32(ii).astype(np.float64) / 4294967296.0
    u2 = hash32(ii + np.int64(100003)).astype(np.float64) / 4294967296.0
    x1 = cx + SPREAD * (2.0 * u1 - 1.0)
    x2 = cy + SPREAD * (2.0 * u2 - 1.0)
    return x1, x2, label


def weight(seed, index):
    base = (seed % 4294967296) * 1000003
    return hash32_scalar(base + index * 7919 + 12345) / 4294967296.0 - 0.5


def sigmoid(z):
    out = np.empty_like(z)
    pos = z >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def softplus(z):
    return np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z)))


def logits(params, x1, x2):
    w1x1, w1x2, b1, w2, b2 = params
    h = sigmoid(np.outer(x1, w1x1) + np.outer(x2, w1x2) + b1)
    return h @ w2 + b2


def log_loss(params, x1, x2, y):
    z = logits(params, x1, x2)
    return float(np.mean(np.where(y, softplus(-z), softplus(z))))


def fit():
    w1x1 = np.array([weight(SEED, j) for j in range(HIDDEN)], dtype=np.float64)
    w1x2 = np.array([weight(SEED, HIDDEN + j) for j in range(HIDDEN)], dtype=np.float64)
    b1 = np.zeros(HIDDEN, dtype=np.float64)
    w2 = np.array([weight(SEED, 2 * HIDDEN + j) for j in range(HIDDEN)], dtype=np.float64)
    b2 = 0.0
    train = make_data(0, N_TRAIN)
    holdout = make_data(N_TRAIN, N_TEST)
    train_hist = []
    test_hist = []
    n = N_TRAIN
    for epoch in range(EPOCHS + 1):
        params = (w1x1, w1x2, b1, w2, b2)
        train_hist.append(log_loss(params, *train))
        test_hist.append(log_loss(params, *holdout))
        if epoch == EPOCHS:
            break
        x1, x2, y = train
        yf = y.astype(np.float64)
        z1 = np.outer(x1, w1x1) + np.outer(x2, w1x2) + b1
        h = sigmoid(z1)
        z2 = h @ w2 + b2
        p = sigmoid(z2)
        d = p - yf
        gw2 = h.T @ d / n
        gb2 = float(d.mean())
        dh = np.outer(d, w2) * h * (1.0 - h)
        gw1x1 = dh.T @ x1 / n
        gw1x2 = dh.T @ x2 / n
        gb1 = dh.mean(axis=0)
        w1x1 = w1x1 - LR * gw1x1
        w1x2 = w1x2 - LR * gw1x2
        b1 = b1 - LR * gb1
        w2 = w2 - LR * gw2
        b2 = b2 - LR * gb2
    return (w1x1, w1x2, b1, w2, b2), train_hist, test_hist, train, holdout


def plot_loss(train_hist, test_hist):
    epochs = np.arange(EPOCHS + 1)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.plot(epochs, train_hist, color=RED, linewidth=2.3,
            label=f"training cross-entropy (final {train_hist[-1]:.3f})", zorder=3)
    ax.plot(epochs, test_hist, color=CREAM, linewidth=2.0, linestyle="--",
            label=f"holdout cross-entropy (final {test_hist[-1]:.3f})", zorder=4)
    ax.axhline(np.log(2.0), color=STONE, linewidth=1.0, linestyle=":", label="ln 2 baseline", zorder=2)
    ax.set_xlim(0, EPOCHS)
    ax.set_ylim(0.0, 0.78)
    ax.set_xlabel("epoch")
    ax.set_ylabel("average binary cross-entropy")
    title_left(ax, "MLP cross-entropy · 4 hidden units, full-batch training", fontsize=11.5)
    style_legend(ax, loc="upper right", fontsize=8.2)
    style_axes(ax)
    save_figure(fig, FIG_DIR / "mlp_loss.png")


def plot_decision_surface(model, holdout):
    w1x1, w1x2, b1, w2, b2 = model
    grid = np.linspace(-1.75, 1.75, 241)
    xx, yy = np.meshgrid(grid, grid)
    hh = sigmoid(np.outer(xx.ravel(), w1x1) + np.outer(yy.ravel(), w1x2) + b1)
    zz = (hh @ w2 + b2).reshape(xx.shape)
    prob = sigmoid(zz)

    cmap = LinearSegmentedColormap.from_list(
        "blood_probability", ["#37311b", PANEL, "#47141c"]
    )
    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    ax.imshow(prob, extent=(-1.75, 1.75, -1.75, 1.75), origin="lower",
              cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto", interpolation="bilinear", zorder=0)
    ax.contour(xx, yy, zz, levels=[0.0], colors=[INK], linewidths=1.3,
               linestyles="--", zorder=2)

    x1, x2, y = holdout
    ax.scatter(x1[y], x2[y], s=22, marker="o", color=RED, edgecolors=BG,
               linewidths=0.4, alpha=0.92, label="holdout: true", zorder=3)
    ax.scatter(x1[~y], x2[~y], s=22, marker="o", color=CREAM, edgecolors=BG,
               linewidths=0.4, alpha=0.92, label="holdout: false", zorder=3)
    boundary = Line2D([0], [0], color=INK, linewidth=1.3, linestyle="--",
                      label="decision boundary p = 0.5")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(boundary)
    labels.append("decision boundary p = 0.5")
    legend = ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.99),
                       fontsize=8.2, frameon=True, facecolor=PANEL, edgecolor="#2c2926",
                       labelcolor=TEXT)
    legend.get_frame().set_linewidth(0.8)
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.75, 1.75)
    ax.set_aspect("equal")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    title_left(ax, "MLP decision surface · holdout (400 points)", fontsize=11.5)
    style_axes(ax)
    ax.grid(False)
    save_figure(fig, FIG_DIR / "mlp_decision_boundary.png")


def plot_timing():
    plot_timing_chart(
        ROOT / "results/tmp/compare_mlp.json",
        FIG_DIR / "mlp_timing.png",
        "median fit time (ms, log scale)",
        "MLP benchmark · median of {runs} runs (fit only, 300 epochs)",
    )


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    model, train_hist, test_hist, train, holdout = fit()
    train_loss = log_loss(model, *train)
    test_loss = log_loss(model, *holdout)
    train_acc = float(np.mean((logits(model, train[0], train[1]) >= 0.0) == train[2]))
    holdout_logits = logits(model, holdout[0], holdout[1])
    test_acc = float(np.mean((holdout_logits >= 0.0) == holdout[2]))
    positives = int(np.sum(holdout_logits >= 0.0))
    assert abs(train_loss - 0.06433039058617848) < 1e-10
    assert abs(test_loss - 0.06805713865979322) < 1e-10
    assert train_acc == 1.0
    assert test_acc == 0.9975
    assert positives == 201
    print(
        f"check: train_loss={train_loss!r} train_acc={train_acc!r} "
        f"test_loss={test_loss!r} test_acc={test_acc!r} positives={positives} "
        f"b2={model[4]!r}"
    )
    plot_loss(train_hist, test_hist)
    plot_decision_surface(model, holdout)
    plot_timing()
    for name in ("mlp_loss.png", "mlp_decision_boundary.png", "mlp_timing.png"):
        path = FIG_DIR / name
        if path.exists():
            print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
