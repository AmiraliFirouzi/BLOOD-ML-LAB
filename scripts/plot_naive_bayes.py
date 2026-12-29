"""Plots for the Gaussian naive Bayes benchmark report.

The decision-map and variance-floor charts are computed from the same dataset and
Gaussian naive Bayes model as the benchmark. The timing chart reads
results/tmp/compare_naive_bayes.json (written by scripts/compare.py).

Outputs (docs/results/figures/blood/):
  naive_bayes_boundary.png  posterior decision regions of the fitted model
  naive_bayes_floor.png     holdout log loss as the variance floor grows
  naive_bayes_timing.png    median fit time per implementation

Usage:
    python scripts/compare.py naive_bayes --runs 20 --warmups 2
    python scripts/plot_naive_bayes.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_style import (
    BG, CREAM, INK, RED, STONE, TEXT, plot_timing_chart, save_figure, style_axes,
    style_legend, title_left,
)

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs/results/figures/blood"
N_TRAIN = 200000
N_TEST = 50000
FLOOR = 1e-6
SIGMA = 1.25
FLOORS = [0.25, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0, 64.0]


def hash32(ii):
    h0 = (ii * np.int64(2654435761) + np.int64(1013904223)) % np.int64(4294967296)
    h1 = h0 ^ (h0 // np.int64(65536))
    h2 = (h1 * np.int64(1597334677) + np.int64(3812015801)) % np.int64(4294967296)
    return h2 ^ (h2 // np.int64(8192))


def make_points(start, n):
    ii = np.arange(start, start + n, dtype=np.int64)
    label = (ii % 2) == 0
    center = np.where(label, 1.0, -1.0)
    z1 = np.full(n, -6.0, dtype=np.float64)
    z2 = np.full(n, -6.0, dtype=np.float64)
    for j in range(12):
        z1 = z1 + hash32(ii + np.int64(101 * j + 17)).astype(np.float64) / 4294967296.0
        z2 = z2 + hash32(ii + np.int64(100003 + 101 * j + 17)).astype(np.float64) / 4294967296.0
    return center + SIGMA * z1, center + SIGMA * z2, label


def fit_naive_bayes(x1, x2, labels, variance_floor):
    n = len(labels)
    n_true = int(labels.sum())
    n_false = n - n_true
    masks = (labels, ~labels)
    classes = []
    for mask in masks:
        cnt = int(mask.sum())
        m1 = float(x1[mask].mean())
        m2 = float(x2[mask].mean())
        v1 = max(float(np.mean((x1[mask] - m1) ** 2)), variance_floor)
        v2 = max(float(np.mean((x2[mask] - m2) ** 2)), variance_floor)
        classes.append((cnt / n, m1, m2, v1, v2))
    return {"class_false": classes[1], "class_true": classes[0], "n_false": n_false, "n_true": n_true}


def log_joint(c, x1, x2):
    prior, m1, m2, v1, v2 = c
    return (
        np.log(prior)
        - 0.5 * (np.log(2.0 * np.pi * v1) + (x1 - m1) ** 2 / v1)
        - 0.5 * (np.log(2.0 * np.pi * v2) + (x2 - m2) ** 2 / v2)
    )


def evaluate(model, x1, x2, labels):
    lf = log_joint(model["class_false"], x1, x2)
    lt = log_joint(model["class_true"], x1, x2)
    pred = lt >= lf
    accuracy = float(np.mean(pred == labels))
    positive = int(np.sum(pred))
    hi = np.maximum(lt, lf)
    lo = np.minimum(lt, lf)
    chosen = np.where(labels, lt, lf)
    tail = np.log1p(np.exp(lo - hi))
    loss = float(np.mean(np.where(chosen == hi, tail, (hi - chosen) + tail)))
    return accuracy, loss, positive


def posterior_probability(model, x1, x2):
    lf = log_joint(model["class_false"], x1, x2)
    lt = log_joint(model["class_true"], x1, x2)
    out = np.empty_like(x1, dtype=np.float64)
    ge = lt >= lf
    out[ge] = 1.0 / (1.0 + np.exp(lf[ge] - lt[ge]))
    e = np.exp(lt[~ge] - lf[~ge])
    out[~ge] = e / (1.0 + e)
    return out


def plot_boundary(model, train_x1, train_x2, train_y, test_acc):
    grid = np.linspace(-4.5, 4.5, 241)
    gx, gy = np.meshgrid(grid, grid)
    p = posterior_probability(model, gx.ravel(), gy.ravel()).reshape(gx.shape)
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    levels = [0.0, 0.25, 0.5, 0.75, 1.0]
    ax.contourf(gx, gy, p, levels=levels,
                colors=["#101317", "#171318", "#241216", "#3a1218"], zorder=1)
    ax.contour(gx, gy, p, levels=[0.5], colors=[CREAM], linewidths=1.5, zorder=2)
    stride = 21
    xs = train_x1[::stride]
    ys = train_x2[::stride]
    ls = train_y[::stride]
    ax.scatter(xs[~ls], ys[~ls], s=8, alpha=0.50, color=INK, edgecolors="none",
               label="class 0 (training sample)", zorder=3)
    ax.scatter(xs[ls], ys[ls], s=8, alpha=0.55, color=RED, edgecolors="none",
               label="class 1 (training sample)", zorder=3)
    ax.plot([-4.5, 4.5], [4.5, -4.5], color=STONE, linewidth=1.1, linestyle=(0, (4, 3)),
            label="true boundary x1 + x2 = 0", zorder=4)
    ax.plot([], [], color=CREAM, linewidth=1.5,
            label="posterior P(class 1 | x) = 0.5")
    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(-4.5, 4.5)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    title_left(ax, f"Gaussian NB · variance floor 1e-6 (holdout accuracy {test_acc:.4f})")
    style_legend(ax, loc="upper left", fontsize=8.0)
    style_axes(ax)
    ax.grid(False)
    save_figure(fig, FIG_DIR / "naive_bayes_boundary.png")


def plot_floor(train_x1, train_x2, train_y, test_x1, test_x2, test_y):
    test_losses = []
    test_accs = []
    for floor in FLOORS:
        model = fit_naive_bayes(train_x1, train_x2, train_y, floor)
        acc, loss, _ = evaluate(model, test_x1, test_x2, test_y)
        test_accs.append(acc)
        test_losses.append(loss)
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.plot(FLOORS, test_losses, color=RED, linewidth=2.4, marker="o", markersize=5.5,
            markerfacecolor=CREAM, markeredgecolor=BG, markeredgewidth=0.9,
            label="holdout log loss (50,000 points)", zorder=3)
    ax.fill_between(FLOORS, test_losses, min(test_losses) - 0.05, color=RED, alpha=0.09,
                    linewidth=0, zorder=1)
    for floor, loss in zip(FLOORS, test_losses):
        if floor in (4.0, 8.0, 16.0, 32.0, 64.0):
            ax.annotate(f"{loss:.4f}", (floor, loss), textcoords="offset points",
                        xytext=(0, 9), ha="center", fontsize=8, color=TEXT)
    ax.text(0.03, 0.94, f"holdout accuracy: {min(test_accs):.5f} - {max(test_accs):.5f}",
            transform=ax.transAxes, fontsize=8.5, color=TEXT, va="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#141416", edgecolor="#2c2926", linewidth=0.8))
    ax.set_xticks([0.25, 4.0, 8.0, 16.0, 32.0, 64.0])
    ax.set_xlabel("variance_floor")
    ax.set_ylabel("holdout log loss (binary cross-entropy)")
    ax.set_ylim(min(test_losses) - 0.05, max(test_losses) + 0.06)
    title_left(ax, "Gaussian NB · holdout log loss vs variance floor", fontsize=11.5)
    style_axes(ax)
    save_figure(fig, FIG_DIR / "naive_bayes_floor.png")
    return test_accs, test_losses


def plot_timing():
    plot_timing_chart(
        ROOT / "results/tmp/compare_naive_bayes.json",
        FIG_DIR / "naive_bayes_timing.png",
        "median fit time (ms, log scale)",
        "Gaussian naive Bayes benchmark · median of {runs} runs (fit only, 200,000 train points)",
    )


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    tx1, tx2, ty = make_points(0, N_TRAIN)
    vx1, vx2, vy = make_points(N_TRAIN, N_TEST)
    model = fit_naive_bayes(tx1, tx2, ty, FLOOR)
    train_acc, train_loss, train_pos = evaluate(model, tx1, tx2, ty)
    test_acc, test_loss, test_pos = evaluate(model, vx1, vx2, vy)
    print(
        f"check: train_acc={train_acc!r} train_loss={train_loss!r} test_acc={test_acc!r} "
        f"test_loss={test_loss!r} test_pos={test_pos}"
    )
    assert abs(train_acc - 0.86899) < 1e-12 and abs(test_acc - 0.86836) < 1e-12
    assert abs(test_loss - 0.30228003407398363) < 1e-12 and test_pos == 24978
    assert model["n_false"] == 100000 and model["n_true"] == 100000
    accs, losses = plot_floor(tx1, tx2, ty, vx1, vx2, vy)
    print("floor sweep:", [(f, round(l, 4)) for f, l in zip(FLOORS, losses)])
    assert abs(losses[0] - 0.30228003407398363) < 1e-12
    assert abs(losses[-1] - 0.6627675019631909) < 1e-12
    assert min(accs) >= 0.86836 - 1e-12 and max(accs) <= 0.86844 + 1e-12
    plot_boundary(model, tx1, tx2, ty, test_acc)
    plot_timing()
    for name in ("naive_bayes_boundary.png", "naive_bayes_floor.png", "naive_bayes_timing.png"):
        path = FIG_DIR / name
        if path.exists():
            print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
