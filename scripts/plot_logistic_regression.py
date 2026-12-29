"""Plots for the binary logistic-regression benchmark report.

The decision-boundary and loss charts are computed from the same dataset and update rule
as the benchmark. The timing chart reads results/tmp/compare_logistic_regression.json
(written by scripts/compare.py).

Outputs (docs/results/figures/blood/):
  logistic_regression_boundary.png  two classes and the fitted decision boundary
  logistic_regression_loss.png      average cross-entropy loss per epoch
  logistic_regression_timing.png    median fit time per implementation

Usage:
    python scripts/compare.py logistic_regression --runs 20 --warmups 2
    python scripts/plot_logistic_regression.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_style import (
    BG, CREAM, GRID, INK, RED, plot_timing_chart, save_figure, style_axes, style_legend,
    title_left,
)

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs/results/figures/blood"
N = 20_000
EPOCHS = 100
LR = 0.5


def make_data():
    ii = np.arange(N, dtype=np.int64)
    label = ii % 2 == 0
    h1 = (ii * 2654435761) % 4294967296
    h2 = ((ii + 1) * 2246822519) % 4294967296
    u1 = h1.astype(np.float64) / 4294967296.0
    u2 = h2.astype(np.float64) / 4294967296.0
    c = np.where(label, 0.75, -0.75)
    x1 = c + (2.0 * u1 - 1.0)
    x2 = c + (2.0 * u2 - 1.0)
    return x1, x2, label


def sigmoid(z):
    out = np.empty_like(z)
    pos = z >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def log_loss(x1, x2, y_float, label, w1, w2, b):
    z = w1 * x1 + w2 * x2 + b
    return float(np.mean(np.where(label, np.logaddexp(0.0, -z), np.logaddexp(0.0, z))))


def fit_with_history(x1, x2, label_bool):
    y_float = label_bool.astype(np.float64)
    w1 = 0.0
    w2 = 0.0
    b = 0.0
    history = []
    for _ in range(EPOCHS):
        z = w1 * x1 + w2 * x2 + b
        history.append(float(np.mean(np.where(label_bool, np.logaddexp(0.0, -z), np.logaddexp(0.0, z)))))
        p = sigmoid(z)
        err = p - y_float
        w1 -= LR * float(np.dot(err, x1)) / N
        w2 -= LR * float(np.dot(err, x2)) / N
        b -= LR * float(err.mean())
    return w1, w2, b, history


def plot_boundary(x1, x2, label, w1, w2, b, acc):
    # An odd stride samples both classes even though labels alternate with the index.
    idx = np.arange(0, N, 7)
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.scatter(
        x1[idx][~label[idx]],
        x2[idx][~label[idx]],
        s=9,
        alpha=0.38,
        color=INK,
        edgecolors="none",
        label="class 0 (label = false)",
        zorder=2,
    )
    ax.scatter(
        x1[idx][label[idx]],
        x2[idx][label[idx]],
        s=9,
        alpha=0.42,
        color=RED,
        edgecolors="none",
        label="class 1 (label = true)",
        zorder=2,
    )
    grid = np.array([-2.0, 2.0])
    boundary = -(w1 * grid + b) / w2
    ax.plot(grid, boundary, color=CREAM, linewidth=1.8, label="decision boundary (z = 0)", zorder=3)
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-2.0, 2.0)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    title_left(ax, f"Logistic regression · boundary (accuracy = {acc:.4f})")
    style_legend(ax, loc="upper left")
    style_axes(ax)
    save_figure(fig, FIG_DIR / "logistic_regression_boundary.png")


def plot_loss(history, final_loss):
    epochs = np.arange(1, len(history) + 1)
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.semilogy(epochs, history, color=RED, linewidth=2.2, label="average cross-entropy before each update", zorder=3)
    ax.fill_between(epochs, history, min(history) * 0.75, color=RED, alpha=0.12, linewidth=0, zorder=1)
    ax.semilogy(
        epochs[-1],
        final_loss,
        marker="o",
        markersize=7,
        color=CREAM,
        markeredgecolor=BG,
        markeredgewidth=1.2,
        label=f"final loss = {final_loss:.4f}",
        zorder=4,
    )
    ax.set_xlabel("epoch")
    ax.set_ylabel("average binary cross-entropy (log scale)")
    title_left(ax, "Full-batch gradient descent · cross-entropy per epoch (lr = 0.5)", fontsize=11.5)
    style_legend(ax, loc="upper right")
    style_axes(ax)
    ax.grid(True, which="minor", color=GRID, linewidth=0.45)
    save_figure(fig, FIG_DIR / "logistic_regression_loss.png")


def plot_timing():
    plot_timing_chart(
        ROOT / "results/tmp/compare_logistic_regression.json",
        FIG_DIR / "logistic_regression_timing.png",
        "median fit time (ms, log scale)",
        "Logistic regression benchmark · median of {runs} runs (fit only)",
    )


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    x1, x2, label = make_data()
    y_float = label.astype(np.float64)
    w1, w2, b, history = fit_with_history(x1, x2, label)
    final_loss = log_loss(x1, x2, y_float, label, w1, w2, b)
    acc = float(np.mean((sigmoid(w1 * x1 + w2 * x2 + b) >= 0.5) == label))
    print(f"check: w1={w1!r} w2={w2!r} b={b!r} log_loss={final_loss!r} accuracy={acc!r}")
    assert abs(w1 - 2.6130394602148606) < 1e-9 and abs(w2 - 2.6149071173912537) < 1e-9
    assert abs(final_loss - 0.10032318097221404) < 1e-9 and abs(acc - 0.9688) < 1e-12
    plot_boundary(x1, x2, label, w1, w2, b, acc)
    plot_loss(history, final_loss)
    plot_timing()
    for name in (
        "logistic_regression_boundary.png",
        "logistic_regression_loss.png",
        "logistic_regression_timing.png",
    ):
        path = FIG_DIR / name
        if path.exists():
            print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
