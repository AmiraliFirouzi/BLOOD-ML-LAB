"""Plots for the linear-regression benchmark report.

The fit and loss charts are computed from the same dataset and update rule as the
benchmark. The timing chart reads results/tmp/compare_linear_regression.json
(written by scripts/compare.py).

Outputs (docs/results/figures/blood/):
  linear_regression_fit.png     synthetic data sample + fitted line
  linear_regression_loss.png    full-batch MSE per epoch (log scale)
  linear_regression_timing.png  median fit time per implementation

Usage:
    python scripts/compare.py linear_regression --runs 20 --warmups 2
    python scripts/plot_linear_regression.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_style import (
    BG, CREAM, GRID, INK, RED, STONE, plot_timing_chart, save_figure,
    style_axes, style_legend, title_left,
)

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs/results/figures/blood"
N = 100_000
EPOCHS = 200
LR = 0.5


def make_data():
    xs = np.arange(N, dtype=np.float64) * 0.00002 - 1.0
    ys = 2.0 * xs + 1.5
    return xs, ys


def run_gd(xs, ys):
    n = len(xs)
    w = 0.0
    b = 0.0
    history = []
    for _ in range(EPOCHS):
        err = w * xs + b - ys
        history.append(float(np.dot(err, err)) / n)
        gw = float(np.dot(err, xs)) / n
        gb = float(err.mean())
        w -= LR * gw
        b -= LR * gb
    err = w * xs + b - ys
    return w, b, float(np.dot(err, err)) / n, history


def plot_fit(xs, ys, w, b):
    step = N // 400
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.scatter(
        xs[::step],
        ys[::step],
        s=11,
        alpha=0.55,
        color=STONE,
        edgecolors="none",
        label=f"synthetic data (every {step}th point)",
        zorder=2,
    )
    grid = np.array([xs[0], xs[-1]])
    ax.plot(grid, 2.0 * grid + 1.5, color=INK, linewidth=1.5, label="true line: y = 2x + 1.5", zorder=3)
    ax.plot(
        grid,
        w * grid + b,
        color=RED,
        linewidth=1.8,
        linestyle="--",
        label=f"fitted: y = {w:.12f}x + {b:.12f}",
        zorder=4,
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    title_left(ax, "Linear regression · data and fit (100k synthetic points)")
    style_legend(ax, loc="upper left")
    style_axes(ax)
    save_figure(fig, FIG_DIR / "linear_regression_fit.png")


def plot_loss(history, mse_final):
    epochs = np.arange(1, len(history) + 1)
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.semilogy(epochs, history, color=RED, linewidth=2.2, label="MSE before each update", zorder=3)
    ax.fill_between(epochs, history, min(history) * 0.4, color=RED, alpha=0.12, linewidth=0, zorder=1)
    ax.semilogy(
        epochs[-1],
        mse_final,
        marker="o",
        markersize=7,
        color=CREAM,
        markeredgecolor=BG,
        markeredgewidth=1.2,
        label=f"final MSE = {mse_final:.2e}",
        zorder=4,
    )
    ax.set_xlabel("epoch")
    ax.set_ylabel("mean squared error (log scale)")
    title_left(ax, "Batch gradient descent · MSE per epoch (100k points, lr = 0.5)")
    style_legend(ax, loc="upper right")
    style_axes(ax)
    ax.grid(True, which="minor", color=GRID, linewidth=0.45)
    save_figure(fig, FIG_DIR / "linear_regression_loss.png")


def plot_timing():
    plot_timing_chart(
        ROOT / "results/tmp/compare_linear_regression.json",
        FIG_DIR / "linear_regression_timing.png",
        "median fit time (ms, log scale)",
        "Linear regression benchmark · median of {runs} runs (fit only)",
    )


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    xs, ys = make_data()
    w, b, mse_final, history = run_gd(xs, ys)
    print(f"gd check: w={w!r} b={b!r} mse={mse_final!r}")
    assert abs(w - 2.0) < 1e-12 and abs(b - 1.5) < 1e-12 and mse_final < 1e-25
    plot_fit(xs, ys, w, b)
    plot_loss(history, mse_final)
    plot_timing()
    for name in ("linear_regression_fit.png", "linear_regression_loss.png", "linear_regression_timing.png"):
        path = FIG_DIR / name
        if path.exists():
            print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
