"""Plots for the linear-regression benchmark report.

The fit and loss charts are computed from the same dataset and update rule as the
benchmark. The timing chart reads results/tmp/compare_linear_regression.json
(written by scripts/compare.py).

Outputs (docs/results/figures/):
  linear_regression_fit.png     synthetic data sample + fitted line
  linear_regression_loss.png    full-batch MSE per epoch (log scale)
  linear_regression_timing.png  median fit time per implementation

Usage:
    python scripts/compare.py linear_regression --runs 5
    python scripts/plot_linear_regression.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs/results/figures"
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
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
    ax.scatter(
        xs[::step],
        ys[::step],
        s=10,
        alpha=0.55,
        color="#4c72b0",
        label=f"synthetic data (every {step}th point)",
    )
    grid = np.array([xs[0], xs[-1]])
    ax.plot(grid, 2.0 * grid + 1.5, color="#222222", linewidth=1.6, label="true line: y = 2x + 1.5")
    ax.plot(
        grid,
        w * grid + b,
        color="#d1495b",
        linewidth=1.2,
        linestyle="--",
        label=f"fitted: y = {w:.12f}x + {b:.12f}",
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Linear regression: data and fit (100k synthetic points)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "linear_regression_fit.png")
    plt.close(fig)


def plot_loss(history, mse_final):
    epochs = np.arange(1, len(history) + 1)
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
    ax.semilogy(epochs, history, color="#2a9d8f", linewidth=1.8, label="MSE before each update")
    ax.semilogy(epochs[-1], mse_final, marker="o", color="#d1495b", label=f"final MSE = {mse_final:.2e}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("mean squared error (log scale)")
    ax.set_title("Batch gradient descent: MSE per epoch (100k points, lr = 0.5)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "linear_regression_loss.png")
    plt.close(fig)


def plot_timing():
    src = ROOT / "results/tmp/compare_linear_regression.json"
    if not src.exists():
        print(f"skip timing chart: {src} not found (run scripts/compare.py first)")
        return
    data = json.loads(src.read_text(encoding="utf-8"))
    rows = sorted(data["results"], key=lambda r: r["median_ms"])
    labels = [r["label"] for r in rows]
    medians = [r["median_ms"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=120)
    bars = ax.barh(labels, medians, color="#4c72b0")
    ax.set_xscale("log")
    ax.set_xlabel("median fit time (ms, log scale)")
    ax.set_title(f"Linear regression benchmark: median of {data['runs']} runs (fit only)")
    for bar, value in zip(bars, medians):
        ax.text(value * 1.12, bar.get_y() + bar.get_height() / 2, f"{value:.1f} ms", va="center", fontsize=8)
    ax.set_xlim(right=max(medians) * 3.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "linear_regression_timing.png")
    plt.close(fig)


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
