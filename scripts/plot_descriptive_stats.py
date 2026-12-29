"""Plots for the descriptive-statistics and regression-metrics benchmark report.

The distribution and prediction charts are computed from the same dataset and formulas as
the benchmark. The timing chart reads results/tmp/compare_descriptive_stats.json
(written by scripts/compare.py).

Outputs (docs/results/figures/blood/):
  descriptive_stats_distribution.png  histogram of targets with mean and +/- 1 sigma lines
  descriptive_stats_prediction.png    predictions vs targets with the identity line
  descriptive_stats_timing.png        median time per implementation

Usage:
    python scripts/compare.py descriptive_stats --runs 20 --warmups 2
    python scripts/plot_descriptive_stats.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_style import (
    BG, CREAM, INK, PANEL, PINK, RED, TEXT, plot_timing_chart, save_figure, style_axes,
    style_legend, title_left,
)

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs/results/figures/blood"
N = 1_024_000


def make_data():
    ii = np.arange(N, dtype=np.int64)
    xs = (ii % 1024 - 511.5) / 512.0
    noise = ((ii * 37) % 11) / 10.0 - 0.5
    preds = 2.0 * xs + 1.5
    ys = preds + 0.25 * noise
    return xs, ys, preds


def plot_distribution(ys):
    mean_y = float(ys.mean())
    std_y = float(ys.std())
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.hist(ys, bins=60, density=True, color=RED, alpha=0.6, edgecolor=BG, linewidth=0.35, zorder=2)
    ax.axvspan(mean_y - std_y, mean_y + std_y, color=RED, alpha=0.07, linewidth=0, zorder=1)
    ax.axvline(mean_y, color=CREAM, linewidth=1.7, label=f"mean = {mean_y:.4f}", zorder=3)
    ax.axvline(
        mean_y - std_y,
        color=PINK,
        linewidth=1.3,
        linestyle="--",
        label=f"mean +/- std ({std_y:.4f})",
        zorder=3,
    )
    ax.axvline(mean_y + std_y, color=PINK, linewidth=1.3, linestyle="--", zorder=3)
    ax.set_xlabel("target y")
    ax.set_ylabel("density")
    title_left(ax, "Distribution of targets y · 1,024,000 synthetic points")
    style_legend(ax, loc="upper right")
    style_axes(ax)
    save_figure(fig, FIG_DIR / "descriptive_stats_distribution.png")


def plot_prediction(ys, preds, mse_v, mae_v, r2_v):
    step = N // 1500
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.scatter(
        preds[::step],
        ys[::step],
        s=10,
        alpha=0.45,
        color=RED,
        edgecolors="none",
        label=f"sample (every {step}th point)",
        zorder=2,
    )
    low = float(ys.min()) - 0.2
    high = float(ys.max()) + 0.2
    ax.plot([low, high], [low, high], color=INK, linewidth=1.5, linestyle="--", label="perfect prediction (y = p)", zorder=3)
    ax.set_xlabel("prediction p")
    ax.set_ylabel("target y")
    title_left(ax, "Predictions vs targets · true model + deterministic noise")
    ax.text(
        0.02,
        0.97,
        f"MSE = {mse_v:.6f}\nMAE = {mae_v:.6f}\nR2 = {r2_v:.6f}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        color=TEXT,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": PANEL, "alpha": 0.92, "edgecolor": "#2c2926"},
    )
    style_legend(ax, loc="lower right")
    style_axes(ax)
    save_figure(fig, FIG_DIR / "descriptive_stats_prediction.png")


def plot_timing():
    plot_timing_chart(
        ROOT / "results/tmp/compare_descriptive_stats.json",
        FIG_DIR / "descriptive_stats_timing.png",
        "median time (ms, log scale)",
        "Descriptive statistics benchmark · median of {runs} runs",
    )


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    xs, ys, preds = make_data()
    mean_x = float(xs.mean())
    var_x = float(xs.var())
    std_x = float(xs.std())
    cov_xy = float(np.mean((xs - mean_x) * (ys - float(ys.mean()))))
    corr_xy = float(np.corrcoef(xs, ys)[0, 1])
    mse_v = float(np.mean((preds - ys) ** 2))
    mae_v = float(np.mean(np.abs(preds - ys)))
    ss_res = float(np.sum((preds - ys) ** 2))
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    r2_v = 1.0 - ss_res / ss_tot
    print(
        f"check: mean_x={mean_x!r} var_x={var_x!r} std_x={std_x!r} cov_xy={cov_xy!r} "
        f"corr_xy={corr_xy!r} mse={mse_v!r} mae={mae_v!r} r2={r2_v!r}"
    )
    assert abs(mean_x) < 1e-12 and abs(var_x - 0.33333301544189453) < 1e-12
    assert abs(corr_xy - 0.9976644530860537) < 1e-12 and abs(r2_v - 0.9953343609514451) < 1e-12
    plot_distribution(ys)
    plot_prediction(ys, preds, mse_v, mae_v, r2_v)
    plot_timing()
    for name in (
        "descriptive_stats_distribution.png",
        "descriptive_stats_prediction.png",
        "descriptive_stats_timing.png",
    ):
        path = FIG_DIR / name
        if path.exists():
            print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
