"""Plots for the descriptive-statistics and regression-metrics benchmark report.

The distribution and prediction charts are computed from the same dataset and formulas as
the benchmark. The timing chart reads results/tmp/compare_descriptive_stats.json
(written by scripts/compare.py).

Outputs (docs/results/figures/):
  descriptive_stats_distribution.png  histogram of targets with mean and +/- 1 sigma lines
  descriptive_stats_prediction.png    predictions vs targets with the identity line
  descriptive_stats_timing.png        median time per implementation

Usage:
    python scripts/compare.py descriptive_stats --runs 5
    python scripts/plot_descriptive_stats.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs/results/figures"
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
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
    ax.hist(ys, bins=60, density=True, color="#4c72b0", alpha=0.75, edgecolor="white", linewidth=0.4)
    ax.axvline(mean_y, color="#222222", linewidth=1.6, label=f"mean = {mean_y:.4f}")
    ax.axvline(mean_y - std_y, color="#d1495b", linewidth=1.3, linestyle="--", label=f"mean +/- std ({std_y:.4f})")
    ax.axvline(mean_y + std_y, color="#d1495b", linewidth=1.3, linestyle="--")
    ax.set_xlabel("target y")
    ax.set_ylabel("density")
    ax.set_title("Distribution of targets y (1,024,000 synthetic points)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "descriptive_stats_distribution.png")
    plt.close(fig)


def plot_prediction(ys, preds, mse_v, mae_v, r2_v):
    step = N // 1500
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
    ax.scatter(preds[::step], ys[::step], s=9, alpha=0.5, color="#4c72b0", label=f"sample (every {step}th point)")
    low = float(ys.min()) - 0.2
    high = float(ys.max()) + 0.2
    ax.plot([low, high], [low, high], color="#222222", linewidth=1.5, label="perfect prediction (y = p)")
    ax.set_xlabel("prediction p")
    ax.set_ylabel("target y")
    ax.set_title("Predictions vs targets (true model + deterministic noise)")
    ax.text(
        0.02,
        0.97,
        f"MSE = {mse_v:.6f}\nMAE = {mae_v:.6f}\nR2 = {r2_v:.6f}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85, "edgecolor": "#bbbbbb"},
    )
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "descriptive_stats_prediction.png")
    plt.close(fig)


def plot_timing():
    src = ROOT / "results/tmp/compare_descriptive_stats.json"
    if not src.exists():
        print(f"skip timing chart: {src} not found (run scripts/compare.py descriptive_stats first)")
        return
    data = json.loads(src.read_text(encoding="utf-8"))
    rows = sorted(data["results"], key=lambda r: r["median_ms"])
    labels = [r["label"] for r in rows]
    medians = [r["median_ms"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=120)
    bars = ax.barh(labels, medians, color="#4c72b0")
    ax.set_xscale("log")
    ax.set_xlabel("median time (ms, log scale)")
    ax.set_title(f"Descriptive statistics benchmark: median of {data['runs']} runs")
    for bar, value in zip(bars, medians):
        ax.text(value * 1.12, bar.get_y() + bar.get_height() / 2, f"{value:.1f} ms", va="center", fontsize=8)
    ax.set_xlim(right=max(medians) * 3.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "descriptive_stats_timing.png")
    plt.close(fig)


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
