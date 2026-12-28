"""Plots for the binary logistic-regression benchmark report.

The decision-boundary and loss charts are computed from the same dataset and update rule
as the benchmark. The timing chart reads results/tmp/compare_logistic_regression.json
(written by scripts/compare.py).

Outputs (docs/results/figures/):
  logistic_regression_boundary.png  two classes and the fitted decision boundary
  logistic_regression_loss.png      average cross-entropy loss per epoch
  logistic_regression_timing.png    median fit time per implementation

Usage:
    python scripts/compare.py logistic_regression --runs 5
    python scripts/plot_logistic_regression.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs/results/figures"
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
    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=120)
    ax.scatter(x1[idx][~label[idx]], x2[idx][~label[idx]], s=8, alpha=0.45, color="#4c72b0", label="class 0 (label = false)")
    ax.scatter(x1[idx][label[idx]], x2[idx][label[idx]], s=8, alpha=0.45, color="#d1495b", label="class 1 (label = true)")
    grid = np.array([-2.0, 2.0])
    boundary = -(w1 * grid + b) / w2
    ax.plot(grid, boundary, color="#222222", linewidth=1.8, label="decision boundary (z = 0)")
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-2.0, 2.0)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title(f"Logistic regression decision boundary (training accuracy = {acc:.4f})")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "logistic_regression_boundary.png")
    plt.close(fig)


def plot_loss(history, final_loss):
    epochs = np.arange(1, len(history) + 1)
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
    ax.semilogy(epochs, history, color="#2a9d8f", linewidth=1.8, label="average cross-entropy before each update")
    ax.semilogy(epochs[-1], final_loss, marker="o", color="#d1495b", label=f"final loss = {final_loss:.4f}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("average binary cross-entropy (log scale)")
    ax.set_title("Full-batch gradient descent: training loss per epoch (20k points, lr = 0.5)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "logistic_regression_loss.png")
    plt.close(fig)


def plot_timing():
    src = ROOT / "results/tmp/compare_logistic_regression.json"
    if not src.exists():
        print(f"skip timing chart: {src} not found (run scripts/compare.py logistic_regression first)")
        return
    data = json.loads(src.read_text(encoding="utf-8"))
    rows = sorted(data["results"], key=lambda r: r["median_ms"])
    labels = [r["label"] for r in rows]
    medians = [r["median_ms"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=120)
    bars = ax.barh(labels, medians, color="#4c72b0")
    ax.set_xscale("log")
    ax.set_xlabel("median fit time (ms, log scale)")
    ax.set_title(f"Logistic regression benchmark: median of {data['runs']} runs (fit only)")
    for bar, value in zip(bars, medians):
        ax.text(value * 1.12, bar.get_y() + bar.get_height() / 2, f"{value:.1f} ms", va="center", fontsize=8)
    ax.set_xlim(right=max(medians) * 3.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "logistic_regression_timing.png")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    x1, x2, label = make_data()
    y_float = label.astype(np.float64)
    w1, w2, b, history = fit_with_history(x1, x2, label)
    final_loss = log_loss(x1, x2, y_float, label, w1, w2, b)
    acc = float(np.mean((sigmoid(w1 * x1 + w2 * x2 + b) >= 0.5) == label))
    print(f"check: w1={w1!r} w2={w2!r} b={b!r} log_loss={final_loss!r} accuracy={acc!r}")
    assert abs(w1 - 2.61303946021486) < 1e-9 and abs(w2 - 2.6149071173912537) < 1e-9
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
