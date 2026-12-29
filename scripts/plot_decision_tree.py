"""Plots for the decision tree benchmark report.

The decision-boundary and depth charts are computed from the same dataset, CART Gini
criterion and tree limits as the benchmark. The timing chart reads
results/tmp/compare_decision_tree.json (written by scripts/compare.py).

Outputs (docs/results/figures/blood/):
  decision_tree_boundary.png  decision regions of the depth-6 tree on the diagonal dataset
  decision_tree_depth.png     training and holdout accuracy from max_depth 1 to 10
  decision_tree_timing.png    median fit time per implementation

Usage:
    python scripts/compare.py decision_tree --runs 20 --warmups 2
    python scripts/plot_decision_tree.py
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
N_TRAIN = 10000
N_TEST = 2500
MAX_DEPTH = 6
MIN_LEAF = 5
DEPTH_MAX = 10


def hash32(i):
    h0 = (i * 2654435761 + 1013904223) % 4294967296
    h1 = h0 ^ (h0 // 65536)
    h2 = (h1 * 1597334677 + 3812015801) % 4294967296
    return h2 ^ (h2 // 8192)


def make_points(start, n):
    points = []
    for k in range(n):
        i = start + k
        u1 = hash32(i) / 4294967296.0
        u2 = hash32(i + 100003) / 4294967296.0
        x1 = 6.0 * u1 - 3.0
        x2 = 6.0 * u2 - 3.0
        points.append((x1, x2, x1 + x2 > 0.0))
    return points


def ratio_less(a, b, c, d):
    while True:
        q1, r1 = divmod(a, b)
        q2, r2 = divmod(c, d)
        if q1 != q2:
            return q1 < q2
        if r1 == 0 or r2 == 0:
            return r1 == 0 and r2 != 0
        a, b, c, d = d, r2, b, r1


def build_node(data, indices, depth, max_depth, min_leaf):
    n = len(indices)
    total_true = sum(1 for i in indices if data[i][2])
    total_false = n - total_true
    majority = total_true * 2 > n
    if total_true == 0 or total_true == n or depth >= max_depth or n // 2 < min_leaf:
        return {"leaf": True, "label": majority, "samples": n}, 1, 1, 1
    best = None
    for feature in (0, 1):
        order = sorted(indices, key=lambda idx: (data[idx][feature], idx))
        t_left = 0
        f_left = 0
        pos = 0
        while pos < n:
            value = data[order[pos]][feature]
            j = pos
            while j < n and data[order[j]][feature] == value:
                if data[order[j]][2]:
                    t_left += 1
                else:
                    f_left += 1
                j += 1
            if j < n:
                next_value = data[order[j]][feature]
                n_left = t_left + f_left
                n_right = n - n_left
                if n_left >= min_leaf and n_right >= min_leaf:
                    t_right = total_true - t_left
                    f_right = total_false - f_left
                    num = t_left * f_left * n_right + t_right * f_right * n_left
                    den = n_left * n_right
                    if best is None or ratio_less(num, den, best[0], best[1]):
                        midpoint = 0.5 * value + 0.5 * next_value
                        threshold = midpoint if value < midpoint < next_value else value
                        best = (num, den, feature, threshold)
            pos = j
    if best is None:
        return {"leaf": True, "label": majority, "samples": n}, 1, 1, 1
    _, _, feature, threshold = best
    left_indices = [idx for idx in indices if data[idx][feature] <= threshold]
    right_indices = [idx for idx in indices if data[idx][feature] > threshold]
    if not left_indices or not right_indices or len(left_indices) == n:
        return {"leaf": True, "label": majority, "samples": n}, 1, 1, 1
    left, ln, ll, ld = build_node(data, left_indices, depth + 1, max_depth, min_leaf)
    right, rn, rl, rd = build_node(data, right_indices, depth + 1, max_depth, min_leaf)
    return {
        "leaf": False,
        "label": majority,
        "samples": n,
        "feature": feature,
        "threshold": threshold,
        "left": left,
        "right": right,
    }, 1 + ln + rn, ll + rl, 1 + max(ld, rd)


def fit_tree(data, max_depth, min_leaf):
    n = len(data)
    root, nodes, leaves, depth = build_node(data, list(range(n)), 1, max_depth, min_leaf)
    return {"root": root, "nodes": nodes, "leaves": leaves, "depth": depth}


def predict(node, sample):
    while not node["leaf"]:
        if sample[node["feature"]] <= node["threshold"]:
            node = node["left"]
        else:
            node = node["right"]
    return node["label"]


def accuracy(model, data):
    root = model["root"]
    return sum(1 for s in data if predict(root, s) == s[2]) / len(data)


def predict_grid(root, flat_x, flat_y):
    out = np.zeros(len(flat_x), dtype=bool)
    stack = [(root, np.arange(len(flat_x)))]
    while stack:
        node, idx = stack.pop()
        if len(idx) == 0:
            continue
        if node["leaf"]:
            out[idx] = node["label"]
            continue
        values = flat_x[idx] if node["feature"] == 0 else flat_y[idx]
        left_mask = values <= node["threshold"]
        stack.append((node["left"], idx[left_mask]))
        stack.append((node["right"], idx[~left_mask]))
    return out


def plot_boundary(train, model, test_acc):
    grid = np.linspace(-3.0, 3.0, 201)
    gx, gy = np.meshgrid(grid, grid)
    flat_x = gx.ravel()
    flat_y = gy.ravel()
    labels = predict_grid(model["root"], flat_x, flat_y)
    z = labels.reshape(gx.shape).astype(np.float64)

    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.contourf(gx, gy, z, levels=[-0.5, 0.5, 1.5], colors=["#101317", "#241216"], zorder=1)
    ax.contour(gx, gy, z, levels=[0.5], colors=[CREAM], linewidths=1.4, zorder=2)
    stride = 5
    xs = np.array([p[0] for p in train[::stride]])
    ys = np.array([p[1] for p in train[::stride]])
    ls = np.array([p[2] for p in train[::stride]], dtype=bool)
    ax.scatter(xs[~ls], ys[~ls], s=7, alpha=0.55, color=INK, edgecolors="none",
               label="class 0 (training sample)", zorder=3)
    ax.scatter(xs[ls], ys[ls], s=7, alpha=0.62, color=RED, edgecolors="none",
               label="class 1 (training sample)", zorder=3)
    ax.plot([-3.0, 3.0], [3.0, -3.0], color=STONE, linewidth=1.1, linestyle=(0, (4, 3)),
            label="true boundary x1 + x2 = 0", zorder=4)
    ax.plot([], [], color=CREAM, linewidth=1.4, label="CART decision boundary (depth 6)")
    ax.set_xlim(-3.0, 3.0)
    ax.set_ylim(-3.0, 3.0)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    title_left(ax, f"CART decision regions · depth 6 (min leaf 5, holdout {test_acc:.4f})")
    style_legend(ax, loc="upper left", fontsize=8.0)
    style_axes(ax)
    ax.grid(False)
    save_figure(fig, FIG_DIR / "decision_tree_boundary.png")


def plot_depth(train, test):
    depths = list(range(1, DEPTH_MAX + 1))
    train_accs = []
    test_accs = []
    nodes = []
    for depth in depths:
        m = fit_tree(train, depth, MIN_LEAF)
        train_accs.append(accuracy(m, train))
        test_accs.append(accuracy(m, test))
        nodes.append(m["nodes"])

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.fill_between(depths, test_accs, min(train_accs) - 0.03, color=RED, alpha=0.08, linewidth=0, zorder=1)
    ax.plot(depths, train_accs, color=INK, linewidth=1.9, marker="o", markersize=4.5,
            markerfacecolor=INK, markeredgecolor=BG, markeredgewidth=0.6,
            label="training accuracy (10,000 points)", zorder=3)
    ax.plot(depths, test_accs, color=RED, linewidth=2.4, marker="o", markersize=6,
            markerfacecolor=CREAM, markeredgecolor=BG, markeredgewidth=0.9,
            label="holdout accuracy (2,500 points)", zorder=4)
    for depth, value in zip(depths, test_accs):
        if depth in (1, 2, 4, 6, 8, 10):
            ax.annotate(f"{value:.4f}", (depth, value), textcoords="offset points",
                        xytext=(0, -15), ha="center", fontsize=8, color=TEXT)
    ax.annotate(
        f"benchmark depth 6: {nodes[5]} nodes\n{test_accs[5]:.4f} holdout accuracy",
        xy=(6, test_accs[5]),
        xytext=(6.35, 0.795),
        fontsize=8.5,
        color=TEXT,
        arrowprops=dict(arrowstyle="-", color=STONE, linewidth=0.9),
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#141416", edgecolor="#2c2926", linewidth=0.8),
    )
    ax.set_xticks(depths)
    ax.set_xlabel("max_depth (root is level 1)")
    ax.set_ylabel("accuracy")
    ax.set_ylim(min(train_accs) - 0.03, 1.015)
    title_left(ax, "CART accuracy by max_depth · min_samples_leaf 5", fontsize=11.5)
    style_legend(ax, loc="lower right")
    style_axes(ax)
    save_figure(fig, FIG_DIR / "decision_tree_depth.png")
    return depths, train_accs, test_accs, nodes


def plot_timing():
    plot_timing_chart(
        ROOT / "results/tmp/compare_decision_tree.json",
        FIG_DIR / "decision_tree_timing.png",
        "median fit time (ms, log scale)",
        "Decision tree benchmark · median of {runs} runs (fit only, 10,000 train points)",
    )


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    train = make_points(0, N_TRAIN)
    test = make_points(N_TRAIN, N_TEST)
    model = fit_tree(train, MAX_DEPTH, MIN_LEAF)
    train_acc = accuracy(model, train)
    test_acc = accuracy(model, test)
    root = model["root"]
    root_feature = 99 if root["leaf"] else root["feature"]
    root_threshold = 0.0 if root["leaf"] else root["threshold"]
    predicted_true = sum(1 for s in test if predict(root, s))
    print(
        f"check: nodes={model['nodes']} leaves={model['leaves']} depth={model['depth']} "
        f"root=({root_feature}, {root_threshold!r}) train={train_acc!r} "
        f"test={test_acc!r} predicted_true={predicted_true}"
    )
    assert model["nodes"] == 61 and model["leaves"] == 31 and model["depth"] == 6
    assert root_feature == 0 and abs(root_threshold - (-0.3175624399445951)) < 1e-12
    assert abs(train_acc - 0.9774) < 1e-12 and abs(test_acc - 0.9732) < 1e-12
    assert predicted_true == 1264
    depths, train_accs, test_accs, nodes = plot_depth(train, test)
    print("depth sweep:", [(d, round(t, 4), n) for d, t, n in zip(depths, test_accs, nodes)])
    assert abs(test_accs[0] - 0.4996) < 1e-12 and nodes[0] == 1
    assert nodes[-1] == 151 and abs(test_accs[-1] - 0.9892) < 1e-12
    plot_boundary(train, model, test_acc)
    plot_timing()
    for name in ("decision_tree_boundary.png", "decision_tree_depth.png", "decision_tree_timing.png"):
        path = FIG_DIR / name
        if path.exists():
            print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
