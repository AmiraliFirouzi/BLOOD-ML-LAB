"""Generate the supplementary figures for the peak track, Rust comparison, system
metrics, scaling study, and real-dataset study.

Peak-track and Rust rows live in the same `compare_<benchmark>.json` files as the core
rows. Run after the nine `scripts/compare.py` benchmarks, `scripts/system_metrics.py`,
`scripts/scaling_study.py`, and `scripts/real_data_study.py`:
    python scripts/plot_supplement.py
"""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import plot_style as st

ROOT = Path(__file__).resolve().parent.parent
TMP = ROOT / "results/tmp"
FIG_DIR = ROOT / "docs/results/figures/blood"

RUST = "#f0a35e"


def load(name):
    path = TMP / name
    if not path.exists():
        raise SystemExit(f"missing {path.relative_to(ROOT)}; run the producing script first")
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, name):
    fig.savefig(FIG_DIR / name, dpi=180, facecolor=st.BG, edgecolor=st.BG, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote docs/results/figures/blood/{name}")


def simple_label(label):
    if label.startswith("Blood"):
        return "Blood"
    if "NumPy peak" in label:
        return "NumPy peak"
    if "NumPy exact" in label:
        return "NumPy exact"
    if "Rust" in label:
        return "Rust"
    if "C peak" in label:
        return "C peak"
    if "C exact" in label:
        return "C exact"
    if label.startswith("C "):
        return "C"
    if "NumPy" in label:
        return "NumPy"
    if "Python + NumPy" in label:
        return "NumPy"
    if label.startswith("Python"):
        return "Python"
    return label


def bar_panels(fig_name, panels, colors, title):
    count = len(panels)
    fig, axes = plt.subplots(1, count, figsize=(4.2 * count, 4.4))
    if count == 1:
        axes = [axes]
    for ax, (panel_title, rows) in zip(axes, panels):
        labels = [simple_label(r["label"]) for r in rows]
        values = [r["median_ms"] for r in rows]
        y = np.arange(len(rows))
        ax.barh(y, values, color=[colors.get(l, st.STONE) for l in labels], height=0.62)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.set_xlabel("median time (ms, log scale)")
        st.title_left(ax, panel_title, fontsize=11)
        st.style_axes(ax, grid_axis="x")
        for yi, val in zip(y, values):
            ax.text(val * 1.12, yi, f"{val:.2f}" if val < 10 else f"{val:.1f}",
                    va="center", ha="left", color=st.TEXT, fontsize=8.5)
        ax.set_xlim(min(values) * 0.55, max(values) * 4.0)
    fig.suptitle(title, color=st.TEXT, fontsize=13, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, fig_name)


def select_rows(filename, tracks):
    data = load(filename)
    return [
        row for row in data["results"]
        if row.get("lang") != "python" and row.get("track", "exact") in tracks
    ]


def plot_peak():
    spec = [
        ("compare_k_nearest_neighbors.json", "k-NN (2,400 train / 600 queries)", ("exact", "peak")),
        ("compare_k_means.json", "k-Means (12,000 points, 36 iters)", ("exact", "peak")),
        ("compare_decision_tree.json", "CART (10,000 train, depth 6)", ("exact", "peak")),
    ]
    panels = []
    for filename, title, tracks in spec:
        rows = select_rows(filename, tracks)
        panels.append((title, rows))
    colors = {
        "Blood": st.RED,
        "C": st.INK,
        "C peak": st.INK,
        "NumPy": "#c9b37e",
        "NumPy peak": st.CREAM,
    }
    bar_panels("peak_track.png", panels, colors,
               "Exact-parity vs idiomatic/peak baselines (median fit time)")


def plot_rust():
    spec = [
        ("compare_k_means.json", "k-Means (12,000 points)"),
        ("compare_pca.json", "PCA (100,000 x 4)"),
        ("compare_mlp.json", "MLP (1,000 train, 300 epochs)"),
    ]
    panels = []
    for filename, title in spec:
        data = load(filename)
        rows = [row for row in data["results"] if row.get("lang") in ("blood", "c", "rust")]
        panels.append((title, rows))
    colors = {"Blood": st.RED, "C": st.INK, "Rust": RUST}
    bar_panels("rust_comparison.png", panels, colors,
               "Safe Rust vs C vs Blood (median fit time)")


def plot_system():
    data = load("system_metrics.json")
    workloads = ["k_means", "pca", "mlp"]
    colors = {"blood": st.RED, "c": st.INK, "rust": RUST}
    x = np.arange(len(workloads))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    ax = axes[0]
    langs = [l for l in ("blood", "c", "rust")
             if all(l in data["compile"][w] for w in workloads)]
    width = 0.8 / max(len(langs), 1)
    max_val = max(data["compile"][w][l]["median_ms"] for w in workloads for l in langs)
    for idx, lang in enumerate(langs):
        vals = [data["compile"][w][lang]["median_ms"] for w in workloads]
        positions = x + (idx - (len(langs) - 1) / 2.0) * width
        ax.bar(positions, vals, width, color=colors[lang], label=lang.capitalize())
        if lang == "blood":
            for xpos, val in zip(positions, vals):
                ax.text(xpos, val, "(warm cache)", ha="center", va="bottom",
                        fontsize=5.8, color=st.TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels(["k-means", "PCA", "MLP"])
    ax.set_ylabel(f"compile time (ms, warm cache, median of {data['runs']})")
    ax.set_ylim(0, max_val * 1.2)
    st.title_left(ax, "Compile time (warm cache)", fontsize=11)
    st.style_axes(ax)
    st.style_legend(ax, loc="upper right")

    ax = axes[1]
    rss_colors = {"blood": st.RED, "c": st.INK, "rust": RUST, "numpy": st.CREAM, "python": st.PINK}
    rss_langs = [l for l in ("blood", "c", "rust", "numpy", "python")
                 if all(l in data["peak_rss_mb"][w] for w in workloads)]
    width2 = 0.8 / max(len(rss_langs), 1)
    for idx, lang in enumerate(rss_langs):
        vals = [data["peak_rss_mb"][w][lang] for w in workloads]
        ax.bar(x + (idx - (len(rss_langs) - 1) / 2.0) * width2, vals, width2,
               color=rss_colors[lang], label=lang.capitalize())
    ax.set_xticks(x)
    ax.set_xticklabels(["k-means", "PCA", "MLP"])
    ax.set_ylabel("peak RSS (MB)")
    ax.set_yscale("log")
    ax.set_ylim(top=100)
    st.title_left(ax, "Peak resident set (process)", fontsize=11)
    st.style_axes(ax, grid_axis="y")
    st.style_legend(ax, loc="upper right", ncol=2, fontsize=7.5)
    fig.suptitle("System metrics: compile time and peak memory", color=st.TEXT,
                 fontsize=13, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "system_metrics.png")


def scaling_panel(ax, series, ylabel, title):
    for lang, rows in series.items():
        xs = [r[0] for r in rows]
        ys = [r[1] for r in rows]
        color = {"blood": st.RED, "c": st.INK, "numpy": st.CREAM}[lang]
        ax.plot(xs, ys, marker="o", markersize=4, color=color,
                label={"blood": "Blood", "c": "C", "numpy": "NumPy"}[lang])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("working-set parameter")
    ax.set_ylabel(ylabel)
    st.title_left(ax, title, fontsize=11)
    st.style_axes(ax)
    st.style_legend(ax, loc="upper left")


def plot_scaling():
    data = load("scaling.json")
    groups = {"knn": {}, "kmeans": {}, "pca_n": {}, "pca_d": {}}
    for scenario in data["scenarios"]:
        algo = scenario["algo"]
        size = scenario["size"]
        for lang, kv in scenario["runs"].items():
            groups[algo].setdefault(lang, []).append((size, kv["fit_ns"] / 1e6))

    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    scaling_panel(ax, groups["knn"], "query batch time (ms, log)",
                  "k-NN scaling: 200 queries, k = 5")
    # Approximate working-set cache markers (24 B/sample for Blood/C structs).
    for bytes_cap, label in ((512 * 1024, "L2 512 KB"), (8 * 1024 * 1024, "L3 8 MB")):
        n_mark = bytes_cap / 24.0
        ax.axvline(n_mark, color=st.MUTED, linestyle=":", linewidth=1.0)
        ax.text(n_mark * 1.08, ax.get_ylim()[0] * 1.5, label, color=st.MUTED,
                fontsize=8, rotation=90, va="bottom")
    save(fig, "scaling_knn.png")

    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    scaling_panel(ax, groups["kmeans"], "fit time (ms, log)",
                  "k-Means scaling: 2D, k = 6, up to 50 iterations")
    for bytes_cap, label in ((512 * 1024, "L2 512 KB"), (8 * 1024 * 1024, "L3 8 MB")):
        n_mark = bytes_cap / 16.0
        ax.axvline(n_mark, color=st.MUTED, linestyle=":", linewidth=1.0)
        ax.text(n_mark * 1.08, ax.get_ylim()[0] * 1.5, label, color=st.MUTED,
                fontsize=8, rotation=90, va="bottom")
    save(fig, "scaling_kmeans.png")

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3))
    scaling_panel(axes[0], groups["pca_n"], "fit time (ms, log)", "PCA vs n (d = 4, 2 components)")
    for bytes_cap, label in ((512 * 1024, "L2 512 KB"), (8 * 1024 * 1024, "L3 8 MB")):
        n_mark = bytes_cap / 32.0
        axes[0].axvline(n_mark, color=st.MUTED, linestyle=":", linewidth=1.0)
        axes[0].text(n_mark * 1.08, axes[0].get_ylim()[0] * 1.5, label,
                     color=st.MUTED, fontsize=8, rotation=90, va="bottom")
    scaling_panel(axes[1], groups["pca_d"], "fit time (ms, log)", "PCA vs feature dimension (n = 10,000)")
    axes[1].set_xlabel("number of features d")
    axes[0].set_xlabel("number of samples n")
    fig.tight_layout()
    save(fig, "scaling_pca.png")


def plot_real_data():
    data = load("real_data.json")
    models = [
        ("majority_accuracy", "Majority"),
        ("logistic_accuracy", "Logistic"),
        ("nb_accuracy", "Gaussian NB"),
        ("knn_accuracy", "k-NN (k=5)"),
        ("tree_accuracy", "CART (depth 5)"),
        ("mlp_accuracy", "MLP (8 hidden)"),
    ]
    names = [d["name"].upper() for d in data["datasets"]]
    x = np.arange(len(models))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    colors = [st.RED, st.CREAM]
    for idx, record in enumerate(data["datasets"]):
        repeated = record.get("repeated")
        if repeated:
            vals = [repeated[key]["mean"] for key, _ in models]
            lows = [repeated[key]["ci95_low"] for key, _ in models]
            highs = [repeated[key]["ci95_high"] for key, _ in models]
            yerr = [
                [max(0.0, v - lo) for v, lo in zip(vals, lows)],
                [max(0.0, hi - v) for v, hi in zip(vals, highs)],
            ]
            label = (f"{record['name'].upper()} ({len(record['seeded_runs'])} seeded "
                     f"stratified splits, mean ± 95% bootstrap CI)")
        else:
            vals = [record["blood"][key] for key, _ in models]
            yerr = None
            label = f"{record['name'].upper()} (systematic split)"
        ax.bar(x + (idx - 0.5) * width, vals, width, color=colors[idx % 2],
               yerr=yerr, capsize=2, error_kw={"ecolor": st.TEXT, "elinewidth": 1.0},
               label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in models], fontsize=9)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("holdout accuracy (2 PCA components)")
    st.title_left(ax, "Real tabular datasets: two-PC pipeline pilot across seeded splits",
                  fontsize=11.5)
    st.style_axes(ax, grid_axis="y")
    st.style_legend(ax, loc="upper left")
    save(fig, "real_data_accuracy.png")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_peak()
    plot_rust()
    plot_system()
    plot_scaling()
    plot_real_data()


if __name__ == "__main__":
    main()
