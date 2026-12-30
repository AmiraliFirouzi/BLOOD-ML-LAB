"""Plot the Linux 20-run supplementary summary from downloaded workflow artifacts.

Expects the `linux-full-benchmarks` artifact extracted under
`results/tmp/linux_artifact/` (or pass `--input-dir`). Writes
`docs/results/figures/blood/linux_summary.png` with each core implementation's
median normalized by the fastest core median for that benchmark.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import plot_style as st

ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS = [
    ("linear_regression", "Linear regression"),
    ("descriptive_stats", "Descriptive stats"),
    ("logistic_regression", "Logistic regression"),
    ("k_nearest_neighbors", "k-NN"),
    ("k_means", "k-Means"),
    ("decision_tree", "Decision tree"),
    ("naive_bayes", "Naive Bayes"),
    ("pca", "PCA"),
    ("mlp", "MLP"),
]
LANGS = [("blood", "Blood", st.RED), ("c", "C", st.INK),
         ("numpy", "NumPy", st.CREAM), ("python", "Python", st.PINK)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", default=str(ROOT / "results/tmp/linux_artifact"))
    parser.add_argument(
        "--out",
        default=str(ROOT / "docs/results/figures/blood/linux_summary.png"),
    )
    args = parser.parse_args()
    input_dir = Path(args.input_dir)
    if not input_dir.is_absolute():
        input_dir = ROOT / input_dir
    rows = []
    for name, title in BENCHMARKS:
        path = input_dir / f"compare_{name}.json"
        if not path.exists():
            raise SystemExit(f"missing {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        core = [r for r in data["results"] if r.get("core", True)]
        fastest = min(r["median_ms"] for r in core)
        by_lang = {r["lang"]: r for r in core}
        rows.append((title, {lang: by_lang[lang]["median_ms"] / fastest for lang, _, _ in LANGS}))

    fig, ax = st.plt.subplots(figsize=(8.6, 5.2))
    n = len(rows)
    height = 0.19
    y = np.arange(n)
    for idx, (lang, label, color) in enumerate(LANGS):
        vals = [row[1][lang] for row in rows]
        offset = (idx - 1.5) * height
        ax.barh(y + offset, vals, height=height, color=color, label=label)
    ax.set_yticks(y)
    ax.set_yticklabels([row[0] for row in rows])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("median time / fastest core median (log scale; 1.0 = fastest)")
    st.title_left(ax, "Linux supplementary 20-run session (core rows)")
    st.style_axes(ax, grid_axis="x")
    st.style_legend(ax, loc="lower right")
    st.save_figure(fig, Path(args.out))
    print(f"wrote {Path(args.out).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
