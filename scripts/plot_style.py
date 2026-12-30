"""Shared Blood-themed styling for the matplotlib report figures.

The palette follows the Blood language's dark visual identity: near-black canvas,
fine charcoal grid, off-white text and a blood-red accent (matching Theme.blood()
and the repository banner). Importing this module configures matplotlib; the
helpers below keep titles, axes, legends and timing bars consistent across the
nine plot scripts.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG = "#090909"
PANEL = "#0e0f11"
GRID = "#23211e"
GRID_MINOR = "#181715"
AXIS = "#4a4640"
TEXT = "#e8e6e1"
MUTED = "#9c9891"
RED = "#ff4057"
PINK = "#ff8fb1"
CREAM = "#ffe6a3"
INK = "#e3e1dd"
STONE = "#a2a2a2"
CORAL = "#e84c61"

LANGUAGE_COLORS = {
    "Blood": RED,
    "C": INK,
    "NumPy": CREAM,
    "Python": PINK,
}
CLUSTER_COLORS = [RED, PINK, CREAM, INK, STONE, CORAL]

plt.rcParams.update(
    {
        "figure.facecolor": BG,
        "savefig.facecolor": BG,
        "savefig.edgecolor": BG,
        "axes.facecolor": BG,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.9,
        "axes.labelcolor": MUTED,
        "axes.labelsize": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlecolor": TEXT,
        "axes.titlepad": 14,
        "axes.grid": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.alpha": 1.0,
        "text.color": TEXT,
        "font.family": "DejaVu Sans",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.minor.size": 2,
        "ytick.minor.size": 2,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "legend.facecolor": PANEL,
        "legend.edgecolor": "#2c2926",
        "legend.framealpha": 0.96,
        "legend.labelcolor": TEXT,
        "legend.fontsize": 8.5,
        "legend.borderpad": 0.6,
        "legend.labelspacing": 0.4,
        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
        "lines.dash_capstyle": "round",
        "axes.unicode_minus": True,
    }
)


def language_color(label):
    """Color for a benchmark implementation label (matches hemocharts palette)."""
    if label.startswith("Blood"):
        return RED
    if label.startswith("C "):
        return INK
    if "NumPy" in label:
        return CREAM
    return PINK


def style_axes(ax, grid_axis="both"):
    """Apply consistent blood-theme axes styling; call after setting labels/limits."""
    ax.set_axisbelow(True)
    ax.grid(True, which="major", axis=grid_axis, color=GRID, linewidth=0.8)
    ax.grid(True, which="minor", axis=grid_axis, color=GRID_MINOR, linewidth=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.9)
    ax.tick_params(colors=MUTED, which="both", length=3)
    return ax


def title_left(ax, text, fontsize=12):
    ax.set_title(text, loc="left", color=TEXT, fontweight="bold", fontsize=fontsize, pad=14)


def style_legend(ax, **kwargs):
    opts = dict(frameon=True, facecolor=PANEL, edgecolor="#2c2926", labelcolor=TEXT, fontsize=8.5)
    opts.update(kwargs)
    legend = ax.legend(**opts)
    legend.get_frame().set_linewidth(0.8)
    return legend


def save_figure(fig, path, dpi=130, bbox_inches=None):
    fig.tight_layout()
    kwargs = dict(dpi=dpi, facecolor=BG)
    if bbox_inches is not None:
        kwargs["bbox_inches"] = bbox_inches
    fig.savefig(path, **kwargs)
    plt.close(fig)


def plot_timing_chart(src, out_path, xlabel, title_template):
    """Draw the median-time horizontal bar chart from a compare_*.json file.

    `title_template` is formatted with `runs=<number of runs>`.
    """
    if not src.exists():
        print(f"skip timing chart: {src} not found")
        return False
    data = json.loads(src.read_text(encoding="utf-8"))
    title = title_template.format(runs=data["runs"])
    rows = sorted(
        (r for r in data["results"] if r.get("core", True)),
        key=lambda r: r["median_ms"],
    )
    labels = [r["label"] for r in rows]
    medians = [r["median_ms"] for r in rows]
    colors = [language_color(label) for label in labels]
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    bars = ax.barh(labels, medians, color=colors, height=0.52, edgecolor="none", zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    title_left(ax, title)
    for bar, value in zip(bars, medians):
        ax.text(
            value * 1.14,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f} ms",
            va="center",
            color=TEXT,
            fontsize=8.5,
        )
    ax.set_xlim(left=min(medians) * 0.55, right=max(medians) * 3.1)
    style_axes(ax, grid_axis="x")
    ax.grid(False, axis="y", which="both")
    save_figure(fig, out_path)
    return True
