"""Collect cross-language histories, sweeps and timing data, then write chart input files.

Runs the four implementations of linear regression, logistic regression, and MLP in
`--history` mode (loss at epochs 0..E, before each update and after the last one), k-means
and k-medoids in `--history` mode (inertia at iterations 1..T), the four k-NN
implementations in `--sweep` mode (odd k from 1 to 29), the four decision tree
implementations in `--sweep` mode (max_depth 1..10), the four Gaussian naive Bayes
implementations in `--sweep` mode (ten variance floors), the four PCA implementations in
`--sweep` mode (components 1..4), and reads the JSON files written by `scripts/compare.py`
(which must have been run for all ten benchmarks first). Only the four core language rows
are used for charts; peak-track and Rust rows in the same JSON are ignored here.

Checks numerical parity at every epoch/k and writes:

  results/tmp/chart_data/<name>_history_<lang>.txt  loss per line (epochs 0..E; k-means/k-medoids 1..T)
  results/tmp/chart_data/<name>_parity.txt          max relative spread across languages, scaled
                                                    (linear: x 1e12, logistic: x 1e16, MLP: x 1e16, k-means/k-medoids: x 1e12)
  results/tmp/chart_data/k_sweep_<lang>.txt         `k,accuracy` per line
  results/tmp/chart_data/decision_tree_sweep_<lang>.txt
                                                    `depth,test_accuracy` per line
  results/tmp/chart_data/naive_bayes_sweep_<lang>.txt
                                                    `floor,test_log_loss` per line
  results/tmp/chart_data/pca_sweep_<lang>.txt       `components,cumulative_explained_variance` per line
  results/tmp/chart_data/runtime_<name>.txt         `label,min,q1,median,q3,max[,outliers]`
                                                    for timed samples divided by the median
  results/tmp/chart_data/summary_<lang>.txt         ten slowdowns (linear, stats, logistic, k-NN, k-means, k-medoids, tree, Bayes, PCA, MLP)
  results/tmp/chart_checks.json                     summary of every check

Language order in every file and chart: blood, c, numpy, python. Short labels: Blood, C,
NumPy, Python. The charts package (`charts/main.blood`, rendered with hemocharts) reads these
files and writes PNGs into docs/results/figures/blood/.

Usage:
    python scripts/compare.py linear_regression --runs 20 --warmups 2
    python scripts/compare.py descriptive_stats --runs 20 --warmups 2
    python scripts/compare.py logistic_regression --runs 20 --warmups 2
    python scripts/compare.py k_nearest_neighbors --runs 20 --warmups 2
    python scripts/compare.py k_means --runs 20 --warmups 2
    python scripts/compare.py k_medoids --runs 20 --warmups 2
    python scripts/compare.py decision_tree --runs 20 --warmups 2
    python scripts/compare.py naive_bayes --runs 20 --warmups 2
    python scripts/compare.py pca --runs 20 --warmups 2
    python scripts/compare.py mlp --runs 20 --warmups 2
    python scripts/prepare_chart_data.py
    blood run charts.main
"""

import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

from compare import values_agree

ROOT = Path(__file__).resolve().parent.parent
TMP = ROOT / "results/tmp"
CHART_DIR = TMP / "chart_data"
EXE = ".exe" if os.name == "nt" else ""

LANGS = ["blood", "c", "numpy", "python"]
SHORT = {"blood": "Blood", "c": "C", "numpy": "NumPy", "python": "Python"}
BENCHMARKS = ["linear_regression", "descriptive_stats", "logistic_regression", "k_nearest_neighbors", "k_means", "k_medoids", "decision_tree", "naive_bayes", "pca", "mlp"]
HISTORY = {
    "linear_regression": {"epochs": 200, "compare_field": "mse", "scale": 1e12},
    "logistic_regression": {"epochs": 100, "compare_field": "log_loss", "scale": 1e16},
    "mlp": {"epochs": 300, "compare_field": "train_loss", "scale": 1e16},
}
K_MAX = 29


def commands(name):
    return {
        "blood": [str(TMP / f"{name}_blood{EXE}")],
        "c": [str(TMP / f"{name}_c{EXE}")],
        "numpy": [sys.executable, str(ROOT / "benchmarks/python" / f"{name}_numpy.py")],
        "python": [sys.executable, str(ROOT / "benchmarks/python" / f"{name}.py")],
    }


def run_lines(cmd, flag):
    proc = subprocess.run(cmd + [flag], cwd=ROOT, capture_output=True, text=True, check=True)
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def parse_number(text, context):
    value = float(text)
    if not math.isfinite(value):
        raise SystemExit(f"{context}: non-finite numeric value {text!r}")
    return value


def lang_from_label(label):
    if label.startswith("Blood"):
        return "blood"
    if label.startswith("C "):
        return "c"
    if "NumPy" in label:
        return "numpy"
    if label.startswith("Python"):
        return "python"
    raise ValueError(f"unrecognised implementation label: {label!r}")


def load_compare(name):
    path = TMP / f"compare_{name}.json"
    if not path.exists():
        raise SystemExit(f"missing {path.relative_to(ROOT)}; run scripts/compare.py {name} first")
    data = json.loads(path.read_text(encoding="utf-8"))
    by_lang = {}
    for row in data["results"]:
        if not row.get("core", True):
            continue
        lang = row.get("lang") or lang_from_label(row["label"])
        by_lang[lang] = row
    if sorted(by_lang) != sorted(LANGS):
        raise SystemExit(f"{path}: expected implementations {LANGS}, found {sorted(by_lang)}")
    for lang in LANGS:
        if "samples_ms" not in by_lang[lang]:
            raise SystemExit(
                f"{path.relative_to(ROOT)} has no samples_ms for {lang}; rerun scripts/compare.py {name}"
            )
    return data, by_lang


def percentile(sorted_values, q):
    """Linear-interpolation percentile (same definition as numpy.percentile's default)."""
    n = len(sorted_values)
    pos = (n - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def box_stats(values):
    s = sorted(values)
    q1 = percentile(s, 0.25)
    med = statistics.median(s)
    q3 = percentile(s, 0.75)
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    inside = [v for v in s if low <= v <= high]
    outliers = [v for v in s if v < low or v > high]
    return min(inside) if inside else s[0], q1, med, q3, max(inside) if inside else s[-1], outliers


def collect_history(name):
    spec = HISTORY[name]
    epochs = spec["epochs"]
    histories = {}
    for lang in LANGS:
        rows = run_lines(commands(name)[lang], "--history")
        parsed = []
        for row in rows:
            parts = row.split(",")
            if len(parts) != 2:
                raise SystemExit(f"{name}/{lang}: bad history row {row!r}")
            parsed.append((int(parts[0]), parse_number(parts[1], f"{name}/{lang}")))
        if [e for e, _ in parsed] != list(range(epochs + 1)):
            raise SystemExit(f"{name}/{lang}: expected epochs 0..{epochs}, got {len(parsed)} rows")
        histories[lang] = [loss for _, loss in parsed]

    _, by_lang = load_compare(name)
    final_reference = float(by_lang["blood"]["values"][spec["compare_field"]])
    final_values = [final_reference] + [histories[lang][-1] for lang in LANGS]
    final_spread = max(final_values) - min(final_values)
    if not values_agree(final_values):
        raise SystemExit(f"{name}: final history loss differs from benchmark by {final_spread:.3g}")

    spreads = []
    rel_spreads = []
    for i in range(epochs + 1):
        vals = [histories[lang][i] for lang in LANGS]
        hi = max(vals)
        lo = min(vals)
        spread = hi - lo
        spreads.append(spread)
        rel_spreads.append(spread / hi if hi > 0.0 else 0.0)

    max_abs = max(spreads)
    max_abs_epoch = spreads.index(max_abs)
    max_rel = max(rel_spreads)
    max_rel_epoch = rel_spreads.index(max_rel)
    if not all(values_agree([histories[lang][i] for lang in LANGS]) for i in range(epochs + 1)):
        raise SystemExit(f"{name}: history parity failed at epoch {max_abs_epoch} (combined tolerance)")

    for lang in LANGS:
        lines = "\n".join(repr(v) for v in histories[lang]) + "\n"
        (CHART_DIR / f"{name}_history_{lang}.txt").write_text(lines, encoding="utf-8")
    scaled = "\n".join(repr(v * spec["scale"]) for v in rel_spreads) + "\n"
    (CHART_DIR / f"{name}_parity.txt").write_text(scaled, encoding="utf-8")

    print(
        f"{name}: {epochs + 1} epochs, max abs spread {max_abs:.3e} (epoch {max_abs_epoch}), "
        f"max rel spread {max_rel:.3e} (epoch {max_rel_epoch})"
    )
    return {
        "epochs": epochs,
        "points": epochs + 1,
        "final_reference": final_reference,
        "final_spread": final_spread,
        "final_values": {lang: histories[lang][-1] for lang in LANGS},
        "first_values": {lang: histories[lang][0] for lang in LANGS},
        "max_abs_spread": max_abs,
        "max_abs_spread_epoch": max_abs_epoch,
        "max_rel_spread": max_rel,
        "max_rel_spread_epoch": max_rel_epoch,
        "nonzero_spread_epochs": sum(1 for s in spreads if s > 0.0),
        "parity_scale": spec["scale"],
        "parity_metric": "max_relative_spread",
    }


def collect_clustering_history(name):
    histories = {}
    for lang in LANGS:
        parsed = []
        for row in run_lines(commands(name)[lang], "--history"):
            parts = row.split(",")
            if len(parts) != 2:
                raise SystemExit(f"{name}/{lang}: bad history row {row!r}")
            parsed.append((int(parts[0]), parse_number(parts[1], f"{name}/{lang}")))
        if [e for e, _ in parsed] != list(range(1, len(parsed) + 1)):
            raise SystemExit(f"{name}/{lang}: expected iterations 1..T, got {len(parsed)} rows")
        histories[lang] = [loss for _, loss in parsed]

    lengths = {lang: len(histories[lang]) for lang in LANGS}
    if len(set(lengths.values())) != 1:
        raise SystemExit(f"{name}: iteration counts differ across languages: {lengths}")

    _, by_lang = load_compare(name)
    final_reference = float(by_lang["blood"]["values"]["inertia"])
    final_values = [final_reference] + [histories[lang][-1] for lang in LANGS]
    final_spread = max(final_values) - min(final_values)
    if not values_agree(final_values):
        raise SystemExit(f"{name}: final inertia differs from benchmark by {final_spread:.3g}")
    for lang in LANGS:
        if int(by_lang[lang]["values"]["iterations"]) != len(histories[lang]):
            raise SystemExit(f"{name}/{lang}: history length does not match benchmark iterations")

    spreads = []
    rel_spreads = []
    for i in range(len(histories["blood"])):
        vals = [histories[lang][i] for lang in LANGS]
        hi = max(vals)
        lo = min(vals)
        spread = hi - lo
        spreads.append(spread)
        rel_spreads.append(spread / hi if hi > 0.0 else 0.0)

    max_abs = max(spreads)
    max_abs_index = spreads.index(max_abs)
    max_rel = max(rel_spreads)
    max_rel_index = rel_spreads.index(max_rel)
    if not all(values_agree([histories[lang][i] for lang in LANGS]) for i in range(len(spreads))):
        raise SystemExit(f"{name}: history parity failed at iteration {max_abs_index + 1} (combined tolerance)")

    for lang in LANGS:
        lines = "\n".join(repr(v) for v in histories[lang]) + "\n"
        (CHART_DIR / f"{name}_history_{lang}.txt").write_text(lines, encoding="utf-8")
    scaled = "\n".join(repr(v * 1e12) for v in rel_spreads) + "\n"
    (CHART_DIR / f"{name}_parity.txt").write_text(scaled, encoding="utf-8")

    print(
        f"{name}: {len(spreads)} iterations, max abs spread {max_abs:.3e} "
        f"(iteration {max_abs_index + 1}), max rel spread {max_rel:.3e}"
    )
    return {
        "iterations": len(spreads),
        "final_reference": final_reference,
        "final_spread": final_spread,
        "final_values": {lang: histories[lang][-1] for lang in LANGS},
        "first_values": {lang: histories[lang][0] for lang in LANGS},
        "max_abs_spread": max_abs,
        "max_abs_spread_iteration": max_abs_index + 1,
        "max_rel_spread": max_rel,
        "max_rel_spread_iteration": max_rel_index + 1,
        "nonzero_spread_iterations": sum(1 for s in spreads if s > 0.0),
        "parity_scale": 1e12,
        "parity_metric": "max_relative_spread",
    }


def collect_sweep():
    name = "k_nearest_neighbors"
    rows = {}
    for lang in LANGS:
        parsed = []
        for row in run_lines(commands(name)[lang], "--sweep"):
            parts = row.split(",")
            if len(parts) != 3:
                raise SystemExit(f"{name}/{lang}: bad sweep row {row!r}")
            parsed.append((int(parts[0]), parse_number(parts[1], f"{name}/{lang}"), int(parts[2])))
        expected_ks = list(range(1, K_MAX + 1, 2))
        if [k for k, _, _ in parsed] != expected_ks:
            raise SystemExit(f"{name}/{lang}: expected k={expected_ks}, got {[k for k, _, _ in parsed]}")
        rows[lang] = parsed

    max_acc_spread = 0.0
    for i in range(len(rows["blood"])):
        accs = [rows[lang][i][1] for lang in LANGS]
        preds = [rows[lang][i][2] for lang in LANGS]
        if len(set(preds)) != 1:
            raise SystemExit(f"{name}: predicted_true differs at k={rows['blood'][i][0]}: {preds}")
        max_acc_spread = max(max_acc_spread, max(accs) - min(accs))
        if not values_agree(accs):
            raise SystemExit(f"{name}: accuracy differs across languages by {max_acc_spread:.3g}")

    for lang in LANGS:
        lines = "\n".join(f"{k},{acc!r}" for k, acc, _ in rows[lang]) + "\n"
        (CHART_DIR / f"k_sweep_{lang}.txt").write_text(lines, encoding="utf-8")

    ks = [k for k, _, _ in rows["blood"]]
    accs = [acc for _, acc, _ in rows["blood"]]
    positives = [pos for _, _, pos in rows["blood"]]
    print(f"k-NN sweep: k={ks[0]}..{ks[-1]}, accuracy range {min(accs):.4f}..{max(accs):.4f}, spread {max_acc_spread:.3g}")
    return {
        "k_values": ks,
        "accuracies": accs,
        "predicted_true": positives,
        "max_accuracy_spread": max_acc_spread,
        "max_predicted_true_spread": 0,
    }


def collect_decision_tree_sweep():
    name = "decision_tree"
    rows = {}
    for lang in LANGS:
        parsed = []
        for row in run_lines(commands(name)[lang], "--sweep"):
            parts = row.split(",")
            if len(parts) != 5:
                raise SystemExit(f"{name}/{lang}: bad sweep row {row!r}")
            parsed.append((int(parts[0]), parse_number(parts[1], f"{name}/{lang}"),
                           parse_number(parts[2], f"{name}/{lang}"), int(parts[3]), int(parts[4])))
        expected_depths = list(range(1, 11))
        if [p[0] for p in parsed] != expected_depths:
            raise SystemExit(f"{name}/{lang}: expected depths {expected_depths}, got {[p[0] for p in parsed]}")
        rows[lang] = parsed

    max_train_spread = 0.0
    max_test_spread = 0.0
    for i in range(len(rows["blood"])):
        train_accs = [rows[lang][i][1] for lang in LANGS]
        test_accs = [rows[lang][i][2] for lang in LANGS]
        train_spread = max(train_accs) - min(train_accs)
        test_spread = max(test_accs) - min(test_accs)
        if not values_agree(train_accs) or not values_agree(test_accs):
            raise SystemExit(f"{name}: accuracy spread at depth {rows['blood'][i][0]}: {train_spread:.3g}, {test_spread:.3g}")
        max_train_spread = max(max_train_spread, train_spread)
        max_test_spread = max(max_test_spread, test_spread)
        for col, label in ((3, "nodes"), (4, "leaves")):
            vals = [rows[lang][i][col] for lang in LANGS]
            if len(set(vals)) != 1:
                raise SystemExit(f"{name}: {label} differs at depth {rows['blood'][i][0]}: {vals}")

    for lang in LANGS:
        lines = "\n".join(f"{depth},{test_acc!r}" for depth, _, test_acc, _, _ in rows[lang]) + "\n"
        (CHART_DIR / f"{name}_sweep_{lang}.txt").write_text(lines, encoding="utf-8")

    depths = [p[0] for p in rows["blood"]]
    train_accs = [p[1] for p in rows["blood"]]
    test_accs = [p[2] for p in rows["blood"]]
    nodes = [p[3] for p in rows["blood"]]
    leaves = [p[4] for p in rows["blood"]]
    print(
        f"decision tree sweep: depth {depths[0]}..{depths[-1]}, test accuracy "
        f"{min(test_accs):.4f}..{max(test_accs):.4f}, max spread {max_train_spread:.3g}/{max_test_spread:.3g}"
    )
    return {
        "depths": depths,
        "train_accuracies": train_accs,
        "test_accuracies": test_accs,
        "nodes": nodes,
        "leaves": leaves,
        "max_train_accuracy_spread": max_train_spread,
        "max_test_accuracy_spread": max_test_spread,
        "nodes_spread": 0,
        "leaves_spread": 0,
    }


def collect_naive_bayes_sweep():
    name = "naive_bayes"
    rows = {}
    expected_floors = [0.25, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0, 64.0]
    for lang in LANGS:
        parsed = []
        for row in run_lines(commands(name)[lang], "--sweep"):
            parts = row.split(",")
            if len(parts) != 5:
                raise SystemExit(f"{name}/{lang}: bad sweep row {row!r}")
            parsed.append((parse_number(parts[0], f"{name}/{lang}"),
                           parse_number(parts[1], f"{name}/{lang}"),
                           parse_number(parts[2], f"{name}/{lang}"),
                           parse_number(parts[3], f"{name}/{lang}"), int(parts[4])))
        if [p[0] for p in parsed] != expected_floors:
            raise SystemExit(f"{name}/{lang}: expected floors {expected_floors}, got {[p[0] for p in parsed]}")
        rows[lang] = parsed

    max_train_spread = 0.0
    max_test_spread = 0.0
    max_loss_spread = 0.0
    for i in range(len(rows["blood"])):
        for col, label in ((1, "train_accuracy"), (2, "test_accuracy"), (3, "test_log_loss")):
            vals = [rows[lang][i][col] for lang in LANGS]
            spread = max(vals) - min(vals)
            if not values_agree(vals):
                raise SystemExit(
                    f"{name}: {label} spread at floor {expected_floors[i]}: {spread:.3g}"
                )
            if col == 1:
                max_train_spread = max(max_train_spread, spread)
            elif col == 2:
                max_test_spread = max(max_test_spread, spread)
            else:
                max_loss_spread = max(max_loss_spread, spread)
        positives = [rows[lang][i][4] for lang in LANGS]
        if len(set(positives)) != 1:
            raise SystemExit(f"{name}: predicted_true differs at floor {expected_floors[i]}: {positives}")

    for lang in LANGS:
        lines = "\n".join(f"{floor!r},{loss!r}" for floor, _, _, loss, _ in rows[lang]) + "\n"
        (CHART_DIR / f"{name}_sweep_{lang}.txt").write_text(lines, encoding="utf-8")

    train_accs = [p[1] for p in rows["blood"]]
    test_accs = [p[2] for p in rows["blood"]]
    losses = [p[3] for p in rows["blood"]]
    positives = [p[4] for p in rows["blood"]]
    print(
        f"naive Bayes sweep: floors {expected_floors[0]}..{expected_floors[-1]}, "
        f"test log loss {min(losses):.4f}..{max(losses):.4f}, max spread "
        f"{max_train_spread:.3g}/{max_test_spread:.3g}/{max_loss_spread:.3g}"
    )
    return {
        "floors": expected_floors,
        "train_accuracies": train_accs,
        "test_accuracies": test_accs,
        "test_log_losses": losses,
        "predicted_true": positives,
        "max_train_accuracy_spread": max_train_spread,
        "max_test_accuracy_spread": max_test_spread,
        "max_test_log_loss_spread": max_loss_spread,
        "predicted_true_spread": 0,
    }


def collect_pca_sweep():
    name = "pca"
    rows = {}
    for lang in LANGS:
        parsed = []
        for row in run_lines(commands(name)[lang], "--sweep"):
            parts = row.split(",")
            if len(parts) != 2:
                raise SystemExit(f"{name}/{lang}: bad sweep row {row!r}")
            parsed.append((int(parts[0]), parse_number(parts[1], f"{name}/{lang}")))
        expected_components = [1, 2, 3, 4]
        if [p[0] for p in parsed] != expected_components:
            raise SystemExit(f"{name}/{lang}: expected components {expected_components}, got {[p[0] for p in parsed]}")
        rows[lang] = parsed
    max_spread = 0.0
    for i in range(len(rows["blood"])):
        vals = [rows[lang][i][1] for lang in LANGS]
        spread = max(vals) - min(vals)
        if not values_agree(vals):
            raise SystemExit(f"{name}: cumulative ratio spread at components {i + 1}: {spread:.3g}")
        max_spread = max(max_spread, spread)
    for lang in LANGS:
        lines = "\n".join(f"{k},{val!r}" for k, val in rows[lang]) + "\n"
        (CHART_DIR / f"{name}_sweep_{lang}.txt").write_text(lines, encoding="utf-8")
    comps = [p[0] for p in rows["blood"]]
    cum = [p[1] for p in rows["blood"]]
    print(f"PCA sweep: components {comps}, cumulative variance {cum[0]:.4f}..{cum[-1]:.4f}, spread {max_spread:.3g}")
    return {"components": comps, "cumulative_variance": cum, "max_cumulative_spread": max_spread}


def collect_timings():
    summary = {}
    for name in BENCHMARKS:
        _, by_lang = load_compare(name)
        fastest = min(by_lang[lang]["median_ms"] for lang in LANGS)
        summary[name] = {}
        lines = []
        for lang in LANGS:
            row = by_lang[lang]
            samples = [float(v) for v in row["samples_ms"]]
            med = float(row["median_ms"])
            normalized = [v / med for v in samples]
            mn, q1, q2, q3, mx, outliers = box_stats(normalized)
            label_short = SHORT[lang]
            fields = [label_short] + [repr(v) for v in (mn, q1, q2, q3, mx)] + [repr(v) for v in outliers]
            lines.append(",".join(fields))
            summary[name][lang] = {
                "label": row["label"],
                "median_ms": med,
                "slowdown": med / fastest,
                "samples_ms": samples,
                "normalized_min": mn,
                "normalized_q1": q1,
                "normalized_median": q2,
                "normalized_q3": q3,
                "normalized_max": mx,
                "outliers": outliers,
            }
        (CHART_DIR / f"runtime_{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    for lang in LANGS:
        values = [summary[name][lang]["slowdown"] for name in BENCHMARKS]
        (CHART_DIR / f"summary_{lang}.txt").write_text("\n".join(repr(v) for v in values) + "\n", encoding="utf-8")
    return summary


def main():
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    checks = {}
    for name in HISTORY:
        checks[f"{name}_history"] = collect_history(name)
    checks["k_means_history"] = collect_clustering_history("k_means")
    checks["k_medoids_history"] = collect_clustering_history("k_medoids")
    checks["k_nearest_neighbors_sweep"] = collect_sweep()
    checks["decision_tree_sweep"] = collect_decision_tree_sweep()
    checks["naive_bayes_sweep"] = collect_naive_bayes_sweep()
    checks["pca_sweep"] = collect_pca_sweep()
    checks["timings"] = collect_timings()
    (TMP / "chart_checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print(f"wrote chart data to {CHART_DIR.relative_to(ROOT)} and checks to results/tmp/chart_checks.json")


if __name__ == "__main__":
    main()
