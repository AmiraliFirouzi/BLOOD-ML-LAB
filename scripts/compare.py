"""Run one benchmark across its implementations and print a markdown comparison table.

Usage:
    # Windows
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\\build-benchmarks.ps1
    # Linux / macOS
    sh scripts/build-benchmarks.sh
    python scripts/compare.py linear_regression --runs 20 --warmups 2
    python scripts/compare.py descriptive_stats --runs 20 --warmups 2
    python scripts/compare.py logistic_regression --runs 20 --warmups 2
    python scripts/compare.py k_nearest_neighbors --runs 20 --warmups 2
    python scripts/compare.py k_means --runs 20 --warmups 2
    python scripts/compare.py decision_tree --runs 20 --warmups 2
    python scripts/compare.py naive_bayes --runs 20 --warmups 2
    python scripts/compare.py pca --runs 20 --warmups 2
    python scripts/compare.py mlp --runs 20 --warmups 2

Every implementation prints one line of `key=value` tokens (at least `fit_ns`). Only the
timed region inside each program is measured; process startup, dataset construction and
result checking are outside the clock.

Also writes the raw numbers to results/tmp/compare_<benchmark>.json for the plot scripts,
including every timed sample (`samples_ms`) for the runtime-distribution charts.
Exits non-zero when the numerical parity check fails.
"""

import argparse
import datetime
import json
import math
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ".exe" if os.name == "nt" else ""


def blood_label():
    """Read the pinned Blood toolchain from workspace.blood for report labels."""
    text = (ROOT / "workspace.blood").read_text(encoding="utf-8")
    match = re.search(r'toolchain:\s*"([^"]+)"', text)
    version = match.group(1) if match else "unknown"
    return f"Blood {version} (`--release`)"


def rust_label():
    """Read the installed rustc version for report labels."""
    try:
        out = subprocess.run(["rustc", "--version"], capture_output=True, text=True, check=True).stdout
        version = out.split()[1]
    except (OSError, subprocess.CalledProcessError, IndexError):
        version = "unknown"
    return f"Rust safe (rustc {version}, `-C opt-level=3`)"

BENCHMARKS = {
    "linear_regression": {
        "implementations": [
            (blood_label(), [str(ROOT / f"results/tmp/linear_regression_blood{EXE}")]),
            ("C (clang 23.1.7, `-O3`)", [str(ROOT / f"results/tmp/linear_regression_c{EXE}")]),
            ("Python + NumPy", [sys.executable, str(ROOT / "benchmarks/python/linear_regression_numpy.py")]),
            ("Python (CPython 3.11)", [sys.executable, str(ROOT / "benchmarks/python/linear_regression.py")]),
        ],
        "table_fields": ["w", "b", "mse"],
        "parity_fields": ["w", "b", "mse"],
    },
    "descriptive_stats": {
        "implementations": [
            (blood_label(), [str(ROOT / f"results/tmp/descriptive_stats_blood{EXE}")]),
            ("C (clang 23.1.7, `-O3`)", [str(ROOT / f"results/tmp/descriptive_stats_c{EXE}")]),
            ("Python + NumPy", [sys.executable, str(ROOT / "benchmarks/python/descriptive_stats_numpy.py")]),
            ("Python (CPython 3.11)", [sys.executable, str(ROOT / "benchmarks/python/descriptive_stats.py")]),
        ],
        "table_fields": ["corr_xy", "mse", "r2"],
        "parity_fields": ["mean_x", "var_x", "std_x", "cov_xy", "corr_xy", "mse", "mae", "r2"],
    },
    "logistic_regression": {
        "implementations": [
            (blood_label(), [str(ROOT / f"results/tmp/logistic_regression_blood{EXE}")]),
            ("C (clang 23.1.7, `-O3`)", [str(ROOT / f"results/tmp/logistic_regression_c{EXE}")]),
            ("Python + NumPy", [sys.executable, str(ROOT / "benchmarks/python/logistic_regression_numpy.py")]),
            ("Python (CPython 3.11)", [sys.executable, str(ROOT / "benchmarks/python/logistic_regression.py")]),
        ],
        "table_fields": ["w1", "log_loss", "accuracy"],
        "parity_fields": ["w1", "w2", "b", "log_loss", "accuracy"],
    },
    "k_nearest_neighbors": {
        "implementations": [
            (blood_label(), [str(ROOT / f"results/tmp/k_nearest_neighbors_blood{EXE}")]),
            ("C (clang 23.1.7, `-O3`)", [str(ROOT / f"results/tmp/k_nearest_neighbors_c{EXE}")]),
            ("Python + NumPy", [sys.executable, str(ROOT / "benchmarks/python/k_nearest_neighbors_numpy.py")]),
            ("Python (CPython 3.11)", [sys.executable, str(ROOT / "benchmarks/python/k_nearest_neighbors.py")]),
        ],
        "table_fields": ["accuracy", "predicted_true"],
        "parity_fields": ["accuracy", "predicted_true"],
    },
    "k_means": {
        "implementations": [
            (blood_label(), [str(ROOT / f"results/tmp/k_means_blood{EXE}")]),
            ("C (clang 23.1.7, `-O3`)", [str(ROOT / f"results/tmp/k_means_c{EXE}")]),
            ("Python + NumPy", [sys.executable, str(ROOT / "benchmarks/python/k_means_numpy.py")]),
            ("Python (CPython 3.11)", [sys.executable, str(ROOT / "benchmarks/python/k_means.py")]),
        ],
        "table_fields": ["iterations", "inertia"],
        "parity_fields": ["iterations", "inertia"] + [f"c{i}" for i in range(12)],
    },
    "decision_tree": {
        "implementations": [
            (blood_label(), [str(ROOT / f"results/tmp/decision_tree_blood{EXE}")]),
            ("C (clang 23.1.7, `-O3`)", [str(ROOT / f"results/tmp/decision_tree_c{EXE}")]),
            ("Python + NumPy", [sys.executable, str(ROOT / "benchmarks/python/decision_tree_numpy.py")]),
            ("Python (CPython 3.11)", [sys.executable, str(ROOT / "benchmarks/python/decision_tree.py")]),
        ],
        "table_fields": ["nodes", "leaves", "train_accuracy", "test_accuracy"],
        "parity_fields": ["nodes", "leaves", "depth", "root_feature", "root_threshold",
                          "train_accuracy", "test_accuracy", "predicted_true"],
    },
    "naive_bayes": {
        "implementations": [
            (blood_label(), [str(ROOT / f"results/tmp/naive_bayes_blood{EXE}")]),
            ("C (clang 23.1.7, `-O3`)", [str(ROOT / f"results/tmp/naive_bayes_c{EXE}")]),
            ("Python + NumPy", [sys.executable, str(ROOT / "benchmarks/python/naive_bayes_numpy.py")]),
            ("Python (CPython 3.11)", [sys.executable, str(ROOT / "benchmarks/python/naive_bayes.py")]),
        ],
        "table_fields": ["test_accuracy", "test_log_loss", "predicted_true"],
        "parity_fields": [
            "count_false", "count_true", "prior_false", "prior_true",
            "mean_false_x1", "mean_false_x2", "mean_true_x1", "mean_true_x2",
            "var_false_x1", "var_false_x2", "var_true_x1", "var_true_x2",
            "train_accuracy", "test_accuracy", "test_log_loss", "predicted_true",
        ],
    },
    "pca": {
        "implementations": [
            (blood_label(), [str(ROOT / f"results/tmp/pca_blood{EXE}")]),
            ("C (clang 23.1.7, `-O3`)", [str(ROOT / f"results/tmp/pca_c{EXE}")]),
            ("Python + NumPy", [sys.executable, str(ROOT / "benchmarks/python/pca_numpy.py")]),
            ("Python (CPython 3.11)", [sys.executable, str(ROOT / "benchmarks/python/pca.py")]),
        ],
        "table_fields": ["iterations", "eigenvalue_0", "eigenvalue_1", "explained_ratio_0"],
        "parity_fields": [
            "iterations", "total_variance",
            "mean_0", "mean_1", "mean_2", "mean_3",
            "cov_00", "cov_01", "cov_02", "cov_03", "cov_11", "cov_12", "cov_13",
            "cov_22", "cov_23", "cov_33",
            "eigenvalue_0", "eigenvalue_1", "explained_ratio_0", "explained_ratio_1",
            "eigenvector_0_0", "eigenvector_0_1", "eigenvector_0_2", "eigenvector_0_3",
            "eigenvector_1_0", "eigenvector_1_1", "eigenvector_1_2", "eigenvector_1_3",
        ],
    },
    "naive_bayes_large": {
        "implementations": [
            (blood_label(), [str(ROOT / f"results/tmp/naive_bayes_blood{EXE}"), "--large"]),
            ("C (clang 23.1.7, `-O3`)", [str(ROOT / f"results/tmp/naive_bayes_c{EXE}"), "--large"]),
            ("Python + NumPy", [sys.executable, str(ROOT / "benchmarks/python/naive_bayes_numpy.py"), "--large"]),
        ],
        "table_fields": ["test_accuracy", "test_log_loss", "predicted_true"],
        "parity_fields": [
            "count_false", "count_true", "prior_false", "prior_true",
            "mean_false_x1", "mean_false_x2", "mean_true_x1", "mean_true_x2",
            "var_false_x1", "var_false_x2", "var_true_x1", "var_true_x2",
            "train_accuracy", "test_accuracy", "test_log_loss", "predicted_true",
        ],
    },
    "pca_large": {
        "implementations": [
            (blood_label(), [str(ROOT / f"results/tmp/pca_blood{EXE}"), "--large"]),
            ("C (clang 23.1.7, `-O3`)", [str(ROOT / f"results/tmp/pca_c{EXE}"), "--large"]),
            ("Python + NumPy", [sys.executable, str(ROOT / "benchmarks/python/pca_numpy.py"), "--large"]),
        ],
        "table_fields": ["iterations", "eigenvalue_0", "eigenvalue_1", "explained_ratio_0"],
        "parity_fields": [
            "iterations", "total_variance",
            "mean_0", "mean_1", "mean_2", "mean_3",
            "cov_00", "cov_01", "cov_02", "cov_03", "cov_11", "cov_12", "cov_13",
            "cov_22", "cov_23", "cov_33",
            "eigenvalue_0", "eigenvalue_1", "explained_ratio_0", "explained_ratio_1",
            "eigenvector_0_0", "eigenvector_0_1", "eigenvector_0_2", "eigenvector_0_3",
            "eigenvector_1_0", "eigenvector_1_1", "eigenvector_1_2", "eigenvector_1_3",
        ],
    },
    "k_nearest_neighbors_peak": {
        "implementations": [
            (blood_label(), [str(ROOT / f"results/tmp/k_nearest_neighbors_blood{EXE}")]),
            ("C exact (`qsort`, clang 23.1.7, `-O3`)", [str(ROOT / f"results/tmp/k_nearest_neighbors_c{EXE}")]),
            ("C peak (bounded heap, clang 23.1.7, `-O3`)", [str(ROOT / f"results/tmp/k_nearest_neighbors_peak_c{EXE}")]),
            ("Python + NumPy exact (`argsort`)", [sys.executable, str(ROOT / "benchmarks/python/k_nearest_neighbors_numpy.py")]),
            ("Python + NumPy peak (`argpartition`)", [sys.executable, str(ROOT / "benchmarks/python/k_nearest_neighbors_peak.py")]),
        ],
        "table_fields": ["accuracy", "predicted_true"],
        "parity_fields": ["accuracy", "predicted_true"],
    },
    "k_means_peak": {
        "implementations": [
            (blood_label(), [str(ROOT / f"results/tmp/k_means_blood{EXE}")]),
            ("C (clang 23.1.7, `-O3`)", [str(ROOT / f"results/tmp/k_means_c{EXE}")]),
            ("Python + NumPy exact", [sys.executable, str(ROOT / "benchmarks/python/k_means_numpy.py")]),
            ("Python + NumPy peak (vectorized k-means++)", [sys.executable, str(ROOT / "benchmarks/python/k_means_peak.py")]),
        ],
        "table_fields": ["iterations", "inertia"],
        "parity_fields": ["iterations", "inertia"] + [f"c{i}" for i in range(12)],
    },
    "decision_tree_peak": {
        "implementations": [
            (blood_label(), [str(ROOT / f"results/tmp/decision_tree_blood{EXE}")]),
            ("C (clang 23.1.7, `-O3`)", [str(ROOT / f"results/tmp/decision_tree_c{EXE}")]),
            ("Python + NumPy exact", [sys.executable, str(ROOT / "benchmarks/python/decision_tree_numpy.py")]),
            ("Python + NumPy peak (vectorized Gini)", [sys.executable, str(ROOT / "benchmarks/python/decision_tree_peak.py")]),
        ],
        "table_fields": ["nodes", "leaves", "train_accuracy", "test_accuracy"],
        "parity_fields": ["nodes", "leaves", "depth", "root_feature", "root_threshold",
                          "train_accuracy", "test_accuracy", "predicted_true"],
    },
    "k_means_rust": {
        "implementations": [
            (blood_label(), [str(ROOT / f"results/tmp/k_means_blood{EXE}")]),
            ("C (clang 23.1.7, `-O3`)", [str(ROOT / f"results/tmp/k_means_c{EXE}")]),
            (rust_label(), [str(ROOT / f"results/tmp/k_means_rust{EXE}")]),
        ],
        "table_fields": ["iterations", "inertia"],
        "parity_fields": ["iterations", "inertia"] + [f"c{i}" for i in range(12)],
    },
    "pca_rust": {
        "implementations": [
            (blood_label(), [str(ROOT / f"results/tmp/pca_blood{EXE}")]),
            ("C (clang 23.1.7, `-O3`)", [str(ROOT / f"results/tmp/pca_c{EXE}")]),
            (rust_label(), [str(ROOT / f"results/tmp/pca_rust{EXE}")]),
        ],
        "table_fields": ["iterations", "eigenvalue_0", "explained_ratio_0"],
        "parity_fields": [
            "iterations", "total_variance",
            "mean_0", "mean_1", "mean_2", "mean_3",
            "cov_00", "cov_01", "cov_02", "cov_03", "cov_11", "cov_12", "cov_13",
            "cov_22", "cov_23", "cov_33",
            "eigenvalue_0", "eigenvalue_1", "explained_ratio_0", "explained_ratio_1",
            "eigenvector_0_0", "eigenvector_0_1", "eigenvector_0_2", "eigenvector_0_3",
            "eigenvector_1_0", "eigenvector_1_1", "eigenvector_1_2", "eigenvector_1_3",
        ],
    },
    "mlp_rust": {
        "implementations": [
            (blood_label(), [str(ROOT / f"results/tmp/mlp_blood{EXE}")]),
            ("C (clang 23.1.7, `-O3`)", [str(ROOT / f"results/tmp/mlp_c{EXE}")]),
            (rust_label(), [str(ROOT / f"results/tmp/mlp_rust{EXE}")]),
        ],
        "table_fields": ["train_accuracy", "test_accuracy", "test_loss"],
        "parity_fields": [
            "w1x1_0", "w1x1_1", "w1x1_2", "w1x1_3",
            "w1x2_0", "w1x2_1", "w1x2_2", "w1x2_3",
            "b1_0", "b1_1", "b1_2", "b1_3",
            "w2_0", "w2_1", "w2_2", "w2_3", "b2",
            "train_loss", "train_accuracy", "test_loss", "test_accuracy", "predicted_true",
        ],
    },
    "mlp": {
        "implementations": [
            (blood_label(), [str(ROOT / f"results/tmp/mlp_blood{EXE}")]),
            ("C (clang 23.1.7, `-O3`)", [str(ROOT / f"results/tmp/mlp_c{EXE}")]),
            ("Python + NumPy", [sys.executable, str(ROOT / "benchmarks/python/mlp_numpy.py")]),
            ("Python (CPython 3.11)", [sys.executable, str(ROOT / "benchmarks/python/mlp.py")]),
        ],
        "table_fields": ["train_loss", "train_accuracy", "test_loss", "test_accuracy"],
        "parity_fields": [
            "w1x1_0", "w1x1_1", "w1x1_2", "w1x1_3",
            "w1x2_0", "w1x2_1", "w1x2_2", "w1x2_3",
            "b1_0", "b1_1", "b1_2", "b1_3",
            "w2_0", "w2_1", "w2_2", "w2_3", "b2",
            "train_loss", "train_accuracy", "test_loss", "test_accuracy", "predicted_true",
        ],
    },
}


def parse_kv(line):
    out = {}
    for token in line.split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        if re.fullmatch(r"[+-]?\d+", value):
            out[key] = int(value)
            continue
        try:
            parsed = float(value)
        except ValueError:
            out[key] = value
            continue
        if not math.isfinite(parsed):
            raise RuntimeError(f"non-finite value for {key}: {value}")
        out[key] = parsed
    return out


def values_agree(values, atol=1e-12, rtol=1e-12):
    """True when all numeric values are finite and close within combined tolerance."""
    if not values:
        return True
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if not math.isfinite(float(value)):
            return False
    if all(isinstance(value, int) for value in values):
        return len(set(values)) == 1
    base = float(values[0])
    return all(
        abs(float(value) - base) <= max(atol, rtol * max(abs(float(value)), abs(base)))
        for value in values[1:]
    )


def numeric_spread(values):
    nums = [float(value) for value in values]
    return max(nums) - min(nums)


def percentile(sorted_values, q):
    """Linear-interpolation percentile (same definition as numpy.percentile's default)."""
    n = len(sorted_values)
    pos = (n - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def dispersion_stats(samples):
    """Return order statistics, sample standard deviation, and approximate 95% CI of the mean."""
    ordered = sorted(samples)
    mean = statistics.mean(ordered)
    stdev = statistics.stdev(ordered) if len(ordered) > 1 else 0.0
    half_width = 1.96 * stdev / math.sqrt(len(ordered)) if len(ordered) > 1 else 0.0
    q1 = percentile(ordered, 0.25)
    med = statistics.median(ordered)
    q3 = percentile(ordered, 0.75)
    return {
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
        "q1_ms": q1,
        "median_ms": med,
        "q3_ms": q3,
        "iqr_ms": q3 - q1,
        "mean_ms": mean,
        "stdev_ms": stdev,
        "ci95_low_ms": mean - half_width,
        "ci95_high_ms": mean + half_width,
    }


def run_once(cmd):
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError(f"no output from {cmd}")
    return parse_kv(lines[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("benchmark", choices=sorted(BENCHMARKS))
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--warmups", type=int, default=2, help="untimed warm-up runs per implementation")
    parser.add_argument("--json-out", default=None, help="default: results/tmp/compare_<benchmark>.json")
    args = parser.parse_args()

    spec = BENCHMARKS[args.benchmark]
    fields = spec["table_fields"]

    rows = []
    for label, cmd in spec["implementations"]:
        for _ in range(args.warmups):
            warm = run_once(cmd)
            if "fit_ns" not in warm:
                raise RuntimeError(f"{label}: output has no fit_ns: {warm}")
        samples = []
        runs_values = []
        for _ in range(args.runs):
            kv = run_once(cmd)
            if "fit_ns" not in kv:
                raise RuntimeError(f"{label}: output has no fit_ns: {kv}")
            runs_values.append(kv)
            samples.append(kv["fit_ns"] / 1e6)
        rows.append((label, samples, runs_values[0], runs_values))

    fastest = min(dispersion_stats(samples)["median_ms"] for _, samples, _, _ in rows)

    print(
        f"### Benchmark: `{args.benchmark}` ({args.runs} timed runs, {args.warmups} warm-ups, "
        f"timed region only, milliseconds)\n"
    )
    header = (
        "| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% CI of mean | Slowdown | "
        + " | ".join(f"`{f}`" for f in fields)
        + " |"
    )
    align = (
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        + " | ".join("---:" for _ in fields)
        + " |"
    )
    print(header)
    print(align)
    report = []
    for label, samples, first, _ in rows:
        stats = dispersion_stats(samples)
        med = stats["median_ms"]
        values = " | ".join(str(first.get(f)) for f in fields)
        ci = f"[{stats['ci95_low_ms']:.2f}, {stats['ci95_high_ms']:.2f}]"
        print(
            f"| {label} | {stats['min_ms']:.2f} | {stats['q1_ms']:.2f} | {med:.2f} | {stats['q3_ms']:.2f} | "
            f"{stats['iqr_ms']:.2f} | {stats['mean_ms']:.2f} | {stats['stdev_ms']:.2f} | {ci} | "
            f"{med / fastest:.2f}x | {values} |"
        )
        entry = {
            "label": label.replace("`", ""),
            "slowdown": med / fastest,
            "samples_ms": list(samples),
            "values": {k: v for k, v in first.items() if k != "fit_ns"},
        }
        entry.update(stats)
        report.append(entry)

    out_path = Path(args.json_out) if args.json_out else ROOT / f"results/tmp/compare_{args.benchmark}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "benchmark": args.benchmark,
                "runs": args.runs,
                "warmups": args.warmups,
                "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                "platform": sys.platform,
                "python": sys.version.split()[0],
                "results": report,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    mismatches = []
    for field in spec["parity_fields"]:
        values = []
        missing = False
        for _, _, _, runs_values in rows:
            for kv in runs_values:
                if field not in kv:
                    missing = True
                    break
                values.append(kv[field])
            if missing:
                break
        if missing:
            mismatches.append(f"{field} (missing)")
        elif not values_agree(values):
            if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
                mismatches.append(f"{field} (spread {numeric_spread(values):.3g})")
            else:
                mismatches.append(f"{field} (incomparable values)")

    if mismatches:
        print(f"\n**Parity:** MISMATCH across implementations/runs: {', '.join(mismatches)}.")
        sys.exit(1)
    print(
        f"\n**Parity:** all {len(spec['parity_fields'])} output fields "
        f"({', '.join(spec['parity_fields'])}) agree across all implementations and runs "
        f"(finite values, |diff| <= max(1e-12, 1e-12 * max(|a|, |b|)))."
    )


if __name__ == "__main__":
    main()
