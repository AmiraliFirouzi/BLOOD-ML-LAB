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
    python scripts/compare.py k_medoids --runs 20 --warmups 2
    python scripts/compare.py decision_tree --runs 20 --warmups 2
    python scripts/compare.py naive_bayes --runs 20 --warmups 2
    python scripts/compare.py pca --runs 20 --warmups 2
    python scripts/compare.py mlp --runs 20 --warmups 2
    python scripts/compare.py naive_bayes_large --runs 20 --warmups 2
    python scripts/compare.py pca_large --runs 20 --warmups 2

Every implementation prints one line of `key=value` tokens (at least `fit_ns`). Only the
timed region inside each program is measured; process startup, dataset construction and
result checking are outside the clock.

Timing design: after untimed warm-ups, the implementation order is randomized independently
for every timed repetition (recorded in the JSON `orders`/`timeline` fields) so slow
frequency/thermal drift affects implementations similarly instead of biasing a fixed block
order. Marginal means use a Student-t 95% CI (df = runs - 1); paired ratios/differences vs
the fastest median use a deterministic percentile bootstrap over repetitions; a first-half
vs second-half median drift diagnostic is recorded and warned about.

All core, peak-track, and optional Rust implementations for a workload run in one
invocation so absolute medians in reports are traceable to one JSON file. Also writes raw
numbers to results/tmp/compare_<benchmark>.json for the plot scripts, including every timed
sample (`samples_ms`). Exits non-zero when the numerical parity check fails.
"""

import argparse
import datetime
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ".exe" if os.name == "nt" else ""
DEFAULT_ORDER_SEED = 20261230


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


def clang_version():
    """Read the installed clang version for report labels."""
    try:
        out = subprocess.run(["clang", "--version"], capture_output=True, text=True, check=True).stdout
        first = out.splitlines()[0] if out else ""
        parts = first.split("version")
        if len(parts) > 1:
            return parts[1].strip().split()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        pass
    return "unknown"


def python_label():
    """Build the CPython label from the running interpreter."""
    version = sys.version.split()[0].split(".")
    major_minor = ".".join(version[:2]) if len(version) >= 2 else sys.version.split()[0]
    implementation = sys.implementation.name
    if implementation == "cpython":
        implementation = "CPython"
    return f"Python ({implementation} {major_minor})"


def impl(label, cmd, lang, track="exact", core=True, optional=False):
    return {
        "label": label,
        "cmd": cmd,
        "lang": lang,
        "track": track,
        "core": core,
        "optional": optional,
    }


BLOOD = blood_label()
C_VERSION = clang_version()
C_LABEL = f"C (clang {C_VERSION}, `-O3`)"
NUMPY_LABEL = "Python + NumPy"
PYTHON_LABEL = python_label()
RUST_LABEL = rust_label()


def core_impls(name, numpy_script, python_script):
    return [
        impl(BLOOD, [str(ROOT / f"results/tmp/{name}_blood{EXE}")], "blood"),
        impl(C_LABEL, [str(ROOT / f"results/tmp/{name}_c{EXE}")], "c"),
        impl(NUMPY_LABEL, [sys.executable, str(ROOT / f"benchmarks/python/{numpy_script}")], "numpy"),
        impl(PYTHON_LABEL, [sys.executable, str(ROOT / f"benchmarks/python/{python_script}")], "python"),
    ]


BENCHMARKS = {
    "linear_regression": {
        "implementations": core_impls("linear_regression", "linear_regression_numpy.py", "linear_regression.py"),
        "table_fields": ["w", "b", "mse"],
        "parity_fields": ["w", "b", "mse"],
    },
    "descriptive_stats": {
        "implementations": core_impls("descriptive_stats", "descriptive_stats_numpy.py", "descriptive_stats.py"),
        "table_fields": ["corr_xy", "mse", "r2"],
        "parity_fields": ["mean_x", "var_x", "std_x", "cov_xy", "corr_xy", "mse", "mae", "r2"],
    },
    "logistic_regression": {
        "implementations": core_impls("logistic_regression", "logistic_regression_numpy.py", "logistic_regression.py"),
        "table_fields": ["w1", "log_loss", "accuracy"],
        "parity_fields": ["w1", "w2", "b", "log_loss", "accuracy"],
    },
    "k_nearest_neighbors": {
        "implementations": core_impls("k_nearest_neighbors", "k_nearest_neighbors_numpy.py", "k_nearest_neighbors.py") + [
            impl(f"C peak (bounded heap, clang {C_VERSION}, `-O3`)",
                 [str(ROOT / f"results/tmp/k_nearest_neighbors_peak_c{EXE}")], "c", track="peak", core=False),
            impl("Python + NumPy peak (`argpartition`)",
                 [sys.executable, str(ROOT / "benchmarks/python/k_nearest_neighbors_peak.py")],
                 "numpy", track="peak", core=False),
        ],
        "table_fields": ["accuracy", "predicted_true"],
        "parity_fields": ["accuracy", "predicted_true"],
    },
    "k_means": {
        "implementations": core_impls("k_means", "k_means_numpy.py", "k_means.py") + [
            impl("Python + NumPy peak (vectorized k-means++)",
                 [sys.executable, str(ROOT / "benchmarks/python/k_means_peak.py")],
                 "numpy", track="peak", core=False),
            impl(RUST_LABEL, [str(ROOT / f"results/tmp/k_means_rust{EXE}")], "rust", track="rust", core=False, optional=True),
        ],
        "table_fields": ["iterations", "inertia"],
        "parity_fields": ["iterations", "inertia"] + [f"c{i}" for i in range(12)],
    },
    "k_medoids": {
        "implementations": core_impls("k_medoids", "k_medoids_numpy.py", "k_medoids.py"),
        "table_fields": ["iterations", "inertia"],
        "parity_fields": ["iterations", "inertia"] + [f"m{i}" for i in range(6)] + [f"c{i}" for i in range(12)],
    },
    "decision_tree": {
        "implementations": core_impls("decision_tree", "decision_tree_numpy.py", "decision_tree.py") + [
            impl("Python + NumPy peak (vectorized Gini)",
                 [sys.executable, str(ROOT / "benchmarks/python/decision_tree_peak.py")],
                 "numpy", track="peak", core=False),
        ],
        "table_fields": ["nodes", "leaves", "train_accuracy", "test_accuracy"],
        "parity_fields": ["nodes", "leaves", "depth", "root_feature", "root_threshold",
                          "train_accuracy", "test_accuracy", "predicted_true"],
    },
    "naive_bayes": {
        "implementations": core_impls("naive_bayes", "naive_bayes_numpy.py", "naive_bayes.py"),
        "table_fields": ["test_accuracy", "test_log_loss", "predicted_true"],
        "parity_fields": [
            "count_false", "count_true", "prior_false", "prior_true",
            "mean_false_x1", "mean_false_x2", "mean_true_x1", "mean_true_x2",
            "var_false_x1", "var_false_x2", "var_true_x1", "var_true_x2",
            "train_accuracy", "test_accuracy", "test_log_loss", "predicted_true",
        ],
    },
    "pca": {
        "implementations": core_impls("pca", "pca_numpy.py", "pca.py") + [
            impl(RUST_LABEL, [str(ROOT / f"results/tmp/pca_rust{EXE}")], "rust", track="rust", core=False, optional=True),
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
    "mlp": {
        "implementations": core_impls("mlp", "mlp_numpy.py", "mlp.py") + [
            impl(RUST_LABEL, [str(ROOT / f"results/tmp/mlp_rust{EXE}")], "rust", track="rust", core=False, optional=True),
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
    "naive_bayes_large": {
        "implementations": [
            impl(BLOOD, [str(ROOT / f"results/tmp/naive_bayes_blood{EXE}"), "--large"], "blood"),
            impl(C_LABEL, [str(ROOT / f"results/tmp/naive_bayes_c{EXE}"), "--large"], "c"),
            impl(NUMPY_LABEL, [sys.executable, str(ROOT / "benchmarks/python/naive_bayes_numpy.py"), "--large"], "numpy"),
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
            impl(BLOOD, [str(ROOT / f"results/tmp/pca_blood{EXE}"), "--large"], "blood"),
            impl(C_LABEL, [str(ROOT / f"results/tmp/pca_c{EXE}"), "--large"], "c"),
            impl(NUMPY_LABEL, [sys.executable, str(ROOT / "benchmarks/python/pca_numpy.py"), "--large"], "numpy"),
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
}

T_CRITICAL_95 = {
    1: 12.706204736, 2: 4.302652730, 3: 3.182446305, 4: 2.776445105, 5: 2.570581836,
    6: 2.446911851, 7: 2.364624252, 8: 2.306004135, 9: 2.262157163, 10: 2.228138852,
    11: 2.200985160, 12: 2.178812830, 13: 2.160368656, 14: 2.144786688, 15: 2.131449546,
    16: 2.119905299, 17: 2.109815578, 18: 2.100922040, 19: 2.093024054, 20: 2.085963447,
    21: 2.079613845, 22: 2.073873068, 23: 2.068657610, 24: 2.063898562, 25: 2.059538553,
    26: 2.055529439, 27: 2.051830516, 28: 2.048407142, 29: 2.045229642, 30: 2.042272456,
    40: 2.021075390, 60: 2.000297822, 120: 1.979930405,
}


def t_critical(df):
    """Two-sided 95% Student-t critical value (table for common df, Cornish-Fisher beyond)."""
    if df <= 0:
        return 0.0
    if df in T_CRITICAL_95:
        return T_CRITICAL_95[df]
    z = 1.959963984540054
    if df > 30:
        return (
            z
            + (z ** 3 + z) / (4.0 * df)
            + (5.0 * z ** 5 + 16.0 * z ** 3 + 3.0 * z) / (96.0 * df ** 2)
        )
    return T_CRITICAL_95.get(int(df), z)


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
    """Order statistics, Student-t 95% CI of the mean, and exact t critical value."""
    ordered = sorted(samples)
    n = len(ordered)
    mean = statistics.mean(ordered)
    stdev = statistics.stdev(ordered) if n > 1 else 0.0
    tcrit = t_critical(n - 1) if n > 1 else 0.0
    half_width = tcrit * stdev / math.sqrt(n) if n > 1 else 0.0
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
        "ci_method": "student_t_95",
        "ci_df": n - 1,
        "t_critical": tcrit,
    }


def interleaved_orders(labels, runs, seed):
    """Return a randomized implementation order for each timed repetition."""
    rng = random.Random(seed)
    orders = []
    previous = None
    for _ in range(runs):
        order = list(labels)
        for _attempt in range(20):
            rng.shuffle(order)
            if len(order) < 2 or order != previous:
                break
        orders.append(order)
        previous = order
    return orders


def drift_pct(samples):
    """First-half vs second-half median shift in percent (positive = slower later)."""
    n = len(samples)
    if n < 2:
        return 0.0
    mid = n // 2
    first = statistics.median(samples[:mid]) if mid > 0 else samples[0]
    second = statistics.median(samples[mid:])
    if first == 0.0:
        return 0.0
    return (second / first - 1.0) * 100.0


def bootstrap_paired_stats(samples, reference, seed, resamples=1000):
    """Paired ratios/differences vs reference with deterministic percentile bootstrap CIs."""
    ratios = [a / b for a, b in zip(samples, reference)]
    diffs = [a - b for a, b in zip(samples, reference)]
    n = len(ratios)
    if n == 0:
        raise RuntimeError("empty samples for paired bootstrap")
    rng = random.Random(seed)
    ratio_medians = []
    diff_medians = []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        ratio_medians.append(statistics.median(ratios[i] for i in idx))
        diff_medians.append(statistics.median(diffs[i] for i in idx))
    ratio_medians.sort()
    diff_medians.sort()
    return {
        "paired_ratio_median": statistics.median(ratios),
        "paired_ratio_ci95_low": percentile(ratio_medians, 0.025),
        "paired_ratio_ci95_high": percentile(ratio_medians, 0.975),
        "paired_diff_median_ms": statistics.median(diffs),
        "paired_diff_ci95_low_ms": percentile(diff_medians, 0.025),
        "paired_diff_ci95_high_ms": percentile(diff_medians, 0.975),
    }


def run_once(cmd):
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError(f"no output from {cmd}")
    return parse_kv(lines[-1])


def resolve_implementations(spec):
    resolved = []
    skipped = []
    for entry in spec["implementations"]:
        if entry.get("optional"):
            first = entry["cmd"][0]
            if first != sys.executable and not Path(first).exists():
                skipped.append(entry["label"].replace("`", ""))
                continue
        resolved.append(entry)
    if not resolved:
        raise RuntimeError("no implementations available")
    return resolved, skipped


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("benchmark", choices=sorted(BENCHMARKS))
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--warmups", type=int, default=2, help="untimed warm-up runs per implementation")
    parser.add_argument("--order-seed", type=int, default=DEFAULT_ORDER_SEED,
                        help="seed for randomized interleaved repetition order")
    parser.add_argument("--json-out", default=None, help="default: results/tmp/compare_<benchmark>.json")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be >= 1")

    spec = BENCHMARKS[args.benchmark]
    fields = spec["table_fields"]
    implementations, skipped = resolve_implementations(spec)
    by_label = {entry["label"]: entry for entry in implementations}

    # Untimed warm-ups (one round per implementation; order rotated across warmups).
    for w in range(args.warmups):
        labels = [entry["label"] for entry in implementations]
        shift = w % len(labels)
        for label in labels[shift:] + labels[:shift]:
            warm = run_once(by_label[label]["cmd"])
            if "fit_ns" not in warm:
                raise RuntimeError(f"{label}: output has no fit_ns: {warm}")

    labels = [entry["label"] for entry in implementations]
    orders = interleaved_orders(labels, args.runs, args.order_seed)
    samples = {label: [] for label in labels}
    run_values = {label: [] for label in labels}
    timeline = []
    started_utc = utc_now()
    for repetition, order in enumerate(orders, start=1):
        rep_started = utc_now()
        for label in order:
            kv = run_once(by_label[label]["cmd"])
            if "fit_ns" not in kv:
                raise RuntimeError(f"{label}: output has no fit_ns: {kv}")
            samples[label].append(kv["fit_ns"] / 1e6)
            run_values[label].append(kv)
        timeline.append({
            "repetition": repetition,
            "order": order,
            "started_utc": rep_started,
            "finished_utc": utc_now(),
        })
    finished_utc = utc_now()

    margins = {label: dispersion_stats(samples[label]) for label in labels}
    fastest_label = min(labels, key=lambda label: margins[label]["median_ms"])
    reference_samples = samples[fastest_label]
    drift = {label: drift_pct(samples[label]) for label in labels}
    max_drift = max(abs(value) for value in drift.values()) if drift else 0.0

    paired = {}
    for idx, label in enumerate(labels):
        paired[label] = bootstrap_paired_stats(
            samples[label], reference_samples, args.order_seed + idx + 1
        )

    print(
        f"### Benchmark: `{args.benchmark}` ({args.runs} timed repetitions, {args.warmups} warm-ups, "
        f"randomized interleaved order seed {args.order_seed}, timed region only, milliseconds)\n"
    )
    if skipped:
        print(f"**Skipped optional implementations:** {', '.join(skipped)}.\n")
    header = (
        "| Implementation | Min | Q1 | Median | Q3 | IQR | Mean | Std | 95% t-CI | Slowdown | "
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
    for label in labels:
        entry = by_label[label]
        stats = margins[label]
        med = stats["median_ms"]
        first = run_values[label][0]
        values = " | ".join(str(first.get(f)) for f in fields)
        ci = f"[{stats['ci95_low_ms']:.2f}, {stats['ci95_high_ms']:.2f}]"
        print(
            f"| {label} | {stats['min_ms']:.2f} | {stats['q1_ms']:.2f} | {med:.2f} | "
            f"{stats['q3_ms']:.2f} | {stats['iqr_ms']:.2f} | {stats['mean_ms']:.2f} | "
            f"{stats['stdev_ms']:.2f} | {ci} | {med / margins[fastest_label]['median_ms']:.2f}x | {values} |"
        )
        row = {
            "label": label.replace("`", ""),
            "lang": entry["lang"],
            "core": entry["core"],
            "track": entry["track"],
            "slowdown": med / margins[fastest_label]["median_ms"],
            "samples_ms": list(samples[label]),
            "values": {k: v for k, v in first.items() if k != "fit_ns"},
            "drift_pct": drift[label],
        }
        row.update(stats)
        row.update(paired[label])
        report.append(row)

    print(
        "\n**Paired comparisons** (same repetitions, bootstrap median ratio/difference vs "
        f"fastest `{fastest_label.replace('`', '')}`; 1000 resamples):\n"
    )
    print("| Implementation | Paired ratio median | 95% bootstrap CI (ratio) | Paired diff median (ms) | 95% bootstrap CI (diff ms) |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for label in labels:
        p = paired[label]
        print(
            f"| {label} | {p['paired_ratio_median']:.3f} | "
            f"[{p['paired_ratio_ci95_low']:.3f}, {p['paired_ratio_ci95_high']:.3f}] | "
            f"{p['paired_diff_median_ms']:.2f} | "
            f"[{p['paired_diff_ci95_low_ms']:.2f}, {p['paired_diff_ci95_high_ms']:.2f}] |"
        )

    tcrit = t_critical(args.runs - 1)
    print(
        f"\n**Timing diagnostics.** Randomized interleaved order per repetition (seed "
        f"`{args.order_seed}`, {args.runs} orders recorded in JSON); Student-t 95% CI "
        f"(df = {args.runs - 1}, t = {tcrit:.6f}); first-half vs second-half median drift "
        f"max `{max_drift:.1f}%` (warning threshold `20%`)."
    )
    if max_drift > 20.0:
        print(f"**Warning:** drift diagnostic exceeded 20% (max {max_drift:.1f}%).")

    mismatches = []
    for field in spec["parity_fields"]:
        values = []
        missing = False
        for label in labels:
            for kv in run_values[label]:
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

    out_path = Path(args.json_out) if args.json_out else ROOT / f"results/tmp/compare_{args.benchmark}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": args.benchmark,
        "runs": args.runs,
        "warmups": args.warmups,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "platform": sys.platform,
        "python": sys.version.split()[0],
        "timing_design": {
            "name": "randomized_interleaved",
            "order_seed": args.order_seed,
            "orders": orders,
            "timeline": timeline,
        },
        "ci_method": {
            "name": "student_t",
            "confidence": 0.95,
            "df": args.runs - 1,
            "t_critical": tcrit,
        },
        "drift_diagnostic": {
            "metric": "median(second_half)/median(first_half)-1 times 100",
            "per_implementation_pct": {label.replace("`", ""): drift[label] for label in labels},
            "max_abs_pct": max_drift,
            "warning_threshold_pct": 20.0,
            "warning": max_drift > 20.0,
        },
        "skipped_implementations": skipped,
        "results": report,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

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
