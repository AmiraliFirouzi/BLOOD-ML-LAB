"""Spot-check report/README timing tables against the current compare JSON files.

Run after scripts/compare.py has produced results/tmp/compare_<name>.json:
    python scripts/check_reports.py

Checks every core row in the ten fixed-benchmark reports, the large-input tables,
the peak-track and Rust comparison tables, and the README summary table against the
corresponding JSON. Table values (min/Q1/median/Q3/IQR/mean/std/t-CI and per-table
slowdown) are compared verbatim when the JSON has 20 runs; 3-run CI smoke JSONs check
row/table structure and labels only. This catches stale hand-edited report numbers,
mixed-session rows, and missing or stale tables.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP = ROOT / "results/tmp"
PAIR_RE = re.compile(r"`([0-9]+\.[0-9]+)x \[([0-9]+\.[0-9]+), ([0-9]+\.[0-9]+)\]`")

BENCHMARKS = {
    "linear_regression": "linear-regression.md",
    "descriptive_stats": "descriptive-statistics.md",
    "logistic_regression": "logistic-regression.md",
    "k_nearest_neighbors": "k-nearest-neighbors.md",
    "k_means": "k-means.md",
    "k_medoids": "k-medoids.md",
    "decision_tree": "decision-tree.md",
    "naive_bayes": "naive-bayes.md",
    "pca": "pca.md",
    "mlp": "mlp.md",
}

EXTRA_TABLES = {
    "naive-bayes.md": [("nth", 1, "naive_bayes_large", "all")],
    "pca.md": [("nth", 1, "pca_large", "all")],
}

SUPPLEMENTARY = {
    "peak-track.md": (
        ["k_nearest_neighbors", "k_means", "decision_tree"],
        "peak_track",
    ),
    "rust-comparison.md": (
        ["k_means", "pca", "mlp"],
        "blood_c_rust",
    ),
}


def normalized_label(text):
    return text.strip().strip("`").replace("`", "")


def canonical_label(text):
    label = normalized_label(text)
    if label.startswith("Rust safe (rustc "):
        return "Rust safe"
    if label.startswith("C peak (bounded heap, clang "):
        return "C peak (bounded heap)"
    if label.startswith("C (clang "):
        return "C"
    if label.startswith("Python (CPython "):
        return "Python (CPython)"
    if label.startswith("Blood "):
        return "Blood"
    return label


def load_json(name):
    path = TMP / f"compare_{name}.json"
    if not path.exists():
        raise SystemExit(f"check_reports: missing {path.relative_to(ROOT)}; run compare.py {name}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return data, {canonical_label(row["label"]): row for row in data["results"]}


def parse_report_tables(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    tables = []
    i = 0
    while i < len(lines):
        if not lines[i].startswith("| Implementation | Min"):
            i += 1
            continue
        header = lines[i]
        if "95% t-CI" not in header:
            raise SystemExit(
                f"check_reports: {path.relative_to(ROOT)} timing table lacks the 95% t-CI column"
            )
        rows = {}
        i += 2
        while i < len(lines) and lines[i].startswith("|"):
            parts = [part.strip() for part in lines[i].strip().strip("|").split("|")]
            if len(parts) < 10:
                raise SystemExit(
                    f"check_reports: malformed row in {path.relative_to(ROOT)}: {lines[i]}"
                )
            rows[canonical_label(parts[0])] = parts
            i += 1
        tables.append(rows)
    return tables


def expected_cells(row, fastest_median):
    return {
        "Min": f"{row['min_ms']:.2f}",
        "Q1": f"{row['q1_ms']:.2f}",
        "Median": f"{row['median_ms']:.2f}",
        "Q3": f"{row['q3_ms']:.2f}",
        "IQR": f"{row['iqr_ms']:.2f}",
        "Mean": f"{row['mean_ms']:.2f}",
        "Std": f"{row['stdev_ms']:.2f}",
        "t-CI": f"[{row['ci95_low_ms']:.2f}, {row['ci95_high_ms']:.2f}]",
        "Slowdown": f"{row['median_ms'] / fastest_median:.2f}x",
    }


def check_table(path, rows, json_rows, data, expected_labels=None):
    errors = []
    column_index = {
        "Min": 1, "Q1": 2, "Median": 3, "Q3": 4, "IQR": 5,
        "Mean": 6, "Std": 7, "t-CI": 8, "Slowdown": 9,
    }
    if expected_labels is not None:
        expected_set = set(expected_labels)
        missing = sorted(expected_set - set(rows))
        # Reports may retain the full Rust row when an optional Rust binary was skipped
        # in a smoke run; only ignore that extra label, never other unknown rows.
        skipped_rust = "Rust safe" not in json_rows
        extra = sorted(
            label
            for label in set(rows) - expected_set
            if not (skipped_rust and label == "Rust safe")
        )
        if missing or extra:
            errors.append(
                f"{path.relative_to(ROOT)}: table row set differs from JSON; "
                f"missing={missing}, extra={extra}"
            )
    matched_rows = {label: json_rows[label] for label in rows if label in json_rows}
    for label in rows:
        if label not in json_rows:
            if label == "Rust safe" and "Rust safe" not in json_rows:
                continue
            errors.append(f"{path.relative_to(ROOT)}: row {label!r} not in benchmark JSON")
    if not matched_rows:
        return errors
    fastest = min(row["median_ms"] for row in matched_rows.values())
    strict_values = data.get("runs") == 20
    for label, cells in rows.items():
        row = json_rows.get(label)
        if row is None:
            continue
        if strict_values:
            expected = expected_cells(row, fastest)
            for key, index in column_index.items():
                got = cells[index]
                if got != expected[key]:
                    errors.append(
                        f"{path.relative_to(ROOT)}: {label} {key}={got!r}, JSON has {expected[key]!r}"
                    )
    return errors


def selected_labels(name, json_rows, mode):
    if mode == "peak_track":
        return sorted(
            label
            for label, row in json_rows.items()
            if row.get("track") == "peak"
            or (row.get("core", True) and row.get("lang") in ("blood", "c", "numpy"))
        )
    if mode == "blood_c_rust":
        return sorted(
            label
            for label, row in json_rows.items()
            if row.get("track") != "peak" and row.get("lang") in ("blood", "c", "rust")
        )
    return sorted(json_rows)


def check_readme(json_by_bench):
    path = ROOT / "README.md"
    errors = []
    order = [
        "linear_regression", "descriptive_stats", "logistic_regression",
        "k_nearest_neighbors", "k_means", "decision_tree", "naive_bayes", "pca", "mlp",
        "k_medoids",
    ]
    lines = path.read_text(encoding="utf-8").splitlines()
    strict_values = True
    for idx, name in enumerate(order, start=1):
        line = next((l for l in lines if l.startswith(f"| {idx} |")), None)
        if line is None:
            errors.append(f"README.md: missing summary row {idx}")
            continue
        cells = [part.strip() for part in line.strip().strip("|").split("|")]
        if len(cells) < 8:
            errors.append(f"README.md: malformed summary row {idx}")
            continue
        data, rows = json_by_bench[name]
        core = [row for row in rows.values() if row.get("core", True)]
        if len(core) != 4:
            errors.append(f"README.md: {name} JSON has {len(core)} core rows, expected 4")
            continue
        if data.get("runs") != 20:
            strict_values = False
            continue
        fastest = min(row["median_ms"] for row in core)
        ordered = sorted(core, key=lambda r: ["blood", "c", "numpy", "python"].index(r["lang"]))
        for cell, row in zip(cells[2:6], ordered):
            expected = f"{row['median_ms']:.1f} ms ({row['median_ms'] / fastest:.2f}x)"
            if cell != expected:
                errors.append(f"README.md row {idx} ({name}): {cell!r} != {expected!r}")
    return errors, strict_values


def check_paired_provenance(path, json_names):
    """Every paired x [lo, hi] tuple in the report must come from stored JSON fields."""
    errors = []
    loaded_items = [load_json(name) for name in json_names]
    if any(data.get("runs") != 20 for data, _ in loaded_items):
        return errors  # CI smoke runs only validate table schema/labels
    text = path.read_text(encoding="utf-8")
    allowed = set()
    drift_strings = []
    for name, (data, rows) in zip(json_names, loaded_items):
        for row in rows.values():
            allowed.add(
                f"{row['paired_ratio_median']:.2f}x "
                f"[{row['paired_ratio_ci95_low']:.2f}, {row['paired_ratio_ci95_high']:.2f}]"
            )
        drift_strings.append((name, f"{data['drift_diagnostic']['max_abs_pct']:.1f}%"))
    for match in PAIR_RE.finditer(text):
        value = f"{match.group(1)}x [{match.group(2)}, {match.group(3)}]"
        if value not in allowed:
            errors.append(
                f"{path.relative_to(ROOT)}: paired tuple `{value}` is not a stored JSON value"
            )
    for name, drift_text in drift_strings:
        if drift_text not in text:
            errors.append(
                f"{path.relative_to(ROOT)}: missing stored {name} drift value {drift_text}"
            )
    return errors


def main():
    present = [name for name in BENCHMARKS if (TMP / f"compare_{name}.json").exists()]
    if not present:
        print("check_reports: skipped (no results/tmp/compare_*.json files)")
        return
    loaded = {}
    errors = []
    for name, filename in BENCHMARKS.items():
        if name not in present:
            errors.append(f"missing results/tmp/compare_{name}.json")
            continue
        data, rows = load_json(name)
        loaded[name] = (data, rows)
        path = ROOT / "docs/results" / filename
        tables = parse_report_tables(path)
        if not tables:
            errors.append(f"{path.relative_to(ROOT)}: no timing table found")
            continue
        core_labels = sorted(
            canonical_label(row["label"]) for row in rows.values() if row.get("core", True)
        )
        errors.extend(check_table(path, tables[0], rows, data, expected_labels=core_labels))
        provenance_names = [name]
        if filename in EXTRA_TABLES:
            for _, table_index, json_name, mode in EXTRA_TABLES[filename]:
                try:
                    extra_data, extra_rows = load_json(json_name)
                except SystemExit as exc:
                    errors.append(str(exc))
                    continue
                loaded[json_name] = (extra_data, extra_rows)
                provenance_names.append(json_name)
                if len(tables) <= table_index:
                    errors.append(
                        f"{path.relative_to(ROOT)}: missing table {table_index + 1} "
                        f"for {json_name}"
                    )
                    continue
                errors.extend(
                    check_table(
                        path,
                        tables[table_index],
                        extra_rows,
                        extra_data,
                        expected_labels=selected_labels(json_name, extra_rows, mode),
                    )
                )
        errors.extend(check_paired_provenance(path, provenance_names))
    for filename, (names, mode) in SUPPLEMENTARY.items():
        path = ROOT / "docs/results" / filename
        tables = parse_report_tables(path)
        if len(tables) != len(names):
            errors.append(
                f"{path.relative_to(ROOT)}: expected {len(names)} tables, found {len(tables)}"
            )
            continue
        for table, json_name in zip(tables, names):
            if json_name not in present:
                errors.append(f"missing results/tmp/compare_{json_name}.json")
                continue
            data, rows = loaded.get(json_name) or load_json(json_name)
            loaded[json_name] = (data, rows)
            errors.extend(
                check_table(
                    path,
                    table,
                    rows,
                    data,
                    expected_labels=selected_labels(json_name, rows, mode),
                )
            )
        errors.extend(check_paired_provenance(path, names))
    strict_all = all(data.get("runs") == 20 for data, _ in loaded.values())
    if len(present) == len(BENCHMARKS):
        readme_errors, strict_readme = check_readme(loaded)
        errors.extend(readme_errors)
        strict_all = strict_all and strict_readme
    if errors:
        raise SystemExit("check_reports: FAILED\n  " + "\n  ".join(errors))
    if strict_all:
        print(
            f"check_reports: ok ({len(present)} benchmark reports, large/peak/Rust tables, "
            "and README tables match results/tmp/compare_*.json values)"
        )
    else:
        print(
            f"check_reports: ok (smoke mode: {len(present)} benchmark reports and supplementary "
            "tables match JSON schemas/rows; exact value comparison is enforced for 20-run JSONs)"
        )


if __name__ == "__main__":
    main()
