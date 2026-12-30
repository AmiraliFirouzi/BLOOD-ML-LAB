"""Short k-means validation-cost ablation.

Compiles the C k-means baseline with the same per-distance finiteness check as
`ml/k_means.blood` (`-DKMEANS_FINITE_CHECK`) and times Blood, C default, and C with
the check in one randomized/interleaved session. Run after building benchmarks:
    python scripts/ablation_kmeans.py [--runs 20]
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ".exe" if os.name == "nt" else ""
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare  # noqa: E402


def build_checked_c(out_path):
    cmd = [
        "clang",
        "-O3",
        "-DKMEANS_FINITE_CHECK",
        "-o",
        str(out_path),
        str(ROOT / "benchmarks/c/k_means.c"),
    ]
    if os.name != "nt":
        cmd.append("-lm")
    subprocess.run(cmd, cwd=ROOT, check=True)
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--json-out", default=str(ROOT / "results/tmp/ablation_kmeans.json"))
    args = parser.parse_args()

    blood = ROOT / f"results/tmp/k_means_blood{EXE}"
    c_default = ROOT / f"results/tmp/k_means_c{EXE}"
    if not blood.exists() or not c_default.exists():
        raise SystemExit("missing k-means binaries; run scripts/build-benchmarks first")
    out_dir = ROOT / "results/tmp"
    c_checked = out_dir / f"k_means_checked_c{EXE}"
    checked_cmd = build_checked_c(c_checked)

    c_label = f"C (clang {compare.clang_version()}, `-O3`)"
    checked_label = f"C + finite check (clang {compare.clang_version()}, `-O3`)"
    rows = [
        (compare.blood_label(), [str(blood)], blood),
        (c_label, [str(c_default)], c_default),
        (checked_label, [str(c_checked)], c_checked),
    ]
    labels = [row[0] for row in rows]

    # Two untimed warmups, then randomized/interleaved timed repetitions.
    for _ in range(args.warmups):
        for _, cmd, _ in rows:
            compare.run_once(cmd)

    orders = compare.interleaved_orders(labels, args.runs, 20261230)
    samples = {label: [] for label in labels}
    outputs = {label: [] for label in labels}
    for order in orders:
        for label in order:
            cmd = next(cmd for lab, cmd, _ in rows if lab == label)
            kv = compare.run_once(cmd)
            samples[label].append(kv["fit_ns"] / 1e6)
            outputs[label].append(kv)

    parity_fields = sorted(
        set(outputs[labels[0]][0]) - {"lang", "fit_ns"}
    )
    for field in parity_fields:
        values = [run[field] for label in labels for run in outputs[label]]
        if not compare.values_agree(values):
            raise RuntimeError(f"parity failure on {field}: {values[:6]}")

    stats = {label: compare.dispersion_stats(samples[label]) for label in labels}
    med = {label: stats[label]["median_ms"] for label in labels}
    blood_label, c_label, checked_label = labels
    overhead = med[checked_label] - med[c_label]
    gap = med[blood_label] - med[c_label]
    payload = {
        "benchmark": "k_means",
        "runs": args.runs,
        "warmups": args.warmups,
        "order_seed": 20261230,
        "checked_c_build_command": checked_cmd,
        "blood_build_flags": "-O3 -march=x86-64-v3 -ffp-contract=off",
        "c_build_flags": "-O3 (default x86-64 target)",
        "parity_fields": parity_fields,
        "rows": [
            {
                "label": label,
                "median_ms": med[label],
                "samples_ms": samples[label],
                **stats[label],
            }
            for label in labels
        ],
        "check_overhead_ms": overhead,
        "check_overhead_pct_of_c": 100.0 * overhead / med[c_label],
        "blood_minus_c_ms": gap,
    }
    out_path = Path(args.json_out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("| Implementation | Median (ms) | IQR (ms) | 95% t-CI (ms) |")
    print("| --- | ---: | ---: | ---: |")
    for label in labels:
        s = stats[label]
        print(
            f"| {label} | {s['median_ms']:.2f} | {s['iqr_ms']:.2f} | "
            f"[{s['ci95_low_ms']:.2f}, {s['ci95_high_ms']:.2f}] |"
        )
    print(
        f"\nFinite-check overhead (C checked - C default): "
        f"{overhead:.2f} ms ({100.0 * overhead / med[c_label]:.1f}% of C default); "
        f"Blood - C default: {gap:.2f} ms."
    )
    print(f"Parity: {len(parity_fields)} checked fields agree across all rows/runs.")
    print(f"Wrote {out_path.relative_to(ROOT) if out_path.is_relative_to(ROOT) else out_path}")


if __name__ == "__main__":
    main()
