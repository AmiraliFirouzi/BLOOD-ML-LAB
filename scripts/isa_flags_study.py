"""ISA-flag control experiment: aligned x86-64-v3 C/Rust vs default targets and Blood.

Blood's backend compiles with `-O3 -march=x86-64-v3 -ffp-contract=off`. This script
recompiles the C and Rust fixed-size baselines with matching flags
(`clang -O3 -march=x86-64-v3 -ffp-contract=off`,
`rustc -C opt-level=3 -C target-cpu=x86-64-v3`), runs a randomized/interleaved comparison
for k-means, PCA, and MLP, and measures aligned C on the scaling study's PCA d=256 point.
The Blood d=256 value comes from the same `results/tmp/scaling.json` produced by
`scripts/scaling_study.py` (run that first). Run after building benchmarks:
    python scripts/isa_flags_study.py [--runs 20] [--scaling-repeats 5]
"""

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ".exe" if os.name == "nt" else ""
OUT_DIR = ROOT / "results/tmp/isa"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare  # noqa: E402


def build_aligned(name, rust_available):
    c_out = OUT_DIR / f"{name}_c_aligned{EXE}"
    c_cmd = [
        "clang", "-O3", "-march=x86-64-v3", "-ffp-contract=off",
        "-o", str(c_out), str(ROOT / f"benchmarks/c/{name}.c"),
    ]
    if os.name != "nt":
        c_cmd.append("-lm")
    subprocess.run(c_cmd, cwd=ROOT, check=True)
    if not rust_available:
        return c_out, None, c_cmd, None
    r_out = OUT_DIR / f"{name}_rust_aligned{EXE}"
    r_cmd = [
        "rustc", "-C", "opt-level=3", "-C", "target-cpu=x86-64-v3",
        "-o", str(r_out), str(ROOT / f"benchmarks/rust/{name}.rs"),
    ]
    subprocess.run(r_cmd, cwd=ROOT, check=True)
    return c_out, r_out, c_cmd, r_cmd


def build_aligned_scaling():
    out = OUT_DIR / f"scaling_c_aligned{EXE}"
    cmd = [
        "clang", "-O3", "-march=x86-64-v3", "-ffp-contract=off",
        "-o", str(out), str(ROOT / "benchmarks/c/scaling.c"),
    ]
    if os.name != "nt":
        cmd.append("-lm")
    subprocess.run(cmd, cwd=ROOT, check=True)
    return out, cmd


def parse_scaling_output(text):
    entries = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        kv = compare.parse_kv(line)
        if "algo" in kv and "fit_ns" in kv:
            entries.append(kv)
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--scaling-repeats", type=int, default=5)
    parser.add_argument("--json-out", default=str(ROOT / "results/tmp/isa_flags.json"))
    args = parser.parse_args()

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)

    c_version = compare.clang_version()
    rust_available = shutil.which("rustc") is not None
    labels = [
        "Blood (v3 flags)",
        f"C default (clang {c_version}, -O3)",
        f"C aligned (clang {c_version}, -O3 -march=x86-64-v3 -ffp-contract=off)",
    ]
    if rust_available:
        labels += [
            "Rust default (rustc -C opt-level=3)",
            "Rust aligned (rustc -C opt-level=3 -C target-cpu=x86-64-v3)",
        ]
    workload_results = {}
    for name, title in (("k_means", "k-means"), ("pca", "PCA"), ("mlp", "MLP")):
        c_out, r_out, c_cmd, r_cmd = build_aligned(name, rust_available)
        blood = ROOT / f"results/tmp/{name}_blood{EXE}"
        c_def = ROOT / f"results/tmp/{name}_c{EXE}"
        for path in (blood, c_def, c_out):
            if not path.exists():
                raise SystemExit(f"missing binary: {path}; run scripts/build-benchmarks first")
        cmds = [[str(blood)], [str(c_def)], [str(c_out)]]
        if rust_available:
            r_def = ROOT / f"results/tmp/{name}_rust{EXE}"
            if not r_def.exists() or not r_out.exists():
                raise SystemExit(f"missing Rust binary for {name}")
            cmds += [[str(r_def)], [str(r_out)]]
        for _ in range(args.warmups):
            for cmd in cmds:
                compare.run_once(cmd)
        orders = compare.interleaved_orders(labels, args.runs, 20261230)
        samples = {label: [] for label in labels}
        outputs = {label: [] for label in labels}
        for order in orders:
            for label in order:
                idx = labels.index(label)
                kv = compare.run_once(cmds[idx])
                samples[label].append(kv["fit_ns"] / 1e6)
                outputs[label].append(kv)
        parity_fields = sorted(set(outputs[labels[0]][0]) - {"lang", "fit_ns"})
        for field in parity_fields:
            values = [run[field] for label in labels for run in outputs[label]]
            if not compare.values_agree(values):
                raise RuntimeError(f"{name} parity failure on {field}")
        stats = {label: compare.dispersion_stats(samples[label]) for label in labels}
        workload_results[name] = {
            "title": title,
            "aligned_c_build_command": c_cmd,
            "aligned_rust_build_command": r_cmd,
            "parity_fields": parity_fields,
            "rows": [
                {
                    "label": label,
                    "median_ms": stats[label]["median_ms"],
                    **stats[label],
                    "samples_ms": samples[label],
                }
                for label in labels
            ],
        }
        print(f"\n### {title} ({args.runs} randomized/interleaved runs, {args.warmups} warm-ups)\n")
        print("| Implementation | Median (ms) | IQR (ms) | 95% t-CI (ms) |")
        print("| --- | ---: | ---: | ---: |")
        for label in labels:
            s = stats[label]
            print(
                f"| {label} | {s['median_ms']:.2f} | {s['iqr_ms']:.2f} | "
                f"[{s['ci95_low_ms']:.2f}, {s['ci95_high_ms']:.2f}] |"
            )

    # PCA d=256: aligned C scaling vs scaling.json's Blood/default-C median.
    scaling_json = ROOT / "results/tmp/scaling.json"
    if not scaling_json.exists():
        raise SystemExit("missing results/tmp/scaling.json; run scripts/scaling_study.py first")
    scaling = json.loads(scaling_json.read_text(encoding="utf-8"))
    item = next(
        sc for sc in scaling["scenarios"]
        if sc["algo"] == "pca_d" and int(sc["size"]) == 256
    )
    blood_256 = item["runs"]["blood"]["fit_ns"] / 1e6
    c_def_256 = item["runs"]["c"]["fit_ns"] / 1e6
    c_def_256_samples = [ns / 1e6 for ns in item["runs"]["c"].get("fit_samples_ns", [])]
    aligned_scaling, scaling_cmd = build_aligned_scaling()
    aligned_samples = []
    aligned_outputs = []
    for _ in range(args.scaling_repeats):
        proc = subprocess.run(
            [str(aligned_scaling)], cwd=ROOT, capture_output=True, text=True, check=True
        )
        entries = parse_scaling_output(proc.stdout)
        match = next(
            kv for kv in entries
            if kv["algo"] == "pca_d" and int(kv["dims"]) == 256
        )
        aligned_samples.append(match["fit_ns"] / 1e6)
        aligned_outputs.append(match)
    reference = item["runs"]["blood"]
    for field in ("iterations", "total_variance", "ratio_0"):
        values = [row[field] for row in aligned_outputs] + [reference[field]]
        if not compare.values_agree(values):
            raise RuntimeError(f"PCA d=256 parity failure on {field}: {values}")
    annotated = {
        "title": "PCA scaling d=256 (n=10,000)",
        "aligned_c_build_command": scaling_cmd,
        "runs": args.scaling_repeats,
        "rows": [
            {"label": "Blood (v3 flags)", "median_ms": blood_256},
            {"label": "C default (clang -O3)", "median_ms": c_def_256, "samples_ms": c_def_256_samples},
            {
                "label": "C aligned (clang -O3 -march=x86-64-v3 -ffp-contract=off)",
                "median_ms": statistics.median(aligned_samples),
                "samples_ms": aligned_samples,
            },
        ],
    }
    workload_results["pca_d256"] = annotated
    print("\n### PCA scaling d=256 (n=10,000; scaling study medians)\n")
    print("| Implementation | Median (ms) |")
    print("| --- | ---: |")
    for row in annotated["rows"]:
        print(f"| {row['label']} | {row['median_ms']:.2f} |")

    payload = {
        "platform": sys.platform,
        "blood_build_flags": "-O3 -march=x86-64-v3 -ffp-contract=off",
        "runs": args.runs,
        "warmups": args.warmups,
        "order_seed": 20261230,
        "workloads": workload_results,
    }
    out_path = Path(args.json_out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path.relative_to(ROOT) if out_path.is_relative_to(ROOT) else out_path}")


if __name__ == "__main__":
    main()
