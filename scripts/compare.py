"""Run one benchmark across its implementations and print a markdown comparison table.

Usage:
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\\build-benchmarks.ps1
    python scripts/compare.py linear_regression --runs 5

Every implementation prints one line of `key=value` tokens (at least `fit_ns`, plus `w`,
`b`, `mse`). Only the timed region inside each program is measured; process startup,
dataset construction and result checking are outside the clock.

Also writes the raw numbers to results/tmp/compare_<benchmark>.json, which
scripts/plot_*.py reads for the timing chart.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ".exe" if os.name == "nt" else ""

BENCHMARKS = {
    "linear_regression": [
        ("Blood 0.0.25 (`--release`)", [str(ROOT / f"results/tmp/linear_regression_blood{EXE}")]),
        ("C (clang 23.1.7, `-O3`)", [str(ROOT / f"results/tmp/linear_regression_c{EXE}")]),
        ("Python + NumPy", [sys.executable, str(ROOT / "benchmarks/python/linear_regression_numpy.py")]),
        ("Python (CPython 3.11)", [sys.executable, str(ROOT / "benchmarks/python/linear_regression.py")]),
    ],
}


def parse_kv(line):
    out = {}
    for token in line.split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        try:
            out[key] = float(value)
        except ValueError:
            out[key] = value
    return out


def run_once(cmd):
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError(f"no output from {cmd}")
    return parse_kv(lines[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("benchmark", choices=sorted(BENCHMARKS))
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--json-out", default=None, help="default: results/tmp/compare_<benchmark>.json")
    args = parser.parse_args()

    rows = []
    for label, cmd in BENCHMARKS[args.benchmark]:
        samples = []
        first = None
        for _ in range(args.runs):
            kv = run_once(cmd)
            if "fit_ns" not in kv:
                raise RuntimeError(f"{label}: output has no fit_ns: {kv}")
            if first is None:
                first = kv
            samples.append(kv["fit_ns"] / 1e6)
        rows.append((label, samples, first))

    fastest = min(statistics.median(samples) for _, samples, _ in rows)

    print(f"### Benchmark: `{args.benchmark}` ({args.runs} runs, fit only, milliseconds)\n")
    print("| Implementation | Min | Median | Mean | Slowdown | w | b | mse |")
    print("| --- | ---: | ---: | ---: | ---: | --- | --- | --- |")
    report = []
    for label, samples, first in rows:
        med = statistics.median(samples)
        print(
            f"| {label} | {min(samples):.2f} | {med:.2f} | {statistics.mean(samples):.2f} | "
            f"{med / fastest:.1f}x | {first.get('w')} | {first.get('b')} | {first.get('mse')} |"
        )
        report.append(
            {
                "label": label.replace("`", ""),
                "min_ms": min(samples),
                "median_ms": med,
                "mean_ms": statistics.mean(samples),
                "slowdown": med / fastest,
                "w": first.get("w"),
                "b": first.get("b"),
                "mse": first.get("mse"),
            }
        )

    out_path = Path(args.json_out) if args.json_out else ROOT / f"results/tmp/compare_{args.benchmark}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"benchmark": args.benchmark, "runs": args.runs, "results": report}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Numerical parity: w, b and mse must agree across implementations (tolerance 1e-12).
    print("\n**Parity:** ", end="")
    ok = True
    for field in ("w", "b", "mse"):
        values = [first[field] for _, _, first in rows if field in first]
        if values and max(values) - min(values) > 1e-12:
            ok = False
    print("w, b and mse agree across all implementations (|diff| <= 1e-12)." if ok else "MISMATCH between implementations.")


if __name__ == "__main__":
    main()
