"""Run the scaling study across Blood, C, and NumPy and verify parity at every size.

Run after scripts/build-benchmarks.ps1 / .sh:
    python scripts/scaling_study.py [--json-out results/tmp/scaling.json] [--repeats 5]

The three programs print one key=value line per scenario with `fit_ns`; this driver
runs the full scenario matrix `--repeats` times (default 5, at least five for the
sub-50 ms points), stores every sample and the median `fit_ns` per language/scenario,
checks discrete/continuous agreement across languages and repetitions, and writes JSON
for scripts/plot_supplement.py.
"""

import argparse
import datetime
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ".exe" if os.name == "nt" else ""
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare  # noqa: E402

COMMANDS = {
    "blood": [str(ROOT / f"results/tmp/scaling_blood{EXE}")],
    "c": [str(ROOT / f"results/tmp/scaling_c{EXE}")],
    "numpy": [sys.executable, str(ROOT / "benchmarks/python/scaling.py")],
}


def parse_lines(output):
    entries = []
    for line in output.splitlines():
        line = line.strip()
        if not line:
            continue
        kv = compare.parse_kv(line)
        if "algo" not in kv or "fit_ns" not in kv:
            raise RuntimeError(f"unexpected scaling line: {line}")
        entries.append(kv)
    return entries


def scenario_key(kv):
    algo = kv["algo"]
    if algo == "knn":
        return (algo, kv["n_train"])
    if algo == "kmeans":
        return (algo, kv["n"])
    if algo == "pca_n":
        return (algo, kv["n"])
    if algo == "pca_d":
        return (algo, kv["dims"])
    raise RuntimeError(f"unknown scaling algo: {algo}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json-out", default=str(ROOT / "results/tmp/scaling.json"))
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        raise SystemExit("--repeats must be at least 1")

    collected = {}
    for _ in range(args.repeats):
        for lang, cmd in COMMANDS.items():
            proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
            for kv in parse_lines(proc.stdout):
                key = scenario_key(kv)
                collected.setdefault(key, {}).setdefault(lang, []).append(kv)

    max_accuracy_diff = 0.0
    max_inertia_rel = 0.0
    max_pca_ratio_rel = 0.0
    max_pca_total_rel = 0.0
    scenarios = []
    for key in sorted(collected, key=lambda k: (k[0], int(k[1]))):
        algo, size = key
        per_lang = collected[key]
        missing = set(COMMANDS) - set(per_lang)
        if missing:
            raise RuntimeError(f"missing languages for {key}: {sorted(missing)}")
        for lang in COMMANDS:
            if len(per_lang[lang]) != args.repeats:
                raise RuntimeError(
                    f"{key} {lang}: expected {args.repeats} runs, got {len(per_lang[lang])}"
                )
        runs = {}
        for lang in COMMANDS:
            samples = per_lang[lang]
            times = [int(kv["fit_ns"]) for kv in samples]
            representative = dict(samples[0])
            representative["fit_ns"] = int(statistics.median(times))
            representative["fit_samples_ns"] = times
            representative["fit_repeats"] = len(times)
            runs[lang] = representative
        if algo == "knn":
            accus = [kv["accuracy"] for l in COMMANDS for kv in per_lang[l]]
            preds = [kv["predicted_true"] for l in COMMANDS for kv in per_lang[l]]
            if len(set(preds)) != 1 or not compare.values_agree(accus):
                raise RuntimeError(f"kNN parity failed at n={size}: {accus} {preds}")
            max_accuracy_diff = max(max_accuracy_diff, max(accus) - min(accus))
            params = {"n_train": size, "n_query": runs["blood"]["n_query"], "k": runs["blood"]["k"]}
        elif algo == "kmeans":
            iters = [kv["iterations"] for l in COMMANDS for kv in per_lang[l]]
            inertias = [float(kv["inertia"]) for l in COMMANDS for kv in per_lang[l]]
            if len(set(iters)) != 1 or not compare.values_agree(inertias):
                raise RuntimeError(f"k-means parity failed at n={size}: {iters} {inertias}")
            rel = (max(inertias) - min(inertias)) / max(abs(x) for x in inertias)
            max_inertia_rel = max(max_inertia_rel, rel)
            params = {
                "n": size,
                "dims": runs["blood"]["dims"],
                "k": runs["blood"]["k"],
                "iterations": runs["blood"]["iterations"],
            }
        else:
            iters = [kv["iterations"] for l in COMMANDS for kv in per_lang[l]]
            ratios = [float(kv["ratio_0"]) for l in COMMANDS for kv in per_lang[l]]
            totals = [float(kv["total_variance"]) for l in COMMANDS for kv in per_lang[l]]
            if len(set(iters)) != 1 or not compare.values_agree(ratios) or not compare.values_agree(totals):
                raise RuntimeError(f"PCA parity failed at {key}: {iters} {ratios} {totals}")
            max_pca_ratio_rel = max(
                max_pca_ratio_rel,
                (max(ratios) - min(ratios)) / max(abs(x) for x in ratios),
            )
            max_pca_total_rel = max(
                max_pca_total_rel,
                (max(totals) - min(totals)) / max(abs(x) for x in totals),
            )
            params = {
                "n": runs["blood"]["n"],
                "dims": runs["blood"]["dims"],
                "components": runs["blood"]["components"],
                "iterations": runs["blood"]["iterations"],
            }
        scenarios.append({"algo": algo, "size": size, "params": params, "runs": runs})

    payload = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "platform": sys.platform,
        "repeats": args.repeats,
        "scenarios": scenarios,
        "parity": {
            "knn_max_accuracy_diff": max_accuracy_diff,
            "kmeans_max_relative_inertia_diff": max_inertia_rel,
            "pca_max_relative_ratio_diff": max_pca_ratio_rel,
            "pca_max_relative_total_diff": max_pca_total_rel,
        },
    }
    out_path = Path(args.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"Scaling timings are medians of {args.repeats} runs per scenario/language.")
    print("| Scenario | Size | Blood (ms) | C (ms) | NumPy (ms) |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for item in scenarios:
        runs = item["runs"]
        size = item["size"]
        print(
            f"| {item['algo']} | {size} | {runs['blood']['fit_ns'] / 1e6:.3f} | "
            f"{runs['c']['fit_ns'] / 1e6:.3f} | {runs['numpy']['fit_ns'] / 1e6:.3f} |"
        )
    print(
        f"\nParity: kNN max |accuracy diff|={max_accuracy_diff:.3g}; "
        f"k-means max relative inertia diff={max_inertia_rel:.3g}; "
        f"PCA max relative ratio diff={max_pca_ratio_rel:.3g}, "
        f"total variance diff={max_pca_total_rel:.3g}."
    )
    print(f"Wrote {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
