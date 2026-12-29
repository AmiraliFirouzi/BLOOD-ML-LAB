"""Run the Blood real-dataset pipeline on WDBC and Ionosphere and verify PCA/background.

Run after scripts/build-benchmarks.ps1 / .sh:
    python scripts/real_data_study.py [--json-out results/tmp/real_data.json]

The Blood binary performs the full CSV parse, stratified split, standardization, PCA,
and classifier training/evaluation. This driver independently recomputes the split,
standardized covariance eigenvalues, PCA explained-variance ratios, and majority accuracy
with NumPy, checks the Blood PCA ratios, and writes JSON for plotting.
"""

import argparse
import csv
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EXE = ".exe" if os.name == "nt" else ""
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare  # noqa: E402

DATASETS = [
    {
        "name": "wdbc",
        "csv": "datasets/wdbc.csv",
        "dims": 30,
        "positive": "M",
        "title": "Breast Cancer Wisconsin (Diagnostic)",
        "source": "UCI Machine Learning Repository, dataset 17, DOI 10.24432/C5DW2B",
        "license": "CC BY 4.0",
    },
    {
        "name": "ionosphere",
        "csv": "datasets/ionosphere.csv",
        "dims": 34,
        "positive": "g",
        "title": "Johns Hopkins Ionosphere",
        "source": "UCI Machine Learning Repository, dataset 52, DOI 10.24432/C5W01B",
        "license": "CC BY 4.0",
    },
]


def reference_pca(csv_path, dims, positive):
    with open(csv_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))[1:]
    x = np.array([[float(v) for v in row[:dims]] for row in rows], dtype=np.float64)
    y = np.array([row[dims] == positive for row in rows], dtype=bool)
    train_idx, test_idx = [], []
    seen = {False: 0, True: 0}
    for i, label in enumerate(y):
        c = seen[bool(label)]
        seen[bool(label)] += 1
        (test_idx if c % 4 == 0 else train_idx).append(i)
    train_idx = np.array(train_idx)
    test_idx = np.array(test_idx)
    mean = x[train_idx].mean(axis=0)
    std = x[train_idx].std(axis=0)
    std = np.where(std > 1e-12, std, 1.0)
    train_std = (x[train_idx] - mean) / std
    cov = (train_std.T @ train_std) / len(train_idx)
    eigvals = np.linalg.eigvalsh(cov)[::-1]
    total = float(np.trace(cov))
    majority = bool(y[train_idx].sum() * 2 >= len(train_idx))
    majority_acc = float(np.mean(y[test_idx] == majority))
    return {
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "pca_ratio_0": float(eigvals[0] / total),
        "pca_ratio_1": float(eigvals[1] / total),
        "total_variance": total,
        "majority_accuracy": majority_acc,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json-out", default=str(ROOT / "results/tmp/real_data.json"))
    args = parser.parse_args()

    binary = ROOT / f"results/tmp/real_data_blood{EXE}"
    if not binary.exists():
        raise SystemExit(f"missing {binary}; build benchmarks first")
    records = []
    for spec in DATASETS:
        csv_rel = spec["csv"]
        cmd = [str(binary), csv_rel, str(spec["dims"]), spec["positive"], spec["name"]]
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        kv = compare.parse_kv(lines[-1])
        ref = reference_pca(ROOT / csv_rel, spec["dims"], spec["positive"])
        ratio_diff = max(
            abs(kv["pca_ratio_0"] - ref["pca_ratio_0"]),
            abs(kv["pca_ratio_1"] - ref["pca_ratio_1"]),
        )
        if ratio_diff > 1e-9:
            raise RuntimeError(f"{spec['name']}: Blood PCA ratios disagree with NumPy by {ratio_diff}")
        if abs(kv["majority_accuracy"] - ref["majority_accuracy"]) > 1e-12:
            raise RuntimeError(f"{spec['name']}: majority accuracy mismatch")
        if (kv["n_train"], kv["n_test"]) != (ref["n_train"], ref["n_test"]):
            raise RuntimeError(f"{spec['name']}: split mismatch")
        record = {
            "name": spec["name"],
            "title": spec["title"],
            "source": spec["source"],
            "license": spec["license"],
            "dims": spec["dims"],
            "blood": kv,
            "numpy_pca_reference": ref,
            "pca_ratio_max_diff": ratio_diff,
        }
        records.append(record)
        print(
            f"| {spec['name']} | {kv['n_train']}/{kv['n_test']} | "
            f"{kv['pca_ratio_0']:.4f}/{kv['pca_ratio_1']:.4f} | "
            f"{kv['majority_accuracy']:.4f} | {kv['logistic_accuracy']:.4f} | "
            f"{kv['nb_accuracy']:.4f} | {kv['knn_accuracy']:.4f} | "
            f"{kv['tree_accuracy']:.4f} | {kv['mlp_accuracy']:.4f} |"
        )
        print(f"  PCA ratio difference vs NumPy eigenvalue reference: {ratio_diff:.3g}")

    payload = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "platform": sys.platform,
        "datasets": records,
    }
    out_path = Path(args.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
