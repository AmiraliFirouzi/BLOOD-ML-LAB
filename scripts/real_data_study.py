"""Run the Blood real-dataset pipeline on WDBC and Ionosphere and verify provenance/PCA.

Run after scripts/build-benchmarks.ps1 / .sh:
    python scripts/real_data_study.py [--seeds 10] [--json-out results/tmp/real_data.json]

The Blood binary performs the full CSV parse, split, standardization, PCA, and classifier
training/evaluation. The deterministic systematic split (every fourth sample per class) is
kept as a reproducibility smoke test. The main evidence uses repeated seeded stratified
75/25 splits (default 10 seeds); this driver computes the matching NumPy PCA eigenvalue
reference for every split, verifies committed dataset SHA-256 checksums, and reports mean,
sample standard deviation, and percentile-bootstrap 95% CIs across seeds. The study remains
a two-principal-component pipeline pilot because the current Blood classifiers take two
features (tracked in docs/BACKLOG.md GEN-09).
"""

import argparse
import csv
import datetime
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EXE = ".exe" if os.name == "nt" else ""
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare  # noqa: E402

MASK = (1 << 64) - 1
GAMMA = 11400714819323198485
MIX1 = 13787848793156543929
MIX2 = 10723151780598845931
UNIT_SCALE = 0.00000000000000011102230246251565

DATASETS = [
    {
        "name": "wdbc",
        "csv": "datasets/wdbc.csv",
        "dims": 30,
        "positive": "M",
        "sha256": "9dc3ead392926fbfab60899eb1d77efc3bd03afe10b3d8d9800319ae64866896",
        "title": "Breast Cancer Wisconsin (Diagnostic)",
        "source": "UCI Machine Learning Repository, dataset 17, DOI 10.24432/C5DW2B",
        "license": "CC BY 4.0",
    },
    {
        "name": "ionosphere",
        "csv": "datasets/ionosphere.csv",
        "dims": 34,
        "positive": "g",
        "sha256": "a0fc5e23b417f45b099955915a3d246d9731a68cf6792e5e8538fb2f14f8c6e0",
        "title": "Johns Hopkins Ionosphere",
        "source": "UCI Machine Learning Repository, dataset 52, DOI 10.24432/C5W01B",
        "license": "CC BY 4.0",
    },
]

METRICS = [
    "majority_accuracy",
    "logistic_accuracy",
    "logistic_log_loss",
    "nb_accuracy",
    "nb_log_loss",
    "knn_accuracy",
    "tree_accuracy",
    "mlp_accuracy",
    "mlp_log_loss",
]


class SplitMix64:
    """Matches Blood `std.rand.seeded`: SplitMix64 with rejection rule for below(n)."""

    def __init__(self, seed):
        self.state = seed & MASK

    def next(self):
        self.state = (self.state + GAMMA) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * MIX1) & MASK
        z = ((z ^ (z >> 27)) * MIX2) & MASK
        return z ^ (z >> 31)

    def below(self, n):
        skip = (1 << 64) % n
        while True:
            x = self.next()
            if x >= skip:
                return x % n


def shuffle_class(indices, seed):
    rng = SplitMix64(seed)
    values = list(indices)
    n = len(values)
    if n > 1:
        for step in range(n):
            i = n - 1 - step
            j = rng.below(i + 1)
            if i != j:
                values[i], values[j] = values[j], values[i]
    return values


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_canonical_csv(path):
    """Hash committed CSV bytes with CRLF normalized to LF (canonical Git blob bytes)."""
    raw = path.read_bytes()
    if b"\r\n" in raw:
        if b"\n" in raw.replace(b"\r\n", b""):
            raise RuntimeError(f"{path}: mixed CRLF and LF line endings")
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def split_indices(y, seed=None):
    false_idx = [i for i, label in enumerate(y) if not label]
    true_idx = [i for i, label in enumerate(y) if label]
    if seed is None:
        train_idx, test_idx = [], []
        seen = {False: 0, True: 0}
        for i, label in enumerate(y):
            c = seen[bool(label)]
            seen[bool(label)] += 1
            (test_idx if c % 4 == 0 else train_idx).append(i)
        return np.array(train_idx), np.array(test_idx)
    shuffled_false = shuffle_class(false_idx, seed)
    shuffled_true = shuffle_class(true_idx, seed + 1000003)
    train_idx, test_idx = [], []
    for values in (shuffled_false, shuffled_true):
        n = len(values)
        cut = n - n // 4
        train_idx.extend(values[:cut])
        test_idx.extend(values[cut:])
    return np.array(train_idx), np.array(test_idx)


def reference_pca(csv_path, dims, positive, seed=None):
    with open(csv_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))[1:]
    x = np.array([[float(v) for v in row[:dims]] for row in rows], dtype=np.float64)
    y = np.array([row[dims] == positive for row in rows], dtype=bool)
    train_idx, test_idx = split_indices(y, seed)
    mean = x[train_idx].mean(axis=0)
    std = x[train_idx].std(axis=0)
    std = np.where(std > 1e-12, std, 1e-12)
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


def bootstrap_mean_ci(values, seed, resamples=2000):
    if len(values) < 2:
        return values[0], values[0]
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        means.append(statistics.mean(values[i] for i in idx))
    means.sort()
    return compare.percentile(means, 0.025), compare.percentile(means, 0.975)


def run_binary(binary, spec, seed=None):
    cmd = [str(binary), spec["csv"], str(spec["dims"]), spec["positive"], spec["name"]]
    if seed is not None:
        cmd.append(str(seed))
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return compare.parse_kv(lines[-1])


def verify_against_reference(kv, ref, label):
    ratio_diff = max(
        abs(kv["pca_ratio_0"] - ref["pca_ratio_0"]),
        abs(kv["pca_ratio_1"] - ref["pca_ratio_1"]),
    )
    if ratio_diff > 1e-9:
        raise RuntimeError(f"{label}: Blood PCA ratios disagree with NumPy by {ratio_diff}")
    if abs(kv["majority_accuracy"] - ref["majority_accuracy"]) > 1e-12:
        raise RuntimeError(f"{label}: majority accuracy mismatch")
    if (kv["n_train"], kv["n_test"]) != (ref["n_train"], ref["n_test"]):
        raise RuntimeError(f"{label}: split mismatch {kv['n_train']}/{kv['n_test']} vs {ref['n_train']}/{ref['n_test']}")
    return ratio_diff


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json-out", default=str(ROOT / "results/tmp/real_data.json"))
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=1)
    args = parser.parse_args()

    binary = ROOT / f"results/tmp/real_data_blood{EXE}"
    if not binary.exists():
        raise SystemExit(f"missing {binary}; build benchmarks first")
    records = []
    for spec in DATASETS:
        csv_rel = spec["csv"]
        csv_path = ROOT / csv_rel
        actual_sha = sha256_canonical_csv(csv_path)
        if actual_sha != spec["sha256"]:
            raise RuntimeError(f"{csv_rel}: SHA-256 mismatch: {actual_sha} != {spec['sha256']}")

        smoke = run_binary(binary, spec)
        if smoke.get("split") != "systematic":
            raise RuntimeError(f"{spec['name']}: expected systematic smoke split")
        smoke_ref = reference_pca(csv_path, spec["dims"], spec["positive"], seed=None)
        smoke_diff = verify_against_reference(smoke, smoke_ref, f"{spec['name']} smoke")

        seeds = list(range(args.seed_start, args.seed_start + args.seeds))
        seeded_runs = []
        for seed in seeds:
            kv = run_binary(binary, spec, seed)
            if kv.get("split") != "seeded" or kv.get("seed") != seed:
                raise RuntimeError(f"{spec['name']} seed {seed}: unexpected split/seed metadata")
            ref = reference_pca(csv_path, spec["dims"], spec["positive"], seed=seed)
            ratio_diff = verify_against_reference(kv, ref, f"{spec['name']} seed {seed}")
            seeded_runs.append({"seed": seed, "blood": kv, "pca_ratio_max_diff": ratio_diff})

        repeated = {}
        for metric in METRICS:
            values = [float(run["blood"][metric]) for run in seeded_runs]
            mean = statistics.mean(values)
            stdev = statistics.stdev(values) if len(values) > 1 else 0.0
            ci_low, ci_high = bootstrap_mean_ci(values, 1000 + spec["dims"] + len(metric))
            repeated[metric] = {
                "mean": mean,
                "stdev": stdev,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
            }

        record = {
            "name": spec["name"],
            "title": spec["title"],
            "source": spec["source"],
            "license": spec["license"],
            "dims": spec["dims"],
            "sha256": actual_sha,
            "blood": smoke,
            "numpy_pca_reference": smoke_ref,
            "pca_ratio_max_diff": smoke_diff,
            "seeded_runs": seeded_runs,
            "repeated": repeated,
        }
        records.append(record)

        print(
            f"| {spec['name']} | systematic smoke | {smoke['n_train']}/{smoke['n_test']} | "
            f"{smoke['majority_accuracy']:.4f} | {smoke['logistic_accuracy']:.4f} | "
            f"{smoke['nb_accuracy']:.4f} | {smoke['knn_accuracy']:.4f} | "
            f"{smoke['tree_accuracy']:.4f} | {smoke['mlp_accuracy']:.4f} | "
            f"{smoke_diff:.3g} |"
        )
        print(
            f"| {spec['name']} | {len(seeds)} seeded splits | "
            f"{repeated['majority_accuracy']['mean']:.4f} ± "
            f"{repeated['majority_accuracy']['stdev']:.4f} | "
            f"{repeated['logistic_accuracy']['mean']:.4f} ± "
            f"{repeated['logistic_accuracy']['stdev']:.4f} | "
            f"{repeated['nb_accuracy']['mean']:.4f} ± "
            f"{repeated['nb_accuracy']['stdev']:.4f} | "
            f"{repeated['knn_accuracy']['mean']:.4f} ± "
            f"{repeated['knn_accuracy']['stdev']:.4f} | "
            f"{repeated['tree_accuracy']['mean']:.4f} ± "
            f"{repeated['tree_accuracy']['stdev']:.4f} | "
            f"{repeated['mlp_accuracy']['mean']:.4f} ± "
            f"{repeated['mlp_accuracy']['stdev']:.4f} | - |"
        )
        print(
            f"  {spec['name']} repeat-mean bootstrap 95% CIs: "
            f"majority [{repeated['majority_accuracy']['ci95_low']:.4f}, {repeated['majority_accuracy']['ci95_high']:.4f}], "
            f"logistic [{repeated['logistic_accuracy']['ci95_low']:.4f}, {repeated['logistic_accuracy']['ci95_high']:.4f}], "
            f"NB [{repeated['nb_accuracy']['ci95_low']:.4f}, {repeated['nb_accuracy']['ci95_high']:.4f}], "
            f"kNN [{repeated['knn_accuracy']['ci95_low']:.4f}, {repeated['knn_accuracy']['ci95_high']:.4f}], "
            f"tree [{repeated['tree_accuracy']['ci95_low']:.4f}, {repeated['tree_accuracy']['ci95_high']:.4f}], "
            f"MLP [{repeated['mlp_accuracy']['ci95_low']:.4f}, {repeated['mlp_accuracy']['ci95_high']:.4f}]"
        )
        print(
            f"  {spec['name']} log-loss mean ± SD: logistic "
            f"{repeated['logistic_log_loss']['mean']:.4f} ± {repeated['logistic_log_loss']['stdev']:.4f}, "
            f"NB {repeated['nb_log_loss']['mean']:.4f} ± {repeated['nb_log_loss']['stdev']:.4f}, "
            f"MLP {repeated['mlp_log_loss']['mean']:.4f} ± {repeated['mlp_log_loss']['stdev']:.4f}"
        )

    payload = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "platform": sys.platform,
        "datasets": records,
    }
    out_path = Path(args.json_out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path.relative_to(ROOT) if out_path.is_relative_to(ROOT) else out_path}")


if __name__ == "__main__":
    main()
