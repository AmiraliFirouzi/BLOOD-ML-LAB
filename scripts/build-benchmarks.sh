#!/bin/sh
# Builds every benchmark binary (Blood --release + C -O3) into results/tmp/ on Linux/macOS.
# Usage: sh scripts/build-benchmarks.sh   (after `. ./scripts/env.sh`)
set -eu
cd "$(dirname "$0")/.."
mkdir -p results/tmp

for name in linear_regression descriptive_stats logistic_regression k_nearest_neighbors k_means k_medoids decision_tree naive_bayes pca mlp; do
    blood build "bench.${name}.main" --release -o "results/tmp/${name}_blood"
done

for name in linear_regression descriptive_stats logistic_regression k_nearest_neighbors k_means k_medoids decision_tree naive_bayes pca mlp; do
    # -lm: the descriptive-statistics baseline uses sqrt and fabs from libm on POSIX systems.
    clang -O3 -o "results/tmp/${name}_c" "benchmarks/c/${name}.c" -lm
done

clang -O3 -o results/tmp/k_nearest_neighbors_peak_c benchmarks/c/k_nearest_neighbors_peak.c -lm

blood build bench.scaling.main --release -o results/tmp/scaling_blood
clang -O3 -o results/tmp/scaling_c benchmarks/c/scaling.c -lm
blood build bench.real_data.main --release -o results/tmp/real_data_blood

if command -v rustc >/dev/null 2>&1; then
    for name in k_means pca mlp; do
        rustc -C opt-level=3 -o "results/tmp/${name}_rust" "benchmarks/rust/${name}.rs"
    done
    echo "Built Rust baselines: results/tmp/{k_means,pca,mlp}_rust"
else
    echo "rustc not found; skipping optional Rust baselines (see docs/SETUP.md)"
fi

echo "Built results/tmp/{linear_regression,descriptive_stats,logistic_regression,k_nearest_neighbors,k_means,k_medoids,decision_tree,naive_bayes,pca,mlp}_{blood,c} plus k_nearest_neighbors_peak_c"
