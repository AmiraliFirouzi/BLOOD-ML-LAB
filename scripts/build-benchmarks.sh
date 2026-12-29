#!/bin/sh
# Builds every benchmark binary (Blood --release + C -O3) into results/tmp/ on Linux/macOS.
# Usage: sh scripts/build-benchmarks.sh   (after `. ./scripts/env.sh`)
set -eu
cd "$(dirname "$0")/.."
mkdir -p results/tmp

for name in linear_regression descriptive_stats logistic_regression k_nearest_neighbors k_means decision_tree naive_bayes pca mlp; do
    blood build "bench.${name}.main" --release -o "results/tmp/${name}_blood"
done

for name in linear_regression descriptive_stats logistic_regression k_nearest_neighbors k_means decision_tree naive_bayes pca mlp; do
    # -lm: the descriptive-statistics baseline uses sqrt and fabs from libm on POSIX systems.
    clang -O3 -o "results/tmp/${name}_c" "benchmarks/c/${name}.c" -lm
done

echo "Built results/tmp/{linear_regression,descriptive_stats,logistic_regression,k_nearest_neighbors,k_means,decision_tree,naive_bayes,pca,mlp}_{blood,c}"
