#!/bin/sh
# Builds every benchmark binary (Blood --release + C -O3) into results/tmp/ on Linux/macOS.
# Usage: sh scripts/build-benchmarks.sh   (after `. ./scripts/env.sh`)
set -eu
cd "$(dirname "$0")/.."
mkdir -p results/tmp
blood build bench.linear_regression.main --release -o results/tmp/linear_regression_blood
clang -O3 -o results/tmp/linear_regression_c benchmarks/c/linear_regression.c
echo "Built results/tmp/linear_regression_blood and results/tmp/linear_regression_c"
