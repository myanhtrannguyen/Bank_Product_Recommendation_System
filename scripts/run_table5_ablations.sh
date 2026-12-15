#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"

case "${1:-all}" in
  all|segmentation|features) stage="${1:-all}" ;;
  *) printf 'Usage: %s [all|segmentation|features]\n' "$0" >&2; exit 2 ;;
esac

python_bin="${PYTHON_BIN:-python}"
dataset_dir="${DATASET_DIR:-data/SantanderProductRecommendation}"
training_dir="${TRAINING_DIR:-$dataset_dir/training}"
preprocessed_dir="${PREPROCESSED_DIR:-$dataset_dir/preprocessed}"
baseline_dir="${BASELINE_DIR:-$dataset_dir/baselines/module}"
segmentation_dir="${SEGMENTATION_DIR:-$dataset_dir/experiments/segmentation}"
recommendation_dir="$dataset_dir/experiments/recommendation"
benchmark_dir="${BENCHMARK_DIR:-$recommendation_dir/module-benchmark}"
prepared_dir="${PREPARED_DIR:-$benchmark_dir/prepared}"
ablation_dir="${ABLATION_DIR:-$recommendation_dir/feature-ablation}"

if [[ "$stage" != "features" ]]; then
  for scheme in equal behavior; do
    output="$segmentation_dir/$scheme"
    if [[ ! -f "$output/kmeans.joblib" ]]; then
      "$python_bin" -m src.segmentation.kmeans train \
        --training-dir "$training_dir" \
        --config configs/segmentation_graph.yaml \
        --weight-scheme "$scheme" \
        --output-dir "$output"
    fi
    if [[ ! -f "$output/test_metrics.csv" ]]; then
      "$python_bin" -m src.segmentation.kmeans evaluate \
        --artifact "$output/kmeans.joblib" \
        --history-dir "$training_dir/history" \
        --month 2016-02 \
        --output "$output/test_metrics.csv"
    fi
    printf 'Segmentation results for %s: %s\n' "$scheme" "$output"
  done
fi

if [[ "$stage" != "segmentation" ]]; then
  "$python_bin" -m src.recommendation.ablation \
    --benchmark-dir "$benchmark_dir" \
    --prepared-dir "$prepared_dir" \
    --training-dir "$training_dir" \
    --preprocessed-dir "$preprocessed_dir" \
    --baseline-dir "$baseline_dir" \
    --output-dir "$ablation_dir"
fi
