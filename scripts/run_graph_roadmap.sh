#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"

case "${1:-all}" in
  all|segmentation|ranking) stage="${1:-all}" ;;
  *) printf 'Usage: %s [all|segmentation|ranking]\n' "$0" >&2; exit 2 ;;
esac

python_bin="${PYTHON_BIN:-python}"
device="${MODEL_DEVICE:-auto}"
dataset_dir="${DATASET_DIR:-data/SantanderProductRecommendation}"
training_dir="${TRAINING_DIR:-$dataset_dir/training}"
preprocessed_dir="${PREPROCESSED_DIR:-$dataset_dir/preprocessed}"
baseline_dir="${BASELINE_DIR:-$dataset_dir/baselines/module}"
benchmark_dir="${BENCHMARK_DIR:-$dataset_dir/experiments/recommendation/module-benchmark}"
prepared_dir="${PREPARED_DIR:-$benchmark_dir/prepared}"
scheme="${WEIGHT_SCHEME:-initial}"
c0_dir="${C0_DIR:-$dataset_dir/experiments/segmentation/$scheme}"
deep_dir="${DEEP_SEGMENTATION_DIR:-$dataset_dir/experiments/segmentation/deep}"
ranking_dir="${CLUSTER_RANKING_DIR:-$dataset_dir/experiments/recommendation/cluster-assisted}"
config="${GRAPH_CONFIG:-configs/segmentation_extended.yaml}"

if [[ "$stage" != "ranking" ]]; then
  "$python_bin" -m src.segmentation.deep \
    --training-dir "$training_dir" \
    --config "$config" \
    --weight-scheme "$scheme" \
    --output-dir "$deep_dir" \
    --device "$device"
fi

if [[ "$stage" != "segmentation" ]]; then
  if [[ ! -f "$c0_dir/kmeans.joblib" ]]; then
    "$python_bin" -m src.segmentation.kmeans train \
      --training-dir "$training_dir" \
      --weight-scheme "$scheme" \
      --output-dir "$c0_dir"
  fi
  if [[ ! -f "$ranking_dir/cluster_assisted_comparison.csv" ]]; then
    "$python_bin" -m src.recommendation.cluster_assisted \
      --benchmark-dir "$benchmark_dir" \
      --prepared-dir "$prepared_dir" \
      --training-dir "$training_dir" \
      --preprocessed-dir "$preprocessed_dir" \
      --baseline-dir "$baseline_dir" \
      --c0-dir "$c0_dir" \
      --c4-dir "$deep_dir/c4" \
      --config "$config" \
      --output-dir "$ranking_dir" \
      --device "$device"
  fi
fi
