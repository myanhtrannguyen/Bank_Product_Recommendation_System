#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"

stage="${1:-all}"
case "$stage" in
  all|train|bundle) ;;
  *) printf 'Usage: %s [all|train|bundle]\n' "$0" >&2; exit 2 ;;
esac

python_bin="${PYTHON_BIN:-python}"
dataset_dir="${DATASET_DIR:-data/SantanderProductRecommendation}"
preprocessed="${PREPROCESSED_DIR:-$dataset_dir/preprocessed}"
training="${TRAINING_DIR:-$dataset_dir/training}"
baseline="${BASELINE_DIR:-$dataset_dir/baselines/module}"
clusters="${C0_DIR:-$dataset_dir/experiments/segmentation/behavior}"
run_dir="${DEMO_RUN_DIR:-$dataset_dir/experiments/recommendation/demo-feb}"
bundle="${DEMO_BUNDLE_DIR:-$dataset_dir/demo/2016-02}"
scratch="${SCRATCH_DIR:-$run_dir/scratch}"
device="${MODEL_DEVICE:-cuda}"

if [[ "$stage" != train ]]; then
  for input in \
    "$baseline/manifest.json" \
    "$baseline/models/churn/lightgbm.txt" \
    "$baseline/scores/churn/lightgbm_churn/test/2016-02.parquet" \
    "$clusters/manifest.json" \
    "$clusters/assignments/2016-02.parquet" \
    "$clusters/fit_profiles.csv" \
    "$clusters/observed_cluster_transitions.csv"
  do
    if [[ ! -f "$input" ]]; then
      printf 'Missing February demo input: %s\n' "$input" >&2
      exit 1
    fi
  done
  if [[ -e "$bundle" ]]; then
    printf 'Demo bundle path already exists: %s\nSet DEMO_BUNDLE_DIR to a new path.\n' "$bundle" >&2
    exit 1
  fi
fi

if [[ "$stage" != bundle ]]; then
  "$python_bin" -m src.demo.train \
    --preprocessed-dir "$preprocessed" \
    --training-dir "$training" \
    --run-dir "$run_dir" \
    --scratch-dir "$scratch" \
    --device "$device"
fi

if [[ "$stage" != train ]]; then
  "$python_bin" -m src.demo.data \
    --preprocessed-dir "$preprocessed" \
    --training-dir "$training" \
    --baseline-dir "$baseline" \
    --ranking-dir "$run_dir/rankings" \
    --clusters-dir "$clusters" \
    --output-dir "$bundle"
fi
