"""Export full product scores from completed baseline GBM models for a compatible run."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..baselines.data import HistoryScorer, Partition, parquet_batches, read_json, write_json
from ..baselines.estimators import booster_scores, import_lightgbm
from ..experiment_io import fingerprint, staged_directory
from ..pre_processing.preprocess import DATA_DIR
from .contract import PreparedData, rankings_frame, score_rows
from ..baselines.metrics import top_candidates


def export(data, baseline, training, destination, split, batch_size, threads):
    manifest_path = baseline / "manifest.json"
    spec = read_json(manifest_path)["tasks"]["recommendation"]
    if "lightgbm_products" not in spec["models"]:
        raise ValueError("The baseline run has no recommendation LightGBM models.")
    for role in ("train", "valid", "test"):
        trained_months = [entry["as_of_month"] for entry in spec["partitions"][role]]
        if trained_months != data.manifest["months"][role]:
            raise ValueError(f"GBM {role} months differ from the prepared NN protocol.")
        for entry in spec["partitions"][role]:
            baseline_month = pd.Period(entry["as_of_month"], freq="M")
            if entry["target_month"] != str(baseline_month + 1):
                raise ValueError("The baseline recommendation horizons are misaligned.")
    if tuple(read_json(manifest_path)["products_in_tie_break_order"]) != data.products:
        raise ValueError("The baseline GBM product order differs from the NN product order.")

    state_path = baseline / "models" / "recommendation" / "feature_preprocessor.json"
    training_state = read_json(state_path)
    if training_state["feature_columns"] != spec["feature_columns"]:
        raise ValueError("The baseline preprocessing schema differs from its manifest.")
    product_dir = state_path.parent
    selection_path = product_dir / "product_selection.json"
    selection = read_json(selection_path)
    lgb = import_lightgbm()
    models = []
    model_files = [manifest_path, state_path, selection_path]
    for product in data.products:
        valid_model = selection[product]["method"] == "lightgbm"
        model_path = product_dir / f"{product}.txt"
        models.append(lgb.Booster(model_file=str(model_path)) if valid_model else None)
        if valid_model:
            model_files.append(model_path)
    baseline_id = fingerprint(model_files)["sha256"][:16]
    version = f"gbm-{baseline_id}"
    scorer = HistoryScorer(training, training_state, data.products, batch_size)
    fallback = np.asarray(data.manifest["fallback_scores"], dtype=np.float32)
    rare = np.asarray(data.manifest["unlearnable_in_train"], dtype=bool)
    months = data.manifest["months"][split]

    with staged_directory(destination) as output:
        for month in months:
            day = pd.Period(month, freq="M")
            partition = Partition(training / "history" / f"{month}.parquet", day, day + 1)
            with (
                parquet_batches(output / "scores" / f"{month}.parquet") as write_scores,
                parquet_batches(output / "rankings" / f"{month}.parquet") as write_rankings,
            ):
                prepared = data.batches(month, batch_size, outcomes=False, features=False)
                for raw, batch in zip(scorer.frames(partition), prepared, strict=True):
                    if any(not np.array_equal(raw[key].to_numpy(), batch.keys[key].to_numpy()) for key in batch.keys):
                        raise ValueError(f"GBM history keys differ from NN input keys at {month}.")
                    features = scorer.predictors(raw)
                    scores = np.zeros_like(batch.owned_now, dtype=np.float32)
                    candidates = batch.candidates
                    for index, model in enumerate(models):
                        eligible = candidates[:, index]
                        if eligible.any():
                            scores[eligible, index] = (
                                fallback[index] if rare[index] or model is None else
                                booster_scores(model, features[eligible], threads,
                                               selection[data.products[index]]["best_iteration"])
                            )
                    write_scores(score_rows(batch, data.products, scores, version))
                    ranks = top_candidates(scores, candidates)
                    write_rankings(rankings_frame(batch, scores, ranks, data.products))
        write_json(output / "product_order.json", list(data.products))
        write_json(output / "manifest.json", {
            "data_sha256": data.manifest["data_fingerprint"]["sha256"], "family": "gbm",
            "model_version": version, "split": split, "batch_size": batch_size, "months": months,
            "training_label_cutoff": data.manifest["training_label_cutoff"],
            "selection_label_cutoff": data.manifest["selection_label_cutoff"],
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, default=DATA_DIR / "baselines" / "module")
    parser.add_argument("--training-dir", type=Path, default=DATA_DIR / "training")
    parser.add_argument("--split", choices=("valid", "test"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.batch_size, args.threads) < 1:
        parser.error("Batch size and thread count must be positive.")
    export(PreparedData(args.prepared), args.baseline_dir, args.training_dir, args.output_dir,
           args.split, args.batch_size, args.threads)


if __name__ == "__main__":
    main()
