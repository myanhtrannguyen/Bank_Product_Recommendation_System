"""Fit a global GBM/NN blend on validation and predict using the frozen alpha."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..baselines.data import parquet_batches, read_json, write_csv, write_json
from ..baselines.metrics import top_candidates
from ..experiment_io import staged_directory
from ..feature_engineering.history import AS_OF_MONTH
from .contract import MaskedRankingTotals, PreparedData, rankings_frame, score_rows, update_ranking
from .evaluation import prediction_metadata, score_stream, verified_scores

ALPHAS = tuple(i / 10 for i in range(11))


def blend_inputs(gbm, nn, data, split):
    manifests = [prediction_metadata(path, data, split) for path in (gbm, nn)]
    if [meta["family"] for meta in manifests] != ["gbm", "nn"]:
        raise ValueError("Expected GBM scores followed by NN scores.")
    versions = [meta["model_version"] for meta in manifests]
    return manifests[1]["batch_size"], versions


def aligned_batches(gbm, nn, data, month, size, versions, outcomes):
    batches = data.batches(month, size, outcomes=outcomes, features=False)
    gbc = score_stream(gbm, month, size, data.products)
    nnc = score_stream(nn, month, size, data.products)
    for batch, left, right in zip(batches, gbc, nnc, strict=True):
        yield batch, verified_scores(left, batch, data, versions[0]), verified_scores(right, batch, data, versions[1])


def fit(gbm, nn, data, destination):
    size, versions = blend_inputs(gbm, nn, data, "valid")
    pooled = {alpha: MaskedRankingTotals(data.products) for alpha in ALPHAS}
    rows, by_product = [], []
    for month in data.manifest["months"]["valid"]:
        monthly = {alpha: MaskedRankingTotals(data.products) for alpha in ALPHAS}
        for batch, gbm_scores, nn_scores in aligned_batches(gbm, nn, data, month, size, versions, outcomes=True):
            for alpha, totals in monthly.items():
                update_ranking(totals, batch, alpha * gbm_scores + (1 - alpha) * nn_scores)
        for alpha, totals in monthly.items():
            rows.append({"alpha": alpha, AS_OF_MONTH: month, **totals.summary()})
            by_product.extend({"alpha": alpha, AS_OF_MONTH: month, **row} for row in totals.product_rows())
            pooled[alpha].add(totals)

    summaries = [{"alpha": alpha, **totals.summary()} for alpha, totals in pooled.items()]
    best = min(summaries, key=lambda row: (-row["map_at_7"], row["alpha"]))
    if not np.isfinite(best["map_at_7"]):
        raise ValueError("There are no complete-case validation customers.")
    with staged_directory(destination) as output:
        write_csv(output / "alpha_by_month.csv", pd.DataFrame(rows))
        write_csv(output / "alpha_pooled.csv", pd.DataFrame(summaries))
        write_csv(output / "alpha_by_product.csv", pd.DataFrame(by_product))
        write_json(output / "blend.json", {
            "alpha": best["alpha"], "model_versions": versions,
            "data_sha256": data.manifest["data_fingerprint"]["sha256"],
            "validation_months": data.manifest["months"]["valid"],
            "criterion": "pooled_validation_map_at_7", "pooled_validation_map_at_7": best["map_at_7"],
        })


def predict(gbm, nn, data, fit_path, split, destination):
    size, versions = blend_inputs(gbm, nn, data, split)
    selection = read_json(fit_path)
    if (
        selection["model_versions"] != versions
        or selection["data_sha256"] != data.manifest["data_fingerprint"]["sha256"]
        or selection["validation_months"] != data.manifest["months"]["valid"]
    ):
        raise ValueError("Prediction model versions or temporal scope differ from the fitted blend.")
    alpha = float(selection["alpha"])
    if alpha not in ALPHAS:
        raise ValueError("The frozen blend weight is outside the validation grid.")
    version = f'blend-{versions[0]}-{versions[1]}-{alpha:.1f}'
    months = data.manifest["months"][split]
    with staged_directory(destination) as output:
        for month in months:
            with (
                parquet_batches(output / "scores" / f"{month}.parquet") as write_scores,
                parquet_batches(output / "rankings" / f"{month}.parquet") as write_rankings,
            ):
                for batch, left, right in aligned_batches(gbm, nn, data, month, size, versions, outcomes=False):
                    scores = alpha * left + (1 - alpha) * right
                    ranks = top_candidates(scores, batch.candidates)
                    write_scores(score_rows(batch, data.products, scores, version))
                    write_rankings(rankings_frame(batch, scores, ranks, data.products))
        write_json(output / "product_order.json", list(data.products))
        write_json(output / "manifest.json", {
            "data_sha256": selection["data_sha256"], "model_version": version,
            "family": "ensemble", "alpha": alpha, "components": versions,
            "score_type": "ranking_score", "months": months, "split": split, "batch_size": size,
            "training_label_cutoff": data.manifest["training_label_cutoff"],
            "selection_label_cutoff": data.manifest["selection_label_cutoff"],
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "predict"))
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--gbm", type=Path, required=True)
    parser.add_argument("--nn", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--blend", type=Path)
    parser.add_argument("--split", choices=("valid", "test"), default="test")
    args = parser.parse_args()
    data = PreparedData(args.prepared)
    if args.action == "fit":
        fit(args.gbm, args.nn, data, args.output_dir)
    else:
        if args.blend is None:
            parser.error("--blend must be the blend.json fitted on validation.")
        predict(args.gbm, args.nn, data, args.blend, args.split, args.output_dir)


if __name__ == "__main__":
    main()
