"""Evaluate score artifacts on the same complete-case ranking cohort as the baseline."""

from ..baselines.data import read_json
from ..feature_engineering.history import AS_OF_MONTH
from .contract import SCORE_COLUMNS, MaskedRankingTotals, checked_scores, fixed_frames, update_ranking


def prediction_metadata(path, data, split):
    manifest = read_json(path / "manifest.json")
    if (
        manifest["data_sha256"] != data.manifest["data_fingerprint"]["sha256"]
        or manifest["split"] != split
        or tuple(read_json(path / "product_order.json")) != data.products
        or manifest["months"] != data.manifest["months"][split]
        or manifest["training_label_cutoff"] != data.manifest["training_label_cutoff"]
        or manifest["selection_label_cutoff"] != data.manifest["selection_label_cutoff"]
    ):
        raise ValueError(f"Prediction scope or product order disagrees with prepared data at {path}.")
    return manifest


def score_stream(path, month, primary_batch, products):
    return fixed_frames(
        path / "scores" / f"{month}.parquet", SCORE_COLUMNS, primary_batch * len(products),
    )


def verified_scores(scores, batch, data, version):
    if not scores["model_version"].eq(version).all():
        raise ValueError("Prediction rows disagree with their declared model version.")
    return checked_scores(scores, batch, data.products)


def evaluate_artifact(path, data, split):
    manifest = prediction_metadata(path, data, split)
    batch_size = manifest["batch_size"]
    version = manifest["model_version"]
    rolled = MaskedRankingTotals(data.products)
    monthly, per_product = [], []
    for month in data.manifest["months"][split]:
        totals = MaskedRankingTotals(data.products)
        batches = data.batches(month, batch_size, outcomes=True, features=False)
        for batch, frame in zip(batches, score_stream(path, month, batch_size, data.products), strict=True):
            scores = verified_scores(frame, batch, data, version)
            update_ranking(totals, batch, scores)
        row = {AS_OF_MONTH: month, "model_version": version, "split": split}
        monthly.append({**row, **totals.summary()})
        per_product.extend({**row, **product} for product in totals.product_rows())
        rolled.add(totals)
    row = {AS_OF_MONTH: "ALL", "model_version": version, "split": split}
    per_product.extend({**row, **product} for product in rolled.product_rows())
    return monthly, {**row, **rolled.summary()}, per_product
