"""Monthly, pooled, and product-level baseline metrics."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..feature_engineering.history import AS_OF_MONTH, CUSTOMER_ID
from ..pre_processing.panel import CHURN_LABEL


def ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def churn_metrics(predictions):
    from sklearn.metrics import average_precision_score, brier_score_loss

    labeled = predictions.loc[predictions[CHURN_LABEL].notna()]
    targets = labeled[CHURN_LABEL].to_numpy(dtype=np.int8)
    scores = labeled["risk_score"].to_numpy(dtype=np.float64)
    selected = 0
    selected_positives = 0
    for _, month in labeled.groupby(AS_OF_MONTH, sort=True):
        budget = (len(month) + 9) // 10
        ordered = month.sort_values(["risk_score", CUSTOMER_ID], ascending=[False, True])
        selected += budget
        selected_positives += int(ordered.head(budget)[CHURN_LABEL].sum())
    positive = int(targets.sum())
    return {
        "scored_rows": len(predictions),
        "evaluated_rows": len(targets),
        "excluded_for_missing_labels": len(predictions) - len(targets),
        "positive_labels": positive,
        "average_precision": float(average_precision_score(targets, scores)) if positive else (
            0.0 if len(targets) else np.nan
        ),
        "recall_at_top_10_pct": ratio(selected_positives, positive),
        "top_10_pct_selected": selected,
        "top_10_pct_positives": selected_positives,
        "brier_score": float(brier_score_loss(targets, scores)) if len(targets) else np.nan,
    }


def calibration_bins(predictions, n_bins=10):
    labeled = predictions.loc[predictions[CHURN_LABEL].notna()]
    scores = labeled["risk_score"].to_numpy(dtype=np.float64)
    labels = labeled[CHURN_LABEL].to_numpy(dtype=np.int8)
    bins = np.minimum((scores * n_bins).astype(np.int64), n_bins - 1)
    rows = []
    for number in range(n_bins):
        selected = bins == number
        count = int(selected.sum())
        rows.append({
            "bin_lower": number / n_bins,
            "bin_upper": (number + 1) / n_bins,
            "count": count,
            "mean_risk": float(scores[selected].mean()) if count else np.nan,
            "observed_inactive_rate": float(labels[selected].mean()) if count else np.nan,
        })
    return rows


def calibration_plot(bins, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7, 6), layout="constrained")
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], color="0.65", linestyle="--", label="Perfect calibration")
    for model, group in bins.loc[bins["count"].gt(0)].groupby("model", sort=False):
        ax.plot(group["mean_risk"], group["observed_inactive_rate"], marker="o", label=model)
    ax.set(xlabel="Mean predicted inactivity risk", ylabel="Observed inactivity rate",
           xlim=(0, 1), ylim=(0, 1), title="Inactivity calibration")
    ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)


def top_candidates(scores, candidates, k=7):
    if scores.shape != candidates.shape or not np.isfinite(scores).all():
        raise ValueError("Candidate scores must be finite and aligned.")
    eligible_scores = np.where(candidates, scores, -np.inf)
    ranked = np.argsort(-eligible_scores, axis=1, kind="stable")[:, :k]
    return np.where(np.take_along_axis(candidates, ranked, axis=1), ranked, -1)


@dataclass
class RankingTotals:
    products: tuple[str, ...]

    def __post_init__(self):
        self.scored = self.evaluated = self.positive_rows = 0
        self.ap_sum = self.recall_sum = 0.0
        self.actual = np.zeros(len(self.products), dtype=np.int64)
        self.hits3 = np.zeros_like(self.actual)
        self.hits7 = np.zeros_like(self.actual)

    def update(self, ranks, positives, complete):
        self.scored += len(complete)
        self.evaluated += int(complete.sum())
        eligible_ranks = ranks[complete]
        truth = positives[complete]
        self.actual += truth.sum(axis=0)
        actual_count = truth.sum(axis=1)
        has_positives = actual_count > 0
        self.positive_rows += int(has_positives.sum())

        hits = np.take_along_axis(truth, np.maximum(eligible_ranks, 0), axis=1) & (eligible_ranks >= 0)
        positions = np.arange(1, ranks.shape[1] + 1)
        precision = hits.cumsum(axis=1) / positions
        numerator = (precision * hits).sum(axis=1)
        self.ap_sum += float(
            (numerator[has_positives] / np.minimum(7, actual_count[has_positives])).sum()
        )
        self.recall_sum += float(
            (hits[has_positives, :3].sum(axis=1) / actual_count[has_positives]).sum()
        )
        self.hits3 += np.bincount(eligible_ranks[:, :3][hits[:, :3]], minlength=len(self.products))
        self.hits7 += np.bincount(eligible_ranks[hits], minlength=len(self.products))

    def add(self, month):
        self.scored += month.scored
        self.evaluated += month.evaluated
        self.positive_rows += month.positive_rows
        self.ap_sum += month.ap_sum
        self.recall_sum += month.recall_sum
        self.actual += month.actual
        self.hits3 += month.hits3
        self.hits7 += month.hits7

    def summary(self):
        return {
            "scored_rows": self.scored,
            "evaluated_rows": self.evaluated,
            "excluded_for_missing_labels": self.scored - self.evaluated,
            "positive_customers": self.positive_rows,
            "positive_labels": int(self.actual.sum()),
            "map_at_7": ratio(self.ap_sum, self.evaluated),
            "recall_at_3": ratio(self.recall_sum, self.positive_rows),
        }

    def product_rows(self):
        return [{
            "product": product, "actual_additions": int(actual),
            "hits_at_3": int(hits3), "hits_at_7": int(hits7),
            "recall_at_3": ratio(hits3, actual), "recall_at_7": ratio(hits7, actual),
        } for product, actual, hits3, hits7 in zip(self.products, self.actual, self.hits3, self.hits7)]
