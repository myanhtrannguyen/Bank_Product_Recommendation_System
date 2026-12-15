"""Create as-of features and task labels from audited monthly snapshots."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .cleaning import (
    ACTIVITY, CUSTOMER, EXCLUDED_FEATURES, MONTH, SNAPSHOT_DATE, write_parquet,
)

ACTIVITY_FIRST_TARGET = pd.Period("2015-08", freq="M")
ACTIVITY_LOOKBACK = 3
CHURN_HORIZON = 3
REC_HORIZON = 1
CHURN_LABEL = "churn_t_plus_3"
TARGET_MONTH = "target_month"


class SnapshotPanel:
    def __init__(self, directory, months, products):
        self.directory = directory
        self.months = set(months)
        self.products = products

    @lru_cache(maxsize=4)
    def activity(self, month):
        if month not in self.months:
            return pd.Series(dtype="Int8", name=ACTIVITY)
        return pd.read_parquet(
            self.directory / f"{month}.parquet", columns=[CUSTOMER, ACTIVITY],
        ).set_index(CUSTOMER)[ACTIVITY]

    @lru_cache(maxsize=3)
    def product_statuses(self, month):
        if month not in self.months:
            return pd.DataFrame({column: pd.Series(dtype="Int8") for column in self.products})
        return pd.read_parquet(
            self.directory / f"{month}.parquet", columns=[CUSTOMER, *self.products],
        ).set_index(CUSTOMER)

    def activity_history(self, month, ids):
        counts = {
            "activity_steps_observed": np.zeros(len(ids), dtype=np.int8),
            "activity_deactivations": np.zeros(len(ids), dtype=np.int8),
            "activity_reactivations": np.zeros(len(ids), dtype=np.int8),
        }
        for end in pd.period_range(month - ACTIVITY_LOOKBACK + 1, month, freq="M"):
            if end < ACTIVITY_FIRST_TARGET or end not in self.months or end - 1 not in self.months:
                continue
            previous = self.activity(end - 1).reindex(ids).to_numpy(dtype=np.int8, na_value=-1)
            current = self.activity(end).reindex(ids).to_numpy(dtype=np.int8, na_value=-1)
            counts["activity_steps_observed"] += (previous >= 0) & (current >= 0)
            counts["activity_deactivations"] += (previous == 1) & (current == 0)
            counts["activity_reactivations"] += (previous == 0) & (current == 1)
        return pd.DataFrame(counts)


def baseline_profile(clean, month):
    start = clean["fecha_alta"]
    elapsed = (month.year - start.dt.year) * 12 + month.month - start.dt.month
    from_dates = elapsed.where(elapsed.ge(0) & start.le(clean[SNAPSHOT_DATE])).astype("Float64")
    return clean.drop(columns=list(EXCLUDED_FEATURES), errors="ignore").assign(
        tenure_from_dates=from_dates,
    )


def feature_frame(clean, month, panel):
    ids = clean[CUSTOMER]
    lagged = panel.product_statuses(month - 1).reindex(ids).reset_index(drop=True)
    has_lag_record = ids.isin(panel.product_statuses(month - 1).index)
    base = baseline_profile(clean, month).assign(product_lag_record_missing=~has_lag_record)
    return pd.concat([
        base,
        lagged.add_prefix("lag1__"),
        panel.activity_history(month, ids),
    ], axis=1)


def key_frame(clean, month, target):
    return pd.DataFrame({
        CUSTOMER: clean[CUSTOMER],
        MONTH: str(month),
        TARGET_MONTH: str(target),
    })


def churn_labels(clean, month, panel):
    target = month + CHURN_HORIZON
    observed = panel.activity(target)
    future = observed.reindex(clean[CUSTOMER]).reset_index(drop=True)
    active = clean[ACTIVITY].eq(1).fillna(False)
    label = (1 - future).where(active & future.notna()).astype("Int8")
    has_future = clean[CUSTOMER].isin(observed.index)
    positive = int(label.eq(1).sum())
    negative = int(label.eq(0).sum())
    missing_record = int((active & ~has_future).sum())
    missing_status = int((active & has_future & future.isna()).sum())
    if int(active.sum()) != positive + negative + missing_record + missing_status:
        raise ValueError(f"Churn outcomes do not reconcile for {month}.")

    labels = key_frame(clean, month, target).assign(
        eligible_at_baseline=active.astype(bool),
        future_record_present=has_future,
        label_known=label.notna(),
        churn_t_plus_3=label,
    )
    report = {
        MONTH: str(month), TARGET_MONTH: str(target), "target_month_in_source": target in panel.months,
        "active_at_t": int(active.sum()), "labeled": positive + negative,
        "active_to_inactive": positive, "active_to_active": negative,
        "missing_future_record": missing_record, "missing_future_status": missing_status,
        "inactive_rate": positive / (positive + negative) if positive + negative else np.nan,
    }
    return labels, report


def recommendation_labels(clean, month, panel):
    target = month + REC_HORIZON
    now = clean[list(panel.products)]
    future = panel.product_statuses(target).reindex(clean[CUSTOMER]).reset_index(drop=True)
    candidates = now.eq(0).fillna(False).astype(bool)
    known = candidates & future.notna()
    targets = future.where(known)
    labels = pd.concat([
        key_frame(clean, month, target).assign(has_any_label=known.any(axis=1)),
        candidates.add_prefix("candidate__"),
        known.add_prefix("mask__"),
        targets.add_prefix("target__"),
    ], axis=1)
    if not targets.notna().equals(known):
        raise ValueError(f"Recommendation masks and targets disagree for {month}.")
    return labels, targets


def source_acquisitions(working, month, months, products):
    if month + REC_HORIZON not in months:
        return pd.Series(0, index=list(products), dtype="int64")
    source_status = working / "source_status"
    before = pd.read_parquet(source_status / f"{month}.parquet").set_index(CUSTOMER)
    after = pd.read_parquet(source_status / f"{month + REC_HORIZON}.parquet").set_index(CUSTOMER)
    return (before.eq(0) & after.reindex(before.index).eq(1)).sum().astype("int64")


def check_age_changes(clean, previous_age, month):
    ids = clean[CUSTOMER]
    prior = previous_age.reindex(ids).reset_index(drop=True)
    change = clean["age"] - prior
    abnormal = (change.lt(0) | change.gt(1)).fillna(False)
    cases = pd.DataFrame({
        CUSTOMER: ids,
        MONTH: str(month),
        "previous_month": str(month - 1),
        "previous_age": prior,
        "age": clean["age"],
        "age_change": change,
    })
    return cases.loc[abnormal], int(change.notna().sum())


def build_monthly_datasets(months, products, output, working):
    panel = SnapshotPanel(output / "clean", months, products)
    churn_audit, recommendation_audit, age_audit = [], [], []
    previous_age = pd.Series(dtype="Float64")
    previous_month = None
    for month in months:
        clean = pd.read_parquet(output / "clean" / f"{month}.parquet")
        if not clean[CUSTOMER].is_unique or not clean[MONTH].eq(str(month)).all():
            raise ValueError(f"Clean snapshot has invalid customer-month keys in {month}.")
        features = feature_frame(clean, month, panel)
        write_parquet(features, working / "features" / f"{month}.parquet")
        churn, counts = churn_labels(clean, month, panel)
        rec, target_matrix = recommendation_labels(clean, month, panel)
        write_parquet(churn, output / "targets" / "churn" / f"{month}.parquet")
        write_parquet(rec, output / "targets" / "recommendation" / f"{month}.parquet")
        churn_audit.append(counts)

        before = source_acquisitions(working, month, panel.months, products)
        after = target_matrix.eq(1).sum().astype("int64")
        if not before.equals(after):
            raise ValueError(f"Product acquisitions changed for {month}.")
        recommendation_audit.extend({
            MONTH: str(month), TARGET_MONTH: str(month + REC_HORIZON),
            "target_month_in_source": month + REC_HORIZON in panel.months,
            "product": column, "acquisitions_source": int(before[column]),
            "acquisitions_clean": int(after[column]),
            "labeled": int(target_matrix[column].notna().sum()),
            "candidates": int(rec[f"candidate__{column}"].sum()),
        } for column in products)

        comparison = previous_age if previous_month == month - 1 else pd.Series(dtype="Float64")
        anomalies, checked = check_age_changes(clean, comparison, month)
        write_parquet(anomalies, output / "reports" / "age_change_cases" / f"{month}.parquet")
        age_audit.append({MONTH: str(month), "pairs_checked": checked, "abnormal_changes": len(anomalies)})
        previous_age = clean.set_index(CUSTOMER)["age"]
        previous_month = month

    pd.DataFrame(churn_audit).to_csv(output / "reports" / "churn_labels_by_month.csv", index=False)
    pd.DataFrame(recommendation_audit).to_csv(output / "reports" / "product_acquisitions.csv", index=False)
    pd.DataFrame(age_audit).to_csv(output / "reports" / "age_changes_by_month.csv", index=False)
    panel.activity.cache_clear()
    panel.product_statuses.cache_clear()


def read_cluster_assignments(path: Path):
    assignments = pd.read_csv(
        path, usecols=[CUSTOMER, MONTH, "cluster"], dtype={MONTH: "string", "cluster": "string"},
    )
    if assignments[[CUSTOMER, MONTH, "cluster"]].isna().any().any():
        raise ValueError("Cluster assignments require a customer, snapshot month, and cluster.")
    if assignments.duplicated([CUSTOMER, MONTH]).any():
        raise ValueError("Cluster assignments contain duplicate customer-month keys.")
    return assignments


def audit_cluster_missingness(assignments, output, months):
    """Measure missingness before imputation for customer-months assigned to a cluster."""
    if not set(assignments[MONTH]).issubset({str(month) for month in months}):
        raise ValueError("Cluster assignments contain months outside the clean snapshots.")
    rows = []
    for month, group in assignments.groupby(MONTH, sort=True):
        clean = pd.read_parquet(output / "clean" / f"{month}.parquet").set_index(CUSTOMER)
        if not group[CUSTOMER].isin(clean.index).all():
            raise ValueError(f"Cluster assignments contain unknown customer keys in {month}.")
        fields = [column for column in clean.columns if column not in {
            MONTH, "age_invalid", "tenure_invalid", "income_invalid", "income_missing",
        }]
        missing = clean.loc[group[CUSTOMER], fields].isna().reset_index(drop=True)
        clusters = group["cluster"].reset_index(drop=True)
        counts = missing.groupby(clusters).sum()
        sizes = clusters.value_counts()
        for cluster, values in counts.iterrows():
            rows.extend({
                MONTH: month, "cluster": cluster, "column": column, "rows": int(sizes[cluster]),
                "missing_count": int(count), "missing_rate": float(count / sizes[cluster]),
            } for column, count in values.items())
    report_columns = [MONTH, "cluster", "column", "rows", "missing_count", "missing_rate"]
    by_month = pd.DataFrame(rows, columns=report_columns)
    overall = by_month.groupby(["cluster", "column"], as_index=False)[["rows", "missing_count"]].sum()
    overall[MONTH] = "ALL"
    overall["missing_rate"] = overall["missing_count"].div(overall["rows"])
    pd.concat([by_month, overall[report_columns]], ignore_index=True).to_csv(
        output / "reports" / "cluster_missingness.csv", index=False,
    )
