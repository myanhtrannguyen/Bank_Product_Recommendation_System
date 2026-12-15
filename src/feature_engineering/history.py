"""Construct history from clean calendar-month snapshots available at the as-of month."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..pre_processing.cleaning import ACTIVITY, CUSTOMER, MONTH, write_parquet
from ..pre_processing.panel import ACTIVITY_FIRST_TARGET, baseline_profile

CUSTOMER_ID = "customer_id"
AS_OF_MONTH = "as_of_month"
PUBLIC_KEYS = {CUSTOMER: CUSTOMER_ID, MONTH: AS_OF_MONTH}
UNKNOWN = -1
LAG_RECORD_FLAGS = ("product_lag_record_missing", "lag2_record_missing", "lag3_record_missing")
EXTENDED_LAGS = (1, 2, 3, 6)
EXTENDED_WINDOWS = (1, 3, 6)
HISTORY_PASSTHROUGH = (
    "months_observed", *LAG_RECORD_FLAGS[1:],
    "products_added_1m", "products_dropped_1m", "product_pairs_observed_1m",
    "products_added_3m", "products_dropped_3m", "product_pairs_observed_3m",
)
EXTENDED_PASSTHROUGH = (
    *HISTORY_PASSTHROUGH, "lag6_record_missing",
    "products_added_6m", "products_dropped_6m", "product_pairs_observed_6m",
    *(f"product_{event}_events_{window}m"
      for window in EXTENDED_WINDOWS for event in ("addition", "removal")),
)


def binary_history_fields(products, lags=(1, 2, 3)):
    return (
        *(f"lag{lag}__{product}" for lag in lags if lag != 1 for product in products),
        *(f"lag{lag}__{ACTIVITY}" for lag in lags),
    )


def numeric_history_fields(products):
    return (
        *(f"ownership_streak__{product}" for product in products),
        *(f"months_since_addition__{product}" for product in products),
    )


def nullable_fields(values, columns, missing=None):
    if missing is None:
        missing = values == UNKNOWN
    return {
        column: pd.arrays.IntegerArray(values[:, offset], missing[:, offset])
        for offset, column in enumerate(columns)
    }


@dataclass(frozen=True)
class MonthStatus:
    customers: pd.Index
    products: np.ndarray
    activity: np.ndarray


class CustomerHistory:
    def __init__(self, first_month, products, *, extended=False):
        self.first_month = first_month
        self.products = products
        self.lags = EXTENDED_LAGS if extended else (1, 2, 3)
        self.windows = EXTENDED_WINDOWS if extended else (1, 3)
        self.extended = extended
        self.customers = pd.Index([], dtype="uint32")
        self.last_addition = np.empty((0, len(products)), dtype=np.int32)
        self.streak = np.empty((0, len(products)), dtype=np.int16)
        self.counts = np.empty((0, 4), dtype=np.int32)
        self.recent = {}
        self.last_month = None

    def positions(self, ids):
        positions = self.customers.get_indexer(ids)
        new = positions == UNKNOWN
        if new.any():
            count = np.count_nonzero(new)
            positions[new] = np.arange(len(self.customers), len(self.customers) + count)
            self.customers = self.customers.append(ids[new])
            shape = (count, len(self.products))
            self.last_addition = np.concatenate([
                self.last_addition, np.full(shape, UNKNOWN, dtype=np.int32),
            ])
            self.streak = np.concatenate([self.streak, np.zeros(shape, dtype=np.int16)])
            self.counts = np.concatenate([self.counts, np.zeros((count, 4), dtype=np.int32)])
        return positions

    def align(self, month, ids):
        state = self.recent.get(month)
        aligned = np.full((len(ids), len(self.products)), UNKNOWN, dtype=np.int8)
        activity = np.full(len(ids), UNKNOWN, dtype=np.int8)
        seen = np.zeros(len(ids), dtype=bool)
        if state is not None:
            positions = state.customers.get_indexer(ids)
            seen = positions >= 0
            aligned[seen] = state.products[positions[seen]]
            activity[seen] = state.activity[positions[seen]]
        return aligned, activity, seen

    def update(self, clean, month):
        if self.last_month is not None and month <= self.last_month:
            raise ValueError("History months must be processed in ascending order.")
        ids = pd.Index(clean[CUSTOMER])
        if not ids.is_unique or ids.hasnans or not clean[MONTH].eq(str(month)).all():
            raise ValueError(f"Invalid customer-month keys in snapshot {month}.")

        current = clean[list(self.products)].to_numpy(dtype=np.int8, na_value=UNKNOWN)
        activity = clean[ACTIVITY].to_numpy(dtype=np.int8, na_value=UNKNOWN)
        positions = self.positions(ids)
        fields = {}

        added_any = np.zeros_like(current, dtype=bool)
        dropped_any = np.zeros_like(current, dtype=bool)
        pairs_seen = np.zeros(len(ids), dtype=np.int16)
        additions_seen = np.zeros(len(ids), dtype=np.int16)
        removals_seen = np.zeros(len(ids), dtype=np.int16)
        newer = current
        for lag in range(1, max(self.lags) + 1):
            older, activity_lag, seen = self.align(month - lag, ids)
            if lag in self.lags:
                fields.update(nullable_fields(older, tuple(f"lag{lag}__{p}" for p in self.products)))
                fields[f"lag{lag}__{ACTIVITY}"] = pd.arrays.IntegerArray(activity_lag, activity_lag == UNKNOWN)
                record_flag = LAG_RECORD_FLAGS[0] if lag == 1 else f"lag{lag}_record_missing"
                fields[record_flag] = ~seen

            adds = (older == 0) & (newer == 1)
            drops = (older == 1) & (newer == 0)
            observed_pairs = ((older >= 0) & (newer >= 0)).sum(axis=1, dtype=np.int16)
            pairs_seen += observed_pairs
            added_any |= adds
            dropped_any |= drops
            if self.extended:
                additions_seen += adds.sum(axis=1, dtype=np.int16)
                removals_seen += drops.sum(axis=1, dtype=np.int16)
            if lag == 1:
                if not self.extended:
                    fields["products_added_1m"] = adds.sum(axis=1, dtype=np.int16)
                    fields["products_dropped_1m"] = drops.sum(axis=1, dtype=np.int16)
                    fields["product_pairs_observed_1m"] = observed_pairs
                self.update_persistent_fields(
                    fields, positions, current, older, activity, activity_lag, adds, month,
                )
            if lag in self.windows and (self.extended or lag != 1):
                fields[f"products_added_{lag}m"] = added_any.sum(axis=1, dtype=np.int16)
                fields[f"products_dropped_{lag}m"] = dropped_any.sum(axis=1, dtype=np.int16)
                fields[f"product_pairs_observed_{lag}m"] = pairs_seen.copy()
                if self.extended:
                    fields[f"product_addition_events_{lag}m"] = additions_seen.copy()
                    fields[f"product_removal_events_{lag}m"] = removals_seen.copy()
            newer = older

        self.recent[month] = MonthStatus(ids, current, activity)
        self.recent = {date: state for date, state in self.recent.items() if date > month - max(self.lags)}
        self.last_month = month
        return pd.concat([baseline_profile(clean, month), pd.DataFrame(fields, index=clean.index)], axis=1)

    def update_persistent_fields(self, fields, positions, current, prior_products,
                                 activity, prior_activity, additions, month):
        streaks = self.streak[positions]
        streaks = np.where(current == 1, np.where(prior_products == 1, streaks + 1, 1), 0)
        self.streak[positions] = streaks.astype(np.int16)
        fields.update(nullable_fields(
            self.streak[positions],
            tuple(f"ownership_streak__{p}" for p in self.products),
            missing=current == UNKNOWN,
        ))

        offset = month.ordinal - self.first_month.ordinal
        added_at = self.last_addition[positions]
        added_at[additions] = offset
        self.last_addition[positions] = added_at
        recency = np.full_like(added_at, UNKNOWN)
        np.subtract(offset, added_at, where=added_at >= 0, out=recency)
        fields.update(nullable_fields(recency, tuple(f"months_since_addition__{p}" for p in self.products)))

        counts = self.counts[positions]
        counts[:, 0] += 1
        if month >= ACTIVITY_FIRST_TARGET:
            counts[:, 1] += (prior_activity >= 0) & (activity >= 0)
            counts[:, 2] += (prior_activity == 1) & (activity == 0)
            counts[:, 3] += (prior_activity == 0) & (activity == 1)
        self.counts[positions] = counts
        fields.update(dict(zip(
            ("months_observed", "activity_steps_observed", "activity_deactivations", "activity_reactivations"),
            counts.T,
        )))


def write_monthly_history(clean_dir, destination, months, products, *, extended=False):
    history = CustomerHistory(months[0], products, extended=extended)
    rows = []
    for month in months:
        clean = pd.read_parquet(clean_dir / f"{month}.parquet")
        features = history.update(clean, month)
        write_parquet(features.rename(columns=PUBLIC_KEYS), destination / f"{month}.parquet")
        rows.append({
            AS_OF_MONTH: str(month),
            "customers": len(features),
            **{flag: int(features[flag].sum())
               for flag in (*LAG_RECORD_FLAGS, "lag6_record_missing") if flag in features},
        })
    return rows
