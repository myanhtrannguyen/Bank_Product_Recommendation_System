"""Shared recommendation keys, candidate masks, outcomes, and score validation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow as pa

from ..baselines.data import KEY_COLUMNS, iter_frames, read_json
from ..baselines.metrics import RankingTotals, ratio, top_candidates
from ..feature_engineering.history import AS_OF_MONTH, CUSTOMER_ID
from ..pre_processing.panel import REC_HORIZON, TARGET_MONTH

PRODUCT_ID = "product_id"
SCORE_COLUMNS = [*KEY_COLUMNS, PRODUCT_ID, "score", "candidate", "model_version"]
RAW_UNKNOWN = -1


@dataclass(frozen=True)
class RecommendationBatch:
    keys: pd.DataFrame
    numeric: np.ndarray
    categorical: np.ndarray
    owned_now: np.ndarray
    owned_next: np.ndarray | None = None

    @property
    def owned_known(self):
        return self.owned_now >= 0

    @property
    def next_known(self):
        if self.owned_next is None:
            raise ValueError("Future ownership is required for supervision.")
        return self.owned_next >= 0

    @property
    def candidates(self):
        return self.owned_known & (self.owned_now == 0)

    def targets(self, target_mode):
        if target_mode == "presence":
            mask = self.next_known
        elif target_mode == "addition":
            mask = self.next_known & self.candidates
        else:
            raise ValueError(f"Unknown target mode {target_mode}.")
        return np.where(mask, self.owned_next, 0).astype(np.float32), mask

    def evaluation(self):
        return self.candidates & (self.owned_next == 1), self.owned_known.all(1) & self.next_known.all(1)


def binary_statuses(frame, columns):
    values = frame[columns].to_numpy(dtype=np.int8)
    if not np.isin(values, [RAW_UNKNOWN, 0, 1]).all():
        raise ValueError("Ownership must be binary or carry the unknown sentinel.")
    return values


def fixed_frames(path, columns, batch_size):
    """Yield the requested row grouping regardless of internal Parquet row groups."""
    remainder = None
    for batch in iter_frames(path, columns, batch_size):
        if remainder is not None:
            batch = pd.concat([remainder, batch], ignore_index=True)
        complete = len(batch) // batch_size * batch_size
        for start in range(0, complete, batch_size):
            yield batch.iloc[start:start + batch_size].reset_index(drop=True)
        remainder = batch.iloc[complete:].reset_index(drop=True) if complete < len(batch) else None
    if remainder is not None:
        yield remainder


class PreparedData:
    def __init__(self, path, *, exclude_numeric=()):
        self.path = path
        self.manifest = read_json(path / "manifest.json")
        self.products = tuple(read_json(path / "product_order.json"))
        if len(self.products) != 24 or len(set(self.products)) != 24:
            raise ValueError("Expected 24 unique product IDs.")
        schema = self.manifest["feature_schema"]
        excluded = set(exclude_numeric)
        if excluded:
            unknown = excluded.difference(schema["numeric"])
            if unknown:
                raise ValueError(f"Unknown numeric features to exclude: {sorted(unknown)}")
            schema = {
                **schema,
                "numeric": [column for column in schema["numeric"] if column not in excluded],
            }
            self.manifest["feature_schema"] = schema
        self.numeric = schema["numeric"]
        self.categorical = schema["categorical"]
        self.cardinalities = [
            max(schema["categorical_vocabularies"][field.removeprefix("category__")].values(), default=1) + 1
            for field in self.categorical
        ]
        self.current_columns = [f"owned_now__{product}" for product in self.products]
        self.next_columns = [f"owned_next__{product}" for product in self.products]

    def batches(self, month, batch_size, *, outcomes, features=True):
        day = pd.Period(month, freq="M")
        columns = [*KEY_COLUMNS, *self.current_columns]
        if features:
            columns.extend([*self.numeric, *self.categorical])
        inputs = fixed_frames(self.path / "inputs" / f"{month}.parquet", columns, batch_size)
        paired = (
            zip(
                inputs,
                fixed_frames(self.path / "outcomes" / f"{month}.parquet", [*KEY_COLUMNS, *self.next_columns], batch_size),
                strict=True,
            ) if outcomes else ((batch, None) for batch in inputs)
        )
        last_id = None
        for frame, future in paired:
            keys = frame[KEY_COLUMNS]
            ids = keys[CUSTOMER_ID]
            if (
                ids.isna().any() or not ids.is_monotonic_increasing or not ids.is_unique
                or (last_id is not None and ids.iloc[0] <= last_id)
                or not keys[AS_OF_MONTH].eq(str(day)).all()
                or not keys[TARGET_MONTH].eq(str(day + REC_HORIZON)).all()
            ):
                raise ValueError(f"Invalid or unordered recommendation keys at {month}.")
            last_id = ids.iloc[-1]
            next_owned = None
            if future is not None:
                if not keys.equals(future[KEY_COLUMNS]):
                    raise ValueError(f"Input and outcome keys disagree at {month}.")
                next_owned = binary_statuses(future, self.next_columns)
            if features:
                numeric = frame[self.numeric].to_numpy(dtype=np.float32)
                categorical = frame[self.categorical].to_numpy(dtype=np.int64)
                if not np.isfinite(numeric).all() or (
                    (categorical < 0) | (categorical >= np.asarray(self.cardinalities))
                ).any():
                    raise ValueError(f"Invalid prepared feature values at {month}.")
            else:
                numeric = np.empty((len(keys), 0), dtype=np.float32)
                categorical = np.empty((len(keys), 0), dtype=np.int64)
            yield RecommendationBatch(
                keys, numeric, categorical, binary_statuses(frame, self.current_columns), next_owned,
            )


def score_rows(batch, products, scores, version):
    if scores.shape != batch.owned_now.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid recommendation score matrix.")
    rows = len(batch.keys)
    count = len(products)
    return pd.DataFrame({
        **{key: np.repeat(batch.keys[key].to_numpy(), count) for key in KEY_COLUMNS},
        PRODUCT_ID: pd.Categorical(np.tile(products, rows), categories=products, ordered=True),
        "score": scores.astype(np.float32, copy=False).ravel(),
        "candidate": batch.candidates.ravel(),
        "model_version": version,
    })


def checked_scores(frame, batch, products):
    """Validate the canonical sorted, customer-major product sequence before blending."""
    count = len(products)
    if len(frame) != len(batch.keys) * count:
        raise ValueError("Score file has missing or extra customer-product keys.")
    for key in KEY_COLUMNS:
        if not np.array_equal(frame[key].to_numpy(), np.repeat(batch.keys[key].to_numpy(), count)):
            raise ValueError(f"Missing, duplicated, or misaligned {key} in the score file.")
    if not np.array_equal(frame[PRODUCT_ID].to_numpy(), np.tile(products, len(batch.keys))):
        raise ValueError("Product IDs disagree with the shared product order.")
    if frame["candidate"].isna().any() or not np.array_equal(
        frame["candidate"].to_numpy(dtype=bool), batch.candidates.ravel(),
    ):
        raise ValueError("The prediction candidate mask differs from current ownership.")
    scores = frame["score"].to_numpy(dtype=np.float32).reshape(-1, count)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite scores cannot be ranked.")
    return scores


class MaskedRankingTotals(RankingTotals):
    """Use the complete-case cohort for MAP and individual masks for product recall."""

    def __post_init__(self):
        super().__post_init__()
        self.product_known = np.zeros_like(self.actual)
        self.product_positives = np.zeros_like(self.actual)
        self.product_hits3 = np.zeros_like(self.actual)
        self.product_hits7 = np.zeros_like(self.actual)

    def update_products(self, batch, ranks, positives):
        self.product_known += (batch.candidates & batch.next_known).sum(axis=0)
        self.product_positives += positives.sum(axis=0)
        hits = np.take_along_axis(positives, np.maximum(ranks, 0), axis=1) & (ranks >= 0)
        self.product_hits3 += np.bincount(ranks[:, :3][hits[:, :3]], minlength=len(self.products))
        self.product_hits7 += np.bincount(ranks[hits], minlength=len(self.products))

    def add(self, month):
        super().add(month)
        self.product_known += month.product_known
        self.product_positives += month.product_positives
        self.product_hits3 += month.product_hits3
        self.product_hits7 += month.product_hits7

    def summary(self):
        return {**super().summary(), "excluded_rate": ratio(self.scored - self.evaluated, self.scored)}

    def product_rows(self):
        return [{
            "product": product, "eligible": int(known), "actual_additions": int(actual),
            "hits_at_3": int(hits3), "hits_at_7": int(hits7),
            "recall_at_3": ratio(hits3, actual), "recall_at_7": ratio(hits7, actual),
        } for product, known, actual, hits3, hits7 in zip(
            self.products, self.product_known, self.product_positives, self.product_hits3, self.product_hits7,
        )]


def update_ranking(totals: MaskedRankingTotals, batch, scores):
    positives, complete = batch.evaluation()
    ranks = top_candidates(scores, batch.candidates)
    totals.update(ranks, positives, complete)
    totals.update_products(batch, ranks, positives)
    return ranks


def rankings_frame(batch, scores, ranks, products):
    frame = batch.keys.reset_index(drop=True).copy()
    frame["reason_code"] = np.where(batch.candidates.any(axis=1), "RANKED", "NO_ELIGIBLE_PRODUCTS")
    selected = [row[row >= 0] for row in ranks]
    frame["top_products"] = pd.Series(
        [[products[index] for index in row] for row in selected],
        dtype=pd.ArrowDtype(pa.list_(pa.string())),
    )
    frame["top_scores"] = pd.Series(
        [values[row].tolist() for values, row in zip(scores, selected)],
        dtype=pd.ArrowDtype(pa.list_(pa.float32())),
    )
    return frame
