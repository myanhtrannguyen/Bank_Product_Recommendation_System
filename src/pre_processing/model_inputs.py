"""Fit task-specific transforms on training rows and materialize model inputs."""

import json
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .cleaning import (
    ACTIVITY, CUSTOMER, INCOME, MONTH, NUMERIC_FIELDS, SNAPSHOT_DATE, TENURE,
    summarize_numeric, write_parquet,
)
from .panel import CHURN_LABEL, CHURN_HORIZON, REC_HORIZON, TARGET_MONTH

IDENTIFIERS = (CUSTOMER, MONTH, SNAPSHOT_DATE)
HISTORICAL_COUNTS = ("activity_steps_observed", "activity_deactivations", "activity_reactivations")
QUALITY_FLAGS = ("age_invalid", "tenure_invalid", "income_invalid", "income_missing", "product_lag_record_missing")
MISSING_CATEGORY_ID = 0
UNSEEN_CATEGORY_ID = 1


@dataclass(frozen=True)
class ModelMonth:
    month: pd.Period
    split: str


def split_jobs(task, months, windows):
    available = set(months)
    horizon = CHURN_HORIZON if task == "churn" else REC_HORIZON
    jobs = []
    for month in months:
        if task == "clustering":
            start, end = windows["train"]
            jobs.append(ModelMonth(month, "train" if start <= month <= end else "score"))
            continue
        target = month + horizon
        if target not in available:
            jobs.append(ModelMonth(month, "predict"))
            continue
        # Recommendation split names refer to outcome months. Churn uses baseline months.
        partition_month = target if task == "recommendation" else month
        for split, (start, end) in windows.items():
            if start <= partition_month <= end:
                jobs.append(ModelMonth(month, split))
                break
    return jobs


def load_task_month(task, job, output, working, columns=None):
    features_path = working / "features" / f"{job.month}.parquet"
    features = pd.read_parquet(features_path, columns=columns)
    if task == "clustering":
        return features, None

    if columns is None:
        label_columns = None
    elif task == "churn":
        label_columns = [CUSTOMER, MONTH, TARGET_MONTH, "label_known"]
    else:
        label_columns = [CUSTOMER, MONTH, TARGET_MONTH, "has_any_label"]
    labels = pd.read_parquet(
        output / "targets" / task / f"{job.month}.parquet", columns=label_columns,
    )
    expected = job.month + (CHURN_HORIZON if task == "churn" else REC_HORIZON)
    if (
        not features[CUSTOMER].equals(labels[CUSTOMER])
        or not features[MONTH].eq(str(job.month)).all()
        or not labels[MONTH].eq(str(job.month)).all()
        or not labels[TARGET_MONTH].eq(str(expected)).all()
    ):
        raise ValueError(f"Feature keys or target month are misaligned for {task} in {job.month}.")

    if task == "churn":
        selected = labels["eligible_at_baseline"] if job.split == "predict" else labels["label_known"]
    else:
        if job.split == "predict":
            selected = labels.filter(regex=r"^candidate__").any(axis=1)
        else:
            selected = labels["has_any_label"]
    if task == "churn" and job.split != "predict" and CHURN_LABEL in labels:
        if not labels.loc[selected, CHURN_LABEL].isin([0, 1]).all():
            raise ValueError(f"The labeled churn partition contains an invalid outcome in {job.month}.")
    features = features.loc[selected].reset_index(drop=True)
    labels = labels.loc[selected].reset_index(drop=True)
    return features, labels


def json_number(value, fallback=0.0):
    return fallback if pd.isna(value) else float(value)


def median_from_counts(counts):
    if not counts:
        return 0.0
    values, frequencies = zip(*sorted(counts.items()))
    cumulative = np.cumsum(frequencies)
    total = int(cumulative[-1])
    middle = np.searchsorted(cumulative, [(total + 1) // 2, total // 2 + 1])
    return float((int(values[middle[0]]) + int(values[middle[1]])) / 2)


class TaskPreprocessor:
    def __init__(
        self, task, products, categorical, representation, tenure_agreement,
        tenure_min_rows, income_min_province_count, *, extra_binary_fields=(),
        history_numeric_fields=(), history_passthrough=(),
    ):
        self.task = task
        self.categorical = categorical
        self.representation = representation
        self.scale_numeric = task == "clustering" or representation == "nn"
        self.tenure_agreement = tenure_agreement
        self.tenure_min_rows = tenure_min_rows
        self.income_min_province_count = income_min_province_count
        self.binary_fields = (
            ACTIVITY, *products, *(f"lag1__{product}" for product in products), *extra_binary_fields,
        )
        self.history_numeric_fields = history_numeric_fields
        self.history_passthrough = history_passthrough
        self.numeric_input = [*NUMERIC_FIELDS, "cod_prov", "tenure_from_dates"]
        self.fit_columns = list(dict.fromkeys(
            [CUSTOMER, MONTH, *self.numeric_input, *self.binary_fields,
             *self.history_numeric_fields, *categorical],
        ))

    @classmethod
    def from_state(cls, state, products, *, extra_binary_fields=(), history_passthrough=()):
        """Restore scoring parameters from the fitted JSON without fitting on scoring rows."""
        tenure = state["tenure_recovery"]
        processor = cls(
            state["task"], products, tuple(state["category_values"]), state["representation"],
            tenure["minimum_agreement"], tenure["minimum_comparisons"],
            state["province_income_minimum_count"],
            extra_binary_fields=extra_binary_fields,
            history_numeric_fields=tuple(state.get("history_numeric_medians", {})),
            history_passthrough=history_passthrough,
        )
        processor.tenure_rule = tenure
        processor.medians = state["numeric_medians"]
        processor.history_medians = state.get("history_numeric_medians", {})
        processor.province_income = state["province_income_medians"]
        processor.province_income_counts = state["province_income_observation_counts"]
        processor.category_maps = state["category_values"]
        processor.binary_medians = state["binary_medians"]
        processor.normalization = state["standardization"]
        processor.empty_fit_columns = state["all_missing_training_columns"]
        processor.train_rows = state["train_rows"]
        return processor

    def fit(self, frames):
        levels = {column: set() for column in self.categorical}
        zeros, ones = Counter(), Counter()
        history_counts = {column: Counter() for column in self.history_numeric_fields}
        numeric_batches = []
        train_rows = 0

        for frame in frames:
            train_rows += len(frame)
            numeric_batches.append(frame[self.numeric_input].copy())
            binary = frame[list(self.binary_fields)]
            zeros.update(binary.eq(0).sum().to_dict())
            ones.update(binary.eq(1).sum().to_dict())
            for column in self.categorical:
                levels[column].update(frame[column].dropna().unique().tolist())
            for column, counts in history_counts.items():
                counts.update(frame[column].value_counts().to_dict())

        if not train_rows:
            raise ValueError(f"No eligible train rows were found for {self.task}. Check its split windows.")

        numeric = pd.concat(numeric_batches, ignore_index=True)
        numeric_batches.clear()
        comparisons = numeric[TENURE].notna() & numeric["tenure_from_dates"].notna()
        compared = int(comparisons.sum())
        agreed = int(numeric.loc[comparisons, TENURE].eq(
            numeric.loc[comparisons, "tenure_from_dates"],
        ).sum())
        agreement = agreed / compared if compared else None
        self.tenure_rule = {
            "compared_training_rows": compared,
            "exact_agreement_rows": agreed,
            "exact_agreement_rate": agreement,
            "minimum_agreement": self.tenure_agreement,
            "minimum_comparisons": self.tenure_min_rows,
            "enabled": compared >= self.tenure_min_rows and agreement is not None
            and agreement >= self.tenure_agreement,
        }

        tenure, _ = self.recover_tenure(numeric)
        self.empty_fit_columns = [
            name for name, series in {
                "age": numeric["age"], TENURE: tenure, INCOME: numeric[INCOME],
            }.items() if not series.notna().any()
        ]
        self.medians = {
            "age": json_number(numeric["age"].median()),
            TENURE: json_number(tenure.median()),
            INCOME: json_number(numeric[INCOME].median()),
        }
        self.history_medians = {
            column: median_from_counts(counts) for column, counts in history_counts.items()
        }
        self.empty_fit_columns.extend(column for column, counts in history_counts.items() if not counts)
        province = numeric.dropna(subset=["cod_prov", INCOME]).groupby("cod_prov")[INCOME].agg(
            ["count", "median"],
        )
        self.province_income_counts = {str(key): int(count) for key, count in province["count"].items()}
        supported = province.loc[province["count"].ge(self.income_min_province_count), "median"]
        self.province_income = {str(key): float(value) for key, value in supported.items()}
        self.category_maps = {
            column: {value: number for number, value in enumerate(sorted(values), start=2)}
            for column, values in levels.items()
        }
        self.binary_medians = {}
        for column in self.binary_fields:
            zero, one = zeros[column], ones[column]
            if not zero and not one:
                self.empty_fit_columns.append(column)
            if zero == one:
                self.binary_medians[column] = 0.5 if zero else 0.0
            else:
                self.binary_medians[column] = float(one > zero)

        self.normalization = {}
        if self.scale_numeric:
            for column, values in self.numeric_values(numeric, tenure).items():
                transformed = np.log1p(values) if column == INCOME else values
                mean = float(transformed.mean())
                std = float(transformed.std(ddof=0))
                self.normalization[column] = {"mean": mean, "scale": std if std > 0 else 1.0}
        self.train_rows = train_rows
        return self

    def recover_tenure(self, frame):
        missing = frame[TENURE].isna()
        recovered = missing & frame["tenure_from_dates"].notna() & self.tenure_rule["enabled"]
        values = frame[TENURE].where(~recovered, frame["tenure_from_dates"])
        return values, recovered

    def numeric_values(self, frame, tenure):
        province_median = frame["cod_prov"].map(self.province_income)
        income = frame[INCOME].fillna(province_median).fillna(self.medians[INCOME])
        return {
            "age": frame["age"].fillna(self.medians["age"]),
            TENURE: tenure.fillna(self.medians[TENURE]),
            INCOME: income,
        }

    def transform(self, frame):
        tenure, restored = self.recover_tenure(frame)
        values = self.numeric_values(frame, tenure)
        out = {}
        audit = []
        distribution = []

        for column, numeric in values.items():
            missing = frame[column].isna()
            scaled = numeric
            if column in self.normalization:
                params = self.normalization[column]
                scaled = np.log1p(numeric) if column == INCOME else numeric
                scaled = (scaled - params["mean"]) / params["scale"]
            out[column] = scaled.astype("float64")
            if column != INCOME:
                out[f"{column}_missing"] = missing
            restored_count = int(restored.sum()) if column == TENURE else 0
            province_count = int(
                (missing & frame["cod_prov"].isin(self.province_income)).sum()
            ) if column == INCOME else 0
            audit.append({
                "column": column, "missing_before": int(missing.sum()),
                "restored_from_dates": restored_count,
                "filled_from_train": int(missing.sum()) - restored_count,
                "filled_from_province": province_count,
                "filled_from_global_income": int(missing.sum()) - province_count if column == INCOME else 0,
            })
            distribution.extend([
                {"column": column, "stage": "model_before", **summarize_numeric(frame[column])},
                {"column": column, "stage": "model_after", **summarize_numeric(scaled)},
            ])

        out["tenure_recovered"] = restored
        for column in self.binary_fields:
            missing = frame[column].isna()
            out[f"missing__{column}"] = missing
            out[column] = frame[column].astype("Float32").fillna(self.binary_medians[column]).astype("float32")
            audit.append({
                "column": column, "missing_before": int(missing.sum()),
                "filled_from_train": int(missing.sum()),
            })

        for column, median in self.history_medians.items():
            missing = frame[column].isna()
            out[f"missing__{column}"] = missing
            out[column] = frame[column].astype("Float32").fillna(median).astype("float32")
            audit.append({
                "column": column, "missing_before": int(missing.sum()),
                "filled_from_train": int(missing.sum()),
            })

        for column, mapping in self.category_maps.items():
            values = frame[column]
            encoded = values.map(mapping)
            unknown = values.notna() & encoded.isna()
            out[f"category__{column}"] = (
                encoded.where(values.notna(), MISSING_CATEGORY_ID).fillna(UNSEEN_CATEGORY_ID).astype("int32")
            )
            audit.append({
                "column": column, "missing_before": int(values.isna().sum()),
                "encoded_missing": int(values.isna().sum()), "encoded_unseen": int(unknown.sum()),
            })

        out.update({
            column: frame[column]
            for column in (*QUALITY_FLAGS, *HISTORICAL_COUNTS, *self.history_passthrough)
        })
        result = pd.concat([frame[list(IDENTIFIERS)], pd.DataFrame(out, index=frame.index)], axis=1)
        return result, audit, distribution

    def state(self, input_columns):
        return {
            "task": self.task,
            "representation": self.representation,
            "train_rows": self.train_rows,
            "numeric_medians": self.medians,
            "history_numeric_medians": self.history_medians,
            "province_income_minimum_count": self.income_min_province_count,
            "province_income_observation_counts": self.province_income_counts,
            "province_income_medians": self.province_income,
            "tenure_recovery": self.tenure_rule,
            "income_log1p": self.scale_numeric,
            "standardization": self.normalization,
            "binary_medians": self.binary_medians,
            "category_values": self.category_maps,
            "category_reserved_ids": {"MISSING": MISSING_CATEGORY_ID, "UNSEEN": UNSEEN_CATEGORY_ID},
            "numeric_fallback_for_all_missing_training_columns": 0.0,
            "all_missing_training_columns": self.empty_fit_columns,
            "feature_columns": input_columns,
            "clustering_distance_columns": [
                column for column in input_columns
                if column in NUMERIC_FIELDS or column in self.binary_fields or column in HISTORICAL_COUNTS
            ] if self.task == "clustering" else [],
        }


def materialize_task(task, jobs, output, working, products, categorical, args):
    transformer = TaskPreprocessor(
        task, products, categorical, args.representation, args.tenure_min_agreement,
        args.tenure_min_comparisons, args.income_min_province_count,
    )
    train_batches = (
        load_task_month(task, job, output, working, transformer.fit_columns)[0]
        for job in jobs if job.split == "train"
    )
    transformer.fit(train_batches)
    action_rows, distribution_rows, size_rows = [], [], []
    input_columns = []
    for job in jobs:
        frame, labels = load_task_month(task, job, output, working)
        transformed, actions, distributions = transformer.transform(frame)
        input_columns = [column for column in transformed.columns if column not in IDENTIFIERS]
        if labels is not None:
            transformed = pd.concat([transformed, labels.drop(columns=[CUSTOMER, MONTH])], axis=1)
        write_parquet(transformed, output / "models" / task / job.split / f"{job.month}.parquet")
        month_info = {"task": task, "split": job.split, MONTH: str(job.month)}
        size_rows.append({**month_info, "rows": len(frame)})
        action_rows.extend({**month_info, **row} for row in actions)
        distribution_rows.extend({**month_info, **row} for row in distributions)

    fit_path = output / "fitted" / f"{task}.json"
    fit_path.parent.mkdir(parents=True, exist_ok=True)
    fit_path.write_text(
        json.dumps(transformer.state(input_columns), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return action_rows, distribution_rows, size_rows


def masked_bce_with_logits(logits, targets, label_mask):
    """Average PyTorch BCE across the observed eligible product targets."""
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits

    if not logits.shape == targets.shape == label_mask.shape:
        raise ValueError("Logits, targets, and product masks must have the same dimensions.")
    observed = label_mask.to(dtype=torch.bool) & torch.isfinite(targets)
    if not ((targets[observed] == 0) | (targets[observed] == 1)).all():
        raise ValueError("Observed product targets must be binary.")
    loss = binary_cross_entropy_with_logits(
        logits[observed], targets[observed].to(dtype=logits.dtype), reduction="sum",
    )
    return loss / observed.sum().clamp_min(1)
