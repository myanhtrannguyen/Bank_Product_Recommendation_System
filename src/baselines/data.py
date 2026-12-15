"""Read Santander baseline partitions, training matrices, and raw evaluation outcomes."""

from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
from shutil import disk_usage

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..feature_engineering.history import (
    AS_OF_MONTH, CUSTOMER_ID, HISTORY_PASSTHROUGH, PUBLIC_KEYS, binary_history_fields,
)
from ..pre_processing.cleaning import ACTIVITY, CUSTOMER, MONTH, SNAPSHOT_DATE
from ..pre_processing.model_inputs import HISTORICAL_COUNTS, QUALITY_FLAGS, TaskPreprocessor
from ..pre_processing.panel import CHURN_HORIZON, CHURN_LABEL, REC_HORIZON, TARGET_MONTH

KEY_COLUMNS = [CUSTOMER_ID, AS_OF_MONTH, TARGET_MONTH]
HORIZONS = {"churn": CHURN_HORIZON, "recommendation": REC_HORIZON}
SPLITS = ("train", "valid", "test")
UNKNOWN = -1


@dataclass(frozen=True)
class Partition:
    path: Path
    month: pd.Period
    target: pd.Period


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, table):
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)


def plans(training, mode, tasks):
    table = pd.read_csv(training / "training_partitions.csv", dtype="string")
    if table["file"].duplicated().any():
        raise ValueError("Training partition manifest contains duplicate paths.")
    pipeline = (
        read_json(training / "pipeline_2016_02" / "manifest.json")
        if mode == "pipeline-feb" else None
    )
    entries = table.set_index("file", drop=False)
    task_plans = {}
    for task in tasks:
        if pipeline is None:
            spec = {split: table.loc[table["task"].eq(task) & table["split"].eq(split), "file"].tolist()
                    for split in SPLITS}
            state_path = training / "fitted" / f"{task}.json"
        else:
            defined = pipeline["tasks"][task]
            spec = {
                "train": defined["train"],
                "valid": defined["valid"],
                "test": [defined["future_outcomes_for_retrospective_evaluation"]],
            }
            state_path = training / defined["fitted_preprocessor"]

        result = {}
        for split, paths in spec.items():
            if not paths:
                raise ValueError(f"Missing {task} {split} partitions.")
            partitions = []
            for path in paths:
                row = entries.loc[path]
                month = pd.Period(row[AS_OF_MONTH], freq="M")
                target = pd.Period(row[TARGET_MONTH], freq="M")
                if row["task"] != task or target != month + HORIZONS[task]:
                    raise ValueError(f"Incorrect target horizon for {path}.")
                file = training / path
                if not file.is_file():
                    raise FileNotFoundError(file)
                partitions.append(Partition(file, month, target))
            result[split] = sorted(partitions, key=lambda part: part.month)

        for early, late in zip(SPLITS[:-1], SPLITS[1:]):
            if max(part.target for part in result[early]) > min(part.month for part in result[late]):
                raise ValueError(f"{task} {early} labels are unavailable at the first {late} forecast.")
        if pipeline is not None:
            cutoff = pd.Period(pipeline[AS_OF_MONTH], freq="M")
            if any(part.target > cutoff for split in SPLITS[:2] for part in result[split]):
                raise ValueError(f"{task} uses outcomes past the pipeline cutoff.")
            if any(part.month != cutoff for part in result["test"]):
                raise ValueError(f"{task} does not score the pipeline cutoff month.")

        state = read_json(state_path)
        if state["task"] != task:
            raise ValueError(f"Invalid fitted feature state for {task}.")
        task_plans[task] = (result, state, state_path)
    return task_plans


def iter_frames(path, columns, batch_size):
    with pq.ParquetFile(path) as file:
        for batch in file.iter_batches(columns=columns, batch_size=batch_size):
            yield batch.to_pandas()


def matrix(frame, columns):
    values = frame[list(columns)].to_numpy(dtype=np.float32, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError("Model features must be finite after preprocessing.")
    return values


def require_keys(frame, part):
    if (
        frame[CUSTOMER_ID].isna().any()
        or not frame[AS_OF_MONTH].eq(str(part.month)).all()
        or not frame[TARGET_MONTH].eq(str(part.target)).all()
    ):
        raise ValueError(f"Unexpected customer keys or target month in {part.path}.")


def labels_from_frame(task, frame, products):
    if task == "churn":
        values = frame[CHURN_LABEL]
        if not values.isin([0, 1]).all():
            raise ValueError("Churn training rows must have a known binary label.")
        return values.to_numpy(dtype=np.int8)[:, None]

    mask = frame[[f"mask__{p}" for p in products]]
    candidate = frame[[f"candidate__{p}" for p in products]]
    targets = frame[[f"target__{p}" for p in products]]
    observed = targets.notna().to_numpy(dtype=bool)
    if (
        mask.isna().any().any() or candidate.isna().any().any()
        or (observed != mask.to_numpy(dtype=bool)).any()
        or (observed & ~candidate.to_numpy(dtype=bool)).any()
        or (observed & ~targets.isin([0, 1]).to_numpy(dtype=bool)).any()
    ):
        raise ValueError("Recommendation product masks, candidates, and labels disagree.")
    return targets.to_numpy(dtype=np.int8, na_value=UNKNOWN)


def label_columns(task, products):
    if task == "churn":
        return [CHURN_LABEL]
    return [f"{kind}__{product}" for kind in ("mask", "candidate", "target") for product in products]


def count_labels(parts, products, batch_size):
    known = np.zeros(len(products), dtype=np.int64)
    positive = np.zeros(len(products), dtype=np.int64)
    columns = [*KEY_COLUMNS, *label_columns("recommendation", products)]
    for part in parts:
        for frame in iter_frames(part.path, columns, batch_size):
            require_keys(frame, part)
            labels = labels_from_frame("recommendation", frame, products)
            known += (labels != UNKNOWN).sum(axis=0)
            positive += (labels == 1).sum(axis=0)
    return known, positive


@dataclass
class DiskMatrix:
    features: np.memmap
    labels: np.memmap


def materialize(parts, task, features, products, scratch, name, batch_size):
    n_rows = sum(pq.read_metadata(part.path).num_rows for part in parts)
    n_outputs = 1 if task == "churn" else len(products)
    if not n_rows:
        raise ValueError(f"No rows available for {task} {name}.")
    required_bytes = n_rows * (4 * len(features) + n_outputs)
    if disk_usage(scratch).free < required_bytes + 64 * 1024**2:
        raise OSError(
            f"{task} {name} needs {required_bytes / 1024**3:.1f} GiB of scratch space. Use --scratch-dir."
        )
    x = np.memmap(scratch / f"{name}-features.bin", mode="w+", dtype=np.float32, shape=(n_rows, len(features)))
    y = np.memmap(scratch / f"{name}-labels.bin", mode="w+", dtype=np.int8, shape=(n_rows, n_outputs))
    columns = [*KEY_COLUMNS, *features, *label_columns(task, products)]
    offset = 0
    for part in parts:
        for frame in iter_frames(part.path, columns, batch_size):
            require_keys(frame, part)
            end = offset + len(frame)
            x[offset:end] = matrix(frame, features)
            y[offset:end] = labels_from_frame(task, frame, products)
            offset = end
    if offset != n_rows:
        raise ValueError("Parquet row counts changed while reading baseline inputs.")
    x.flush()
    y.flush()
    return DiskMatrix(x, y)


class HistoryScorer:
    def __init__(self, training, state, products, batch_size):
        self.training = training
        self.features = state["feature_columns"]
        self.batch_size = batch_size
        self.processor = TaskPreprocessor.from_state(
            state, products, extra_binary_fields=binary_history_fields(products),
            history_passthrough=HISTORY_PASSTHROUGH,
        )
        columns = [
            *self.processor.fit_columns, SNAPSHOT_DATE, *QUALITY_FLAGS,
            *HISTORICAL_COUNTS, *HISTORY_PASSTHROUGH,
        ]
        self.columns = list(dict.fromkeys(PUBLIC_KEYS.get(column, column) for column in columns))

    def frames(self, part):
        path = self.training / "history" / f"{part.month}.parquet"
        for frame in iter_frames(path, self.columns, self.batch_size):
            frame[TARGET_MONTH] = str(part.target)
            require_keys(frame, part)
            yield frame

    def predictors(self, raw):
        renamed = raw.rename(columns={value: key for key, value in PUBLIC_KEYS.items()})
        transformed, _, _ = self.processor.transform(renamed)
        return matrix(transformed, self.features)


class ObservedOutcomes:
    """Retrieve only raw binary states for both ends of each evaluation pair."""

    def __init__(self, preprocessed, part, statuses):
        frames = []
        for month in (part.month, part.target):
            data = pd.read_parquet(preprocessed / "clean" / f"{month}.parquet",
                                   columns=[CUSTOMER, MONTH, *statuses])
            if data[CUSTOMER].isna().any() or not data[MONTH].eq(str(month)).all():
                raise ValueError(f"Invalid raw customer-month keys at {month}.")
            data = data.drop(columns=MONTH).set_index(CUSTOMER, verify_integrity=True)
            frames.append(data)
        self.baseline, self.target = frames

    def lookup(self, ids):
        if not pd.Index(ids).isin(self.baseline.index).all():
            raise ValueError("Scored rows include customer IDs outside the raw baseline month.")
        current = self.baseline.reindex(ids).to_numpy(dtype=np.int8, na_value=UNKNOWN)
        future = self.target.reindex(ids).to_numpy(dtype=np.int8, na_value=UNKNOWN)
        if not np.isin(current, [UNKNOWN, 0, 1]).all() or not np.isin(future, [UNKNOWN, 0, 1]).all():
            raise ValueError("Invalid binary status in cleaned evaluation snapshots.")
        return current, future


@contextmanager
def parquet_batches(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = None

    def write(frame):
        nonlocal writer
        table = pa.Table.from_pandas(frame, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(path, table.schema, compression="zstd")
        writer.write_table(table)

    try:
        yield write
    finally:
        if writer is not None:
            writer.close()
