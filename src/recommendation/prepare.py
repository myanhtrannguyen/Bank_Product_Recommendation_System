"""Prepare as-of NN features and keyed presence/addition outcomes from clean Santander snapshots."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from shutil import rmtree

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..baselines.data import KEY_COLUMNS, UNKNOWN, iter_frames, parquet_batches, read_json, write_csv, write_json
from ..experiment_io import ROOT, fingerprint, package_versions, read_config, staged_directory
from ..feature_engineering.history import (
    AS_OF_MONTH, CUSTOMER_ID, EXTENDED_LAGS, EXTENDED_PASSTHROUGH, PUBLIC_KEYS,
    binary_history_fields, numeric_history_fields, write_monthly_history,
)
from ..pre_processing.cleaning import ACTIVITY, CUSTOMER, DATE_FIELDS, EXCLUDED_FEATURES, MONTH, NUMERIC_FIELDS
from ..pre_processing.model_inputs import HISTORICAL_COUNTS, IDENTIFIERS, QUALITY_FLAGS, TaskPreprocessor
from ..pre_processing.panel import REC_HORIZON, TARGET_MONTH
from ..pre_processing.preprocess import DATA_DIR

DEFAULT_CONFIG = ROOT / "configs" / "recommendation_nn.yaml"
RECOMMENDATION_DIR = DATA_DIR / "experiments" / "recommendation"
BATCH_SIZE = 32_768


def months_for_run(config, run):
    windows = config["windows"][run]
    months = {split: tuple(pd.period_range(*windows[split], freq="M"))
              for split in ("train", "valid", "test")}
    for first, second in (("train", "valid"), ("valid", "test")):
        if not months[first] or not months[second] or months[first][-1] + REC_HORIZON > months[second][0]:
            raise ValueError(f"{first} outcome months extend beyond the first {second} forecast.")
    if "cutoff" in windows:
        cutoff = pd.Period(windows["cutoff"], freq="M")
        if months["valid"][-1] + REC_HORIZON > cutoff or months["test"] != (cutoff,):
            raise ValueError("The demo recommendation windows exceed the February cutoff.")
    return months


def history_batches(directory, months, columns=None):
    public_columns = [PUBLIC_KEYS.get(column, column) for column in columns] if columns else None
    internal = {public: column for column, public in PUBLIC_KEYS.items()}
    for month in months:
        for frame in iter_frames(directory / f"{month}.parquet", public_columns, BATCH_SIZE):
            yield frame.rename(columns=internal)


def history_scale(directory, months, processor):
    fields = [
        *processor.history_numeric_fields, *HISTORICAL_COUNTS,
        *(column for column in EXTENDED_PASSTHROUGH if not column.endswith("_missing")),
    ]
    total = 0
    sums = np.zeros(len(fields), dtype=np.float64)
    squares = np.zeros_like(sums)
    for batch in history_batches(directory, months, fields):
        values = batch.astype("float64").fillna(processor.history_medians).to_numpy(dtype=np.float64)
        sums += values.sum(axis=0)
        squares += (values ** 2).sum(axis=0)
        total += len(values)
    means = sums / total
    scales = np.sqrt(np.maximum(squares / total - means ** 2, 0))
    return {field: {"mean": float(mean), "scale": float(scale or 1)}
            for field, mean, scale in zip(fields, means, scales)}


def ownership_values(frame, products):
    values = frame[list(products)].to_numpy(dtype=np.int8, na_value=UNKNOWN)
    if not np.isin(values, [0, 1, UNKNOWN]).all():
        raise ValueError("Observed product statuses must be binary.")
    return values


def prepare(source, destination, config_path, run, *, include_test_outcomes=True):
    config = read_config(config_path)
    plans = months_for_run(config, run)
    selected = sorted({month for months in plans.values() for month in months})
    manifest_path = source / "manifest.json"
    products = tuple(read_json(manifest_path)["product_columns"])
    if len(products) != 24 or len(set(products)) != 24:
        raise ValueError("Expected 24 unique Santander products.")
    clean = source / "clean"
    available = sorted(pd.Period(path.stem, freq="M") for path in clean.glob("*.parquet"))
    history_months = [month for month in available if month <= selected[-1]]
    outcome_months = set(selected)
    if not include_test_outcomes:
        outcome_months.difference_update(plans["test"])
    needed = set(selected) | {month + REC_HORIZON for month in outcome_months}
    if not needed.issubset(available):
        raise ValueError(f"Missing clean input or outcome snapshots: {sorted(needed.difference(available))}")

    excluded = {CUSTOMER, MONTH, ACTIVITY, *DATE_FIELDS, *NUMERIC_FIELDS,
                *products, *EXCLUDED_FEATURES, *QUALITY_FLAGS}
    columns = pq.read_schema(clean / f"{history_months[0]}.parquet").names
    categorical = tuple(column for column in columns if column not in excluded)
    processor = TaskPreprocessor(
        "recommendation", products, categorical, "nn", 0.98, 100, 1,
        extra_binary_fields=binary_history_fields(products, EXTENDED_LAGS),
        history_numeric_fields=numeric_history_fields(products),
        history_passthrough=EXTENDED_PASSTHROUGH,
    )
    strength = float(config["fallback_strength"])
    if not np.isfinite(strength) or strength <= 0:
        raise ValueError("Fallback strength must be positive and finite.")

    with staged_directory(destination) as output:
        history = output / "_history"
        print("Building as-of recommendation history", flush=True)
        coverage = write_monthly_history(clean, history, history_months, products, extended=True)
        write_csv(output / "history_coverage.csv", pd.DataFrame(coverage))

        print("Fitting NN preprocessing on input train months", flush=True)
        processor.fit(history_batches(history, plans["train"], processor.fit_columns))
        scales = history_scale(history, plans["train"], processor)
        positives = np.zeros(len(products), dtype=np.int64)
        eligible = np.zeros_like(positives)
        feature_order = None

        for month in selected:
            include_outcomes = month in outcome_months
            print(f"Writing features{' and outcome masks' if include_outcomes else ''} for {month}", flush=True)
            target = month + REC_HORIZON
            future = pd.read_parquet(clean / f"{target}.parquet", columns=[CUSTOMER, *products]).set_index(
                CUSTOMER, verify_integrity=True,
            ) if include_outcomes else None
            outcome_writer = (
                parquet_batches(output / "outcomes" / f"{month}.parquet") if include_outcomes else nullcontext()
            )
            with (
                parquet_batches(output / "inputs" / f"{month}.parquet") as write_inputs,
                outcome_writer as write_outcomes,
            ):
                for raw in history_batches(history, [month]):
                    current = ownership_values(raw, products)
                    features, _, _ = processor.transform(raw)
                    keys = features[[CUSTOMER, MONTH]].rename(columns=PUBLIC_KEYS).assign(
                        **{TARGET_MONTH: str(target)},
                    )[KEY_COLUMNS]
                    order = [field for field in features.columns if field not in IDENTIFIERS]
                    if feature_order is not None and order != feature_order:
                        raise ValueError("NN feature schema changed between input months.")
                    feature_order = order
                    model_columns = {}
                    for field in order:
                        if field.startswith("category__"):
                            model_columns[field] = features[field].astype("int32")
                            continue
                        values = features[field].astype("float32")
                        if field in scales:
                            params = scales[field]
                            values = ((values - params["mean"]) / params["scale"]).astype("float32")
                        model_columns[field] = values

                    write_inputs(pd.concat([
                        keys,
                        pd.DataFrame(model_columns, index=keys.index),
                        pd.DataFrame(current, index=keys.index, columns=[f"owned_now__{p}" for p in products]),
                    ], axis=1))
                    if write_outcomes is not None:
                        next_owned = ownership_values(future.reindex(raw[CUSTOMER]), products)
                        write_outcomes(pd.concat([
                            keys,
                            pd.DataFrame(next_owned, index=keys.index, columns=[f"owned_next__{p}" for p in products]),
                        ], axis=1))
                        if month in plans["train"]:
                            eligible += ((current == 0) & (next_owned >= 0)).sum(axis=0)
                            positives += ((current == 0) & (next_owned == 1)).sum(axis=0)

        global_rate = float(positives.sum() / eligible.sum()) if eligible.sum() else 0.0
        fallback = (positives + strength * global_rate) / (eligible + strength)
        write_csv(output / "train_product_support.csv", pd.DataFrame({
            "product_id": products, "eligible": eligible, "positives": positives,
            "unlearnable_in_train": positives == 0, "fallback_score": fallback,
        }))
        rmtree(history)
        write_json(output / "product_order.json", list(products))
        state = processor.state(feature_order)
        feature_schema = {
            "numeric": [field for field in feature_order if not field.startswith("category__")],
            "categorical": [field for field in feature_order if field.startswith("category__")],
            "categorical_vocabularies": state["category_values"],
            "history_scales": scales,
            "preprocessor": state,
        }
        write_json(output / "manifest.json", {
            "schema_version": config["schema_version"], "run": run,
            "months": {key: [str(month) for month in group] for key, group in plans.items()},
            "training_label_cutoff": str(plans["train"][-1] + REC_HORIZON),
            "selection_label_cutoff": str(plans["valid"][-1] + REC_HORIZON),
            "includes_test_outcomes": include_test_outcomes,
            "feature_schema": feature_schema,
            "fallback_scores": fallback.tolist(),
            "unlearnable_in_train": (positives == 0).tolist(),
            "data_fingerprint": fingerprint([
                manifest_path, *(clean / f"{month}.parquet" for month in set(history_months) | needed),
            ]),
            "config": config,
            "packages": package_versions("numpy", "pandas", "pyarrow", "torch"),
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=("benchmark", "demo-feb"), default="benchmark")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--preprocessed-dir", type=Path, default=DATA_DIR / "preprocessed")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    destination = args.output_dir or RECOMMENDATION_DIR / args.run / "prepared"
    prepare(args.preprocessed_dir.resolve(), destination.resolve(), args.config.resolve(), args.run)


if __name__ == "__main__":
    main()
