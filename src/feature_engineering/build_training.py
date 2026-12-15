"""Build monthly history and supervised Parquet partitions from preprocessed Santander data.

Run from the repository root with python -m src.feature_engineering.build_training.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from ..pre_processing.cleaning import (
    ACTIVITY, CUSTOMER, DATE_FIELDS, EXCLUDED_FEATURES, MONTH, NUMERIC_FIELDS, write_parquet,
)
from ..pre_processing.model_inputs import IDENTIFIERS, QUALITY_FLAGS, TaskPreprocessor
from ..pre_processing.panel import ACTIVITY_FIRST_TARGET, CHURN_HORIZON, CHURN_LABEL, REC_HORIZON, TARGET_MONTH
from ..pre_processing.preprocess import DATA_DIR
from .history import (
    AS_OF_MONTH, CUSTOMER_ID, HISTORY_PASSTHROUGH, PUBLIC_KEYS,
    binary_history_fields, numeric_history_fields, write_monthly_history,
)

HORIZONS = {"churn": CHURN_HORIZON, "recommendation": REC_HORIZON}
WINDOWS = {
    "churn": {
        "train": ("2015-07", "2015-08"),
        "valid": ("2015-11", "2015-11"),
        "test": ("2016-02", "2016-02"),
    },
    "recommendation": {
        "train": ("2015-01", "2015-12"),
        "valid": ("2016-01", "2016-03"),
        "test": ("2016-04", "2016-04"),
    },
}
PIPELINE_AS_OF = pd.Period("2016-02", freq="M")


def read_schema(source):
    manifest_path = source / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Preprocessing manifest is missing at {manifest_path}.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    products = tuple(manifest["product_columns"])
    if len(products) != 24 or len(set(products)) != 24:
        raise ValueError("Expected 24 unique Santander product indicators.")

    months = sorted(pd.Period(path.stem, freq="M") for path in (source / "clean").glob("*.parquet"))
    available = set(months)
    if not months:
        raise FileNotFoundError(f"No clean monthly snapshots were found under {source / 'clean'}.")

    plans = {}
    for task, windows in WINDOWS.items():
        plans[task] = plans_by_split = {
            split: tuple(pd.period_range(start, end, freq="M"))
            for split, (start, end) in windows.items()
        }
        horizon = HORIZONS[task]
        for split, partition in plans_by_split.items():
            for month in partition:
                if month not in available or month + horizon not in available:
                    raise ValueError(f"Missing baseline or target snapshot for {task} {split} in {month}.")
                label_file = source / "targets" / task / f"{month}.parquet"
                if not label_file.is_file():
                    raise FileNotFoundError(f"Missing target partition at {label_file}.")

    clean = pd.read_parquet(source / "clean" / f"{months[0]}.parquet")
    excluded = {
        CUSTOMER, MONTH, ACTIVITY, *DATE_FIELDS, *NUMERIC_FIELDS,
        *products, *EXCLUDED_FEATURES, *QUALITY_FLAGS,
    }
    categorical = tuple(column for column in clean.columns if column not in excluded)
    return months, products, categorical, plans


def get_history(output, month, columns=None):
    selected = [PUBLIC_KEYS.get(column, column) for column in columns] if columns else None
    return pd.read_parquet(output / "history" / f"{month}.parquet", columns=selected).rename(
        columns={public: internal for internal, public in PUBLIC_KEYS.items()},
    )


def load_supervised_month(source, output, task, month, history_columns=None, products=None):
    history = get_history(output, month, history_columns)
    cohort = "label_known" if task == "churn" else "has_any_label"
    required_labels = (
        [CUSTOMER, MONTH, TARGET_MONTH, cohort, "eligible_at_baseline"]
        if task == "churn" else [CUSTOMER, MONTH, TARGET_MONTH, cohort]
    )
    labels = pd.read_parquet(
        source / "targets" / task / f"{month}.parquet",
        columns=required_labels if history_columns is not None else None,
    )
    ids = pd.Index(history[CUSTOMER])
    label_ids = pd.Index(labels[CUSTOMER])
    target_month = month + HORIZONS[task]
    if (
        not ids.is_unique or not label_ids.is_unique
        or ids.hasnans or label_ids.hasnans
        or len(ids) != len(label_ids)
        or not history[MONTH].eq(str(month)).all()
        or not labels[MONTH].eq(str(month)).all()
        or not labels[TARGET_MONTH].eq(str(target_month)).all()
    ):
        raise ValueError(f"Invalid keys or incorrect target horizon for {task} at {month}.")

    if not ids.equals(label_ids):
        indexer = label_ids.get_indexer(ids)
        if (indexer < 0).any():
            raise ValueError(f"History and {task} targets contain different customer IDs at {month}.")
        labels = labels.take(indexer).reset_index(drop=True)

    selected = labels[cohort].fillna(False)
    rows = len(history)
    if task == "churn":
        active = history[ACTIVITY].eq(1).fillna(False).astype(bool)
        if not active.equals(labels["eligible_at_baseline"].astype(bool)):
            raise ValueError(f"Churn baseline eligibility differs from the source status at {month}.")
        selected = selected & active
        keep = [TARGET_MONTH, "label_known", CHURN_LABEL]
        if history_columns is None:
            valid = labels[CHURN_LABEL].isin([0, 1])
            if not valid.astype(bool).equals(selected.astype(bool)):
                raise ValueError(f"Churn outcomes and label coverage disagree at {month}.")
    elif history_columns is None:
        candidates = [f"candidate__{product}" for product in products]
        masks = [f"mask__{product}" for product in products]
        targets = [f"target__{product}" for product in products]
        candidate_values = labels[candidates].to_numpy(dtype=bool)
        mask_values = labels[masks].to_numpy(dtype=bool)
        observed_values = labels[targets].notna().to_numpy(dtype=bool)
        current_absent = history[list(products)].eq(0).fillna(False).to_numpy(dtype=bool)
        if (
            (candidate_values != current_absent).any()
            or (mask_values & ~candidate_values).any()
            or (mask_values != observed_values).any()
            or (mask_values.any(axis=1) != selected.to_numpy(dtype=bool)).any()
            or (observed_values & ~labels[targets].isin([0, 1]).to_numpy(dtype=bool)).any()
        ):
            raise ValueError(f"Recommendation candidates, masks, or targets disagree at {month}.")
        keep = [TARGET_MONTH, *candidates, *masks, *targets]

    features = history.loc[selected].reset_index(drop=True)
    if history_columns is not None:
        return features
    return features, labels.loc[selected, keep].reset_index(drop=True), rows


def refit_preprocessor(source, output, task, products, categorical, train_months, representation):
    previous_path = source / "fitted" / f"{task}.json"
    previous = json.loads(previous_path.read_text(encoding="utf-8")) if previous_path.is_file() else {}
    tenure = previous.get("tenure_recovery", {})
    processor = TaskPreprocessor(
        task=task,
        products=products,
        categorical=categorical,
        representation=representation or previous.get("representation", "baseline"),
        tenure_agreement=tenure.get("minimum_agreement", 0.98),
        tenure_min_rows=tenure.get("minimum_comparisons", 100),
        income_min_province_count=previous.get("province_income_minimum_count", 1),
        extra_binary_fields=binary_history_fields(products),
        history_numeric_fields=numeric_history_fields(products),
        history_passthrough=HISTORY_PASSTHROUGH,
    )
    processor.fit(
        load_supervised_month(source, output, task, month, history_columns=processor.fit_columns)
        for month in train_months
    )
    return processor


def public_table(frame, labels):
    result = pd.concat([frame.rename(columns=PUBLIC_KEYS), labels], axis=1)
    keys = [CUSTOMER_ID, AS_OF_MONTH, TARGET_MONTH]
    return result[keys + [column for column in result.columns if column not in keys]]


def write_task(source, output, task, plans, products, categorical, representation):
    processor = refit_preprocessor(source, output, task, products, categorical, plans["train"], representation)
    rows = []
    feature_columns = []
    for split, months in plans.items():
        for month in months:
            history, labels, total = load_supervised_month(
                source, output, task, month, products=products,
            )
            features, _, _ = processor.transform(history)
            feature_columns = [column for column in features.columns if column not in IDENTIFIERS]
            table = public_table(features, labels)
            path = Path(task) / split / f"{month}.parquet"
            write_parquet(table, output / path)
            if task == "churn":
                known = len(labels)
                positives = int(labels[CHURN_LABEL].eq(1).sum())
            else:
                known = int(labels.filter(regex=r"^mask__").sum().sum())
                positives = int(labels.filter(regex=r"^target__").eq(1).sum().sum())
            rows.append({
                "task": task, "split": split, AS_OF_MONTH: str(month),
                TARGET_MONTH: str(month + HORIZONS[task]), "history_rows": total,
                "supervised_rows": len(table), "known_labels": known,
                "positive_labels": positives, "file": str(path),
            })

    fit_path = output / "fitted" / f"{task}.json"
    fit_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(fit_path, processor.state(feature_columns))
    return processor, rows


def prepare_pipeline_cutoff(output, plans, processors, products):
    """Publish scoring inputs and point-in-time file lists for the February pipeline."""
    name = Path("pipeline_2016_02")
    cutoff = str(PIPELINE_AS_OF)
    manifest = {"as_of_month": cutoff, "paths_relative_to": "training_output_root", "tasks": {}}
    history = get_history(output, PIPELINE_AS_OF)

    for task, horizon in HORIZONS.items():
        train = plans[task]["train"]
        valid = tuple(month for month in plans[task]["valid"] if month + horizon <= PIPELINE_AS_OF)
        train_observed_through = max(month + horizon for month in train)
        if train_observed_through > PIPELINE_AS_OF or not valid:
            raise ValueError(f"The February cutoff would leave invalid {task} training or validation data.")
        if train_observed_through > min(valid):
            raise ValueError(f"{task} training labels extend past the first cutoff validation baseline.")

        if task == "churn":
            eligible = history[ACTIVITY].eq(1).fillna(False)
            labels = pd.DataFrame({TARGET_MONTH: str(PIPELINE_AS_OF + horizon)}, index=history.index[eligible])
        else:
            candidates = history[list(products)].eq(0).fillna(False).astype(bool)
            eligible = candidates.any(axis=1)
            labels = candidates.loc[eligible].add_prefix("candidate__")
            labels.insert(0, TARGET_MONTH, str(PIPELINE_AS_OF + horizon))

        predictors, _, _ = processors[task].transform(history.loc[eligible])
        score = name / f"{task}_score.parquet"
        write_parquet(public_table(predictors, labels), output / score)

        holdout_split = next(split for split, months in plans[task].items() if PIPELINE_AS_OF in months)
        manifest["tasks"][task] = {
            "train": [f"{task}/train/{month}.parquet" for month in train],
            "valid": [f"{task}/valid/{month}.parquet" for month in valid],
            "latest_train_target_month": str(train_observed_through),
            "latest_validation_target_month": str(max(month + horizon for month in valid)),
            "fitted_preprocessor": f"fitted/{task}.json",
            "score": str(score),
            "future_outcomes_for_retrospective_evaluation": f"{task}/{holdout_split}/{cutoff}.parquet",
        }
    write_json(output / name / "manifest.json", manifest)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DATA_DIR / "preprocessed")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "training")
    parser.add_argument("--representation", choices=("baseline", "nn"), default=None)
    args = parser.parse_args()
    source = args.input_dir.expanduser().resolve()
    destination = args.output_dir.expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"{destination} already exists. Choose another --output-dir.")

    months, products, categorical, plans = read_schema(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".santander-training-") as temporary:
        output = Path(temporary) / "result"
        print("Building as-of history by calendar month", flush=True)
        coverage = write_monthly_history(source / "clean", output / "history", months, products)
        pd.DataFrame(coverage).to_csv(output / "history_coverage.csv", index=False)

        processors, rows = {}, []
        for task, splits in plans.items():
            print(f"Fitting and writing the {task} partitions", flush=True)
            processors[task], counts = write_task(
                source, output, task, splits, products, categorical, args.representation,
            )
            rows.extend(counts)

        pd.DataFrame(rows).to_csv(output / "training_partitions.csv", index=False)
        prepare_pipeline_cutoff(output, plans, processors, products)
        write_json(output / "manifest.json", {
            "source_preprocessed_dir": str(source),
            "baseline_windows": WINDOWS,
            "products": list(products),
            "management_keys": [CUSTOMER_ID, AS_OF_MONTH, TARGET_MONTH],
            "activity_history_starts_at": str(ACTIVITY_FIRST_TARGET),
            "history_semantics": {
                "months_observed": "Cumulative observed customer snapshots including the current month",
                "products_added_or_dropped_3m": "Distinct products with an observed transition in the last three month pairs",
                "ownership_streak": "Consecutive observed owned months through the current snapshot",
                "months_since_addition": "Calendar time since the last observed 0 to 1 transition",
                "activity_counts": "Cumulative matched transitions ending in August 2015 or later",
            },
            "pipeline_evaluation_manifest": "pipeline_2016_02/manifest.json",
        })
        output.rename(destination)

    print(f"Training datasets written to {destination}", flush=True)


if __name__ == "__main__":
    main()
