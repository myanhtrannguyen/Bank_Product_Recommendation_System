"""Prepare the labeled Santander data for churn, recommendation, and clustering.

Run from the project root using python -m src.pre_processing.preprocess.
The pipeline requires pandas, NumPy, and PyArrow. Use --help for split overrides
and --representation nn to log-transform income and scale numeric NN inputs.
"""

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .cleaning import clean_snapshots
from .model_inputs import materialize_task, split_jobs
from .panel import ACTIVITY_FIRST_TARGET, ACTIVITY_LOOKBACK, CHURN_HORIZON, REC_HORIZON, build_monthly_datasets

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "SantanderProductRecommendation" 
TASKS = ("recommendation", "churn", "clustering")
SUPERVISED_SPLITS = ("train", "valid", "test")


def month_window(value):
    bounds = value.split(":")
    if len(bounds) not in (1, 2) or not all(re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", month) for month in bounds):
        raise argparse.ArgumentTypeError("Use YYYY-MM or YYYY-MM:YYYY-MM.")
    try:
        parsed = tuple(pd.Period(bound, freq="M") for bound in bounds)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use YYYY-MM or YYYY-MM:YYYY-MM.") from error
    if any(str(month) != bound for month, bound in zip(parsed, bounds)) or parsed[-1] < parsed[0]:
        raise argparse.ArgumentTypeError("Use YYYY-MM or an increasing YYYY-MM:YYYY-MM window.")
    return parsed[0], parsed[-1]


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA_DIR / "train_ver2.csv")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "preprocessed")
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--representation", choices=["baseline", "nn"], default="baseline")
    parser.add_argument("--income-min-province-count", type=int, default=1)
    parser.add_argument("--tenure-min-agreement", type=float, default=0.98)
    parser.add_argument("--tenure-min-comparisons", type=int, default=100)
    recommendation = parser.add_argument_group("Recommendation windows by target month")
    recommendation.add_argument("--recommendation-train", type=month_window, default="2015-01:2016-01")
    recommendation.add_argument("--recommendation-valid", type=month_window, default="2016-02:2016-04")
    recommendation.add_argument("--recommendation-test", type=month_window, default="2016-05")

    churn = parser.add_argument_group("Churn windows by baseline month")
    churn.add_argument("--churn-train", type=month_window, default="2015-07:2015-08")
    churn.add_argument("--churn-valid", type=month_window, default="2015-11")
    churn.add_argument("--churn-test", type=month_window, default="2016-02")

    parser.add_argument("--clustering-train", type=month_window, default="2015-01:2016-01")
    args = parser.parse_args()
    if min(args.chunk_size, args.tenure_min_comparisons, args.income_min_province_count) < 1:
        parser.error("Chunk size and minimum comparison counts must be positive.")
    if not 0 <= args.tenure_min_agreement <= 1:
        parser.error("--tenure-min-agreement must be between 0 and 1.")

    windows = {
        task: {split: getattr(args, f"{task}_{split}") for split in SUPERVISED_SPLITS}
        for task in ("churn", "recommendation")
    }
    windows["clustering"] = {"train": args.clustering_train}
    for task in set(args.tasks) - {"clustering"}:
        for earlier, later in zip(SUPERVISED_SPLITS[:-1], SUPERVISED_SPLITS[1:]):
            earlier_end = windows[task][earlier][1]
            later_start = windows[task][later][0]
            if earlier_end >= later_start:
                parser.error(f"{task} {earlier} and {later} windows must be in chronological order.")
            if task == "churn" and earlier_end + CHURN_HORIZON > later_start:
                parser.error(
                    f"{task} {earlier} outcomes must be observable by the first {later} baseline month."
                )
    return args, windows


def write_manifest(output, source, months, products, windows, tasks):
    manifest = {
        "source": str(source),
        "available_snapshot_months": [str(month) for month in months],
        "product_columns": list(products),
        "recommendation_target": "1 for observed 0 to 1; 0 for observed 0 to 0; null otherwise",
        "recommendation_candidate": "True only when the current source product status is 0",
        "recommendation_horizon_months": REC_HORIZON,
        "churn_target": "1 for active to inactive; 0 for active to active; null otherwise",
        "churn_horizon_months": CHURN_HORIZON,
        "first_activity_transition_target": str(ACTIVITY_FIRST_TARGET),
        "activity_history_window_months": ACTIVITY_LOOKBACK,
        "recommendation_split_basis": "target_month",
        "churn_split_basis": "snapshot_month",
        "clustering_split_basis": "snapshot_month",
        "windows": {
            task: {split: [str(start), str(end)] for split, (start, end) in windows[task].items()}
            for task in tasks
        },
        "feature_columns": "Use the feature_columns list in fitted/<task>.json.",
        "prediction_partitions": (
            "Eligible rows from snapshot months whose target month is outside the source coverage."
        ),
        "missing_product_labels": (
            "Use mask__<product> with target__<product>; candidate__<product> uses current status only."
        ),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    args, windows = arguments()
    source = args.input.expanduser().resolve()
    destination = args.output_dir.expanduser().resolve()
    tasks = tuple(dict.fromkeys(args.tasks))
    if not source.is_file():
        raise FileNotFoundError(f"Could not find the labeled Santander CSV at {source}.")
    if destination.exists():
        raise FileExistsError(f"Output directory already exists at {destination}. Choose another --output-dir.")
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Publish the result after the reconciliation and task audits complete.
    with TemporaryDirectory(dir=destination.parent, prefix=".santander-preprocessing-") as temp_dir:
        root = Path(temp_dir)
        staged = root / "result"
        working = root / "work"
        print("Cleaning customer-month snapshots", flush=True)
        months, products, categorical = clean_snapshots(source, staged, working, args.chunk_size)
        print("Building calendar-aligned histories and labels", flush=True)
        build_monthly_datasets(months, products, staged, working)

        actions, distributions, sizes = [], [], []
        for task in tasks:
            print(f"Fitting and applying the {task} preprocessor", flush=True)
            jobs = split_jobs(task, months, windows[task])
            task_actions, task_distributions, task_sizes = materialize_task(
                task, jobs, staged, working, products, categorical, args,
            )
            actions.extend(task_actions)
            distributions.extend(task_distributions)
            sizes.extend(task_sizes)

        action_counts = [
            "missing_before", "restored_from_dates", "filled_from_train",
            "filled_from_province", "filled_from_global_income", "encoded_missing", "encoded_unseen",
        ]
        actions = pd.DataFrame(actions)
        for column in action_counts:
            actions[column] = actions.get(column, pd.Series(0, index=actions.index)).fillna(0).astype("int64")
        actions.to_csv(staged / "reports" / "model_preprocessing_by_month.csv", index=False)
        pd.DataFrame(distributions).to_csv(
            staged / "reports" / "model_numeric_distributions.csv", index=False,
        )
        pd.DataFrame(sizes).to_csv(staged / "reports" / "model_rows_by_month.csv", index=False)
        write_manifest(staged, source, months, products, windows, tasks)
        staged.rename(destination)

    print(f"Prepared Santander data at {destination}", flush=True)


if __name__ == "__main__":
    main()
