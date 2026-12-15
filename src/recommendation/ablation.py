"""Ablate the neural features of the validation-selected LightGBM and Addition blend."""

import argparse
import fcntl
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import torch

from ..baselines.data import HistoryScorer, read_json, write_csv
from ..experiment_io import atomic_file, atomic_json, sha256_file
from ..feature_engineering.history import EXTENDED_LAGS, EXTENDED_PASSTHROUGH, numeric_history_fields
from ..pre_processing.cleaning import ACTIVITY
from ..pre_processing.model_inputs import HISTORICAL_COUNTS
from ..pre_processing.preprocess import DATA_DIR
from .benchmark import REFERENCE_NAMES, evaluate
from .contract import PreparedData
from .export_gbm import load_baseline_models
from .train_nn import device_for, model_for, read_checkpoint, run_signature, train


RUNS = DATA_DIR / "experiments" / "recommendation"
REFERENCE_MODEL = "addition_256x128"
REFERENCE_BLEND = f"gbm_plus_{REFERENCE_MODEL}"
COHORT_FIELDS = (
    "scored_rows", "evaluated_rows", "excluded_for_missing_labels", "positive_customers", "positive_labels",
)
METRIC_FIELDS = ("map_at_7", "recall_at_3")
SPLITS = ("valid", "test")


def excluded_features(data):
    activity_history = {*HISTORICAL_COUNTS, *(f"lag{lag}__{ACTIVITY}" for lag in EXTENDED_LAGS)}
    product_history = {
        "product_lag_record_missing",
        *EXTENDED_PASSTHROUGH,
        *numeric_history_fields(data.products),
        *(f"lag{lag}__{product}" for lag in EXTENDED_LAGS for product in data.products),
    } - {"months_observed"}
    activity = [column for column in data.numeric if column.removeprefix("missing__") in activity_history]
    product = [column for column in data.numeric if column.removeprefix("missing__") in product_history]
    history = {*activity, *product, "months_observed"}
    variants = {
        "current_only": [column for column in data.numeric if column in history],
        "without_product_history": product,
        "without_activity_history": activity,
        "without_missing_flags": [
            column for column in data.numeric
            if column.startswith("missing__") or column.endswith("_missing")
        ],
    }
    if not all(variants.values()):
        raise ValueError("The prepared benchmark is missing one or more feature groups for ablation.")
    return variants


def result_row(variant, data, split, epoch, alpha, metrics, reference):
    if any(metrics[field] != reference[field] for field in COHORT_FIELDS):
        raise ValueError(f"{variant} does not match the benchmark cohort on {split}.")
    if not all(np.isfinite(metrics[field]) for field in METRIC_FIELDS):
        raise ValueError(f"{variant} has an undefined ranking metric on {split}.")
    return {
        "variant": variant, "split": split, "best_epoch": epoch, "alpha": alpha,
        "numeric_features": len(data.numeric), "categorical_features": len(data.categorical),
        **{field: int(metrics[field]) for field in COHORT_FIELDS},
        **{field: float(metrics[field]) for field in METRIC_FIELDS},
        "delta_map_at_7_vs_full": metrics["map_at_7"] - reference["map_at_7"],
        "delta_recall_at_3_pp_vs_full": 100 * (metrics["recall_at_3"] - reference["recall_at_3"]),
    }


def load_nn(path, data, config, seed, device):
    checkpoint = read_checkpoint(path, "cpu")
    if checkpoint["signature"] != run_signature(data, "addition", seed, config):
        raise ValueError(f"{path} does not match its ablation configuration.")
    model = model_for(data, config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    identity = {"version": checkpoint["model_version"], "sha256": sha256_file(path)}
    return model, checkpoint["best_epoch"], identity


def predict_projected(numeric, categorical, *, model, columns):
    return model(numeric.index_select(1, columns), categorical)


def record_plan(path, payload):
    if path.exists():
        if read_json(path) != payload:
            raise ValueError(f"{path} differs from the current run. Choose a new output directory.")
    else:
        atomic_json(path, payload)


def run_ablation(benchmark, prepared, baseline, training, preprocessed, output):
    benchmark_plan = read_json(benchmark / "benchmark_plan.json")
    data = PreparedData(prepared)
    if (
        data.manifest["run"] != "benchmark"
        or data.manifest["months"] != benchmark_plan["months"]
        or data.manifest["data_fingerprint"]["sha256"] != benchmark_plan["prepared_sha256"]
    ):
        raise ValueError("Use the prepared data from the completed module benchmark.")

    reference_run = benchmark / "nn" / REFERENCE_MODEL
    recorded = read_json(reference_run / "config_resolved.json")
    signature = recorded["signature"]
    config = {**signature["model_config"], "epochs": recorded["epochs"]}
    seed = signature["seed"]
    if signature != run_signature(data, "addition", seed, config):
        raise ValueError("The saved Addition configuration does not match the prepared data.")
    selection = read_json(benchmark / "validation" / "selection.json")
    if selection["validation_winner"] != REFERENCE_BLEND:
        raise ValueError(f"The supplied benchmark did not select {REFERENCE_BLEND} on validation.")
    alpha = selection["alpha_by_nn"][REFERENCE_MODEL]
    comparison_path = benchmark / "benchmark_comparison.csv"
    comparison = pd.read_csv(comparison_path)
    reference = comparison.loc[
        comparison["model"].eq(REFERENCE_BLEND) & comparison["as_of_month"].eq("ALL")
    ].set_index("split", verify_integrity=True).to_dict("index")
    if set(reference) != set(SPLITS) or any(row["alpha"] != alpha for row in reference.values()):
        raise ValueError("The saved blend metrics must cover validation and test at the selected weight.")
    variants = excluded_features(data)
    scoring_config = {**benchmark_plan["config"], "save_test_rankings": False}
    pa.set_cpu_count(scoring_config["arrow_threads"])
    device = device_for(recorded["device"])
    state, boosters, booster_config, gbm_source = load_baseline_models(data, baseline)
    scorer = HistoryScorer(training, state, data.products, scoring_config["comparison_batch_size"])
    for split in SPLITS:
        for month in data.manifest["months"][split]:
            files = [
                training / "history" / f"{month}.parquet",
                *(baseline / "scores" / "recommendation" / model / split / f"{month}.parquet"
                  for model in REFERENCE_NAMES.values()),
            ]
            for path in files:
                if not path.is_file():
                    raise FileNotFoundError(path)

    ensemble = output / "ensemble"
    record_plan(ensemble / "ablation_plan.json", {
        "reference_model": REFERENCE_BLEND, "reference_comparison_sha256": sha256_file(comparison_path),
        "reference_signature": signature, "alpha": alpha, "gbm_sha256": gbm_source["sha256"],
        "epochs": config["epochs"], "device": recorded["device"], "benchmark_config": scoring_config,
        "excluded_numeric_features": variants,
    })

    model, epoch, identity = load_nn(reference_run / "best.pt", data, config, seed, device)
    if identity != selection["checkpoint_sha256"][REFERENCE_MODEL]:
        raise ValueError("The full-history checkpoint differs from the validation-selected checkpoint.")
    datasets = {"full_history": data}
    models, epochs, checkpoints = {"full_history": model}, {"full_history": epoch}, {"full_history": identity}
    positions = {column: index for index, column in enumerate(data.numeric)}
    for name, removed_columns in variants.items():
        subset = PreparedData(prepared, exclude_numeric=removed_columns)
        variant_dir = output / name
        resume = (variant_dir / "config_resolved.json").is_file()
        print(f"Preparing ablation checkpoint {name}", flush=True)
        train(subset, variant_dir, "addition", seed, config, resume, device)
        model, epochs[name], checkpoints[name] = load_nn(variant_dir / "best.pt", subset, config, seed, device)
        columns = torch.tensor([positions[column] for column in subset.numeric], device=device, dtype=torch.long)
        models[name] = partial(predict_projected, model=model, columns=columns)
        datasets[name] = subset
    record_plan(ensemble / "checkpoints.json", checkpoints)

    rows = []
    for split in SPLITS:
        split_dir = ensemble / split
        if not split_dir.exists():
            evaluate(
                split_dir, split, data, models, scorer, boosters, booster_config, baseline,
                preprocessed, scoring_config, device, checkpoints, frozen=dict.fromkeys(models, alpha),
            )
        metrics = pd.read_csv(split_dir / "metrics_overall.csv").set_index("model", verify_integrity=True)
        full = metrics.loc["gbm_plus_full_history"]
        if not all(np.isclose(full[field], reference[split][field], rtol=0, atol=1e-12) for field in METRIC_FIELDS):
            raise ValueError(f"The full-history blend did not reproduce the saved {split} benchmark metrics.")
        for name, subset in datasets.items():
            rows.append(result_row(
                name, subset, split, epochs[name], alpha, metrics.loc[f"gbm_plus_{name}"], reference[split],
            ))

    destination = ensemble / "feature_ablation_comparison.csv"
    atomic_file(destination, lambda staging: write_csv(staging, pd.DataFrame(rows)))
    print(f"Feature ablation comparison saved to {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=RUNS / "module-benchmark")
    parser.add_argument("--prepared-dir", type=Path, help="Override the benchmark's prepared data directory.")
    parser.add_argument("--baseline-dir", type=Path, default=DATA_DIR / "baselines" / "module")
    parser.add_argument("--training-dir", type=Path, default=DATA_DIR / "training")
    parser.add_argument("--preprocessed-dir", type=Path, default=DATA_DIR / "preprocessed")
    parser.add_argument("--output-dir", type=Path, default=RUNS / "feature-ablation")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another ablation run is writing to {args.output_dir}.") from error
        run_ablation(
            args.benchmark_dir, args.prepared_dir or args.benchmark_dir / "prepared",
            args.baseline_dir, args.training_dir, args.preprocessed_dir, args.output_dir,
        )


if __name__ == "__main__":
    main()
