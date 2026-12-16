"""Fit the February R4 ranking models and export point-in-time Top-7 predictions."""

import argparse
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..baselines.data import HistoryScorer, Partition, parquet_batches, read_json, write_csv, write_json
from ..baselines.metrics import RankingTotals, top_candidates
from ..baselines.run import fit_products
from ..experiment_io import ROOT, atomic_json, read_config, sha256_file, staged_directory
from ..feature_engineering.build_training import write_task
from ..feature_engineering.history import AS_OF_MONTH, CUSTOMER_ID
from ..pre_processing.cleaning import ACTIVITY, CUSTOMER, DATE_FIELDS, EXCLUDED_FEATURES, MONTH, NUMERIC_FIELDS
from ..pre_processing.model_inputs import QUALITY_FLAGS
from ..pre_processing.panel import REC_HORIZON, TARGET_MONTH
from ..pre_processing.preprocess import DATA_DIR
from ..recommendation.benchmark import alpha_choice, nn_config, predict_nn
from ..recommendation.contract import PreparedData, fixed_frames, rankings_frame
from ..recommendation.ensemble import ALPHAS
from ..recommendation.export_gbm import load_baseline_models, predict_products
from ..recommendation.prepare import DEFAULT_CONFIG, months_for_run, prepare
from ..recommendation.train_nn import device_for, model_for, read_checkpoint, resolve_precision, run_signature, train


AS_OF = "2016-02"
RUN = DATA_DIR / "experiments" / "recommendation" / "demo-feb"
RTX_CONFIG = ROOT / "configs" / "recommendation_benchmark_rtx4000.yaml"


def fit_gbm(preprocessed, training, output, scratch, plans, products, config):
    options = SimpleNamespace(
        batch_size=32_768, threads=config["gbm_threads"], seed=config["seed"],
        boost_rounds=150, early_stopping_rounds=15,
    )
    excluded = {CUSTOMER, MONTH, ACTIVITY, *DATE_FIELDS, *NUMERIC_FIELDS,
                *products, *EXCLUDED_FEATURES, *QUALITY_FLAGS}
    schema = pq.read_schema(preprocessed / "clean" / f'{plans["train"][0]}.parquet')
    categorical = tuple(name for name in schema.names if name not in excluded)
    with TemporaryDirectory(dir=scratch, prefix="demo-gbm-features-") as temporary:
        working = Path(temporary)
        (working / "history").symlink_to(training / "history", target_is_directory=True)
        fitting = {split: plans[split] for split in ("train", "valid")}
        write_task(preprocessed, working, "recommendation", fitting, products, categorical, "baseline")
        state = read_json(working / "fitted" / "recommendation.json")
        partitions = {
            split: [Partition(working / "recommendation" / split / f"{month}.parquet", month, month + REC_HORIZON)
                    for month in months]
            for split, months in fitting.items()
        }
        with staged_directory(output) as staged:
            fit_products(partitions, state, products, staged, scratch, options, ("lightgbm_products",))
            write_json(staged / "models" / "recommendation" / "feature_preprocessor.json", state)
            write_json(staged / "manifest.json", {
                "mode": "demo-feb", "products_in_tie_break_order": list(products),
                "tasks": {"recommendation": {
                    "models": ["lightgbm_products"], "feature_columns": state["feature_columns"],
                    "partitions": {split: [
                        {AS_OF_MONTH: str(month), TARGET_MONTH: str(month + REC_HORIZON)} for month in months
                    ] for split, months in plans.items()},
                }},
            })


def paired_scores(month, data, scorer, boosters, booster_config, model, config, device, *, outcomes):
    size = config["comparison_batch_size"]
    history = fixed_frames(scorer.training / "history" / f"{month}.parquet", scorer.columns, size)
    for raw, batch in zip(history, data.batches(month, size, outcomes=outcomes), strict=True):
        if any(not np.array_equal(raw[key].to_numpy(), batch.keys[key].to_numpy())
               for key in (CUSTOMER_ID, AS_OF_MONTH)):
            raise ValueError(f"GBM history and neural features have different keys in {month}.")
        gbm = predict_products(
            boosters, data.products, booster_config, scorer.predictors(raw), batch.candidates, config["gbm_threads"],
        )
        nn = predict_nn({"addition": model}, data, batch, device, config)["addition"]
        yield batch, gbm, nn


def rank_run(data, scorer, boosters, booster_config, model, config, device, provenance, output):
    streams = (data, scorer, boosters, booster_config, model, config, device)
    validation = {alpha: RankingTotals(data.products) for alpha in ALPHAS}
    for month in data.manifest["months"]["valid"]:
        print(f"Selecting blend on validation month {month}", flush=True)
        for batch, gbm, nn in paired_scores(month, *streams, outcomes=True):
            positives, complete = batch.evaluation()
            for alpha, totals in validation.items():
                ranks = top_candidates(alpha * gbm + (1 - alpha) * nn, batch.candidates)
                totals.update(ranks, positives, complete)
    alpha = alpha_choice(validation)
    version = f"r4-feb-{provenance['gbm_sha256'][:12]}-{provenance['nn_sha256'][:12]}-a{alpha:.1f}"
    with staged_directory(output) as staged:
        # The February serving predictions only open the prepared inputs.
        with parquet_batches(staged / f"{AS_OF}.parquet") as write:
            for batch, gbm, nn in paired_scores(AS_OF, *streams, outcomes=False):
                scores = alpha * gbm + (1 - alpha) * nn
                ranks = top_candidates(scores, batch.candidates)
                write(rankings_frame(batch, scores, ranks, data.products).assign(model_version=version))
        write_csv(staged / "alpha_validation.csv", pd.DataFrame([
            {"alpha": weight, **counts.summary()} for weight, counts in validation.items()
        ]))
        write_json(staged / "manifest.json", {
            **provenance, "run": "demo-feb", "model": "R4", "model_version": version,
            AS_OF_MONTH: AS_OF, TARGET_MONTH: "2016-03", "alpha": alpha,
            "months": data.manifest["months"], "products": list(data.products),
            "training_label_cutoff": data.manifest["training_label_cutoff"],
            "selection_label_cutoff": data.manifest["selection_label_cutoff"],
            "validation_map_at_7": validation[alpha].summary()["map_at_7"],
        })


def run(args):
    config = read_config(args.rtx_config)
    config["device"] = args.device
    prepare_config = read_config(args.nn_config)
    windows = months_for_run(prepare_config, "demo-feb")
    if list(map(str, windows["test"])) != [AS_OF]:
        raise ValueError(f"The demo must score only {AS_OF}.")
    months = {split: list(map(str, values)) for split, values in windows.items()}
    architecture = config["experiments"]["addition_256x128"]
    if architecture["hidden_layers"] != [256, 128] or architecture["target"] != "addition":
        raise ValueError("The demo requires the selected Addition 256x128 architecture.")
    device = device_for(args.device)
    nn_options = nn_config(config, architecture)
    nn_options["precision"] = resolve_precision(nn_options["precision"], device)
    expected = {
        "months": months, "benchmark_config": config, "nn_config": prepare_config,
        "preprocessed": str(args.preprocessed_dir), "training": str(args.training_dir),
        "device": str(device), "resolved_precision": nn_options["precision"],
    }
    plan = args.run_dir / "plan.json"
    if plan.exists() and read_json(plan) != expected:
        raise ValueError("The existing run uses different inputs or settings. Choose a new --run-dir.")
    atomic_json(plan, expected)
    pa.set_cpu_count(config["arrow_threads"])
    prepared = args.run_dir / "prepared"
    if not prepared.exists():
        prepare(args.preprocessed_dir, prepared, args.nn_config, "demo-feb", include_test_outcomes=False)
    data = PreparedData(prepared)
    if (data.manifest["run"] != "demo-feb" or data.manifest["months"] != months
            or data.manifest.get("includes_test_outcomes") is not False):
        raise ValueError("The saved prepared data does not match the demo windows.")
    if tuple(read_json(args.training_dir / "manifest.json")["products"]) != data.products:
        raise ValueError("The history and prepared data have different product orders.")
    baseline = args.run_dir / "gbm"
    if not baseline.exists():
        args.scratch_dir.mkdir(parents=True, exist_ok=True)
        fit_gbm(args.preprocessed_dir, args.training_dir, baseline, args.scratch_dir, windows, data.products, config)
    state, boosters, booster_config, source = load_baseline_models(data, baseline)
    nn_dir = args.run_dir / "nn"
    train(data, nn_dir, "addition", config["seed"], nn_options, (nn_dir / "config_resolved.json").exists(), device)
    path = nn_dir / "best.pt"
    checkpoint = read_checkpoint(path, "cpu")
    if checkpoint["signature"] != run_signature(data, "addition", config["seed"], nn_options):
        raise ValueError("The selected neural checkpoint differs from the demo configuration.")
    provenance = {"gbm_sha256": source["sha256"], "nn_sha256": sha256_file(path),
                  "nn_model_version": checkpoint["model_version"], "nn_best_epoch": checkpoint["best_epoch"],
                  "prepared_sha256": data.manifest["data_fingerprint"]["sha256"]}
    output = args.run_dir / "rankings"
    if output.exists():
        manifest = read_json(output / "manifest.json")
        if any(manifest.get(key) != value for key, value in provenance.items()):
            raise ValueError("The saved rankings belong to different model artifacts.")
    else:
        model = model_for(data, nn_options).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        scorer = HistoryScorer(args.training_dir, state, data.products, config["comparison_batch_size"])
        rank_run(data, scorer, boosters, booster_config, model, config, device, provenance, output)
    print(f"February recommendation rankings: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocessed-dir", type=Path, default=DATA_DIR / "preprocessed")
    parser.add_argument("--training-dir", type=Path, default=DATA_DIR / "training")
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--scratch-dir", type=Path, help="Directory for temporary LightGBM training matrices.")
    parser.add_argument("--nn-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--rtx-config", type=Path, default=RTX_CONFIG)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="cuda")
    args = parser.parse_args()
    for name in ("preprocessed_dir", "training_dir", "run_dir", "nn_config", "rtx_config"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    args.scratch_dir = (args.scratch_dir or args.run_dir / "scratch").expanduser().resolve()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
