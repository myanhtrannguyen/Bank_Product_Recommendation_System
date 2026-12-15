"""Run the fixed Santander module benchmark using the saved Popularity and GBM models."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pyarrow as pa
import torch

from ..baselines.data import (
    KEY_COLUMNS, HistoryScorer, ObservedOutcomes, Partition, parquet_batches, read_json, write_csv, write_json,
)
from ..baselines.estimators import import_lightgbm
from ..baselines.metrics import RankingTotals, top_candidates
from ..experiment_io import (
    ROOT, atomic_file, atomic_json, package_versions, read_config, sha256_file, staged_directory,
)
from ..feature_engineering.history import AS_OF_MONTH, CUSTOMER_ID
from ..pre_processing.panel import TARGET_MONTH
from ..pre_processing.preprocess import DATA_DIR
from .contract import MaskedRankingTotals, PreparedData, fixed_frames, rankings_frame
from .ensemble import ALPHAS
from .export_gbm import load_baseline_models, predict_products
from .prepare import DEFAULT_CONFIG as PREPARATION_CONFIG, prepare
from .train_nn import device_for, model_for, read_checkpoint, run_signature, tensor_to_device, train

DEFAULT_CONFIG = ROOT / "configs" / "recommendation_benchmark_rtx4000.yaml"
DEFAULT_RUN = DATA_DIR / "experiments" / "recommendation" / "module-benchmark"
MODULE_MONTHS = {
    "train": [str(month) for month in pd.period_range("2015-01", "2015-12", freq="M")],
    "valid": ["2016-01", "2016-02", "2016-03"],
    "test": ["2016-04"],
}
REFERENCE_NAMES = {"popularity": "popularity", "gbm": "lightgbm_products"}
RANK_COLUMNS = [f"rank_{index}_product" for index in range(1, 8)]
METRIC_COLUMNS = ["map_at_7", "recall_at_3"]
TRAINING_FIELDS = (
    "batch_size", "validation_batch_size", "epochs", "patience", "dropout",
    "learning_rate", "weight_decay", "precision", "pin_memory", "prefetch",
)


def nn_config(config, architecture):
    return {
        **{field: architecture.get(field, config[field]) for field in TRAINING_FIELDS},
        "hidden_width": architecture["hidden_layers"][0],
        "hidden_layers": architecture["hidden_layers"],
    }


def resolve_config(path, args):
    config = read_config(path)
    for field in ("device", "batch_size", "epochs"):
        if getattr(args, field) is not None:
            config[field] = getattr(args, field)
    for field in ("batch_size", "validation_batch_size", "comparison_batch_size",
                  "arrow_threads", "gbm_threads", "epochs", "patience"):
        if type(config[field]) is not int or config[field] < 1:
            raise ValueError(f"{field} must be a positive integer.")
    cases = config["experiments"]
    if not cases or {case["target"] for case in cases.values()} != {"presence", "addition"}:
        raise ValueError("Include both Presence and Addition experiments.")
    for name, case in cases.items():
        for field in ("batch_size", "epochs"):
            if getattr(args, field) is not None:
                case[field] = getattr(args, field)
        layers = case["hidden_layers"]
        if (
            not re.fullmatch(r"(presence|addition)_[a-zA-Z0-9_]+", name)
            or not name.startswith(case["target"] + "_")
            or not layers or any(type(size) is not int or size < 1 for size in layers)
        ):
            raise ValueError(f"Invalid architecture specification for {name}.")
        options = nn_config(config, case)
        for field in ("batch_size", "validation_batch_size", "epochs", "patience"):
            if type(options[field]) is not int or options[field] < 1:
                raise ValueError(f"{name}.{field} must be a positive integer.")
        if not (
            0 <= options["dropout"] < 1
            and np.isfinite(options["learning_rate"]) and options["learning_rate"] > 0
            and np.isfinite(options["weight_decay"]) and options["weight_decay"] >= 0
        ):
            raise ValueError(f"Invalid optimizer or dropout settings for {name}.")
    return config


def archived_ranks(frame, batch, products):
    positives, complete = batch.evaluation()
    for key in KEY_COLUMNS:
        if not np.array_equal(frame[key].to_numpy(), batch.keys[key].to_numpy()):
            raise ValueError(f"Baseline {key} differs from the prepared cohort.")
    actual = np.where(complete, positives.sum(axis=1), -1)
    if (
        frame["evaluated"].isna().any()
        or not np.array_equal(frame["evaluated"].to_numpy(dtype=bool), complete)
        or not np.array_equal(frame["candidate_count"].to_numpy(), batch.candidates.sum(axis=1))
        or not np.array_equal(frame["actual_additions_if_complete"].fillna(-1).to_numpy(), actual)
    ):
        raise ValueError("Baseline label coverage or candidate counts differ from the prepared cohort.")

    recorded = frame[RANK_COLUMNS].to_numpy()
    ranks = pd.Index(products).get_indexer(recorded.ravel()).reshape(recorded.shape)
    known = ranks >= 0
    sorted_ranks = np.sort(ranks, axis=1)
    if (
        not np.array_equal(known, pd.notna(recorded))
        or (known & ~np.take_along_axis(batch.candidates, np.maximum(ranks, 0), axis=1)).any()
        or ((sorted_ranks[:, 1:] == sorted_ranks[:, :-1]) & (sorted_ranks[:, 1:] >= 0)).any()
        or not np.array_equal(known.sum(axis=1), np.minimum(7, batch.candidates.sum(axis=1)))
        or (known[:, 1:] & ~known[:, :-1]).any()
    ):
        raise ValueError("Invalid product rankings in the saved module baseline.")
    return ranks


def compare_reference(aggregate, reports, split, month):
    expected = reports.loc[
        reports["task"].eq("recommendation") & reports["split"].eq(split)
    ]
    if month is not None:
        expected = expected.loc[expected[AS_OF_MONTH].eq(month)]
    columns = ("scored_rows", "evaluated_rows", "excluded_for_missing_labels", "positive_labels",
               "positive_customers", *METRIC_COLUMNS)
    for our_name, baseline_name in REFERENCE_NAMES.items():
        rows = expected.loc[expected["model"].eq(baseline_name)]
        if len(rows) != 1:
            raise ValueError(f"Expected one report row for {baseline_name}, {split}, {month or 'ALL'}.")
        summary = aggregate[our_name].summary()
        for column in columns:
            target = rows.iloc[0][column]
            if not np.isclose(summary[column], target, rtol=0, atol=1e-12, equal_nan=True):
                raise ValueError(
                    f"Saved baseline parity failed for {baseline_name}, {split}, "
                    f"{month or 'ALL'}, {column}: recomputed {summary[column]} vs report {target}."
                )


def load_nn_models(data, directory, config, device, resume):
    models, versions = {}, {}
    for name, architecture in config["experiments"].items():
        case = nn_config(config, architecture)
        target = architecture["target"]
        output = directory / name
        can_resume = resume and (output / "config_resolved.json").is_file()
        print(f"Training {name}", flush=True)
        train(data, output, target, config["seed"], case, can_resume, device)
        checkpoint = read_checkpoint(output / "best.pt", "cpu")
        resolved = read_json(output / "config_resolved.json")
        case["precision"] = resolved["precision"]
        if checkpoint["signature"] != run_signature(data, target, config["seed"], case):
            raise ValueError(f"Best checkpoint for {name} disagrees with the experiment configuration.")
        model = model_for(data, case).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        models[name], versions[name] = model, checkpoint["model_version"]
    return models, versions


def predict_nn(models, data, batch, device, config):
    numeric = tensor_to_device(batch.numeric.copy(), device, config["pin_memory"])
    categorical = tensor_to_device(batch.categorical.copy(), device, config["pin_memory"])
    rare = np.asarray(data.manifest["unlearnable_in_train"], dtype=bool)
    fallback = np.asarray(data.manifest["fallback_scores"], dtype=np.float32)
    result = {}
    with torch.inference_mode():
        for name, model in models.items():
            scores = model(numeric, categorical).float().sigmoid().cpu().numpy()
            scores[:, rare] = fallback[rare]
            result[name] = scores
    return result


def scoring_batches(month, split, data, scorer, boosters, booster_config, baseline, preprocessed,
                    config, *, extra_history_columns=()):
    products = data.products
    size = config["comparison_batch_size"]
    period = pd.Period(month, freq="M")
    part = Partition(scorer.training / "history" / f"{month}.parquet", period, period + 1)
    truth = ObservedOutcomes(preprocessed, part, products)
    archive_columns = [*KEY_COLUMNS, "evaluated", "candidate_count", "actual_additions_if_complete", *RANK_COLUMNS]
    archives = {
        name: fixed_frames(
            baseline / "scores" / "recommendation" / saved_name / split / f"{month}.parquet",
            archive_columns, size,
        ) for name, saved_name in REFERENCE_NAMES.items()
    }
    batches = data.batches(month, size, outcomes=True)
    # Use canonical row chunks even if the original and prepared Parquet row groups differ.
    columns = list(dict.fromkeys([*scorer.columns, *extra_history_columns]))
    raw_frames = fixed_frames(part.path, columns, size)
    scored_rows = 0
    for batch, raw, pop_archived, gbm_archived in zip(
        batches, raw_frames, archives["popularity"], archives["gbm"], strict=True,
    ):
        ids = batch.keys[CUSTOMER_ID]
        if (
            not np.array_equal(ids.to_numpy(), raw[CUSTOMER_ID].to_numpy())
            or not raw[AS_OF_MONTH].eq(month).all()
        ):
            raise ValueError(f"GBM history and NN input keys disagree at {month}.")
        current, next_owned = truth.lookup(ids)
        if not np.array_equal(current, batch.owned_now) or not np.array_equal(next_owned, batch.owned_next):
            raise ValueError(f"Prepared labels or candidate statuses differ from cleaned snapshots at {month}.")
        pop_ranks = archived_ranks(pop_archived, batch, products)
        gbm_ranks = archived_ranks(gbm_archived, batch, products)
        gbm_scores = predict_products(
            boosters, products, booster_config, scorer.predictors(raw), batch.candidates, config["gbm_threads"],
        )
        scored_rows += len(ids)
        yield batch, raw, pop_ranks, gbm_ranks, gbm_scores
    if scored_rows != len(truth.baseline):
        raise ValueError(f"Prepared cohorts do not cover the full snapshot at {month}.")


def month_totals(
    month, split, data, models, scorer, boosters, booster_config, baseline, preprocessed,
    config, device, frozen, destination,
):
    products = data.products
    train_validation = frozen is None
    names = ["popularity", "gbm", *models]
    if frozen is not None:
        names.extend(f"gbm_plus_{name}" for name in frozen)
    totals = {name: MaskedRankingTotals(products) for name in names}
    grid = {name: {alpha: RankingTotals(products) for alpha in ALPHAS} for name in models} if train_validation else {}
    rank_drift = 0
    with ExitStack() as stack:
        writers = {
            name: stack.enter_context(parquet_batches(destination / "rankings" / name / f"{month}.parquet"))
            for name in names if name not in REFERENCE_NAMES
        } if split == "test" and config["save_test_rankings"] else {}
        for batch, _, pop_ranks, gbm_ranks, gbm_scores in scoring_batches(
            month, split, data, scorer, boosters, booster_config, baseline, preprocessed, config,
        ):
            positives, complete = batch.evaluation()
            candidates = batch.candidates
            replay_ranks = top_candidates(gbm_scores, candidates)
            rank_drift += int(np.any(replay_ranks != gbm_ranks, axis=1).sum())
            nn_scores = predict_nn(models, data, batch, device, config)
            nn_ranks = {name: top_candidates(scores, candidates) for name, scores in nn_scores.items()}
            rankings = {"popularity": pop_ranks, "gbm": gbm_ranks, **nn_ranks}

            if train_validation:
                for name, scores in nn_scores.items():
                    for alpha, accumulator in grid[name].items():
                        if alpha == 0:
                            ranks = nn_ranks[name]
                        elif alpha == 1:
                            ranks = gbm_ranks
                        else:
                            ranks = top_candidates(alpha * gbm_scores + (1 - alpha) * scores, candidates)
                        accumulator.update(ranks, positives, complete)
            else:
                for name, alpha in frozen.items():
                    model = f"gbm_plus_{name}"
                    scores = alpha * gbm_scores + (1 - alpha) * nn_scores[name]
                    ranks = gbm_ranks if alpha == 1 else nn_ranks[name] if alpha == 0 else top_candidates(scores, candidates)
                    rankings[model], nn_scores[model] = ranks, scores

            for name, ranks in rankings.items():
                totals[name].update(ranks, positives, complete)
                totals[name].update_products(batch, ranks, positives)
                if name in writers:
                    writers[name](rankings_frame(batch, nn_scores[name], ranks, products))

    return totals, grid, rank_drift


def metrics_rows(total, split, month):
    reference = total["gbm"].summary()
    target = str(pd.Period(month, freq="M") + 1) if month != "ALL" else None
    return [{
        "model": model, "split": split, AS_OF_MONTH: month, TARGET_MONTH: target, **metrics,
        "delta_map_at_7_vs_gbm": metrics["map_at_7"] - reference["map_at_7"],
        "delta_recall_at_3_pp_vs_gbm": 100 * (metrics["recall_at_3"] - reference["recall_at_3"]),
    } for model, counts in total.items() for metrics in [counts.summary()]]


def alpha_choice(by_alpha):
    # Prefer the GBM anchor on an exact validation tie.
    choices = {alpha: counts.summary()["map_at_7"] for alpha, counts in by_alpha.items()}
    if not all(np.isfinite(score) for score in choices.values()):
        raise ValueError("No complete-case validation cohort for choosing ensemble weights.")
    return max(choices, key=lambda alpha: (choices[alpha], alpha))


def evaluate(
    destination, split, data, models, scorer, boosters, booster_config, baseline,
    preprocessed, config, device, checkpoint_ids, frozen=None,
):
    rollup = {}
    alpha_totals = {name: {alpha: RankingTotals(data.products) for alpha in ALPHAS} for name in models}
    monthly, products, alpha_rows, replay = [], [], [], []
    reference_monthly = pd.read_csv(baseline / "reports" / "metrics_by_month.csv")
    reference_overall = pd.read_csv(baseline / "reports" / "metrics_overall.csv")
    with staged_directory(destination) as staged:
        for month in data.manifest["months"][split]:
            print(f"Benchmark {split} at {month}", flush=True)
            totals, grid, rank_drift = month_totals(
                month, split, data, models, scorer, boosters, booster_config, baseline,
                preprocessed, config, device, frozen, staged,
            )
            compare_reference(totals, reference_monthly, split, month)
            replay.append({AS_OF_MONTH: month, "rows": totals["gbm"].scored,
                           "gbm_replay_rank_differences": rank_drift})
            monthly.extend(metrics_rows(totals, split, month))
            for model, counts in totals.items():
                rollup.setdefault(model, MaskedRankingTotals(data.products)).add(counts)
                products.extend({
                    "model": model, "split": split, AS_OF_MONTH: month, **row,
                } for row in counts.product_rows())
            for model, by_alpha in grid.items():
                for alpha, counts in by_alpha.items():
                    alpha_totals[model][alpha].add(counts)
                    alpha_rows.append({
                        "model": model, "split": split, AS_OF_MONTH: month,
                        TARGET_MONTH: str(pd.Period(month, freq="M") + 1),
                        "alpha": alpha, **counts.summary(),
                    })

        compare_reference(rollup, reference_overall, split, None)
        overall = metrics_rows(rollup, split, "ALL")
        for model, counts in rollup.items():
            products.extend({
                "model": model, "split": split, AS_OF_MONTH: "ALL", **row,
            } for row in counts.product_rows())

        if frozen is None:
            frozen = {model: alpha_choice(by_alpha) for model, by_alpha in alpha_totals.items()}
            alpha_pooled = [{
                "model": model, "split": split, AS_OF_MONTH: "ALL", TARGET_MONTH: None,
                "alpha": alpha, **counts.summary(),
            } for model, by_alpha in alpha_totals.items() for alpha, counts in by_alpha.items()]
            baseline_metrics = rollup["gbm"].summary()
            for source, destination_rows in ((alpha_rows, monthly), (alpha_pooled, overall)):
                for row in source:
                    if row["alpha"] != frozen[row["model"]]:
                        continue
                    reference = baseline_metrics if row[AS_OF_MONTH] == "ALL" else next(
                        item for item in monthly
                        if item["model"] == "gbm" and item[AS_OF_MONTH] == row[AS_OF_MONTH]
                    )
                    destination_rows.append({
                        **row, "model": f'gbm_plus_{row["model"]}',
                        "delta_map_at_7_vs_gbm": row["map_at_7"] - reference["map_at_7"],
                        "delta_recall_at_3_pp_vs_gbm": 100 * (row["recall_at_3"] - reference["recall_at_3"]),
                    })
            write_csv(staged / "alpha_by_month.csv", pd.DataFrame(alpha_rows))
            write_csv(staged / "alpha_pooled.csv", pd.DataFrame(alpha_pooled))
            winner = max(overall, key=lambda row: row["map_at_7"])["model"]
            write_json(staged / "selection.json", {
                "criterion": "pooled_validation_map_at_7",
                "alpha_by_nn": frozen, "validation_winner": winner,
                "validation_months": data.manifest["months"]["valid"],
                "checkpoint_sha256": checkpoint_ids,
            })

        write_csv(staged / "metrics_by_month.csv", pd.DataFrame(monthly))
        write_csv(staged / "metrics_overall.csv", pd.DataFrame(overall))
        write_csv(staged / "metrics_by_product.csv", pd.DataFrame(products))
        write_csv(staged / "gbm_replay_check.csv", pd.DataFrame(replay))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--preprocessed-dir", type=Path, default=DATA_DIR / "preprocessed")
    parser.add_argument("--training-dir", type=Path, default=DATA_DIR / "training")
    parser.add_argument("--baseline-dir", type=Path, default=DATA_DIR / "baselines" / "module")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--prepared-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = resolve_config(args.config, args)
    device = device_for(config["device"])
    pa.set_cpu_count(config["arrow_threads"])
    if device.type == "cuda":
        if device.index is not None:
            torch.cuda.set_device(device)
        print(f"CUDA device: {torch.cuda.get_device_name(device)}", flush=True)
        # Fail on incompatible driver / PyTorch builds before preparing the dataset.
        torch.ones(1, device=device).sum().item()
    baseline, training = args.baseline_dir.resolve(), args.training_dir.resolve()
    preprocessed, output = args.preprocessed_dir.resolve(), args.output_dir.resolve()
    baseline_manifest = read_json(baseline / "manifest.json")
    if baseline_manifest["mode"] != "module":
        raise ValueError("Use the saved module baseline, not a pipeline-feb baseline.")
    for split in ("valid", "test"):
        for month in MODULE_MONTHS[split]:
            for model in REFERENCE_NAMES.values():
                path = baseline / "scores" / "recommendation" / model / split / f"{month}.parquet"
                if not path.is_file():
                    raise FileNotFoundError(path)
    if output.exists() and not args.resume:
        raise FileExistsError(f"{output} already exists. Use --resume or choose another directory.")
    import_lightgbm()
    prepared = (args.prepared_dir or output / "prepared").resolve()
    if not prepared.exists():
        prepare(preprocessed, prepared, PREPARATION_CONFIG, "benchmark")
    data = PreparedData(prepared)
    if data.manifest["run"] != "benchmark" or data.manifest["months"] != MODULE_MONTHS:
        raise ValueError("Prepared data must use the original module months, including April to May test.")

    state, boosters, booster_config, gbm_source = load_baseline_models(data, baseline)
    scorer = HistoryScorer(training, state, data.products, config["comparison_batch_size"])
    plan = {
        "config": config, "months": MODULE_MONTHS, "device": str(device),
        "test_target_month": "2016-05",
        "prepared_sha256": data.manifest["data_fingerprint"]["sha256"],
        "baseline_sha256": gbm_source["sha256"], "selection_metric": "pooled_validation_map_at_7",
        "alpha_tie_break": "prefer the higher GBM weight",
    }
    plan_path = output / "benchmark_plan.json"
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError("Resume requires the same benchmark configuration, dataset, and GBM artifacts.")
    atomic_json(plan_path, plan)
    atomic_json(output / "environment.json", {
        "packages": package_versions("torch", "numpy", "pyarrow", "lightgbm"),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "cuda": torch.version.cuda,
    })
    models, versions = load_nn_models(data, output / "nn", config, device, args.resume)
    checkpoint_ids = {
        name: {"version": version, "sha256": sha256_file(output / "nn" / name / "best.pt")}
        for name, version in versions.items()
    }

    validation = output / "validation"
    if not validation.exists():
        evaluate(
            validation, "valid", data, models, scorer, boosters, booster_config, baseline,
            preprocessed, config, device, checkpoint_ids,
        )
    selected = read_json(validation / "selection.json")
    if selected["checkpoint_sha256"] != checkpoint_ids:
        raise ValueError("The saved validation selection does not match the current best checkpoints.")
    if set(selected["alpha_by_nn"]) != set(models) or any(
        alpha not in ALPHAS for alpha in selected["alpha_by_nn"].values()
    ):
        raise ValueError("The saved validation blend weights do not match the architecture grid.")
    test = output / "test"
    if not test.exists():
        evaluate(
            test, "test", data, models, scorer, boosters, booster_config, baseline,
            preprocessed, config, device, checkpoint_ids, frozen=selected["alpha_by_nn"],
        )

    comparison = pd.concat([
        pd.read_csv(validation / "metrics_overall.csv"), pd.read_csv(test / "metrics_overall.csv"),
    ], ignore_index=True)
    comparison["selected_on_validation"] = comparison["model"].eq(selected["validation_winner"])
    comparison["alpha"] = comparison["model"].map({
        f"gbm_plus_{name}": alpha for name, alpha in selected["alpha_by_nn"].items()
    })
    atomic_file(output / "benchmark_comparison.csv", lambda staging: write_csv(staging, comparison))
    print(f"Benchmark comparison saved to {output / 'benchmark_comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
