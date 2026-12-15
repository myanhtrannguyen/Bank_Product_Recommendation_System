"""Train and evaluate Santander baseline models from the existing training partitions.

Run from the repository root with python -m src.baselines.run.
"""

import argparse
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ..feature_engineering.history import AS_OF_MONTH, CUSTOMER_ID
from ..pre_processing.cleaning import ACTIVITY
from ..pre_processing.panel import CHURN_LABEL, TARGET_MONTH
from ..pre_processing.preprocess import DATA_DIR
from .data import (
    KEY_COLUMNS, HistoryScorer, ObservedOutcomes, count_labels, iter_frames, materialize,
    parquet_batches, plans, read_json, write_csv, write_json,
)
from .estimators import booster_scores, fit_lightgbm, fit_logistic, import_lightgbm
from .metrics import RankingTotals, calibration_bins, calibration_plot, churn_metrics, top_candidates

CHURN_MODELS = ("logistic", "lightgbm_churn")
REC_MODELS = ("popularity", "lightgbm_products")
MODEL_NAMES = (*CHURN_MODELS, *REC_MODELS)


def fit_churn_models(partitions, state, output, scratch, args, requested):
    features = state["feature_columns"]
    models = {}
    config = {}
    with TemporaryDirectory(dir=scratch, prefix="churn-") as temp_dir:
        working = Path(temp_dir)
        train = materialize(partitions["train"], "churn", features, (), working, "train", args.batch_size)
        valid = materialize(partitions["valid"], "churn", features, (), working, "valid", args.batch_size)
        if "logistic" in requested:
            print("Fitting unweighted Logistic Regression", flush=True)
            models["logistic"], config["logistic"] = fit_logistic(
                train, valid, features, args, output / "models" / "churn" / "logistic.joblib",
            )
        if "lightgbm_churn" in requested:
            print("Fitting unweighted churn LightGBM", flush=True)
            models["lightgbm_churn"], config["lightgbm_churn"] = fit_lightgbm(
                train, valid, 0, features, args, "average_precision",
                output / "models" / "churn" / "lightgbm.txt",
            )

    write_json(output / "models" / "churn" / "selection.json", config)
    return models, config


def check_scored_ids(coverage, truth, ids):
    indexes = truth.baseline.index.get_indexer(ids)
    if (indexes < 0).any() or pd.Index(ids).has_duplicates or coverage[indexes].any():
        raise ValueError("The scoring history contains repeated or unexpected customer keys.")
    coverage[indexes] = True


def check_churn_truth(prediction, partition):
    expected = pd.read_parquet(partition.path, columns=[CUSTOMER_ID, CHURN_LABEL])
    actual = prediction.loc[prediction[CHURN_LABEL].notna(), [CUSTOMER_ID, CHURN_LABEL]]
    expected = expected.sort_values(CUSTOMER_ID, ignore_index=True)
    actual = actual.sort_values(CUSTOMER_ID, ignore_index=True)
    if (
        not expected[CUSTOMER_ID].equals(actual[CUSTOMER_ID])
        or not np.array_equal(expected[CHURN_LABEL].to_numpy(dtype=np.int8),
                              actual[CHURN_LABEL].to_numpy(dtype=np.int8))
    ):
        raise ValueError(f"Raw churn outcomes disagree with the training cohort at {partition.month}.")


def score_churn_month(models, config, scorer, truth, part, split, output, threads):
    pieces = {model: [] for model in models}
    coverage = np.zeros(len(truth.baseline), dtype=bool)
    with ExitStack() as files:
        writers = {
            model: files.enter_context(parquet_batches(
                output / "scores" / "churn" / model / split / f"{part.month}.parquet",
            ))
            for model in models
        }
        for frame in scorer.frames(part):
            ids = frame[CUSTOMER_ID]
            check_scored_ids(coverage, truth, ids)
            current, future = truth.lookup(ids)
            eligible = current[:, 0] == 1
            if not np.array_equal(eligible, frame[ACTIVITY].eq(1).fillna(False).to_numpy()):
                raise ValueError(f"Activity cohort differs from the raw snapshot at {part.month}.")
            if not eligible.any():
                continue

            features = scorer.predictors(frame.loc[eligible])
            future_activity = future[eligible, 0]
            unknown = future_activity < 0
            actual = pd.arrays.IntegerArray((1 - future_activity).astype(np.int8), unknown)
            keys = frame.loc[eligible, KEY_COLUMNS].reset_index(drop=True)
            for name, model in models.items():
                if name == "logistic":
                    risks = model.predict_proba(features)[:, 1]
                elif model is None:
                    risks = np.full(len(features), config[name]["fallback_probability"], dtype=np.float64)
                else:
                    risks = booster_scores(model, features, threads, config[name]["best_iteration"])
                if not np.isfinite(risks).all() or ((risks < 0) | (risks > 1)).any():
                    raise ValueError(f"{name} emitted invalid churn probabilities.")
                score = keys.assign(risk_score=risks, churn_t_plus_3=actual, evaluated=~unknown)
                writers[name](score)
                pieces[name].append(score)

    if not coverage.all():
        raise ValueError(f"The history is missing customers at {part.month}.")
    result = {model: pd.concat(batches, ignore_index=True) for model, batches in pieces.items()}
    check_churn_truth(next(iter(result.values())), part)
    return result


def evaluate_churn(training, preprocessed, partitions, state, products, output, scratch, args, requested):
    models, config = fit_churn_models(partitions, state, output, scratch, args, requested)
    scorer = HistoryScorer(training, state, products, args.batch_size)
    monthly_rows, overall_rows, calibration_rows = [], [], []
    for split in ("valid", "test"):
        pieces = {model: [] for model in models}
        for part in partitions[split]:
            truth = ObservedOutcomes(preprocessed, part, [ACTIVITY])
            scores = score_churn_month(models, config, scorer, truth, part, split, output, args.threads)
            for model, frame in scores.items():
                monthly_rows.append({
                    "task": "churn", "model": model, "split": split,
                    AS_OF_MONTH: str(part.month), TARGET_MONTH: str(part.target), **churn_metrics(frame),
                })
                pieces[model].append(frame)
        bins_for_split = []
        for model, frames in pieces.items():
            predictions = pd.concat(frames, ignore_index=True)
            metadata = {"task": "churn", "model": model, "split": split}
            overall_rows.append({**metadata, **churn_metrics(predictions)})
            bins_for_split.extend({**metadata, **row} for row in calibration_bins(predictions))
        calibration_rows.extend(bins_for_split)
        calibration_plot(pd.DataFrame(bins_for_split), output / "reports" / f"calibration_{split}.png")
    write_csv(output / "reports" / "churn_calibration_bins.csv", pd.DataFrame(calibration_rows))
    return monthly_rows, overall_rows


def fit_products(partitions, state, products, output, scratch, args, requested):
    features = state["feature_columns"]
    models, product_config = {}, {}
    if "lightgbm_products" in requested:
        with TemporaryDirectory(dir=scratch, prefix="recommendation-") as temp_dir:
            working = Path(temp_dir)
            train = materialize(
                partitions["train"], "recommendation", features, products, working, "train", args.batch_size,
            )
            valid = materialize(
                partitions["valid"], "recommendation", features, products, working, "valid", args.batch_size,
            )
            for index, product in enumerate(products):
                print(f"Fitting recommendation model for {product}", flush=True)
                models[product], product_config[product] = fit_lightgbm(
                    train, valid, index, features, args, "binary_logloss",
                    output / "models" / "recommendation" / f"{product}.txt",
                )
        known = np.array([product_config[product]["known_train_rows"] for product in products])
        positive = np.array([product_config[product]["positive_train_rows"] for product in products])
    else:
        known, positive = count_labels(partitions["train"], products, args.batch_size)

    rates = np.divide(positive, known, out=np.zeros(len(products), dtype=float), where=known > 0)
    order = np.argsort(-positive, kind="stable")
    popularity = pd.DataFrame({
        "product": products, "known_train_rows": known, "positive_train_rows": positive,
        "negative_train_rows": known - positive, "train_acquisition_rate": rates,
    }).iloc[order].reset_index(drop=True)
    popularity.insert(0, "popularity_rank", np.arange(1, len(products) + 1))
    write_csv(output / "models" / "recommendation" / "train_product_counts.csv", popularity)
    if product_config:
        write_json(output / "models" / "recommendation" / "product_selection.json", product_config)
    return positive, models, product_config


def ranking_frame(keys, scores, ranks, products, complete, positives, candidates):
    frame = keys.reset_index(drop=True).copy()
    frame["evaluated"] = complete
    frame["candidate_count"] = candidates.sum(axis=1, dtype=np.int16)
    frame["actual_additions_if_complete"] = pd.arrays.IntegerArray(
        positives.sum(axis=1, dtype=np.int16), ~complete,
    )
    product_names = np.asarray(products, dtype=object)
    positions = np.arange(len(frame))
    for column, ranking in enumerate(ranks.T, start=1):
        chosen = ranking >= 0
        safe = np.maximum(ranking, 0)
        frame[f"rank_{column}_product"] = pd.Series(np.where(chosen, product_names[safe], None), dtype="string")
        frame[f"rank_{column}_score"] = np.where(chosen, scores[positions, safe], np.nan).astype(np.float32)
    return frame


def recommendation_frames(scorer, truth, part, batch_size):
    if scorer is not None:
        yield from scorer.frames(part)
        return
    for start in range(0, len(truth.baseline), batch_size):
        ids = truth.baseline.index[start:start + batch_size]
        yield pd.DataFrame({CUSTOMER_ID: ids, AS_OF_MONTH: str(part.month), TARGET_MONTH: str(part.target)})


def score_recommendation_month(
    models, config, popularity, scorer, truth, part, split, output, args, products, requested,
):
    monthly = {model: RankingTotals(products) for model in requested}
    coverage = np.zeros(len(truth.baseline), dtype=bool)
    with ExitStack() as files:
        writers = {
            name: files.enter_context(parquet_batches(
                output / "scores" / "recommendation" / name / split / f"{part.month}.parquet",
            ))
            for name in requested
        }
        for frame in recommendation_frames(scorer, truth, part, args.batch_size):
            ids = frame[CUSTOMER_ID]
            check_scored_ids(coverage, truth, ids)
            current, future = truth.lookup(ids)
            candidates = current == 0
            complete = (current >= 0).all(axis=1) & (future >= 0).all(axis=1)
            positives = candidates & (future == 1)
            keys = frame[KEY_COLUMNS]
            predictions = {}
            if "popularity" in requested:
                predictions["popularity"] = np.broadcast_to(popularity, candidates.shape)
            if "lightgbm_products" in requested:
                features = scorer.predictors(frame)
                scores = np.zeros(candidates.shape, dtype=np.float32)
                for offset, product in enumerate(products):
                    eligible = candidates[:, offset]
                    if not eligible.any():
                        continue
                    model = models[product]
                    params = config[product]
                    scores[eligible, offset] = (
                        booster_scores(model, features[eligible], args.threads, params["best_iteration"])
                        if model is not None else params["fallback_probability"]
                    )
                predictions["lightgbm_products"] = scores

            for name, scores in predictions.items():
                ranks = top_candidates(scores, candidates)
                monthly[name].update(ranks, positives, complete)
                writers[name](ranking_frame(keys, scores, ranks, products, complete, positives, candidates))

    if not coverage.all():
        raise ValueError(f"The history is missing customers at {part.month}.")
    return monthly


def evaluate_recommendation(training, preprocessed, partitions, state, products, output, scratch, args, requested):
    popularity, models, config = fit_products(partitions, state, products, output, scratch, args, requested)
    scorer = (
        HistoryScorer(training, state, products, args.batch_size) if "lightgbm_products" in requested else None
    )
    monthly_rows, overall_rows, product_rows = [], [], []
    for split in ("valid", "test"):
        total = {model: RankingTotals(products) for model in requested}
        for part in partitions[split]:
            truth = ObservedOutcomes(preprocessed, part, products)
            monthly = score_recommendation_month(
                models, config, popularity, scorer, truth, part, split, output, args, products, requested,
            )
            for model, counts in monthly.items():
                metadata = {
                    "task": "recommendation", "model": model, "split": split,
                    AS_OF_MONTH: str(part.month), TARGET_MONTH: str(part.target),
                }
                monthly_rows.append({**metadata, **counts.summary()})
                product_rows.extend({**metadata, **row} for row in counts.product_rows())
                total[model].add(counts)
        for model, counts in total.items():
            metadata = {"task": "recommendation", "model": model, "split": split}
            overall_rows.append({**metadata, **counts.summary()})
            product_rows.extend({**metadata, AS_OF_MONTH: "ALL", **row} for row in counts.product_rows())
    write_csv(output / "reports" / "recommendation_recall_by_product.csv", pd.DataFrame(product_rows))
    return monthly_rows, overall_rows


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, default=DATA_DIR / "training")
    parser.add_argument("--preprocessed-dir", type=Path, default=DATA_DIR / "preprocessed")
    parser.add_argument("--mode", choices=["module", "pipeline-feb"], default="module")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--scratch-dir", type=Path, help="Parent for temporary disk-backed feature matrices.")
    parser.add_argument("--models", choices=MODEL_NAMES, nargs="+", default=MODEL_NAMES)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32_768)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logistic-c", type=float, nargs="+", default=[0.1, 1.0])
    parser.add_argument("--logistic-max-iter", type=int, default=100)
    parser.add_argument("--boost-rounds", type=int, default=150)
    parser.add_argument("--early-stopping-rounds", type=int, default=15)
    args = parser.parse_args()
    if min(args.threads, args.batch_size, args.logistic_max_iter, args.boost_rounds, args.early_stopping_rounds) < 1:
        parser.error("Thread, batch, iteration, and boosting limits must be positive.")
    if not all(c > 0 and np.isfinite(c) for c in args.logistic_c):
        parser.error("Logistic C values must be positive and finite.")
    return args


def main():
    args = arguments()
    training = args.training_dir.expanduser().resolve()
    preprocessed = args.preprocessed_dir.expanduser().resolve()
    destination = (args.output_dir or DATA_DIR / "baselines" / args.mode).expanduser().resolve()
    churn = tuple(model for model in CHURN_MODELS if model in args.models)
    rec = tuple(model for model in REC_MODELS if model in args.models)
    selected = {task: models for task, models in (("churn", churn), ("recommendation", rec)) if models}
    if destination.exists():
        raise FileExistsError(f"{destination} already exists. Choose another --output-dir.")
    if any(model.startswith("lightgbm") for model in args.models):
        import_lightgbm()

    products = tuple(read_json(training / "manifest.json")["products"])
    if len(products) != 24 or len(set(products)) != 24:
        raise ValueError("Expected 24 unique products for Santander evaluation.")
    configured = plans(training, args.mode, selected)
    scratch = (args.scratch_dir or destination.parent).expanduser().resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=destination.parent, prefix=".santander-baselines-") as temp_dir:
        staged = Path(temp_dir) / "results"
        monthly, overall = [], []
        manifest_tasks = {}
        for task, (partitions, state, state_path) in configured.items():
            evaluate = evaluate_churn if task == "churn" else evaluate_recommendation
            month_rows, overall_rows = evaluate(
                training, preprocessed, partitions, state, products, staged, scratch, args, selected[task],
            )
            monthly.extend(month_rows)
            overall.extend(overall_rows)
            manifest_tasks[task] = {
                "models": list(selected[task]),
                "feature_columns": state["feature_columns"],
                "source_preprocessor": str(state_path),
                "partitions": {split: [
                    {"path": str(part.path), AS_OF_MONTH: str(part.month), TARGET_MONTH: str(part.target)}
                    for part in months
                ] for split, months in partitions.items()},
            }
            write_json(staged / "models" / task / "feature_preprocessor.json", state)

        write_csv(staged / "reports" / "metrics_by_month.csv", pd.DataFrame(monthly))
        write_csv(staged / "reports" / "metrics_overall.csv", pd.DataFrame(overall))
        write_json(staged / "manifest.json", {
            "mode": args.mode, "tasks": manifest_tasks, "products_in_tie_break_order": products,
            "seed": args.seed, "logistic_c_grid": args.logistic_c,
            "logistic_max_iter": args.logistic_max_iter, "boost_rounds": args.boost_rounds,
            "early_stopping_rounds": args.early_stopping_rounds,
            "popularity_score": "positive training acquisitions; ties use product order",
            "churn_top_10_pct": "ceil(0.1 * labeled customers) per month; ties use customer ID",
            "recommendation_map_cohort": "all 24 current and future product statuses known; zero additions included",
            "recommendation_recall_cohort": "complete-case customers with at least one addition",
        })
        staged.rename(destination)

    print(f"Baseline results written to {destination}")


if __name__ == "__main__":
    main()
