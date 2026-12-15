"""Evaluate C2 and J0–J3 against the saved, validation-selected R4 blend."""

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits

from ..baselines.data import HistoryScorer, read_json, write_csv, write_json
from ..baselines.metrics import RankingTotals, top_candidates
from ..experiment_io import read_config, sha256_file, staged_directory
from ..feature_engineering.history import AS_OF_MONTH, CUSTOMER_ID
from ..pre_processing.panel import REC_HORIZON
from ..pre_processing.preprocess import DATA_DIR
from ..segmentation.deep import CONFIG, DEFAULT_OUTPUT as DEEP_OUTPUT, DeepSegmenter
from ..segmentation.kmeans import SegmentFeatures
from ..segmentation.relations import smooth_cluster_rates
from .benchmark import predict_nn, scoring_batches
from .contract import PreparedData, fixed_frames
from .export_gbm import load_baseline_models
from .train_nn import device_for, model_for, read_checkpoint, run_signature


RUNS = DATA_DIR / "experiments"
FAMILIES = {"J0": "c0", "J1": "c0", "J2": "c4", "J3": "c4"}
METRICS = ("scored_rows", "evaluated_rows", "excluded_for_missing_labels", "positive_customers",
           "positive_labels", "map_at_7", "recall_at_3")


class Segments:
    def __init__(self, directory, family, products, device, batch_size):
        self.manifest = read_json(directory / "manifest.json")
        self.family = family
        self.k = self.manifest["k"]
        if family == "c0":
            artifact = joblib.load(directory / "kmeans.joblib")
            graph = read_json(directory / "fixed_graph.json")
            if graph["model_version"] != self.manifest["version"]:
                raise ValueError("The C0 graph and segmentation versions differ.")
            self.estimator = artifact["model"]
            self.features = SegmentFeatures.restore(artifact["features"])
            self.sharing = np.asarray(graph["row_normalized_sharing"], dtype=np.float64)
        else:
            artifact = joblib.load(directory / "model.joblib")
            if artifact["family"] != family or artifact["selection_cutoff"] != self.manifest["selection_cutoff"]:
                raise ValueError(f"The {family.upper()} artifact differs from its selection manifest.")
            self.estimator = DeepSegmenter(artifact, device, batch_size)
            self.features = self.estimator.features
            self.sharing = np.asarray(artifact["sharing"], dtype=np.float64)
        if (
            tuple(self.features.blocks["ownership"]) != products
            or artifact["version"] != self.manifest["version"]
            or self.sharing.shape != (self.k, self.k)
            or (self.sharing < 0).any()
            or not np.allclose(self.sharing.sum(axis=1), 1)
        ):
            raise ValueError(f"Invalid segment model, sharing matrix or product order for {family}.")

    def membership(self, frame):
        if self.family == "c0":
            labels = self.estimator.predict(self.features.transform(frame))
            return np.eye(self.k, dtype=np.float32)[labels]
        memberships, _, _ = self.estimator.assign(frame)
        if memberships.shape != (len(frame), self.k) or (memberships < 0).any() or not np.allclose(
            memberships.sum(axis=1), 1,
        ):
            raise ValueError("Invalid C4 soft segment assignments.")
        return memberships


def rate_months(months, segment_manifests):
    first_valid = pd.Period(months["valid"][0], freq="M")
    first_test = pd.Period(months["test"][0], freq="M")
    if pd.Period(months["valid"][-1], freq="M") + REC_HORIZON > first_test:
        raise ValueError("Validation outcomes extend beyond the test forecast origin.")
    fit = max(pd.Period(item["fit_month"], freq="M") for item in segment_manifests)
    if any(pd.Period(item["selection_cutoff"], freq="M") > first_valid for item in segment_manifests):
        raise ValueError("Cluster selection used snapshots after the first validation forecast.")
    allowed = [
        month for month in months["train"]
        if fit <= pd.Period(month, freq="M") <= first_valid - REC_HORIZON
    ]
    if not allowed:
        raise ValueError("No recommendation training pairs with known outcomes at the rate cutoff.")
    return allowed


def add_rate_counts(eligible, additions, membership, batch):
    known = batch.candidates & batch.next_known
    gained = known & (batch.owned_next == 1)
    weights = membership.astype(np.float64, copy=False).T
    eligible += weights @ known.astype(np.float64)
    additions += weights @ gained.astype(np.float64)


def fit_rates(data, segments, training, months, batch_size):
    fields = list(dict.fromkeys([CUSTOMER_ID, AS_OF_MONTH, *(
        column for segment in segments.values() for column in segment.features.columns
    )]))
    eligible = {family: np.zeros((segment.k, len(data.products))) for family, segment in segments.items()}
    additions = {family: np.zeros_like(values) for family, values in eligible.items()}
    for month in months:
        print(f"Estimating segment product rates from training input {month}", flush=True)
        frames = fixed_frames(training / "history" / f"{month}.parquet", fields, batch_size)
        inputs = data.batches(month, batch_size, outcomes=True, features=False)
        for raw, batch in zip(frames, inputs, strict=True):
            if any(not np.array_equal(raw[key].to_numpy(), batch.keys[key].to_numpy())
                   for key in (CUSTOMER_ID, AS_OF_MONTH)):
                raise ValueError(f"Training history and recommendation keys differ at {month}.")
            for family, segment in segments.items():
                add_rate_counts(eligible[family], additions[family], segment.membership(raw), batch)
    return eligible, additions


@dataclass(frozen=True)
class Blend:
    variant: str
    beta: float
    rho: float
    weight: float

    @property
    def family(self):
        return FAMILIES[self.variant]

    def fields(self):
        return {"variant": self.variant, "beta": self.beta, "rho": self.rho, "lambda": self.weight}


def candidates(config):
    beta, rho, weights = config["beta"], config["rho"], config["lambda"]
    if not beta or 0 not in rho or 0 not in weights:
        raise ValueError("Include train-rate shrinkage and both zero-rho and zero-lambda controls.")
    if not all(np.isfinite(value) and value > 0 for value in beta) or not all(
        np.isfinite(value) and 0 <= value <= 1 for value in [*rho, *weights]
    ):
        raise ValueError("Require beta > 0 and rho/lambda within [0, 1].")
    return [
        Blend(variant, shrinkage, smoothing, weight)
        for variant in FAMILIES
        for shrinkage, smoothing, weight in product(beta, rho if variant in ("J1", "J3") else [0], weights)
        if weight > 0
    ]


def make_rates(trials, segments, eligible, additions):
    keys = {(trial.family, trial.beta, trial.rho) for trial in trials}
    return {
        (family, beta, rho): smooth_cluster_rates(
            eligible[family], additions[family], segments[family].sharing, beta, rho,
        )[1].astype(np.float32)
        for family, beta, rho in keys
    }


def score(split, data, scorer, boosters, booster_config, baseline, preprocessed, config,
          device, model, alpha, segments, rates, trials):
    fields = list(dict.fromkeys(column for segment in segments.values() for column in segment.features.columns))
    pooled = {trial: RankingTotals(data.products) for trial in [None, *trials]}
    monthly = {}
    for month in data.manifest["months"][split]:
        print(f"Scoring cluster-assisted recommendation at {month} ({split})", flush=True)
        totals = {trial: RankingTotals(data.products) for trial in pooled}
        batches = scoring_batches(
            month, split, data, scorer, boosters, booster_config, baseline, preprocessed, config,
            extra_history_columns=fields,
        )
        for batch, raw, _, gbm_ranks, gbm in batches:
            positives, complete = batch.evaluation()
            nn = predict_nn({"nn": model}, data, batch, device, config)["nn"]
            base = alpha * gbm + (1 - alpha) * nn
            ranks = gbm_ranks if alpha == 1 else top_candidates(base, batch.candidates)
            totals[None].update(ranks, positives, complete)
            memberships = {family: segments[family].membership(raw) for family in {trial.family for trial in trials}}
            local = {key: memberships[key[0]] @ rates[key] for key in {
                (trial.family, trial.beta, trial.rho) for trial in trials
            }}
            for trial in trials:
                blended = (1 - trial.weight) * base + trial.weight * local[trial.family, trial.beta, trial.rho]
                totals[trial].update(top_candidates(blended, batch.candidates), positives, complete)
        for trial, counts in totals.items():
            pooled[trial].add(counts)
        monthly[month] = {trial: counts.summary() for trial, counts in totals.items()}
    return {trial: counts.summary() for trial, counts in pooled.items()}, monthly


def choose(trials, scores):
    """A tied validation score leaves more of the original ranker in place."""
    if not all(np.isfinite(row["map_at_7"]) for row in scores.values()):
        raise ValueError("Undefined validation MAP@7 for cluster-assisted selection.")
    control = [Blend(variant, 0, 0, 0) for variant in FAMILIES]
    return {
        item.variant: max([item, *(trial for trial in trials if trial.variant == item.variant)],
                          key=lambda trial: (scores[trial if trial.weight else None]["map_at_7"], -trial.weight, -trial.rho))
        for item in control
    }


def reporting_rows(split, month, scores, selected):
    base = scores[None]
    yield {"variant": "R4", "split": split, AS_OF_MONTH: month, **base,
           "delta_map_at_7_vs_r4": 0, "delta_recall_at_3_pp_vs_r4": 0}
    for trial in selected.values():
        metrics = scores[trial if trial.weight else None]
        yield {
            **trial.fields(), "split": split, AS_OF_MONTH: month, **metrics,
            "delta_map_at_7_vs_r4": metrics["map_at_7"] - base["map_at_7"],
            "delta_recall_at_3_pp_vs_r4": 100 * (metrics["recall_at_3"] - base["recall_at_3"]),
        }


def load_reference(data, benchmark, device):
    plan = read_json(benchmark / "benchmark_plan.json")
    split = read_json(benchmark / "validation" / "selection.json")
    winner = split["validation_winner"]
    if not winner.startswith("gbm_plus_"):
        raise ValueError("The archived R4 benchmark must select a GBM and NN blend.")
    nn_name = winner.removeprefix("gbm_plus_")
    path = benchmark / "nn" / nn_name / "best.pt"
    if sha256_file(path) != split["checkpoint_sha256"][nn_name]["sha256"]:
        raise ValueError("The R4 checkpoint changed after validation selection.")
    checkpoint = read_checkpoint(path, "cpu")
    signature = checkpoint["signature"]
    config = signature["model_config"]
    if (
        data.manifest["months"] != plan["months"]
        or data.manifest["data_fingerprint"]["sha256"] != plan["prepared_sha256"]
        or signature != run_signature(data, signature["target"], signature["seed"], config)
    ):
        raise ValueError("Prepared data differs from the saved R4 benchmark.")
    model = model_for(data, config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    archive = pd.read_csv(benchmark / "benchmark_comparison.csv")
    reference = archive.loc[archive["model"].eq(winner) & archive[AS_OF_MONTH].eq("ALL")]
    return model, split["alpha_by_nn"][nn_name], reference.set_index("split", verify_integrity=True), winner, plan


def run(benchmark, prepared, training, preprocessed, baseline, c0, c4, output, config, device):
    data = PreparedData(prepared)
    model, alpha, reference, winner, plan = load_reference(data, benchmark, device)
    scoring = plan["config"]
    pa.set_cpu_count(scoring["arrow_threads"])
    size = scoring["comparison_batch_size"]
    state, boosters, booster_config, gbm = load_baseline_models(data, baseline)
    scorer = HistoryScorer(training, state, data.products, size)
    segments = {family: Segments(path, family, data.products, device, size)
                for family, path in (("c0", c0), ("c4", c4))}
    original, learned = (segments[family].features for family in ("c0", "c4"))
    if (
        segments["c0"].manifest["fit_month"] != segments["c4"].manifest["fit_month"]
        or original.columns != learned.columns
        or any(not np.allclose(
            pd.Series(getattr(original, field)).sort_index(),
            pd.Series(getattr(learned, field)).sort_index(),
            rtol=1e-10, atol=1e-10,
        ) for field in ("weights", "medians", "means", "scales"))
    ):
        raise ValueError("Use C0 and C4 fitted on the same snapshot with the same feature preprocessing and weights.")
    months = rate_months(data.manifest["months"], [segment.manifest for segment in segments.values()])
    eligible, additions = fit_rates(data, segments, training, months, size)

    trials = candidates(config)
    rates = make_rates(trials, segments, eligible, additions)
    shared = (data, scorer, boosters, booster_config, baseline, preprocessed, scoring, device, model, alpha, segments, rates)
    validation, validation_monthly = score("valid", *shared, trials)
    selected = choose(trials, validation)
    controls = {
        name: Blend(name, trial.beta, 0, trial.weight)
        for name, trial in selected.items() if name in ("J1", "J3")
    }
    test_trials = list(dict.fromkeys(trial for trial in [*selected.values(), *controls.values()] if trial.weight))
    test, test_monthly = score("test", *shared, test_trials)
    for split, results in (("valid", validation), ("test", test)):
        if not all(np.isclose(results[None][field], reference.loc[split, field], rtol=0, atol=1e-12)
                   for field in METRICS):
            raise ValueError(f"The fixed R4 benchmark could not be reproduced on {split}.")

    with staged_directory(output) as staged:
        write_json(staged / "selection.json", {
            "reference": winner, "gbm_sha256": gbm["sha256"], "r4_alpha": alpha,
            "prepared_sha256": plan["prepared_sha256"], "months": data.manifest["months"],
            "segment_versions": {family: segment.manifest["version"] for family, segment in segments.items()},
            "rate_input_months": months, "latest_rate_outcome": str(pd.Period(months[-1], freq="M") + REC_HORIZON),
            "selection": {variant: trial.fields() for variant, trial in selected.items()},
            "selection_metric": "pooled_validation_map_at_7",
        })
        write_csv(staged / "validation_grid.csv", pd.DataFrame([
            {"variant": "R4", **validation[None]},
            *({**Blend(variant, 0, 0, 0).fields(), **validation[None]} for variant in FAMILIES),
            *({**trial.fields(), **validation[trial]} for trial in trials),
        ]))
        write_csv(staged / "cluster_assisted_comparison.csv", pd.DataFrame([
            *reporting_rows("valid", "ALL", validation, selected), *reporting_rows("test", "ALL", test, selected),
        ]))
        write_csv(staged / "metrics_by_month.csv", pd.DataFrame([
            row for split, series in (("valid", validation_monthly), ("test", test_monthly))
            for month, metrics in series.items() for row in reporting_rows(split, month, metrics, selected)
        ]))
        graph_effect = []
        for name, control in controls.items():
            trial = selected[name]
            for split, results in (("valid", validation), ("test", test)):
                smoothed = results[trial if trial.weight else None]
                raw = results[control if control.weight else None]
                graph_effect.append({
                    **trial.fields(), "split": split,
                    "map_at_7_without_graph": raw["map_at_7"], "map_at_7_with_graph": smoothed["map_at_7"],
                    "delta_map_at_7_from_graph": smoothed["map_at_7"] - raw["map_at_7"],
                    "delta_recall_at_3_pp_from_graph": 100 * (smoothed["recall_at_3"] - raw["recall_at_3"]),
                })
        write_csv(staged / "graph_effect_at_fixed_weights.csv", pd.DataFrame(graph_effect))
        counts = [{
            "family": family, "cluster_id": cluster, "product_id": name,
            "known_eligible": values[cluster, index], "observed_additions": additions[family][cluster, index],
        } for family, values in eligible.items() for cluster in range(len(values))
            for index, name in enumerate(data.products)]
        write_csv(staged / "training_cluster_counts.csv", pd.DataFrame(counts))
        rate_rows = [{
            "family": family, "beta": beta, "rho": rho, "cluster_id": cluster,
            "product_id": name, "rate": values[cluster, index],
        } for (family, beta, rho), values in sorted(rates.items())
            for cluster in range(len(values)) for index, name in enumerate(data.products)]
        write_csv(staged / "cluster_rate_grid.csv", pd.DataFrame(rate_rows))
    print(f"Cluster-assisted benchmark saved to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=RUNS / "recommendation" / "module-benchmark")
    parser.add_argument("--prepared-dir", type=Path)
    parser.add_argument("--training-dir", type=Path, default=DATA_DIR / "training")
    parser.add_argument("--preprocessed-dir", type=Path, default=DATA_DIR / "preprocessed")
    parser.add_argument("--baseline-dir", type=Path, default=DATA_DIR / "baselines" / "module")
    parser.add_argument("--c0-dir", type=Path, default=RUNS / "segmentation" / "initial")
    parser.add_argument("--c4-dir", type=Path, default=DEEP_OUTPUT / "c4")
    parser.add_argument("--output-dir", type=Path, default=RUNS / "recommendation" / "cluster-assisted")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"{args.output_dir} already exists. Choose a new output directory.")
    with threadpool_limits(limits=4):
        run(
            args.benchmark_dir, args.prepared_dir or args.benchmark_dir / "prepared", args.training_dir,
            args.preprocessed_dir, args.baseline_dir, args.c0_dir, args.c4_dir, args.output_dir,
            read_config(args.config)["recommendation"], device_for(args.device),
        )


if __name__ == "__main__":
    main()
