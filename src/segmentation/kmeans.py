"""C0 MiniBatchKMeans segmentation and C2 fixed graph artifacts."""

import argparse
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from threadpoolctl import threadpool_limits

from ..baselines.data import iter_frames, parquet_batches, read_json, write_csv, write_json
from ..experiment_io import ROOT, fingerprint, package_versions, read_config, staged_directory
from ..feature_engineering.history import AS_OF_MONTH, CUSTOMER_ID
from ..pre_processing.cleaning import ACTIVITY, INCOME, TENURE
from ..pre_processing.model_inputs import QUALITY_FLAGS
from ..pre_processing.preprocess import DATA_DIR
from .relations import fixed_affinity, plot_affinity, transition_rows

DEFAULT_CONFIG = ROOT / "configs" / "segmentation_graph.yaml"
DEFAULT_TRAINING = DATA_DIR / "training"


class SegmentFeatures:
    def __init__(self, products, weights):
        self.blocks = {
            "ownership": list(products),
            "history": [
                "products_added_3m", "products_dropped_3m", "product_pairs_observed_3m", "months_observed",
                *(f"ownership_streak__{product}" for product in products),
            ],
            "profile": ["age", TENURE, INCOME, ACTIVITY],
        }
        self.columns = [column for block in self.blocks.values() for column in block]
        if set(weights) != set(self.blocks) or any(not np.isfinite(value) or value <= 0 for value in weights.values()):
            raise ValueError("Each segmentation block must have a positive finite weight.")
        self.weights = {key: value / sum(weights.values()) for key, value in weights.items()}

    def raw_features(self, frame):
        raw = frame[self.columns].astype("float64")
        raw[INCOME] = np.log1p(raw[INCOME].where(raw[INCOME] >= 0))
        return raw

    def fit(self, frame):
        raw = self.raw_features(frame)
        self.medians = raw.median().fillna(0.0).to_dict()
        filled = raw.fillna(self.medians)
        means = filled.mean()
        scales = filled.std(ddof=0).replace(0, 1)
        # Preserve the binary scale of ownership and current activity.
        binary = [*self.blocks["ownership"], ACTIVITY]
        means.loc[binary], scales.loc[binary] = 0.0, 1.0
        self.means, self.scales = means.to_dict(), scales.to_dict()
        return self

    def transform(self, frame, *, weighted=True):
        raw = self.raw_features(frame).fillna(self.medians)
        normalized = (raw - pd.Series(self.means)) / pd.Series(self.scales)
        if weighted:
            for name, columns in self.blocks.items():
                normalized.loc[:, columns] *= np.sqrt(self.weights[name] / len(columns))
        values = normalized[self.columns].to_numpy(dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Segmentation produced non-finite feature values.")
        return values

    def state(self):
        return {
            "products": self.blocks["ownership"], "weights": self.weights, "medians": self.medians,
            "means": self.means, "scales": self.scales,
        }

    @classmethod
    def restore(cls, state):
        result = cls(state["products"], state["weights"])
        result.medians, result.means, result.scales = state["medians"], state["means"], state["scales"]
        return result


def require_snapshot(frame, month):
    ids = frame[CUSTOMER_ID]
    if ids.hasnans or ids.has_duplicates or not frame[AS_OF_MONTH].eq(str(month)).all():
        raise ValueError(f"Invalid or repeated customer-month keys at {month}.")


def validation_samples(history, validation_months, encoder, config):
    frames = {}
    for month in validation_months:
        raw = pd.read_parquet(history / f"{month}.parquet", columns=[CUSTOMER_ID, AS_OF_MONTH, *encoder.columns])
        require_snapshot(raw, month)
        sample = raw.sample(min(len(raw), config["metric_sample_size"]), random_state=42).sort_values(CUSTOMER_ID)
        frames[month] = (encoder.transform(sample), encoder.transform(sample, weighted=False))
    return frames


def internal_metrics(original, labels):
    active = np.unique(labels).size
    if not 1 < active < len(labels):
        return np.nan, np.nan
    return float(silhouette_score(original, labels)), float(davies_bouldin_score(original, labels))


def select_kmeans(train, validation, config):
    metrics, predictions = [], {}
    selected = None
    for k in config["cluster_counts"]:
        for seed in config["seeds"]:
            start = perf_counter()
            estimator = MiniBatchKMeans(
                n_clusters=k, random_state=seed, n_init=config["n_init"], batch_size=config["batch_size"],
            ).fit(train)
            duration = perf_counter() - start
            trial = []
            for month, (weighted, original) in validation.items():
                labels = estimator.predict(weighted)
                silhouette, db = internal_metrics(original, labels)
                predictions[(k, seed, month)] = labels
                trial.append(silhouette)
                metrics.append({
                    "k": k, "seed": seed, AS_OF_MONTH: str(month), "rows": len(labels),
                    "silhouette_in_unweighted_space": silhouette, "davies_bouldin_in_unweighted_space": db,
                    "observed_clusters": int(np.unique(labels).size), "fit_seconds": duration,
                })
            if np.isfinite(trial).all():
                score = float(np.mean(trial))
                if selected is None or score > selected[0]:
                    selected = (score, k, seed, estimator)

    if selected is None:
        raise ValueError("No candidate produced an evaluable clustering on every validation snapshot.")
    stability = []
    for k in config["cluster_counts"]:
        for i, left in enumerate(config["seeds"]):
            for right in config["seeds"][i + 1:]:
                for month in validation:
                    stability.append({
                        "k": k, "seed_left": left, "seed_right": right, AS_OF_MONTH: str(month),
                        "adjusted_rand": adjusted_rand_score(
                            predictions[(k, left, month)], predictions[(k, right, month)],
                        ),
                    })
    return selected, metrics, stability


def assign(frame, encoder, estimator, distance_cutoff, version):
    values = encoder.transform(frame)
    clusters = estimator.predict(values)
    distance = np.linalg.norm(values - estimator.cluster_centers_[clusters], axis=1)
    return frame[[CUSTOMER_ID, AS_OF_MONTH]].reset_index(drop=True).assign(
        cluster_id=clusters, distance_to_centroid=distance,
        assignment_confidence=1 / (1 + distance / distance_cutoff),
        outside_train_distance=distance > distance_cutoff, model_version=version,
    )


def write_assignments(path, artifact, month, destination, batch_size):
    encoder = SegmentFeatures.restore(artifact["features"])
    last = None
    with parquet_batches(destination) as write:
        for frame in iter_frames(path, [CUSTOMER_ID, AS_OF_MONTH, *encoder.columns], batch_size):
            require_snapshot(frame, month)
            ids = frame[CUSTOMER_ID]
            if not ids.is_monotonic_increasing or (last is not None and ids.iloc[0] <= last):
                raise ValueError("Customer IDs must be in canonical order across scoring batches.")
            last = ids.iloc[-1]
            result = assign(frame, encoder, artifact["model"], artifact["distance_cutoff"], artifact["version"])
            write(result)


def export_profile(frame, assigned, columns, path):
    raw = frame[[CUSTOMER_ID, *columns]].merge(
        assigned[[CUSTOMER_ID, "cluster_id"]], on=CUSTOMER_ID, validate="one_to_one",
    )
    raw = raw.astype(dict.fromkeys(columns, "float64"))
    baseline = raw[columns].mean()
    rows = []
    for cluster, group in raw.groupby("cluster_id", sort=True):
        for column in columns:
            values = group[column].dropna()
            quartiles = values.quantile([0.25, 0.50, 0.75])
            average = values.mean()
            rows.append({
                "cluster_id": cluster, "segment_size": len(group), "feature": column,
                "observed": len(values), "missing_rate": 1 - len(values) / len(group),
                "mean": average, "p25": quartiles.iloc[0], "median": quartiles.iloc[1],
                "p75": quartiles.iloc[2], "all_customer_mean": baseline[column],
                "difference_from_all_customers": average - baseline[column],
            })
    write_csv(path, pd.DataFrame(rows))


def train(training, history, output, config_path, scheme):
    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose another --output-dir.")
    config = read_config(config_path)
    cutoff = pd.Period(config["fit_month"], freq="M")
    validation = tuple(pd.Period(month, freq="M") for month in config["validation_months"])
    test = pd.Period(config["test_month"], freq="M")
    timeline = tuple(sorted({cutoff, test, *validation, *(
        pd.Period(month, freq="M") for month in config["transition_months"]
    )}))
    if not validation or cutoff >= min(validation) or max(validation) >= test:
        raise ValueError("Fit, validation, and test snapshots must be in chronological order.")
    manifest_path = training / "manifest.json"
    products = tuple(read_json(manifest_path)["products"])
    encoder = SegmentFeatures(products, config["weight_schemes"][scheme])
    raw = pd.read_parquet(history / f"{cutoff}.parquet")
    require_snapshot(raw, cutoff)
    profile_columns = [
        *encoder.columns,
        *(flag for flag in (*QUALITY_FLAGS, "lag2_record_missing", "lag3_record_missing") if flag in raw),
    ]
    raw = raw[[CUSTOMER_ID, AS_OF_MONTH, *profile_columns]]
    encoder.fit(raw)
    standardized = encoder.transform(raw)
    samples = validation_samples(history, validation, encoder, config)
    with threadpool_limits(limits=4):
        (selection_score, clusters, seed, model), metrics, stability = select_kmeans(standardized, samples, config)
    assigned = model.predict(standardized)
    distances = np.linalg.norm(standardized - model.cluster_centers_[assigned], axis=1)
    distance_cutoff = float(np.quantile(distances, 0.95)) or 1.0
    selection_sources = fingerprint([manifest_path, *(history / f"{m}.parquet" for m in (cutoff, *validation))])
    version = f"c0-{cutoff}-{scheme}-{clusters}-{seed}-{selection_sources['sha256'][:10]}"
    artifact = {
        "features": encoder.state(), "model": model, "version": version, "fit_month": str(cutoff),
        "distance_cutoff": distance_cutoff,
    }
    with staged_directory(output) as staged:
        joblib.dump(artifact, staged / "kmeans.joblib")
        write_json(staged / "manifest.json", {
            "version": version, "fit_month": str(cutoff), "selection_cutoff": str(max(validation)),
            "test_month": str(test), "weight_scheme": scheme, "k": clusters, "seed": seed,
            "selection_metric": "mean validation silhouette in the common unweighted feature space",
            "selection_score": selection_score, "features": encoder.state(), "config": config,
            "selection_sources": selection_sources, "packages": package_versions("numpy", "pandas", "scikit-learn"),
        })
        write_csv(staged / "validation_metrics.csv", pd.DataFrame(metrics))
        write_csv(staged / "seed_stability.csv", pd.DataFrame(stability))

        affinity, graph, sigma = fixed_affinity(model.cluster_centers_.astype(np.float64))
        nodes = list(range(clusters))
        write_csv(staged / "fixed_graph_edges.csv", pd.DataFrame([
            {"cluster_from": i, "cluster_to": j, "w_similarity": affinity[i, j], "sharing_weight": graph[i, j]}
            for i in nodes for j in nodes if i != j
        ]))
        write_json(staged / "fixed_graph.json", {
            "model_version": version, "fit_month": str(cutoff), "sigma": sigma,
            "w_similarity": affinity.tolist(), "row_normalized_sharing": graph.tolist(),
        })
        plot_affinity(affinity, staged / "fixed_graph.png")

        for month in timeline:
            print(f"Assigning customers at {month}", flush=True)
            write_assignments(
                history / f"{month}.parquet", artifact, month,
                staged / "assignments" / f"{month}.parquet", config["batch_size"],
            )
        assignment_columns = [CUSTOMER_ID, AS_OF_MONTH, "cluster_id", "model_version"]
        fit_assignments = pd.read_parquet(staged / "assignments" / f"{cutoff}.parquet", columns=assignment_columns)
        export_profile(raw, fit_assignments, profile_columns, staged / "fit_profiles.csv")
        transitions = []
        previous = None
        previous_month = None
        for month in timeline:
            current = pd.read_parquet(staged / "assignments" / f"{month}.parquet", columns=assignment_columns)
            if previous_month is not None and month == previous_month + 1:
                rows = transition_rows(previous, current, previous_month, month, clusters)
                transitions.extend({**row, "descriptive_after_selection": month > max(validation)} for row in rows)
            previous, previous_month = current, month
        write_csv(staged / "observed_cluster_transitions.csv", pd.DataFrame(transitions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    fit = actions.add_parser("train")
    fit.add_argument("--training-dir", type=Path, default=DEFAULT_TRAINING)
    fit.add_argument("--history-dir", type=Path)
    fit.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    fit.add_argument("--weight-scheme", choices=("initial", "equal", "behavior"), default="initial")
    fit.add_argument("--output-dir", type=Path)
    predict = actions.add_parser("predict")
    predict.add_argument("--artifact", type=Path, required=True)
    predict.add_argument("--history-dir", type=Path, default=DEFAULT_TRAINING / "history")
    predict.add_argument("--month", required=True)
    predict.add_argument("--output", type=Path, required=True)
    evaluate = actions.add_parser("evaluate")
    evaluate.add_argument("--artifact", type=Path, required=True)
    evaluate.add_argument("--history-dir", type=Path, default=DEFAULT_TRAINING / "history")
    evaluate.add_argument("--month", required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.action == "train":
        destination = args.output_dir or DATA_DIR / "experiments" / "segmentation" / args.weight_scheme
        train(args.training_dir, args.history_dir or args.training_dir / "history", destination, args.config, args.weight_scheme)
    else:
        if args.output.exists():
            raise FileExistsError(args.output)
        artifact = joblib.load(args.artifact)
        month = pd.Period(args.month, freq="M")
        history_path = args.history_dir / f"{month}.parquet"
        if args.action == "predict":
            write_assignments(history_path, artifact, month, args.output, 32_768)
        else:
            encoder = SegmentFeatures.restore(artifact["features"])
            raw = pd.read_parquet(history_path, columns=[CUSTOMER_ID, AS_OF_MONTH, *encoder.columns])
            require_snapshot(raw, month)
            sample = raw.sample(min(len(raw), 10_000), random_state=42)
            labels = artifact["model"].predict(encoder.transform(sample))
            silhouette, db = internal_metrics(encoder.transform(sample, weighted=False), labels)
            write_csv(args.output, pd.DataFrame([{
                AS_OF_MONTH: str(month), "model_version": artifact["version"], "rows": len(sample),
                "silhouette_in_unweighted_space": silhouette, "davies_bouldin_in_unweighted_space": db,
            }]))


if __name__ == "__main__":
    main()
