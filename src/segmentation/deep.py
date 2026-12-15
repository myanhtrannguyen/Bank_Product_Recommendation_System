"""Fit C1, C3 and C4, select on later snapshots, and export frozen inference artifacts."""

import argparse
import fcntl
import hashlib
from itertools import combinations
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score, pairwise_distances_argmin_min, silhouette_score
from threadpoolctl import threadpool_limits

from ..baselines.data import iter_frames, parquet_batches, read_json, write_csv, write_json
from ..experiment_io import ROOT, atomic_json, fingerprint, package_versions, read_config, staged_directory
from ..feature_engineering.history import AS_OF_MONTH, CUSTOMER_ID
from ..pre_processing.cleaning import ACTIVITY
from ..pre_processing.model_inputs import QUALITY_FLAGS
from ..pre_processing.preprocess import DATA_DIR
from ..recommendation.train_nn import device_for
from .graph_models import Autoencoder, aggregate_affinity, feature_loss, representative_graph, train_graph
from .kmeans import DEFAULT_CONFIG as BASE_CONFIG
from .kmeans import SegmentFeatures, export_profile, internal_metrics, require_snapshot
from .relations import plot_affinity, transition_rows


CONFIG = ROOT / "configs" / "segmentation_extended.yaml"
DEFAULT_OUTPUT = DATA_DIR / "experiments" / "segmentation" / "deep"
FAMILIES = ("c1", "c3", "c4")


def cpu_state(module):
    return {name: tensor.detach().cpu().clone() for name, tensor in module.state_dict().items()}


def train_autoencoder(inputs, targets, observed, binary, blocks, config, seed, device):
    torch.manual_seed(seed)
    random = np.random.default_rng(seed)
    model = Autoencoder(inputs.shape[1], config["hidden_width"], config["latent_width"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    binary = torch.as_tensor(binary, device=device)
    history = []
    for epoch in range(config["epochs"]):
        total = 0.0
        order = random.permutation(len(inputs))
        for start in range(0, len(inputs), config["batch_size"]):
            rows = order[start:start + config["batch_size"]]
            x, y, mask = [torch.as_tensor(values[rows], device=device) for values in (inputs, targets, observed)]
            loss = feature_loss(model(x), y, mask, binary, blocks, x.new_ones(len(rows)))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite autoencoder reconstruction loss.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(rows)
        history.append({"epoch": epoch + 1, "train_reconstruction": total / len(inputs)})
        print(f"C1 autoencoder seed {seed}, epoch {epoch + 1}: {history[-1]['train_reconstruction']:.6f}", flush=True)
    return model.eval(), history


def encode(model, values, device, batch_size):
    with torch.inference_mode():
        return np.concatenate([
            model.encoder(torch.as_tensor(values[start:start + batch_size], device=device)).cpu().numpy()
            for start in range(0, len(values), batch_size)
        ])


class DeepSegmenter:
    def __init__(self, artifact, device, batch_size):
        self.artifact = artifact
        self.features = SegmentFeatures.restore(artifact["features"])
        self.device, self.batch_size = device, batch_size
        self.model = Autoencoder(len(self.features.columns), artifact["hidden_width"], artifact["latent_width"])
        self.model.load_state_dict(artifact["autoencoder"])
        self.model.to(device).eval()

    def assign(self, frame):
        latent = encode(self.model, self.features.transform(frame), self.device, self.batch_size)
        return assign_latent(latent, self.artifact)


def assign_latent(latent, artifact):
    nodes, distances = pairwise_distances_argmin_min(latent, artifact["centers"])
    geometry = artifact["embedding"][nodes] if "graph_state" in artifact else latent
    return artifact["membership"][nodes], distances, geometry


def micro_nodes(latent, targets, observed, clusters, base, seed):
    estimator = MiniBatchKMeans(
        n_clusters=clusters, random_state=seed, n_init=base["n_init"], batch_size=base["batch_size"],
    ).fit(latent)
    occupied = np.unique(estimator.predict(latent))
    centers = estimator.cluster_centers_[occupied]
    labels, _ = pairwise_distances_argmin_min(latent, centers)
    counts = np.bincount(labels, minlength=len(centers))
    # After removing unused centroids, labels index the same centers at fit and inference.
    active = counts > 0
    centers = centers[active]
    labels = np.cumsum(active)[labels] - 1
    counts = counts[active]
    known = np.column_stack([np.bincount(labels, w, minlength=len(counts)) for w in observed.T])
    sums = np.column_stack([
        np.bincount(labels, weight, minlength=len(counts)) for weight in (targets * observed).T
    ])
    means = np.divide(sums, known, out=np.zeros_like(sums), where=known > 0)
    return centers, counts, means, known / counts[:, None]


def fit_seed(features, frame, samples, base, config, seed, device):
    ae_conf, graph_conf = config["autoencoder"], config["graph"]
    targets = features.transform(frame, weighted=False)
    observed = features.raw_features(frame).notna().to_numpy(dtype=np.float32)
    binary = np.isin(features.columns, [*features.blocks["ownership"], ACTIVITY])
    if not np.isin(targets[:, binary][observed[:, binary] > 0], [0, 1]).all():
        raise ValueError("Segmentation expects binary product and activity fields.")
    blocks = [list(map(features.columns.index, columns)) for columns in features.blocks.values()]
    inputs = features.transform(frame)
    autoencoder, log = train_autoencoder(inputs, targets, observed, binary, blocks, ae_conf, seed, device)
    latent = encode(autoencoder, inputs, device, ae_conf["batch_size"])
    shared = {
        "features": features.state(), "autoencoder": cpu_state(autoencoder),
        "hidden_width": ae_conf["hidden_width"], "latent_width": ae_conf["latent_width"], "seed": seed,
    }
    candidates = {}
    logs = {"autoencoder": log}
    for k in base["cluster_counts"]:
        kmeans = MiniBatchKMeans(
            n_clusters=k, n_init=base["n_init"], batch_size=base["batch_size"], random_state=seed,
        ).fit(latent)
        centers = kmeans.cluster_centers_
        candidates[("c1", k)] = {
            **shared, "centers": centers, "embedding": centers,
            "membership": np.eye(k, dtype=np.float32),
        }

    k = graph_conf["clusters"]
    centers, counts, means, known = micro_nodes(latent, targets, observed, graph_conf["representatives"], base, seed)
    support, weights, sigma = representative_graph(centers, graph_conf["neighbors"])
    graph_parameters = {**graph_conf, "n_init": base["n_init"]}
    for family in ("c3", "c4"):
        print(f"Fitting {family.upper()} graph, seed {seed}, {len(centers)} representative nodes", flush=True)
        model, embedding, soft, attention, logs[family] = train_graph(
            centers, means, known, counts, binary, blocks, support, weights, graph_parameters, k, seed, device,
            attention=family == "c4",
        )
        density, sharing = aggregate_affinity(attention, soft, counts)
        candidates[(family, k)] = {
            **shared, "centers": centers, "embedding": embedding, "membership": soft,
            "graph_state": cpu_state(model), "graph_config": graph_parameters, "attention": attention,
            "affinity": density, "sharing": sharing, "counts": counts, "node_targets": means,
            "node_observed": known, "node_support": support, "node_prior": weights, "sigma": sigma,
        }

    validation, predictions = [], {}
    for month, sample in samples.items():
        original = features.transform(sample, weighted=False)
        sample_latent = encode(autoencoder, features.transform(sample), device, ae_conf["batch_size"])
        for (family, count), artifact in candidates.items():
            soft, _, _ = assign_latent(sample_latent, artifact)
            labels = soft.argmax(axis=1)
            silhouette, db = internal_metrics(original, labels)
            validation.append({
                "family": family, "k": count, "seed": seed, AS_OF_MONTH: month, "rows": len(labels),
                "silhouette_in_unweighted_space": silhouette, "davies_bouldin_in_unweighted_space": db,
                "observed_clusters": int(np.unique(labels).size),
            })
            predictions[(family, count, month)] = labels
    return {"candidates": candidates, "validation": validation, "predictions": predictions, "logs": logs}


def sampled_snapshot(history, month, features, count):
    raw = pd.read_parquet(history / f"{month}.parquet", columns=[CUSTOMER_ID, AS_OF_MONTH, *features.columns])
    require_snapshot(raw, month)
    return raw.sample(min(len(raw), count), random_state=42).sort_values(CUSTOMER_ID)


def select_runs(trials, validation_months):
    evaluations, stability = [], []
    for seed, entry in trials.items():
        evaluations.extend(entry["validation"])
        for peer in (s for s in trials if s > seed):
            for family, k in entry["candidates"]:
                for month in validation_months:
                    key = family, k, month
                    ari = adjusted_rand_score(entry["predictions"][key], trials[peer]["predictions"][key])
                    stability.append({
                        "family": family, "k": k, "seed_left": seed, "seed_right": peer,
                        AS_OF_MONTH: month, "adjusted_rand": ari,
                    })
    metrics = pd.DataFrame(evaluations)
    scores = metrics.groupby(["family", "k", "seed"])["silhouette_in_unweighted_space"].agg(["count", "mean"])
    scores = scores.loc[scores["count"].eq(len(validation_months)), "mean"]
    selected = {}
    for family in FAMILIES:
        if family not in scores.index.get_level_values("family"):
            raise ValueError(f"{family.upper()} has no evaluable clustering on all validation snapshots.")
        (k, seed) = scores.loc[family].idxmax()
        selected[family] = int(k), int(seed), float(scores.loc[family, k, seed])
    return selected, metrics, pd.DataFrame(
        stability, columns=["family", "k", "seed_left", "seed_right", AS_OF_MONTH, "adjusted_rand"],
    )


def export_run(output, artifact, family, source, history, raw_fit, base, config, fit, validation, test, device):
    columns = [CUSTOMER_ID, AS_OF_MONTH, *artifact["features"]["means"]]
    segmenter = DeepSegmenter(artifact, device, config["autoencoder"]["batch_size"])
    soft, distances, _ = segmenter.assign(raw_fit)
    cutoff = float(np.quantile(distances, 0.95)) or 1.0
    assignment = raw_fit[[CUSTOMER_ID]].assign(cluster_id=soft.argmax(axis=1))
    detailed = sampled_snapshot(history, test, segmenter.features, base["metric_sample_size"])
    test_soft, _, embedding = segmenter.assign(detailed)
    test_labels = test_soft.argmax(axis=1)
    original = segmenter.features.transform(detailed, weighted=False)
    silhouette, db = internal_metrics(original, test_labels)
    distinct = np.unique(test_labels).size
    # A populated cluster can still collapse to one representative in the embedding.
    latent_silhouette = silhouette_score(embedding, test_labels) if 1 < distinct < len(test_labels) else np.nan
    with staged_directory(output) as staged:
        joblib.dump(artifact, staged / "model.joblib")
        write_json(staged / "manifest.json", {
            "family": family, "version": artifact["version"], "seed": artifact["seed"], "k": artifact["k"],
            "fit_month": fit, "selection_cutoff": max(validation), "test_month": test,
            "selection_score": artifact["selection_score"], "distance_cutoff": cutoff, "source": source,
        })
        write_csv(staged / "test_metrics.csv", pd.DataFrame([{
            "family": family, AS_OF_MONTH: test, "rows": len(detailed), "observed_clusters": distinct,
            "silhouette_in_unweighted_space": silhouette, "davies_bouldin_in_unweighted_space": db,
            "silhouette_in_embedding": latent_silhouette,
        }]))
        profile = [*segmenter.features.columns, *(flag for flag in QUALITY_FLAGS if flag in raw_fit)]
        export_profile(raw_fit, assignment, profile, staged / "fit_profiles.csv")
        if family != "c1":
            write_json(staged / "graph.json", {
                "version": artifact["version"], "macro_density": artifact["affinity"].tolist(),
                "row_normalized_sharing": artifact["sharing"].tolist(),
                "representative_bandwidth": artifact["sigma"],
            })
            plot_affinity(artifact["affinity"], staged / "graph.png")

        previous = previous_month = None
        transitions = []
        timeline = sorted({pd.Period(item, freq="M") for item in [*base["transition_months"], fit, test, *validation]})
        for month in timeline:
            path = staged / "assignments" / f"{month}.parquet"
            last_id = None
            with parquet_batches(path) as write:
                for batch in iter_frames(history / f"{month}.parquet", columns, segmenter.batch_size):
                    require_snapshot(batch, month)
                    ids = batch[CUSTOMER_ID]
                    if not ids.is_monotonic_increasing or (last_id is not None and ids.iloc[0] <= last_id):
                        raise ValueError(f"Unordered customer keys at {month}.")
                    last_id = ids.iloc[-1]
                    memberships, distance, _ = segmenter.assign(batch)
                    confidence = 1 / (1 + distance / cutoff) if family == "c1" else memberships.max(axis=1)
                    write(batch[[CUSTOMER_ID, AS_OF_MONTH]].assign(
                        cluster_id=memberships.argmax(axis=1), assignment_confidence=confidence,
                        outside_train_distance=distance > cutoff, model_version=artifact["version"],
                        **{f"membership_{i}": memberships[:, i] for i in range(artifact["k"])},
                    ))
            current = pd.read_parquet(path, columns=[CUSTOMER_ID, AS_OF_MONTH, "cluster_id", "model_version"])
            if previous_month is not None and month == previous_month + 1:
                transitions.extend(transition_rows(previous, current, previous_month, month, artifact["k"]))
            previous, previous_month = current, month
        write_csv(staged / "observed_cluster_transitions.csv", pd.DataFrame(transitions))


def run(training, output, base, config, scheme, device):
    history = training / "history"
    fit = str(pd.Period(base["fit_month"], freq="M"))
    validation = [str(pd.Period(month, freq="M")) for month in base["validation_months"]]
    test = str(pd.Period(base["test_month"], freq="M"))
    if not validation or not fit < min(validation) <= max(validation) < test:
        raise ValueError("Fit, validation and test must be chronological.")
    if not 0 <= config["graph"]["pretrain_epochs"] < config["graph"]["epochs"]:
        raise ValueError("Graph training must include at least one joint clustering epoch.")
    source = fingerprint([training / "manifest.json", *(history / f"{m}.parquet" for m in (fit, *validation))])
    packages = package_versions("torch", "numpy", "pandas", "scikit-learn")
    plan = {"source": source, "base": base, "config": config, "scheme": scheme, "device": str(device),
            "packages": packages}
    plan_path = output / "deep_plan.json"
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError("The run directory belongs to a different deep segmentation configuration.")
    atomic_json(plan_path, plan)
    version = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:12]

    features = SegmentFeatures(tuple(read_json(training / "manifest.json")["products"]), base["weight_schemes"][scheme])
    fit_path = history / f"{fit}.parquet"
    available = pq.read_schema(fit_path).names
    audit_flags = [flag for flag in QUALITY_FLAGS if flag in available]
    raw_fit = pd.read_parquet(fit_path, columns=[CUSTOMER_ID, AS_OF_MONTH, *features.columns, *audit_flags])
    require_snapshot(raw_fit, fit)
    features.fit(raw_fit)
    samples = {m: sampled_snapshot(history, m, features, base["metric_sample_size"]) for m in validation}
    trials = {}
    for seed in base["seeds"]:
        destination = output / "trials" / str(seed)
        if not destination.exists():
            with staged_directory(destination) as staged:
                trial = fit_seed(features, raw_fit, samples, base, config, seed, device)
                joblib.dump(trial, staged / "trial.joblib")
                for component, rows in trial["logs"].items():
                    write_csv(staged / f"{component}_epochs.csv", pd.DataFrame(rows))
        trials[seed] = joblib.load(destination / "trial.joblib")

    selected, metrics, stability = select_runs(trials, validation)
    atomic_json(output / "selection.json", {family: dict(zip(("k", "seed", "silhouette"), result))
                                             for family, result in selected.items()})
    write_csv(output / "validation_metrics.csv", metrics)
    write_csv(output / "seed_stability.csv", stability)
    for family, (k, seed, score) in selected.items():
        artifact = trials[seed]["candidates"][(family, k)]
        artifact.update(
            family=family, k=k, fit_month=fit, selection_cutoff=max(validation),
            version=f"{family}-{scheme}-{k}-{seed}-{version}", selection_score=score,
        )
        if not (output / family).exists():
            export_run(
                output / family, artifact, family, source, history, raw_fit, base, config, fit, validation, test, device,
            )
    comparison = []
    for family, (k, seed, score) in selected.items():
        values = metrics.loc[metrics["family"].eq(family) & metrics["k"].eq(k) & metrics["seed"].eq(seed)]
        agreement = stability.loc[stability["family"].eq(family) & stability["k"].eq(k), "adjusted_rand"]
        held_out = pd.read_csv(output / family / "test_metrics.csv").iloc[0]
        comparison.append({
            "family": family, "k": k, "seed": seed, "validation_silhouette": score,
            "validation_davies_bouldin": values["davies_bouldin_in_unweighted_space"].mean(),
            "validation_cross_seed_ari": agreement.mean(),
            "test_month": test, "test_silhouette": held_out["silhouette_in_unweighted_space"],
            "test_davies_bouldin": held_out["davies_bouldin_in_unweighted_space"],
            "test_silhouette_in_embedding": held_out["silhouette_in_embedding"],
        })
    write_csv(output / "segmentation_comparison.csv", pd.DataFrame(comparison))
    atomic_json(output / "environment.json", packages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, default=DATA_DIR / "training")
    parser.add_argument("--base-config", type=Path, default=BASE_CONFIG)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--weight-scheme", default="initial", choices=("initial", "equal", "behavior"))
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".run.lock").open("a") as lock, threadpool_limits(limits=4):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(
            args.training_dir, args.output_dir, read_config(args.base_config), read_config(args.config),
            args.weight_scheme, device_for(args.device),
        )


if __name__ == "__main__":
    main()
