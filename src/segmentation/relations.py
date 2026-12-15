"""Fixed centroid affinity and observed month-to-month cluster transitions."""

from itertools import combinations

import numpy as np
import pandas as pd

from ..feature_engineering.history import AS_OF_MONTH, CUSTOMER_ID


def row_normalize(weights):
    weights = np.asarray(weights, dtype=np.float64)
    mass = weights.sum(axis=1, keepdims=True)
    return np.divide(weights, mass, out=np.eye(weights.shape[0]), where=mass > 0)


def fixed_affinity(centroids):
    distance_squared = ((centroids[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    distinct = np.sqrt(distance_squared[distance_squared > 0])
    sigma = float(np.median(distinct)) if distinct.size else 1.0
    affinity = np.exp(-distance_squared / (2 * sigma ** 2))
    np.fill_diagonal(affinity, 0)
    return affinity, row_normalize(affinity), sigma


def transition_rows(previous, current, month, next_month, clusters):
    if next_month != month + 1:
        raise ValueError("Cluster transitions require two consecutive calendar months.")
    for frame, period in ((previous, month), (current, next_month)):
        if not frame[AS_OF_MONTH].eq(str(period)).all():
            raise ValueError("The assignment month does not match the transition endpoints.")
    if (
        previous["model_version"].nunique() != 1 or current["model_version"].nunique() != 1
        or previous["model_version"].iloc[0] != current["model_version"].iloc[0]
    ):
        raise ValueError("Both transition endpoints must use the same frozen cluster model.")

    matched = previous[[CUSTOMER_ID, "cluster_id"]].merge(
        current[[CUSTOMER_ID, "cluster_id"]], on=CUSTOMER_ID, validate="one_to_one",
        suffixes=("_from", "_to"),
    )
    indices = matched["cluster_id_from"].to_numpy() * clusters + matched["cluster_id_to"].to_numpy()
    counts = np.bincount(indices, minlength=clusters ** 2).reshape(clusters, clusters)
    size = counts.sum(axis=1)
    return [{
        AS_OF_MONTH: str(month), "next_month": str(next_month),
        "model_version": previous["model_version"].iloc[0], "cluster_from": i, "cluster_to": j,
        "matched_customers": int(counts[i, j]), "row_total": int(size[i]),
        "transition_rate": float(counts[i, j] / size[i]) if size[i] else np.nan,
    } for i in range(clusters) for j in range(clusters)]


def smooth_cluster_rates(eligible, additions, graph, beta, rho):
    """Estimate rates from permitted training counts; graph rows distribute neighbor mass."""
    if beta <= 0 or not 0 <= rho <= 1:
        raise ValueError("Require positive beta and rho between zero and one.")
    totals = eligible.sum(axis=0)
    global_rates = np.divide(additions.sum(axis=0), totals, out=np.zeros_like(totals, dtype=float), where=totals > 0)
    rates = (additions + beta * global_rates) / (eligible + beta)
    return rates, (1 - rho) * rates + rho * (graph @ rates)


def plot_affinity(weights, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(6, 5), layout="constrained")
    ax = fig.subplots()
    angles = np.linspace(0, 2 * np.pi, len(weights), endpoint=False)
    positions = np.column_stack([np.cos(angles), np.sin(angles)])
    maximum = weights.max() or 1
    for i, j in combinations(range(len(weights)), 2):
        ax.plot(*positions[[i, j]].T, color="#64748b", lw=0.5 + 4 * weights[i, j] / maximum, zorder=1)
    ax.scatter(*positions.T, s=1000, color="#245579", zorder=2)
    for row, (x, y) in enumerate(positions):
        ax.text(x, y, f"C{row}", color="white", ha="center", va="center", zorder=3)
    ax.set(xlim=(-1.4, 1.4), ylim=(-1.4, 1.4), aspect="equal", title="Centroid similarity on the fit snapshot")
    ax.axis("off")
    fig.savefig(path, dpi=160)
