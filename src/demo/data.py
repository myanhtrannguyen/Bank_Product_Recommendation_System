"""Build the February demo package from the three frozen model outputs."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb


DATA = Path(__file__).resolve().parents[2] / "data" / "SantanderProductRecommendation"
AS_OF = "2016-02"
RISK_TARGET = "2016-05"
PRODUCT_TARGET = "2016-03"
HISTORY_MONTHS = ("2015-09", "2015-10", "2015-11", "2015-12", "2016-01", AS_OF)
DEFAULT_BUNDLE = DATA / "demo" / AS_OF
R4_RANKINGS = DATA / "experiments" / "recommendation" / "demo-feb" / "rankings"

PRODUCTS = {
    "ind_ahor_fin_ult1": "Savings account", "ind_aval_fin_ult1": "Guarantees",
    "ind_cco_fin_ult1": "Current account", "ind_cder_fin_ult1": "Derivada account",
    "ind_cno_fin_ult1": "Payroll account", "ind_ctju_fin_ult1": "Junior account",
    "ind_ctma_fin_ult1": "Más Particular account", "ind_ctop_fin_ult1": "Particular account",
    "ind_ctpp_fin_ult1": "Particular Plus account", "ind_deco_fin_ult1": "Short-term deposits",
    "ind_deme_fin_ult1": "Medium-term deposits", "ind_dela_fin_ult1": "Long-term deposits",
    "ind_ecue_fin_ult1": "E-account", "ind_fond_fin_ult1": "Funds", "ind_hip_fin_ult1": "Mortgage",
    "ind_plan_fin_ult1": "Pension plans", "ind_pres_fin_ult1": "Loans", "ind_reca_fin_ult1": "Taxes",
    "ind_tjcr_fin_ult1": "Credit card", "ind_valo_fin_ult1": "Securities",
    "ind_viv_fin_ult1": "Home account", "ind_nomina_ult1": "Payroll",
    "ind_nom_pens_ult1": "Pension payments", "ind_recibo_ult1": "Direct debit",
}
TABLES = ("customers", "recommendations", "history", "cluster_profiles", "cluster_transitions")


def require_empty(connection, query, message, parameters=None):
    if connection.execute(query, parameters).fetchone() is not None:
        raise ValueError(message)


def check_keys(connection, table, target=None, version=None):
    conditions = ["customer_id IS NULL", "as_of_month IS DISTINCT FROM ?"]
    values = [AS_OF]
    if target is not None:
        conditions.append("target_month IS DISTINCT FROM ?")
        values.append(target)
    if version is not None:
        conditions.append("model_version IS DISTINCT FROM ?")
        values.append(version)
    # Table names are internal constants provided by the bundle builder.
    predicate = " OR ".join(conditions)
    require_empty(connection, f"SELECT 1 FROM {table} WHERE {predicate} LIMIT 1",
                  f"{table} has invalid keys, months or model version.", values)
    require_empty(connection, f"SELECT 1 FROM {table} GROUP BY customer_id HAVING count(*) > 1 LIMIT 1",
                  f"{table} contains duplicate customer keys.")


def read_manifest(path):
    return json.loads(path.read_text(encoding="utf-8"))


def create_tables(connection, sources, versions, staging):
    connection.read_parquet(str(sources["snapshot"])).create_view("source_snapshot")
    connection.read_parquet(str(sources["risk"])).create_view("source_risk")
    connection.read_parquet(str(sources["segments"])).create_view("source_segments")
    connection.read_parquet(str(sources["rankings"])).create_view("source_rankings")
    connection.read_parquet([str(path) for path in sources["history"]]).create_view("source_history")
    ownership = ", ".join(PRODUCTS)
    connection.execute(f"""
        CREATE TEMP VIEW snapshot AS
        SELECT cast(ncodpers AS VARCHAR) AS customer_id, snapshot_month AS as_of_month,
               ind_actividad_cliente AS activity, age, antiguedad AS tenure_months,
               list_value({ownership}) AS ownership
        FROM source_snapshot
    """)
    connection.execute("""
        CREATE TEMP VIEW risk AS
        SELECT cast(customer_id AS VARCHAR) AS customer_id, as_of_month, target_month, risk_score,
               row_number() OVER (ORDER BY risk_score DESC, cast(customer_id AS UBIGINT)) AS risk_rank,
               ceil(count(*) OVER () / 10.0) AS priority_size
        FROM source_risk
    """)
    connection.execute("""
        CREATE TEMP VIEW segments AS
        SELECT cast(customer_id AS VARCHAR) AS customer_id, as_of_month, cluster_id,
               distance_to_centroid, assignment_confidence, outside_train_distance, model_version
        FROM source_segments
    """)
    connection.execute("""
        CREATE TEMP VIEW rankings AS
        SELECT cast(customer_id AS VARCHAR) AS customer_id, as_of_month, target_month,
               reason_code, top_products, top_scores, model_version
        FROM source_rankings
    """)
    check_keys(connection, "snapshot")
    check_keys(connection, "risk", RISK_TARGET)
    check_keys(connection, "segments", version=versions["segmentation"])
    check_keys(connection, "rankings", PRODUCT_TARGET, versions["recommendation"])
    require_empty(connection, """
        SELECT 1 FROM risk WHERE risk_score IS NULL OR NOT isfinite(risk_score) OR risk_score NOT BETWEEN 0 AND 1
    """, "Invalid risk score.")
    for source in ("risk", "segments", "rankings"):
        require_empty(connection, f"""
            SELECT 1 FROM {source} f ANTI JOIN snapshot s USING (customer_id, as_of_month) LIMIT 1
        """, f"{source} contains customers outside the snapshot.")
    require_empty(connection, """
        SELECT 1 FROM snapshot s
        LEFT JOIN risk r USING (customer_id, as_of_month)
        LEFT JOIN segments g USING (customer_id, as_of_month)
        LEFT JOIN rankings p USING (customer_id, as_of_month)
        WHERE g.cluster_id IS NULL OR p.customer_id IS NULL
           OR (coalesce(s.activity = 1, false) IS DISTINCT FROM (r.customer_id IS NOT NULL))
        LIMIT 1
    """, "The models do not cover the snapshot or its active cohort.")
    require_empty(connection, """
        SELECT 1 FROM rankings JOIN snapshot USING (customer_id, as_of_month)
        WHERE top_products IS NULL OR top_scores IS NULL
           OR len(top_products) <> len(top_scores)
           OR len(top_products) <> least(7, len(list_filter(ownership, x -> x = 0)))
           OR len(list_distinct(top_products)) <> len(top_products)
           OR reason_code IS DISTINCT FROM
                CASE WHEN len(top_products) > 0 THEN 'RANKED' ELSE 'NO_ELIGIBLE_PRODUCTS' END
        LIMIT 1
    """, "The recommendation output has invalid product lists.")

    connection.execute("CREATE TEMP TABLE catalog(product_id VARCHAR, product_name VARCHAR, ordinal INTEGER)")
    connection.executemany("INSERT INTO catalog VALUES (?, ?, ?)", [
        (product, name, index) for index, (product, name) in enumerate(PRODUCTS.items(), start=1)
    ])
    connection.execute("""
        CREATE TEMP VIEW suggestions AS
        SELECT r.customer_id, r.as_of_month, r.target_month, t.rank, t.product_id,
               p.product_name, r.top_scores[t.rank] AS ranking_score, r.model_version,
               s.ownership[p.ordinal] AS owned_now
        FROM rankings r
        JOIN snapshot s USING (customer_id, as_of_month)
        CROSS JOIN UNNEST(r.top_products) WITH ORDINALITY AS t(product_id, rank)
        LEFT JOIN catalog p ON p.product_id = t.product_id
    """)
    require_empty(connection, """
        SELECT 1 FROM suggestions
        WHERE owned_now IS DISTINCT FROM 0 OR ranking_score IS NULL OR NOT isfinite(ranking_score)
           OR ranking_score NOT BETWEEN 0 AND 1
        LIMIT 1
    """, "A recommendation is ineligible or has an invalid ranking score.")
    connection.sql("""
        SELECT customer_id, as_of_month, target_month, rank, product_id, product_name, ranking_score, model_version
        FROM suggestions ORDER BY customer_id, rank
    """).write_parquet(str(staging / "recommendations.parquet"), compression="zstd")
    connection.sql("""
        SELECT s.customer_id, s.as_of_month,
               CASE s.activity WHEN 1 THEN 'active' WHEN 0 THEN 'inactive' ELSE 'unknown' END AS activity,
               r.risk_score, r.risk_rank, coalesce(r.risk_rank <= r.priority_size, false) AS priority,
               r.target_month AS risk_target_month,
               CASE WHEN r.customer_id IS NOT NULL THEN ? END AS risk_model_version,
               s.age, s.tenure_months, len(list_filter(s.ownership, x -> x = 1)) AS owned_product_count,
               len(list_filter(s.ownership, x -> x IS NULL)) AS unknown_product_count,
               g.cluster_id, g.distance_to_centroid,
               g.assignment_confidence, g.outside_train_distance, g.model_version AS cluster_model_version,
               p.reason_code AS recommendation_status, p.target_month AS recommendation_target_month,
               p.model_version AS recommendation_model_version,
               len(p.top_products) AS recommendation_count, p.top_products[1] AS top_product_id,
               c.product_name AS top_product_name
        FROM snapshot s
        LEFT JOIN risk r USING (customer_id, as_of_month)
        JOIN segments g USING (customer_id, as_of_month)
        JOIN rankings p USING (customer_id, as_of_month)
        LEFT JOIN catalog c ON c.product_id = p.top_products[1]
        ORDER BY s.customer_id
    """, params=[versions["churn"]]).write_parquet(str(staging / "customers.parquet"), compression="zstd")
    connection.sql("""
        SELECT s.customer_id, cast(h.as_of_month AS VARCHAR) AS as_of_month,
               CASE h.ind_actividad_cliente WHEN 1 THEN 'active' WHEN 0 THEN 'inactive' ELSE 'unknown' END AS activity,
               h.products_added_1m, h.products_dropped_1m, h.product_pairs_observed_1m
        FROM source_history h
        JOIN snapshot s ON cast(h.customer_id AS VARCHAR) = s.customer_id
        WHERE h.as_of_month BETWEEN ? AND ?
        ORDER BY s.customer_id, h.as_of_month
    """, params=[HISTORY_MONTHS[0], AS_OF]).write_parquet(str(staging / "history.parquet"), compression="zstd")
    connection.read_csv(str(sources["profiles"])).create_view("source_profiles")
    connection.read_csv(str(sources["transitions"])).create_view("source_transitions")
    connection.sql("""
        SELECT cluster_id, segment_size, feature, c.product_name AS feature_label,
               observed, missing_rate, mean, p25, median, p75, all_customer_mean, difference_from_all_customers
        FROM source_profiles LEFT JOIN catalog c ON c.product_id = feature ORDER BY cluster_id, feature
    """).write_parquet(str(staging / "cluster_profiles.parquet"), compression="zstd")
    connection.sql("""
        SELECT as_of_month, next_month, cluster_from, cluster_to, matched_customers, row_total, transition_rate
        FROM source_transitions WHERE next_month <= ? AND model_version = ?
        ORDER BY as_of_month, cluster_from, cluster_to
    """, params=[AS_OF, versions["segmentation"]]).write_parquet(
        str(staging / "cluster_transitions.parquet"), compression="zstd",
    )
    return {name: connection.read_parquet(str(staging / f"{name}.parquet")).aggregate("count(*)").fetchone()[0]
            for name in TABLES}


def build(preprocessed, training, baseline, ranking, clusters, output):
    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose a new bundle output directory.")
    rank_manifest = read_manifest(ranking / "manifest.json")
    segment_manifest = read_manifest(clusters / "manifest.json")
    churn = read_manifest(baseline / "manifest.json")["tasks"]["churn"]
    if (
        rank_manifest["run"] != "demo-feb" or rank_manifest["model"] != "R4"
        or rank_manifest["as_of_month"] != AS_OF or rank_manifest["target_month"] != PRODUCT_TARGET
        or max(rank_manifest["selection_label_cutoff"], rank_manifest["training_label_cutoff"]) > AS_OF
        or set(rank_manifest["products"]) != set(PRODUCTS)
        or segment_manifest["weight_scheme"] != "behavior" or segment_manifest["selection_cutoff"] > AS_OF
        or segment_manifest["test_month"] != AS_OF
        or "lightgbm_churn" not in churn["models"]
        or any(part["target_month"] > AS_OF for split in ("train", "valid") for part in churn["partitions"][split])
    ):
        raise ValueError("Expected February R4, LightGBM inactivity and C0 behavior artifacts with safe cutoffs.")
    model_path = baseline / "models" / "churn" / "lightgbm.txt"
    versions = {
        "churn": "lightgbm-churn-" + hashlib.sha256(model_path.read_bytes()).hexdigest()[:16],
        "recommendation": rank_manifest["model_version"], "segmentation": segment_manifest["version"],
    }
    sources = {
        "snapshot": preprocessed / "clean" / f"{AS_OF}.parquet",
        "risk": baseline / "scores" / "churn" / "lightgbm_churn" / "test" / f"{AS_OF}.parquet",
        "segments": clusters / "assignments" / f"{AS_OF}.parquet",
        "rankings": ranking / f"{AS_OF}.parquet",
        "history": [training / "history" / f"{month}.parquet" for month in HISTORY_MONTHS],
        "profiles": clusters / "fit_profiles.csv",
        "transitions": clusters / "observed_cluster_transitions.csv",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".demo-bundle-", dir=output.parent) as temporary:
        staging = Path(temporary) / "bundle"
        staging.mkdir()
        with duckdb.connect() as connection:
            counts = create_tables(connection, sources, versions, staging)
        manifest = {
            "schema_version": 1, "as_of_month": AS_OF, "history_months": list(HISTORY_MONTHS),
            "risk_target_month": RISK_TARGET, "recommendation_target_month": PRODUCT_TARGET,
            "risk_priority_fraction": 0.1, "models": versions, "row_counts": counts,
            "recommendation": {"alpha": rank_manifest["alpha"], "split": rank_manifest["months"],
                               "nn_best_epoch": rank_manifest["nn_best_epoch"],
                               "nn_model_version": rank_manifest["nn_model_version"],
                               "selection_label_cutoff": rank_manifest["selection_label_cutoff"],
                               "validation_map_at_7": rank_manifest["validation_map_at_7"]},
            "segmentation": {"weight_scheme": "behavior", "fit_month": segment_manifest["fit_month"],
                             "k": segment_manifest["k"]},
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
    print(f"February demo package saved to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocessed-dir", type=Path, default=DATA / "preprocessed")
    parser.add_argument("--training-dir", type=Path, default=DATA / "training")
    parser.add_argument("--baseline-dir", type=Path, default=DATA / "baselines" / "module")
    parser.add_argument("--ranking-dir", type=Path, default=R4_RANKINGS)
    parser.add_argument("--clusters-dir", type=Path, default=DATA / "experiments" / "segmentation" / "behavior")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_BUNDLE)
    args = parser.parse_args()
    build(args.preprocessed_dir, args.training_dir, args.baseline_dir, args.ranking_dir,
          args.clusters_dir, args.output_dir.resolve())


if __name__ == "__main__":
    main()
