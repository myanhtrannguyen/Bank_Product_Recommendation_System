"""Exercise the demo package and public API with a small synthetic snapshot."""

import csv
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq
from fastapi.testclient import TestClient

from src.demo.api import create_app
from src.demo.data import AS_OF, HISTORY_MONTHS, PRODUCTS, PRODUCT_TARGET, RISK_TARGET, build


def parquet(path, **columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path)


def manifest(directory, values):
    (directory / "manifest.json").write_text(json.dumps(values), encoding="utf-8")


def make_sources(root):
    preprocessed, training, baseline, ranking, clusters = [
        root / name for name in ("preprocessed", "training", "baseline", "rankings", "clusters")
    ]
    keys = {"customer_id": [2, 10, 15], "as_of_month": [AS_OF] * 3}
    products = list(PRODUCTS)
    parquet(
        preprocessed / "clean" / f"{AS_OF}.parquet",
        ncodpers=keys["customer_id"], snapshot_month=keys["as_of_month"],
        ind_actividad_cliente=[1, 1, 0], age=[30., 50., None], antiguedad=[12., 3., None],
        **{product: [int(index != 0), 1, int(index != 1)] for index, product in enumerate(products)},
    )
    parquet(
        baseline / "scores" / "churn" / "lightgbm_churn" / "test" / f"{AS_OF}.parquet",
        customer_id=[2, 10], as_of_month=[AS_OF] * 2, target_month=[RISK_TARGET] * 2,
        risk_score=[0.3, 0.3], churn_t_plus_3=[1, None], evaluated=[True, False],
    )
    model_dir = baseline / "models" / "churn"
    model_dir.mkdir(parents=True)
    (model_dir / "lightgbm.txt").write_text("synthetic model", encoding="utf-8")
    manifest(baseline, {"tasks": {"churn": {"models": ["lightgbm_churn"], "partitions": {
        "train": [{"target_month": "2015-11"}], "valid": [{"target_month": AS_OF}],
    }}}})
    parquet(
        ranking / f"{AS_OF}.parquet", **keys, target_month=[PRODUCT_TARGET] * 3,
        model_version=["r4-test"] * 3, top_products=[[products[0]], [], [products[1]]],
        top_scores=[[0.3], [], [0.2]], reason_code=["RANKED", "NO_ELIGIBLE_PRODUCTS", "RANKED"],
    )
    manifest(ranking, {
        "run": "demo-feb", "model": "R4", "as_of_month": AS_OF, "target_month": PRODUCT_TARGET,
        "model_version": "r4-test", "selection_label_cutoff": "2016-01", "training_label_cutoff": "2015-11",
        "products": products, "alpha": 0.6, "nn_best_epoch": 3, "nn_model_version": "nn-test",
        "months": {"test": [AS_OF]}, "validation_map_at_7": 0.02,
    })
    for month in HISTORY_MONTHS:
        parquet(
            training / "history" / f"{month}.parquet", customer_id=[2], as_of_month=[month],
            ind_actividad_cliente=[1], products_added_1m=[1], products_dropped_1m=[0],
            product_pairs_observed_1m=[24],
        )
    parquet(
        clusters / "assignments" / f"{AS_OF}.parquet", **keys, cluster_id=[0, 1, 1],
        distance_to_centroid=[0.5, 0.8, 1.1], assignment_confidence=[0.8, 0.5, 0.3],
        outside_train_distance=[False, False, True], model_version=["c0-test"] * 3,
    )
    manifest(clusters, {
        "weight_scheme": "behavior", "version": "c0-test", "fit_month": "2015-10",
        "selection_cutoff": "2015-12", "test_month": AS_OF, "k": 2,
    })
    (clusters / "fit_profiles.csv").write_text(
        "cluster_id,segment_size,feature,observed,missing_rate,mean,p25,median,p75,"
        "all_customer_mean,difference_from_all_customers\n0,10,age,8,0.2,30,25,30,35,35,-5\n",
        encoding="utf-8",
    )
    (clusters / "observed_cluster_transitions.csv").write_text(
        "as_of_month,next_month,model_version,cluster_from,cluster_to,matched_customers,row_total,transition_rate\n"
        "2016-01,2016-02,c0-test,0,1,1,2,0.5\n2016-02,2016-03,c0-test,0,1,1,2,0.5\n",
        encoding="utf-8",
    )
    return preprocessed, training, baseline, ranking, clusters


class DemoTest(unittest.TestCase):
    def test_demo_preparation_works_without_a_march_snapshot(self):
        import pandas as pd

        from src.recommendation.contract import PreparedData
        from src.recommendation.prepare import DEFAULT_CONFIG, prepare

        with TemporaryDirectory() as sandbox:
            source = Path(sandbox) / "preprocessed"
            clean = source / "clean"
            clean.mkdir(parents=True)
            products = list(PRODUCTS)
            manifest(source, {"product_columns": products})
            for month in pd.period_range("2015-01", AS_OF, freq="M"):
                frame = pd.DataFrame({
                    "ncodpers": pd.Series([2, 10], dtype="uint32"),
                    "snapshot_month": str(month), "fecha_dato": month.start_time,
                    "fecha_alta": pd.Timestamp("2014-12-01"), "age": [30., 50.],
                    "antiguedad": [12., 3.], "renta": [5000., 10000.], "cod_prov": ["1", "2"],
                    "ind_actividad_cliente": [1, 0], "age_invalid": False, "tenure_invalid": False,
                    "income_invalid": False, "income_missing": False,
                    **{product: [int(month.month % 2 == 0), 1] for product in products},
                })
                frame.to_parquet(clean / f"{month}.parquet")
            output = Path(sandbox) / "prepared"
            prepare(source, output, DEFAULT_CONFIG, "demo-feb", include_test_outcomes=False)
            self.assertTrue((output / "outcomes" / "2015-12.parquet").is_file())
            self.assertFalse((output / "outcomes" / f"{AS_OF}.parquet").exists())
            data = PreparedData(output)
            batches = list(data.batches(AS_OF, 2, outcomes=False))
            self.assertEqual(batches[0].keys["target_month"].tolist(), [PRODUCT_TARGET, PRODUCT_TARGET])
            self.assertIsNone(batches[0].owned_next)

    def test_filter_profile_segment_import_and_export(self):
        with TemporaryDirectory() as sandbox:
            root = Path(sandbox)
            output = root / "bundle"
            build(*make_sources(root), output)
            self.assertNotIn("churn_t_plus_3", pq.read_schema(output / "customers.parquet").names)
            self.assertNotIn("evaluated", pq.read_schema(output / "customers.parquet").names)
            with TestClient(create_app(output)) as api:
                metadata = api.get("/api/v1/manifest").json()
                self.assertEqual(metadata["recommendation_target_month"], PRODUCT_TARGET)
                self.assertEqual(metadata["risk_target_month"], RISK_TARGET)

                filtered = api.get("/api/v1/customers", params={"activity": "active", "priority": True}).json()
                self.assertEqual(filtered["total"], 1)
                self.assertEqual(filtered["items"][0]["customer_id"], "2")
                profile = api.get("/api/v1/customers/2").json()
                self.assertEqual(profile["customer"]["risk_rank"], 1)
                self.assertEqual(profile["customer"]["cluster_id"], 0)
                self.assertEqual(profile["recommendations"][0]["product_id"], next(iter(PRODUCTS)))
                self.assertEqual([row["as_of_month"] for row in profile["history"]], list(HISTORY_MONTHS))
                self.assertIsNone(api.get("/api/v1/customers/15").json()["customer"]["risk_score"])
                self.assertEqual(api.get("/api/v1/customers/10").json()["recommendations"], [])
                self.assertEqual(api.get("/api/v1/customers/999").status_code, 404)

                clusters = api.get("/api/v1/segments").json()["items"]
                self.assertEqual([cluster["customers"] for cluster in clusters], [1, 2])
                segment = api.get("/api/v1/segments/0").json()
                self.assertEqual(segment["profile"][0]["feature"], "age")
                self.assertEqual([row["next_month"] for row in segment["transitions"]], [AS_OF])

                upload = "customer_id\n0002\n999\n2\n15\ninvalid\n".encode("utf-8-sig")
                preview = api.post("/api/v1/import/preview", files={"file": ("ids.csv", upload, "text/csv")}).json()
                self.assertEqual(preview["matched_customer_ids"], ["2", "15"])
                self.assertEqual(preview["not_found_customer_ids"], ["999"])
                self.assertEqual(preview["duplicates"], [{"line": 4, "customer_id": "2"}])
                self.assertEqual(preview["invalid_lines"], [6])
                imported = api.post("/api/v1/customers/query", json={"customer_ids": preview["matched_customer_ids"]})
                self.assertEqual(imported.json()["total"], 2)
                empty = api.post("/api/v1/customers/query", json={"customer_ids": []})
                self.assertEqual(empty.json()["total"], 0)

                selected = api.post("/api/v1/export", json={"scope": "selection", "customer_ids": ["2"]})
                self.assertEqual(selected.status_code, 200)
                with ZipFile(BytesIO(selected.content)) as archive:
                    for name in ("customer_summary.csv", "recommendations.csv"):
                        rows = list(csv.DictReader(StringIO(archive.read(name).decode())))
                        self.assertEqual([row["customer_id"] for row in rows], ["2"])
                scoped = api.post("/api/v1/export", json={
                    "scope": "filtered", "kind": "customers", "filters": {"cluster_id": 1},
                })
                self.assertEqual(scoped.status_code, 200)
                self.assertEqual(
                    {row["customer_id"] for row in csv.DictReader(StringIO(scoped.text))}, {"10", "15"},
                )


if __name__ == "__main__":
    unittest.main()
