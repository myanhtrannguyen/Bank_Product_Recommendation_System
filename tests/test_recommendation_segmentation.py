"""Synthetic checks for the next-stage data and model contracts."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from src.baselines.data import write_json
from src.baselines.metrics import RankingTotals, top_candidates
from src.feature_engineering.history import AS_OF_MONTH, CUSTOMER_ID, CustomerHistory
from src.pre_processing.cleaning import ACTIVITY, CUSTOMER, MONTH, SNAPSHOT_DATE, write_parquet
from src.recommendation.contract import (
    MaskedRankingTotals, PreparedData, RecommendationBatch, checked_scores, rankings_frame, score_rows,
    update_ranking,
)
from src.recommendation.nn import ProductMLP, masked_bce
from src.recommendation.prepare import months_for_run
from src.segmentation.relations import fixed_affinity, transition_rows


def batch(now, after=None):
    now = np.asarray(now, dtype=np.int8)
    keys = pd.DataFrame({
        CUSTOMER_ID: np.arange(len(now)), AS_OF_MONTH: "2016-01", "target_month": "2016-02",
    })
    return RecommendationBatch(
        keys, np.zeros((len(now), 0)), np.zeros((len(now), 0), dtype=np.int64),
        now, np.asarray(after, dtype=np.int8) if after is not None else None,
    )


def snapshot(month, status):
    dates = pd.to_datetime([f"{month}-28"])
    return pd.DataFrame({
        CUSTOMER: np.array([7], dtype=np.uint32), MONTH: [month], SNAPSHOT_DATE: dates,
        "fecha_alta": dates, ACTIVITY: pd.array([1], dtype="Int8"), "product": pd.array([status], dtype="Int8"),
    })


class RecommendationTests(unittest.TestCase):
    def test_prepared_batches_accept_unique_series_ids_and_reject_duplicates(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / "manifest.json", {
                "feature_schema": {"numeric": [], "categorical": [], "categorical_vocabularies": {}},
            })
            write_json(root / "product_order.json", [f"product_{index}" for index in range(24)])
            prepared = PreparedData(root)
            keys = pd.DataFrame({
                CUSTOMER_ID: [7, 8], AS_OF_MONTH: "2016-01", "target_month": "2016-02",
            })
            current = keys.assign(**{column: 0 for column in prepared.current_columns})
            future = keys.assign(**{column: 0 for column in prepared.next_columns})
            inputs = root / "inputs" / "2016-01.parquet"
            write_parquet(current, inputs)
            write_parquet(future, root / "outcomes" / "2016-01.parquet")

            batches = list(prepared.batches("2016-01", 1, outcomes=True, features=False))
            self.assertEqual([item.keys[CUSTOMER_ID].iat[0] for item in batches], [7, 8])

            write_parquet(current.assign(**{CUSTOMER_ID: [7, 7]}), inputs)
            for size in (1, 2):
                with self.subTest(batch_size=size), self.assertRaisesRegex(ValueError, "unordered"):
                    list(prepared.batches("2016-01", size, outcomes=False, features=False))

    def test_presence_and_addition_masks(self):
        values = batch([[0, 1, -1, 0]], [[1, 0, 1, -1]])
        presence, presence_mask = values.targets("presence")
        addition, addition_mask = values.targets("addition")
        self.assertEqual(presence_mask.tolist(), [[True, True, True, False]])
        self.assertEqual(addition_mask.tolist(), [[True, False, False, False]])
        self.assertEqual(presence.tolist(), [[1, 0, 1, 0]])
        self.assertEqual(addition.tolist(), [[1, 0, 0, 0]])

    def test_masked_loss_ignores_nan_and_gradients(self):
        logits = torch.zeros((1, 3), requires_grad=True)
        targets = torch.tensor([[1.0, float("nan"), 0.0]])
        mask = torch.tensor([[True, False, True]])
        loss = masked_bce(logits, targets, mask)
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(logits.grad[0, 1].item(), 0)

    def test_mlp_can_fit_a_fixed_small_batch(self):
        torch.manual_seed(42)
        model = ProductMLP(2, [3], 2, hidden_width=16, dropout=0)
        numeric = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
        categorical = torch.tensor([[0], [2]])
        labels = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        mask = torch.ones_like(labels, dtype=torch.bool)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.03)
        initial = masked_bce(model(numeric, categorical), labels, mask).item()
        for _ in range(25):
            optimizer.zero_grad()
            loss = masked_bce(model(numeric, categorical), labels, mask)
            loss.backward()
            optimizer.step()
        self.assertLess(masked_bce(model(numeric, categorical), labels, mask).item(), initial)
        with torch.inference_mode():
            pooled = model(numeric, categorical)
            self.assertTrue(torch.allclose(pooled, torch.cat([
                model(numeric[i:i+1], categorical[i:i+1]) for i in range(2)
            ]), atol=1e-6))

    def test_zero_additions_remain_in_map_denominator(self):
        values = batch([[0, 0, 0, 1, -1], [0, 0, 0, 0, 0]])
        scores = np.array([[0.9, 0.8, 0.7, 1.0, 1.0], [0.9, 0.8, 0.7, 0.6, 0.5]])
        ranks = top_candidates(scores, values.candidates)
        self.assertEqual(ranks[0].tolist(), [0, 1, 2, -1, -1])
        totals = RankingTotals(("A", "B", "C", "D", "E"))
        totals.update(ranks, np.array([[1, 0, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=bool), np.ones(2, dtype=bool))
        self.assertAlmostEqual(totals.summary()["map_at_7"], (1 + 2 / 3) / 4)
        self.assertEqual(totals.summary()["recall_at_3"], 1)

    def test_missing_duplicate_and_reordered_prediction_keys_fail(self):
        values = batch([[0, 1], [0, 0]])
        rows = score_rows(values, ("A", "B"), np.array([[0.2, 0.1], [0.4, 0.3]]), "test")
        checked_scores(rows, values, ("A", "B"))
        for broken in (rows.iloc[:-1], rows.iloc[[0, 0, 2, 3]], rows.iloc[[1, 0, 2, 3]]):
            with self.assertRaises(ValueError):
                checked_scores(broken, values, ("A", "B"))

    def test_no_candidates_returns_an_empty_ranking_with_reason(self):
        values = batch([[1, -1]])
        scores = np.array([[1.0, 2.0]])
        ranks = top_candidates(scores, values.candidates)
        ranked = rankings_frame(values, scores, ranks, ("A", "B"))
        self.assertEqual(ranked["top_products"].iloc[0], [])
        self.assertEqual(ranked["reason_code"].iloc[0], "NO_ELIGIBLE_PRODUCTS")

    def test_product_support_can_include_customers_outside_complete_cohort(self):
        values = batch([[0, 0], [0, 0]], [[1, -1], [0, 0]])
        totals = MaskedRankingTotals(("A", "B"))
        update_ranking(totals, values, np.array([[0.8, 0.3], [0.4, 0.1]]))
        self.assertEqual(totals.evaluated, 1)
        self.assertEqual(totals.summary()["map_at_7"], 0)
        self.assertEqual(totals.product_rows()[0]["actual_additions"], 1)
        self.assertEqual(totals.product_rows()[0]["recall_at_3"], 1)

    def test_cutoff_rejects_validation_targets_after_first_test_input(self):
        config = {"windows": {"demo-feb": {
            "train": ["2015-01", "2015-10"], "valid": ["2015-11", "2015-12"],
            "test": ["2016-02", "2016-02"], "cutoff": "2016-02",
        }}}
        self.assertEqual(str(months_for_run(config, "demo-feb")["valid"][-1]), "2015-12")
        config["windows"]["demo-feb"]["valid"][-1] = "2016-02"
        with self.assertRaises(ValueError):
            months_for_run(config, "demo-feb")


class HistoryAndGraphTests(unittest.TestCase):
    def test_calendar_gap_preserved_and_future_values_cannot_change_prior_history(self):
        outputs = []
        for status in (0, 1):
            history = CustomerHistory(pd.Period("2015-01", freq="M"), ("product",), extended=True)
            history.update(snapshot("2015-01", 0), pd.Period("2015-01", freq="M"))
            july = history.update(snapshot("2015-07", 1), pd.Period("2015-07", freq="M"))
            history.update(snapshot("2015-08", status), pd.Period("2015-08", freq="M"))
            self.assertEqual(july["lag6__product"].iloc[0], 0)
            self.assertTrue(pd.isna(july["lag1__product"].iloc[0]))
            self.assertEqual(july["product_addition_events_6m"].iloc[0], 0)
            self.assertEqual(july["ownership_streak__product"].iloc[0], 1)
            outputs.append(july)
        pd.testing.assert_frame_equal(*outputs)

    def test_fixed_graph_and_frozen_adjacent_transitions(self):
        affinity, sharing, _ = fixed_affinity(np.array([[0.0], [1.0], [2.0]]))
        np.testing.assert_allclose(affinity, affinity.T)
        np.testing.assert_array_equal(np.diag(affinity), np.zeros(3))
        np.testing.assert_allclose(sharing.sum(axis=1), 1)

        start = pd.Period("2015-10", freq="M")
        previous = pd.DataFrame({
            CUSTOMER_ID: [1, 2, 3], AS_OF_MONTH: str(start), "cluster_id": [0, 0, 1],
            "model_version": "frozen",
        })
        current = pd.DataFrame({
            CUSTOMER_ID: [1, 2, 4], AS_OF_MONTH: str(start + 1), "cluster_id": [0, 1, 0],
            "model_version": "frozen",
        })
        rows = transition_rows(previous, current, start, start + 1, 2)
        self.assertEqual([row["matched_customers"] for row in rows], [1, 1, 0, 0])
        with self.assertRaises(ValueError):
            transition_rows(previous, current, start, start + 2, 2)
        with self.assertRaises(ValueError):
            transition_rows(previous, current.assign(model_version="refit"), start, start + 1, 2)


if __name__ == "__main__":
    unittest.main()
