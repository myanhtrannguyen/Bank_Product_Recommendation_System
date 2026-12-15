"""Small checks for the fixed-cohort benchmark and architecture matrix."""

import unittest

import numpy as np
import pandas as pd
import torch

from src.recommendation.benchmark import RANK_COLUMNS, alpha_choice, archived_ranks
from src.recommendation.contract import RecommendationBatch
from src.recommendation.nn import ProductMLP


class BenchmarkTests(unittest.TestCase):
    def test_baseline_archive_requires_the_same_labels_and_candidates(self):
        keys = pd.DataFrame({
            "customer_id": [7], "as_of_month": ["2016-04"], "target_month": ["2016-05"],
        })
        batch = RecommendationBatch(
            keys, np.empty((1, 0)), np.empty((1, 0)),
            np.array([[0, 1, -1]], dtype=np.int8), np.array([[1, 1, 0]], dtype=np.int8),
        )
        frame = keys.assign(evaluated=False, candidate_count=1, actual_additions_if_complete=np.nan)
        frame[RANK_COLUMNS[0]] = "available"
        for column in RANK_COLUMNS[1:]:
            frame[column] = None
        products = ("available", "owned", "unknown")
        self.assertEqual(archived_ranks(frame, batch, products)[0].tolist(), [0, -1, -1, -1, -1, -1, -1])
        with self.assertRaises(ValueError):
            archived_ranks(frame.assign(evaluated=True), batch, products)
        with self.assertRaises(ValueError):
            archived_ranks(frame.assign(rank_1_product="unknown"), batch, products)

    def test_alpha_selection_maximizes_map_and_uses_the_gbm_anchor_on_ties(self):
        class Totals:
            def __init__(self, score):
                self.score = score

            def summary(self):
                return {"map_at_7": self.score}

        self.assertEqual(alpha_choice({0.1: Totals(0.02), 0.3: Totals(0.03), 0.9: Totals(0.03)}), 0.9)

    def test_tapered_mlp_keeps_the_same_output_contract(self):
        model = ProductMLP(4, [3], 24, hidden_layers=[256, 128])
        self.assertEqual(model.layers[0].out_features, 256)
        self.assertEqual(model.layers[3].out_features, 128)
        self.assertEqual(model(torch.zeros(2, 4), torch.zeros(2, 1, dtype=torch.long)).shape, (2, 24))
