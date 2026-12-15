"""Checks for representative assignments, graph learning and chronological rate fitting."""

import unittest

import numpy as np
import pandas as pd
import torch

from src.recommendation.cluster_assisted import Blend, add_rate_counts, candidates, choose, rate_months
from src.recommendation.contract import RecommendationBatch
from src.segmentation.graph_models import aggregate_affinity, feature_loss, representative_graph, train_graph


class RoadmapTests(unittest.TestCase):
    def test_missing_targets_are_ignored_by_reconstruction(self):
        logits = torch.zeros((1, 2), requires_grad=True)
        loss = feature_loss(
            logits, torch.tensor([[1.0, float("nan")]]), torch.tensor([[1.0, 0.0]]),
            torch.tensor([True, False]), [[0], [1]], torch.ones(1),
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(logits.grad[0, 1].item(), 0)

    def test_fixed_and_attention_graphs_fit_on_the_same_supported_edges(self):
        centers = np.array([[-2.0, -2.0], [-2.0, -1.8], [0.0, 0.0], [2.0, 2.0], [2.0, 1.8]], dtype=np.float32)
        support, weights, _ = representative_graph(centers, 1)
        np.testing.assert_array_equal(support, support.T)
        config = {
            "heads": 2, "head_width": 3, "learning_rate": 0.001, "n_init": 1, "epochs": 3,
            "pretrain_epochs": 1, "target_interval": 1, "edge_weight": 0.1, "cluster_weight": 0.1,
        }
        observed = np.ones_like(centers)
        counts = np.array([10, 5, 4, 8, 10])
        for learns_attention in (False, True):
            with self.subTest(learns_attention=learns_attention):
                _, embedding, soft, attention, history = train_graph(
                    centers, centers, observed, counts, np.zeros(2, dtype=bool), [[0, 1]], support,
                    weights, config, 2, 42, torch.device("cpu"), attention=learns_attention,
                )
                self.assertTrue(np.isfinite(embedding).all())
                self.assertTrue(np.isfinite([row["loss"] for row in history]).all())
                np.testing.assert_allclose(soft.sum(axis=1), 1, atol=1e-6)
                np.testing.assert_array_equal(attention[weights == 0], 0)
                if not learns_attention:
                    np.testing.assert_allclose(attention, weights / weights.sum(axis=1, keepdims=True))
                macro, sharing = aggregate_affinity(attention, soft, counts)
                np.testing.assert_array_equal(np.diag(macro), 0)
                np.testing.assert_allclose(sharing.sum(axis=1), 1)

    def test_soft_counts_use_known_eligible_pairs_only(self):
        batch = RecommendationBatch(
            pd.DataFrame(), np.empty((2, 0)), np.empty((2, 0)),
            np.array([[0, 1, 0], [0, 0, -1]]), np.array([[1, 1, -1], [0, 1, 1]]),
        )
        eligible = np.zeros((2, 3))
        additions = np.zeros_like(eligible)
        add_rate_counts(eligible, additions, np.array([[0.25, 0.75], [1, 0]]), batch)
        np.testing.assert_allclose(eligible, [[1.25, 1, 0], [0.75, 0, 0]])
        np.testing.assert_allclose(additions, [[0.25, 1, 0], [0.75, 0, 0]])

    def test_rate_window_excludes_future_outcomes_and_late_segment_selection(self):
        months = {
            "train": ["2015-09", "2015-10", "2015-11", "2015-12"],
            "valid": ["2016-01", "2016-02", "2016-03"], "test": ["2016-04"],
        }
        manifest = {"fit_month": "2015-10", "selection_cutoff": "2015-12"}
        self.assertEqual(rate_months(months, [manifest]), ["2015-10", "2015-11", "2015-12"])
        with self.assertRaisesRegex(ValueError, "Cluster selection"):
            rate_months(months, [{**manifest, "selection_cutoff": "2016-02"}])
        with self.assertRaisesRegex(ValueError, "Validation outcomes"):
            rate_months({**months, "test": ["2016-03"]}, [manifest])

    def test_validation_grid_can_keep_the_original_ranker_or_use_graph(self):
        grid = candidates({"beta": [20], "rho": [0, 0.3], "lambda": [0, 0.15]})
        scores = {trial: {"map_at_7": 0.03} for trial in [*grid, None]}
        graph = Blend("J1", 20, 0.3, 0.15)
        scores[graph]["map_at_7"] = 0.031
        selected = choose(grid, scores)
        self.assertEqual(selected["J1"], graph)
        self.assertEqual(selected["J0"].weight, 0)


if __name__ == "__main__":
    unittest.main()
