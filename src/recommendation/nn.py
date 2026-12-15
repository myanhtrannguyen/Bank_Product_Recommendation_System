"""Shared 24-output MLP and masked BCE for presence and addition objectives."""

from math import ceil, sqrt

import torch
from torch import nn


class ProductMLP(nn.Module):
    def __init__(self, numeric_size, cardinalities, product_count, hidden_width=512, dropout=0.2,
                 *, hidden_layers=None):
        super().__init__()
        widths = [min(32, max(4, ceil(sqrt(cardinality)))) for cardinality in cardinalities]
        self.embeddings = nn.ModuleList(nn.Embedding(size, width) for size, width in zip(cardinalities, widths))
        dimensions = [numeric_size + sum(widths), *(hidden_layers or (hidden_width, hidden_width))]
        layers = []
        for inputs, outputs in zip(dimensions[:-1], dimensions[1:]):
            layers.extend([nn.Linear(inputs, outputs), nn.ReLU(), nn.Dropout(dropout)])
        self.layers = nn.Sequential(*layers, nn.Linear(dimensions[-1], product_count))

    def forward(self, numeric, categorical):
        inputs = [numeric]
        inputs.extend(embedding(categorical[:, idx]) for idx, embedding in enumerate(self.embeddings))
        return self.layers(torch.cat(inputs, dim=1))


def masked_bce(logits, targets, mask):
    if not logits.shape == targets.shape == mask.shape:
        raise ValueError("Logits, targets, and masks must have matching shapes.")
    safe = torch.where(mask, targets, torch.zeros_like(targets))
    losses = nn.functional.binary_cross_entropy_with_logits(logits, safe, reduction="none")
    return torch.where(mask, losses, 0).sum() / mask.sum().clamp_min(1)
