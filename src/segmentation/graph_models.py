"""Reconstruction and clustering models for the representative customer graph."""

from math import sqrt

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch import nn
from torch.nn import functional as F

from .relations import row_normalize


class Autoencoder(nn.Module):
    def __init__(self, features, hidden, latent):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(features, hidden), nn.ReLU(), nn.Linear(hidden, latent))
        self.decoder = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, features))

    def forward(self, values):
        return self.decoder(self.encoder(values))


def feature_loss(logits, targets, observed, binary, blocks, mass):
    """Average observed reconstruction errors per feature block."""
    safe = torch.where(observed > 0, targets, 0)
    # Binary dimensions retain their original scale, including soft node targets.
    bce = F.binary_cross_entropy_with_logits(logits, safe.clamp(0, 1), reduction="none")
    errors = torch.where(binary, bce, (logits - safe).square())
    weights = observed * mass[:, None]
    return torch.stack([
        (errors[:, block] * weights[:, block]).sum() / weights[:, block].sum().clamp_min(1)
        for block in blocks
    ]).mean()


def representative_graph(centroids, neighbors):
    """Symmetric kNN support with a training-only Gaussian bandwidth."""
    size = len(centroids)
    if not 0 < neighbors < size:
        raise ValueError("The representative graph requires 0 < neighbors < occupied nodes.")
    distances = ((centroids[:, None] - centroids[None, :]) ** 2).sum(axis=-1, dtype=np.float64)
    np.fill_diagonal(distances, np.inf)
    nearest = np.argsort(distances, axis=1, kind="stable")[:, :neighbors]
    support = np.zeros((size, size), dtype=bool)
    support[np.arange(size)[:, None], nearest] = True
    support |= support.T
    nonzero = np.sqrt(distances[support & (distances > 0)])
    sigma = float(np.median(nonzero)) if nonzero.size else 1.0
    weight = np.zeros((size, size), dtype=np.float32)
    weight[support] = np.maximum(np.exp(-distances[support] / (2 * sigma**2)), 1e-12)
    np.fill_diagonal(weight, 1)
    return support, weight, sigma


class GraphLayer(nn.Module):
    def __init__(self, inputs, width, heads, learn_attention):
        super().__init__()
        self.heads, self.width = heads, width
        self.linear = nn.Linear(inputs, heads * width, bias=False)
        if learn_attention:
            self.source = nn.Parameter(torch.empty(heads, width))
            self.target = nn.Parameter(torch.empty(heads, width))
        else:
            self.register_parameter("source", None)
            self.register_parameter("target", None)

    def forward(self, features, weights):
        projected = self.linear(features).reshape(-1, self.heads, self.width).transpose(0, 1)
        if self.source is None:
            attention = (weights / weights.sum(dim=1, keepdim=True)).expand(self.heads, -1, -1)
        else:
            left = (projected * self.source[:, None]).sum(dim=-1)
            right = (projected * self.target[:, None]).sum(dim=-1)
            logits = F.leaky_relu(left[:, :, None] + right[:, None, :], 0.2)
            prior = weights.clamp_min(1e-12).log().masked_fill(weights == 0, -torch.inf)
            attention = (logits + prior).softmax(dim=-1)
        messages = (attention @ projected).transpose(0, 1).flatten(start_dim=1)
        return messages, attention


class GraphEncoder(nn.Module):
    def __init__(self, latent, features, heads, head_width, clusters, learn_attention):
        super().__init__()
        self.first = GraphLayer(latent, head_width, heads, learn_attention)
        self.second = GraphLayer(heads * head_width, latent, 1, learn_attention)
        self.decoder = nn.Linear(latent, features)
        self.centroids = nn.Parameter(torch.zeros(clusters, latent))
        if learn_attention:
            for layer in (self.first, self.second):
                nn.init.xavier_uniform_(layer.source)
                nn.init.xavier_uniform_(layer.target)

    def forward(self, nodes, weights):
        hidden, _ = self.first(nodes, weights)
        return self.second(F.elu(hidden), weights)

    def assignments(self, embedding):
        distance = (embedding[:, None] - self.centroids).square().sum(dim=-1)
        affinity = (1 + distance).reciprocal()
        return affinity / affinity.sum(dim=1, keepdim=True)


def clustering_target(soft, mass):
    frequency = (soft * mass[:, None]).sum(dim=0).clamp_min(1e-12)
    weights = soft.square() / frequency
    return weights / weights.sum(dim=1, keepdim=True)


def train_graph(centroids, targets, observed, counts, binary, blocks, support, weights,
                config, clusters, seed, device, *, attention):
    torch.manual_seed(seed)
    random = np.random.default_rng(seed)
    latent = centroids.shape[1]
    model = GraphEncoder(latent, targets.shape[1], config["heads"], config["head_width"], clusters, attention).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    nodes = torch.as_tensor(centroids, dtype=torch.float32, device=device)
    graph = torch.as_tensor(weights, dtype=torch.float32, device=device)
    values = torch.as_tensor(targets, dtype=torch.float32, device=device)
    known = torch.as_tensor(observed, dtype=torch.float32, device=device)
    mass = torch.as_tensor(counts, dtype=torch.float32, device=device)
    binary = torch.as_tensor(binary, device=device)
    positive = torch.as_tensor(np.argwhere(np.triu(support, 1)), device=device, dtype=torch.long)
    nonedges = np.argwhere(np.triu(~support, 1))
    if not len(nonedges):
        raise ValueError("Edge reconstruction requires nonedges among representative nodes.")

    history = []
    target = None
    pretrain = config["pretrain_epochs"]
    for epoch in range(config["epochs"]):
        if epoch == pretrain:
            with torch.no_grad():
                embedding, _ = model(nodes, graph)
                kmeans = KMeans(n_clusters=clusters, n_init=config["n_init"], random_state=seed)
                kmeans.fit(embedding.cpu().numpy(), sample_weight=counts.astype(np.float64))
                model.centroids.copy_(torch.as_tensor(kmeans.cluster_centers_, device=device))

        embedding, _ = model(nodes, graph)
        reconstruction = feature_loss(model.decoder(embedding), values, known, binary, blocks, mass)
        negative = random.choice(len(nonedges), size=len(positive), replace=len(nonedges) < len(positive))
        pairs = torch.cat((positive, torch.as_tensor(nonedges[negative], device=device, dtype=torch.long)))
        logits = (embedding[pairs[:, 0]] * embedding[pairs[:, 1]]).sum(dim=-1) / sqrt(latent)
        edge_targets = (torch.arange(len(logits), device=device) < len(positive)).to(logits.dtype)
        edge_loss = F.binary_cross_entropy_with_logits(logits, edge_targets)
        kl = embedding.new_zeros(())
        if epoch >= pretrain:
            soft = model.assignments(embedding)
            if (epoch - pretrain) % config["target_interval"] == 0:
                target = clustering_target(soft.detach(), mass)
            row_kl = F.kl_div(soft.clamp_min(1e-12).log(), target, reduction="none").sum(dim=1)
            kl = (mass * row_kl).sum() / mass.sum()
        loss = reconstruction + config["edge_weight"] * edge_loss + config["cluster_weight"] * kl
        if not torch.isfinite(loss):
            raise ValueError("Non-finite graph training loss.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        history.append({
            "epoch": epoch + 1, "loss": loss.item(), "feature_loss": reconstruction.item(),
            "edge_loss": edge_loss.item(), "cluster_kl": kl.item(),
        })

    model.eval()
    with torch.inference_mode():
        embedding, learned = model(nodes, graph)
        soft = model.assignments(embedding).cpu().numpy()
    return model, embedding.cpu().numpy(), soft, learned.mean(dim=0).cpu().numpy(), history


def aggregate_affinity(attention, membership, counts):
    """Aggregate off-diagonal representative affinities with customer mass."""
    affinity = (attention.astype(np.float64) + attention.T) / 2
    np.fill_diagonal(affinity, 0)
    weighted = counts[:, None] * membership
    mass = weighted.sum(axis=0)
    density = (weighted.T @ affinity @ weighted) / np.maximum(mass[:, None] * mass[None, :], 1e-12)
    np.fill_diagonal(density, 0)
    return density, row_normalize(density)
