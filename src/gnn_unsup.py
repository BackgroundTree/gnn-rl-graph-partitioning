from collections import deque
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.env import PreprocessedGraph
from src.metrics import evaluate_partition
from src.utils import Timer


def compute_anchor_features(pg: PreprocessedGraph, num_anchors: int) -> np.ndarray:
    """
    Farthest-first BFS anchor encoding (N, K) to break symmetry inductively for one-shot GNN partitioning.
    Values decay exponentially with shortest-path distance from each anchor node.
    """
    n = pg.num_nodes
    degrees = pg.degrees

    def bfs_dist(src: int) -> np.ndarray:
        dist = np.full(n, n, dtype=np.float32)
        dist[src] = 0.0
        q = deque([src])
        while q:
            u = q.popleft()
            d_next = dist[u] + 1.0
            for nb in pg.adj_list[u]:
                if dist[nb] > d_next:
                    dist[nb] = d_next
                    q.append(nb)
        return dist

    anchors: List[int] = [int(np.argmax(degrees))]
    dists: List[np.ndarray] = [bfs_dist(anchors[0])]

    while len(anchors) < num_anchors:
        min_dist = np.min(np.stack(dists, axis=0), axis=0)
        # Break ties by preferring higher-degree nodes
        next_anchor = int(np.argmax(min_dist + 1e-4 * degrees))
        anchors.append(next_anchor)
        dists.append(bfs_dist(next_anchor))

    dist_mat = np.stack(dists, axis=1)  # (N, K)
    return np.exp(-0.7 * dist_mat).astype(np.float32)


class DenseSAGEConv(nn.Module):
    """Exact Hamilton et al. (2017) mean-aggregator GraphSAGE layer for single or batched graphs."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_neigh = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        neigh = torch.matmul(adj_norm, x)
        return self.lin_self(x) + self.lin_neigh(neigh)


class UnsupervisedGNNPartitioner(nn.Module):
    """Non-RL GNN baseline trained directly with differentiable expected cut + load-balance + capacity loss."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_partitions: int = 4,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        curr_dim = in_dim
        for _ in range(num_layers):
            self.layers.append(DenseSAGEConv(curr_dim, hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))
            curr_dim = hidden_dim
        self.head = nn.Linear(hidden_dim, num_partitions)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        h = x
        for layer, norm in zip(self.layers, self.norms):
            h = F.relu(norm(layer(h, adj_norm)))
        logits = self.head(h) / max(temperature, 1e-3)
        return F.softmax(logits, dim=-1)


def differentiable_partition_loss(
    probs: torch.Tensor,
    adj: torch.Tensor,
    weights: torch.Tensor,
    num_partitions: int,
    capacity_tolerance: float,
    lambda_balance: float,
    capacity_penalty_beta: float,
) -> torch.Tensor:
    """
    Differentiable multi-objective surrogate matching the exact discrete evaluation metrics:
      - Expected edge-cut ratio: sum_{(u,v)} (1 - p_u . p_v) / (2 * |E|)
      - Smooth load imbalance + capacity violation penalty
      - Small entropy term to encourage sharp partition assignments
    """
    num_edges_twice = torch.clamp(adj.sum(), min=1.0)
    same_part_prob = probs @ probs.T
    expected_cut_ratio = (adj * (1.0 - same_part_prob)).sum() / num_edges_twice

    ideal_load = weights.sum() / float(num_partitions)
    max_cap = (1.0 + capacity_tolerance) * ideal_load

    expected_loads = weights @ probs  # (K,)
    load_ratios = expected_loads / torch.clamp(ideal_load, min=1e-6)
    imbalance_loss = F.relu(load_ratios - 1.0).max() + 0.5 * load_ratios.std(unbiased=False)

    cap_excess = F.relu(expected_loads - max_cap) / torch.clamp(ideal_load, min=1e-6)
    cap_loss = cap_excess.sum()

    # Encourage confident discrete assignments
    entropy = -(probs * torch.log(torch.clamp(probs, min=1e-8))).sum(dim=-1).mean()

    return (
        (1.0 - lambda_balance) * expected_cut_ratio
        + lambda_balance * imbalance_loss
        + capacity_penalty_beta * cap_loss
        + 0.02 * entropy
    )


def _prepare_unsup_tensors(
    graphs: List[PreprocessedGraph],
    num_partitions: int,
    device: torch.device,
) -> List[Dict[str, torch.Tensor]]:
    items = []
    for pg in graphs:
        anchors = compute_anchor_features(pg, num_partitions)
        x = np.concatenate([pg.static_feats, anchors], axis=1)
        items.append(
            {
                "x": torch.tensor(x, dtype=torch.float32, device=device),
                "adj": torch.tensor(pg.adj, dtype=torch.float32, device=device),
                "adj_norm": torch.tensor(pg.adj_norm, dtype=torch.float32, device=device),
                "weights": torch.tensor(pg.weights, dtype=torch.float32, device=device),
            }
        )
    return items


def train_unsupervised_gnn(
    train_graphs: List[PreprocessedGraph],
    val_graphs: List[PreprocessedGraph],
    num_partitions: int = 4,
    capacity_tolerance: float = 0.15,
    lambda_balance: float = 0.5,
    capacity_penalty_beta: float = 2.0,
    hidden_dim: int = 64,
    num_layers: int = 2,
    epochs: int = 80,
    lr: float = 2e-3,
    temperature: float = 1.0,
    device: torch.device = torch.device("cpu"),
) -> Tuple[UnsupervisedGNNPartitioner, Dict[str, List[float]], float]:
    """Train the non-RL GNN baseline inductively on train_graphs and keep best validation weights."""
    in_dim = 5 + num_partitions
    model = UnsupervisedGNNPartitioner(
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_partitions=num_partitions,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_data = _prepare_unsup_tensors(train_graphs, num_partitions, device)
    val_data = _prepare_unsup_tensors(val_graphs, num_partitions, device)

    history: Dict[str, List[float]] = {"epoch": [], "train_loss": [], "val_composite_cost": []}
    best_val_cost = float("inf")
    best_state = None

    with Timer() as timer:
        for epoch in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(len(train_data)).tolist()
            epoch_loss = 0.0

            # Mini-batch accumulation of 16 graphs per optimizer step
            batch_size = 16
            for start in range(0, len(perm), batch_size):
                optimizer.zero_grad()
                batch_indices = perm[start : start + batch_size]
                batch_loss = torch.tensor(0.0, device=device)
                for idx in batch_indices:
                    item = train_data[idx]
                    probs = model(item["x"], item["adj_norm"], temperature=temperature)
                    loss = differentiable_partition_loss(
                        probs=probs,
                        adj=item["adj"],
                        weights=item["weights"],
                        num_partitions=num_partitions,
                        capacity_tolerance=capacity_tolerance,
                        lambda_balance=lambda_balance,
                        capacity_penalty_beta=capacity_penalty_beta,
                    )
                    batch_loss = batch_loss + loss
                batch_loss = batch_loss / float(len(batch_indices))
                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += float(batch_loss.item()) * len(batch_indices)

            epoch_loss /= max(len(train_data), 1)

            if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
                model.eval()
                val_costs = []
                with torch.no_grad():
                    for pg, item in zip(val_graphs, val_data):
                        probs = model(item["x"], item["adj_norm"], temperature=temperature)
                        assign = probs.argmax(dim=-1).cpu().numpy()
                        m = evaluate_partition(
                            pg.G,
                            assign,
                            num_partitions=num_partitions,
                            capacity_tolerance=capacity_tolerance,
                            lambda_balance=lambda_balance,
                            capacity_penalty_beta=capacity_penalty_beta,
                        )
                        val_costs.append(m["composite_cost"])
                mean_val = float(np.mean(val_costs))
                history["epoch"].append(float(epoch))
                history["train_loss"].append(float(epoch_loss))
                history["val_composite_cost"].append(mean_val)

                if mean_val < best_val_cost:
                    best_val_cost = mean_val
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, timer.elapsed


@torch.no_grad()
def evaluate_unsupervised_gnn(
    model: UnsupervisedGNNPartitioner,
    graphs: List[PreprocessedGraph],
    num_partitions: int = 4,
    capacity_tolerance: float = 0.15,
    lambda_balance: float = 0.5,
    capacity_penalty_beta: float = 2.0,
    temperature: float = 1.0,
    device: torch.device = torch.device("cpu"),
) -> Tuple[List[Dict[str, float]], float]:
    model.eval()
    data = _prepare_unsup_tensors(graphs, num_partitions, device)
    results: List[Dict[str, float]] = []

    with Timer() as timer:
        for pg, item in zip(graphs, data):
            probs = model(item["x"], item["adj_norm"], temperature=temperature)
            assign = probs.argmax(dim=-1).cpu().numpy()
            m = evaluate_partition(
                pg.G,
                assign,
                num_partitions=num_partitions,
                capacity_tolerance=capacity_tolerance,
                lambda_balance=lambda_balance,
                capacity_penalty_beta=capacity_penalty_beta,
            )
            m["graph_name"] = pg.name
            m["family"] = pg.family
            results.append(m)

    return results, timer.elapsed