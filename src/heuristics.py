import warnings
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
from networkx.algorithms.community import kernighan_lin_bisection
from sklearn.cluster import SpectralClustering

from src.env import PreprocessedGraph
from src.metrics import evaluate_partition
from src.utils import Timer


def greedy_partition(
    pg: PreprocessedGraph,
    num_partitions: int = 4,
    capacity_tolerance: float = 0.15,
    lambda_balance: float = 0.5,
    capacity_penalty_beta: float = 2.0,
) -> np.ndarray:
    """
    Sequential BFS-ordered multi-objective greedy heuristic.
    Assigns each node to the partition minimizing immediate incremental cut + imbalance + capacity penalty.
    """
    n = pg.num_nodes
    assign = np.full(n, -1, dtype=np.int64)
    loads = np.zeros(num_partitions, dtype=np.float64)
    ideal_load = pg.total_weight / float(num_partitions)
    max_cap = (1.0 + capacity_tolerance) * ideal_load
    num_edges = max(float(pg.num_edges), 1.0)

    for node in pg.order:
        w = float(pg.weights[node])
        nbr_parts = [assign[nb] for nb in pg.adj_list[node] if assign[nb] >= 0]
        assigned_nbrs = len(nbr_parts)

        best_part = 0
        best_score = float("inf")
        for p in range(num_partitions):
            same_part = sum(1 for np_id in nbr_parts if np_id == p)
            delta_cut = (assigned_nbrs - same_part) / num_edges

            cand_loads = loads.copy()
            cand_loads[p] += w
            imbalance_proxy = float(cand_loads.std() / max(ideal_load, 1e-8))
            cap_excess = float(max(0.0, cand_loads[p] - max_cap) / max(ideal_load, 1e-8))

            score = (
                (1.0 - lambda_balance) * delta_cut
                + lambda_balance * imbalance_proxy
                + capacity_penalty_beta * cap_excess
            )
            if score < best_score:
                best_score = score
                best_part = p

        assign[node] = best_part
        loads[best_part] += w

    return assign


def spectral_partition(
    pg: PreprocessedGraph,
    num_partitions: int = 4,
    seed: int = 42,
) -> np.ndarray:
    """Classical normalized Spectral Clustering on the graph adjacency matrix."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc = SpectralClustering(
            n_clusters=num_partitions,
            affinity="precomputed",
            assign_labels="kmeans",
            random_state=seed,
            n_init=10,
        )
        labels = sc.fit_predict(pg.adj)
    return np.asarray(labels, dtype=np.int64)


def kernighan_lin_partition(
    pg: PreprocessedGraph,
    num_partitions: int = 4,
    seed: int = 42,
) -> np.ndarray:
    """Recursive Kernighan-Lin bisection to produce k balanced partitions."""
    clusters: List[List[int]] = [list(range(pg.num_nodes))]

    step_seed = seed
    while len(clusters) < num_partitions:
        # Split the heaviest cluster next
        clusters.sort(key=lambda c: sum(pg.weights[u] for u in c), reverse=True)
        target = clusters.pop(0)
        if len(target) <= 1:
            clusters.append(target)
            break

        subG = pg.G.subgraph(target)
        part_a, part_b = kernighan_lin_bisection(subG, max_iter=20, seed=step_seed)
        step_seed += 1
        clusters.append(list(part_a))
        clusters.append(list(part_b))

    assign = np.zeros(pg.num_nodes, dtype=np.int64)
    for part_id, nodes in enumerate(clusters[:num_partitions]):
        for u in nodes:
            assign[u] = part_id
    return assign


def evaluate_heuristic_on_split(
    method: str,
    graphs: List[PreprocessedGraph],
    num_partitions: int = 4,
    capacity_tolerance: float = 0.15,
    lambda_balance: float = 0.5,
    capacity_penalty_beta: float = 2.0,
    seed: int = 42,
) -> Tuple[List[Dict[str, float]], float]:
    """Run a heuristic baseline across a list of graphs and return per-graph metrics + total runtime."""
    results: List[Dict[str, float]] = []
    with Timer() as timer:
        for idx, pg in enumerate(graphs):
            if method == "greedy":
                assign = greedy_partition(
                    pg,
                    num_partitions=num_partitions,
                    capacity_tolerance=capacity_tolerance,
                    lambda_balance=lambda_balance,
                    capacity_penalty_beta=capacity_penalty_beta,
                )
            elif method == "spectral":
                assign = spectral_partition(pg, num_partitions=num_partitions, seed=seed + idx)
            elif method == "kernighan_lin":
                assign = kernighan_lin_partition(pg, num_partitions=num_partitions, seed=seed + idx)
            else:
                raise ValueError(f"Unknown heuristic method: {method}")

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