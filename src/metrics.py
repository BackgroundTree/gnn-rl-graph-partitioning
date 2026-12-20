from typing import Dict, Iterable, List, Sequence

import networkx as nx
import numpy as np


def evaluate_partition(
    G: nx.Graph,
    assignment: Sequence[int] | np.ndarray,
    num_partitions: int,
    capacity_tolerance: float = 0.15,
    lambda_balance: float = 0.5,
    capacity_penalty_beta: float = 2.0,
) -> Dict[str, float]:
    """
    Evaluate a complete node-to-partition assignment on multiple objectives:
      - cut_ratio: fraction of edges crossing distinct partitions (lower is better)
      - imbalance: (max_load - ideal_load) / ideal_load (0 = perfectly balanced)
      - cap_violation: sum of normalized excess loads above (1 + eps) * ideal_load
      - feasible: 1.0 if all partitions satisfy capacity cap, else 0.0
      - composite_cost: scalarized multi-objective cost (reported alongside individual metrics)
    """
    n = G.number_of_nodes()
    assign = np.asarray(assignment, dtype=np.int64)
    if len(assign) != n:
        raise ValueError(f"Assignment length {len(assign)} does not match graph size {n}.")
    if np.any((assign < 0) | (assign >= num_partitions)):
        raise ValueError(f"Assignment contains invalid partition IDs outside [0, {num_partitions - 1}].")

    weights = np.array([float(G.nodes[i].get("weight", 1.0)) for i in range(n)], dtype=np.float64)
    total_weight = float(weights.sum())
    ideal_load = total_weight / float(num_partitions)
    max_capacity = (1.0 + capacity_tolerance) * ideal_load

    loads = np.zeros(num_partitions, dtype=np.float64)
    for node_idx, part_id in enumerate(assign):
        loads[part_id] += weights[node_idx]

    total_edges = G.number_of_edges()
    if total_edges > 0:
        cut_edges = sum(1 for u, v in G.edges() if assign[u] != assign[v])
        cut_ratio = cut_edges / float(total_edges)
    else:
        cut_edges = 0
        cut_ratio = 0.0

    imbalance = float(max(0.0, (loads.max() - ideal_load) / max(ideal_load, 1e-8)))
    load_cv = float(loads.std() / max(ideal_load, 1e-8))

    excess = np.maximum(0.0, loads - max_capacity)
    cap_violation = float(excess.sum() / max(ideal_load, 1e-8))
    feasible = 1.0 if float(excess.max()) <= 1e-9 else 0.0
    empty_partitions = float(np.sum(loads <= 1e-9))

    composite_cost = (
        (1.0 - lambda_balance) * cut_ratio
        + lambda_balance * imbalance
        + capacity_penalty_beta * cap_violation
    )

    return {
        "cut_edges": float(cut_edges),
        "total_edges": float(total_edges),
        "cut_ratio": float(cut_ratio),
        "imbalance": float(imbalance),
        "load_cv": float(load_cv),
        "cap_violation": float(cap_violation),
        "feasible": float(feasible),
        "empty_partitions": float(empty_partitions),
        "composite_cost": float(composite_cost),
    }


def aggregate_metrics(records: Iterable[Dict[str, float]]) -> Dict[str, float]:
    """Compute mean and standard deviation across a list of metric dictionaries."""
    records_list: List[Dict[str, float]] = list(records)
    if not records_list:
        return {}

    keys = [k for k, v in records_list[0].items() if isinstance(v, (int, float, np.floating))]
    summary: Dict[str, float] = {}
    for k in keys:
        vals = np.array([float(r[k]) for r in records_list], dtype=np.float64)
        summary[f"{k}_mean"] = float(vals.mean())
        summary[f"{k}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    return summary