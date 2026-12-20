from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import networkx as nx
import numpy as np
from gymnasium import spaces

from src.datasets import compute_static_node_features
from src.metrics import evaluate_partition


def compute_bfs_order(G: nx.Graph) -> np.ndarray:
    """Order nodes via BFS from the highest-degree node so each step attaches to assigned neighbors."""
    n = G.number_of_nodes()
    degrees = dict(G.degree())
    start = max(range(n), key=lambda u: (degrees[u], float(G.nodes[u].get("weight", 1.0))))
    visited = [start]
    seen = {start}
    queue = deque([start])

    while len(visited) < n:
        if not queue:
            remaining = [u for u in range(n) if u not in seen]
            nxt = max(remaining, key=lambda u: degrees[u])
            seen.add(nxt)
            visited.append(nxt)
            queue.append(nxt)
        curr = queue.popleft()
        nbrs = sorted(G.neighbors(curr), key=lambda u: -degrees[u])
        for nb in nbrs:
            if nb not in seen:
                seen.add(nb)
                visited.append(nb)
                queue.append(nb)
    return np.array(visited, dtype=np.int64)


class PreprocessedGraph:
    """Cached graph representation for fast sequential rollouts and GNN forward passes."""

    def __init__(self, G: nx.Graph) -> None:
        self.G = G
        self.name: str = G.graph.get("name", "unnamed")
        self.family: str = G.graph.get("family", "unknown")
        self.num_nodes: int = G.number_of_nodes()
        self.num_edges: int = G.number_of_edges()

        self.weights: np.ndarray = np.array(
            [float(G.nodes[i].get("weight", 1.0)) for i in range(self.num_nodes)],
            dtype=np.float32,
        )
        self.total_weight: float = float(self.weights.sum())
        self.static_feats: np.ndarray = compute_static_node_features(G)  # (N, 5)
        self.order: np.ndarray = compute_bfs_order(G)

        self.adj_list: List[List[int]] = [list(G.neighbors(i)) for i in range(self.num_nodes)]
        self.degrees: np.ndarray = np.array([len(nb) for nb in self.adj_list], dtype=np.float32)

        adj = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)
        for u, v in G.edges():
            adj[u, v] = 1.0
            adj[v, u] = 1.0
        self.adj: np.ndarray = adj
        deg_safe = np.maximum(adj.sum(axis=1, keepdims=True), 1.0)
        self.adj_norm: np.ndarray = adj / deg_safe


def preprocess_graphs(graphs: List[nx.Graph]) -> List[PreprocessedGraph]:
    return [PreprocessedGraph(G) for G in graphs]


class GraphPartitionEnv(gym.Env):
    """
    Sequential Multi-Objective Graph Partitioning Environment (Gymnasium).
    At each step t, assigns the next BFS-ordered node v_t to partition a_t in {0, ..., K-1}.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        graphs: List[PreprocessedGraph],
        num_partitions: int = 4,
        capacity_tolerance: float = 0.15,
        lambda_balance: float = 0.5,
        capacity_penalty_beta: float = 2.0,
        step_shaping_weight: float = 0.25,
        use_action_mask: bool = True,
    ) -> None:
        super().__init__()
        self.graphs = graphs
        self.k = num_partitions
        self.eps = capacity_tolerance
        self.lambda_balance = lambda_balance
        self.beta = capacity_penalty_beta
        self.shaping_w = step_shaping_weight
        self.use_action_mask = use_action_mask

        self.node_feat_dim = 5 + self.k + 3
        self.part_feat_dim = 4
        self.action_space = spaces.Discrete(self.k)
        self.observation_space = spaces.Dict(
            {
                "part_global": spaces.Box(low=-10.0, high=10.0, shape=(self.k, self.part_feat_dim), dtype=np.float32),
                "action_mask": spaces.MultiBinary(self.k),
            }
        )

        # Episode state
        self.pg: Optional[PreprocessedGraph] = None
        self.step_idx: int = 0
        self.assignment: np.ndarray = np.empty(0, dtype=np.int64)
        self.loads: np.ndarray = np.zeros(self.k, dtype=np.float32)
        self.counts: np.ndarray = np.zeros(self.k, dtype=np.float32)
        self.ideal_load: float = 1.0
        self.max_capacity: float = 1.15
        self.prev_std_load: float = 0.0
        self.prev_cap_viol: float = 0.0
        self.cut_edges_so_far: int = 0
        self.rng = np.random.default_rng(0)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        graph_idx = options.get("graph_idx") if options else None
        if graph_idx is None:
            graph_idx = int(self.rng.integers(0, len(self.graphs)))

        self.pg = self.graphs[graph_idx]
        self.step_idx = 0
        self.assignment = np.full(self.pg.num_nodes, -1, dtype=np.int64)
        self.loads = np.zeros(self.k, dtype=np.float32)
        self.counts = np.zeros(self.k, dtype=np.float32)
        self.ideal_load = self.pg.total_weight / float(self.k)
        self.max_capacity = (1.0 + self.eps) * self.ideal_load
        self.prev_std_load = 0.0
        self.prev_cap_viol = 0.0
        self.cut_edges_so_far = 0

        obs = self._build_obs()
        return obs, {"graph_name": self.pg.name}

    def get_action_mask(self) -> np.ndarray:
        assert self.pg is not None
        if not self.use_action_mask or self.step_idx >= self.pg.num_nodes:
            return np.ones(self.k, dtype=np.float32)

        curr_node = int(self.pg.order[self.step_idx])
        w = float(self.pg.weights[curr_node])
        feasible = (self.loads + w) <= (self.max_capacity + 1e-6)
        if np.any(feasible):
            return feasible.astype(np.float32)

        # Fallback: if every partition would exceed capacity, allow the least-loaded partition(s)
        min_load = float(self.loads.min())
        fallback = np.isclose(self.loads, min_load, atol=1e-5)
        return fallback.astype(np.float32)

    def _build_obs(self) -> Dict[str, Any]:
        assert self.pg is not None
        n = self.pg.num_nodes
        curr_node = int(self.pg.order[min(self.step_idx, n - 1)])
        w_curr = float(self.pg.weights[curr_node])

        # Dynamic node features: [static(5), onehot_part(K), is_assigned(1), is_current(1), assigned_nbr_frac(1)]
        node_feats = np.zeros((n, self.node_feat_dim), dtype=np.float32)
        node_feats[:, :5] = self.pg.static_feats

        assigned_mask = self.assignment >= 0
        if np.any(assigned_mask):
            idx = np.where(assigned_mask)[0]
            node_feats[idx, 5 + self.assignment[idx]] = 1.0
            node_feats[idx, 5 + self.k] = 1.0

        if self.step_idx < n:
            node_feats[curr_node, 5 + self.k + 1] = 1.0

        assigned_float = assigned_mask.astype(np.float32)
        assigned_nbr_frac = (self.pg.adj @ assigned_float) / np.maximum(self.pg.degrees, 1.0)
        node_feats[:, 5 + self.k + 2] = assigned_nbr_frac

        # Per-partition global state: [load_ratio, proj_load_ratio, excess_if_added, count_frac]
        part_global = np.zeros((self.k, self.part_feat_dim), dtype=np.float32)
        load_ratio = self.loads / max(self.ideal_load, 1e-6)
        proj_load = self.loads + w_curr
        proj_ratio = proj_load / max(self.ideal_load, 1e-6)
        excess_if_added = np.maximum(0.0, proj_load - self.max_capacity) / max(self.ideal_load, 1e-6)
        count_frac = self.counts / max(float(n), 1.0)

        part_global[:, 0] = load_ratio
        part_global[:, 1] = proj_ratio
        part_global[:, 2] = excess_if_added
        part_global[:, 3] = count_frac

        return {
            "node_feats": node_feats,
            "current_node": curr_node,
            "part_global": part_global,
            "action_mask": self.get_action_mask(),
            "progress": float(self.step_idx) / max(float(n), 1.0),
        }

    def step(self, action: int) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        assert self.pg is not None
        act = int(action)
        curr_node = int(self.pg.order[self.step_idx])
        w = float(self.pg.weights[curr_node])

        # Incremental cut edges with already-assigned neighbors
        delta_cut = 0
        for nb in self.pg.adj_list[curr_node]:
            nb_part = self.assignment[nb]
            if nb_part >= 0 and nb_part != act:
                delta_cut += 1

        self.assignment[curr_node] = act
        self.loads[act] += w
        self.counts[act] += 1.0
        self.cut_edges_so_far += delta_cut

        # Potential-based dense shaping
        std_load = float(self.loads.std() / max(self.ideal_load, 1e-6))
        cap_viol = float(np.maximum(0.0, self.loads - self.max_capacity).sum() / max(self.ideal_load, 1e-6))

        delta_cut_norm = float(delta_cut) / max(float(self.pg.num_edges), 1.0)
        delta_std = std_load - self.prev_std_load
        delta_cap = cap_viol - self.prev_cap_viol

        self.prev_std_load = std_load
        self.prev_cap_viol = cap_viol

        reward = -self.shaping_w * (
            (1.0 - self.lambda_balance) * delta_cut_norm
            + self.lambda_balance * delta_std
            + self.beta * delta_cap
        )

        self.step_idx += 1
        terminated = self.step_idx >= self.pg.num_nodes
        truncated = False
        info: Dict[str, Any] = {}

        if terminated:
            metrics = evaluate_partition(
                self.pg.G,
                self.assignment,
                num_partitions=self.k,
                capacity_tolerance=self.eps,
                lambda_balance=self.lambda_balance,
                capacity_penalty_beta=self.beta,
            )
            reward -= metrics["composite_cost"]
            reward -= 0.5 * metrics["empty_partitions"]
            info["metrics"] = metrics
            info["assignment"] = self.assignment.copy()

        obs = self._build_obs()
        return obs, float(reward), terminated, truncated, info