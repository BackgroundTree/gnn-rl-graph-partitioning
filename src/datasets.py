import gzip
import json
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Tuple

import networkx as nx
import numpy as np


def sanitize_graph(G: nx.Graph, rng: np.random.Generator, weight_range: Tuple[float, float] = (1.0, 5.0)) -> nx.Graph:
    """Keep largest connected component, remove self-loops, relabel 0..N-1, and assign node weights."""
    H = G.to_undirected().copy()
    H.remove_edges_from(nx.selfloop_edges(H))
    if H.number_of_nodes() == 0:
        raise ValueError("Empty graph cannot be sanitized.")

    if not nx.is_connected(H):
        largest_cc = max(nx.connected_components(H), key=len)
        H = H.subgraph(largest_cc).copy()

    H = nx.convert_node_labels_to_integers(H, first_label=0, ordering="default")
    lo, hi = weight_range
    for node in H.nodes():
        if "weight" not in H.nodes[node]:
            H.nodes[node]["weight"] = float(np.round(rng.uniform(lo, hi), 2))
        else:
            H.nodes[node]["weight"] = float(H.nodes[node]["weight"])
    return H


def generate_sbm_graph(
    num_nodes: int,
    num_blocks: int,
    rng: np.random.Generator,
    weight_range: Tuple[float, float] = (1.0, 5.0),
) -> nx.Graph:
    """Stochastic Block Model with distinct community structure."""
    base = num_nodes // num_blocks
    rem = num_nodes % num_blocks
    sizes = [base + (1 if i < rem else 0) for i in range(num_blocks)]

    p_in = min(0.85, max(0.35, 5.5 / max(base, 2)))
    p_out = min(0.12, max(0.02, 0.6 / max(num_nodes, 10)))

    probs = np.full((num_blocks, num_blocks), p_out, dtype=np.float64)
    np.fill_diagonal(probs, p_in)

    for _ in range(20):
        seed_int = int(rng.integers(0, 2**31 - 1))
        G = nx.stochastic_block_model(sizes, probs.tolist(), seed=seed_int)
        if nx.is_connected(G) and G.number_of_edges() >= num_nodes:
            return sanitize_graph(G, rng, weight_range)

    # Connect components minimally if needed
    G = nx.stochastic_block_model(sizes, probs.tolist(), seed=int(rng.integers(0, 2**31 - 1)))
    comps = list(nx.connected_components(G))
    for i in range(len(comps) - 1):
        u = next(iter(comps[i]))
        v = next(iter(comps[i + 1]))
        G.add_edge(u, v)
    return sanitize_graph(G, rng, weight_range)


def generate_ba_graph(
    num_nodes: int,
    rng: np.random.Generator,
    weight_range: Tuple[float, float] = (1.0, 5.0),
) -> nx.Graph:
    """Barabasi-Albert preferential attachment (scale-free) graph."""
    m = int(rng.integers(2, 4))  # 2 or 3 edges per new node
    G = nx.barabasi_albert_graph(num_nodes, m, seed=int(rng.integers(0, 2**31 - 1)))
    return sanitize_graph(G, rng, weight_range)


def generate_er_graph(
    num_nodes: int,
    rng: np.random.Generator,
    weight_range: Tuple[float, float] = (1.0, 5.0),
) -> nx.Graph:
    """Connected Erdos-Renyi random graph with average degree ~5-6."""
    p = min(0.45, max(0.12, 5.5 / max(num_nodes - 1, 1)))
    for _ in range(25):
        G = nx.erdos_renyi_graph(num_nodes, p, seed=int(rng.integers(0, 2**31 - 1)))
        if nx.is_connected(G):
            return sanitize_graph(G, rng, weight_range)
    # Fallback: connect components
    G = nx.erdos_renyi_graph(num_nodes, p, seed=int(rng.integers(0, 2**31 - 1)))
    comps = list(nx.connected_components(G))
    for i in range(len(comps) - 1):
        G.add_edge(next(iter(comps[i])), next(iter(comps[i + 1])))
    return sanitize_graph(G, rng, weight_range)


def generate_synthetic_split(
    per_family: int,
    node_range: Tuple[int, int],
    num_blocks: int,
    rng: np.random.Generator,
    split_name: str,
    weight_range: Tuple[float, float] = (1.0, 5.0),
) -> List[Dict[str, Any]]:
    """Generate a balanced split of SBM, BA, and ER graphs."""
    lo_n, hi_n = node_range
    records: List[Dict[str, Any]] = []

    for family in ("sbm", "ba", "er"):
        for idx in range(per_family):
            n = int(rng.integers(lo_n, hi_n + 1))
            if family == "sbm":
                G = generate_sbm_graph(n, num_blocks, rng, weight_range)
            elif family == "ba":
                G = generate_ba_graph(n, rng, weight_range)
            else:
                G = generate_er_graph(n, rng, weight_range)
            records.append(graph_to_dict(G, name=f"{split_name}_{family}_{idx:03d}", family=family))
    return records


def perturb_graph(
    G: nx.Graph,
    rewire_ratio: float,
    weight_noise_std: float,
    rng: np.random.Generator,
) -> nx.Graph:
    """Apply edge rewiring and additive Gaussian noise to node weights for robustness testing."""
    H = G.copy()
    edges = list(H.edges())
    num_rewire = max(1, int(len(edges) * rewire_ratio))
    nodes = list(H.nodes())

    # Remove random edges only if graph remains connected
    rng.shuffle(edges)
    removed = 0
    for u, v in edges:
        if removed >= num_rewire:
            break
        H.remove_edge(u, v)
        if nx.is_connected(H):
            removed += 1
        else:
            H.add_edge(u, v)

    # Add same number of new random edges
    added = 0
    attempts = 0
    while added < removed and attempts < removed * 15:
        attempts += 1
        u, v = int(rng.choice(nodes)), int(rng.choice(nodes))
        if u != v and not H.has_edge(u, v):
            H.add_edge(u, v)
            added += 1

    # Perturb node weights while keeping them strictly positive
    for node in H.nodes():
        w = float(H.nodes[node].get("weight", 1.0))
        noisy_w = float(np.clip(w + rng.normal(0.0, weight_noise_std), 0.5, 6.0))
        H.nodes[node]["weight"] = round(noisy_w, 2)

    return H


def download_snap_facebook(raw_dir: str | Path, url: str) -> Path | None:
    """Download SNAP ego-Facebook combined edgelist if not already cached locally."""
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    target = raw_path / "facebook_combined.txt.gz"
    if target.exists() and target.stat().st_size > 0:
        return target

    try:
        print(f"Downloading SNAP ego-Facebook from {url} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as resp, open(target, "wb") as out:
            out.write(resp.read())
        print(f"Saved to {target}")
        return target
    except Exception as exc:
        print(f"[Warning] Could not download SNAP ego-Facebook ({exc}). Falling back to NetworkX built-in graphs only.")
        return None


def sample_bfs_subgraphs(
    G_full: nx.Graph,
    num_subgraphs: int,
    node_range: Tuple[int, int],
    rng: np.random.Generator,
    weight_range: Tuple[float, float] = (1.0, 5.0),
) -> List[Dict[str, Any]]:
    """Sample connected local neighborhoods from a large real-world network via randomized BFS."""
    all_nodes = list(G_full.nodes())
    lo_n, hi_n = node_range
    records: List[Dict[str, Any]] = []
    used_seeds = set()

    for idx in range(num_subgraphs):
        target_size = int(rng.integers(lo_n, hi_n + 1))
        for _ in range(30):
            start = int(rng.choice(all_nodes))
            if start in used_seeds:
                continue
            visited = [start]
            visited_set = {start}
            queue = deque([start])
            while queue and len(visited) < target_size:
                curr = queue.popleft()
                nbrs = list(G_full.neighbors(curr))
                rng.shuffle(nbrs)
                for nb in nbrs:
                    if nb not in visited_set:
                        visited_set.add(nb)
                        visited.append(nb)
                        queue.append(nb)
                        if len(visited) >= target_size:
                            break
            if len(visited) >= lo_n:
                used_seeds.add(start)
                sub = G_full.subgraph(visited).copy()
                sub = sanitize_graph(sub, rng, weight_range)
                records.append(graph_to_dict(sub, name=f"snap_fb_{idx:02d}", family="real_snap_fb"))
                break
    return records


def load_real_world_graphs(
    raw_dir: str | Path,
    snap_url: str,
    num_snap_subgraphs: int,
    snap_node_range: Tuple[int, int],
    rng: np.random.Generator,
    weight_range: Tuple[float, float] = (1.0, 5.0),
) -> List[Dict[str, Any]]:
    """Load built-in real networks (Karate Club, Les Miserables) plus sampled SNAP ego-Facebook subgraphs."""
    records: List[Dict[str, Any]] = []

    # 1. Built-in NetworkX real-world social/co-occurrence graphs
    karate = sanitize_graph(nx.karate_club_graph(), rng, weight_range)
    records.append(graph_to_dict(karate, name="real_karate_club", family="real_builtin"))

    les_mis = sanitize_graph(nx.les_miserables_graph(), rng, weight_range)
    records.append(graph_to_dict(les_mis, name="real_les_miserables", family="real_builtin"))

    # 2. SNAP ego-Facebook
    snap_file = download_snap_facebook(raw_dir, snap_url)
    if snap_file is not None:
        G_fb = nx.Graph()
        with gzip.open(snap_file, "rt", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2:
                    G_fb.add_edge(int(parts[0]), int(parts[1]))
        fb_subgraphs = sample_bfs_subgraphs(
            G_fb,
            num_subgraphs=num_snap_subgraphs,
            node_range=snap_node_range,
            rng=rng,
            weight_range=weight_range,
        )
        records.extend(fb_subgraphs)

    return records


def compute_static_node_features(G: nx.Graph) -> np.ndarray:
    """
    Compute 5 scale-invariant static node features of shape (N, 5):
      [0] normalized node weight (w_v / mean(w))
      [1] normalized degree (deg(v) / max(deg))
      [2] local clustering coefficient
      [3] scaled PageRank (PR(v) * N)
      [4] normalized k-core number (core(v) / max(core))
    """
    n = G.number_of_nodes()
    weights = np.array([float(G.nodes[i].get("weight", 1.0)) for i in range(n)], dtype=np.float32)
    norm_weights = weights / max(float(weights.mean()), 1e-6)

    degrees = np.array([float(G.degree(i)) for i in range(n)], dtype=np.float32)
    norm_degrees = degrees / max(float(degrees.max()), 1.0)

    clustering_dict = nx.clustering(G)
    clustering = np.array([float(clustering_dict[i]) for i in range(n)], dtype=np.float32)

    pr_dict = nx.pagerank(G, alpha=0.85, max_iter=100)
    pagerank = np.array([float(pr_dict[i]) * n for i in range(n)], dtype=np.float32)

    core_dict = nx.core_number(G)
    cores = np.array([float(core_dict[i]) for i in range(n)], dtype=np.float32)
    norm_cores = cores / max(float(cores.max()), 1.0)

    return np.stack([norm_weights, norm_degrees, clustering, pagerank, norm_cores], axis=1)


def graph_to_dict(G: nx.Graph, name: str, family: str) -> Dict[str, Any]:
    n = G.number_of_nodes()
    weights = [float(G.nodes[i].get("weight", 1.0)) for i in range(n)]
    edges = [[int(u), int(v)] for u, v in G.edges()]
    return {
        "name": name,
        "family": family,
        "num_nodes": n,
        "num_edges": len(edges),
        "node_weights": weights,
        "edges": edges,
    }


def dict_to_graph(record: Dict[str, Any]) -> nx.Graph:
    G = nx.Graph()
    G.graph["name"] = record["name"]
    G.graph["family"] = record["family"]
    for idx, w in enumerate(record["node_weights"]):
        G.add_node(idx, weight=float(w))
    G.add_edges_from((int(u), int(v)) for u, v in record["edges"])
    return G


def save_dataset(records: List[Dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f)


def load_dataset(path: str | Path) -> List[nx.Graph]:
    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)
    return [dict_to_graph(r) for r in records]