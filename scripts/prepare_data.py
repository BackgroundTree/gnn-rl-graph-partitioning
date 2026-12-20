import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

# Ensure project root is on sys.path whether run as script or module
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets import (
    dict_to_graph,
    generate_synthetic_split,
    graph_to_dict,
    load_real_world_graphs,
    perturb_graph,
    save_dataset,
)
from src.utils import ensure_dir, get_hardware_info, load_config, save_json


def summarize_split(records: List[Dict]) -> Dict:
    nodes = [r["num_nodes"] for r in records]
    edges = [r["num_edges"] for r in records]
    families: Dict[str, int] = {}
    for r in records:
        families[r["family"]] = families.get(r["family"], 0) + 1
    return {
        "count": len(records),
        "families": families,
        "nodes_min": int(min(nodes)) if nodes else 0,
        "nodes_mean": round(float(np.mean(nodes)), 2) if nodes else 0.0,
        "nodes_max": int(max(nodes)) if nodes else 0,
        "edges_min": int(min(edges)) if edges else 0,
        "edges_mean": round(float(np.mean(edges)), 2) if edges else 0.0,
        "edges_max": int(max(edges)) if edges else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare synthetic and real-world graph datasets.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    num_blocks = int(cfg["project"]["num_partitions"])
    weight_range = tuple(data_cfg["weight_range"])
    processed_dir = ensure_dir(data_cfg["processed_dir"])
    raw_dir = ensure_dir(data_cfg["raw_dir"])

    rng = np.random.default_rng(int(data_cfg["master_seed"]))

    # 1. Core Train / Val / Test synthetic splits (strictly disjoint RNG draws)
    splits_cfg = data_cfg["splits"]
    node_range = tuple(splits_cfg["node_range"])

    train_records = generate_synthetic_split(
        per_family=int(splits_cfg["train_per_family"]),
        node_range=node_range,
        num_blocks=num_blocks,
        rng=rng,
        split_name="train",
        weight_range=weight_range,
    )
    val_records = generate_synthetic_split(
        per_family=int(splits_cfg["val_per_family"]),
        node_range=node_range,
        num_blocks=num_blocks,
        rng=rng,
        split_name="val",
        weight_range=weight_range,
    )
    test_records = generate_synthetic_split(
        per_family=int(splits_cfg["test_per_family"]),
        node_range=node_range,
        num_blocks=num_blocks,
        rng=rng,
        split_name="test",
        weight_range=weight_range,
    )

    # 2. Generalization: Unseen larger graphs
    gen_cfg = data_cfg["generalization"]
    gen_large_records = generate_synthetic_split(
        per_family=int(gen_cfg["large_per_family"]),
        node_range=tuple(gen_cfg["large_node_range"]),
        num_blocks=num_blocks,
        rng=rng,
        split_name="gen_large",
        weight_range=weight_range,
    )

    # 3. Robustness: Noisy / rewired versions of the test split
    gen_noisy_records = []
    for rec in test_records:
        G_orig = dict_to_graph(rec)
        G_noisy = perturb_graph(
            G_orig,
            rewire_ratio=float(gen_cfg["noise_rewire_ratio"]),
            weight_noise_std=float(gen_cfg["noise_weight_std"]),
            rng=rng,
        )
        gen_noisy_records.append(
            graph_to_dict(G_noisy, name=f"noisy_{rec['name']}", family=rec["family"])
        )

    # 4. Real-world networks (Karate Club, Les Miserables, SNAP ego-Facebook subgraphs)
    snap_cfg = data_cfg["snap_facebook"]
    real_records = load_real_world_graphs(
        raw_dir=raw_dir,
        snap_url=snap_cfg["url"],
        num_snap_subgraphs=int(snap_cfg["num_subgraphs"]),
        snap_node_range=tuple(snap_cfg["subgraph_node_range"]),
        rng=rng,
        weight_range=weight_range,
    )

    all_splits = {
        "train": train_records,
        "val": val_records,
        "test": test_records,
        "gen_large": gen_large_records,
        "gen_noisy": gen_noisy_records,
        "real_test": real_records,
    }

    summary = {}
    print("\n=== Dataset Preparation Summary ===")
    for split_name, recs in all_splits.items():
        save_dataset(recs, processed_dir / f"{split_name}.json")
        stats = summarize_split(recs)
        summary[split_name] = stats
        print(
            f"{split_name:10s} | graphs={stats['count']:3d} | "
            f"nodes={stats['nodes_min']:2d}-{stats['nodes_max']:3d} (avg {stats['nodes_mean']:5.1f}) | "
            f"edges={stats['edges_min']:3d}-{stats['edges_max']:4d} (avg {stats['edges_mean']:6.1f})"
        )

    save_json(summary, processed_dir / "dataset_summary.json")
    save_json(get_hardware_info(), Path(cfg["output"]["metrics_dir"]) / "system_info.json")
    print(f"\nSaved splits to {processed_dir}/ and hardware info to {cfg['output']['metrics_dir']}/system_info.json")


if __name__ == "__main__":
    main()