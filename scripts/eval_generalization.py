import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets import load_dataset
from src.env import preprocess_graphs
from src.gnn_unsup import UnsupervisedGNNPartitioner, evaluate_unsupervised_gnn
from src.heuristics import evaluate_heuristic_on_split
from src.rl_models import GNNActorCritic, MLPActorCritic, evaluate_rl_policy
from src.utils import get_device, load_config, set_seed


def summarize_records(records: List[Dict[str, float]]) -> Dict[str, float]:
    keys = ["cut_ratio", "imbalance", "cap_violation", "feasible", "empty_partitions", "composite_cost"]
    return {k: float(np.mean([r[k] for r in records])) for k in keys}


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot generalization & robustness evaluation.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device(prefer_cuda=not args.cpu)

    k = int(cfg["project"]["num_partitions"])
    eps = float(cfg["project"]["capacity_tolerance"])
    beta = float(cfg["project"]["capacity_penalty_beta"])
    lam = float(cfg["reward"]["lambda_balance"])
    seeds = [int(s) for s in cfg["seeds"]]

    gnn_cfg = cfg["gnn"]
    unsup_cfg = cfg["gnn_unsup"]
    proc_dir = Path(cfg["data"]["processed_dir"])
    ckpt_dir = Path(cfg["output"]["checkpoints_dir"])
    metrics_dir = Path(cfg["output"]["metrics_dir"])

    splits = {
        "test": preprocess_graphs(load_dataset(proc_dir / "test.json")),
        "gen_large": preprocess_graphs(load_dataset(proc_dir / "gen_large.json")),
        "gen_noisy": preprocess_graphs(load_dataset(proc_dir / "gen_noisy.json")),
        "real_test": preprocess_graphs(load_dataset(proc_dir / "real_test.json")),
    }

    node_feat_dim = 5 + k + 3
    part_feat_dim = 4
    rows: List[Dict[str, Any]] = []

    print(f"Evaluating zero-shot generalization & robustness on {device}...")

    for split_name, graphs in splits.items():
        print(f"\n=== Split: {split_name} ({len(graphs)} graphs) ===")

        # 1. Heuristics
        for method in ("greedy", "spectral", "kernighan_lin"):
            for seed in seeds:
                set_seed(seed)
                res, eval_sec = evaluate_heuristic_on_split(
                    method=method,
                    graphs=graphs,
                    num_partitions=k,
                    capacity_tolerance=eps,
                    lambda_balance=lam,
                    capacity_penalty_beta=beta,
                    seed=seed,
                )
                agg = summarize_records(res)
                rows.append(
                    {
                        "split": split_name,
                        "method": method,
                        "seed": seed,
                        **agg,
                        "eval_time_sec": eval_sec,
                        "ms_per_graph": 1000.0 * eval_sec / max(len(graphs), 1),
                    }
                )

        # 2. Unsupervised GNN
        for seed in seeds:
            ckpt = ckpt_dir / f"gnn_unsup_seed{seed}.pt"
            if not ckpt.exists():
                continue
            model = UnsupervisedGNNPartitioner(
                in_dim=5 + k,
                hidden_dim=int(unsup_cfg["hidden_dim"]),
                num_layers=int(unsup_cfg["num_layers"]),
                num_partitions=k,
            ).to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            res, eval_sec = evaluate_unsupervised_gnn(
                model=model,
                graphs=graphs,
                num_partitions=k,
                capacity_tolerance=eps,
                lambda_balance=lam,
                capacity_penalty_beta=beta,
                temperature=float(unsup_cfg["temperature"]),
                device=device,
            )
            agg = summarize_records(res)
            rows.append(
                {
                    "split": split_name,
                    "method": "gnn_unsup",
                    "seed": seed,
                    **agg,
                    "eval_time_sec": eval_sec,
                    "ms_per_graph": 1000.0 * eval_sec / max(len(graphs), 1),
                }
            )

        # 3. Trained RL Policies
        rl_eval_specs = [
            ("mlp_ppo", "mlp", True),
            ("gnn_ppo_sage", "sage", True),
            ("gnn_ppo_gat", "gat", True),
            ("gnn_ppo_nomask", "sage", False),
            ("gnn_ppo_noshape", "sage", True),
        ]
        for m_name, arch, use_mask in rl_eval_specs:
            for seed in seeds:
                ckpt = ckpt_dir / f"{m_name}_seed{seed}.pt"
                if not ckpt.exists():
                    continue
                if arch == "mlp":
                    model = MLPActorCritic(
                        part_feat_dim=part_feat_dim,
                        num_partitions=k,
                        hidden_dim=int(gnn_cfg["hidden_dim"]),
                    ).to(device)
                else:
                    model = GNNActorCritic(
                        node_feat_dim=node_feat_dim,
                        part_feat_dim=part_feat_dim,
                        num_partitions=k,
                        hidden_dim=int(gnn_cfg["hidden_dim"]),
                        num_layers=int(gnn_cfg["num_layers"]),
                        conv_type=arch,
                        gat_heads=int(gnn_cfg["gat_heads"]),
                    ).to(device)

                model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
                res, eval_sec = evaluate_rl_policy(
                    model=model,
                    graphs=graphs,
                    num_partitions=k,
                    capacity_tolerance=eps,
                    lambda_balance=lam,
                    capacity_penalty_beta=beta,
                    use_action_mask=use_mask,
                    device=device,
                )
                agg = summarize_records(res)
                rows.append(
                    {
                        "split": split_name,
                        "method": m_name,
                        "seed": seed,
                        **agg,
                        "eval_time_sec": eval_sec,
                        "ms_per_graph": 1000.0 * eval_sec / max(len(graphs), 1),
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(metrics_dir / "generalization_per_seed.csv", index=False)

    # Aggregate mean +/- std per (split, method)
    summary_rows = []
    metric_cols = ["cut_ratio", "imbalance", "cap_violation", "feasible", "composite_cost", "ms_per_graph"]
    for (split_name, method), grp in df.groupby(["split", "method"], sort=False):
        r: Dict[str, Any] = {"split": split_name, "method": method, "num_seeds": len(grp)}
        for col in metric_cols:
            r[f"{col}_mean"] = float(grp[col].mean())
            r[f"{col}_std"] = float(grp[col].std(ddof=1)) if len(grp) > 1 else 0.0
        summary_rows.append(r)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(metrics_dir / "generalization_summary.csv", index=False)

    print("\n=== Generalization & Robustness Summary ===")
    for split_name in ("test", "gen_large", "gen_noisy", "real_test"):
        print(f"\n[{split_name}]")
        sub = df_sum[df_sum["split"] == split_name]
        for _, row in sub.iterrows():
            print(
                f"  {row['method']:16s} | "
                f"cut={row['cut_ratio_mean']:.4f}+/-{row['cut_ratio_std']:.4f} | "
                f"imb={row['imbalance_mean']:.4f}+/-{row['imbalance_std']:.4f} | "
                f"feas={row['feasible_mean']:.3f} | "
                f"cost={row['composite_cost_mean']:.4f} | "
                f"{row['ms_per_graph_mean']:.2f} ms/g"
            )

    print(f"\nSaved generalization results to {metrics_dir}/generalization_summary.csv")


if __name__ == "__main__":
    main()