import argparse
import sys
import time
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
from src.gnn_unsup import evaluate_unsupervised_gnn, train_unsupervised_gnn
from src.heuristics import evaluate_heuristic_on_split
from src.rl_models import GNNActorCritic, MLPActorCritic, evaluate_rl_policy, train_ppo
from src.utils import ensure_dir, get_device, get_hardware_info, load_config, save_json, set_seed


def summarize_records(records: List[Dict[str, float]]) -> Dict[str, float]:
    keys = ["cut_ratio", "imbalance", "cap_violation", "feasible", "empty_partitions", "composite_cost"]
    return {k: float(np.mean([r[k] for r in records])) for k in keys}


def aggregate_by_method(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    metric_cols = [
        "cut_ratio",
        "imbalance",
        "cap_violation",
        "feasible",
        "composite_cost",
        "train_time_sec",
        "eval_time_sec",
    ]
    present = [c for c in metric_cols if c in df.columns]
    rows = []
    for keys, grp in df.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: Dict[str, Any] = {col: val for col, val in zip(group_cols, keys)}
        row["num_seeds"] = len(grp)
        for col in present:
            row[f"{col}_mean"] = float(grp[col].mean())
            row[f"{col}_std"] = float(grp[col].std(ddof=1)) if len(grp) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-seed benchmarks, ablations, and Pareto lambda sweep.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    parser.add_argument("--skip-sweep", action="store_true", help="Skip lambda sensitivity sweep")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device(prefer_cuda=not args.cpu)
    print(f"Running experiments on device: {device}")

    k = int(cfg["project"]["num_partitions"])
    eps = float(cfg["project"]["capacity_tolerance"])
    beta = float(cfg["project"]["capacity_penalty_beta"])
    lam_default = float(cfg["reward"]["lambda_balance"])
    shaping_default = float(cfg["reward"]["step_shaping_weight"])
    seeds = [int(s) for s in cfg["seeds"]]

    proc_dir = Path(cfg["data"]["processed_dir"])
    ckpt_dir = ensure_dir(cfg["output"]["checkpoints_dir"])
    metrics_dir = ensure_dir(cfg["output"]["metrics_dir"])
    save_json(get_hardware_info(), metrics_dir / "system_info.json")

    train_graphs = preprocess_graphs(load_dataset(proc_dir / "train.json"))
    val_graphs = preprocess_graphs(load_dataset(proc_dir / "val.json"))
    test_graphs = preprocess_graphs(load_dataset(proc_dir / "test.json"))
    print(f"Loaded splits | train={len(train_graphs)}, val={len(val_graphs)}, test={len(test_graphs)}")

    gnn_cfg = cfg["gnn"]
    rl_cfg = cfg["rl"]
    unsup_cfg = cfg["gnn_unsup"]

    node_feat_dim = 5 + k + 3
    part_feat_dim = 4

    main_rows: List[Dict[str, Any]] = []
    training_curves: Dict[str, Dict[str, Any]] = {}
    t_all_start = time.perf_counter()

    # ------------------------------------------------------------------
    # 1. Classical / Heuristic Baselines (5 seeds)
    # ------------------------------------------------------------------
    print("\n=== [1/4] Classical Heuristic Baselines ===")
    for method in ("greedy", "spectral", "kernighan_lin"):
        for seed in seeds:
            set_seed(seed)
            test_res, eval_sec = evaluate_heuristic_on_split(
                method=method,
                graphs=test_graphs,
                num_partitions=k,
                capacity_tolerance=eps,
                lambda_balance=lam_default,
                capacity_penalty_beta=beta,
                seed=seed,
            )
            agg = summarize_records(test_res)
            main_rows.append(
                {
                    "method": method,
                    "category": "heuristic",
                    "seed": seed,
                    "lambda_balance": lam_default,
                    **agg,
                    "train_time_sec": 0.0,
                    "eval_time_sec": eval_sec,
                }
            )
        df_m = pd.DataFrame([r for r in main_rows if r["method"] == method])
        print(
            f"  {method:16s} | cut={df_m['cut_ratio'].mean():.4f}+/-{df_m['cut_ratio'].std():.4f} | "
            f"imb={df_m['imbalance'].mean():.4f}+/-{df_m['imbalance'].std():.4f} | "
            f"feas={df_m['feasible'].mean():.3f} | cost={df_m['composite_cost'].mean():.4f}"
        )

    # ------------------------------------------------------------------
    # 2. Non-RL GNN Baseline (Differentiable Unsupervised GraphSAGE)
    # ------------------------------------------------------------------
    print("\n=== [2/4] Non-RL GNN Baseline (Unsupervised GraphSAGE) ===")
    training_curves["gnn_unsup"] = {}
    for seed in seeds:
        set_seed(seed)
        model, hist, train_sec = train_unsupervised_gnn(
            train_graphs=train_graphs,
            val_graphs=val_graphs,
            num_partitions=k,
            capacity_tolerance=eps,
            lambda_balance=lam_default,
            capacity_penalty_beta=beta,
            hidden_dim=int(unsup_cfg["hidden_dim"]),
            num_layers=int(unsup_cfg["num_layers"]),
            epochs=int(unsup_cfg["epochs"]),
            lr=float(unsup_cfg["lr"]),
            temperature=float(unsup_cfg["temperature"]),
            device=device,
        )
        torch.save(model.state_dict(), ckpt_dir / f"gnn_unsup_seed{seed}.pt")
        training_curves["gnn_unsup"][str(seed)] = hist

        test_res, eval_sec = evaluate_unsupervised_gnn(
            model=model,
            graphs=test_graphs,
            num_partitions=k,
            capacity_tolerance=eps,
            lambda_balance=lam_default,
            capacity_penalty_beta=beta,
            temperature=float(unsup_cfg["temperature"]),
            device=device,
        )
        agg = summarize_records(test_res)
        main_rows.append(
            {
                "method": "gnn_unsup",
                "category": "gnn_non_rl",
                "seed": seed,
                "lambda_balance": lam_default,
                **agg,
                "train_time_sec": train_sec,
                "eval_time_sec": eval_sec,
            }
        )
        print(
            f"  [seed {seed:4d}] cut={agg['cut_ratio']:.4f} | imb={agg['imbalance']:.4f} | "
            f"feas={agg['feasible']:.3f} | cost={agg['composite_cost']:.4f} | train={train_sec:.1f}s"
        )

    # ------------------------------------------------------------------
    # 3. RL Models: Non-GNN RL (MLP+PPO), Proposed GNN+PPO (SAGE), and Ablations
    # ------------------------------------------------------------------
    rl_specs = [
        {"name": "mlp_ppo", "category": "rl_non_gnn", "arch": "mlp", "mask": True, "shaping": shaping_default},
        {"name": "gnn_ppo_sage", "category": "proposed", "arch": "sage", "mask": True, "shaping": shaping_default},
        {"name": "gnn_ppo_gat", "category": "ablation", "arch": "gat", "mask": True, "shaping": shaping_default},
        {"name": "gnn_ppo_nomask", "category": "ablation", "arch": "sage", "mask": False, "shaping": shaping_default},
        {"name": "gnn_ppo_noshape", "category": "ablation", "arch": "sage", "mask": True, "shaping": 0.0},
    ]

    print("\n=== [3/4] RL Baselines, Proposed GNN+PPO, and Ablations (5 seeds each) ===")
    for spec in rl_specs:
        m_name = spec["name"]
        print(f"\n--- Running {m_name} ({spec['category']}) ---")
        training_curves[m_name] = {}

        for seed in seeds:
            set_seed(seed)
            if spec["arch"] == "mlp":
                model: torch.nn.Module = MLPActorCritic(
                    part_feat_dim=part_feat_dim,
                    num_partitions=k,
                    hidden_dim=int(gnn_cfg["hidden_dim"]),
                )
            else:
                model = GNNActorCritic(
                    node_feat_dim=node_feat_dim,
                    part_feat_dim=part_feat_dim,
                    num_partitions=k,
                    hidden_dim=int(gnn_cfg["hidden_dim"]),
                    num_layers=int(gnn_cfg["num_layers"]),
                    conv_type=spec["arch"],
                    gat_heads=int(gnn_cfg["gat_heads"]),
                )

            model, hist, train_sec = train_ppo(
                model=model,
                train_graphs=train_graphs,
                val_graphs=val_graphs,
                num_partitions=k,
                capacity_tolerance=eps,
                lambda_balance=lam_default,
                capacity_penalty_beta=beta,
                step_shaping_weight=float(spec["shaping"]),
                use_action_mask=bool(spec["mask"]),
                num_updates=int(rl_cfg["num_updates"]),
                episodes_per_update=int(rl_cfg["episodes_per_update"]),
                ppo_epochs=int(rl_cfg["ppo_epochs"]),
                minibatch_size=int(rl_cfg["minibatch_size"]),
                lr=float(rl_cfg["lr"]),
                gamma=float(rl_cfg["gamma"]),
                gae_lambda=float(rl_cfg["gae_lambda"]),
                clip_eps=float(rl_cfg["clip_eps"]),
                ent_coef=float(rl_cfg["ent_coef"]),
                vf_coef=float(rl_cfg["vf_coef"]),
                max_grad_norm=float(rl_cfg["max_grad_norm"]),
                eval_interval=int(rl_cfg["eval_interval"]),
                seed=seed,
                device=device,
            )

            torch.save(model.state_dict(), ckpt_dir / f"{m_name}_seed{seed}.pt")
            training_curves[m_name][str(seed)] = hist

            test_res, eval_sec = evaluate_rl_policy(
                model=model,
                graphs=test_graphs,
                num_partitions=k,
                capacity_tolerance=eps,
                lambda_balance=lam_default,
                capacity_penalty_beta=beta,
                use_action_mask=bool(spec["mask"]),
                device=device,
            )
            agg = summarize_records(test_res)
            main_rows.append(
                {
                    "method": m_name,
                    "category": spec["category"],
                    "seed": seed,
                    "lambda_balance": lam_default,
                    **agg,
                    "train_time_sec": train_sec,
                    "eval_time_sec": eval_sec,
                }
            )
            print(
                f"  [seed {seed:4d}] cut={agg['cut_ratio']:.4f} | imb={agg['imbalance']:.4f} | "
                f"feas={agg['feasible']:.3f} | cost={agg['composite_cost']:.4f} | train={train_sec:.1f}s"
            )

    # Save main benchmark results immediately
    df_main = pd.DataFrame(main_rows)
    df_main.to_csv(metrics_dir / "main_per_seed.csv", index=False)
    df_main_summary = aggregate_by_method(df_main, ["method", "category"])
    df_main_summary.to_csv(metrics_dir / "main_summary.csv", index=False)
    save_json(training_curves, metrics_dir / "training_curves.json")

    print("\n=== Main Benchmark Summary (Test Split, 5 Seeds) ===")
    for _, row in df_main_summary.iterrows():
        print(
            f"  {row['method']:16s} | "
            f"cut={row['cut_ratio_mean']:.4f}+/-{row['cut_ratio_std']:.4f} | "
            f"imb={row['imbalance_mean']:.4f}+/-{row['imbalance_std']:.4f} | "
            f"feas={row['feasible_mean']:.3f} | "
            f"cost={row['composite_cost_mean']:.4f}+/-{row['composite_cost_std']:.4f} | "
            f"train={row['train_time_sec_mean']:.1f}s"
        )

    # ------------------------------------------------------------------
    # 4. Multi-Objective Pareto / Reward-Weight Sensitivity Sweep
    # ------------------------------------------------------------------
    if not args.skip_sweep:
        print("\n=== [4/4] Multi-Objective Reward-Weight Sensitivity Sweep (Pareto Trade-off) ===")
        lambdas = [float(x) for x in cfg["reward"]["lambda_sweep"]]
        sweep_rows: List[Dict[str, Any]] = []

        for lam in lambdas:
            print(f"\n--- lambda_balance = {lam:.1f} ---")
            # Reuse lambda=0.5 results directly from main benchmark to avoid redundant runs
            if abs(lam - lam_default) < 1e-6:
                for m_name in ("greedy", "gnn_unsup", "gnn_ppo_sage"):
                    sub = df_main[df_main["method"] == m_name]
                    for _, r in sub.iterrows():
                        sweep_rows.append(
                            {
                                "method": m_name,
                                "lambda_balance": lam,
                                "seed": int(r["seed"]),
                                "cut_ratio": float(r["cut_ratio"]),
                                "imbalance": float(r["imbalance"]),
                                "cap_violation": float(r["cap_violation"]),
                                "feasible": float(r["feasible"]),
                                "composite_cost": float(r["composite_cost"]),
                                "train_time_sec": float(r["train_time_sec"]),
                                "eval_time_sec": float(r["eval_time_sec"]),
                            }
                        )
                print("  Reused 5-seed results from main benchmark (lambda=0.5).")
                continue

            for seed in seeds:
                # Greedy at this lambda
                set_seed(seed)
                g_res, g_eval = evaluate_heuristic_on_split(
                    method="greedy",
                    graphs=test_graphs,
                    num_partitions=k,
                    capacity_tolerance=eps,
                    lambda_balance=lam,
                    capacity_penalty_beta=beta,
                    seed=seed,
                )
                g_agg = summarize_records(g_res)
                sweep_rows.append(
                    {
                        "method": "greedy",
                        "lambda_balance": lam,
                        "seed": seed,
                        **g_agg,
                        "train_time_sec": 0.0,
                        "eval_time_sec": g_eval,
                    }
                )

                # Unsupervised GNN at this lambda
                set_seed(seed)
                u_model, _, u_train = train_unsupervised_gnn(
                    train_graphs=train_graphs,
                    val_graphs=val_graphs,
                    num_partitions=k,
                    capacity_tolerance=eps,
                    lambda_balance=lam,
                    capacity_penalty_beta=beta,
                    hidden_dim=int(unsup_cfg["hidden_dim"]),
                    num_layers=int(unsup_cfg["num_layers"]),
                    epochs=int(unsup_cfg["epochs"]),
                    lr=float(unsup_cfg["lr"]),
                    temperature=float(unsup_cfg["temperature"]),
                    device=device,
                )
                u_res, u_eval = evaluate_unsupervised_gnn(
                    model=u_model,
                    graphs=test_graphs,
                    num_partitions=k,
                    capacity_tolerance=eps,
                    lambda_balance=lam,
                    capacity_penalty_beta=beta,
                    temperature=float(unsup_cfg["temperature"]),
                    device=device,
                )
                u_agg = summarize_records(u_res)
                sweep_rows.append(
                    {
                        "method": "gnn_unsup",
                        "lambda_balance": lam,
                        "seed": seed,
                        **u_agg,
                        "train_time_sec": u_train,
                        "eval_time_sec": u_eval,
                    }
                )

                # Proposed GNN+PPO (SAGE) at this lambda
                set_seed(seed)
                rl_model = GNNActorCritic(
                    node_feat_dim=node_feat_dim,
                    part_feat_dim=part_feat_dim,
                    num_partitions=k,
                    hidden_dim=int(gnn_cfg["hidden_dim"]),
                    num_layers=int(gnn_cfg["num_layers"]),
                    conv_type="sage",
                )
                rl_model, _, rl_train = train_ppo(
                    model=rl_model,
                    train_graphs=train_graphs,
                    val_graphs=val_graphs,
                    num_partitions=k,
                    capacity_tolerance=eps,
                    lambda_balance=lam,
                    capacity_penalty_beta=beta,
                    step_shaping_weight=shaping_default,
                    use_action_mask=True,
                    num_updates=int(rl_cfg["num_updates"]),
                    episodes_per_update=int(rl_cfg["episodes_per_update"]),
                    ppo_epochs=int(rl_cfg["ppo_epochs"]),
                    minibatch_size=int(rl_cfg["minibatch_size"]),
                    lr=float(rl_cfg["lr"]),
                    gamma=float(rl_cfg["gamma"]),
                    gae_lambda=float(rl_cfg["gae_lambda"]),
                    clip_eps=float(rl_cfg["clip_eps"]),
                    ent_coef=float(rl_cfg["ent_coef"]),
                    vf_coef=float(rl_cfg["vf_coef"]),
                    max_grad_norm=float(rl_cfg["max_grad_norm"]),
                    eval_interval=int(rl_cfg["eval_interval"]),
                    seed=seed,
                    device=device,
                )
                rl_res, rl_eval = evaluate_rl_policy(
                    model=rl_model,
                    graphs=test_graphs,
                    num_partitions=k,
                    capacity_tolerance=eps,
                    lambda_balance=lam,
                    capacity_penalty_beta=beta,
                    use_action_mask=True,
                    device=device,
                )
                rl_agg = summarize_records(rl_res)
                sweep_rows.append(
                    {
                        "method": "gnn_ppo_sage",
                        "lambda_balance": lam,
                        "seed": seed,
                        **rl_agg,
                        "train_time_sec": rl_train,
                        "eval_time_sec": rl_eval,
                    }
                )
                print(
                    f"  [seed {seed:4d}] GNN+PPO cut={rl_agg['cut_ratio']:.4f}, imb={rl_agg['imbalance']:.4f} | "
                    f"Unsup cut={u_agg['cut_ratio']:.4f}, imb={u_agg['imbalance']:.4f} | "
                    f"Greedy cut={g_agg['cut_ratio']:.4f}, imb={g_agg['imbalance']:.4f}"
                )

        df_sweep = pd.DataFrame(sweep_rows)
        df_sweep.to_csv(metrics_dir / "pareto_per_seed.csv", index=False)
        df_sweep_summary = aggregate_by_method(df_sweep, ["method", "lambda_balance"])
        df_sweep_summary.to_csv(metrics_dir / "pareto_summary.csv", index=False)

    total_min = (time.perf_counter() - t_all_start) / 60.0
    print(f"\nAll experiments finished in {total_min:.2f} minutes. Results saved to {metrics_dir}/")


if __name__ == "__main__":
    main()