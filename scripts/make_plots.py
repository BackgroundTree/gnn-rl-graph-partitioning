import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets import load_dataset
from src.env import GraphPartitionEnv, preprocess_graphs
from src.heuristics import greedy_partition
from src.metrics import evaluate_partition
from src.rl_models import GNNActorCritic, _pad_graph_tensors, _pad_node_feats
from src.utils import ensure_dir, get_device, load_config

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)

DISPLAY_NAMES: Dict[str, str] = {
    "greedy": "Greedy",
    "spectral": "Spectral",
    "kernighan_lin": "Kernighan-Lin",
    "gnn_unsup": "Unsup. GNN\n(Non-RL)",
    "mlp_ppo": "MLP+PPO\n(Non-GNN)",
    "gnn_ppo_sage": "GNN+PPO\n(SAGE, Ours)",
    "gnn_ppo_gat": "GNN+PPO\n(GAT)",
    "gnn_ppo_nomask": "GNN+PPO\n(No Mask)",
    "gnn_ppo_noshape": "GNN+PPO\n(No Shaping)",
}

FLAT_NAMES: Dict[str, str] = {k: v.replace("\n", " ") for k, v in DISPLAY_NAMES.items()}

COLORS: Dict[str, str] = {
    "greedy": "#7f8c8d",
    "spectral": "#95a5a6",
    "kernighan_lin": "#5d6d7e",
    "gnn_unsup": "#e67e22",
    "mlp_ppo": "#9b59b6",
    "gnn_ppo_sage": "#1f77b4",
    "gnn_ppo_gat": "#2ecc71",
    "gnn_ppo_nomask": "#e74c3c",
    "gnn_ppo_noshape": "#f1c40f",
}


def run_single_gnn_ppo(model: GNNActorCritic, pg, k: int, eps: float, lam: float, beta: float, device: torch.device):
    env = GraphPartitionEnv(
        graphs=[pg],
        num_partitions=k,
        capacity_tolerance=eps,
        lambda_balance=lam,
        capacity_penalty_beta=beta,
        use_action_mask=True,
    )
    obs, _ = env.reset(options={"graph_idx": 0})
    adj_t, adj_norm_t, mask_t, max_n = _pad_graph_tensors([pg], device)
    done = False
    info = {}
    with torch.no_grad():
        while not done:
            nf_t = _pad_node_feats([obs], max_n, device)
            cur_t = torch.tensor([obs["current_node"]], dtype=torch.long, device=device)
            pg_t = torch.tensor(obs["part_global"][None, ...], dtype=torch.float32, device=device)
            am_t = torch.tensor(obs["action_mask"][None, ...], dtype=torch.float32, device=device)
            logits, _ = model(nf_t, adj_t, adj_norm_t, mask_t, cur_t, pg_t, am_t)
            act = int(logits.argmax(dim=-1).item())
            obs, _, done, _, info = env.step(act)
    return info["assignment"], info["metrics"]


def plot_example_partition(cfg: Dict, fig_dir: Path) -> None:
    device = get_device()
    k = int(cfg["project"]["num_partitions"])
    eps = float(cfg["project"]["capacity_tolerance"])
    beta = float(cfg["project"]["capacity_penalty_beta"])
    lam = float(cfg["reward"]["lambda_balance"])
    seed0 = int(cfg["seeds"][0])

    ckpt = Path(cfg["output"]["checkpoints_dir"]) / f"gnn_ppo_sage_seed{seed0}.pt"
    if not ckpt.exists():
        return

    real_graphs = preprocess_graphs(load_dataset(Path(cfg["data"]["processed_dir"]) / "real_test.json"))
    pg = next((g for g in real_graphs if "karate" in g.name), real_graphs[0])

    model = GNNActorCritic(
        node_feat_dim=5 + k + 3,
        part_feat_dim=4,
        num_partitions=k,
        hidden_dim=int(cfg["gnn"]["hidden_dim"]),
        num_layers=int(cfg["gnn"]["num_layers"]),
        conv_type="sage",
    ).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()

    g_assign = greedy_partition(pg, k, eps, lam, beta)
    g_metrics = evaluate_partition(pg.G, g_assign, k, eps, lam, beta)
    p_assign, p_metrics = run_single_gnn_ppo(model, pg, k, eps, lam, beta, device)

    pos = nx.spring_layout(pg.G, seed=42)
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    node_sizes = [80 + 45 * pg.weights[i] for i in range(pg.num_nodes)]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    panels = [
        ("Greedy Heuristic", g_assign, g_metrics),
        ("Proposed GNN+PPO (GraphSAGE)", p_assign, p_metrics),
    ]
    for ax, (title, assign, m) in zip(axes, panels):
        intra = [(u, v) for u, v in pg.G.edges() if assign[u] == assign[v]]
        cut = [(u, v) for u, v in pg.G.edges() if assign[u] != assign[v]]
        nx.draw_networkx_edges(pg.G, pos, edgelist=intra, ax=ax, edge_color="#95a5a6", alpha=0.65, width=1.1)
        nx.draw_networkx_edges(pg.G, pos, edgelist=cut, ax=ax, edge_color="#e74c3c", style="dashed", alpha=0.85, width=1.4)
        node_cols = [palette[int(assign[i]) % len(palette)] for i in range(pg.num_nodes)]
        nx.draw_networkx_nodes(pg.G, pos, ax=ax, node_color=node_cols, node_size=node_sizes, edgecolors="black", linewidths=0.6)
        ax.set_title(
            f"{title}\nCut={m['cut_ratio']:.3f} | Imbalance={m['imbalance']:.3f} | Feasible={bool(m['feasible'])}",
            fontsize=10,
        )
        ax.axis("off")

    fig.suptitle(f"Qualitative 4-Way Partition Comparison on Zachary's Karate Club (Node size ~ weight; red dashed = cut edges)", y=0.98)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_example_partition.png", bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(metrics_dir: Path, fig_dir: Path) -> None:
    curve_file = metrics_dir / "training_curves.json"
    if not curve_file.exists():
        return
    with open(curve_file, "r", encoding="utf-8") as f:
        curves = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    rl_methods = ["gnn_ppo_sage", "gnn_ppo_gat", "mlp_ppo", "gnn_ppo_nomask", "gnn_ppo_noshape"]

    for m in rl_methods:
        if m not in curves or not curves[m]:
            continue
        seed_hists = list(curves[m].values())
        xs = np.array(seed_hists[0]["update"])
        costs = np.array([h["val_composite_cost"] for h in seed_hists])
        cuts = np.array([h["val_cut_ratio"] for h in seed_hists])

        c_mean, c_std = costs.mean(axis=0), costs.std(axis=0)
        axes[0].plot(xs, c_mean, label=FLAT_NAMES[m], color=COLORS[m], linewidth=2.0)
        axes[0].fill_between(xs, c_mean - c_std, c_mean + c_std, color=COLORS[m], alpha=0.14)

        k_mean, k_std = cuts.mean(axis=0), cuts.std(axis=0)
        axes[1].plot(xs, k_mean, label=FLAT_NAMES[m], color=COLORS[m], linewidth=2.0)
        axes[1].fill_between(xs, k_mean - k_std, k_mean + k_std, color=COLORS[m], alpha=0.14)

    axes[0].set_title("Validation Composite Cost (Lower is Better)")
    axes[0].set_xlabel("PPO Update Iteration")
    axes[0].set_ylabel("Composite Cost")
    axes[0].legend(loc="upper right", frameon=True)

    axes[1].set_title("Validation Edge-Cut Ratio (Lower is Better)")
    axes[1].set_xlabel("PPO Update Iteration")
    axes[1].set_ylabel("Edge-Cut Ratio")
    axes[1].legend(loc="upper right", frameon=True)

    fig.suptitle("Training Convergence Across 5 Random Seeds (Mean +/- 1 SD)", y=1.01)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_training_curves.png", bbox_inches="tight")
    plt.close(fig)


def plot_main_comparison(df_main: pd.DataFrame, fig_dir: Path) -> None:
    order = ["greedy", "spectral", "kernighan_lin", "gnn_unsup", "mlp_ppo", "gnn_ppo_sage"]
    sub = df_main[df_main["method"].isin(order)].set_index("method").loc[order].reset_index()

    metrics = [
        ("cut_ratio", "Edge-Cut Ratio (↓)"),
        ("imbalance", "Load Imbalance (↓)"),
        ("feasible", "Feasibility Rate (↑)"),
        ("composite_cost", "Composite Multi-Objective Cost (↓)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    x = np.arange(len(sub))
    labels = [DISPLAY_NAMES[m] for m in sub["method"]]
    bar_colors = [COLORS[m] for m in sub["method"]]

    for ax, (col, title) in zip(axes.flat, metrics):
        means = sub[f"{col}_mean"].values
        stds = sub[f"{col}_std"].values
        bars = ax.bar(x, means, yerr=stds, capsize=4, color=bar_colors, edgecolor="black", linewidth=0.7, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_title(title)
        for bar, val in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max(0.01, 0.02 * max(means)),
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.suptitle("Main Benchmark on Held-Out Test Split (60 Graphs, 5 Seeds, Mean +/- SD)", y=0.99)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_main_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_ablation(df_main: pd.DataFrame, fig_dir: Path) -> None:
    order = ["gnn_ppo_sage", "gnn_ppo_gat", "gnn_ppo_nomask", "gnn_ppo_noshape", "mlp_ppo"]
    sub = df_main[df_main["method"].isin(order)].set_index("method").loc[order].reset_index()

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0))
    x = np.arange(len(sub))
    labels = [DISPLAY_NAMES[m] for m in sub["method"]]
    bar_colors = [COLORS[m] for m in sub["method"]]

    for ax, (col, title) in zip(
        axes,
        [
            ("cut_ratio", "Edge-Cut Ratio (↓)"),
            ("imbalance", "Load Imbalance (↓)"),
            ("composite_cost", "Composite Cost (↓)"),
        ],
    ):
        means = sub[f"{col}_mean"].values
        stds = sub[f"{col}_std"].values
        bars = ax.bar(x, means, yerr=stds, capsize=4, color=bar_colors, edgecolor="black", linewidth=0.7, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(title)
        for bar, val in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.01, f"{val:.3f}", ha="center", fontsize=8)

    fig.suptitle("Ablation Study: Effect of GNN Encoder, Attention, Action Masking, and Reward Shaping", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_ablation.png", bbox_inches="tight")
    plt.close(fig)


def plot_pareto_sensitivity(metrics_dir: Path, fig_dir: Path) -> None:
    pareto_file = metrics_dir / "pareto_summary.csv"
    if not pareto_file.exists():
        return
    df = pd.read_csv(pareto_file)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Left: Pareto trade-off curve (Cut Ratio vs Load Imbalance)
    for m, marker in [("gnn_ppo_sage", "o"), ("gnn_unsup", "s"), ("greedy", "^")]:
        sub = df[df["method"] == m].sort_values("lambda_balance")
        axes[0].errorbar(
            sub["cut_ratio_mean"],
            sub["imbalance_mean"],
            xerr=sub["cut_ratio_std"],
            yerr=sub["imbalance_std"],
            marker=marker,
            linewidth=2.0,
            capsize=3,
            color=COLORS[m],
            label=FLAT_NAMES[m],
        )
        if m == "gnn_ppo_sage":
            for _, r in sub.iterrows():
                axes[0].annotate(
                    f"λ={r['lambda_balance']:.1f}",
                    (r["cut_ratio_mean"], r["imbalance_mean"]),
                    textcoords="offset points",
                    xytext=(6, 4),
                    fontsize=8,
                )

    axes[0].set_title("Multi-Objective Pareto Trade-off (Bottom-Left is Better)")
    axes[0].set_xlabel("Edge-Cut Ratio (↓)")
    axes[0].set_ylabel("Load Imbalance (↓)")
    axes[0].legend(frameon=True)

    # Right: Sensitivity to reward weight lambda
    sub_ours = df[df["method"] == "gnn_ppo_sage"].sort_values("lambda_balance")
    axes[1].errorbar(
        sub_ours["lambda_balance"],
        sub_ours["cut_ratio_mean"],
        yerr=sub_ours["cut_ratio_std"],
        marker="o",
        linewidth=2.0,
        capsize=3,
        color="#1f77b4",
        label="Edge-Cut Ratio (Ours)",
    )
    axes[1].errorbar(
        sub_ours["lambda_balance"],
        sub_ours["imbalance_mean"],
        yerr=sub_ours["imbalance_std"],
        marker="s",
        linewidth=2.0,
        capsize=3,
        color="#e74c3c",
        label="Load Imbalance (Ours)",
    )
    axes[1].set_title("Sensitivity of Proposed GNN+PPO to Reward Weight λ")
    axes[1].set_xlabel("Balance Weight λ (0 = Pure Cut, 1 = Pure Balance)")
    axes[1].set_ylabel("Metric Value")
    axes[1].legend(frameon=True)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_pareto_sensitivity.png", bbox_inches="tight")
    plt.close(fig)


def plot_generalization(metrics_dir: Path, fig_dir: Path) -> None:
    gen_file = metrics_dir / "generalization_summary.csv"
    if not gen_file.exists():
        return
    df = pd.read_csv(gen_file)

    splits = ["test", "gen_large", "gen_noisy", "real_test"]
    split_labels = ["Test\n(28-44 nodes)", "Large Unseen\n(72-100 nodes)", "Noisy/Rewired\n(15% edges)", "Real-World\n(SNAP + NX)"]
    methods = ["greedy", "spectral", "kernighan_lin", "gnn_unsup", "mlp_ppo", "gnn_ppo_sage"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    x = np.arange(len(splits))
    width = 0.13

    for ax, (col, title) in zip(axes, [("composite_cost", "Composite Cost Across Shifts (↓)"), ("cut_ratio", "Edge-Cut Ratio Across Shifts (↓)")]):
        for i, m in enumerate(methods):
            sub = df[(df["method"] == m) & (df["split"].isin(splits))].set_index("split").reindex(splits)
            offset = (i - (len(methods) - 1) / 2.0) * width
            ax.bar(
                x + offset,
                sub[f"{col}_mean"].values,
                width=width,
                yerr=sub[f"{col}_std"].values,
                capsize=2,
                color=COLORS[m],
                label=FLAT_NAMES[m],
                edgecolor="black",
                linewidth=0.5,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(split_labels, fontsize=8.5)
        ax.set_title(title)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.04), fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig6_generalization.png", bbox_inches="tight")
    plt.close(fig)


def export_markdown_tables(metrics_dir: Path) -> None:
    lines: List[str] = ["# Experimental Results Summary Tables\n"]

    main_file = metrics_dir / "main_summary.csv"
    if main_file.exists():
        df = pd.read_csv(main_file)
        lines.append("## Table 1: Main Benchmark & Ablation (Held-Out Test Split, 5 Seeds)\n")
        lines.append("| Method | Cut Ratio (↓) | Load Imbalance (↓) | Cap. Violation (↓) | Feasible (↑) | Composite Cost (↓) | Train Time (s) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for _, r in df.iterrows():
            lines.append(
                f"| {FLAT_NAMES.get(r['method'], r['method'])} | "
                f"{r['cut_ratio_mean']:.4f} ± {r['cut_ratio_std']:.4f} | "
                f"{r['imbalance_mean']:.4f} ± {r['imbalance_std']:.4f} | "
                f"{r['cap_violation_mean']:.4f} ± {r['cap_violation_std']:.4f} | "
                f"{r['feasible_mean']:.3f} ± {r['feasible_std']:.3f} | "
                f"{r['composite_cost_mean']:.4f} ± {r['composite_cost_std']:.4f} | "
                f"{r['train_time_sec_mean']:.1f} |"
            )
        lines.append("")

    gen_file = metrics_dir / "generalization_summary.csv"
    if gen_file.exists():
        dfg = pd.read_csv(gen_file)
        lines.append("## Table 2: Zero-Shot Generalization & Robustness (Composite Cost, Mean ± SD)\n")
        piv_m = dfg.pivot(index="method", columns="split", values="composite_cost_mean")
        piv_s = dfg.pivot(index="method", columns="split", values="composite_cost_std")
        piv_ms = dfg.pivot(index="method", columns="split", values="ms_per_graph_mean")
        splits = [s for s in ("test", "gen_large", "gen_noisy", "real_test") if s in piv_m.columns]
        header = "| Method | " + " | ".join(splits) + " | Inference (ms/graph, test) |"
        lines.append(header)
        lines.append("| :--- | " + " | ".join([":---:"] * (len(splits) + 1)) + " |")
        for m in piv_m.index:
            vals = [f"{piv_m.loc[m, s]:.4f} ± {piv_s.loc[m, s]:.4f}" for s in splits]
            ms_val = f"{piv_ms.loc[m, 'test']:.2f}" if "test" in piv_ms.columns else "-"
            lines.append(f"| {FLAT_NAMES.get(m, m)} | " + " | ".join(vals) + f" | {ms_val} |")
        lines.append("")

    pareto_file = metrics_dir / "pareto_summary.csv"
    if pareto_file.exists():
        dfp = pd.read_csv(pareto_file)
        lines.append("## Table 3: Multi-Objective Reward-Weight Sensitivity (Proposed GNN+PPO)\n")
        lines.append("| λ (Balance Weight) | Cut Ratio (↓) | Load Imbalance (↓) | Feasible (↑) | Composite Cost (↓) |")
        lines.append("| :---: | :---: | :---: | :---: | :---: |")
        sub = dfp[dfp["method"] == "gnn_ppo_sage"].sort_values("lambda_balance")
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['lambda_balance']:.1f} | "
                f"{r['cut_ratio_mean']:.4f} ± {r['cut_ratio_std']:.4f} | "
                f"{r['imbalance_mean']:.4f} ± {r['imbalance_std']:.4f} | "
                f"{r['feasible_mean']:.3f} ± {r['feasible_std']:.3f} | "
                f"{r['composite_cost_mean']:.4f} ± {r['composite_cost_std']:.4f} |"
            )

    (metrics_dir / "summary_tables.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all report figures and Markdown summary tables.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    metrics_dir = Path(cfg["output"]["metrics_dir"])
    fig_dir = ensure_dir(cfg["output"]["figures_dir"])

    df_main = pd.read_csv(metrics_dir / "main_summary.csv")
    plot_example_partition(cfg, fig_dir)
    plot_training_curves(metrics_dir, fig_dir)
    plot_main_comparison(df_main, fig_dir)
    plot_ablation(df_main, fig_dir)
    plot_pareto_sensitivity(metrics_dir, fig_dir)
    plot_generalization(metrics_dir, fig_dir)
    export_markdown_tables(metrics_dir)

    print(f"Generated all figures in {fig_dir}/ and summary tables in {metrics_dir}/summary_tables.md")


if __name__ == "__main__":
    main()