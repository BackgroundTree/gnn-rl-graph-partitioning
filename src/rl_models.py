from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from src.env import GraphPartitionEnv, PreprocessedGraph
from src.utils import Timer


class BatchedSAGEConv(nn.Module):
    """Exact batched GraphSAGE mean-aggregator layer with node padding mask."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_neigh = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        neigh = torch.bmm(adj_norm, x)
        out = self.lin_self(x) + self.lin_neigh(neigh)
        return out * node_mask.unsqueeze(-1)


class BatchedGATConv(nn.Module):
    """Exact batched multi-head Graph Attention (Velickovic et al., 2018) with padding mask."""

    def __init__(self, in_dim: int, out_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        assert out_dim % num_heads == 0, "out_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, num_heads, 1, self.head_dim))
        self.att_dst = nn.Parameter(torch.empty(1, num_heads, 1, self.head_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

    def forward(self, x: torch.Tensor, adj: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        z = self.lin(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, N, D_h)

        e_src = (z * self.att_src).sum(dim=-1, keepdim=True)  # (B, H, N, 1)
        e_dst = (z * self.att_dst).sum(dim=-1, keepdim=True).transpose(-2, -1)  # (B, H, 1, N)
        e = F.leaky_relu(e_src + e_dst, negative_slope=0.2)  # (B, H, N, N)

        eye = torch.eye(n, device=x.device, dtype=adj.dtype).unsqueeze(0)
        adj_self = torch.clamp(adj + eye, max=1.0).unsqueeze(1)  # (B, 1, N, N)
        e = e.masked_fill(adj_self < 0.5, -1e9)

        alpha = F.softmax(e, dim=-1)
        out = torch.matmul(alpha, z)  # (B, H, N, D_h)
        out = out.transpose(1, 2).contiguous().view(b, n, self.num_heads * self.head_dim) + self.bias
        return out * node_mask.unsqueeze(-1)


class GNNActorCritic(nn.Module):
    """
    Proposed GNN + PPO Actor-Critic with permutation-equivariant partition scoring.
    Supports conv_type='sage' (default) and conv_type='gat' (architecture ablation).
    """

    def __init__(
        self,
        node_feat_dim: int,
        part_feat_dim: int,
        num_partitions: int = 4,
        hidden_dim: int = 64,
        num_layers: int = 2,
        conv_type: str = "sage",
        gat_heads: int = 4,
    ) -> None:
        super().__init__()
        self.k = num_partitions
        self.hidden_dim = hidden_dim
        self.conv_type = conv_type

        self.input_proj = nn.Linear(node_feat_dim, hidden_dim)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            if conv_type == "sage":
                self.convs.append(BatchedSAGEConv(hidden_dim, hidden_dim))
            elif conv_type == "gat":
                self.convs.append(BatchedGATConv(hidden_dim, hidden_dim, num_heads=gat_heads))
            else:
                raise ValueError(f"Unsupported conv_type: {conv_type}")
            self.norms.append(nn.LayerNorm(hidden_dim))

        # Per-partition actor scorer: [h_curr (D), h_graph (D), h_part (D), part_global (4), nbr_in_part (1)]
        actor_in = 3 * hidden_dim + part_feat_dim + 1
        self.actor_head = nn.Sequential(
            nn.Linear(actor_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        # Critic: [h_curr (D), h_graph (D), mean_part_global (4), max_part_global (4)]
        critic_in = 2 * hidden_dim + 2 * part_feat_dim
        self.critic_head = nn.Sequential(
            nn.Linear(critic_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        node_feats: torch.Tensor,
        adj: torch.Tensor,
        adj_norm: torch.Tensor,
        node_mask: torch.Tensor,
        current_node: torch.Tensor,
        part_global: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b = node_feats.size(0)
        mask_col = node_mask.unsqueeze(-1)
        h = F.relu(self.input_proj(node_feats)) * mask_col

        for conv, norm in zip(self.convs, self.norms):
            if self.conv_type == "sage":
                h_next = conv(h, adj_norm, node_mask)
            else:
                h_next = conv(h, adj, node_mask)
            h = F.relu(norm(h + h_next)) * mask_col

        # Current node embedding (B, D)
        batch_idx = torch.arange(b, device=node_feats.device)
        h_curr = h[batch_idx, current_node]

        # Global graph embedding (B, D)
        denom = torch.clamp(node_mask.sum(dim=1, keepdim=True), min=1.0)
        h_graph = h.sum(dim=1) / denom

        # Mean node embedding per partition (B, K, D)
        part_onehot = node_feats[:, :, 5 : 5 + self.k] * mask_col  # (B, N, K)
        part_counts = torch.clamp(part_onehot.sum(dim=1).unsqueeze(-1), min=1.0)  # (B, K, 1)
        h_part = torch.bmm(part_onehot.transpose(1, 2), h) / part_counts  # (B, K, D)

        # Fraction of current node's neighbors already assigned to each partition (B, K, 1)
        curr_adj_row = adj[batch_idx, current_node].unsqueeze(1)  # (B, 1, N)
        curr_deg = torch.clamp(curr_adj_row.sum(dim=-1, keepdim=True), min=1.0)  # (B, 1, 1)
        nbr_in_part = torch.bmm(curr_adj_row, part_onehot) / curr_deg  # (B, 1, K)
        nbr_in_part = nbr_in_part.transpose(1, 2)  # (B, K, 1)

        # Build per-partition actor input (B, K, actor_in)
        h_curr_exp = h_curr.unsqueeze(1).expand(-1, self.k, -1)
        h_graph_exp = h_graph.unsqueeze(1).expand(-1, self.k, -1)
        actor_inp = torch.cat([h_curr_exp, h_graph_exp, h_part, part_global, nbr_in_part], dim=-1)
        logits = self.actor_head(actor_inp).squeeze(-1)  # (B, K)
        logits = logits.masked_fill(action_mask < 0.5, -1e9)

        # Critic value (B,)
        part_mean = part_global.mean(dim=1)
        part_max = part_global.max(dim=1).values
        critic_inp = torch.cat([h_curr, h_graph, part_mean, part_max], dim=-1)
        value = self.critic_head(critic_inp).squeeze(-1)
        return logits, value


class MLPActorCritic(nn.Module):
    """
    Non-GNN RL baseline: identical PPO training loop and permutation-equivariant head,
    but observes only current node static features + global partition loads (no graph encoder).
    """

    def __init__(
        self,
        part_feat_dim: int,
        num_partitions: int = 4,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.k = num_partitions
        self.node_encoder = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.actor_head = nn.Sequential(
            nn.Linear(hidden_dim + part_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.critic_head = nn.Sequential(
            nn.Linear(hidden_dim + 2 * part_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        node_feats: torch.Tensor,
        adj: torch.Tensor,
        adj_norm: torch.Tensor,
        node_mask: torch.Tensor,
        current_node: torch.Tensor,
        part_global: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b = node_feats.size(0)
        batch_idx = torch.arange(b, device=node_feats.device)
        static_curr = node_feats[batch_idx, current_node, :5]  # (B, 5)
        h_curr = self.node_encoder(static_curr)  # (B, D)

        h_curr_exp = h_curr.unsqueeze(1).expand(-1, self.k, -1)
        actor_inp = torch.cat([h_curr_exp, part_global], dim=-1)
        logits = self.actor_head(actor_inp).squeeze(-1)
        logits = logits.masked_fill(action_mask < 0.5, -1e9)

        part_mean = part_global.mean(dim=1)
        part_max = part_global.max(dim=1).values
        critic_inp = torch.cat([h_curr, part_mean, part_max], dim=-1)
        value = self.critic_head(critic_inp).squeeze(-1)
        return logits, value


def _pad_graph_tensors(
    graphs: List[PreprocessedGraph],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    b = len(graphs)
    max_n = max(pg.num_nodes for pg in graphs)
    adj = np.zeros((b, max_n, max_n), dtype=np.float32)
    adj_norm = np.zeros((b, max_n, max_n), dtype=np.float32)
    node_mask = np.zeros((b, max_n), dtype=np.float32)

    for i, pg in enumerate(graphs):
        n = pg.num_nodes
        adj[i, :n, :n] = pg.adj
        adj_norm[i, :n, :n] = pg.adj_norm
        node_mask[i, :n] = 1.0

    return (
        torch.tensor(adj, device=device),
        torch.tensor(adj_norm, device=device),
        torch.tensor(node_mask, device=device),
        max_n,
    )


def _pad_node_feats(obs_list: List[Dict[str, Any]], max_n: int, device: torch.device) -> torch.Tensor:
    b = len(obs_list)
    f_dim = obs_list[0]["node_feats"].shape[1]
    arr = np.zeros((b, max_n, f_dim), dtype=np.float32)
    for i, obs in enumerate(obs_list):
        n = obs["node_feats"].shape[0]
        arr[i, :n, :] = obs["node_feats"]
    return torch.tensor(arr, device=device)


@torch.no_grad()
def evaluate_rl_policy(
    model: nn.Module,
    graphs: List[PreprocessedGraph],
    num_partitions: int = 4,
    capacity_tolerance: float = 0.15,
    lambda_balance: float = 0.5,
    capacity_penalty_beta: float = 2.0,
    use_action_mask: bool = True,
    device: torch.device = torch.device("cpu"),
) -> Tuple[List[Dict[str, float]], float]:
    """Deterministic greedy evaluation of a trained RL policy across all graphs in a split."""
    model.eval()
    envs = [
        GraphPartitionEnv(
            graphs=[pg],
            num_partitions=num_partitions,
            capacity_tolerance=capacity_tolerance,
            lambda_balance=lambda_balance,
            capacity_penalty_beta=capacity_penalty_beta,
            use_action_mask=use_action_mask,
        )
        for pg in graphs
    ]

    with Timer() as timer:
        obs_list = [env.reset(options={"graph_idx": 0})[0] for env in envs]
        done = [False] * len(envs)
        metrics_out: List[Optional[Dict[str, float]]] = [None] * len(envs)

        adj_t, adj_norm_t, mask_t, max_n = _pad_graph_tensors(graphs, device)

        while not all(done):
            active = [i for i, d in enumerate(done) if not d]
            active_obs = [obs_list[i] for i in active]
            idx_t = torch.tensor(active, dtype=torch.long, device=device)

            nf_t = _pad_node_feats(active_obs, max_n, device)
            cur_t = torch.tensor([o["current_node"] for o in active_obs], dtype=torch.long, device=device)
            pg_t = torch.tensor(np.stack([o["part_global"] for o in active_obs]), dtype=torch.float32, device=device)
            am_t = torch.tensor(np.stack([o["action_mask"] for o in active_obs]), dtype=torch.float32, device=device)

            logits, _ = model(nf_t, adj_t[idx_t], adj_norm_t[idx_t], mask_t[idx_t], cur_t, pg_t, am_t)
            actions = logits.argmax(dim=-1).cpu().numpy()

            for env_i, act in zip(active, actions):
                nxt_obs, _, terminated, truncated, info = envs[env_i].step(int(act))
                obs_list[env_i] = nxt_obs
                if terminated or truncated:
                    done[env_i] = True
                    m = dict(info["metrics"])
                    m["graph_name"] = graphs[env_i].name
                    m["family"] = graphs[env_i].family
                    metrics_out[env_i] = m

    return [m for m in metrics_out if m is not None], timer.elapsed


def train_ppo(
    model: nn.Module,
    train_graphs: List[PreprocessedGraph],
    val_graphs: List[PreprocessedGraph],
    num_partitions: int = 4,
    capacity_tolerance: float = 0.15,
    lambda_balance: float = 0.5,
    capacity_penalty_beta: float = 2.0,
    step_shaping_weight: float = 0.25,
    use_action_mask: bool = True,
    num_updates: int = 80,
    episodes_per_update: int = 16,
    ppo_epochs: int = 4,
    minibatch_size: int = 128,
    lr: float = 5e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    ent_coef: float = 0.02,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    eval_interval: int = 10,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> Tuple[nn.Module, Dict[str, List[float]], float]:
    """Vectorized batch PPO trainer with GAE and best validation checkpointing."""
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)

    history: Dict[str, List[float]] = {
        "update": [],
        "train_return": [],
        "val_composite_cost": [],
        "val_cut_ratio": [],
        "val_imbalance": [],
        "val_feasible": [],
    }
    best_val_cost = float("inf")
    best_state = None

    with Timer() as timer:
        for update in range(1, num_updates + 1):
            model.eval()
            sampled_indices = rng.integers(0, len(train_graphs), size=episodes_per_update)
            batch_graphs = [train_graphs[int(i)] for i in sampled_indices]

            envs = [
                GraphPartitionEnv(
                    graphs=[pg],
                    num_partitions=num_partitions,
                    capacity_tolerance=capacity_tolerance,
                    lambda_balance=lambda_balance,
                    capacity_penalty_beta=capacity_penalty_beta,
                    step_shaping_weight=step_shaping_weight,
                    use_action_mask=use_action_mask,
                )
                for pg in batch_graphs
            ]

            obs_list = [env.reset(options={"graph_idx": 0})[0] for env in envs]
            done = [False] * episodes_per_update
            adj_t, adj_norm_t, mask_t, max_n = _pad_graph_tensors(batch_graphs, device)

            # Per-episode trajectory storage for exact GAE calculation
            ep_records: List[List[Dict[str, Any]]] = [[] for _ in range(episodes_per_update)]

            with torch.no_grad():
                while not all(done):
                    active = [i for i, d in enumerate(done) if not d]
                    active_obs = [obs_list[i] for i in active]
                    idx_t = torch.tensor(active, dtype=torch.long, device=device)

                    nf_t = _pad_node_feats(active_obs, max_n, device)
                    cur_t = torch.tensor([o["current_node"] for o in active_obs], dtype=torch.long, device=device)
                    pg_t = torch.tensor(
                        np.stack([o["part_global"] for o in active_obs]), dtype=torch.float32, device=device
                    )
                    am_t = torch.tensor(
                        np.stack([o["action_mask"] for o in active_obs]), dtype=torch.float32, device=device
                    )

                    logits, values = model(nf_t, adj_t[idx_t], adj_norm_t[idx_t], mask_t[idx_t], cur_t, pg_t, am_t)
                    dist = Categorical(logits=logits)
                    actions = dist.sample()
                    log_probs = dist.log_prob(actions)

                    actions_np = actions.cpu().numpy()
                    log_probs_np = log_probs.cpu().numpy()
                    values_np = values.cpu().numpy()

                    for local_j, env_i in enumerate(active):
                        act = int(actions_np[local_j])
                        nxt_obs, rew, terminated, truncated, _ = envs[env_i].step(act)
                        ep_records[env_i].append(
                            {
                                "ep_idx": env_i,
                                "node_feats": nf_t[local_j].cpu(),
                                "current_node": active_obs[local_j]["current_node"],
                                "part_global": active_obs[local_j]["part_global"],
                                "action_mask": active_obs[local_j]["action_mask"],
                                "action": act,
                                "log_prob": float(log_probs_np[local_j]),
                                "value": float(values_np[local_j]),
                                "reward": float(rew),
                                "done": bool(terminated or truncated),
                            }
                        )
                        obs_list[env_i] = nxt_obs
                        if terminated or truncated:
                            done[env_i] = True

            # Compute GAE returns and advantages per episode, then flatten
            flat_ep_idx, flat_nf, flat_cur, flat_pg, flat_am = [], [], [], [], []
            flat_act, flat_logp, flat_ret, flat_adv = [], [], [], []
            ep_returns = []

            for traj in ep_records:
                ep_returns.append(sum(step["reward"] for step in traj))
                gae = 0.0
                next_val = 0.0
                advs = [0.0] * len(traj)
                rets = [0.0] * len(traj)
                for t in reversed(range(len(traj))):
                    r = traj[t]["reward"]
                    v = traj[t]["value"]
                    non_term = 0.0 if traj[t]["done"] else 1.0
                    delta = r + gamma * next_val * non_term - v
                    gae = delta + gamma * gae_lambda * non_term * gae
                    advs[t] = gae
                    rets[t] = gae + v
                    next_val = v

                for step, ret, adv in zip(traj, rets, advs):
                    flat_ep_idx.append(step["ep_idx"])
                    flat_nf.append(step["node_feats"])
                    flat_cur.append(step["current_node"])
                    flat_pg.append(step["part_global"])
                    flat_am.append(step["action_mask"])
                    flat_act.append(step["action"])
                    flat_logp.append(step["log_prob"])
                    flat_ret.append(ret)
                    flat_adv.append(adv)

            b_ep_idx = torch.tensor(flat_ep_idx, dtype=torch.long, device=device)
            b_nf = torch.stack(flat_nf, dim=0).to(device)
            b_cur = torch.tensor(flat_cur, dtype=torch.long, device=device)
            b_pg = torch.tensor(np.stack(flat_pg), dtype=torch.float32, device=device)
            b_am = torch.tensor(np.stack(flat_am), dtype=torch.float32, device=device)
            b_act = torch.tensor(flat_act, dtype=torch.long, device=device)
            b_old_logp = torch.tensor(flat_logp, dtype=torch.float32, device=device)
            b_ret = torch.tensor(flat_ret, dtype=torch.float32, device=device)
            b_adv = torch.tensor(flat_adv, dtype=torch.float32, device=device)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

            # PPO Clipped Objective Optimization
            model.train()
            num_steps = b_act.size(0)
            for _ in range(ppo_epochs):
                perm = torch.randperm(num_steps, device=device)
                for start in range(0, num_steps, minibatch_size):
                    mb = perm[start : start + minibatch_size]
                    ep_mb = b_ep_idx[mb]

                    logits, values = model(
                        b_nf[mb],
                        adj_t[ep_mb],
                        adj_norm_t[ep_mb],
                        mask_t[ep_mb],
                        b_cur[mb],
                        b_pg[mb],
                        b_am[mb],
                    )
                    dist = Categorical(logits=logits)
                    new_logp = dist.log_prob(b_act[mb])
                    entropy = dist.entropy().mean()

                    ratio = torch.exp(new_logp - b_old_logp[mb])
                    surr1 = ratio * b_adv[mb]
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv[mb]
                    policy_loss = -torch.min(surr1, surr2).mean()
                    value_loss = F.mse_loss(values, b_ret[mb])

                    loss = policy_loss + vf_coef * value_loss - ent_coef * entropy
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    optimizer.step()

            if update == 1 or update % eval_interval == 0 or update == num_updates:
                val_metrics, _ = evaluate_rl_policy(
                    model=model,
                    graphs=val_graphs,
                    num_partitions=num_partitions,
                    capacity_tolerance=capacity_tolerance,
                    lambda_balance=lambda_balance,
                    capacity_penalty_beta=capacity_penalty_beta,
                    use_action_mask=use_action_mask,
                    device=device,
                )
                mean_cost = float(np.mean([m["composite_cost"] for m in val_metrics]))
                mean_cut = float(np.mean([m["cut_ratio"] for m in val_metrics]))
                mean_imb = float(np.mean([m["imbalance"] for m in val_metrics]))
                mean_feas = float(np.mean([m["feasible"] for m in val_metrics]))

                history["update"].append(float(update))
                history["train_return"].append(float(np.mean(ep_returns)))
                history["val_composite_cost"].append(mean_cost)
                history["val_cut_ratio"].append(mean_cut)
                history["val_imbalance"].append(mean_imb)
                history["val_feasible"].append(mean_feas)

                if mean_cost < best_val_cost:
                    best_val_cost = mean_cost
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, timer.elapsed