# Multi-Objective Graph Partitioning Using GNN + PPO (`gnn-rl-graph-partitioning`)

- **Course:** AID 413 — New Trends in AI
- **Instructor:** Prof. Ahmed Bayoumi
- **Student:** Hesham Mahmoud (ID: 320230118)
- **Selected Topic:** Project 3 — Multi-Objective Graph Partitioning Using GNN + RL

---

## Overview

This repository implements a reproducible experimental framework for multi-objective, capacity-constrained $k$-way graph partitioning ($K = 4$, capacity tolerance $\varepsilon = 0.15$) combining a permutation-equivariant Graph Neural Network encoder (batched native PyTorch GraphSAGE and 4-head GAT) with Proximal Policy Optimization (PPO), hard feasibility action masking, and potential-based dense reward shaping.

All models are evaluated over 5 independent random seeds (`42`, `123`, `456`, `789`, `1024`) across strictly separated synthetic splits (Stochastic Block Model, Barabási–Albert, Erdős–Rényi), zero-shot larger graphs (72–100 nodes), structurally perturbed graphs (15% edge rewiring + weight noise), and real-world networks (Zachary's Karate Club, Les Misérables, and Stanford SNAP ego-Facebook BFS subgraphs).

---

## Repository Structure

- `configs/default.yaml` — Master experiment configuration (hyperparameters, seeds, reward weights).
- `src/datasets.py` — Deterministic synthetic graph generators, perturbation routines, NetworkX/SNAP loaders, and 5 scale-invariant static node features.
- `src/metrics.py` — Independent multi-objective metrics (`cut_ratio`, `imbalance`, `cap_violation`, `feasible`, `composite_cost`).
- `src/env.py` — Custom Gymnasium sequential BFS-ordered node-to-partition environment with hard capacity masking and dense step shaping.
- `src/heuristics.py` — Classical baselines: Greedy, Spectral Clustering, and Recursive Kernighan–Lin.
- `src/gnn_unsup.py` — Non-RL GNN baseline (2-layer GraphSAGE + BFS anchor features trained with differentiable cut + balance loss).
- `src/rl_models.py` — Proposed GNN+PPO (GraphSAGE), GAT ablation, and non-GNN RL baseline (MLP+PPO).
- `src/utils.py` — Deterministic seeding, CUDA hardware logger, JSON helpers, and synchronized wall-clock timer.
- `scripts/prepare_data.py` — Generates all 6 dataset splits into `data/processed/` and auto-fetches SNAP ego-Facebook into `data/raw/`.
- `scripts/run_experiments.py` — Runs all 5-seed baselines, ablations, and the 5-point Pareto $\lambda$ sweep; saves checkpoints and CSVs.
- `scripts/eval_generalization.py` — Evaluates all saved checkpoints zero-shot on `test`, `gen_large`, `gen_noisy`, and `real_test` with latency benchmarks.
- `scripts/make_plots.py` — Generates all 6 report figures (`results/figures/`) and `results/metrics/summary_tables.md`.

---

## Tested Hardware & Software Environment

- **OS:** Windows 10
- **CPU:** AMD Ryzen (12 logical threads)
- **GPU:** NVIDIA GeForce RTX 3060 (12.0 GB VRAM, CUDA 12.8)
- **Python / PyTorch:** Python 3.12.6, PyTorch 2.11.0+cu128
- **GNN Backend:** Native PyTorch batched GraphSAGE / GAT (eliminates `torch.jit.script` incompatibilities with modern CUDA PyTorch builds)

---

## Installation & Exact Reproduction Commands

1. **Create and activate a virtual environment:**
   - **PowerShell:**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **Bash:**
     ```bash
     python3 -m venv .venv && source .venv/bin/activate
     ```

2. **Install CUDA-enabled PyTorch first** (required so `pip` does not install a CPU-only wheel):
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu128
   ```

3. **Install remaining dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Prepare datasets** (auto-downloads SNAP ego-Facebook ~200 KB):
   ```bash
   python scripts/prepare_data.py
   ```

5. **Run all 5-seed benchmarks, ablations, and $\lambda$ sensitivity sweep** (~5 minutes on RTX 3060):
   ```bash
   python scripts/run_experiments.py
   ```

6. **Run zero-shot generalization, robustness, and latency evaluations:**
   ```bash
   python scripts/eval_generalization.py
   ```

7. **Generate all figures and summary tables:**
   ```bash
   python scripts/make_plots.py
   ```

---

## Principal Results Summary (Held-Out Test Split, 60 Graphs, 5 Seeds, $\lambda = 0.5$)

| Method | Cut Ratio ($\downarrow$) | Load Imbalance ($\downarrow$) | Feasible ($\uparrow$) | Composite Cost ($\downarrow$) | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Greedy (Heuristic) | $0.7089 \pm 0.0000$ | $0.0581 \pm 0.0000$ | $1.000 \pm 0.000$ | $0.3835 \pm 0.0000$ | 0.0 |
| Spectral (Heuristic) | $0.2988 \pm 0.0014$ | $0.3967 \pm 0.0092$ | $0.270 \pm 0.007$ | $0.8954 \pm 0.0140$ | 0.0 |
| Kernighan–Lin (Heuristic) | $0.3482 \pm 0.0017$ | $0.1477 \pm 0.0045$ | $0.597 \pm 0.049$ | $0.3032 \pm 0.0059$ | 0.0 |
| Unsup. GNN (Non-RL) | $0.6499 \pm 0.0331$ | $0.6724 \pm 0.1859$ | $0.003 \pm 0.007$ | $1.9679 \pm 0.6423$ | 25.1 |
| MLP+PPO (Non-GNN RL) | $0.7585 \pm 0.0717$ | $0.0770 \pm 0.0365$ | $1.000 \pm 0.000$ | $0.4178 \pm 0.0176$ | 21.6 |
| **GNN+PPO (SAGE, Proposed)** | **$0.4331 \pm 0.0131$** | **$0.1084 \pm 0.0031$** | **$1.000 \pm 0.000$** | **$0.2708 \pm 0.0054$** | **27.0** |
| **GNN+PPO (GAT, Ablation)** | **$0.4262 \pm 0.0226$** | **$0.1079 \pm 0.0081$** | **$1.000 \pm 0.000$** | **$0.2671 \pm 0.0126$** | **31.2** |
| GNN+PPO (No Mask) | $0.6178 \pm 0.0247$ | $0.0836 \pm 0.0084$ | $0.937 \pm 0.046$ | $0.3536 \pm 0.0118$ | 26.9 |
| GNN+PPO (No Shaping) | $0.4719 \pm 0.0322$ | $0.1245 \pm 0.0061$ | $1.000 \pm 0.000$ | $0.2982 \pm 0.0189$ | 27.3 |

---

## Datasets, Licenses & Attribution

- **Stanford SNAP ego-Facebook:** [https://snap.stanford.edu/data/facebook_combined.txt.gz](https://snap.stanford.edu/data/facebook_combined.txt.gz) (Leskovec & McAuley, 2012; anonymized public academic dataset). Raw file is not committed; fetched automatically by `scripts/prepare_data.py`.
- **Built-in Real Networks:** Zachary's Karate Club (Zachary, 1977) and Les Misérables (Knuth, 1993) via NetworkX (BSD 3-Clause).
- **Open-Source Stack & AI Assistance Disclosure:** Built with PyTorch, Gymnasium, NetworkX, scikit-learn, NumPy, Pandas, Matplotlib, and PyYAML. Google Gemini assisted with code scaffolding, CUDA environment troubleshooting, and report/documentation editing; all training runs, checkpoints, and reported metrics were generated locally and unmodified on the author's RTX 3060 GPU.