# Slay the Spire 2 Hybrid RL Agent

A modular reinforcement learning framework for **Ironclad (Ascension 0, Act 1)** in a Python-native simulator of *Slay the Spire 2*. To decouple tactical card play from long-horizon deck construction, the agent routes decisions across three specialized controllers: a frozen **Combat PPO** policy, a learned **candidate-aware Card PPO** policy, and a rule-based strategic controller (**Arm D**).

> **Course Project:** Columbia University ELEN E6885 (Reinforcement Learning), Fall 2026.  
> **Report & Appendix:** [`report/EE6885_Final_Report.pdf`](report/EE6885_Final_Report.pdf) ? [`report/EE6885_Supplementary_Appendix.pdf`](report/EE6885_Supplementary_Appendix.pdf)

---

## Hybrid Architecture

| Component | Decision Scope | Implementation & Interface |
| :--- | :--- | :--- |
| **Combat PPO (V1)** | Tactical turn-by-turn card & potion play (frozen during card training) | 217-dim state, 115 masked actions (`sb3-contrib` `MaskablePPO`) |
| **Card PPO** | Ordinary post-combat hallway/elite card rewards | 2,810-dim state, 16 offer slots + `Skip` (PyTorch actor?critic) |
| **Fixed Strategy (Arm D)** | Map routing, rest sites, shops, events, and non-standard rewards | Deterministic heuristic rules |

Each Card PPO transition spans a variable number of intermediate simulator steps executed by the frozen combat and strategic controllers, trained end-to-end with complete-episode terminal rewards ($\pm 1$ for Act 1 boss clear/defeat) and $\gamma = \lambda = 1$.

---

## Quick Start

### 1. One-Command Demo (Download Checkpoints, Verify Models & Run Seed 42)
From a clone of this repository with Python 3.12+:

```bash
python demo.py
```

This runs three steps automatically: downloads the four pretrained checkpoints from the GitHub Release, verifies them on CPU, and executes a reference-free seed-42 rollout with Card PPO Root 1.

### 2. Reconstruct Reported Statistics (Standard Library Only)
From a clone of this repository with Python 3.12+:

```bash
python -I -B tools/reproduce_statistics.py
python -I -B tools/verify_package.py
python -I -B tools/static_dependencies.py
```

For full NumPy bootstrap resampling of confidence intervals:

```bash
python -I -B reproduce_results.py
```

### 2. Download Pretrained Checkpoints & Run Demo
Pretrained inference checkpoints (Combat V1 and the three Card PPO roots) are hosted under the [`v1.0.0-course-final`](https://github.com/tlltile/sts2-hybrid-RL/releases/tag/v1.0.0-course-final) GitHub Release and verified via SHA256 against [`models.json`](models.json):

```bash
python -I -B tools/checkpoints.py download
```

All four checkpoints run on CPU. With matching local game card references configured (see [`docs/reference_setup.md`](docs/reference_setup.md)), running the seed-42 demonstration trace with Card PPO Root 1 reaches floor 3 (53 HP, 46 native decisions).

---

## Summary of Experimental Findings

| Study | Setup & Protocol | Key Finding |
| :--- | :--- | :--- |
| **Mixed-HP Combat Continuation** | Reused hallway grid ($20\text{ origins} \times 16\text{ encounters} \times \{80, 60, 40\}\text{ HP}$) | **+4.03 pp** mean win-rate gain over HP80 baseline (+9.69 pp at HP40), with single-encounter regressions |
| **Build-Aware Combat (M0/M1)** | 482-dim interface on weak encounters ($192$ variants/root) | Reached a **192/192** task ceiling alongside strong random/initial baselines, limiting discrimination |
| **Independent Card Selection** | 100 paired Act 1 origins across 5 arms (500 full episodes) | PPO roots cleared **10/100**, **2/100**, and **8/100** vs. **4/100** for both Fixed and Uniform controls (inconclusive after Holm correction) |
| **Training Diagnostics** | 3 scratch roots $\times$ 32 PPO updates (64 episodes/update) | Decreasing policy entropy and Skip rates indicate behavioral adaptation, while near-zero critic explained variance reflects sparse-reward credit assignment variance |
| **Origin-Diversity Ablation** | Sparse64 ($64 \times 32$) vs. Sparse128 ($128 \times 16$) at equal budget | **33/384** vs. **27/384** clears ($-1.56$ pp; 95% CI $[-4.95, +1.82]$ pp); no reliable diversity benefit observed |

Detailed experimental protocols, statistical tables, and diagnostic plots are documented in [`docs/experiments.md`](docs/experiments.md) and [`docs/results.md`](docs/results.md).

---

## Repository Structure

```text
sts2-hybrid-RL/
??? sts2_env/           # Python-native simulator, observations, Gymnasium envs & controllers
??? scripts/            # Training, evaluation, parity audits & diagnostic entry points
??? experiments/        # Training-origin diversity protocols and evaluation runners
??? reproducibility/    # Saved CSV/JSON evaluation artifacts and statistical recovery scripts
??? reporting/          # Training update logs and summary tables
??? tools/              # Checkpoint downloader, package verification & dependency checks
??? configurations/     # Frozen training configurations and release metadata
??? docs/               # Architecture, environment setup, and validation guides
??? report/             # Course final report, supplementary appendix, figures & LaTeX sources
??? tests/              # Unit and simulator parity test suite
```

---

## Attribution & Scope

* **Upstream Simulator:** The Python-native *Slay the Spire 2* simulator and base environment are adapted from [`zhiyue/sts2-rl-agent`](https://github.com/zhiyue/sts2-rl-agent) with the original author's written permission for non-commercial academic and research use (see [`UPSTREAM_ATTRIBUTION.md`](UPSTREAM_ATTRIBUTION.md)). *Slay the Spire 2* is developed by Mega Crit.
* **Project Contributions:** Hybrid decision-routing interfaces, the candidate-aware Card PPO actor?critic and complete-episode learner, controlled HP/build/diversity studies, and paired statistical evaluations.
* **Scope:** Experiments target Ironclad at Ascension 0, Act 1 within a frozen simulator snapshot and are not intended to reflect subsequent retail game patches or Act 2/3 generalization.
