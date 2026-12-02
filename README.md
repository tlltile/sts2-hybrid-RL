# Slay the Spire 2 Hybrid RL Agent

A reinforcement learning research project for **Ironclad, Ascension 0, Act 1** in a frozen Python-native simulator. The agent combines **frozen Combat PPO**, **candidate-aware Card PPO**, and **fixed Arm D strategy**. The project adds hybrid decision interfaces, the Card PPO representation and complete-episode learner, controlled experiments, and statistical analysis to the [upstream simulator](UPSTREAM_ATTRIBUTION.md).

Three predefined Card PPO roots cleared **10/100, 2/100 and 8/100** paired origins; Fixed and Uniform each cleared **4/100**. No paired superiority remained significant after Holm correction. All roots are retained; the finding is inconclusive.

[Reproduction guide](docs/instructor_reproduction.md) · [Main report](report/EE6885_Final_Report.pdf) · [Appendix](report/EE6885_Supplementary_Appendix.pdf) · [Architecture](docs/architecture.md) · [Experiments](docs/experiments.md)

## Quick start: recover saved statistics

From a full clone with Python 3.12:

```powershell
python -I -B tools/reproduce_statistics.py
python -I -B tools/verify_package.py
python -I -B tools/static_dependencies.py
python -I -B tools/verify_migration.py --git-baseline
```

These standard-library commands reconstruct saved statistics, verify current files and compare historical migrations. They need no models or game data. Optional NumPy resampling is `python -I -B reproduce_results.py`. See [expected outputs and execution levels](docs/instructor_reproduction.md).

## Hybrid architecture and research design

| Component | Responsibility | Contract / implementation |
|---|---|---|
| Combat PPO V1 | Tactical combat; frozen during card comparisons | 217 observations, 115 masked actions; [native adapter](sts2_env/gym_env/run_native_combat.py) |
| Candidate-aware Card PPO | Ordinary Act 1 hallway/elite card rewards | 2,810 values, 16 offer positions + Skip; [model](sts2_env/gym_env/card_ppo_model.py), [PPO](sts2_env/gym_env/card_ppo.py) |
| Fixed Arm D | Route, rest, shop, events and remaining decisions | [strategy](sts2_env/gym_env/state_aware_shop_event.py), [dispatch](sts2_env/gym_env/card_selection_controller.py) |

Card transitions span intervening native decisions. Complete episodes use terminal boss-clear/failure rewards and gamma=lambda=1. Combat and strategy stay fixed to provide a stable downstream controller for card comparisons. Compact Combat M0/M1 use a separate 482-value interface and do not replace V1.

[Architecture and rationale](docs/architecture.md) explains the simulator choice, partial observations, credit assignment and engineering lessons. [Development guidance](docs/development.md) identifies the interfaces to extend for longer-horizon or Act 2/3 studies.

## Models and reference setup

All four public models load on CPU. Their tensors and controlled inference outputs match the historical policies exactly on captured observations/masks. The public root-1 cache-mode seed-42 demonstration matched the previous two-card trace: `demo_cutoff`, floor 3, HP 53, 46 native decisions. This is not a boss clear or full-episode evaluation.

Download the four verified **inference-only** derivatives from the [v1.0.0-course-final Release](https://github.com/tlltile/sts2-hybrid-RL/releases/tag/v1.0.0-course-final) using `python -I -B tools/checkpoints.py download`. They retain exact policy parameters/buffers and compatibility metadata, with no optimizer, continuation RNG or owner ledgers. The complete historical archives remain private and unchanged. [Checkpoint delivery and formats](docs/checkpoints.md) explains identities, dual-format loading and verification. Downloads resolve the exact published tag and verify every model's size and SHA256.

[Reference setup](docs/reference_setup.md) regenerates exact Markdown and a verified typed cache from matching local game references. The cache replaces runtime C# parsing for the demonstrated path; exact Markdown remains required. Raw game source, generated references, model binaries and private ledgers are excluded from Git. A current game installation is not guaranteed to match the frozen version. Fresh complete-runtime installation and historical training reproduction remain unverified.

## Experiments and evidence

| Study | Main conclusion | Evidence |
|---|---|---|
| HP continuation | Localized reused-hallway gains; independent Act 1 transfer unestablished | [Experiment index](docs/experiments.md) |
| Compact Combat representation | M0/M1 reached a weak-encounter ceiling | [Results](docs/results.md) |
| Independent Card PPO | Inconclusive against both controls; no root selected | [Paired outcomes](reproducibility/saved_statistics/data/phase7h_paired.csv) |
| Training diagnostics | Entropy/Skip adaptation and weak critic discrimination, not convergence | [Update rows](reporting/training_updates.csv) |
| Training-origin diversity | Inconclusive opened-development comparison | [Implementation](experiments/origin_diversity/) |

See [methods and populations](docs/experiments.md), [statistical recovery](docs/reproducibility.md) and [source provenance](docs/source_provenance.md). The [semantic naming map](docs/semantic_naming.md) explains stable historical evidence names and descriptive active tests.

## Repository and contributor navigation

| Location | Contents |
|---|---|
| [sts2_env/](sts2_env/) | Simulator mechanics, observations, environments and controllers |
| [scripts/](scripts/) / [experiments/](experiments/) | Research entry points and origin-diversity protocols |
| [reproducibility/](reproducibility/) / [reporting/](reporting/) | Saved outcomes, analysis and diagnostics |
| [tools/](tools/) / [tests/](tests/) | Verification, reference setup, checkpoint delivery and tests |
| [configurations/](configurations/) / [provenance/](provenance/) | Reported settings, model/source identities and reversible migrations |
| [docs/](docs/) / [report/](report/) | Research/development guides, reports and LaTeX sources |

Start with the [three-audience guide index](docs/README.md), [repository map](docs/repository_map.md), [environment](docs/environment.md) and [validation](docs/validation.md).

## Attribution and limitations

The simulator originates from [zhiyue/sts2-rl-agent](https://github.com/zhiyue/sts2-rl-agent); Slay the Spire 2 is by Mega Crit. Combat/Compact PPO use SB3-contrib MaskablePPO and Stable-Baselines3; Card PPO uses PyTorch. [Attribution](UPSTREAM_ATTRIBUTION.md) distinguishes inherited implementation from project work. No new PPO algorithm or state-of-the-art performance is claimed.

The inherited Python simulator is used, modified, and publicly redistributed with the original author's written permission for non-commercial personal, academic, and research purposes. See [Upstream Permission](UPSTREAM_ATTRIBUTION.md#upstream-permission).

The frozen simulator can differ from later Steam releases. Sparse rewards, partial observation, repeated training origins, three fitted learners and limited independent evaluation precision constrain interpretation. No architecture ablation, causal explanation of individual card/Skip choices, convergence guarantee or Act 2/3 generalization is established. Scientific references and the individual contribution statement remain in the [report](report/README.md).
