# Slay the Spire 2 Hybrid RL Agent

A modular reinforcement learning research project for Ironclad, Ascension 0, Act 1 in a frozen Python-native Slay the Spire 2 simulator. Genuine living boss defeat is the endpoint. The contribution is task-specific implementation, hybrid integration and controlled empirical analysis using established PPO methods.

## Workflow A: reproduce saved statistics

From the repository root with Python 3.12:

    python -I -B tools/reproduce_statistics.py
    python -I -B tools/verify_package.py
    python -I -B tools/static_dependencies.py

These standard-library commands verify evidence bytes, reconstruct supported statistics and inspect Python syntax/import paths. They do not run gameplay, load checkpoints or reproduce training. Conditional bootstrap estimates retained by this workflow are labeled explicitly; [reproducibility](docs/reproducibility.md) explains the optional NumPy recomputation.

## Workflow B: understand and extend the agent

Simulator transitions connect three decision owners:

| Component | Implementation | Responsibility |
|---|---|---|
| Combat PPO V1 | [native combat adapter](sts2_env/gym_env/run_native_combat.py), [training](scripts/train_combat.py) | Frozen 217-value tactical policy; 115 masked actions |
| Candidate-aware Card PPO | [model](sts2_env/gym_env/card_ppo_model.py), [collector/PPO](sts2_env/gym_env/card_ppo.py), [controller](sts2_env/gym_env/card_selection_controller.py) | Eligible ordinary Act 1 hallway/elite card rewards; shared candidate scoring and separate Skip |
| Strategic controller | [Arm D](sts2_env/gym_env/state_aware_shop_event.py), [dispatch](sts2_env/gym_env/matched_strategy_evaluation_v2.py) | Route, rest, shop, event and other strategic choices |
| Evaluation | [card case collection](sts2_env/gym_env/card_training_evaluation.py), [experiment index](docs/experiments.md) | Separate historical protocols and saved-result analysis |

A card transition can cover many native decisions. Complete-episode collection gives terminal Monte Carlo targets with gamma=lambda=1. Compact Combat M0/M1 are separate 482-value experimental policies; they do not replace V1 in the hybrid.

Start with [architecture and contracts](docs/architecture.md), then [experiment navigation](docs/experiments.md) and [extension guidance](docs/development.md). The [origin-diversity package](experiments/origin_diversity/) physically groups the contracts, training/evaluation orchestration, admission and recovery implementations.

Source inspection and saved-statistics reproduction are supported. Fresh-install training/inference is **unverified**: public checkpoint binaries, exact external references and some historical protocol inputs are absent. See [environment](docs/environment.md), [checkpoint interfaces](docs/checkpoints.md) and [external inputs](docs/external_inputs.md). No live-agent quick start is claimed.

## Research findings

Card PPO's three predefined roots cleared **10/100, 2/100 and 8/100**; Fixed and Uniform each cleared **4/100**. No statistically significant paired improvement remained after Holm correction. All roots are retained; no best root is selected.

Mixed HP produced localized improvements on reused hallway cases with regressions and no established independent Act 1 transfer. Compact M0/M1 reached a near-ceiling task. Card entropy/Skip changes support adaptation, not convergence; critic explained variance remained near zero. See [results](docs/results.md).

## Reports

- [Final Report](report/EE6885_Final_Report.pdf): primary course report, five pages including References and Member Contributions.
- [Supplementary Appendix](report/EE6885_Supplementary_Appendix.pdf): two-page supporting document, Appendices A-E.
- [Report source and archive notes](report/README.md).

The editable LaTeX manuscripts are maintained in Overleaf. This repository provides the research implementation, experimental evidence, reproducibility documentation, and archived PDF reports.

## Repository map

| Directory | Purpose |
|---|---|
| [sts2_env/](sts2_env/) | Inherited simulator and project-specific RL, observations, rewards and strategy |
| [experiments/](experiments/) | Descriptive experiment navigation and semantic interfaces |
| [scripts/](scripts/), [experiments/origin_diversity/](experiments/origin_diversity/) | Research entry points and origin-diversity implementations |
| [configurations/](configurations/), [tests/](tests/) | Reporting contracts and source tests |
| [tools/](tools/), [reproducibility/](reproducibility/), [reporting/](reporting/) | Stable reproduction commands and hash-pinned saved evidence |
| [docs/](docs/) | Method, environment, reproduction and provenance guides |
| [provenance/](provenance/), [report/](report/) | Source lineage, inventories and academic artifacts |

For a detailed overview of the codebase and experiment implementations, see the [Repository Map](docs/repository_map.md) and [Experiment Index](docs/experiments.md). Historical experiment identifiers are preserved in the research evidence for traceability. Scientific evidence keeps its original protocol keys.

## Attribution and limitations

The simulator originates from [zhiyue/sts2-rl-agent](https://github.com/zhiyue/sts2-rl-agent), whose stated purpose is research and education. I contacted the original author by email. Combat/Compact PPO use SB3-contrib MaskablePPO; Card PPO uses PyTorch. Thanks to Mega Crit and its community modding support. See the preserved [attribution and acknowledgments](UPSTREAM_ATTRIBUTION.md).

Sparse delayed rewards, partial observation, repeated origins, only three Card PPO roots and limited evaluation precision constrain interpretation. Fatal combat histories are incomplete; no candidate-architecture ablation, controlled hyperparameter sweep or causal effect of individual card/Skip choices was established. The experiments were conducted using a frozen version of the Python-native *Slay the Spire 2* simulator. This environment was not updated to follow subsequent Steam releases, so its game mechanics, card balance, and other gameplay details may differ from the latest official version. Research foundations and citations remain in the [report bibliography](report/example_paper.bib).
