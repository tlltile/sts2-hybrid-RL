# Slay the Spire 2 Hybrid RL Agent

## Project Overview

An ELEN E6885 research project implementing and evaluating a modular hybrid reinforcement learning agent in a frozen Python-native Slay the Spire 2 simulator. The study covers Ironclad, Ascension 0, Act 1, with genuine living boss defeat as the endpoint.

## Architecture

Frozen Combat V1 handles tactical combat (217 observation values, 115 masked actions). Candidate-aware Card PPO handles eligible ordinary single-pick Act 1 hallway/elite card rewards. Fixed Arm D handles route, rest, shop, event and other strategic decisions. Native simulator transitions connect these boundaries.

Card PPO uses public run/deck/relic context, shared candidate scoring and a separate learned Skip decision. A transition can span multiple native actions. Complete-episode collection assigns terminal Monte Carlo targets with gamma=lambda=1. Compact M0/M1 use a separate 482-value representation and do not replace Combat V1. See [contracts](CONTRACTS.md).

## Research Contributions

- Modular integration with separate combat, card-reward and strategy responsibilities.
- Task-specific Card PPO representation, PyTorch learner, complete-episode collection and terminal-credit accounting.
- Controlled Combat PPO, HP continuation, Compact Combat and training-origin diversity experiments.
- Independent paired evaluation, diagnostics and evidence-grounded analysis of inconclusive findings.

Combat/Compact PPO use established SB3-contrib MaskablePPO. No new PPO optimization algorithm or proven architectural superiority is claimed.

## Experimental Results

Card PPO's three predefined roots cleared **10/100, 2/100 and 8/100** runs; Fixed and Uniform each cleared **4/100**. No statistically significant paired improvement remained after Holm correction. All roots are retained; no best root is selected.

Mixed HP showed localized gains on reused hallway validation cases, with encounter regressions and no demonstrated independent Act 1 transfer. Compact M0/M1 reached a near-ceiling task; equal performance does not establish general irrelevance of build features. Card entropy and Skip frequencies changed, while critic explained variance remained near zero: adaptation, not convergence. See [results](RESULTS.md).

## Reproducibility and Quick Start

From the repository root with Python 3.12:

    python -I -B tools/reproduce_statistics.py
    python -I -B tools/verify_package.py
    python -I -B tools/static_dependencies.py

These commands use only the standard library. No game, GPU, simulator installation or checkpoint is needed. Evidence integrity remains enabled.

| Tier | Support |
|---|---|
| 1: source inspection | Complete package, scripts, configurations and tests; static checks do not establish runtime compatibility. |
| 2: saved statistics | Independently executable reconstruction; retained conditional estimates are explicitly labeled. |
| 3: live inference/training | Unverified on a fresh installation; public weights and required external reference inputs are absent. |

See [reproducibility](REPRODUCIBILITY.md), [environment](ENVIRONMENT.md), [checkpoints](CHECKPOINTS.md) and [validation](VALIDATION.md).

## Project Structure

| Path | Contents |
|---|---|
| [sts2_env/](sts2_env/) | Simulator infrastructure and project-specific RL/strategy integration |
| [scripts/](scripts/), [phase8/](phase8/) | Training, experimental protocols and orchestration |
| [configurations/](configurations/), [tests/](tests/) | Reporting contracts and source tests |
| [tools/](tools/), [release/](release/), [reporting/](reporting/) | Non-gameplay reproduction and selected evidence |
| [provenance/](provenance/) | Source lineage and publication inventory |
| [report/](report/) | Frozen Revision 3 manuscript, figures and bibliography |

See the [source inclusion guide](SOURCE_INCLUSION_MANIFEST.md).

## Final Report

The [Final Report](report/EE6885_Final_Report.pdf) is the primary course report: the finalized Overleaf PDF, with five pages total and no embedded appendices. The condensed Supplementary Appendix, containing supporting experimental details, is pending. Source code and saved-statistics reproduction are available elsewhere in this repository. See [report archive notes](report/README.md). Research results and conclusions remain frozen.

Overleaf is the authoritative editable source; GitHub archives report deliveries. CourseWorks remains the intended formal submission destination, subject to the assignment instructions.

The report builds on Sutton and Barto (2018), PPO, GAE, invalid-action masking, curriculum learning and Deep Sets. Full metadata is in the [bibliography](report/example_paper.bib). Shared scoring/pooling is conceptual background, not an exact Deep Sets implementation.

## Upstream Attribution and Acknowledgments

The simulator and environment originate from [zhiyue/sts2-rl-agent](https://github.com/zhiyue/sts2-rl-agent), whose stated purpose is research and education. I contacted the original author by email regarding this project's use and extensions. Combat PPO uses SB3-contrib; Card PPO uses PyTorch.

Thanks to Mega Crit for Slay the Spire 2 and support for community modding, including [Steam Workshop](https://steamcommunity.com/workshop/about/?appid=2868840&l=english). See [attribution and acknowledgments](UPSTREAM_ATTRIBUTION.md).

## Limitations

Results concern the retained simulator/version scope, not verified fidelity to the current Steam release. Sparse delayed feedback, partial observation, repeated origins, three independent Card PPO roots and limited evaluation precision constrain interpretation. Fatal combat histories are incomplete. No controlled hyperparameter sweep, candidate-architecture ablation or causal effect of individual card/Skip choices was established.

Saved-statistics reproduction is independent of gameplay. Checkpoints, external reference corpora and private origin ledgers are not bundled; fresh-install training/inference remains unverified. See [excluded content](WITHHELD_CONTENT.md).
