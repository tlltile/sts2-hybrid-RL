# Slay the Spire 2 Hybrid RL Agent — proposed course submission

ELEN E6885 individual project. Ironclad, Ascension 0, Act 1; genuine living boss defeat is the endpoint.

This candidate contains the **complete retained sts2_env Python package**, all 64 research scripts, Phase 8 orchestration, configuration/schema files, and the source test collection in their original directory structure. It is not limited to the previously published six-file subset. The algorithms were not rewritten to manufacture a runnable demo.

## Verified Quick Start: saved statistics

From this repository with Python 3.12 (no game, GPU, NumPy or simulator installation required):

    python -I -B tools/reproduce_statistics.py
    python -I -B tools/verify_package.py
    python -I -B tools/static_dependencies.py

The first command verifies the derived evidence manifest and recovers HP results, card rates/Wilson intervals, paired McNemar/Holm tests, diversity and all-root training diagnostics. Phase 7H conditional intervals are explicitly retained estimates in this standard-library workflow. See [RESULTS](RESULTS.md) and [reproduction boundaries](REPRODUCIBILITY.md).

## Support tiers

| Tier | Status |
|---|---|
| 1 — inspectable implementation | Full package/scripts, Phase 8 code, schemas and tests included; Python syntax and local import-module existence checked statically. |
| 2 — executable saved statistics | Verified on the staged bytes and a fresh Git tree/archive/checkout. No simulator or policy is imported. |
| 3 — hybrid inference/training | Prepared source and launcher; **NOT verified or advertised as runnable in this phase**. Weights, exact authorized reference inputs, installed runtime, permissions and separate execution checks are required. |

The full-source candidate contains inherited and modified upstream material whose public redistribution scope is unresolved. **Do not publish this directory merely because statistical checks pass.** Read [SUBMISSION_READINESS](SUBMISSION_READINESS.md) and [UPSTREAM_ATTRIBUTION](UPSTREAM_ATTRIBUTION.md).

## Architecture and student contribution

Frozen Combat V1 owns tactical decisions, learned Card PPO owns eligible ordinary Act 1 hallway/elite reward picks, and fixed Arm D owns other strategy. Native simulator steps connect these decision boundaries. The student's research work includes hybrid integration, the candidate-aware Card PPO architecture and complete-episode credit implementation, controlled combat/compact/diversity studies, and paired statistical/behavioral analysis. Inherited simulator infrastructure and existing SB3-contrib optimization are credited separately.

## What to inspect

- [Contracts and architecture](CONTRACTS.md): frozen Combat V1, learned Card PPO, fixed Arm D strategy and variable-duration native stepping.
- [Per-file source inventory](SOURCE_INCLUSION_MANIFEST.md) and [machine-readable inventory](provenance/source_inventory.json).
- [Environment](ENVIRONMENT.md), [checkpoint availability](CHECKPOINTS.md), [withheld material](WITHHELD_CONTENT.md).
- [Frozen Revision 3 PDF](report/EE6885_Final_Report_Revision3.pdf), [unchanged report sources](report/main.tex), and [report package notes](report/README.md).
- [Validation](STAGING_VALIDATION.md) and [future upload procedure](UPLOAD_PROCEDURE.md).

## Frozen results

Card PPO roots cleared 10/100, 2/100 and 8/100 versus Fixed 4/100 and Uniform 4/100. No paired superiority was established after Holm correction; no best root is selected. Mixed HP improved reused hallway validation locally; Compact M0/M1 reached a weak-task ceiling; the opened-development diversity ablation remained inconclusive.

Slay the Spire 2 is developed by Mega Crit. The simulator originates from [zhiyue/sts2-rl-agent](https://github.com/zhiyue/sts2-rl-agent), cached base 5d874e855ae1d0550d5c30416fadd7dbb0d133b7. SB3-contrib supplies MaskablePPO; the project Card PPO learner is PyTorch code. No new PPO algorithm, current Steam fidelity or public redistribution entitlement is claimed.

## Research foundations

The six works cited in frozen Revision 3 are:

- Sutton and Barto (2018), *Reinforcement Learning: An Introduction*.
- Schulman et al. (2017), *Proximal Policy Optimization Algorithms*.
- Schulman et al. (2015 arXiv version), *High-Dimensional Continuous Control Using Generalized Advantage Estimation*.
- Huang and Ontanon (2022), *A Closer Look at Invalid Action Masking in Policy Gradient Algorithms*.
- Bengio et al. (2009), *Curriculum Learning*.
- Zaheer et al. (2017), *Deep Sets*.

See the unchanged [report bibliography](report/example_paper.bib) for full metadata. Shared processing/pooling is conceptual background; the project does not claim an exact Deep Sets implementation or demonstrated architectural superiority.
