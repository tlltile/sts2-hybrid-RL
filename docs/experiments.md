# Experimental Studies and Evidence

All paths below are repository-relative. The stable saved-statistics command for every row is:

    python -I -B tools/reproduce_statistics.py

It reads retained outcomes only. Implementations and historical configurations are inspectable; missing protocol inputs and checkpoints prevent an independently verified full rerun.

| Study / question | Implementation | Configuration / contract | Available evidence | Report |
|---|---|---|---|---|
| HP continuation: does mixed initial HP improve tactical validation? | [trainer](../scripts/train_combat_hp.py), [orchestration](../scripts/overnight_hp_training.py), [curriculum](../sts2_env/gym_env/hp_curriculum.py) | [reported contracts](../configurations/reported_training_contracts.json), configuration helpers in trainer | [root totals](../reproducibility/saved_statistics/data/hp_per_seed.csv), [paired HP rows](../reproducibility/saved_statistics/data/hp_paired_by_hp.csv) | Main 3.2/4.2; Supplement A/C |
| Compact Combat: does build context discriminate on the matched weak-encounter task? | [runner](../sts2_env/gym_env/compact_ppo_runner.py), [observation](../sts2_env/gym_env/compact_mvp_observation.py), [entry point](../scripts/compact_ppo.py) | [protocol](../sts2_env/gym_env/compact_ppo_protocol.py); reported contracts | [panels](../reproducibility/saved_statistics/data/phase6r_panels.csv), [learning](../reproducibility/saved_statistics/data/phase6r_learning.csv) | Main 4.2; Supplement A/C |
| Card-policy learning: how did all three learners adapt? | [Card PPO](../sts2_env/gym_env/card_ppo.py), [model](../sts2_env/gym_env/card_ppo_model.py), [trainer](../scripts/train_card_ppo.py), [accounting](../sts2_env/gym_env/card_ppo_accounting.py) | PPOConfig / ModelConfig in those modules; [schema](../sts2_env/gym_env/schemas/selection_v2_1.json) | [32-update diagnostics](../reporting/training_updates.csv), [summary](../reporting/training_summary.json), [final critic](../reporting/final_values.csv) | Main 3.3-3.4/4.5/Fig. 2; Supplement A/B |
| Independent card assessment: paired improvement over Fixed/Uniform? | [case collector](../sts2_env/gym_env/card_training_evaluation.py), [assessment orchestration](../scripts/card_reliability.py) | Predefined three roots, update 32; reported contracts; historical role contracts remain in source | [arm outcomes](../reproducibility/saved_statistics/data/phase7h_arms.csv), [paired tests](../reproducibility/saved_statistics/data/phase7h_paired.csv), [anonymous vectors](../reproducibility/saved_statistics/data/phase7h_clear_vectors.json), [conditional estimates](../reproducibility/saved_statistics/data/phase7h_root_mean_sensitivity.csv) | Main 4.3; Supplement C/D |
| Origin diversity: does broader exposure change opened-development performance at equal budget? | [semantic interface](../experiments/origin_diversity/), canonical [contracts](../experiments/origin_diversity/contracts.py), [training](../experiments/origin_diversity/training.py), [recovery](../experiments/origin_diversity/recovery.py), [evaluation](../experiments/origin_diversity/evaluation.py) | Source-bound Sparse64/Sparse128 contracts; original owner/protocol inputs not public | [root metrics](../reproducibility/saved_statistics/data/phase8_root_metrics.csv), [conditions](../reproducibility/saved_statistics/data/phase8_condition_metrics.csv), [paired update 32](../reproducibility/saved_statistics/data/phase8_update32_paired.csv), [joint histogram](../reproducibility/saved_statistics/data/phase8_joint_histogram.json) | Main 4.4; Supplement C |

## Interpretation and Evidence Identifiers

HP findings are localized reused-validation gains, not demonstrated independent transfer. Compact M0/M1 equality does not establish feature irrelevance. Card and diversity findings remain inconclusive. Training diagnostics are adaptation evidence, not held-out performance or convergence.

The evidence identifiers phase6r (compact study), phase7g (card training diagnostics), phase7h (independent assessment) and phase8 (origin diversity) remain unchanged. Other compact protocol labels refer to distinct preparation/version steps, not interchangeable studies. No experiment panel is a reusable tuning recipe.

The standard-library command retains the conditional card bootstrap interval rows. Optional [NumPy analysis](../reproduce_results.py) recomputes the original saved-outcome resamples. See [statistical scope](reproducibility.md) and [full results](results.md).
