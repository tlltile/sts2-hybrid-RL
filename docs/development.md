# Understand and extend the agent

Start with [architecture](architecture.md), then the [experiment index](experiments.md). Code paths are repository-relative.

| Concern | Source |
|---|---|
| Inherited mechanics and transitions | [core](../sts2_env/core/), [run](../sts2_env/run/) and content packages |
| Tactical PPO and HP continuation | [combat training](../sts2_env/gym_env/combat_training.py), [native adapter](../sts2_env/gym_env/run_native_combat.py), [HP curriculum](../sts2_env/gym_env/hp_curriculum.py) |
| Compact feature intervention | [observation](../sts2_env/gym_env/compact_mvp_observation.py), [environment](../sts2_env/gym_env/compact_mvp_env.py), [runner](../sts2_env/gym_env/compact_ppo_runner.py) |
| Card representation/model/update | [observation](../sts2_env/gym_env/card_selection_observation.py), [model](../sts2_env/gym_env/card_ppo_model.py), [PPO](../sts2_env/gym_env/card_ppo.py) |
| Card transition/reward boundaries | [decision environment](../sts2_env/gym_env/card_decision_env.py), [accounting](../sts2_env/gym_env/card_ppo_accounting.py) |
| Hybrid strategy | [card controller](../sts2_env/gym_env/card_selection_controller.py), [Arm D](../sts2_env/gym_env/state_aware_shop_event.py) |
| Diversity admission/recovery | [origin-diversity package](../experiments/origin_diversity/); historical sealed protocols retain original source hashes |
| Saved statistics | [standard-library driver](../tools/reproduce_statistics.py), [optional NumPy resampling](../reproduce_results.py), [bound evidence](../reproducibility/saved_statistics/) |

Keep Combat V1, Compact M0/M1 and Card PPO interfaces distinct. An extension to one component requires checking its observation, action mask, reward/endpoint and downstream controller contract. Do not silently replace a model because action counts coincide.

For a new study, define separate configurations, fresh permitted populations and outputs; preserve existing checkpoints and records. Historical final/development panels are not recipes for tuning or model selection. The existing source-level tests include both pure fixtures and live dependencies; do not treat the full test suite as a statistics command.

The relocated package has deterministic non-gameplay interface tests:

    python -I -B tests/test_experiment_navigation.py

It checks lazy imports, module identity, pure exposure-index fixtures and packaging discovery, without policies, native environments or RNG allocations. It does not establish full-agent runtime equivalence.

Live training/inference requires [external inputs](external_inputs.md), [checkpoint interfaces](checkpoints.md) and a matching [environment](environment.md). No verified end-to-end execution recipe is available from the public materials alone.
