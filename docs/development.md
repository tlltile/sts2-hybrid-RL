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

Live training/inference requires [external inputs](external_inputs.md), [checkpoint interfaces](checkpoints.md), [reference setup](reference_setup.md) and a matching [environment](environment.md). The public source alone does not supply the external inputs. [Semantic names](semantic_naming.md) locate active tests without requiring knowledge of the original chronology.

## Extending toward longer horizons and Act 2/3

Current CardDecisionEnv explicitly supports Ironclad A0 Act 1. Do not turn an Act 2/3 experiment into a continuation of the frozen Act 1 task by changing only a termination flag. Introduce a new task/support version, checkpoint schema and independent evaluation protocol, preserving the present study as a baseline.

| Change | Where to work | Compatibility/validation obligation |
|---|---|---|
| New state representation | card_selection_observation.py; combat encoders and schemas | Specify public visibility, identity vocabulary, shapes, padding and schema hash; old weights cannot silently consume new features |
| Additional action types | action_space.py; shop_event_actions.py; card menu adapter | Preserve observation/mask/token alignment; cover illegal, stale and unsupported actions |
| Longer-horizon objective | act1_env.py and a new task wrapper; card_decision_env.py; card_ppo.py | Define boss/failure/timeout endpoints, discounts and bootstrap semantics explicitly; test credit on complete and interrupted episodes |
| New actor/critic or improved credit assignment | card_ppo_model.py, card_ppo.py, card_ppo_accounting.py | Version architecture and saved state; compare fixed budgets with diagnostic targets/gradients before interpreting performance |
| More learned strategy | state_aware_shop_event.py; matched controller dispatch | Give each decision one owner; separate changes in strategy from card-policy interventions |
| New training configuration | trainer entry points, PPOConfig/ModelConfig and protocol helpers | Record initialization, action/minibatch RNG streams, budget and checkpoint selection before evaluation |
| Broader evaluation population | card_training_evaluation.py and experiment-specific contracts | Allocate fresh permitted populations, pair controls fairly and retain all predefined roots; report compatibility filtering and multiple tests |
| Reproducible reruns | environment/dependency records, source pins, input manifest, journals | Bind exact inputs/optimizer state for resumable training and create new output directories; never overwrite historical evidence |

Tensor operations, candidate scoring and PPO accounting are general RL components. Card/relic/enemy registries, enum vocabularies, source parsers, legal action adapters and balance values are tied to the simulator version. Existing Act 2/3 mechanics in content packages do not establish fidelity or trained-policy competence for a longer-horizon task.

Improved critic learning, denser credit or broader origins are hypotheses, not established remedies for the inconclusive results. Test one intervention at a time under a new protocol with a stable downstream controller, and report training diagnostics separately from independent performance. No such extensions are implemented by this repository preparation.
