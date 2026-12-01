# Architecture and research contracts

The dispatch structure has three owners: frozen Combat V1 for tactical combat, Card PPO for eligible ordinary encounter-generated single-pick Act 1 hallway/elite rewards, and fixed Arm D strategy for route/rest/shop/event/other choices. Native simulator transitions execute all actions. See [Final Report](../report/EE6885_Final_Report.pdf).

## Scientific problem and design rationale

Slay the Spire 2 couples tactical resource use with persistent deck construction: an early card changes later draw quality, interactions and survival. Boss clearing is a delayed objective spanning many local decisions. Public observations omit some hidden state, so the compressed interfaces are not assumed Markov sufficient.

The frozen Python-native simulator makes headless stepping, controlled initial conditions, legal-action masks and source/configuration binding possible without depending on a live graphical game session. It inherits mechanics from the upstream project. Freezing the research snapshot makes comparisons interpretable across studies; it does not prove fidelity to every mechanic or later Steam release.

The hybrid decomposition gives each decision one owner. Combat PPO supplies tactical competence between card rewards. A separate Card PPO learns acquisition decisions over that longer horizon. Arm D fixes the remaining strategy so changes in route/shop/event policies do not confound card comparisons. This reduces the learned problem, but also caps performance through frozen downstream competence and rule choices.

Candidate-aware scoring shares parameters across variable offers while preserving native position/identity alignment. A separate Skip head and offer-pooled critic distinguish declining an offer from a padded slot. These are task-specific inductive biases using established ideas; no architecture ablation establishes superiority. Complete episodes align sparse card targets with eventual boss clearing, but longer episodes contribute more action-level optimization terms and terminal feedback does not identify a card's causal effect.

## Interfaces and execution ownership

| Interface | Observation / action | Reward and boundary |
|---|---|---|
| Combat V1 | 217 tactical values; 115 masked actions | Zero intermediate reward; +1 verified combat win, -1 task loss/limit; limits are absorbing for this task |
| Card PPO | 10 run + 583×3 deck + 297×3 relic + 16×10 offer values; 16 slots + Skip | Zero intermediate reward; +1 living Act 1 boss defeat, -1 supported failure; complete-episode gamma=lambda=1, no terminal bootstrap |
| Strategic dispatch | Native menu tokens bound to observed state/revision | Fixed Arm D; route/rest/shop/event and card choices outside the ordinary learned interface |

Boss entry is a diagnostic event, not success. Unsupported or infrastructure failures abort collection and preserve partial evidence; they are not silently replaced or converted into ordinary loss labels. Masks establish represented legality, not strategic quality.

| Concern | Implementation |
|---|---|
| Candidate/deck/relic public observation and offer order | sts2_env/gym_env/card_selection_observation.py; gym_env/schemas/selection_v2_1.json |
| Shared candidate scorer, pooled Skip/value heads | sts2_env/gym_env/card_ppo_model.py |
| Complete-episode collection and PPO update | sts2_env/gym_env/card_ppo.py |
| Endpoints, eligibility and variable-duration card transitions | sts2_env/gym_env/card_decision_env.py |
| Frozen V1 and Arm D integration | sts2_env/gym_env/card_selection_controller.py; matched_strategy_evaluation_v2.py; state_aware_shop_event.py and its JSON |
| Actor/critic update diagnostics | sts2_env/gym_env/card_ppo_accounting.py |
| Card training and scheduling | scripts/train_card_ppo.py; card_ppo_schedule.py and related role/protocol helpers |
| Tactical combat, continuation and HP mixture | scripts/train_combat.py; scripts/train_combat_hp.py; gym_env/run_native_combat.py; hp_curriculum.py |
| Compact M0/M1 controlled intervention | gym_env/compact_mvp_observation.py; compact_mvp_env.py; compact_ppo_runner.py; scripts/compact_ppo.py |
| Exploratory diversity/recovery execution sources | experiments/origin_diversity/; no historical origin/role ledgers included |

Unprefixed gym_env names in this table are under sts2_env/gym_env/.

## Engineering lessons retained in the implementation

| Issue / root cause | Implemented contract and evidence | Consequence for future work |
|---|---|---|
| Temporary combat card mutations could affect persistent deck objects | Separate instance/lifecycle scopes; [component fixtures](../tests/test_combat_card_lifecycle.py) | Preserve combat-versus-persistent identity when adding upgrades, generation or transforms |
| Victory healing and persistent HP need one correct transition owner | Versioned manager/combat boundary; [healing fixtures](../tests/test_post_combat_healing.py) | Inspect native victory hooks and manager synchronization together; do not count a boss clear with a dead player |
| Numeric or stale menu positions can refer to different actions after state changes | Semantic tokens and revision checks in [shop/event adapter](../sts2_env/gym_env/shop_event_actions.py) and [reward bridge](../sts2_env/gym_env/matched_strategy_evaluation_v2.py) | Bind observations, masks, card identity and execution tokens to the same pre-action state |
| Missing source fixtures or changed source bytes can invalidate a sealed execution contract | [Migration proof](repository_map.md) and original source guards | Source migration is not permission to replay a historical protocol against new mechanics |

These contracts are scientific development history, not personal development logs. Their presence does not establish that every simulator mechanic is correct. Different historical simulator/controller versions remain separate experimental populations.

A card transition can include many native combat/strategy decisions before the next eligible reward or endpoint. Supported completed episodes receive +1 for genuine boss clear or -1 for supported failure, with zero intermediate reward. Gamma=lambda=1 gives the terminal Monte Carlo target at every card decision without native-duration discount. Longer episodes can contribute more transition-level loss terms. Unsupported/infrastructure collection failures abort and preserve partial evidence instead of silently replacing cases.

Masked actions ensure legality, not strategy or Markov sufficiency. The card observation is partial. Separate candidate scoring/Skip are task-specific adaptations using established ideas, not proven architectural superiority.

The [reported training contracts](../configurations/reported_training_contracts.json) summarize experimental configurations; exact historical reruns also require the original schedules and artifacts. Detailed methodology, experimental settings, and limitations are documented in the [Final Report](../report/EE6885_Final_Report.pdf) and [Supplementary Appendix](../report/EE6885_Supplementary_Appendix.pdf).
