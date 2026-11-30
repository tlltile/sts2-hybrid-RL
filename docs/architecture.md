# Architecture and research contracts

The dispatch structure has three owners: frozen Combat V1 for tactical combat, Card PPO for eligible ordinary encounter-generated single-pick Act 1 hallway/elite rewards, and fixed Arm D strategy for route/rest/shop/event/other choices. Native simulator transitions execute all actions. See [Final Report](../report/EE6885_Final_Report.pdf).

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

A card transition can include many native combat/strategy decisions before the next eligible reward or endpoint. Supported completed episodes receive +1 for genuine boss clear or -1 for supported failure, with zero intermediate reward. Gamma=lambda=1 gives the terminal Monte Carlo target at every card decision without native-duration discount. Longer episodes can contribute more transition-level loss terms. Unsupported/infrastructure collection failures abort and preserve partial evidence instead of silently replacing cases.

Masked actions ensure legality, not strategy or Markov sufficiency. The card observation is partial. Separate candidate scoring/Skip are task-specific adaptations using established ideas, not proven architectural superiority.

[configurations/reported_training_contracts.json](../configurations/reported_training_contracts.json) is a reporting reduction, not an executable seed schedule or authorization for new training. The [reported training contracts](../configurations/reported_training_contracts.json) summarize the experimental configurations but do not provide an executable training schedule. Detailed methodology, experimental settings, and limitations are documented in the [Final Report](../report/EE6885_Final_Report.pdf) and [Supplementary Appendix](../report/EE6885_Supplementary_Appendix.pdf).
