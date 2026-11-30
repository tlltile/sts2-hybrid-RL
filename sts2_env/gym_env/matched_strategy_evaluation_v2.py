"""Versioned common CardReward transport; frozen strategy ranking stays unchanged.

Historical matched_strategy_evaluation.py remains untouched. Use this controller
factory with its collect/replay functions only under a newly frozen protocol.
"""
from __future__ import annotations

from sts2_env.gym_env.boss_prefix import card_priority
from sts2_env.gym_env.episode_trace import pending_choice
from sts2_env.gym_env.matched_strategy_evaluation import MatchedController
from sts2_env.gym_env.shop_event_actions import MenuOption, MenuSnapshot
from sts2_env.gym_env.state_aware_shop_event import StrategyDecision, UnsupportedStrategicState, canonical
from sts2_env.run.reward_objects import CARD_REWARD_SKIP_CONTRACT_VERSION

RUNNER_VERSION = "matched-strategy-semantic-reward-2"
REWARD_BRIDGE_VERSION = "native-card-reward-dispatch-1"
CARD_ACTIONS = frozenset(('pick_card', 'skip', 'reroll_card_reward', 'sacrifice_card_reward'))


def select_card_reward(menu: MenuSnapshot) -> MenuOption:
    """Exact frozen priority/index ties and deck18 rule, over native legal tokens."""
    public = menu.public
    enabled = [o for o in menu.options if o.enabled]
    offered = [o for o in menu.options if o.native_action['action'] == 'pick_card']
    indices = [o.native_action.get('index') for o in offered]
    if (any(type(i) is not int or i < 0 for i in indices) or len(set(indices)) != len(indices)
            or any(not isinstance(o.native_action.get('card_id'),str) or not o.native_action['card_id'] for o in offered)):
        raise UnsupportedStrategicState('Invalid native CardReward candidate identity')
    cards = [o for o in enabled if o.native_action['action'] == 'pick_card']
    skips = [o for o in enabled if o.native_action['action'] == 'skip']
    if len(skips) > 1:
        raise UnsupportedStrategicState('Ambiguous native CardReward skip')
    if offered and not cards:
        raise UnsupportedStrategicState('No enabled native CardReward candidate')
    if cards and (len(public['deck']) < 18 or not skips):
        return min(cards, key=lambda o: (card_priority(o.native_action['card_id']), o.native_action['index']))
    if skips:
        return skips[0]
    raise UnsupportedStrategicState('No legal native CardReward selection or skip')


class MatchedControllerV2(MatchedController):
    """The same semantic card-reward bridge in A/B/C/D, including ordinary rewards."""

    identifier = RUNNER_VERSION
    native_reward_contract = CARD_REWARD_SKIP_CONTRACT_VERSION

    def choose(self, env, obs):
        mgr = self.improved._sync(env)
        if (mgr.phase == mgr.PHASE_CARD_REWARD and mgr.get_combat_state() is None
                and pending_choice(mgr) is None):
            menu = env.menu()
            kinds = {a['action'] for a in menu.public['actions']}
            if kinds <= CARD_ACTIONS:
                if (self.improved._owner is not None and
                        self.improved._steps >= self.improved._config['limits']['transaction_steps']):
                    raise UnsupportedStrategicState('Transaction progress limit reached')
                selected = select_card_reward(menu)
                source = ('native-card-reward' if selected.native_action['action'] == 'pick_card'
                          else 'native-reward-skip')
                return StrategyDecision(selected.token, source, canonical(dict(
                    runner=RUNNER_VERSION, reward_bridge=REWARD_BRIDGE_VERSION,
                    native_reward_contract=CARD_REWARD_SKIP_CONTRACT_VERSION,
                    ranking='frozen-card-priority-then-native-index; deck18-optional-skip',
                    command=selected.native_action)))
        return super().choose(env, obs)
