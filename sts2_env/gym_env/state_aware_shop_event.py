"""Opt-in public-information rules; no learning or changes to frozen dispatch.

Utility numbers are configured heuristic units, not predicted game returns.
Only score_shop/score_event select new strategies. They accept plain public data.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
import hashlib
import json
import math
import re
from pathlib import Path

from sts2_env.gym_env.boss_prefix import NativeCollector, card_priority
from sts2_env.gym_env.episode_trace import pending_choice
from sts2_env.gym_env.run_env import _LAYOUT
from sts2_env.gym_env.shop_event_actions import ShopEventActionAdapter, MenuToken

CONTROLLER = 'state-aware-shop-event-v1'
CONFIG_PATH = Path(__file__).with_name('state_aware_shop_event_v1.json')


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


class UnsupportedStrategicState(RuntimeError):
    """No reviewed safe action, or a bounded transaction cannot progress."""


def score_shop(public, action, floor, config):
    """Return explainable candidate data. Unknown items have no justified value."""
    w = config['shop']; kind = action['action']; price = action.get('price', 0)
    row = dict(command=action, eligible=False, utility=None, reason='unknown_item')
    if kind not in w['kind_order']:
        return row
    if not isinstance(price, int) or isinstance(price, bool) or price < 0:
        return dict(row, reason='unsupported_price')
    deck = public['deck']; counts = Counter(c['id'] for c in deck)
    relics = public['relics']; value = None; factors = {}
    remaining = max(0, min(1, (w['act1_floors']-floor)/w['act1_floors']))
    if kind == 'buy_card':
        card = public['shop']['cards'][action['index']]['card']
        if card and card['id'] in w['cards']:
            value = w['cards'][card['id']]
            factors = dict(upgrade=w['upgraded_bonus']*bool(card['upgraded']),
                duplicates=-w['duplicate_penalty']*counts[card['id']],
                deck_size=-w['deck_size_penalty']*max(0,len(deck)-w['deck_size_target']),
                synergy=w['synergy_bonus']*int(('VAJRA' in relics and card['base_damage']>0)
                    or ('ODDLY_SMOOTH_STONE' in relics and card['has_block_effect'])),
                scaling=w['scaling_bonus']*remaining*int(card['id'] in w['scaling_cards']))
    elif kind == 'buy_relic':
        identity = action['relic_id']
        if identity in w['relics'] and identity not in relics:
            value = w['relics'][identity]
            factors = dict(synergy=w['synergy_bonus']*int(
                (identity in ('VAJRA','PEN_NIB') and any(c['base_damage']>0 for c in deck))
                or (identity=='ODDLY_SMOOTH_STONE' and any(c['has_block_effect'] for c in deck))))
    elif kind == 'buy_potion':
        identity = action['potion_id']; held = [p for p in public['potions'] if p]
        if len(held) >= public['potion_capacity']:
            return dict(row,reason='potion_capacity')
        if identity in w['potions']:
            value = w['potions'][identity]
            factors = dict(duplicates=-w['potion_duplicate_penalty']*held.count(identity),
                missing_hp=w['missing_hp_potion_bonus']*(1-public['hp']/public['max_hp'])
                    if identity=='BloodPotion' else 0)
    elif kind == 'remove_card':
        # Target selection remains the frozen priority; curse before basic Strike.
        if any(c['type']=='CURSE' for c in deck):
            value = w['curse_removal']
        elif len(deck)>=w['minimum_deck_for_basic_removal'] and counts['STRIKE_IRONCLAD']:
            value = w['basic_removal']
    if value is None:
        return row
    reserve = w['reserve_late'] if floor>=w['late_floor'] else w['reserve_early']
    utility = value + sum(factors.values()) - w['price_weight']*price
    reason = ('insufficient_gold' if public['gold']<price else
              'reserve' if public['gold']-price<reserve else
              'low_utility' if utility<w['minimum_utility'] else 'justified')
    return dict(row, eligible=reason=='justified',utility=utility,reason=reason,
                base_value=value,factors=factors,price_penalty=w['price_weight']*price,reserve=reserve)


def score_event(public, action, floor, config):
    """Reviewed public metadata only; variable costs must match bounded patterns."""
    row = dict(command=action,eligible=False,utility=None,reason='unsupported_event_option')
    rule = config['event']['rules'].get(public['event_id'],{}).get(action.get('option_id'))
    metadata = next((o for o in public.get('event_options',[])
                     if o['option_id']==action.get('option_id')),None)
    if not rule or not metadata:
        return row
    fields = {}
    for name in ('description', 'label'):
        if name in rule and metadata[name] != rule[name]:
            return dict(row,reason='public_metadata_mismatch')
        if name+'_pattern' in rule:
            match = re.fullmatch(rule[name+'_pattern'], metadata[name])
            if match is None:
                return dict(row,reason='public_metadata_mismatch')
            fields.update(match.groupdict())
    if not metadata['enabled']:
        return dict(row,reason='public_metadata_mismatch')
    for name, bounds in rule.get('public_bounds', {}).items():
        value = float(fields[name])
        if not math.isfinite(value) or not bounds[0] <= value <= bounds[1]:
            return dict(row,reason='public_metadata_mismatch')
    if rule.get('heals_missing_hp') and int(fields['healing']) != public['max_hp']-public['hp']:
        return dict(row,reason='public_metadata_mismatch')
    hp, gold = rule.get('hp',0), int(fields.get('gold_cost',rule.get('gold',0)))
    if rule.get('potion_trade'):
        # Native trade enumerates held slots, then removes exactly that slot;
        # it never invokes the potion's use effect. Identity is a public cost,
        # not a prediction of the hidden reward type/rarity or generated cards.
        held = [p for p in public['potions'] if p is not None]
        index = int(action['option_id'].removeprefix('trade_'))
        if (index >= len(held) or not isinstance(held[index],str) or not held[index]
                or metadata['label'] != 'Trade '+held[index]):
            return dict(row,reason='unsupported_potion_trade')
    margin = max(1,math.ceil(public['max_hp']*config['event']['hp_margin_fraction']))
    if public['gold']<gold or (hp and public['hp']-hp<margin):
        return dict(row,reason='resource_or_hp_margin')
    remaining=max(0,min(1,(config['shop']['act1_floors']-floor)/config['shop']['act1_floors']))
    utility=(rule['value']+rule.get('scaling',0)*remaining
        +rule.get('heal_weight',0)*min(rule.get('heal',public['max_hp']),public['max_hp']-public['hp'])
        -hp*config['event']['hp_cost_weight']-gold*config['event']['gold_cost_weight'])
    return dict(row,eligible=True,utility=utility,reason=rule.get('risk','reviewed_public_cost_reward'),
                hp_cost=hp,gold_cost=gold,remaining_scale=remaining)


@dataclass(frozen=True)
class StrategyDecision:
    action: int | MenuToken
    source: str
    explanation_json: str

    @property
    def explanation(self):
        return json.loads(self.explanation_json)


class StateAwareShopEventController:
    identifier = CONTROLLER

    def __init__(self, combat_model, *, config_path=CONFIG_PATH):
        self._config_bytes = Path(config_path).read_bytes()
        self.config_sha256 = hashlib.sha256(self._config_bytes).hexdigest()
        self._config = json.loads(self._config_bytes)
        if self._config['controller']!=CONTROLLER or self._config['schema']!='shop-event-utility-1':
            raise ValueError('Unknown controller configuration')
        self.baseline = NativeCollector(combat_model, strategy='survival')
        self._owner = None
        self._event_option = None
        self._manager = None
        self._last_step = -1
        self._steps = self._purchases = 0

    def _sync(self, env):
        mgr=env._check(); step=env.unwrapped._step_count
        if mgr is not self._manager or step<self._last_step:
            self._owner=None; self._event_option=None; self._steps=self._purchases=0
        self._manager=mgr; self._last_step=step
        # Combat/map/rest are never transaction continuations.
        if mgr.get_combat_state() is not None or (mgr.phase not in (mgr.PHASE_SHOP,mgr.PHASE_EVENT,mgr.PHASE_CARD_REWARD) and pending_choice(mgr) is None):
            self._owner=None; self._event_option=None; self._steps=self._purchases=0
        return mgr

    def choose(self, env, obs):
        if not isinstance(env,ShopEventActionAdapter):
            raise TypeError('Controller requires ShopEventActionAdapter')
        mgr=self._sync(env)
        changed = mgr.phase in (mgr.PHASE_SHOP,mgr.PHASE_EVENT) and mgr.get_combat_state() is None
        if (self._owner is None and mgr.phase==mgr.PHASE_CARD_REWARD
                and pending_choice(mgr) is not None
                and env.menu().public['event_id']=='DenseVegetation'):
            # A recreated controller must not bypass a deferred Trudge cost
            # merely because the native selection is in CARD_REWARD phase.
            self._owner='event'
        if not changed and self._owner is None:
            action,source=self.baseline.choose(env,obs)
            return StrategyDecision(action,source,canonical(dict(controller=CONTROLLER,delegated=True)))
        menu=env.menu(); public=menu.public
        if self._owner is None:
            self._owner='shop' if mgr.phase==mgr.PHASE_SHOP else 'event'
        if self._steps>=self._config['limits']['transaction_steps']:
            raise UnsupportedStrategicState('Transaction progress limit reached')
        enabled=[o for o in menu.options if o.enabled]
        scores=[]
        if 'choice' in public or mgr.phase==mgr.PHASE_CARD_REWARD:
            if self._owner=='event':
                if public['event_id'] not in self._config['event']['rules']:
                    raise UnsupportedStrategicState('Unreviewed Event continuation')
                # These reviewed callbacks charge HP only after card selection.
                # Recheck current public resources on every interrupted choice.
                hp=self._config['event'].get('deferred_hp_costs',{}).get(public['event_id'],0)
                if public['event_id']=='DenseVegetation' and 'choice' in public:
                    # Rest hooks can enqueue their own choices. Only Trudge
                    # carries the 11-HP callback; public history proves Rest.
                    # Without history, non-removal purposes also rule it out.
                    if (self._event_option=='rest' or
                            public['choice']['purpose'] not in ('remove','unknown')):
                        hp=0
                margin=max(1,math.ceil(public['max_hp']*self._config['event']['hp_margin_fraction']))
                if 'choice' in public and hp and public['hp']-hp<margin:
                    raise UnsupportedStrategicState('Deferred Event HP cost fails current margin')
            if 'choice' in public:
                action,source=self.baseline.choose(env,obs)
                command=self._legacy_command(action,public)
            else:
                # Same frozen reward ranking, with native identity for owned chains.
                # This avoids the old integer overflow for 8-card Event rewards.
                actions=public['actions']
                inventory=next((a for a in actions if a['action'] in ('pick_potion','pick_relic_reward')),None)
                cards=[a for a in actions if a['action']=='pick_card']
                if inventory:
                    command=inventory; source='native-inventory-reward'
                    if (self._owner=='event' and inventory['action']=='pick_potion'
                            and ('SOZU' in public['relics'] or
                                 sum(p is not None for p in public['potions'])>=public['potion_capacity'])):
                        command=next((a for a in actions if a['action']=='skip_potion'),None)
                        if command is None:
                            raise UnsupportedStrategicState('Blocked Event potion without legal skip')
                        source='event-potion-skip-capacity-or-sozu'
                elif cards and (len(public['deck'])<18 or not any(a['action']=='skip' for a in actions)):
                    command=min(cards,key=lambda a:(card_priority(a['card_id']),a['index']))
                    source='native-card-reward'
                else:
                    command=dict(action='skip'); source='native-reward-skip'
            candidates=[o for o in enabled if all(o.native_action.get(k)==v for k,v in command.items())]
            if len(candidates)!=1:
                raise UnsupportedStrategicState('Frozen follow-up command is not uniquely legal: '+canonical(command))
            selected=candidates[0]
        elif mgr.phase==mgr.PHASE_SHOP:
            floor=mgr.run_state.total_floor  # Visible floor, never future resolved rooms.
            scores=[score_shop(public,o.native_action,floor,self._config) for o in enabled
                    if o.native_action['action']!='leave_shop']
            acceptable=[r for r in scores if r['eligible']]
            if self._purchases>=self._config['limits']['purchases']:
                acceptable=[]; source='shop-purchase-cap'
            else:
                source='shop-utility' if acceptable else 'shop-leave-no-justified-value'
            if acceptable:
                w=self._config['shop']
                best=min(acceptable,key=lambda r:(-r['utility'],w['kind_order'].index(r['command']['action']),canonical(r['command'])))
                selected=next(o for o in enabled if o.native_action==best['command'])
            else:
                selected=next((o for o in enabled if o.native_action['action']=='leave_shop'),None)
                if selected is None: raise UnsupportedStrategicState('No legal Shop exit')
        else:
            scores=[score_event(public,o.native_action,mgr.run_state.total_floor,self._config) for o in enabled]
            acceptable=[r for r in scores if r['eligible']]
            if not acceptable:
                raise UnsupportedStrategicState('Unsupported Event/public menu: '+canonical(public))
            best=min(acceptable,key=lambda r:(-r['utility'],canonical(r['command'])))
            selected=next(o for o in enabled if o.native_action==best['command']); source='event-public-utility'
        return StrategyDecision(selected.token,source,canonical(dict(controller=CONTROLLER,
            config_sha256=self.config_sha256,scores=scores,purchases=self._purchases,
            transaction_steps=self._steps,public_floor=mgr.run_state.total_floor)))

    @staticmethod
    def _legacy_command(action, public):
        """Match exact old decoder semantics, not an intended card/menu index."""
        if 'choice' in public:
            return dict(action='confirm_choice') if action==0 else dict(action='choose',index=max(0,min(action,114))-1)
        actions=public['actions']; kinds={a['action'] for a in actions}; l=_LAYOUT
        if 'pick_potion' in kinds:
            return dict(action='pick_potion' if action==l.card_reward_start else 'skip_potion')
        if 'pick_relic_reward' in kinds:
            return dict(action='pick_relic_reward' if action==l.card_reward_start else 'skip_relic')
        if action==l.card_reward_reroll and 'reroll_card_reward' in kinds:
            return dict(action='reroll_card_reward')
        if l.card_reward_extra_start<=action<l.card_reward_extra_start+l.card_reward_extra_size:
            return dict(action='pick_card',index=3+action-l.card_reward_extra_start)
        local=action-l.card_reward_start
        return dict(action='skip') if local==3 or not 0<=local<=3 else dict(action='pick_card',index=local)

    def step(self, env, decision):
        """Counters commit only after successful native dispatch. No integer buys."""
        if isinstance(decision.action,MenuToken):
            result=env.step_option(decision.action)
            self._steps+=1
            command=json.loads(decision.action.command_json); kind=command['action']
            if kind=='event_choice': self._event_option=command['option_id']
            if kind.startswith('buy_') or kind=='remove_card': self._purchases+=1
            if kind=='leave_shop' or result[2] or result[3]: self._owner=None
            return result
        return env.step(decision.action)
