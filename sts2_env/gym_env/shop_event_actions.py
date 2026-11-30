"""Opt-in structured Shop/Event commands; legacy numeric Gym interfaces stay frozen.

No policy, heuristic, price, reward, RNG or native transaction changes. Tokens
refer to one observed menu revision, not to a mutable affordable-list offset.
Unsafe advertised native offers remain visible with explicit disabled reasons.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json

import gymnasium as gym
import numpy as np

from sts2_env.gym_env.act1_env import Act1Env
from sts2_env.gym_env.boss_prefix import native_step, rng_receipt
from sts2_env.gym_env.episode_trace import card_record, pending_choice
from sts2_env.gym_env.run_env import STS2RunEnv, _LAYOUT
from sts2_env.core.rng import INT_MAX_EXCLUSIVE
from sts2_env.potions.base import get_potion_model
from sts2_env.relics.base import RelicInstance
from sts2_env.relics.shop_event import Sozu
from sts2_env.run.shop import is_shop_entry_available

SCHEMA = "shop-event-native-menu-1"
FORBIDDEN = ((400000, 400099), (770000, 770039), (800000, 800119),
             (810000, 810039), (820000, 820079), (830000, 830079), (840000, 840003))


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _hash(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def guard_seed(seed):
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or seed < 0:
        raise ValueError("An explicit nonnegative seed is required")
    if any(a <= int(seed) <= b for a, b in FORBIDDEN):
        raise ValueError("Protected/allocated seed must not execute")


def _card(card):
    return {k: v for k, v in card_record(card).items() if k != "instance_id"}


@dataclass(frozen=True)
class MenuToken:
    schema: str
    revision: int
    context_sha256: str
    command_json: str


@dataclass(frozen=True)
class MenuOption:
    token: MenuToken
    enabled: bool
    reason: str | None

    @property
    def native_action(self):
        """Return a copy; changing it never changes token dispatch."""
        return json.loads(self.token.command_json)


@dataclass(frozen=True)
class MenuSnapshot:
    schema: str
    revision: int
    public_json: str
    options: tuple[MenuOption, ...]

    @property
    def public(self):
        return json.loads(self.public_json)

    @property
    def mask(self):
        return tuple(o.enabled for o in self.options)


class StrategicDispatchRunEnv(STS2RunEnv):
    """Legacy157/237 plus a private one-step native-command transport hook.

    Integer step(), masks and observations are inherited unchanged. Only the
    adapter's explicit step_option() arms the hook; no slot is reinterpreted in
    the ordinary Gym API. Base step still owns counters, reward and termination.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._menu_command = None
        self._menu_dispatch_count = 0
        self._menu_result = None

    def _dispatch_menu(self, action, legacy):
        if self._menu_command is None:
            return legacy(action)
        command = self._menu_command
        self._menu_command = None  # Exactly one native call, including on error.
        self._menu_dispatch_count += 1
        self._menu_result = self._mgr.take_action(command)

    def _step_shop(self, action):
        return self._dispatch_menu(action, super()._step_shop)

    def _step_event(self, action):
        return self._dispatch_menu(action, super()._step_event)

    def _step_noncombat_choice(self, action):
        return self._dispatch_menu(action, super()._step_noncombat_choice)

    def _step_card_reward(self, action):
        return self._dispatch_menu(action, super()._step_card_reward)


class ShopEventActionAdapter(gym.Wrapper):
    """A structured-menu side API, NOT an expanded Discrete action space.

    Use menu().options[i].token with step_option(). For combat or historical
    strategies use the original integer step()/action_masks(). Structured
    commands cover Shop, Event, noncombat card choices and reward follow-ups.
    No gameplay beyond Act1 is admitted through this adapter.
    """
    def __init__(self, env):
        if not isinstance(env.unwrapped, StrategicDispatchRunEnv):
            raise TypeError("Requires opt-in StrategicDispatchRunEnv; do not patch a frozen env")
        super().__init__(env)
        self._revision = 0
        self._signature = None
        self._refs = ()
        self._issued = {}
        self._failed = False
        self.last_transition = None

    def _invalidate(self):
        self._revision += 1
        self._signature = None
        self._refs = ()
        self._issued.clear()

    def reset(self, *, seed=None, options=None):
        guard_seed(seed)
        native = int(np.random.default_rng(seed).integers(0, INT_MAX_EXCLUSIVE))
        guard_seed(native)
        result = self.env.reset(seed=int(seed), options=options)
        self._failed = False
        self.last_transition = None
        self._invalidate()
        return result

    def step(self, action):
        """Original integer API, with token invalidation only."""
        self._check()
        try:
            return self.env.step(action)
        finally:
            self._invalidate()

    def action_masks(self):
        return self.env.action_masks()

    def _check(self):
        base = self.unwrapped
        mgr = base._mgr
        if mgr is None:
            raise RuntimeError("Reset or attach an explicit isolated component fixture first")
        guard_seed(mgr.run_state.seed)
        if self._failed or base._episode_ended or mgr.is_over or getattr(self.env, "_ended", False):
            raise gym.error.ClosedEnvironmentError("Episode ended or adapter failed; reset required")
        if mgr.run_state.current_act_index != 0:
            raise ValueError("This adapter is scoped to Act1")
        return mgr

    def menu(self):
        mgr = self._check()
        if mgr.phase == mgr.PHASE_COMBAT:
            raise ValueError("Use the unchanged combat integer interface")
        choice = pending_choice(mgr)
        if mgr.phase not in (mgr.PHASE_SHOP, mgr.PHASE_EVENT, mgr.PHASE_CARD_REWARD) and choice is None:
            raise ValueError("Not a Shop/Event/choice/reward decision")
        p = mgr.run_state.player
        actions = mgr.get_available_actions()
        refs = [mgr, mgr._event_model, choice, mgr._current_reward]
        refs.extend(p.deck)
        refs.extend(p.potions)
        refs.extend(p.relic_objects)
        refs.extend(mgr._offered_cards)
        public = dict(phase=mgr.phase, step=self.unwrapped._step_count,
            hp=p.current_hp, max_hp=p.max_hp, gold=p.gold,
            deck=[_card(c) for c in p.deck], relics=list(p.relics),
            potions=[x.potion_id if x else None for x in p.potions],
            potion_capacity=p.max_potion_slots, can_remove_potions=p.can_remove_potions,
            actions=actions, event_id=mgr._event_model.event_id if mgr._event_model else None)
        inv = mgr._shop_inventory if mgr.phase == mgr.PHASE_SHOP else None
        if inv is not None:
            refs.append(inv)
            refs.extend(inv.cards+inv.colorless_cards+inv.relics+inv.potions)
            public['shop'] = dict(cards=[dict(card=_card(e.card) if e.card else None,
                id=e.card_id, price=e.price, on_sale=e.on_sale) for e in inv.cards+inv.colorless_cards],
                relics=[dict(id=e.relic_id, price=e.price) for e in inv.relics],
                potions=[dict(id=e.potion_id, price=e.price) for e in inv.potions],
                removal_cost=inv.removal_cost, removal_used=inv.removal_used)
        if mgr._event_model is not None:
            refs.extend(mgr._event_options)
            public['event_options'] = [dict(option_id=o.option_id,label=o.label,
                description=o.description,enabled=o.enabled) for o in mgr._event_options]
        if choice is not None:
            refs.extend(o.card for o in choice.options)
            public['choice'] = dict(prompt=choice.prompt, purpose=choice.purpose,
                minimum=choice.min_choices, maximum=choice.max_choices, allow_skip=choice.allow_skip,
                selected=sorted(choice.selected_indices), can_confirm=choice.can_confirm(),
                options=[dict(card=_card(o.card), source_pile=o.source_pile,
                              can_toggle=choice.can_toggle(i)) for i,o in enumerate(choice.options)])
        fingerprint = _hash(public)
        signature = (fingerprint, tuple(id(x) for x in refs))
        if self._signature is not None and signature != self._signature:
            self._invalidate()
        self._signature = signature
        self._refs = tuple(refs)  # Hold identities privately; no IDs in public tokens/replay.
        rows = []
        for action in actions:
            reason = self._blocked(mgr, inv, choice, action)
            token = MenuToken(SCHEMA, self._revision, fingerprint, _json(action))
            self._issued[token] = reason
            rows.append(MenuOption(token, reason is None, reason))
        return MenuSnapshot(SCHEMA, self._revision, _json(public), tuple(rows))

    @staticmethod
    def _blocked(mgr, inv, choice, action):
        p = mgr.run_state.player
        kind = action['action']
        if choice is not None:
            if kind == 'confirm_choice':
                return None if choice.can_confirm() else 'cannot_confirm'
            if kind == 'choose':
                i = action['index']
                if not 0 <= i < choice.num_options or (choice.is_multi and not choice.can_toggle(i)):
                    return 'cannot_toggle'
        if inv is not None and kind in ('buy_card','buy_relic','buy_potion'):
            entries = {'buy_card':inv.cards+inv.colorless_cards,
                       'buy_relic':inv.relics,'buy_potion':inv.potions}[kind]
            e = entries[action['index']]
            if not is_shop_entry_available(e):
                return 'sold_out'
            if not isinstance(e.price,int) or isinstance(e.price,bool) or e.price < 0:
                return 'unsupported_price'
            identity = getattr(e,'card_id',None) or getattr(e,'relic_id',None) or getattr(e,'potion_id',None)
            if not identity:
                return 'empty_item'
            if kind == 'buy_potion':
                if sum(x is not None for x in p.potions) >= p.max_potion_slots:
                    return 'potion_capacity'
                if get_potion_model(e.potion_id) is None:
                    return 'unknown_potion'
                for relic in p.relic_objects:
                    method = type(relic).should_procure_potion
                    if method is Sozu.should_procure_potion:
                        return 'potion_procurement_veto'
                    if method is not RelicInstance.should_procure_potion:
                        return 'unsupported_procurement_hook'
        return None

    def step_option(self, token):
        """Validate observed identity, then submit exactly one native command.

        The internal transport integer is not a policy action or replay recipe;
        replay must reacquire the same semantic token on the recorded menu.
        """
        if not isinstance(token, MenuToken) or token.schema != SCHEMA:
            raise ValueError("Require a versioned MenuToken")
        was_issued = token in self._issued
        current = self.menu()
        if not was_issued or token not in self._issued or token.revision != current.revision:
            raise ValueError("Stale or unissued menu token")
        if self._issued[token] is not None:
            raise ValueError("Unsafe native offer: "+self._issued[token])
        mgr = self._check()
        command = json.loads(token.command_json)
        base = self.unwrapped
        transport = (0 if command['action'] in ('choose','confirm_choice') else
            _LAYOUT.shop_start if mgr.phase == mgr.PHASE_SHOP else
            _LAYOUT.event_start if mgr.phase == mgr.PHASE_EVENT else _LAYOUT.card_reward_start)
        before_potions = [x.potion_id if x else None for x in mgr.run_state.player.potions]
        before_rng = _hash(rng_receipt(self))
        count = base._menu_dispatch_count
        base._menu_command = command
        self.last_transition = dict(schema=SCHEMA, token=asdict(token), native_action=command,
            before_rng_sha256=before_rng, internal_transport=transport)
        try:
            result = native_step(self.env, transport)
            if base._menu_dispatch_count != count+1:
                raise RuntimeError("Native menu command did not dispatch exactly once")
            if (base._menu_result or {}).get('success') is False:
                raise RuntimeError("Native menu command reported failure")
            if command['action'] == 'buy_potion':
                from collections import Counter
                after = [x.potion_id if x else None for x in mgr.run_state.player.potions]
                if Counter(after)[command['potion_id']] <= Counter(before_potions)[command['potion_id']]:
                    raise RuntimeError("Native potion delivery failed after charge; no rollback fabricated")
            obs,reward,done,truncated,info = result
            self.last_transition.update(reward=reward,terminated=done,truncated=truncated,
                after_rng_sha256=_hash(rng_receipt(self)),
                native_result={k:v for k,v in (base._menu_result or {}).items()
                               if k in ('phase','description','success','finished')})
            return obs,reward,done,truncated,dict(info,strategic_action_receipt=dict(self.last_transition))
        except Exception as exc:
            self._failed = True
            self.last_transition['error'] = repr(exc)
            raise
        finally:
            base._menu_command = None
            self._invalidate()


def make_shop_event_env(**kwargs):
    """Explicit opt-in; default STS2RunEnv, Act1Env and controller untouched."""
    return ShopEventActionAdapter(Act1Env(StrategicDispatchRunEnv(**kwargs)))
