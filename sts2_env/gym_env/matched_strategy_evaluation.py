"""Four-arm native Act 1 collection and bounded semantic/decision replay.

No checkpoint loading, training, seed selection or implicit environment reset.
Integrity records are not controller inputs. Original numeric decisions retain
their decoder semantics; only initial Shop/Event dispatch is bridged to tokens.
"""
from __future__ import annotations

import json
from collections import Counter

from sts2_env.gym_env.boss_prefix import boss_entry, native_step, state_record
from sts2_env.gym_env.episode_trace import pending_choice
from sts2_env.gym_env.shop_event_actions import MenuToken
from sts2_env.gym_env.run_env import _LAYOUT
from sts2_env.gym_env.state_aware_shop_event import (
    StateAwareShopEventController, StrategyDecision, UnsupportedStrategicState, canonical,
)
from sts2_env.gym_env.strategic_replay import serial, take_recorded, decision_record

ARMS = {'A': (False, False), 'B': (True, False),
        'C': (False, True), 'D': (True, True)}


class MatchedController:
    """Composition around untouched original and improved controllers."""

    def __init__(self, model, arm: str):
        self.shop, self.event = ARMS[arm]
        self.arm = arm
        self.improved = StateAwareShopEventController(model)

    def choose(self, env, obs):
        mgr = self.improved._sync(env)
        use = self.improved._owner is not None or (
            mgr.get_combat_state() is None and (
                self.shop and mgr.phase == mgr.PHASE_SHOP or
                self.event and mgr.phase == mgr.PHASE_EVENT))
        if (self.event and mgr.phase == mgr.PHASE_CARD_REWARD
                and pending_choice(mgr) is not None
                and env.menu().public['event_id'] == 'DenseVegetation'):
            use = True  # Retain S2C.1 interrupted-cost guard only in C/D.
        if use:
            return self.improved.choose(env, obs)
        action, source = self.improved.baseline.choose(env, obs)
        # Frozen original Shop always leaves. Frozen original Event chooses
        # the first enabled native event_choice, exactly as _step_event does.
        if (mgr.get_combat_state() is None and pending_choice(mgr) is None
                and mgr.phase in (mgr.PHASE_SHOP, mgr.PHASE_EVENT)):
            menu = env.menu()
            kind = 'leave_shop' if mgr.phase == mgr.PHASE_SHOP else 'event_choice'
            expected = _LAYOUT.shop_start if kind == 'leave_shop' else _LAYOUT.event_start
            if int(action) != expected:
                raise UnsupportedStrategicState('Frozen original decoder contract changed')
            native = next((a for a in menu.public['actions'] if a['action'] == kind), None)
            candidates = [o for o in menu.options if o.enabled and o.native_action == native]
            if len(candidates) != 1:
                raise UnsupportedStrategicState('Original native command has no unique legal token')
            return StrategyDecision(candidates[0].token, 'original-token:'+source,
                canonical(dict(arm=self.arm, original_action=int(action), source=source)))
        return StrategyDecision(action, source, canonical(dict(arm=self.arm, original=True)))

    def step(self, env, decision):
        self.improved._sync(env)
        if isinstance(decision.action, MenuToken):
            if decision.source.startswith('original-token:'):
                return env.step_option(decision.action)
            # Semantic replay also reconstructs transaction ownership without
            # recomputing policy decisions. step() commits public action history.
            if self.improved._owner is None:
                phase = env.unwrapped._mgr.phase
                mgr = env.unwrapped._mgr
                if phase in (mgr.PHASE_SHOP, mgr.PHASE_EVENT):
                    self.improved._owner = 'shop' if phase == mgr.PHASE_SHOP else 'event'
            return self.improved.step(env, decision)
        return native_step(env, decision.action)


def fresh_decision(env, row):
    """Resolve command identity/context, never recorded token revisions/transport."""
    if row['kind'] == 'legacy':
        return StrategyDecision(row['command'], row['source'], canonical(row['explanation']))
    matches = [o for o in env.menu().options if o.enabled and o.native_action == row['command']
               and o.token.context_sha256 == row['context_sha256']]
    if len(matches) != 1:
        raise ValueError('No unique fresh semantic token for replay')
    return StrategyDecision(matches[0].token, row['source'], canonical(row['explanation']))


def collect(factory, controller_factory, *, bound=2000, diagnostic=False,
            semantic_records=None, on_record=None):
    """Retain every endpoint, including reset/choose/partially-mutating step errors.

    factory returns (env, obs). Production factories must reset a guarded origin.
    diagnostic=True stops before Boss combat and at bound; no clear-rate sample.
    """
    env = None
    records = []
    failure = None
    entered = False
    entry_state = None
    status = 'native_error'
    stage = 'reset'
    decision = None
    last_info = {}
    try:
        env, obs = factory()
        controller = controller_factory()
        for index in range(bound):
            decision = None
            if boss_entry(env):
                if not entered:
                    entry_state = serial(state_record(env))
                entered = True
            if diagnostic and entered:
                status = 'bounded_boss_entry'
                break
            stage = 'choose'
            decision = (fresh_decision(env, semantic_records[index]['decision'])
                        if semantic_records is not None and index < len(semantic_records)
                        else controller.choose(env, obs))
            stage = 'step'
            mgr = env.unwrapped._mgr
            combat = mgr.get_combat_state()
            result, record = take_recorded(env, controller, obs, decision)
            records.append(record)
            if on_record is not None:
                on_record(record)  # Exclusive append/flush belongs to the caller.
            obs, reward, done, truncated, last_info = result
            if done or truncated:
                from scripts.phase5_evaluation import strict_clear
                clear = strict_clear(last_info, reward, done, truncated, mgr, combat)
                reason = last_info.get('termination_reason')
                status = ('boss_clear' if clear else 'timeout' if truncated or reason in ('timeout','combat_timeout')
                          else 'death' if mgr.run_state.player.current_hp <= 0 else 'run_failure')
                break
        else:
            status = 'bounded_prefix' if diagnostic else 'timeout'
    except Exception as exc:
        status = 'unsupported' if isinstance(exc, UnsupportedStrategicState) else 'native_error'
        failure = dict(stage=stage, exception=type(exc).__name__, message=str(exc),
                       decision=decision_record(decision) if decision else None)
    finally:
        final = serial(state_record(env)) if env is not None and env.unwrapped._mgr is not None else None
        if env is not None:
            env.close()
    purchases = Counter()
    events = []
    for row in records:
        d = row['decision']
        if d['kind'] == 'token':
            command = d['command']
            if command['action'].startswith('buy_') or command['action'] == 'remove_card':
                purchases[command['action']] += 1
            if command['action'] == 'event_choice':
                events.append(command)
    return dict(schema='s2d-attempt-1', bound=bound, diagnostic=diagnostic,
                status=status, boss_clear=status == 'boss_clear', boss_entry=entered,
                boss_entry_state=entry_state,
                failure=failure, final=final, terminal_info=serial(last_info), records=records,
                shop_purchases=dict(purchases), event_decisions=events)


def replay(factory, controller_factory, expected, *, decisions):
    """Compare full prefix AND endpoint; semantic actions bypass policy prediction.

    Choose/step failures at the endpoint are re-triggered rather than fabricated.
    """
    actual = collect(factory, controller_factory, bound=expected['bound'],
        diagnostic=expected['diagnostic'],
        semantic_records=None if decisions else expected['records'])
    if actual != expected:
        raise AssertionError('Matched replay command/state/RNG/observation/endpoint mismatch')
    return dict(passed=True, mode='decision' if decisions else 'semantic',
                steps=len(expected['records']), endpoint=expected['status'])


def guarded_factory(seed, *, max_steps=2000, max_combat_turns=200):
    """Construct only when called, guarding external and native origins first."""
    import numpy as np
    from sts2_env.core.rng import INT_MAX_EXCLUSIVE
    from sts2_env.gym_env.shop_event_actions import guard_seed, make_shop_event_env
    guard_seed(seed)
    guard_seed(int(np.random.default_rng(seed).integers(0, INT_MAX_EXCLUSIVE)))

    def factory():
        env = make_shop_event_env(character_id='Ironclad', ascension_level=0,
            max_steps=max_steps, max_combat_turns=max_combat_turns)
        try:
            obs, _ = env.reset(seed=seed)
            return env, obs
        except Exception:
            env.close()
            raise
    return factory


def summarize(assignments, rows):
    """Exactly one retained result per assigned (seed,arm), never drop failures."""
    expected = [(seed, arm) for seed in assignments for arm in ARMS]
    if [(r['seed'], r['arm']) for r in rows] != expected:
        raise ValueError('Results must retain every assignment in preregistered order')
    if any(r['diagnostic'] for r in rows):
        raise ValueError('Development prefixes are not evaluation outcomes')
    result = {}
    from scripts.phase5_evaluation import wilson
    for arm in ARMS:
        selected = [r for r in rows if r['arm'] == arm]
        clears = sum(r['boss_clear'] for r in selected)
        entries = sum(r['boss_entry'] for r in selected)
        result[arm] = dict(assigned=len(assignments), boss_clears=clears,
            clear_rate=clears/len(assignments), wilson95=wilson(clears,len(assignments)),
            boss_entries=entries, conditional_boss_clear_rate=clears/entries if entries else None,
            endpoints=dict(Counter(r['status'] for r in selected)))
    return result
