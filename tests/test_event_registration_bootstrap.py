"""Cold subprocess and native seed42 components; no training/evaluation cohort."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest


def cold_probe(mode: str) -> dict:
    """Never inherit pytest's warm Event imports; no implicit environment reset."""
    code = textwrap.dedent('''
        import json, sys
        from sts2_env.run import events as registry
        from sts2_env.run.run_manager import RunManager
        from sts2_env.gym_env.shop_event_actions import (
            ShopEventActionAdapter, StrategicDispatchRunEnv, guard_seed)
        from sts2_env.gym_env.act1_env import Act1Env
        from sts2_env.gym_env.boss_prefix import state_record, rng_receipt
        from sts2_env.gym_env.decision_diagnostics import digest
        from sts2_env.gym_env.strategic_replay import serial
        from sts2_env.core.enums import RoomType
        assert 'sts2_env.events' not in sys.modules
        assert not registry.all_events()
        mode=sys.argv[1]
        calls=[]; original=registry.register_event
        def register(event):
            calls.append(event.event_id)
            return original(event)
        registry.register_event=register
        if mode.startswith('manual'):
            import sts2_env.events
        guard_seed(42)
        mgr=RunManager(seed=42,character_id='Ironclad',start_with_neow=mode=='neow')
        identities={e.event_id:id(e) for e in registry.all_events()}
        assert len(calls)==len(set(calls))==len(identities)
        second=RunManager(seed=42)
        assert identities=={e.event_id:id(e) for e in registry.all_events()}
        assert len(calls)==len(identities)
        pool=list(mgr.run_state.current_act.event_ids)
        assert len(pool)==31 and all(registry.get_event(x) is not None for x in pool)
        base=StrategicDispatchRunEnv(); base._mgr=mgr
        env=ShopEventActionAdapter(Act1Env(base))
        initial=serial(state_record(env))
        if mode.endswith('combat'):
            mgr._enter_room(RoomType.MONSTER)
            for _ in range(3):
                # Ordinary legal end-turn dispatch, not PPO inference.
                assert env.action_masks()[0]
                result=env.step(0)
                assert not result[2] and not result[3]
        elif mode!='neow':
            mgr._enter_event()
        event_id=mgr._event_model.event_id if mgr._event_model else None
        if not mode.endswith('combat'):
            assert event_id is not None
        report=dict(registry_count=len(identities),registration_calls=len(calls),
            resolved_act1_ids=len(pool),pool=pool,initial=initial,
            event_id=event_id,actions=mgr.get_available_actions(),
            final=serial(state_record(env)),manager_rng=digest(vars(mgr._rng._rng)),
            run_rng=rng_receipt(env),obs=base._encode_obs().tolist())
        print(json.dumps(report,sort_keys=True))
        env.close()
    ''')
    result = subprocess.run([sys.executable, '-c', code, mode], cwd=Path(__file__).resolve().parents[1],
                            env=os.environ.copy(), capture_output=True, text=True, check=True, timeout=45)
    return json.loads(result.stdout)


def test_cold_bootstrap_resolves_all_act1_ids_and_does_not_double_register():
    report = cold_probe('automatic')
    assert report['resolved_act1_ids'] == 31
    assert report['registry_count'] == report['registration_calls'] >= 31
    assert report['event_id'] == 'JungleMazeAdventure'
    assert [a['option_id'] for a in report['actions']] == ['solo','join']


def test_cold_neow_lookup_is_registered_before_constructor_dispatch():
    report = cold_probe('neow')
    assert report['event_id'] == 'Neow' and report['actions']
    assert all(a['option_id'] != 'leave' for a in report['actions'])


def test_same_seed_cold_repetition_matches_explicit_registration_rng_and_options():
    automatic = cold_probe('automatic')
    assert automatic == cold_probe('automatic') == cold_probe('manual')


def test_ordinary_native_combat_is_identical_to_explicit_registration_path():
    assert cold_probe('automatic-combat') == cold_probe('manual-combat')


def test_registered_native_event_choice_and_reward_chain_use_existing_controller():
    from tests import test_state_aware_shop_event as fixture
    env = fixture.fixture(shop=False)
    try:
        mgr = env.unwrapped._mgr
        mgr.run_state.current_act.event_ids[:] = ['BrainLeech']  # Controlled component pool.
        mgr._enter_event()
        assert env.menu().public['event_id'] == 'BrainLeech'
        c = fixture.controller()
        before = mgr.run_state.player.current_hp, mgr.run_state.player.gold, len(mgr.run_state.player.deck)
        d = c.choose(env,fixture.observation(env))
        assert fixture.command(d)['option_id'] == 'share_knowledge'
        c.step(env,d)
        assert mgr.phase == mgr.PHASE_CARD_REWARD and len(mgr._offered_cards) == 5
        c.step(env,c.choose(env,fixture.observation(env)))
        assert mgr.phase == mgr.PHASE_MAP_CHOICE
        assert (mgr.run_state.player.current_hp,mgr.run_state.player.gold,len(mgr.run_state.player.deck)) == (before[0],before[1],before[2]+1)
    finally:
        env.close()


def test_missing_pool_registration_fails_before_cursor_rng_or_phase_mutation(monkeypatch):
    from sts2_env.run.run_manager import RunManager
    from sts2_env.run import events
    mgr = RunManager(seed=42)
    identity = mgr.run_state.current_act.event_ids[0]
    monkeypatch.delitem(events._EVENT_REGISTRY,identity)
    before = mgr.phase, mgr.run_state.current_act.events_visited, set(mgr.run_state.visited_event_ids)
    with pytest.raises(RuntimeError,match='Missing Event registrations: '+identity):
        mgr._enter_event()
    assert (mgr.phase,mgr.run_state.current_act.events_visited,mgr.run_state.visited_event_ids) == before


def test_missing_neow_registration_is_not_silently_treated_as_empty_pool(monkeypatch):
    from sts2_env.run.run_manager import RunManager
    from sts2_env.run import events
    mgr = RunManager(seed=42)
    monkeypatch.delitem(events._EVENT_REGISTRY,'Neow')
    with pytest.raises(RuntimeError,match='Missing Event registration: Neow'):
        mgr._enter_neow()
    assert mgr.phase == mgr.PHASE_MAP_CHOICE


def test_legitimate_empty_pool_keeps_native_leave_and_controller_fail_closed():
    from tests import test_state_aware_shop_event as fixture
    from sts2_env.gym_env.state_aware_shop_event import UnsupportedStrategicState
    env = fixture.fixture(shop=False)
    try:
        mgr = env.unwrapped._mgr
        mgr.run_state.current_act.event_ids.clear()
        mgr._enter_event()
        assert env.menu().public['event_id'] is None
        assert env.menu().public['actions'] == [dict(action='event_choice',option_id='leave',label='Leave',description='',enabled=True)]
        with pytest.raises(UnsupportedStrategicState):
            fixture.controller().choose(env,fixture.observation(env))
        env.step_option(env.menu().options[0].token)
        assert mgr.phase == mgr.PHASE_MAP_CHOICE
    finally:
        env.close()
