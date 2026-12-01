"""Opened seed42 components/prefixes only; no assigned evaluation seeds execute."""
from __future__ import annotations

import copy
import json

import pytest

from tests import test_state_aware_shop_event as s2b
from sts2_env.events.act1 import BrainLeech, TeaMaster
from sts2_env.gym_env.boss_prefix import NativeCollector, native_step, state_record
from sts2_env.gym_env.matched_strategy_evaluation import (
    ARMS, MatchedController, collect, replay, summarize, guarded_factory,
)
from sts2_env.gym_env.shop_event_actions import MenuToken


def component(factory):
    env = factory()
    return env, s2b.observation(env)


@pytest.mark.parametrize('arm', ARMS)
@pytest.mark.parametrize('kind', ['shop', 'event'])
def test_four_arm_independent_switches_and_fresh_tokens(arm, kind):
    env = s2b.shop_fixture() if kind == 'shop' else s2b.event_fixture(TeaMaster())
    try:
        if kind == 'shop': s2b.offered_card(env, price=10)
        c = MatchedController(s2b.Model(), arm)
        d = c.choose(env, s2b.observation(env))
        assert isinstance(d.action, MenuToken)
        cmd = s2b.command(d)
        expected = ('buy_card' if arm in 'BD' else 'leave_shop') if kind == 'shop' else 'event_choice'
        assert cmd['action'] == expected
        if kind == 'event':
            assert cmd['option_id'] == ('ember_tea' if arm in 'CD' else 'bone_tea')
        assert d.action in [o.token for o in env.menu().options if o.enabled]
    finally:
        env.close()


@pytest.mark.parametrize('kind', ['shop', 'event'])
def test_original_bridge_matches_frozen_native_semantics_exactly(kind):
    a = s2b.fixture(shop=kind == 'shop', legacy=True)
    b = s2b.fixture(shop=kind == 'shop')
    try:
        if kind == 'event':
            for env in (a, b):
                mgr = env.unwrapped._mgr
                event = BrainLeech()
                event.reset_rng_for_run(mgr.run_state)
                mgr._event_model = event; mgr._phase = mgr.PHASE_EVENT
                mgr._event_started = True
                mgr._event_options = event.generate_initial_options(mgr.run_state)
                mgr._event_options[0].enabled = False  # Decoder filters enabled choices.
        old = NativeCollector(s2b.Model(), strategy='survival')
        new = MatchedController(s2b.Model(), 'A')
        action, _ = old.choose(a, s2b.observation(a))
        d = new.choose(b, s2b.observation(b))
        x = native_step(a, action)
        y = new.step(b, d)
        assert state_record(a) == state_record(b)
        assert (x[0] == y[0]).all() and x[1:4] == y[1:4]
    finally:
        a.close(); b.close()


@pytest.mark.parametrize('arm', ARMS)
@pytest.mark.parametrize('kind', ['shop', 'event', 'route'])
def test_component_and_full_run_prefix_both_replays(arm, kind):
    if kind == 'route':
        factory = guarded_factory(42)
    elif kind == 'event':
        factory = lambda: component(lambda: s2b.event_fixture(TeaMaster()))
    else:
        def factory():
            env = s2b.shop_fixture(); s2b.offered_card(env, price=10)
            return env, s2b.observation(env)
    controller = lambda: MatchedController(s2b.Model(), arm)
    trace = collect(factory, controller, bound=8, diagnostic=True)
    assert trace['status'] in ('bounded_prefix', 'death', 'bounded_boss_entry')
    for decisions in (False, True):
        assert replay(factory, controller, trace, decisions=decisions)['passed']


@pytest.mark.parametrize('failure', ['unsupported', 'native_error', 'reset'])
def test_failed_attempts_and_partial_mutations_are_retained_and_replayed(failure):
    def factory():
        if failure == 'reset': raise RuntimeError('synthetic reset failure')
        env = s2b.event_fixture(BrainLeech())
        mgr = env.unwrapped._mgr
        if failure == 'unsupported': mgr._event_model.event_id = 'UnreviewedFixture'
        else:
            def broken(_):
                mgr.run_state.player.gold -= 1
                raise RuntimeError('synthetic dispatch failure after charge')
            mgr.take_action = broken
        return env, s2b.observation(env)
    controller = lambda: MatchedController(s2b.Model(), 'D')
    trace = collect(factory, controller, bound=2)
    assert trace['status'] == ('unsupported' if failure == 'unsupported' else 'native_error')
    assert trace['failure'] and not trace['boss_clear'] and trace['records'] == []
    for decisions in (False, True):
        assert replay(factory, controller, trace, decisions=decisions)['passed']


def test_native_timeout_and_replay_tamper_detection():
    factory = guarded_factory(42, max_steps=1)
    controller = lambda: MatchedController(s2b.Model(), 'A')
    trace = collect(factory, controller, bound=3)
    assert trace['status'] == 'timeout' and not trace['boss_clear']
    assert replay(factory, controller, trace, decisions=False)['passed']
    trace['records'][0]['next_observation_sha256'] = 'tampered'
    with pytest.raises(AssertionError, match='mismatch'):
        replay(factory, controller, trace, decisions=False)


def test_fixed_denominators_and_missing_or_development_runs_rejected():
    assignments = [1, 2]
    rows = [dict(seed=s, arm=a, diagnostic=False, boss_clear=False, boss_entry=False,
                 status=('unsupported','native_error','death','timeout')[i])
            for s in assignments for i, a in enumerate(ARMS)]
    rows[0].update(boss_clear=True, boss_entry=True, status='boss_clear')
    result = summarize(assignments, rows)
    assert result['A']['assigned'] == 2 and result['A']['clear_rate'] == .5
    assert result['D']['endpoints'] == {'timeout':2}
    assert result['B']['conditional_boss_clear_rate'] is None
    with pytest.raises(ValueError): summarize(assignments, rows[:-1])
    bad = copy.deepcopy(rows); bad[0]['diagnostic'] = True
    with pytest.raises(ValueError): summarize(assignments, bad)


@pytest.mark.parametrize('seed', [400000, 400099, 770000, 770039, 800000, 840003])
def test_protected_or_allocated_origin_rejected_without_reset(seed):
    with pytest.raises(ValueError): guarded_factory(seed)


def test_seed_gate_never_constructs_proposed_environment(tmp_path, monkeypatch):
    from scripts import phase_s2d_readiness as readiness
    monkeypatch.setattr(readiness, 'guarded_factory', lambda *_: pytest.fail('Proposed origin executed'))
    monkeypatch.setattr(readiness.historical, 'novelty_search', lambda **_: dict(
        novelty_established=True, artifact_blockers=[], verification_issues=[]))
    receipt = readiness.seed_gate(tmp_path)
    assert receipt['clean'] and receipt['proposed_origins_executed'] == []
    assert not receipt['allocation_collisions']


def test_readiness_accepts_replayed_unsupported_endpoints_but_never_native_errors():
    from scripts.phase_s2d_readiness import replay_gate
    proofs = {a:dict(steps=1,endpoint='unsupported',replays=[dict(passed=True),dict(passed=True)]) for a in ARMS}
    assert replay_gate(proofs)
    proofs['D']['endpoint']='native_error'
    assert not replay_gate(proofs)


@pytest.mark.parametrize('error', [False, True])
def test_batch_accounting_retains_all_arms_and_pauses_on_infrastructure_error(tmp_path, monkeypatch, error):
    from scripts import phase_s2d_readiness as readiness
    plan = dict(go=True, frozen_sources={}, seeds=[42], agent={},
                seed_gate_sha256='', replay_readiness_sha256='')
    for name in ('seed_gate','replay_readiness'):
        path = tmp_path/(name+'.json'); path.write_text('{}')
        plan[name+'_sha256'] = readiness.sha(path)
    path = tmp_path/'preregistration.json'; path.write_text(json.dumps(plan))
    (tmp_path/'preregistration_seal.json').write_text(json.dumps(dict(sha256=readiness.sha(path))))
    monkeypatch.setattr(readiness.historical, 'model_load', lambda _: s2b.Model())
    monkeypatch.setattr(readiness, 'guarded_factory', lambda _: None)
    def attempt(*args, **kwargs):
        return dict(records=[], status='native_error' if error else 'timeout',
                    diagnostic=False, boss_entry=False, boss_clear=False)
    monkeypatch.setattr(readiness, 'collect', attempt)
    monkeypatch.setattr(readiness, 'replay', lambda *a, **k: dict(passed=True))
    output = tmp_path/'execution'
    with pytest.raises(ValueError,match='authorization'):
        readiness.execute_registered(path, output)
    readiness.execute_registered(path, output,authorized=True)
    rows = json.loads((output/'results.json').read_text())
    assert len(rows) == 4 and [r['arm'] for r in rows] == list(ARMS)
    assert rows[0]['status'] == ('native_error' if error else 'timeout')
    assert all(r['status'] == ('not_executed_error_pause' if error else 'timeout') for r in rows[1:])
    with pytest.raises(FileExistsError): readiness.execute_registered(path, output,authorized=True)
