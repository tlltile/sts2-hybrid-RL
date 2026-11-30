"""Synthetic projection/outer failure regression; no native RNG or episodes."""
import json
import logging
from types import SimpleNamespace as NS

import pytest

from sts2_env.core.rng import Rng
from sts2_env.gym_env import card_coverage_protocol as p
from sts2_env.gym_env.card_coverage_logging import TraceController
from sts2_env.gym_env.boss_prefix import native_step,NativeEngineError,exception_diagnostic
from tests.test_dense_vegetation_rng_diagnostics import event_fixture,no_native_rng


@pytest.fixture
def synthetic_projection(monkeypatch):
    calls=[]
    # Entirely synthetic namespace; restriction tests override these predicates.
    monkeypatch.setattr(p,'protected',lambda _:False)
    monkeypatch.setattr(p,'opened',lambda _:False)
    class ArithmeticStub:
        def __init__(self,_):self.position=0
        def get_sample_for_large_range(self):
            self.position+=1;calls.append(self.position)
            return (10000+self.position)/(2**31)
    monkeypatch.setattr(p,'_DotNetCompatRandom',ArithmeticStub)
    monkeypatch.setattr(p,'native_origin',lambda _:500)
    monkeypatch.setattr(p,'candidate_streams',lambda _: {600})
    return calls


@pytest.mark.parametrize('position',[8,33,4000])
def test_later_manager_collision_preflight(synthetic_projection,position):
    values=p.projected(501)
    assert p.stream_conflicts(values,{10000+position},set(),{},'fixture')==[10000+position]
    assert synthetic_projection==list(range(1,4001))


@pytest.mark.parametrize('restriction',['history','hard','protected','opened','cross_owner'])
def test_every_projected_value_obeys_guards(synthetic_projection,monkeypatch,restriction):
    value=10033;history=set();hard=set();owners={}
    if restriction=='history':history.add(value)
    if restriction=='hard':hard.add(value)
    if restriction=='protected':monkeypatch.setattr(p,'protected',lambda v:v==value)
    if restriction=='opened':monkeypatch.setattr(p,'opened',lambda v:v==value)
    if restriction=='cross_owner':owners[str(value)]='foreign'
    assert value in p.stream_conflicts(p.projected(501),history,hard,owners,'fixture')


def test_safe_synthetic_projection_and_owner_identity(synthetic_projection):
    values=p.projected(501);owners={str(v):'fixture' for v in values}
    assert not p.stream_conflicts(values,set(),set(),owners,'fixture')
    assert {501,500,600,10008,14000}<=values
    assert p.projection_contract()['complete'] is False
    assert p.MANAGER_OUTPUTS==2*p.projection_contract()['max_native_actions']==4000
    assert p.stream_conflicts({14000},set(),set(),owners,'different')==[14000]


@pytest.mark.parametrize('position',[8,33,4000])
def test_live_smoke_preflight_rejects_synthetic_later_collision(synthetic_projection,position):
    from scripts.prepare_card_ppo_smoke import allocation
    with pytest.raises(ValueError,match='proposal collision'):
        allocation([501,502,503,504],[1,2,3],{10000+position},set())


def test_second_stopped_owners_all_retired_without_projection():
    from sts2_env.gym_env.card_ppo_reservations import second_stopped_values
    values=second_stopped_values(p.ROOT)
    original=p.load(p.ROOT/'output/phase7f3_scratch_protocol_v1/owner_reservations.json')
    actual=p.load(p.ROOT/'output/phase7f3_scratch_training_v1/runtime_rng_registry.json')
    assert values==set(map(int,original))|set(map(int,actual))


def test_legacy_phase6r_projection_not_extended(monkeypatch):
    from scripts import prepare_compact_protocol as compact
    monkeypatch.setattr(compact,'static_streams',lambda _: {1})
    calls=[]
    class Stub:
        def __init__(self,_):pass
        def get_sample_for_large_range(self):calls.append(1);return .125
    monkeypatch.setattr(compact,'_DotNetCompatRandom',Stub)
    assert compact.candidate_streams(123)=={1,2**28}
    assert len(calls)==2


@pytest.mark.parametrize('phase,action',[('MAP_CHOICE',115),('COMBAT',0)])
def test_outer_forced_terminal_error_retains_original(event_fixture,phase,action):
    f=event_fixture;f.mgr.phase=phase
    f.mgr.PHASE_MAP_CHOICE='MAP_CHOICE'
    f.mgr.run_state.visited_map_coords=[NS(col=2,row=4)]
    f.mgr.get_available_actions=lambda:[dict(action='move',coord=(3,5))]
    f.env.module_owner='frozen:synthetic'
    calls=[]
    class Backend:
        def step(self,a):
            calls.append(a)
            try:raise ValueError('synthetic historical constructor rejection')
            except ValueError:
                logging.getLogger('sts2_env.gym_env.run_env').exception(
                    'STS2RunEnv.step failed during phase %s with action %s',phase,a)
            return None,-1,True,False,{}
    controller=NS(step=lambda env,d:native_step(Backend(),d.action))
    f.journal.append('rng_constructor_rejected',effective_seed=123,owner='fixture',reason='historical')
    with pytest.raises(NativeEngineError):
        TraceController(controller).step(f.env,NS(action=action,source='synthetic'))
    rows=[json.loads(line) for line in (f.path/'events.jsonl').read_text().splitlines()]
    errors=[r for r in rows if r['kind']=='native_step_error']
    assert len(errors)==1 and calls==[action]
    r=errors[0];original=r['diagnostic']['native_errors'][0]
    assert original['exception_type']=='ValueError'
    assert 'synthetic historical constructor rejection' in original['traceback']
    assert r['native_action']==action and r['native_phase']==phase
    assert r['rng_constructor_context'][-1]['reason']=='historical'
    assert f.journal.counts['native_accepted']==0
    if phase=='MAP_CHOICE':
        assert r['command']==dict(action='move',coord=[3,5])
        assert r['map_before']['current_coordinate']==[2,4]
        assert r['selected_destination']==[3,5]


def test_missing_original_traceback_explicit():
    r=exception_diagnostic(NativeEngineError([dict(log_message='without exc_info',
        exception_type=None,exception_message=None,traceback=None)]))
    assert r['schema']=='native-error-diagnostics-2'
    assert r['native_errors'][0]['traceback'] is None


def test_outer_does_not_duplicate_inner_event_error(event_fixture):
    f=event_fixture;f.env.module_owner='frozen:synthetic'
    def fail(_):raise LookupError('synthetic event')
    f.mgr.take_action=fail
    controller=NS(step=lambda env,d:env.step_option(env.menu().options[0].token))
    with pytest.raises(Exception):TraceController(controller).step(f.env,NS(action=None,source='event'))
    assert f.journal.counts['native_step_error']==1


def test_future_schedule_requires_projection_contract():
    from sts2_env.gym_env.card_ppo_schedule import verify_schedule
    with pytest.raises(ValueError,match='projection contract'):
        verify_schedule({},None,set(),set(),{})


def test_real_legacy_map_dispatch_outer_failure(event_fixture,monkeypatch):
    from sts2_env.gym_env import card_coverage_logging as tracing
    f=event_fixture;f.mgr.phase='MAP_CHOICE';f.mgr.PHASE_MAP_CHOICE='MAP_CHOICE'
    f.mgr.run_state.visited_map_coords=[NS(col=2,row=4)]
    f.mgr.get_available_actions=lambda:[dict(action='move',coord=(3,5))]
    f.env.module_owner='frozen:synthetic-map'
    monkeypatch.setattr(tracing,'snapshot',lambda _: {})
    monkeypatch.setattr(tracing,'describe_action',lambda *_:dict(action='move',coord=(3,5)))
    calls=[]
    def fail(command):
        calls.append(command)
        raise ValueError('synthetic map constructor failure')
    f.mgr.take_action=fail
    controller=NS(step=lambda env,d:native_step(env,d.action))
    with pytest.raises(NativeEngineError):
        TraceController(controller).step(f.env,NS(action=115,source='map'))
    assert calls==[dict(action='move',coord=(3,5))]
    assert f.journal.counts['native_attempt']==1
    assert f.journal.counts['native_executed']==1  # Returned forced-terminal tuple.
    assert f.journal.counts['native_accepted']==0
    assert f.journal.counts['native_step_error']==1
    rows=[json.loads(line) for line in (f.path/'events.jsonl').read_text().splitlines()]
    r=next(r for r in rows if r['kind']=='native_step_error')
    assert r['dispatch_boundary']=='outer-controller'
    assert 'synthetic map constructor failure' in r['diagnostic']['native_errors'][0]['traceback']


def test_missing_map_coordinate_not_invented(event_fixture):
    f=event_fixture;f.mgr.phase='MAP_CHOICE';f.mgr.get_available_actions=lambda:[]
    f.env.module_owner='frozen:synthetic'
    def fail(*_):raise LookupError('synthetic outer failure')
    with pytest.raises(LookupError):TraceController(NS(step=fail)).step(f.env,NS(action=115,source='map'))
    rows=[json.loads(line) for line in (f.path/'events.jsonl').read_text().splitlines()]
    r=next(r for r in rows if r['kind']=='native_step_error')
    assert r['map_before']['current_coordinate'] is None
    assert r['selected_destination'] is None
