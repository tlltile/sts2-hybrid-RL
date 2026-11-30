"""Seed-free factory/transport/error fixtures. No native reset, run or RNG draws."""
from contextlib import contextmanager
from dataclasses import replace
import json
import logging
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sts2_env.core.rng import Rng
from sts2_env.core.enums import RoomType
from sts2_env.monsters.shared import create_dense_vegetation_wriggler
from sts2_env.encounters.events import setup_dense_vegetation
from sts2_env.monsters.state_machine import MonsterAI,ConditionalBranchState,MoveState
from sts2_env.core.gameplay_revisions import GAMEPLAY_REVISION,CARD_SUPPORT_CONTRACT,gameplay_revisions_match
from sts2_env.gym_env import card_coverage_protocol as p
from sts2_env.gym_env.card_coverage_logging import PublicTraceAdapter,check_public_support
from sts2_env.gym_env.card_ppo_journal import CardPPOJournal
from sts2_env.gym_env.shop_event_actions import StrategicDispatchRunEnv
from sts2_env.gym_env.boss_prefix import NativeEngineError
from sts2_env.gym_env.card_ppo import CollectionFailure
from sts2_env.gym_env.card_selection_observation import SCHEMA_HASH
from sts2_env.run.run_manager import RunManager
from sts2_env.run.events import EventOption
from tests.test_card_selection_readiness import fake_boundary,public_fixture
from tests.test_card_ppo import trainer,assignments


@pytest.fixture(autouse=True)
def no_native_rng(monkeypatch):
    monkeypatch.setattr(Rng,'__init__',lambda *_a,**_k:pytest.fail('Unexpected actual native RNG constructor'))


class HPStub:
    def __init__(self):self.draws=[]
    def next_int(self,low,high):
        self.draws.append((low,high));assert (low,high)==(17,21)
        return 16+len(self.draws)
    def next_float(self,*_):pytest.fail('Conditional initial state must not draw RNG')


@pytest.mark.parametrize('slot,move',[('wriggler1','NASTY_BITE_MOVE'),('wriggler2','WRIGGLE_MOVE'),
    ('wriggler3','NASTY_BITE_MOVE'),('wriggler4','WRIGGLE_MOVE')])
def test_factory_owned_rng_initialization(slot,move):
    rng=HPStub();creature,ai=create_dense_vegetation_wriggler(rng,slot)
    assert creature.max_hp==17 and rng.draws==[(17,21)]
    assert ai.current_move.state_id==move
    if move=='NASTY_BITE_MOVE':assert ai.current_move.intents[0].damage==6
    else:assert len(ai.current_move.intents)==2


def test_four_enemy_setup_uses_exactly_four_hp_draws():
    rows=[];combat=NS(add_enemy=lambda creature,ai:rows.append((creature,ai)));rng=HPStub()
    setup_dense_vegetation(combat,rng)
    assert [c.current_hp for c,_ in rows]==[17,18,19,20]
    assert [a.current_move.state_id for _,a in rows]==['NASTY_BITE_MOVE','WRIGGLE_MOVE']*2
    assert rng.draws==[(17,21)]*4


def test_original_fallback_witness_remains_guarded(tmp_path):
    branch=ConditionalBranchState('INIT_MOVE');branch.add_branch(lambda:True,'IDLE')
    journal=CardPPOJournal(tmp_path)
    with p.constructor_guard({0},set(),{},'synthetic-only',journal):
        with pytest.raises(ValueError,match='Historical/protected'):
            MonsterAI({'INIT_MOVE':branch,'IDLE':MoveState('IDLE',lambda _:None,[])},'INIT_MOVE')
    assert journal.rng_error_context()[-1]['effective_seed']==0
    journal.close()


@pytest.fixture
def event_fixture(tmp_path,monkeypatch):
    base=StrategicDispatchRunEnv();base._episode_ended=False;base._step_count=0
    player=NS(current_hp=40,max_hp=80,gold=167,deck=[],relics=[],relic_objects=[],potions=[],
        max_potion_slots=0,can_remove_potions=False)
    state=NS(seed=42,current_act_index=0,total_floor=3,player=player,pending_choice=None,rng=NS(map_rngs={}))
    mgr=NS(phase=RunManager.PHASE_EVENT,run_state=state,is_over=False,player_won=False,
        _event_model=NS(event_id='DenseVegetation',pending_choice=None),
        _event_options=[EventOption('fight','Fight','Fight through the vegetation')],
        _current_room_type=RoomType.EVENT,_current_reward=None,_offered_cards=[],
        get_combat_state=lambda:None)
    for key in ('PHASE_EVENT','PHASE_COMBAT','PHASE_SHOP','PHASE_CARD_REWARD'):setattr(mgr,key,getattr(RunManager,key))
    mgr.get_available_actions=lambda:[dict(action='event_choice',option_id=o.option_id) for o in mgr._event_options if o.enabled]
    commands=[]
    mgr.take_action=lambda action:commands.append(action.copy()) or dict(success=True,phase=mgr.phase)
    def lose():mgr.is_over=True;mgr.phase='RUN_OVER'
    state.lose_run=lose;base._mgr=mgr
    monkeypatch.setattr(base,'_encode_obs',lambda:np.zeros(237,np.float32))
    monkeypatch.setattr(base,'_build_info',lambda:{'synthetic':True})
    journal=CardPPOJournal(tmp_path)
    env=PublicTraceAdapter(base,journal,gameplay_revision=GAMEPLAY_REVISION,support_contract=CARD_SUPPORT_CONTRACT)
    yield NS(env=env,base=base,mgr=mgr,journal=journal,commands=commands,path=tmp_path)
    env.close();journal.close()


def test_event_fight_is_exact_semantic_command_via_transport145(event_fixture):
    f=event_fixture;token=f.env.menu().options[0].token
    result=f.env.step_option(token)
    assert f.commands==[dict(action='event_choice',option_id='fight')]
    assert f.base._menu_dispatch_count==1 and f.base._step_count==1
    assert result[4]['strategic_action_receipt']['internal_transport']==145
    assert result[1:4]==(0.,False,False)
    assert f.journal.counts['native_attempt']==f.journal.counts['native_executed']==1
    assert not f.journal.counts['native_step_error']
    text=(f.path/'events.jsonl').read_text()
    assert 'event_before' not in text and 'traceback' not in text


@pytest.mark.parametrize('kind',['stale','forged','disabled'])
def test_invalid_event_tokens_never_dispatch(event_fixture,kind):
    f=event_fixture;token=f.env.menu().options[0].token
    if kind=='stale':f.mgr.run_state.player.current_hp-=1
    if kind=='forged':token=replace(token,command_json=json.dumps(dict(action='event_choice',option_id='rest')))
    if kind=='disabled':f.mgr._event_options[0].enabled=False
    with pytest.raises(ValueError):f.env.step_option(token)
    assert not f.commands and f.base._menu_dispatch_count==0


def last_error(f):
    return next(json.loads(line) for line in (f.path/'events.jsonl').read_text().splitlines() if json.loads(line)['kind']=='native_step_error')


def test_original_traceback_event_command_and_rejected_rng_preserved(event_fixture):
    f=event_fixture;token=f.env.menu().options[0].token
    logger=logging.getLogger('sts2_env.gym_env.run_env');handlers=tuple(logger.handlers)
    def fail(_):
        f.mgr._event_model=None;f.mgr._event_options=[]
        Rng(0)  # Guard rejects before the forbidden real constructor; no native RNG exists.
    f.mgr.take_action=fail
    with p.constructor_guard({0},set(),{},'synthetic-only',f.journal):
        with pytest.raises(NativeEngineError) as caught:f.env.step_option(token)
    assert tuple(logger.handlers)==handlers
    err=last_error(f);original=err['diagnostic']['native_errors'][0]
    assert original['exception_type']=='ValueError' and 'Historical/protected' in original['exception_message']
    assert 'Traceback' in original['traceback'] and 'Rng(0)' in original['traceback']
    assert original['transport_action']==145 and original['transport_phase']=='EVENT'
    assert err['command']==dict(action='event_choice',option_id='fight')
    assert err['event_before']['event_id']=='DenseVegetation'
    assert err['event_before']['legal_actions']==[err['command']]
    assert err['public_before']['floor']==3 and err['public_before']['hp']==40
    assert err['rng_constructor_context'][-1]['kind']=='rng_constructor_rejected'
    assert err['rng_constructor_context'][-1]['effective_seed']==0
    assert f.journal.counts['native_attempt']==1 and f.journal.counts['native_executed']==0
    assert caught.value.native_errors==err['diagnostic']['native_errors']


def test_plain_error_log_marks_underlying_traceback_unavailable(event_fixture):
    f=event_fixture
    def log_error(_):
        logging.getLogger('sts2_env.gym_env.run_env').error('synthetic missing traceback')
        return dict(success=True)
    f.mgr.take_action=log_error
    with pytest.raises(NativeEngineError):f.env.step_option(f.env.menu().options[0].token)
    original=last_error(f)['diagnostic']['native_errors'][0]
    assert original['exception_type'] is None and original['traceback'] is None


@pytest.mark.parametrize('kind',['history','hard','protected','cross_owner'])
def test_constructor_rejection_diagnostics_do_not_weaken_guard(tmp_path,monkeypatch,kind):
    journal=CardPPOJournal(tmp_path)
    history={123} if kind=='history' else set();hard={123} if kind=='hard' else set()
    owners={'123':'foreign'} if kind=='cross_owner' else {}
    if kind=='protected':monkeypatch.setattr(p,'protected',lambda value:value==123)
    with p.constructor_guard(history,hard,owners,'synthetic-only',journal):
        with pytest.raises(ValueError):Rng(123)
    row=journal.rng_error_context()[-1]
    assert row['kind']=='rng_constructor_rejected' and row['effective_seed']==123
    if kind=='cross_owner':assert owners['123']=='foreign'
    else:assert '123' not in owners
    journal.close()


def test_rng_context_is_bounded(tmp_path):
    j=CardPPOJournal(tmp_path)
    for i in range(20):j.append('rng_constructor',effective_seed=i,supplied_seed=i,name=None,owner='synthetic-only')
    assert len(j.rng_error_context())==8 and j.rng_error_context()[0]['effective_seed']==12
    j.close()


def test_native_error_stops_card_collection_with_null_reward_before_update(event_fixture,fake_boundary):
    f=event_fixture
    def fail(_):raise LookupError('synthetic EVENT handler failure')
    f.mgr.take_action=fail;created=[]
    @contextmanager
    def open_case(a):
        env=fake_boundary(('native_error',),run_id_prefix=a['assignment_id']);created.append(env)
        env.controller.step=lambda *_:f.env.step_option(f.env.menu().options[0].token)
        try:yield env
        finally:env.close()
    learner=trainer(2)
    with pytest.raises(CollectionFailure) as caught:learner.collect(assignments(2),open_case)
    assert len(created)==1 and not caught.value.partial.complete and learner.optimizer_steps==0
    assert learner.phase=='failed'
    end=next(e for e in created[0].journal.events if e['kind']=='run_end')
    assert end['outcome']=='native_error' and end['terminal_reward'] is None
    with pytest.raises(RuntimeError):learner.update(caught.value.partial)
    assert learner.optimizer_steps==0


def test_schema_and_prospective_revision_contract_unchanged_public_interface(monkeypatch):
    from sts2_env.gym_env.card_selection_observation import encode_public
    from sts2_env.gym_env.card_decision_env import TASK_VERSION
    assert SCHEMA_HASH=='6615eefbbad09712a06eaf8cd16d14c30db7424f8749da58ce1cd3a38929210c'
    obs=encode_public(public_fixture());assert sum(v.size for v in obs.values())==2810
    assert TASK_VERSION=='ironclad-a0-act1-card-decisions-3' and CARD_SUPPORT_CONTRACT=='pen-nib-plating-settled-card-rewards-v2'
    assert GAMEPLAY_REVISION.endswith('+dense-vegetation-ai-rng-binding-v1') and gameplay_revisions_match()
    monkeypatch.setattr(create_dense_vegetation_wriggler,'GAMEPLAY_REVISION','old')
    assert not gameplay_revisions_match()
    with pytest.raises(Exception):check_public_support([],gameplay_revision=GAMEPLAY_REVISION,support_contract=CARD_SUPPORT_CONTRACT)


def test_broken_post_error_public_state_keeps_last_available(event_fixture,monkeypatch):
    from sts2_env.gym_env import card_coverage_logging as module
    f=event_fixture;read=module.public_context;calls=[]
    def public(env):
        calls.append(1)
        if len(calls)>1:raise AttributeError('synthetic damaged backend')
        return read(env)
    monkeypatch.setattr(module,'public_context',public)
    def fail():raise LookupError('synthetic direct backend error')
    with pytest.raises(LookupError):f.env._observed_step(fail,dict(action='event_choice',option_id='fight'))
    error=last_error(f)
    assert error['public_after']['last_available']==error['public_before']
    assert error['diagnostic']['exception_type']=='LookupError'


def test_frozen_v1_synthetic_217_115_inference_without_gameplay():
    import copy
    import torch
    from sts2_env.gym_env.card_selection_controller import load_frozen_combat,verify_frozen_combat
    model=load_frozen_combat();before=copy.deepcopy(model.policy.optimizer.state_dict());updates=model._n_updates
    mask=np.zeros(115,bool);mask[0]=True
    action,_=model.predict(np.zeros(217,np.float32),action_masks=mask,deterministic=True)
    assert int(action)==0
    verify_frozen_combat(model)
    def equal(a,b):
        if isinstance(a,torch.Tensor):return torch.equal(a,b)
        if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
        if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
        return a==b
    assert equal(before,model.policy.optimizer.state_dict()) and model._n_updates==updates


def test_logged_primary_and_raised_secondary_error_both_survive():
    from sts2_env.gym_env.boss_prefix import native_step,exception_diagnostic
    class BrokenBackend:
        def step(self,action):
            try:raise ValueError('synthetic primary failure')
            except ValueError:
                logging.getLogger('sts2_env.gym_env.run_env').exception(
                    'STS2RunEnv.step failed during phase %s with action %s','EVENT',action)
            raise LookupError('synthetic secondary observation failure')
    with pytest.raises(NativeEngineError) as caught:native_step(BrokenBackend(),145)
    record=exception_diagnostic(caught.value)
    assert record['native_errors'][0]['exception_type']=='ValueError'
    assert 'synthetic primary failure' in record['native_errors'][0]['traceback']
    assert isinstance(caught.value.__cause__,LookupError)
    assert 'synthetic secondary observation failure' in record['traceback']
