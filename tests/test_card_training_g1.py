"""Seed-free G1 preparation/collection checks; no gameplay or optimizer allowed."""
from contextlib import contextmanager
import copy
import json
from types import SimpleNamespace as NS

import pytest
import torch

from scripts import prepare_card_ppo_g1 as prep,train_card_ppo as runner
from sts2_env.core.rng import Rng
from sts2_env.gym_env import card_training_evaluation as e,card_role_history as h
from sts2_env.gym_env import card_coverage_protocol as p
from sts2_env.gym_env.card_origin_screen import OriginScreen
from sts2_env.gym_env.card_ppo_schedule import verify_schedule,MATCHED_REPEAT
from sts2_env.gym_env.card_ppo import PPOConfig,collect_complete_runs
from sts2_env.gym_env.card_ppo_accounting import snapshot,summarize
from sts2_env.gym_env.card_ppo_model import policy_digest
from tests.test_card_selection_readiness import fake_boundary
from tests.test_card_role_history import inventory


@pytest.fixture(autouse=True)
def forbidden(monkeypatch):
    torch.set_num_threads(1)
    def fail(*_a,**_k):pytest.fail('No native RNG or optimizer permitted')
    monkeypatch.setattr(Rng,'__init__',fail);monkeypatch.setattr(torch.optim,'Adam',fail)


@pytest.mark.parametrize('collision',['none','external','native','finite','manager','owner','protected'])
def test_early_screen_never_changes_full_projection_acceptance(collision):
    origin=42;values=p.projected(origin);history=set();hard=set();owners={}
    if collision=='external':history.add(origin)
    if collision=='native':hard.add(p.native_origin(origin))
    if collision=='finite':history.add(next(iter(p.finite.finite_values(p.native_origin(origin)))))
    if collision=='manager':history.add(next(iter(p.manager_outputs(p.native_origin(origin)))))
    if collision=='owner':owners[str(p.native_origin(origin))]='foreign'
    if collision=='protected':origin=400000
    accepted,witness=OriginScreen().candidate(origin,history,hard,owners,'fixture')
    conflicts=p.stream_conflicts(p.projected(origin),history,hard,owners,'fixture')
    assert (accepted is None)==bool(conflicts)
    if accepted is not None:assert accepted==values and witness is None
    else:assert witness['value'] in conflicts


def fixture_plan(monkeypatch):
    monkeypatch.setattr(p,'projected',lambda o:{o,o+1000000})
    monkeypatch.setattr(p,'native_origin',lambda o:o+1000000)
    # check_seed uses the same public native projection independently.
    import sts2_env.gym_env.card_ppo_schedule as s
    monkeypatch.setattr(s,'check_seed',lambda o,_:o+1000000)
    monkeypatch.setattr(OriginScreen,'candidate',lambda _s,o,history,hard,owners,owner:(None,dict(value=o))
        if p.stream_conflicts({o,o+1000000},history,hard,owners,owner) else ({o,o+1000000},None))
    rows=[];rule=dict(prep.RULE,origin_start=100,learner_start=7,evaluation_master_start=90,candidate_limit=1000)
    allocation=prep.allocate({100},{101},rows.append,rule=rule)
    roots=allocation['roots'];pool=allocation['training_pool']
    plan=dict(roots=roots,training_pool=pool,updates=32,allocation_projection=p.projection_contract(),
        origin_contract=dict(version=MATCHED_REPEAT,root_order=prep.ROOTS,repeats_per_origin_per_root=16,
            scheduled_uses_per_origin=48,ordered_origin_sha256=p.digest([a['external_origin'] for a in roots[0]['assignments']])),
        development_evaluation=prep.evaluation_contract(allocation))
    return plan,allocation['owners'],rows


@pytest.mark.parametrize('mutation',[None,'order','repeat','historical','cross-owner','projection','reference','learner','duplicate-id','eval-overlap','eval-action','extra-owner'])
def test_repeat_and_evaluation_contracts_fail_closed(monkeypatch,mutation):
    plan,owners,ledger=fixture_plan(monkeypatch);history={100};hard={101}
    assert len([r for r in ledger if r['kind']=='origin_reserved'])==256
    assert len([r for r in ledger if r['kind']=='origin_proposal_rejected'])==2
    first=plan['training_pool'][0]['external_origin']
    if mutation=='order':plan['roots'][1]['assignments'].reverse()
    if mutation=='repeat':plan['origin_contract']['repeats_per_origin_per_root']=15
    if mutation=='historical':history.add(first)
    if mutation=='cross-owner':owners[str(first)]='foreign'
    if mutation=='projection':plan['training_pool'][0]['projected_streams'].append(999)
    if mutation=='reference':plan['roots'][0]['assignments'][0]['projected_streams_ref']='other'
    if mutation=='learner':plan['roots'][1]['action_seed']=plan['roots'][0]['action_seed']
    if mutation=='duplicate-id':plan['roots'][0]['assignments'][1]['assignment_id']=plan['roots'][0]['assignments'][0]['assignment_id']
    if mutation=='eval-overlap':plan['development_evaluation']['origins'][0]=copy.deepcopy(plan['training_pool'][0])
    if mutation=='eval-action':plan['development_evaluation']['assignments'][128]['action_seed']=7
    if mutation=='extra-owner':owners['999999']='unreviewed'
    def check():
        result=verify_schedule(plan,PPOConfig(),history,hard,owners)
        e.verify(plan,history,hard,owners)
        return result
    if mutation:
        with pytest.raises((ValueError,KeyError)):check()
    else:
        result=check();assert result['unique_origins']==128 and result['scheduled_runs']==6144
        assert len(plan['development_evaluation']['assignments'])==2176


@pytest.mark.parametrize('behavior',['fixed','uniform','learned'])
@pytest.mark.parametrize('endpoint',['death','boss_clear','timeout','run_failure','zero-card'])
def test_evaluation_records_real_masks_endpoints_and_zero_cards(fake_boundary,behavior,endpoint,tmp_path):
    model=prep.q.initialize(7);digest=policy_digest(model)
    env=fake_boundary(('death' if endpoint=='zero-card' else endpoint,),initially_card=endpoint!='zero-card',journal=prep.q.ReliabilityJournal(tmp_path))
    a=dict(external_origin=42,assignment_id='synthetic',behavior=behavior,action_seed=11)
    if endpoint=='run_failure':
        with pytest.raises(ValueError,match='Unsupported'):e.collect_case(model,a,env)
    else:
        result=e.collect_case(model,a,env)
        assert result['card_decisions']==(0 if endpoint=='zero-card' else 1)
        assert result['terminal_reward']==(1 if endpoint=='boss_clear' else -1)
        assert result['card_decisions']==result['skips']+sum(result['picks'].values())
    assert policy_digest(model)==digest


def test_evaluation_does_not_touch_training_rng_and_stops_first_error(monkeypatch,tmp_path):
    model=prep.q.initialize(7);trainer=NS(model=model,action_rng=torch.Generator().manual_seed(8),minibatch_rng=torch.Generator().manual_seed(9))
    before=(trainer.action_rng.get_state().clone(),trainer.minibatch_rng.get_state().clone(),policy_digest(model))
    plan=dict(validation_during_training=True,roots=[dict(name='r1')],development_evaluation=dict(assignments=[]))
    calls=[]
    def evaluation(*args):
        calls.append(args[1].name)
        if len(calls)==2:raise RuntimeError('synthetic failure')
    monkeypatch.setattr(e,'evaluate_arm',evaluation)
    with pytest.raises(RuntimeError):e.at_checkpoint(plan,tmp_path,trainer,'r1',0,None,set(),set(),{})
    assert calls==['fixed','uniform']
    assert torch.equal(before[0],trainer.action_rng.get_state()) and torch.equal(before[1],trainer.minibatch_rng.get_state())
    assert before[2]==policy_digest(model)


@pytest.mark.parametrize('mutation',['actor','action','minibatch'])
def test_evaluation_detects_any_learner_mutation(monkeypatch,tmp_path,mutation):
    trainer=NS(model=prep.q.initialize(7),action_rng=torch.Generator().manual_seed(8),minibatch_rng=torch.Generator().manual_seed(9))
    plan=dict(validation_during_training=True,roots=[dict(name='r1')],development_evaluation=dict(assignments=[]))
    def changed(*_):
        if mutation=='actor':
            with torch.no_grad():trainer.model.actor[-1].bias.add_(1)
        else:torch.rand(1,generator=trainer.action_rng if mutation=='action' else trainer.minibatch_rng)
    monkeypatch.setattr(e,'evaluate_arm',changed)
    with pytest.raises(ValueError,match='altered learner state'):e.at_checkpoint(plan,tmp_path,trainer,'r1',8,None,set(),set(),{})


def test_partial_eval_retains_assigned_denominator_and_null_reward(tmp_path,monkeypatch):
    rows=[dict(assignment_id=f'e{i}',external_origin=42) for i in range(128)];calls=[]
    @contextmanager
    def factory(*_):
        calls.append(1);raise RuntimeError('synthetic native error');yield
    with pytest.raises(RuntimeError):e.evaluate_arm({},tmp_path/'eval',rows,None,None,set(),set(),{},factory)
    summary=p.load(tmp_path/'eval/summary.json');receipt=p.load(tmp_path/'eval/e0/receipt.json')
    assert len(calls)==1 and summary['assigned']==128 and summary['failed']==1 and summary['not_run']==127
    assert summary['clear_rate'] is None and receipt['terminal_reward'] is None and not receipt['training_eligible']


def test_training_unknown_endpoint_never_reaches_update(tmp_path,monkeypatch):
    from dataclasses import asdict
    plan=dict(controllers=runner.controller_provenance(),learner_sources=runner.learner_sources(),runtime=p.runtime(),
        ppo=asdict(PPOConfig()),model=asdict(runner.ModelConfig()),roots=[dict(name='fixture',init_seed=7,action_seed=8,minibatch_seed=9,assignments=[])],
        history_file='history.json',hard_reservations_file='hard.json',owner_reservations_file='owners.json',updates=1,checkpoints=[0,1])
    folder=tmp_path/'plan';folder.mkdir();manifest=folder/'manifest.json';p.write(manifest,plan)
    for name,value in [('history.json',[]),('hard.json',[]),('owners.json',{})]:p.write(folder/name,value)
    class Trainer:
        def __init__(self,**_):self.config=PPOConfig();self.model=prep.q.initialize(7)
        def save(self,*_a,**_k):pass
        def collect(self,*_):return NS(episodes=[dict(outcome='run_failure')],records=[],complete=True)
        def update(self,*_):pytest.fail('Invalid endpoint reached optimizer')
    monkeypatch.setattr(runner,'verify_plan',lambda *_:plan);monkeypatch.setattr(runner,'CardPPO',Trainer)
    monkeypatch.setattr(runner,'load_frozen_combat',lambda:object());monkeypatch.setattr(runner,'verify_frozen_combat',lambda _:None)
    output=tmp_path/'run'
    with pytest.raises(RuntimeError,match='stopped'):runner.execute(manifest,output,'synthetic')
    receipt=p.load(output/'receipt.json');partial=p.load(output/'collection_failure.json')
    assert receipt['total_optimizer_steps']==0 and not partial['training_eligible']


def test_constant_target_explained_variance_and_pick_metrics(fake_boundary):
    model=prep.q.initialize(7);before=snapshot(model)
    @contextmanager
    def factory(a):
        env=fake_boundary(('death',),run_id_prefix=a['assignment_id']);yield env
    rollout=collect_complete_runs(model,torch.Generator().manual_seed(9),[dict(external_origin=42,assignment_id='fixture')],
        factory,'synthetic',PPOConfig(runs_per_rollout=1))
    result=summarize(before,model,rollout,dict(advantage_sd=0.))
    assert result['explained_variance_preupdate'] is None and result['pick_count']+result['skip_count']==1
    assert not result['gameplay_improvement_claim']


@pytest.mark.parametrize('payload',[b'{partial\n',b'synthetic-only',b'{"seed":9999876}',b'{partial1\n'])
def test_only_sealed_exact_seedless_test_payloads_are_classified(inventory,monkeypatch,payload):
    root,old,source=inventory;fixture=old/'test_fixture/bad.json';fixture.parent.mkdir();fixture.write_bytes(payload)
    seal=p.load(old/'seal.json');seal['artifacts']['test_fixture/bad.json']=p.sha(fixture)
    (old/'seal.json').write_text(json.dumps(seal));monkeypatch.setattr(p,'input_paths',lambda **_:[source,fixture])
    if payload in (b'{partial\n',b'synthetic-only'):
        values,records,_=h.collect(exclude_directory=root/'output/current');assert 9999876 not in values
        assert any('exact hash' in r.get('metadata','') for r in records)
    elif payload==b'{"seed":9999876}':
        values,_,_=h.collect(exclude_directory=root/'output/current');assert 9999876 in values
    else:
        with pytest.raises(Exception):h.collect(exclude_directory=root/'output/current')
