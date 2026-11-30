"""Matched ownership and receipt tests, no native construction or gameplay."""
import copy
from types import SimpleNamespace as NS
import pytest
import torch

from sts2_env.core.rng import Rng
from sts2_env.gym_env import card_coverage_protocol as p
from sts2_env.gym_env.card_ppo import PPOConfig
from sts2_env.gym_env.card_ppo_schedule import MATCHED,verify_schedule,origin_owner
from sts2_env.gym_env.card_ppo_accounting import snapshot,summarize
from tests.test_card_ppo import trainer,assignments,factory
from tests.test_card_selection_readiness import fake_boundary


@pytest.fixture(autouse=True)
def no_native(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(Rng,'__init__',lambda *_a,**_k:pytest.fail('No native RNG permitted'))


def fixture_plan():
    origins=[42,43];owners={};roots=[]
    for i in range(3):
        root=dict(name=f'r{i+1}',init_seed=7+i*3,action_seed=8+i*3,minibatch_seed=9+i*3,
            assignments=[dict(assignment_id=f'r{i+1}_a{j}',external_origin=o,native_origin=p.native_origin(o),projected_streams=sorted(p.projected(o))) for j,o in enumerate(origins)])
        for key in ('init_seed','action_seed','minibatch_seed'):owners[str(root[key])]=f'learner:{root["name"]}:{key}'
        roots.append(root)
    for o in origins:
        for seed in p.projected(o):owners[str(seed)]=f'matched-training-origin:{o}'
    return dict(allocation_projection=p.projection_contract(),roots=roots,updates=1,origin_contract=dict(version=MATCHED,root_order=[r['name'] for r in roots],
        ordered_origin_sha256=p.digest(origins),scheduled_uses_per_origin=3)),owners


@pytest.mark.parametrize('mutation',[None,'legacy','order','duplicate_within_root','wrong_owner','history','hard','shared_learner','duplicate_assignment','contract_digest'])
def test_matched_contract_is_explicit_and_retains_guards(mutation):
    plan,owners=fixture_plan();history=set();hard=set()
    if mutation=='legacy':plan.pop('origin_contract')
    if mutation=='order':plan['roots'][1]['assignments'].reverse()
    if mutation=='duplicate_within_root':plan['roots'][1]['assignments'][1]['external_origin']=42
    if mutation=='wrong_owner':owners[str(p.native_origin(42))]='matched-training-origin:43'
    if mutation=='history':history.add(p.native_origin(42))
    if mutation=='hard':hard.add(42)
    if mutation=='shared_learner':plan['roots'][1]['action_seed']=plan['roots'][0]['action_seed']
    if mutation=='duplicate_assignment':plan['roots'][1]['assignments'][0]['assignment_id']=plan['roots'][0]['assignments'][0]['assignment_id']
    if mutation=='contract_digest':plan['origin_contract']['ordered_origin_sha256']='wrong'
    if mutation:
        with pytest.raises(ValueError):verify_schedule(plan,PPOConfig(runs_per_rollout=2),history,hard,owners)
    else:
        result=verify_schedule(plan,PPOConfig(runs_per_rollout=2),history,hard,owners)
        assert result['unique_origins']==2 and result['scheduled_runs']==6
        assert origin_owner(plan,42)=='matched-training-origin:42'


def test_runtime_guard_accepts_only_declared_same_owner_repetition(monkeypatch):
    calls=[];monkeypatch.setattr(Rng,'__init__',lambda _self,seed=0,name=None,counter=0:calls.append(seed))
    owners={'123':'matched-training-origin:42'};journal=NS(append=lambda *_a,**_k:None)
    for _ in range(3):
        with p.constructor_guard(set(),set(),owners,'matched-training-origin:42',journal):Rng(123)
    assert calls==[123]*3
    with p.constructor_guard(set(),set(),owners,'matched-training-origin:43',journal):
        with pytest.raises(ValueError,match='cross-origin'):Rng(123)
    with p.constructor_guard({123},set(),owners,'matched-training-origin:42',journal):
        with pytest.raises(ValueError,match='Historical'):Rng(123)
    assert len(calls)==3


@pytest.mark.parametrize('outcomes',[['death','death'],['boss_clear','death']])
def test_new_receipts_do_not_change_ppo_update(fake_boundary,outcomes):
    a=trainer(2);b=trainer(2)
    ra=a.collect(assignments(2),factory(fake_boundary,outcomes))
    rb=b.collect(assignments(2),factory(fake_boundary,outcomes))
    before=snapshot(a.model);result=a.update(ra);info=summarize(before,a.model,ra,result)
    b.update(rb)
    assert all(torch.equal(v,b.model.state_dict()[n]) for n,v in a.model.state_dict().items())
    assert info['completed_runs']==2 and info['execution_failed_runs']==0
    assert info['advantage_variance']==result['advantage_sd']**2
    if outcomes==['death','death']:
        # Zero normalized policy advantages do not guarantee bitwise-zero actor
        # movement: entropy gradients and finite precision remain in standard PPO.
        assert info['degenerate_advantage'] and info['advantage_variance']==0
    else:assert info['parameter_changes']['actor_heads']['changed_elements']>0
    assert not info['gameplay_improvement_claim']


def test_matched_runner_replays_only_scheduled_roots(fake_boundary,tmp_path,monkeypatch):
    from dataclasses import asdict
    from scripts import train_card_ppo as cli
    plan,owners=fixture_plan()
    for root in plan['roots']:root['assignments']=root['assignments'][:1]
    plan['origin_contract']['ordered_origin_sha256']=p.digest([42])
    plan.update(controllers=cli.controller_provenance(),learner_sources=cli.learner_sources(),runtime=p.runtime(),
        ppo=asdict(PPOConfig(runs_per_rollout=1,epochs=1)),model=asdict(cli.ModelConfig()),
        checkpoints=[0,1],history_file='history.json',hard_reservations_file='hard.json',owner_reservations_file='owners.json')
    folder=tmp_path/'plan';folder.mkdir();manifest=folder/'manifest.json';p.write(manifest,plan)
    p.write(folder/'history.json',[]);p.write(folder/'hard.json',[]);p.write(folder/'owners.json',owners)
    def verified(*_):
        verify_schedule(plan,PPOConfig(**plan['ppo']),set(),set(),owners)
        return copy.deepcopy(plan)
    monkeypatch.setattr(cli,'verify_plan',verified)
    monkeypatch.setattr(cli,'load_frozen_combat',lambda:object());monkeypatch.setattr(cli,'verify_frozen_combat',lambda _:None)
    monkeypatch.setattr(cli,'StrategicDispatchRunEnv',lambda **_:None);monkeypatch.setattr(cli,'Act1Env',lambda _:None)
    monkeypatch.setattr(cli,'PublicTraceAdapter',lambda *_,**__:None)
    monkeypatch.setattr(cli,'TraceController',lambda _:None);monkeypatch.setattr(cli,'MatchedControllerV2',lambda *_:None)
    calls=[];monkeypatch.setattr(Rng,'__init__',lambda _self,seed=0,name=None,counter=0:calls.append(seed))
    def boundary(*_,**kwargs):
        env=fake_boundary(('death',),**kwargs);reset=env.reset
        def checked_reset(**kw):
            Rng(p.native_origin(kw['seed']))  # Stub only; actual constructor guard remains active.
            return reset(**kw)
        env.reset=checked_reset
        return env
    monkeypatch.setattr(cli,'CardDecisionEnv',boundary)
    output=tmp_path/'run';cli.execute(manifest,output,'synthetic-matched-only')
    assert calls==[p.native_origin(42)]*3
    receipt=p.load(output/'receipt.json');assert receipt['status']=='complete'
    assert receipt['complete_runs_used_in_updates']==3
    for root in plan['roots']:
        update=p.load(output/root['name']/'update_001.json')
        assert update['parameter_changes'] and update['completed_runs']==1 and update['advantage_variance']==0
    with pytest.raises(FileExistsError):cli.execute(manifest,output,'synthetic-matched-only')


def test_prospective_allocator_filters_only_metadata_collisions(monkeypatch):
    from scripts.prepare_card_ppo_pilot import allocate
    # Pure fixture projections, no environment/reset or actual research allocation.
    monkeypatch.setattr(p,'projected',lambda o:{o,o+10000})
    monkeypatch.setattr(p,'native_origin',lambda o:o+10000)
    allocated=allocate({100},{101},100,7,90,[42,43],runs=2)
    assert [a['external_origin'] for a in allocated['schedule']]==[102,103]
    assert [a['external_origin'] for a in allocated['rejected_origin_candidates']]==[100,101]
    assert [r['assignments'][0]['external_origin'] for r in allocated['roots']]==[102]*3
    cases=allocated['validation_cases'];assert len(cases)==30
    assert len({c['action_seed'] for c in cases})==30
    assert not {c['action_seed'] for c in cases}&{7,8,9,10,11,12,13,14,15,90,100,101,102,103}
    with pytest.raises(ValueError):allocate({7},set(),100,7,90,[42,43],runs=2)
