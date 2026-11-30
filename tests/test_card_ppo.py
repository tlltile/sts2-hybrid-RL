"""Card PPO synthetic learning tests; native constructors forbidden here.

Toy outcomes labeled boss_clear are contract fixtures, never game performance.
Only the separately selected existing V1 component tests may run native fixtures.
"""
from contextlib import contextmanager
from dataclasses import replace
import copy
import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.test_card_selection_readiness import fake_boundary,public_fixture
from sts2_env.core.rng import Rng
from sts2_env.gym_env.card_selection_observation import encode_public,SCHEMA_HASH
from sts2_env.gym_env.card_ppo_model import CardActorCritic,policy_digest,observation_tensors
from sts2_env.gym_env.card_ppo import CardPPO,PPOConfig,CollectionFailure,normalize_advantages
from sts2_env.gym_env.card_ppo_journal import CardPPOJournal


@pytest.fixture(autouse=True)
def cpu_and_no_game(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(Rng,'__init__',lambda *_a,**_k:pytest.fail('Synthetic PPO tests cannot construct native RNG'))


def assignments(n):
    # Existing fixture seed42 is a fake backend reset; no game or seed allocation.
    return [dict(assignment_id=f'synthetic_{i}',external_origin=42) for i in range(n)]


def trainer(n=2,**kw):
    cfg=PPOConfig(runs_per_rollout=n,epochs=2,minibatch_size=3,max_card_transitions=64,**kw)
    return CardPPO(init_seed=7,action_seed=11,minibatch_seed=17,config=cfg,provenance={'synthetic':True})


def factory(fake_boundary,outcomes, *, dependent=False,interrupt=False,storage_failure=False):
    created=[]
    @contextmanager
    def open_case(a):
        i=int(a['assignment_id'].split('_')[-1]);outcome=outcomes[i]
        steps=('death',) if outcome=='zero' else ('card',outcome)
        env=fake_boundary(steps,initially_card=outcome!='zero',run_id_prefix=a['assignment_id'])
        created.append(env)
        choose=env.controller.choose
        def pick(native,obs):
            if dependent and len(native.steps)==1:
                native.steps[0]='boss_clear' if native.selected[-1].get('index')==1 else 'death'
            return choose(native,obs)
        env.controller.choose=pick
        if interrupt:
            original=env.controller.step
            def step(native,decision):
                if len(native.steps)==1:raise KeyboardInterrupt('synthetic interruption')
                return original(native,decision)
            env.controller.step=step
        if storage_failure:
            append=env.journal.append
            def fail(kind,**row):
                if kind=='decision':raise OSError('synthetic storage failure')
                return append(kind,**row)
            env.journal.append=fail
        try:yield env
        finally:env.close()
    open_case.created=created
    return open_case


@pytest.mark.parametrize('legal',[(0,),(16,),(0,1),(0,1,16)])
def test_masked_normalization_and_legal_sampling(legal):
    model=CardActorCritic();obs=encode_public(public_fixture());mask=np.zeros(17,bool);mask[list(legal)]=True
    dist,value=model(observation_tensors(obs),mask[None])
    assert torch.isfinite(dist.entropy()).all() and torch.isfinite(value).all()
    assert abs(float(dist.probs.sum().detach())-1)<1e-6 and not dist.probs[0,~mask].any()
    assert torch.allclose(dist.probs[0,mask],torch.full((len(legal),),1/len(legal)))
    rng=torch.Generator().manual_seed(9)
    for _ in range(40):
        action,lp,v=model.sample(obs,mask,rng)
        assert action in legal and np.isfinite(v) and abs(lp+np.log(len(legal)))<1e-6


def test_all_masked_padding_unknown_and_hidden_features_rejected():
    model=CardActorCritic();obs=encode_public(public_fixture());mask=np.zeros((1,17),bool)
    with pytest.raises(ValueError):model(observation_tensors(obs),mask)
    mask[0,8]=True
    with pytest.raises(ValueError,match='padding'):model(observation_tensors(obs),mask)
    mask[0,8]=False;mask[0,0]=True
    corrupt=copy.deepcopy(obs);corrupt['candidates'][0,1]=9999
    with pytest.raises(ValueError,match='token'):model(observation_tensors(corrupt),mask)
    with pytest.raises(ValueError):model(observation_tensors(dict(obs,future_queue=[])),mask)
    corrupt=copy.deepcopy(obs);corrupt['run'][0]=np.nan
    with pytest.raises(ValueError):observation_tensors(corrupt)


def test_candidate_permutation_equivariance_and_unchanged_schema():
    model=CardActorCritic();obs=encode_public(public_fixture());mask=np.zeros(17,bool);mask[[0,1,16]]=True
    with torch.no_grad():model.actor[-1].weight.fill_(.1);model.skip[-1].weight.fill_(.1)
    before,v=model(observation_tensors(obs),mask[None])
    swapped=copy.deepcopy(obs);swapped['candidates'][[0,1]]=swapped['candidates'][[1,0]]
    after,w=model(observation_tensors(swapped),mask[None])
    assert torch.allclose(before.probs[:,[0,1,16]],after.probs[:,[1,0,16]],atol=1e-6)
    assert torch.equal(v,w) and model.architecture()['input_features']==2810
    assert model.architecture()['actions']==17 and model.architecture()['schema_sha256']==SCHEMA_HASH


@pytest.mark.parametrize('outcome,expected',[('boss_clear',1),('death',-1),('timeout',-1)])
def test_complete_credit_uses_emitted_reward_once_and_original_sample(fake_boundary,outcome,expected):
    t=trainer(1);f=factory(fake_boundary,[outcome])
    rollout=t.collect(assignments(1),f)
    assert len(rollout.records)==2 and [r.reward for r in rollout.records]==[0,expected]
    assert [r.mc_return for r in rollout.records]==[expected,expected]
    assert [r.advantage for r in rollout.records]==[expected-r.old_value for r in rollout.records]
    events=f.created[0].journal.events
    samples=[e for e in events if e['kind']=='ppo_sample'];decisions=[e for e in events if e['kind']=='decision']
    assert len(samples)==len(decisions)==len(f.created[0].native_env.selected)==2
    for r,s,d in zip(rollout.records,samples,decisions):
        assert r.action==s['selected_action']==d['selected_action']
        assert r.old_log_probability==s['old_log_probability']==d['log_probability']
        assert r.old_value==s['old_value']==d['value_estimate']
        assert s['mask_sha256']==r.mask_sha256 and d['policy_version']==rollout.policy_version
    t.update(rollout)


def test_timeouts_ignore_large_terminal_critic_and_episodes_do_not_exchange_credit(fake_boundary):
    t=trainer(2)
    with torch.no_grad():t.model.critic[-1].bias.fill_(50)
    r=t.collect(assignments(2),factory(fake_boundary,['boss_clear','timeout']))
    assert [x.mc_return for x in r.records]==[1,1,-1,-1]
    assert [x.old_value for x in r.records]==[50]*4
    assert [x.advantage for x in r.records]==[-49,-49,-51,-51]


def test_zero_card_death_has_no_fake_transition_or_optimizer_step(fake_boundary):
    t=trainer(2);f=factory(fake_boundary,['zero','zero'])
    r=t.collect(assignments(2),f)
    assert not r.records and all(e['terminal_on_reset'] for e in r.episodes)
    assert all(e['episodic_return']==-1 and e['emitted_reward']==0 for e in r.episodes)
    receipt=t.update(r)
    assert receipt['empty_batch'] and receipt['optimizer_steps']==0 and receipt['completed_episodes']==2
    assert all(not any(e['kind']=='decision' for e in env.journal.events) for env in f.created)


@pytest.mark.parametrize('kind',['unsupported','native_error','interrupt','storage'])
def test_failed_or_interrupted_collection_stops_without_replacement(fake_boundary,kind):
    t=trainer(3)
    f=factory(fake_boundary,[kind if kind in ('unsupported','native_error') else 'death','death','death'],
        interrupt=kind=='interrupt',storage_failure=kind=='storage')
    with pytest.raises(CollectionFailure) as caught:t.collect(assignments(3),f)
    assert len(f.created)==1 and not caught.value.partial.complete
    assert all(r.mc_return is None for r in caught.value.partial.records)
    assert t.optimizer_steps==0 and t.phase=='failed'
    with pytest.raises(RuntimeError):t.update(caught.value.partial)
    with pytest.raises(RuntimeError):t.save(Path('must-not-write.pt'))


def test_earlier_completed_episodes_do_not_make_failed_rollout_trainable(fake_boundary):
    t=trainer(3);f=factory(fake_boundary,['boss_clear','unsupported','death'])
    with pytest.raises(CollectionFailure) as caught:t.collect(assignments(3),f)
    assert len(f.created)==2 and len(caught.value.partial.episodes)==1
    assert not caught.value.partial.complete and t.optimizer_steps==0


def test_buffer_bound_stops_without_truncating_credit(fake_boundary):
    t=trainer(2);t.config=replace(t.config,max_card_transitions=1)
    f=factory(fake_boundary,['death','death'])
    with pytest.raises(CollectionFailure):t.collect(assignments(2),f)
    assert len(f.created)==1 and not t.optimizer.state


def test_all_loss_advantage_normalization_is_safe(fake_boundary):
    a,sd=normalize_advantages(torch.tensor([-1.,-1.,-1.]))
    assert sd==0 and not a.any() and torch.isfinite(a).all()
    t=trainer(2);r=t.collect(assignments(2),factory(fake_boundary,['death','death']))
    result=t.update(r)
    assert result['all_loss_episodes'] and result['advantage_sd']==0
    assert result['policy_loss']==0 and np.isfinite(result['critic_loss'])


def test_actor_and_critic_can_change_with_valid_synthetic_ppo_and_one_step_path(fake_boundary,monkeypatch):
    t=trainer(16);r=t.collect(assignments(16),factory(fake_boundary,['death']*16,dependent=True))
    assert {e['episodic_return'] for e in r.episodes}=={-1,1}
    before=policy_digest(t.model);actor=t.model.actor[-1].weight.detach().clone()
    count=[];original=t.optimizer.step
    def step(*a,**k):count.append(1);return original(*a,**k)
    monkeypatch.setattr(t.optimizer,'step',step)
    result=t.update(r)
    assert result['optimizer_steps']==result['minibatches']==len(count)>0
    assert result['policy_before']==before and result['policy_after']!=before
    assert not torch.equal(actor,t.model.actor[-1].weight)
    assert result['clipped_gradient_norm']<=t.config.gradient_cap+1e-5
    with pytest.raises(RuntimeError):t.update(r)


@pytest.mark.parametrize('mutation',['mask','observation','logp','value','policy','reward'])
def test_on_policy_recomputation_rejects_mutation_before_optimization(fake_boundary,mutation):
    t=trainer(1);r=t.collect(assignments(1),factory(fake_boundary,['death']));x=r.records[0]
    if mutation=='mask':x.mask[16]=False
    elif mutation=='observation':x.observation['run'][0]+=1
    elif mutation=='logp':x.old_log_probability-=.1
    elif mutation=='value':x.old_value+=.1;x.advantage=x.mc_return-x.old_value
    elif mutation=='reward':x.reward=1
    else:
        with torch.no_grad():t.model.actor[-1].bias.add_(1)
    with pytest.raises(ValueError):t.update(r)
    assert t.optimizer_steps==0


def test_checkpoint_reload_restores_optimizer_rng_and_clean_continuation(fake_boundary,tmp_path):
    t=trainer(2);t.update(t.collect(assignments(2),factory(fake_boundary,['boss_clear','death'])))
    path=tmp_path/'card.pt';t.save(path,run_state={'cursor':2,'owner_registry':{}})
    restored,state=CardPPO.load(path,expected_provenance={'synthetic':True})
    assert state['cursor']==2 and policy_digest(restored.model)==policy_digest(t.model)
    assert restored.optimizer_steps==t.optimizer_steps
    assert torch.equal(restored.action_rng.get_state(),t.action_rng.get_state())
    assert torch.equal(restored.minibatch_rng.get_state(),t.minibatch_rng.get_state())
    for agent in (t,restored):
        agent.update(agent.collect(assignments(2),factory(fake_boundary,['boss_clear','death'])))
    assert policy_digest(t.model)==policy_digest(restored.model)
    for key,value in t.optimizer.state_dict()['state'].items():
        for field,v in value.items():
            w=restored.optimizer.state_dict()['state'][key][field]
            assert torch.equal(v,w) if isinstance(v,torch.Tensor) else v==w
    with pytest.raises(FileExistsError):t.save(path)
    with pytest.raises(ValueError):CardPPO.load(path,expected_provenance={'synthetic':False})


def test_checkpoint_no_mid_rollout_save_and_hash_integrity(fake_boundary,tmp_path):
    t=trainer(1);r=t.collect(assignments(1),factory(fake_boundary,['death']))
    with pytest.raises(RuntimeError):t.save(tmp_path/'unsafe.pt')
    t.update(r);path=tmp_path/'good.pt';t.save(path)
    with path.open('ab') as f:f.write(b'corrupt')
    with pytest.raises(ValueError,match='hash mismatch'):CardPPO.load(path,expected_provenance={'synthetic':True})


def test_rng_streams_are_owned_and_global_rng_is_not_consumed(fake_boundary):
    before=torch.random.get_rng_state().clone()
    t=trainer(2);t.update(t.collect(assignments(2),factory(fake_boundary,['boss_clear','death'])))
    assert torch.equal(before,torch.random.get_rng_state())
    x=trainer(2);y=trainer(2)
    a=x.collect(assignments(2),factory(fake_boundary,['boss_clear','death']))
    b=y.collect(assignments(2),factory(fake_boundary,['boss_clear','death']))
    assert [r.action for r in a.records]==[r.action for r in b.records]
    x.update(a);y.update(b);assert policy_digest(x.model)==policy_digest(y.model)


def test_compact_training_journal_streams_and_preserves_separate_counters(tmp_path):
    j=CardPPOJournal(tmp_path)
    j.append('run_start',run_id='synthetic')
    for _ in range(200):j.append('native_attempt',public_before={'huge':'discarded'})
    j.append('native_executed');j.append('native_accepted')
    j.append('run_end',run_id='synthetic',outcome='death',terminal_reward=-1)
    assert not hasattr(j,'events') and j.accounting()['native_attempted']==200
    j.close()
    assert len((tmp_path/'events.jsonl').read_text().splitlines())==2


def test_invalid_config_and_nonfinite_model_rejected():
    with pytest.raises(ValueError):PPOConfig(gamma=.99).validate()
    with pytest.raises(ValueError):PPOConfig(gae_lambda=.95).validate()
    model=CardActorCritic()
    with torch.no_grad():model.actor[-1].bias.fill_(float('nan'))
    mask=np.zeros((1,17),bool);mask[0,[0,1,16]]=True
    with pytest.raises(FloatingPointError):model(observation_tensors(encode_public(public_fixture())),mask)


def test_cli_help_and_missing_seal_cannot_open_training(tmp_path,monkeypatch):
    from scripts import train_card_ppo as cli
    metadata=cli.describe()
    assert metadata['architecture']['input_features']==2810 and metadata['allocation_supported'] is False
    assert metadata['architecture']['trainable_parameters']<100000
    path=tmp_path/'unapproved.json';path.write_text('{}')
    with pytest.raises(ValueError):cli.verify_plan(path,'0'*64)
    assert not (tmp_path/'training_opened.json').exists()


@pytest.mark.parametrize('failure',[False,True])
def test_runner_synthetic_receipts_and_fail_stop(fake_boundary,tmp_path,monkeypatch,failure):
    """Exercise real runner/collector/SGD/storage; replace all native construction."""
    import json
    from dataclasses import asdict
    from scripts import train_card_ppo as cli
    directory=tmp_path/'plan';directory.mkdir()
    path=directory/'manifest.json';path.write_text('{}')
    for name,value in [('history',[]),('hard',[]),('owners',{})]:
        (directory/f'{name}.json').write_text(json.dumps(value))
    controllers=cli.controller_provenance()  # Read-only source/checkpoint identities.
    plan=dict(controllers=controllers,learner_sources=cli.learner_sources(),runtime=cli.protocol.runtime(),
        history_file='history.json',hard_reservations_file='hard.json',owner_reservations_file='owners.json',
        ppo=asdict(trainer(2).config),model=asdict(cli.ModelConfig()),updates=1,checkpoints=[0,1],
        roots=[dict(name='synthetic',init_seed=7,action_seed=11,minibatch_seed=17,assignments=assignments(2))])
    monkeypatch.setattr(cli,'verify_plan',lambda *_:copy.deepcopy(plan))
    loaded=[]
    monkeypatch.setattr(cli,'load_frozen_combat',lambda:loaded.append('one resident sentinel') or object())
    monkeypatch.setattr(cli,'verify_frozen_combat',lambda _:None)
    monkeypatch.setattr(cli,'StrategicDispatchRunEnv',lambda **_:None)
    monkeypatch.setattr(cli,'Act1Env',lambda _:None)
    monkeypatch.setattr(cli,'PublicTraceAdapter',lambda *_,**__:None)
    monkeypatch.setattr(cli,'MatchedControllerV2',lambda *_:None)
    monkeypatch.setattr(cli,'TraceController',lambda _:None)
    created=[]
    def boundary(*_,**kwargs):
        i=len(created);created.append(i)
        return fake_boundary(('card','unsupported' if failure else ('boss_clear' if i==0 else 'death')),**kwargs)
    monkeypatch.setattr(cli,'CardDecisionEnv',boundary)
    output=tmp_path/'synthetic_runner'
    if failure:
        with pytest.raises(RuntimeError,match='stopped, no retry'):cli.execute(path,output,'synthetic-only')
    else:cli.execute(path,output,'synthetic-only')
    receipt=json.loads((output/'receipt.json').read_text())
    assert len(loaded)==1 and (directory/'training_opened.json').exists()
    assert receipt['frozen_combat_verified'] is True
    if failure:
        assert len(created)==1 and receipt['status']=='STOP_FOR_REVIEW'
        assert receipt['total_optimizer_steps']==0
        error=json.loads((output/'collection_failure.json').read_text())
        assert error['training_eligible'] is False
        events=[json.loads(x) for x in (output/'synthetic'/'synthetic_0'/'events.jsonl').read_text().splitlines()]
        assert any(e.get('terminal_reward','absent') is None for e in events)
    else:
        assert receipt['status']=='complete' and len(created)==2
        assert receipt['complete_runs_used_in_updates']==2 and receipt['total_card_transitions']==4
        assert receipt['total_optimizer_steps']==4
        assert (output/'synthetic'/'checkpoint_001.pt.sha256').exists()
        update=json.loads((output/'synthetic'/'update_001.json').read_text())
        assert [e['episodic_return'] for e in update['episodes']]==[1.,-1.]
        assert update['policy_before']!=update['policy_after']
    hashes=json.loads((output/'output_hashes.json').read_text())
    assert all(cli.protocol.sha(output/p)==h for p,h in hashes.items())
    with pytest.raises(FileExistsError):cli.execute(path,output,'synthetic-only')


def test_target_kl_stops_remaining_steps(fake_boundary):
    t=trainer(2,target_kl=1e-12)
    result=t.update(t.collect(assignments(2),factory(fake_boundary,['boss_clear','death'],dependent=True)))
    assert result['target_kl_stopped'] and 0<result['optimizer_steps']<4


@pytest.mark.parametrize('mutation',[None,'schema','controller','owner','history','opened','validation'])
def test_future_plan_gate_metadata_only(tmp_path,monkeypatch,mutation):
    """Synthetic seal fixtures only, never a research seed allocation."""
    import json
    from dataclasses import asdict
    from scripts import train_card_ppo as cli
    p=cli.protocol
    monkeypatch.setattr(p,'source_hashes',lambda:{'synthetic':'fixture'})
    monkeypatch.setattr(p,'hard_reservations',lambda:set())
    monkeypatch.setattr(p,'extend_history',lambda **_:(set([42]) if mutation=='history' else set(),None,None))
    monkeypatch.setattr(p,'input_paths',lambda **_:[])
    monkeypatch.setattr(p,'check_binding',lambda _:None)
    owners={str(s):'origin:42' for s in p.projected(42)}
    root=dict(name='synthetic',init_seed=7,action_seed=11,minibatch_seed=17,
        assignments=[dict(assignment_id='fixture',external_origin=42,native_origin=cli.check_seed(42,(42,)),projected_streams=sorted(p.projected(42)))])
    for k in ('init_seed','action_seed','minibatch_seed'):owners[str(root[k])]=f'learner:synthetic:{k}'
    if mutation=='owner':owners[str(7)]='wrong-owner'
    for name,value in [('history',[]),('hard',[]),('owners',owners)]:
        (tmp_path/f'{name}.json').write_text(json.dumps(value))
    plan=dict(version=cli.PLAN_VERSION,role='development-training-only',authorization_reference='SYNTHETIC TEST ONLY',
        allocation_projection=p.projection_contract(),
        canonical_plan_directory=str(tmp_path.resolve()),schema_sha256=SCHEMA_HASH,task=cli.TASK_VERSION,
        gameplay=cli.GAMEPLAY_REVISION,support=cli.CARD_SUPPORT_CONTRACT,trainer=cli.TRAINER_VERSION,
        runtime=p.runtime(),learner_sources=cli.learner_sources(),source_manifest=p.source_hashes(),
        controllers=cli.controller_provenance(),ppo=asdict(trainer(1).config),model=asdict(cli.ModelConfig()),
        mode='smoke',updates=1,checkpoints=[0,1],validation_during_training=False,
        history_file='history.json',hard_reservations_file='hard.json',owner_reservations_file='owners.json',
        historical_inputs=[dict(path='SYNTHETIC')],roots=[root])
    if mutation=='schema':plan['schema_sha256']='wrong'
    if mutation=='controller':plan['controllers']={}
    if mutation=='validation':plan['validation_during_training']=True
    if mutation=='opened':(tmp_path/'training_opened.json').write_text('{}')
    path=tmp_path/'manifest.json';path.write_text(json.dumps(plan));digest=p.sha(path)
    (tmp_path/'seal.json').write_text(json.dumps(dict(manifest_sha256=digest,
        artifacts={f'{n}.json':p.sha(tmp_path/f'{n}.json') for n in ('history','hard','owners')})))
    if mutation is None:assert cli.verify_plan(path,digest)==plan
    else:
        with pytest.raises(ValueError):cli.verify_plan(path,digest)
