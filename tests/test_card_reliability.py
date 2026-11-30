"""Synthetic fixed-actor qualification tests; no natural episodes/optimization."""
from contextlib import contextmanager
import copy
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
# Import policy classes before optimizer-forbidding fixtures, so library default
# arguments do not capture a temporary monkeypatch used by this test module.
import sb3_contrib

from scripts import card_reliability as q
from sts2_env.core.rng import Rng
from sts2_env.gym_env.card_ppo_model import policy_digest
from tests.test_card_selection_readiness import fake_boundary,public_fixture
from sts2_env.gym_env.card_selection_observation import encode_public


@pytest.fixture(autouse=True)
def no_native_or_optimizer(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(Rng,'__init__',lambda *_a,**_k:pytest.fail('No actual native RNG'))
    monkeypatch.setattr(torch.optim,'Adam',lambda *_a,**_k:pytest.fail('No optimizer allowed'))
    monkeypatch.setattr(torch.optim.Optimizer,'__init__',lambda *_a,**_k:pytest.fail('No actual optimizer allowed'))
    monkeypatch.setattr(torch.optim.Optimizer,'step',lambda *_a,**_k:pytest.fail('No optimizer step allowed'))


def test_deterministic_original_architecture_and_real_sampling():
    global_before=torch.random.get_rng_state().clone()
    a=q.initialize(5);b=q.initialize(5)
    assert torch.equal(global_before,torch.random.get_rng_state())
    assert policy_digest(a)==policy_digest(b)
    assert a.architecture()['trainable_parameters']==36453
    assert a.architecture()['input_features']==2810 and a.architecture()['actions']==17
    obs=encode_public(public_fixture());mask=np.zeros(17,bool);mask[[0,1,16]]=True
    g=torch.Generator().manual_seed(6);before=policy_digest(a)
    actions=[a.sample(obs,mask,g)[0] for _ in range(80)]
    assert set(actions)=={0,1,16} and policy_digest(a)==before
    g2=torch.Generator().manual_seed(6)
    assert actions==[b.sample(obs,mask,g2)[0] for _ in range(80)]


def test_frozen_v1_inference_creates_no_actual_optimizer():
    model=q.load_frozen_combat()
    assert isinstance(model.policy.optimizer,q.NoUpdateOptimizer)
    mask=np.zeros(115,bool);mask[0]=True
    action,_=model.predict(np.zeros(217,np.float32),action_masks=mask,deterministic=True)
    assert int(action)==0
    q.verify_frozen_combat(model)
    with pytest.raises(RuntimeError,match='forbids'):model.policy.optimizer.step()


def test_prospective_ownership_is_durable_before_completion(monkeypatch):
    monkeypatch.setattr(q.p,'projected',lambda v:{v,v+10000})
    monkeypatch.setattr(q.p,'native_origin',lambda v:v+10000)
    rows=[]
    def interrupted(row):
        rows.append(row)
        if row['kind']=='origin_reserved':raise OSError('synthetic allocation interruption')
    with pytest.raises(OSError):q.allocate(set(),set(),start=1000,rng_start=5,ledger=interrupted)
    assert [r['kind'] for r in rows]==['rng_reserved','rng_reserved','origin_reserved']
    assert rows[-1]['projected_streams']==[1000,11000]


def test_phase10_rejection_witnesses_and_ledger_are_deterministic(monkeypatch):
    monkeypatch.setattr(q.p,'projected',lambda v:{v,v+10000})
    monkeypatch.setattr(q.p,'native_origin',lambda v:v+10000)
    rows=[]
    a=q.allocate({1000,11001},set(),count=1,start=1000,rng_start=5,limit=3,ledger=rows.append)
    assert [r['external_origin'] for r in a['rejected']]==[1000,1001]
    assert a['rejected'][0]['witness']==dict(value=1000,reasons=['historical'],previous_owner=None)
    assert a['rejected'][1]['witness']==dict(value=11001,reasons=['historical'],previous_owner=None)
    assert len([r for r in rows if r['kind']=='origin_rejected'])==2
    assert a['assignments'][0]['external_origin']==1002
    assert q.allocate({1000,11001},set(),count=1,start=1000,rng_start=5,limit=3)==a


def test_interrupted_preparation_cannot_allocate_alternative(tmp_path):
    (tmp_path/'prospective_allocations.jsonl').write_text('{"synthetic":true,"interrupted":true}\n')
    with pytest.raises(ValueError,match='reconcile'):
        q.prepare(tmp_path,output=tmp_path/'not-created')
    assert not (tmp_path/'not-created').exists()


def test_reviewed_seedless_fixture_is_exact_not_a_seed_exemption(tmp_path,monkeypatch):
    catalogue=q.p.load(q.p.ROOT/'sts2_env/gym_env/schemas/reviewed_seedless_parser_fixtures_v1.json')
    path=q.p.ROOT/next(iter(catalogue));values={12345}
    q.p.file_seeds(path,values);assert values=={12345}
    other=tmp_path/'unreviewed.bin';other.write_bytes(path.read_bytes())
    assert not q.p.reviewed_seedless_parser_fixture(other)
    original=q.p.sha
    monkeypatch.setattr(q.p,'sha',lambda p:'0'*64 if p==path else original(p))
    with pytest.raises(ValueError,match='fixture changed'):q.p.file_seeds(path,set())


def test_preallocation_error_requires_explicit_review(tmp_path):
    q.p.write(tmp_path/'preparation_error.json',{'synthetic':True})
    with pytest.raises(ValueError,match='Explicit review'):
        q.prepare(tmp_path,output=tmp_path/'never-created')
    assert not (tmp_path/'prospective_allocations.jsonl').exists()


@pytest.mark.parametrize('outcome',['death','boss_clear','timeout'])
@pytest.mark.parametrize('zero_cards',[False,True])
def test_synthetic_valid_endpoints_and_zero_card_count(tmp_path,fake_boundary,outcome,zero_cards):
    journal=q.ReliabilityJournal(tmp_path)
    env=fake_boundary((outcome,),initially_card=not zero_cards,journal=journal)
    model=q.initialize(5);before=policy_digest(model)
    result=q.collect_case(model,torch.Generator().manual_seed(6),dict(external_origin=42,assignment_id='synthetic'),env)
    assert result['outcome']==outcome and result['card_transitions']==(0 if zero_cards else 1)
    assert result['terminal_reward']==(1 if outcome=='boss_clear' else -1)
    assert not result['training_eligible'] and policy_digest(model)==before
    env.close()


def test_route_logging_is_public_and_streamed(tmp_path):
    j=q.ReliabilityJournal(tmp_path)
    for phase in ('MAP_CHOICE','EVENT','SHOP','COMBAT'):
        j.append('native_attempt',public_before=dict(phase=phase,floor=3,room='visible'))
    assert set(j.route_categories)=={'MAP_CHOICE','EVENT','SHOP','COMBAT'}
    assert j.counts['qualification_route']==4 and j.counts['native_attempt']==4
    j.close()


def test_allocator_and_owner_verifier_are_metadata_only(monkeypatch):
    p=q.p
    monkeypatch.setattr(p,'projected',lambda v:{v,v+10000})
    monkeypatch.setattr(p,'native_origin',lambda v:v+10000)
    monkeypatch.setattr(p,'protected',lambda v:v==10001)
    monkeypatch.setattr(p,'opened',lambda v:v==10002)
    a=q.allocate({10003},{10004},start=10000,rng_start=20,count=256,limit=300)
    assert len(a['assignments'])==256
    assert [r['external_origin'] for r in a['rejected']]==[10001,10002,10003,10004]
    assert a['rng']==dict(initialization=20,action_sampling=21)
    plan=dict(assignments=a['assignments'],rng=a['rng'])
    q.verify_allocations(plan,{10003},{10004},a['owners'])
    owners=a['owners'].copy();owners[str(a['assignments'][-1]['external_origin'])]='foreign'
    with pytest.raises(ValueError):q.verify_allocations(plan,set(),set(),owners)
    with pytest.raises(ValueError):q.verify_allocations(plan,{a['assignments'][-1]['external_origin']},set(),a['owners'])


@pytest.mark.parametrize('outcomes',[['death','boss_clear','timeout'],['death','native_error','boss_clear'],['unsupported','death','death'],['storage_error','death','death']])
def test_one_attempt_no_updates_and_first_error(tmp_path,monkeypatch,fake_boundary,outcomes):
    directory=tmp_path/'plan';directory.mkdir();output=tmp_path/'out'
    model=q.initialize(5);digest=policy_digest(model)
    torch.save(dict(state_dict=model.state_dict()),directory/'fixed_actor.pt')
    plan=dict(canonical_output_directory=str(output),rng=dict(initialization=5,action_sampling=6),
        actor_sha256=digest,controllers={'synthetic':True},assignments=[dict(assignment_id=f'synthetic{i}',external_origin=42) for i in range(3)])
    for name in ('history_values.json','hard_reservations.json'):q.p.write(directory/name,[])
    q.p.write(directory/'owner_reservations.json',{})
    monkeypatch.setattr(q,'COUNT',3)
    monkeypatch.setattr(q,'verify',lambda *_:plan)
    monkeypatch.setattr(q,'load_frozen_combat',lambda:object())
    monkeypatch.setattr(q,'verify_frozen_combat',lambda _:None)
    monkeypatch.setattr(q,'controller_provenance',lambda:{'synthetic':True})
    calls=[]
    @contextmanager
    def case(a,folder,*_):
        calls.append(a['assignment_id']);journal=q.ReliabilityJournal(folder)
        env=fake_boundary((outcomes[len(calls)-1],),journal=journal,allowed_seeds=(a['external_origin'],),run_id_prefix=a['assignment_id'])
        if outcomes[len(calls)-1]=='storage_error':
            original=journal.append
            def storage(kind,**record):
                if kind=='qualification_sample':raise OSError('synthetic storage failure')
                return original(kind,**record)
            journal.append=storage
        try:yield env
        finally:env.close()
    monkeypatch.setattr(q,'native_case',case)
    if any(x in outcomes for x in ('native_error','unsupported','storage_error')):
        with pytest.raises(RuntimeError,match='STOP_FOR_REVIEW'):q.execute(directory/'manifest.json','synthetic',output)
        assert len(calls)==(2 if 'native_error' in outcomes else 1)
    else:q.execute(directory/'manifest.json','synthetic',output)
    receipt=q.p.load(output/'receipt.json')
    assert receipt['optimizer_steps']==receipt['policy_updates']==0 and receipt['actor_unchanged']
    assert receipt['assigned']==receipt['completed']+receipt['failed']+receipt['not_run']==3
    assert all(not r['training_eligible'] for r in receipt['results'])
    if receipt['failed']:
        failed=q.p.load(output/f'synthetic{len(calls)-1}'/'receipt.json')
        assert failed['terminal_reward'] is None and not failed['training_eligible']
        ref=receipt['failure_evidence']
        assert ref['version']=='card-reliability-error-reference-1'
        assert ref['assignment_id']==f'synthetic{len(calls)-1}'
        assert ref['events']['sha256']==q.p.sha(output/ref['events']['path'])
        assert ref['case_receipt']['sha256']==q.p.sha(output/ref['case_receipt']['path'])
        assert 'no_native_step_error_record' in ref['missing_evidence']  # Fake backend has no native logger.
    else:assert 'failure_evidence' not in receipt
    assert (output/'output_hashes.json').exists()
    with pytest.raises(FileExistsError):q.execute(directory/'manifest.json','synthetic',output)


@pytest.fixture
def sealed_synthetic(tmp_path,monkeypatch):
    import zipfile
    p=q.p;directory=tmp_path/'plan';directory.mkdir()
    monkeypatch.setattr(q,'sources',lambda:{})
    monkeypatch.setattr(p,'runtime',lambda:{'synthetic':True})
    monkeypatch.setattr(p,'input_paths',lambda **_:[])
    monkeypatch.setattr(p,'extend_history',lambda **_:(set(),[],{}))
    monkeypatch.setattr(q.role_history,'collect',lambda **_:(set(),[],{}))
    monkeypatch.setattr(q,'retirement',lambda **_:(set(),{}))
    monkeypatch.setattr(p,'native_origin',lambda v:v+10000)
    monkeypatch.setattr(p,'projected',lambda v:{v,v+10000})
    monkeypatch.setattr(p,'protected',lambda _:False);monkeypatch.setattr(p,'opened',lambda _:False)
    combat=tmp_path/'combat.zip'
    with zipfile.ZipFile(combat,'x'):pass
    controllers=dict(combat_checkpoint=str(combat),checkpoint_sha256=p.sha(combat))
    monkeypatch.setattr(q,'controller_provenance',lambda:controllers)
    a=q.allocate(set(),set(),start=1000,rng_start=5,limit=300)
    model=q.initialize(a['rng']['initialization']);digest=policy_digest(model)
    torch.save(dict(state_dict=model.state_dict(),tensor_sha256=digest,initialization_seed=a['rng']['initialization']),directory/'fixed_actor.pt')
    plan=dict(version=q.VERSION,role='development-reliability-only',contract=q.CONTRACT,
        allocation_projection=p.projection_contract(),diagnostics=q.NATIVE_ERROR_DIAGNOSTICS,
        schema_sha256=q.SCHEMA_HASH,task=q.TASK_VERSION,gameplay=q.GAMEPLAY_REVISION,support=q.CARD_SUPPORT_CONTRACT,
        canonical_plan_directory=str(directory),canonical_output_directory=str(tmp_path/'out'),authorization_reference='SYNTHETIC',
        runtime=p.runtime(),history_contract=q.role_history.contract(),dependencies_sha256=p.digest(q.dependencies()),model=__import__('dataclasses').asdict(q.ModelConfig()),
        sources={},controllers=controllers,rng=a['rng'],assignments=a['assignments'],actor_sha256=digest,architecture=model.architecture())
    for name,value in [('historical_inputs.json',[]),('history_values.json',[]),('hard_reservations.json',[]),
        ('retirement.json',{'stopped_files':{}}),('owner_reservations.json',a['owners'])]:p.write(directory/name,value)
    with zipfile.ZipFile(directory/'source_snapshot.zip','x'):pass
    return directory,plan


@pytest.mark.parametrize('mutation',[None,'schema','source','controller','contract','projection','owner','history','actor','opened','output','hash'])
def test_sealed_consumer_rejects_drift(sealed_synthetic,mutation,monkeypatch):
    directory,plan=sealed_synthetic;p=q.p
    if mutation=='schema':plan['schema_sha256']='bad'
    if mutation=='source':plan['sources']={'bad':'bad'}
    if mutation=='controller':plan['controllers']={}
    if mutation=='contract':plan['contract']=dict(plan['contract'],optimizer_steps=1)
    if mutation=='projection':plan['allocation_projection']={}
    if mutation=='owner':
        owners=p.load(directory/'owner_reservations.json');owners['5']='foreign'
        (directory/'owner_reservations.json').write_text(__import__('json').dumps(owners))
    if mutation=='history':(directory/'history_values.json').write_text('[1000]')
    if mutation=='actor':plan['actor_sha256']='bad'
    if mutation=='opened':p.write(directory/'qualification_opened.json',{})
    if mutation=='output':__import__('pathlib').Path(plan['canonical_output_directory']).mkdir()
    p.write(directory/'manifest.json',plan);digest=p.sha(directory/'manifest.json')
    p.write(directory/'seal.json',dict(manifest_sha256=digest,artifacts={x.name:p.sha(x) for x in directory.iterdir() if x.is_file()}))
    if mutation is None:assert q.verify(directory/'manifest.json',digest)==plan
    else:
        with pytest.raises(ValueError):q.verify(directory/'manifest.json','wrong' if mutation=='hash' else digest)
