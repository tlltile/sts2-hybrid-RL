"""Pure metadata retirement/output gates; no environment or PPO update."""
import copy
import json
from pathlib import Path
import zipfile
import pytest

from sts2_env.core.rng import Rng
from sts2_env.gym_env.card_ppo_reservations import stopped_card_pilot,sha
from scripts import train_card_ppo as runner
from scripts.prepare_card_ppo_pilot import allocate,ROOTS


@pytest.fixture(autouse=True)
def no_execution(monkeypatch):
    monkeypatch.setattr(Rng,'__init__',lambda *_a,**_k:pytest.fail('Metadata tests cannot construct native RNG'))
    monkeypatch.setattr(runner,'load_frozen_combat',lambda:pytest.fail('Metadata tests cannot load/execute Combat'))


def write(path,value):path.write_text(json.dumps(value),encoding='utf-8')


@pytest.fixture
def retired(tmp_path):
    plan=tmp_path/'output/phase7e3_scratch_protocol_v1';plan.mkdir(parents=True)
    run=tmp_path/'output/phase7e3_scratch_training_v1';run.mkdir()
    owners={};roots=[]
    for i in range(3):
        r=dict(name=f'old_r{i}',init_seed=10+i*3,action_seed=11+i*3,minibatch_seed=12+i*3)
        r['assignments']=[dict(assignment_id=f'old_r{i}_a{j}',external_origin=o,native_origin=o+100,
            projected_streams=[o,o+100]) for j,o in enumerate([101,102])]
        for key in ('init_seed','action_seed','minibatch_seed'):owners[str(r[key])]=f'learner:{r["name"]}:{key}'
        for a in r['assignments']:
            for value in a['projected_streams']:owners[str(value)]=f'matched-training-origin:{a["external_origin"]}'
        roots.append(r)
    owners['90']='development-validation-action-master'
    cases=[dict(action_seed=v,rng_owner=f'old-validation:{v}') for v in [91,92,93,94]]
    for c in cases:owners[str(c['action_seed'])]=c['rng_owner']
    manifest=dict(roots=roots,source_manifest={})
    write(plan/'manifest.json',manifest);write(plan/'owner_reservations.json',owners)
    write(plan/'validation_protocol.json',dict(action_master=90,schedule=cases))
    write(plan/'source_manifest.json',{})
    with zipfile.ZipFile(plan/'source_snapshot.zip','x'):pass
    write(plan/'seal.json',dict(manifest_sha256=sha(plan/'manifest.json'),
        artifacts={p.name:sha(p) for p in plan.iterdir() if p.is_file()}))
    (run/'configuration.json').write_bytes((plan/'manifest.json').read_bytes())
    write(run/'runtime_rng_registry.json',dict(owners,**{'1000':'matched-training-origin:101'}))
    write(run/'receipt.json',dict(status='STOP_FOR_REVIEW',total_optimizer_steps=0,updates=[]))
    write(run/'collection_failure.json',dict(training_eligible=False,complete=False,partial_card_transitions=299))
    write(run/'output_hashes.json',{p.name:sha(p) for p in run.iterdir() if p.is_file()})
    write(plan/'training_opened.json',dict(attempts=1,manifest_sha256=sha(plan/'manifest.json'),output=str(run)))
    identity=dict(manifest=sha(plan/'manifest.json'),seal=sha(plan/'seal.json'),opening=sha(plan/'training_opened.json'),output_index=sha(run/'output_hashes.json'))
    return tmp_path,plan,run,identity


def test_reconcile_all_unused_and_actual_streams_and_assignment_ids(retired):
    root,_,_,identity=retired
    r=stopped_card_pilot(root,identity=identity,scope=(2,3,4))
    assert r['unique_origins']==2 and r['retired_assignment_count']==6 and r['learner_streams']==9
    assert set([90,91,92,93,94,1000,10,18]).issubset(r['reservation_values'])
    assert len(r['retired_assignment_ids'])==6 and r['unconsumed_allocations_retired']


@pytest.mark.parametrize('file',['manifest.json','seal.json','training_opened.json','owner_reservations.json','runtime_rng_registry.json'])
def test_retirement_fails_on_historical_identity_drift(retired,file):
    root,plan,run,identity=retired
    path=(run if file=='runtime_rng_registry.json' else plan)/file
    with path.open('ab') as f:f.write(b' ')
    with pytest.raises(ValueError):stopped_card_pilot(root,identity=identity,scope=(2,3,4))


def test_fresh_allocator_never_accepts_retired_values(retired,monkeypatch):
    root,_,_,identity=retired;r=stopped_card_pilot(root,identity=identity,scope=(2,3,4))
    monkeypatch.setattr(runner.protocol,'projected',lambda value:{value})
    monkeypatch.setattr(runner.protocol,'native_origin',lambda value:value)
    new=allocate(set(),set(r['reservation_values']),101,30,80,[42],runs=2)
    assert [a['external_origin'] for a in new['schedule']]==[103,104]
    assert not set(map(int,new['owner_reservations']))&set(r['reservation_values'])
    new_ids={a['assignment_id'] for rr in new['roots'] for a in rr['assignments']}
    assert not new_ids&set(r['retired_assignment_ids'])
    assert ROOTS==['scratch_f3_r1','scratch_f3_r2','scratch_f3_r3']


def test_output_ownership_rejects_before_marker_or_model(tmp_path,monkeypatch):
    plan=tmp_path/'manifest.json';write(plan,{})
    monkeypatch.setattr(runner,'verify_plan',lambda *_:dict(canonical_output_directory=str(tmp_path/'owned')))
    with pytest.raises(ValueError,match='output ownership'):runner.execute(plan,tmp_path/'other','synthetic')
    assert not (tmp_path/'training_opened.json').exists() and not (tmp_path/'other').exists()


@pytest.mark.parametrize('relative,pin',[
    ('output/phase7e3_scratch_protocol_v1/manifest.json','3d9a864461534c036b8064fde32e111a93946402aae8ddf2c434052f0195fda6'),
    ('output/phase7e2_smoke_plan_v1/manifest.json','17e7388d0b36d6ff3c756cfeab0e0d95986ab439e6ed5b37e9ffc347c7a79bc8')])
def test_actual_old_opened_plans_remain_non_executable(relative,pin):
    path=runner.protocol.ROOT/relative;marker=path.parent/'training_opened.json';before=sha(marker)
    with pytest.raises(ValueError):runner.verify_plan(path,pin)
    assert sha(marker)==before
