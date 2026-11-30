"""Thin sealed Phase8 launcher. --check-plan is metadata/tensor-file only.

Actual --execute-learner is separately authorized,one learner at a time,no retry.
PPO,case collection,controllers,journals and checkpoint code remain frozen G1.
"""
from contextlib import contextmanager
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import zipfile

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from experiments.origin_diversity import contracts as d
from experiments.origin_diversity.development_reuse import Authority,DiscoveryClassifier,sha,load

PROTOCOL=ROOT/'output/phase8d_diversity_protocol_v1'
OUTPUT=ROOT/'output/phase8d_diversity_training_v1'
EVIDENCE=ROOT/'output/phase8d2_contract_readiness_v1/development_reuse_evidence_release.json'
EVIDENCE_SHA='db8c70d87670ab1b8c5d1e11a3875dbc7867352e83780cd3b6c9731648fc25cd'
VERSION='sealed-six-learner-diversity-launcher-1'

def write(path,value):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def error_record(error):return dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc())
def relative(path):return Path(path).resolve().relative_to(ROOT).as_posix()

def scalar_proposal(history,excluded,forbidden):
    """Allocation definition is a ranked SET COMPLEMENT,not retry/replacement."""
    available=[v for v in range(60000000,60100000) if v not in history and v not in excluded and not forbidden(v)]
    d.require(len(available)>=3856,'Fixed scalar namespace insufficient;stop,no replacement namespace')
    ranked=sorted(available,key=lambda v:d.digest([VERSION,'learner-and-master',v]))
    first=ranked[:16];master=first[-1]
    children=sorted((v for v in available if v not in set(first)),key=lambda v:d.digest([VERSION,'evaluation',master,v]))[:3840]
    d.require(len(set(first+children))==3856,'Scalar proposal collision')
    return first[:15],master,children

def training_assignments(plan,name):
    learner=next(r for r in plan['learners'] if r['name']==name)
    return [dict(assignment_id=f'{name}_a{i:04}',external_origin=o,native_origin=plan['native_origins'][str(o)],rng_owner=d.training_owner(o))
            for i,o in enumerate(learner['training_origins'])]

def capacity_rows(evidence):
    rows=[]
    for name in sorted(evidence['discovery_bindings']):
        if Path(name).name.startswith('commit_'):rows.extend(load(ROOT/name)['witnesses'])
    d.require(len(rows)==143 and [r['origin'] for r in rows]==sorted({r['origin'] for r in rows}),'Exact143 capacity discovery order')
    return rows

def exact_owner_map(evidence,plan):
    owners={}
    def add(value,owner):
        key=str(value);d.require(key not in owners or owners[key]==owner,'Declared cross-owner collision');owners[key]=owner
    for scope in evidence['development']:
        for value in set(scope['projected_values'])|{r[2] for r in scope['constructors']}:add(value,scope['owner'])
    for o,values in plan['training_projections'].items():
        for v in values:add(v,d.training_owner(o))
    for r in plan['initializations']:add(r['seed'],d.init_owner(r['pair']))
    for r in plan['learners']:add(r['action_seed'],d.action_owner(r['name']));add(r['minibatch_seed'],d.minibatch_owner(r['name']))
    add(plan['evaluation_master'],'phase8-evaluation-master')
    for r in plan['evaluation']:add(r['action_seed'],d.evaluation_owner(r['learner'],r['checkpoint'],r['external_origin']))
    return owners

def merge_runtime(owners,registry,training_pool):
    allowed={d.training_owner(o) for o in training_pool}
    for key,value in owners.items():d.require(registry.get(key)==value,'Prior runtime changed/missed a declared owner')
    for key,value in registry.items():
        if key in owners:d.require(owners[key]==value,'Runtime ownership collision')
        else:d.require(value in allowed,'Unknown runtime owner');owners[key]=value

def previous_status(plan):
    """Full prior learner output hashes are verified before allowing the next."""
    d.require(not (PROTOCOL/'STOP_FOR_REVIEW.json').exists(),'Study permanently stopped;no next learner')
    complete=[];missing=False
    for name in d.LEARNERS:
        directory=OUTPUT/name
        if not directory.exists():missing=True;continue
        d.require(not missing,'Out-of-order learner outputs')
        d.require((directory/'learner_opened.json').exists() and (directory/'receipt.json').exists() and (directory/'output_hashes.json').exists(),'Interrupted/incomplete learner;no retry/next learner')
        receipt=load(directory/'receipt.json')
        d.require(receipt['status']=='complete' and receipt['manifest_sha256']==sha(PROTOCOL/'manifest.json') and
            receipt['complete_runs_used_in_updates']==2048 and receipt['completed_updates']==32 and receipt['development_cases']==640 and receipt['frozen_combat_verified'],'Previous learner incomplete')
        index=load(directory/'output_hashes.json')
        files=list(directory.rglob('*'))
        for u in d.CHECKPOINTS:
            checkpoint=directory/f'checkpoint_{u:03}.pt'
            d.require(checkpoint.exists() and sha(checkpoint)==Path(str(checkpoint)+'.sha256').read_text().strip(),'Missing/drifted scheduled checkpoint')
            panel=OUTPUT/'development_evaluation'/f'{name}_u{u:03}'
            d.require((panel/'summary.json').exists(),'Missing predefined development checkpoint')
            summary=load(panel/'summary.json');d.require(summary['status']=='complete' and summary['completed']==128,'Incomplete previous development panel')
            files.extend(panel.rglob('*'))
        actual={p.relative_to(OUTPUT).as_posix() for p in files if p.is_file()}
        d.require(actual==set(index)|{f'{name}/output_hashes.json'},'Unindexed/missing prior learner artifact')
        for n,h in index.items():
            path=(OUTPUT/n).resolve()
            allowed=path.is_relative_to(directory.resolve()) or any(path.is_relative_to((OUTPUT/'development_evaluation'/f'{name}_u{u:03}').resolve()) for u in d.CHECKPOINTS)
            d.require(allowed and sha(path)==h,'Previous learner evidence drift')
        complete.append(name)
    if OUTPUT.exists():
        d.require((PROTOCOL/'study_opened.json').exists(),'Unowned output destination')
        d.require(any((OUTPUT/n).exists() for n in d.LEARNERS),'Interrupted study opening;no retry')
        allowed=set(d.LEARNERS)|{'development_evaluation'}
        d.require(all(p.is_dir() and p.name in allowed for p in OUTPUT.iterdir()),'Unexpected canonical output member')
        panels=OUTPUT/'development_evaluation'
        if panels.exists():
            expected={f'{n}_u{u:03}' for n in complete for u in d.CHECKPOINTS}
            d.require({p.name for p in panels.iterdir()}==expected,'Unexpected/unowned development output')
    else:d.require(not (PROTOCOL/'study_opened.json').exists(),'Interrupted opening;no retry')
    return complete

def verify_snapshot(path,sources):
    d.require(all('\\' not in n and not n.startswith('/') and ':' not in n and all(p not in ('','.','..') for p in n.split('/')) for n in sources),'Unsafe snapshot source names')
    with zipfile.ZipFile(path) as z:
        names=z.namelist();d.require(len(names)==len(set(names))==len(sources) and set(names)==set(sources) and z.testzip() is None,'Source snapshot membership/CRC')
        for n,h in sources.items():d.require(sha_bytes(z.read(n))==h,'Snapshot content drift')
def sha_bytes(value):
    import hashlib
    return hashlib.sha256(value).hexdigest()

def check_plan(expected):
    d.require(sha(PROTOCOL/'manifest.json')==expected,'Explicit exact manifest SHA required')
    d.require(not (PROTOCOL/'preparation_error.json').exists(),'Preparation failed;stop for review')
    plan=load(PROTOCOL/'manifest.json');seal=load(PROTOCOL/'seal.json')
    d.require(seal['manifest_sha256']==expected and plan['launcher']==VERSION and plan['canonical_protocol']==str(PROTOCOL) and plan['canonical_output']==str(OUTPUT),'Protocol/version/destination drift')
    for n,h in seal['artifacts'].items():
        path=(PROTOCOL/n).resolve();d.require(path.is_relative_to(PROTOCOL.resolve()) and sha(path)==h,'Sealed artifact drift')
    d.require(plan['reuse_evidence_sha256']==EVIDENCE_SHA and sha(EVIDENCE)==EVIDENCE_SHA,'Reuse authority drift')
    a=Authority.from_file(ROOT,EVIDENCE,EVIDENCE_SHA,active_plan=dict(path=PROTOCOL/'manifest.json',sha256=expected,
        owners_path=PROTOCOL/'owner_reservations.json',owners_sha256=sha(PROTOCOL/'owner_reservations.json')))
    study,owners,active=a.authorized_context
    d.require(owners==exact_owner_map(a.evidence,plan),'Extra/missing owner declarations')
    d.require(plan['all_capacity_witnesses']==capacity_rows(a.evidence),'Capacity witness population drift')
    verify_snapshot(PROTOCOL/'source_snapshot.zip',plan['snapshot_sources'])
    classifier=DiscoveryClassifier(ROOT,a.evidence)
    for name in a.evidence['discovery_bindings']:d.require(classifier.classify(ROOT/name,a.evidence['history_inputs']) is not None,'Discovery role classification')
    # Tensor files only;no actor instantiation,inference or native resets here.
    import torch
    for initial in plan['initializations']:
        payload=torch.load(ROOT/initial['artifact'],map_location='cpu',weights_only=True)
        d.require(payload['seed']==initial['seed'] and d.tensor_identity(payload['policy'])==initial['tensor_sha256'],'Initial tensor artifact mismatch')
        d.require(payload['parameter_signature']==plan['parameter_signature'],'Initial names/shapes/dtypes mismatch')
    # Full reset/finite projection math uses the existing fail-closed namespace
    # guard only AFTER tensor-file loading. This function runs in a fresh process.
    spec_path=ROOT/'output/phase7h2a_capacity_preparation_v1/capacity_scan.py'
    import importlib.util
    spec=importlib.util.spec_from_file_location('pinned_projection_boundary',spec_path);cap=importlib.util.module_from_spec(spec);spec.loader.exec_module(cap);cap.safety_boundary()
    from sts2_env.gym_env import card_coverage_protocol as p
    for o in plan['training_pool']:
        values=p.projected(o)
        d.require(sorted(values)==plan['training_projections'][str(o)] and p.native_origin(o)==plan['native_origins'][str(o)],'Training external/native/full projection mismatch')
        d.require(not p.stream_conflicts(values,a.history,a.hard,owners,d.training_owner(o)),'Current allocation conflict')
    all_hypotheses=set().union(*(set(row['projected_values']) for row in plan['all_capacity_witnesses']))
    seeds,master,children=scalar_proposal(a.history,all_hypotheses,a.forbidden)
    actual=[]
    actual.extend(r['seed'] for r in plan['initializations'])
    for r in plan['learners']:actual.extend((r['action_seed'],r['minibatch_seed']))
    d.require(actual==seeds and master==plan['evaluation_master'] and children==[r['action_seed'] for r in plan['evaluation']],'Fixed scalar allocation rule drift')
    ledger=[load_line for load_line in ( __import__('json').loads(s) for s in (PROTOCOL/'prospective_allocations.jsonl').read_text().splitlines())]
    d.require(len(ledger)==128+3856 and sum(r['role']=='new-training-origin' for r in ledger)==128,'Durable allocation denominator')
    for row,o in zip(ledger[:128],plan['training_pool']):d.require(row==dict(role='new-training-origin',external_origin=o,native_origin=plan['native_origins'][str(o)],owner=d.training_owner(o),projected_values=plan['training_projections'][str(o)]),'Origin ledger mismatch')
    d.require({str(r['value']):r['owner'] for r in ledger[128:]}=={str(v):owners[str(v)] for v in seeds+[master]+children},'Scalar ledger mismatch')
    complete=previous_status(plan)
    return dict(status='VERIFIED',manifest_sha256=expected,allocated_training_origins=128,unallocated_witnesses=15,
        scalar_roles=3856,learners=6,episodes=12288,development_cases=3840,initial_artifacts=3,source_snapshot_members=len(plan['snapshot_sources']),
        completed_learners=complete,next_learner=d.LEARNERS[len(complete)] if len(complete)<6 else None,
        training_or_evaluation_executed_by_check=False)

@contextmanager
def execution_lock():
    with (PROTOCOL/'execution.lock').open('a+b') as f:
        if f.tell()==0:f.write(b'0');f.flush()
        f.seek(0)
        import msvcrt
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:yield
        finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)

def run_updates(trainer,assignments,factory,after_update,checkpoint):
    """No PPO duplication:collect/update are the unchanged frozen methods."""
    for update in range(32):
        rollout=trainer.collect(assignments[update*64:(update+1)*64],factory)
        # Old collect supports run_failure internally;formal task still refuses
        # it before ANY optimizer call,matching the original training runner.
        d.require(len(rollout.episodes)==64 and all(e['outcome'] in ('death','timeout','boss_clear') for e in rollout.episodes),'Unsupported/incomplete rollout;no optimization')
        result=after_update(rollout)
        if update+1 in d.CHECKPOINTS:checkpoint(update+1)

def execute_learner(expected,name):
    d.require(name in d.LEARNERS,'Unknown learner')
    # Preflight tripwires stay inside a read-only child;never unpatch them.
    command=[sys.executable,'-B',str(Path(__file__).resolve()),'--check-plan','--expected-sha256',expected]
    result=subprocess.run(command,check=True,capture_output=True,text=True)
    readiness=json.loads(result.stdout);d.require(readiness['next_learner']==name,'Exact next learner only;no selection/retry')
    with execution_lock():
        plan=load(PROTOCOL/'manifest.json');d.require(sha(PROTOCOL/'manifest.json')==expected,'Manifest changed after preflight')
        complete=previous_status(plan);d.require(d.LEARNERS[len(complete)]==name,'Concurrent/out-of-order learner')
        if not complete:
            write(PROTOCOL/'study_opened.json',dict(manifest_sha256=expected,independent_final=False,one_learner_per_invocation=True))
            OUTPUT.mkdir(exist_ok=False)
        directory=OUTPUT/name;directory.mkdir(exist_ok=False)
        write(directory/'learner_opened.json',dict(manifest_sha256=expected,learner=name,attempts=1))
        launch_opened_learner(plan,expected,name,directory,complete)

def launch_opened_learner(plan,expected,name,directory,complete):
    begin=time.perf_counter();trainer=None;a=None;owners=None;combat=None;updates=[];panels=[];attempted=completed=0
    receipt=dict(status='STOP_FOR_REVIEW',error=None)
    try:
        a=Authority.from_file(ROOT,EVIDENCE,EVIDENCE_SHA,active_plan=dict(path=PROTOCOL/'manifest.json',sha256=expected,
            owners_path=PROTOCOL/'owner_reservations.json',owners_sha256=sha(PROTOCOL/'owner_reservations.json')))
        study,owners,active=a.authorized_context
        for prior in complete:merge_runtime(owners,load(OUTPUT/prior/'runtime_rng_registry.json'),plan['training_pool'])
        import torch
        torch.set_num_threads(1)
        from sts2_env.gym_env.card_ppo import CardPPO,PPOConfig
        from sts2_env.gym_env.card_ppo_model import ModelConfig,policy_digest
        from sts2_env.gym_env.card_ppo_accounting import snapshot,summarize
        from scripts import card_reliability as q
        from experiments.origin_diversity.evaluation import evaluate_checkpoint
        learner=next(r for r in plan['learners'] if r['name']==name);initial=plan['initializations'][int(name[-1])-1]
        trainer=CardPPO(init_seed=initial['seed'],action_seed=learner['action_seed'],minibatch_seed=learner['minibatch_seed'],
            config=PPOConfig(**plan['frozen']['ppo']),model_config=ModelConfig(**plan['frozen']['model']),
            provenance=dict(manifest_sha256=expected,learner=name,pair=int(name[-1]),condition=name[:-3],reuse_evidence_sha256=EVIDENCE_SHA))
        payload=torch.load(ROOT/initial['artifact'],map_location='cpu',weights_only=True)
        d.verify_initial_tensors(trainer.model.state_dict(),payload['policy'],initial['tensor_sha256'])
        d.require(not trainer.optimizer.state and trainer.optimizer_steps==0,'Optimizer must start fresh')
        combat=q.load_frozen_combat()
        def frozen():
            q.verify_frozen_combat(combat);d.require(q.controller_provenance()==plan['frozen']['controllers'],'Frozen controller drift')
        def checkpoint(update):
            path=directory/f'checkpoint_{update:03}.pt';h=trainer.save(path,run_state=dict(cursor=update*64,owner_registry=owners))
            binding=dict(learner=name,update=update,path=str(path),sha256=h,tensor_sha256=policy_digest(trainer.model))
            panel=evaluate_checkpoint(study,name,update,trainer.model,combat,a,owners,a.forbidden,
                OUTPUT/'development_evaluation'/f'{name}_u{update:03}',active,binding,
                lambda:(trainer.action_rng.get_state().numpy().tobytes(),trainer.minibatch_rng.get_state().numpy().tobytes()),provenance_check=frozen)
            panels.append(panel)
        @contextmanager
        def factory(assignment):
            nonlocal attempted,completed
            d.require(assignment['external_origin'] in plan['training_pool'] and assignment['external_origin'] not in a.scopes,'Training/development separation')
            attempted+=1;case=directory/assignment['assignment_id'];case.mkdir(exist_ok=False);journal=None;error=None
            try:
                with q.native_case(assignment,case,combat,a.history,a.hard,owners) as env:
                    journal=env.journal;yield env
            except BaseException as exc:error=q.exception_diagnostic(exc);raise
            finally:
                endpoint=None if journal is None else journal.endpoint
                if error is None and endpoint and endpoint['outcome'] in ('death','timeout','boss_clear'):completed+=1
                write(case/'receipt.json',dict(assignment=assignment,error=error,endpoint=endpoint,
                    accounting=None if journal is None else journal.accounting(),formal_learning=True))
        def update(rollout):
            before=snapshot(trainer.model);metrics=trainer.update(rollout);metrics.update(summarize(before,trainer.model,rollout,metrics));frozen()
            write(directory/f'update_{trainer.update_count:03}.json',dict(metrics,episodes=rollout.episodes));updates.append(metrics);return metrics
        checkpoint(0)
        run_updates(trainer,training_assignments(plan,name),factory,update,checkpoint)
        frozen();a.assert_live(active)
        d.require(trainer.update_count==32 and trainer.episodes==2048 and len(panels)==5,'Full learner budget incomplete')
        receipt['status']='complete'
    except BaseException as exc:
        receipt['error']=error_record(exc)
        partial=getattr(exc,'partial',None)
        if partial is not None:write(directory/'collection_failure.json',dict(training_eligible=False,completed_episodes=partial.episodes,partial_card_transitions=len(partial.records)))
    finally:
        frozen_verified=False
        if combat is not None:
            try:
                q.verify_frozen_combat(combat);d.require(q.controller_provenance()==plan['frozen']['controllers'],'Final controller drift');frozen_verified=True
            except BaseException as exc:receipt['status']='STOP_FOR_REVIEW';receipt['final_provenance_error']=error_record(exc)
        panel_summaries=[]
        for u in d.CHECKPOINTS:
            path=OUTPUT/'development_evaluation'/f'{name}_u{u:03}'/'summary.json'
            if path.exists():panel_summaries.append(load(path))
        receipt.update(manifest_sha256=expected,learner=name,assigned_runs=2048,attempted_runs=attempted,completed_runs=completed,
            failed_runs=attempted-completed,not_run=2048-attempted,completed_updates=len(updates),
            complete_runs_used_in_updates=0 if trainer is None else trainer.episodes,
            total_card_transitions=0 if trainer is None else trainer.card_transitions,
            total_optimizer_steps=0 if trainer is None else trainer.optimizer_steps,
            development_cases=sum(p['completed'] for p in panel_summaries),development_assigned=640,
            development_attempted=sum(p['attempted'] for p in panel_summaries),development_failed=sum(p['failed'] for p in panel_summaries),
            development_not_run=640-sum(p['attempted'] for p in panel_summaries),frozen_combat_verified=frozen_verified,seconds=time.perf_counter()-begin,
            independent_final=False,updates=updates,development_panel_label='exploratory-opened-development')
        if owners is not None:write(directory/'runtime_rng_registry.json',owners)
        write(directory/'receipt.json',receipt)
        # Development directories are siblings for canonical D2 compatibility;
        # include their bytes in this learner's evidence index too.
        files=list(directory.rglob('*'))
        for u in d.CHECKPOINTS:
            panel=OUTPUT/'development_evaluation'/f'{name}_u{u:03}'
            if panel.exists():files.extend(panel.rglob('*'))
        write(directory/'output_hashes.json',{p.relative_to(OUTPUT).as_posix():sha(p) for p in files if p.is_file()})
        if receipt['status']!='complete':write(PROTOCOL/'STOP_FOR_REVIEW.json',dict(learner=name,error=receipt['error'],no_retry=True))
    d.require(receipt['status']=='complete','STOP_FOR_REVIEW;no retry,resume or next learner')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--expected-sha256',required=True)
    mode=parser.add_mutually_exclusive_group(required=True);mode.add_argument('--check-plan',action='store_true');mode.add_argument('--execute-learner',choices=d.LEARNERS)
    args=parser.parse_args()
    if args.check_plan:print(json.dumps(check_plan(args.expected_sha256),sort_keys=True));return
    execute_learner(args.expected_sha256,args.execute_learner)

if __name__=='__main__':
    if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
    main()
