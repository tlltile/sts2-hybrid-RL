"""Single-attempt fixed-policy reliability qualification; no PPO optimizer path."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
import importlib.metadata
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from sts2_env.gym_env import card_coverage_protocol as p
from sts2_env.gym_env import card_role_history as role_history
from sts2_env.gym_env.card_ppo_model import CardActorCritic,ModelConfig,policy_digest
from sts2_env.gym_env.card_policy_records import PolicyMetadata
from sts2_env.gym_env.card_selection_observation import SCHEMA_HASH,MANIFEST
from sts2_env.gym_env.card_decision_env import CardDecisionEnv,TASK_VERSION
from sts2_env.gym_env.card_ppo_journal import CardPPOJournal
from sts2_env.gym_env.card_coverage_logging import PublicTraceAdapter,TraceController
from sts2_env.gym_env.card_selection_controller import controller_provenance,verify_frozen_combat,CHECKPOINT,CHECKPOINT_SHA256
from sts2_env.gym_env.boss_prefix import NATIVE_ERROR_DIAGNOSTICS,exception_diagnostic
from sts2_env.gym_env.matched_strategy_evaluation_v2 import MatchedControllerV2
from sts2_env.gym_env.shop_event_actions import StrategicDispatchRunEnv
from sts2_env.gym_env.act1_env import Act1Env
from sts2_env.core.gameplay_revisions import GAMEPLAY_REVISION,CARD_SUPPORT_CONTRACT,gameplay_revisions_match
from sts2_env.gym_env.card_ppo_reservations import stopped_card_pilot,second_stopped_values,stopped_reliability
from sts2_env.gym_env.card_reliability_error_refs import VERSION as ERROR_REFERENCE_VERSION,evidence_reference

VERSION='card-fixed-policy-reliability-2'
ASSIGNMENT_PREFIX='qualification_v2_a'
COUNT=256
AUTHORIZATION='card-reliability-256-allocation-v1'
PLAN=p.ROOT/'output/phase7f10_reliability_protocol_v1'
OUTPUT=p.ROOT/'output/phase7f10_reliability_v1'
CONTRACT=dict(count=256,max_native_decisions=2000,max_combat_turns=200,
    history=role_history.VERSION,
    error_reference=ERROR_REFERENCE_VERSION,
    torch_cpu_threads=1,combat_loader='frozen-v1-no-update-optimizer-placeholder-1',
    valid_endpoints=['boss_clear','death','timeout'],reward={'boss_clear':1,'death':-1,'timeout':-1,'error':None},
    first_error_stop=True,retries=0,replacements=0,optimizer_steps=0,policy_updates=0,
    action_sampling='torch.multinomial; one independent CPU generator continued across ordered assignments',
    journal='card-reliability-journal-1',native_journal='card-coverage-journal-2',
    purpose='Runtime reliability only; no win-rate threshold or gameplay-improvement inference')


def sources():
    return dict(p.source_hashes(),**{'tests/test_card_reliability.py':p.sha(p.ROOT/'tests/test_card_reliability.py')})


def dependencies():
    return {d.metadata['Name']:d.version for d in importlib.metadata.distributions() if d.metadata['Name']}


def initialize(seed):
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model=CardActorCritic(ModelConfig())
    return model.eval()


class NoUpdateOptimizer:
    """Inference-only SB3 loading placeholder, not a torch/PPO optimizer.

    SB3 policy construction/loading expects an optimizer attribute even for
    inference. Discard its saved state; reject every optimization operation.
    The original policy tensors are loaded and verified independently.
    """
    def __init__(self,*_args,**_kwargs):pass
    def load_state_dict(self,_state,**_kwargs):pass
    def step(self,*_args,**_kwargs):raise RuntimeError('Qualification forbids optimizer steps')
    def zero_grad(self,*_args,**_kwargs):raise RuntimeError('Qualification forbids optimization')


def load_frozen_combat():
    """Original V1 inference tensors, without constructing an actual optimizer."""
    from stable_baselines3.common.save_util import load_from_zip_file
    from sb3_contrib import MaskablePPO
    if p.sha(CHECKPOINT)!=CHECKPOINT_SHA256:raise ValueError('Frozen Combat archive drift')
    data,_,_=load_from_zip_file(CHECKPOINT,device='cpu')
    kwargs=dict(data['policy_kwargs']);kwargs['optimizer_class']=NoUpdateOptimizer
    model=MaskablePPO.load(CHECKPOINT,device='cpu',custom_objects={'policy_kwargs':kwargs})
    verify_frozen_combat(model);model.policy.set_training_mode(False)
    return model


class ReliabilityJournal(CardPPOJournal):
    KEEP=CardPPOJournal.KEEP|{'qualification_sample','qualification_error','qualification_route'}

    def __init__(self,directory):
        super().__init__(directory);self.route_categories=Counter();self.last_route=None

    def append(self,kind,**record):
        if kind=='native_attempt':
            public=record.get('public_before',{});phase=public.get('phase','unavailable')
            self.route_categories[phase]+=1
            route=(phase,public.get('floor'),public.get('room'))
            if route!=self.last_route:
                super().append('qualification_route',phase=phase,floor=route[1],room=route[2])
                self.last_route=route
        super().append(kind,**record)


def collect_case(model,generator,assignment,env):
    """Stream one complete episode, including a possible zero-card endpoint."""
    digest=policy_digest(model);version=f'{VERSION}:fixed:{digest}'
    obs,info=env.reset(seed=assignment['external_origin'])
    run_id=info['run_id'];done=bool(info.get('terminal_on_reset'));cards=0
    while not done:
        mask=np.asarray(env.action_masks(),dtype=bool)
        action,logp,value=model.sample(obs,mask,generator)
        if not mask[action] or not np.isfinite([logp,value]).all():raise ValueError('Invalid actor sample')
        env.journal.append('qualification_sample',policy_version=version,selected_action=action,
            action_mask=mask.tolist(),log_probability=logp,value_estimate=value,run_id=run_id)
        obs,reward,done,truncated,info=env.step_with_policy(action,PolicyMetadata(version,logp,value,'learned'))
        cards+=1
        if truncated or info['run_id']!=run_id:raise ValueError('Unexpected wrapper truncation/run identity')
        if reward!=(CONTRACT['reward'].get(info['outcome']) if done else 0):raise ValueError('Reward mismatch')
        if policy_digest(model)!=digest:raise ValueError('Fixed actor changed')
    outcome=info['outcome']
    if outcome not in CONTRACT['valid_endpoints']:raise ValueError(f'Invalid qualification endpoint: {outcome}')
    if env.journal.endpoint['terminal_reward']!=CONTRACT['reward'][outcome]:raise ValueError('Endpoint reward mismatch')
    if policy_digest(model)!=digest:raise ValueError('Fixed actor changed')
    return dict(assignment_id=assignment['assignment_id'],external_origin=assignment['external_origin'],
        run_id=run_id,outcome=outcome,terminal_reward=CONTRACT['reward'][outcome],card_transitions=cards,
        native_decisions=info['native_decisions'],floor=info['floor'],hp=info['hp'],training_eligible=False)


def retirement(*,exclude_directory=None):
    """Current sealed/runtime owner metadata, not an old pre-failure snapshot."""
    first=stopped_card_pilot(p.ROOT);hard=p.hard_reservations()
    hard.update(first['reservation_values']);hard.update(second_stopped_values(p.ROOT))
    qualification=stopped_reliability(p.ROOT);hard.update(qualification['reservation_values'])
    # Numeric dictionary keys need explicit ownership decoding, rather than the
    # generic seed-field parser. Preserve all prospective and observed owners.
    bindings=dict(qualification['evidence_bindings']);assignments=set(first['retired_assignment_ids'])|set(qualification['retired_assignment_ids'])
    for path in p.input_paths(exclude_directory=exclude_directory):
        if path.suffix!='.json':continue
        if path.name in ('owner_reservations.json','runtime_rng_registry.json'):
            values=p.load(path)
            if not isinstance(values,dict) or any(not str(k).isdigit() for k in values):
                raise ValueError(f'Unreviewed owner registry: {path}')
            hard.update(map(int,values));bindings[path.relative_to(p.ROOT).as_posix()]=p.sha(path)
        elif path.name=='allocation_check.json':
            value=p.load(path)
            if 'owner_reservations' in value:
                hard.update(map(int,value['owner_reservations']))
                bindings[path.relative_to(p.ROOT).as_posix()]=p.sha(path)
    preservation={}
    for phase in ('phase7e3','phase7f3'):
        plan=p.ROOT/f'output/{phase}_scratch_protocol_v1';run=p.ROOT/f'output/{phase}_scratch_training_v1'
        manifest=p.load(plan/'manifest.json')
        assignments.update(a['assignment_id'] for r in manifest['roots'] for a in r['assignments'])
        for name,h in p.load(run/'output_hashes.json').items():
            if p.sha(run/name)!=h:raise ValueError(f'Stopped output drift: {name}')
            preservation[(run/name).relative_to(p.ROOT).as_posix()]=h
        for path in plan.iterdir():
            if path.is_file():preservation[path.relative_to(p.ROOT).as_posix()]=p.sha(path)
        preservation[(run/'output_hashes.json').relative_to(p.ROOT).as_posix()]=p.sha(run/'output_hashes.json')
    return hard,dict(owner_metadata=bindings,stopped_files=preservation,retired_assignment_ids=sorted(assignments),
                     reserved_value_count=len(hard),complete_stopped_cohorts=True)


def rejection_witness(value,history,hard,owners,owner):
    reasons=[]
    if value in history:reasons.append('historical')
    if value in hard:reasons.append('hard_reservation')
    if p.protected(value):reasons.append('protected')
    if p.opened(value):reasons.append('opened')
    previous=owners.get(str(value))
    if previous is not None and previous!=owner:reasons.append('cross_owner')
    return dict(value=value,reasons=reasons,previous_owner=previous)


def allocate(history,hard,*,count=COUNT,start=10000000,rng_start=11000000,limit=100000,ledger=None):
    """Ascending metadata-only novelty filtering; no outcome inputs."""
    owners={};rng={};rejected_rng=[]
    value=rng_start
    for key in ('initialization','action_sampling'):
        while p.stream_conflicts({value},history,hard,owners,'unused'):
            row=dict(candidate=value,witness=rejection_witness(value,history,hard,owners,'unused'))
            rejected_rng.append(row)
            if ledger:ledger(dict(kind='rng_rejected',**row))
            value+=1
            if value-rng_start>=limit:raise ValueError('RNG novelty scan exhausted')
        rng[key]=value;owners[str(value)]=f'qualification:{key}'
        if ledger:ledger(dict(kind='rng_reserved',rng_seed=value,owner=owners[str(value)]))
        value+=1
    accepted=[];rejected=[]
    for origin in range(start,start+limit):
        if (origin-start)%1000==0:
            print(f'Metadata candidates checked: {origin-start}; accepted: {len(accepted)}',flush=True)
        owner=f'qualification-origin:{origin}'
        if p.stream_conflicts({origin},history,hard,owners,owner):
            row=dict(external_origin=origin,reason='external collision',first_conflict=origin,
                     witness=rejection_witness(origin,history,hard,owners,owner))
            rejected.append(row)
            if ledger:ledger(dict(kind='origin_rejected',**row))
            continue
        streams=p.projected(origin)
        conflicts=p.stream_conflicts(streams,history,hard,owners,owner)
        if conflicts:
            row=dict(external_origin=origin,reason='projected union collision',first_conflict=conflicts[0],
                     conflict_count=len(conflicts),witness=rejection_witness(conflicts[0],history,hard,owners,owner))
            rejected.append(row)
            if ledger:ledger(dict(kind='origin_rejected',**row))
            continue
        for v in streams:owners[str(v)]=owner
        accepted.append(dict(index=len(accepted),assignment_id=f'{ASSIGNMENT_PREFIX}{len(accepted):04}',
            external_origin=origin,native_origin=p.native_origin(origin),projected_streams=sorted(streams),rng_owner=owner))
        if ledger:ledger(dict(kind='origin_reserved',reserved_rng_seeds=sorted(streams),**accepted[-1]))
        if len(accepted)==count:break
    if len(accepted)!=count:raise ValueError('Bounded candidate novelty scan exhausted; no guard bypass')
    return dict(assignments=accepted,owners=owners,rng=rng,rejected=rejected,rejected_rng=rejected_rng,
                rule=dict(start=start,rng_start=rng_start,limit=limit,ordering='ascending first novel; metadata only'))


def verify_allocations(plan,history,hard,owners):
    rows=plan['assignments']
    if len(rows)!=COUNT or len({a['external_origin'] for a in rows})!=COUNT:raise ValueError('Exact256 origins required')
    expected={str(v):f'qualification:{k}' for k,v in plan['rng'].items()}
    if set(plan['rng'])!={'initialization','action_sampling'} or len(expected)!=2:raise ValueError('Independent RNGs required')
    for i,a in enumerate(rows):
        if a['index']!=i or a['assignment_id']!=f'{ASSIGNMENT_PREFIX}{i:04}' or a['rng_owner']!=f'qualification-origin:{a["external_origin"]}':
            raise ValueError('Assignment order/identity drift')
        streams=p.projected(a['external_origin'])
        if a['native_origin']!=p.native_origin(a['external_origin']) or a['projected_streams']!=sorted(streams):raise ValueError('Projection drift')
        for v in streams:
            if str(v) in expected:raise ValueError('Cross-owner prospective collision')
            expected[str(v)]=a['rng_owner']
    if expected!=owners:raise ValueError('Exact prospective owner inventory required')
    for v,owner in owners.items():
        if p.stream_conflicts({int(v)},history,hard,{},owner):raise ValueError('Historical/protected allocation')


def verify(path,expected_sha256):
    directory=path.resolve().parent;plan=p.load(path);seal=p.load(directory/'seal.json')
    if p.sha(path)!=expected_sha256 or seal['manifest_sha256']!=expected_sha256:raise ValueError('Explicit sealed SHA256 required')
    if (plan['version']!=VERSION or plan['role']!='development-reliability-only' or plan['contract']!=CONTRACT
        or plan['allocation_projection']!=p.projection_contract() or plan['diagnostics']!=NATIVE_ERROR_DIAGNOSTICS
        or plan['schema_sha256']!=SCHEMA_HASH or plan['task']!=TASK_VERSION
        or plan['gameplay']!=GAMEPLAY_REVISION or plan['support']!=CARD_SUPPORT_CONTRACT
        or plan['model']!=asdict(ModelConfig()) or plan['dependencies_sha256']!=p.digest(dependencies())
        or plan.get('history_contract')!=role_history.contract() or not gameplay_revisions_match()):
        raise ValueError('Qualification contract/schema/revision mismatch')
    if directory!=Path(plan['canonical_plan_directory']).resolve() or not plan['authorization_reference']:raise ValueError('Plan ownership mismatch')
    if plan['runtime']!=p.runtime() or plan['sources']!=sources() or plan['controllers']!=controller_provenance():raise ValueError('Source/runtime/controller drift')
    if p.sha(Path(plan['controllers']['combat_checkpoint']))!=plan['controllers']['checkpoint_sha256']:raise ValueError('Frozen Combat archive drift')
    for name,h in seal['artifacts'].items():
        target=(directory/name).resolve()
        if not target.is_relative_to(directory) or p.sha(target)!=h:raise ValueError(f'Sealed artifact drift: {name}')
    with zipfile.ZipFile(directory/'source_snapshot.zip') as z:
        if set(z.namelist())!=set(plan['sources']):raise ValueError('Source archive membership')
        import hashlib
        if any(hashlib.sha256(z.read(n)).hexdigest()!=h for n,h in plan['sources'].items()):raise ValueError('Source ZIP drift')
    records=p.load(directory/plan.get('historical_inputs_file','historical_inputs.json'))
    for r in records:p.check_binding(r)
    added={x.relative_to(p.ROOT).as_posix() for x in p.input_paths(exclude_directory=directory)}-{r['path'] for r in records}
    if added:raise ValueError(f'New history requires resealing: {sorted(added)[:5]}')
    history=set(p.load(directory/plan.get('history_file','history_values.json')));hard=set(p.load(directory/plan.get('hard_reservations_file','hard_reservations.json')))
    actual,_,_=role_history.collect(exclude_directory=directory)
    current_hard,retired=retirement(exclude_directory=directory)
    current_hard.update(plan.get('retired_preparation_rng_values',[]))
    if not actual.issubset(history) or not current_hard.issubset(hard):raise ValueError('Stale reservation inventory')
    for name,h in p.load(directory/plan.get('retirement_file','retirement.json'))['stopped_files'].items():
        if p.sha(p.ROOT/name)!=h:raise ValueError('Stopped evidence drift')
    owners=p.load(directory/'owner_reservations.json');verify_allocations(plan,history,hard,owners)
    payload=torch.load(directory/'fixed_actor.pt',map_location='cpu',weights_only=True)
    model=initialize(plan['rng']['initialization']);model.load_state_dict(payload['state_dict'],strict=True)
    if (policy_digest(model)!=plan['actor_sha256'] or payload['tensor_sha256']!=plan['actor_sha256']
        or payload['initialization_seed']!=plan['rng']['initialization'] or model.architecture()!=plan['architecture']
        or policy_digest(initialize(plan['rng']['initialization']))!=plan['actor_sha256']):raise ValueError('Scratch actor drift')
    if (directory/'qualification_opened.json').exists() or Path(plan['canonical_output_directory']).exists():raise ValueError('Qualification already attempted/output exists')
    return plan


@contextmanager
def native_case(assignment,case,combat,history,hard,owners):
    journal=ReliabilityJournal(case);env=None
    try:
        with p.constructor_guard(history,hard,owners,assignment['rng_owner'],journal):
            native=PublicTraceAdapter(Act1Env(StrategicDispatchRunEnv(character_id='Ironclad',ascension_level=0,
                max_steps=2000,max_combat_turns=200)),journal,gameplay_revision=GAMEPLAY_REVISION,support_contract=CARD_SUPPORT_CONTRACT)
            env=CardDecisionEnv(native,TraceController(MatchedControllerV2(combat,'D')),journal=journal,
                allowed_seeds=(assignment['external_origin'],),run_id_prefix=assignment['assignment_id'],max_native_decisions=2000)
            yield env
    finally:
        if env is not None:env.close()
        else:journal.close()


def execute(path,expected_sha256,output):
    plan=verify(path,expected_sha256);directory=path.resolve().parent;output=output.resolve()
    if output!=Path(plan['canonical_output_directory']).resolve():raise ValueError('Canonical output mismatch')
    p.write(directory/'qualification_opened.json',dict(manifest_sha256=expected_sha256,output=str(output),attempts=1))
    output.mkdir(exist_ok=False);p.write(output/'configuration.json',plan)
    history=set(p.load(directory/plan.get('history_file','history_values.json')));hard=set(p.load(directory/plan.get('hard_reservations_file','hard_reservations.json')))
    owners=p.load(directory/'owner_reservations.json');results=[];attempted=0;error=None;combat=None;fixed=False;status='STOP_FOR_REVIEW'
    model=None;begin=time.perf_counter();active_assignment=None;case=None;journal=None;failure_evidence=None
    try:
        model=initialize(plan['rng']['initialization'])
        model.load_state_dict(torch.load(directory/'fixed_actor.pt',map_location='cpu',weights_only=True)['state_dict'])
        if policy_digest(model)!=plan['actor_sha256']:raise ValueError('Actor mismatch')
        generator=torch.Generator(device='cpu').manual_seed(plan['rng']['action_sampling'])
        combat=load_frozen_combat()
        for a in plan['assignments']:
            active_assignment=a
            attempted+=1;case=output/a['assignment_id'];case.mkdir(exist_ok=False)
            journal=None;case_error=None;result=None
            try:
                with native_case(a,case,combat,history,hard,owners) as env:
                    journal=env.journal
                    result=collect_case(model,generator,a,env)
                verify_frozen_combat(combat)
                if controller_provenance()!=plan['controllers']:raise ValueError('Controller drift')
                if policy_digest(model)!=plan['actor_sha256']:raise ValueError('Actor changed')
            except BaseException as caught:
                case_error=exception_diagnostic(caught)
                raise
            finally:
                p.write(case/'receipt.json',dict(assignment=a,result=result,error=case_error,
                    endpoint=None if journal is None else journal.endpoint,training_eligible=False,
                    terminal_reward=None if case_error or not result else result['terminal_reward'],
                    accounting=None if journal is None else journal.accounting(),
                    routes=None if journal is None else dict(journal.route_categories)))
            results.append(result)
            active_assignment=None
        if len(results)!=COUNT:raise ValueError('Incomplete scheduled denominator')
        status='PASS'
    except BaseException as caught:
        error=exception_diagnostic(caught)
        failure_evidence=evidence_reference(output,case,active_assignment,getattr(journal,'run_id',None))
    finally:
        try:
            fixed=model is not None and policy_digest(model)==plan['actor_sha256']
            if combat is not None:verify_frozen_combat(combat)
            if not fixed or combat is None or controller_provenance()!=plan['controllers']:raise ValueError('Final frozen provenance failure')
        except BaseException as caught:
            status='STOP_FOR_REVIEW';error=dict(primary=error,final=exception_diagnostic(caught))
            if failure_evidence is None:failure_evidence=evidence_reference(output,None,None)
        p.write(output/'runtime_rng_registry.json',owners)
        p.write(output/'receipt.json',dict(status=status,error=error,assigned=COUNT,attempted=attempted,
            completed=len(results),failed=attempted-len(results),not_run=COUNT-attempted,results=results,
            outcomes=dict(Counter(r['outcome'] for r in results)),optimizer_steps=0,policy_updates=0,
            actor_unchanged=fixed,seconds=time.perf_counter()-begin,manifest_sha256=expected_sha256,
            **({'failure_evidence':failure_evidence} if failure_evidence is not None else {})))
        p.write(output/'output_hashes.json',{x.relative_to(output).as_posix():p.sha(x) for x in output.rglob('*') if x.is_file()})
    if status!='PASS':raise RuntimeError('STOP_FOR_REVIEW; evidence preserved; no retry or replacement')


def review_failed_zero_origin_attempt(directory,review_path):
    if review_path.resolve().parent!=directory:raise ValueError('Recovery review must belong to the canonical plan')
    review=p.load(review_path)
    if review.get('version')!='role-aware-zero-origin-recovery-1' or Path(review['canonical_plan_directory']).resolve()!=directory:
        raise ValueError('Role-aware recovery ownership mismatch')
    before=p.load(directory/'recovery_before.json')
    for name,record in before['artifacts'].items():
        if p.sha(directory/name)!=record['sha256']:raise ValueError('Failed-attempt evidence drift')
    if p.sha(directory/'recovery_before.json')!=review['recovery_receipt_sha256']:raise ValueError('Recovery review drift')
    reserved=[];rejected=[]
    with (directory/'prospective_allocations.jsonl').open() as stream:
        for text in stream:
            row=json.loads(text)
            if row['kind']=='origin_reserved':raise ValueError('Accepted origins require review; cannot replace allocation')
            if row['kind']=='rng_reserved':reserved.append(row['rng_seed'])
            if row['kind']=='origin_rejected':rejected.append(row['external_origin'])
    if reserved!=review['retired_rng_values'] or rejected!=list(range(10000000,10100000)):
        raise ValueError('Ambiguous failed allocation ownership/proposals')
    return reserved


def prepare(directory,*,output=OUTPUT,reviewed_preallocation_error=None,role_recovery=None):
    directory=directory.resolve()
    authoritative=('manifest.json','seal.json','allocation_plan.json','fixed_actor.pt','owner_reservations.json','qualification_opened.json','role_history_values.json','prospective_allocations_role_v1.jsonl')
    if any((directory/n).exists() for n in authoritative):
        raise ValueError('Existing preparation/allocation evidence; reconcile rather than overwrite or reallocate')
    retired_preparation=[]
    if role_recovery is not None:retired_preparation=review_failed_zero_origin_attempt(directory,role_recovery)
    elif (directory/'prospective_allocations.jsonl').exists() or (directory/'history_values.json').exists():
        raise ValueError('Existing preparation/allocation evidence; reconcile rather than overwrite or reallocate')
    errors=sorted(directory.glob('preparation_error*.json'))
    if errors and role_recovery is None:
        if reviewed_preallocation_error is None or len(errors)!=1:raise ValueError('Explicit review of zero-allocation census failure required')
        review=p.load(reviewed_preallocation_error)
        if (review.get('version')!='reviewed-preallocation-census-failure-1'
            or not review.get('no_origins_or_rng_streams_allocated')
            or review.get('error_sha256')!=p.sha(errors[0])):raise ValueError('Preallocation review mismatch')
    directory.mkdir(parents=True,exist_ok=True)
    try:
        if output.resolve().exists():raise ValueError('Separately authorized fresh canonical output path required')
        history,records,census=role_history.collect(exclude_directory=directory)
        hard,retired=retirement(exclude_directory=directory)
        hard.update(retired_preparation);history.update(retired_preparation)
        if role_recovery is not None and not set(p.load(directory/'hard_reservations.json')).issubset(hard):
            raise ValueError('Previously computed hard reservations must all remain reserved')
        retired['retired_preparation_rng_values']=retired_preparation
        print(f'Current history: {len(history)} values; hard: {len(hard)}; retired assignments: {len(retired["retired_assignment_ids"])}',flush=True)
        for name,value in [('role_history_values.json',sorted(history)),('role_hard_reservations.json',sorted(hard)),
            ('role_historical_inputs.json',records),('role_census.json',census),('role_retirement.json',retired)]:
            p.write(directory/name,value)
        with (directory/'prospective_allocations_role_v1.jsonl').open('x',encoding='utf-8') as stream:
            def ledger(row):
                stream.write(json.dumps(row,sort_keys=True)+'\n');stream.flush()
            allocation=allocate(history,hard,ledger=ledger)
        if {a['assignment_id'] for a in allocation['assignments']}&set(retired['retired_assignment_ids']):raise ValueError('Assignment identity reuse')
        torch.set_num_threads(1);model=initialize(allocation['rng']['initialization']);digest=policy_digest(model)
        if model.architecture()['trainable_parameters']!=36453:raise ValueError('Architecture mismatch')
        with (directory/'fixed_actor.pt').open('xb') as f:
            torch.save(dict(state_dict=model.state_dict(),tensor_sha256=digest,initialization_seed=allocation['rng']['initialization']),f)
        for name,value in [('owner_reservations.json',allocation['owners']),('allocation_plan.json',allocation),('observation_schema.json',MANIFEST)]:
            p.write(directory/name,value)
        p.write(directory/'runtime_dependencies.json',dependencies())
        src=sources()
        with zipfile.ZipFile(directory/'source_snapshot.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
            for name in src:z.write(p.ROOT/name,name)
        plan=dict(version=VERSION,protocol_identity='phase7f10-reliability-1',role='development-reliability-only',authorization_reference=AUTHORIZATION,
            metadata_recovery_review=None if role_recovery is None else role_recovery.name,
            history_contract=role_history.contract(),history_file='role_history_values.json',hard_reservations_file='role_hard_reservations.json',
            historical_inputs_file='role_historical_inputs.json',retirement_file='role_retirement.json',
            retired_preparation_rng_values=retired_preparation,
            failed_computation_archive='history_values.json' if role_recovery is not None else None,
            canonical_plan_directory=str(directory),canonical_output_directory=str(output.resolve()),
            contract=CONTRACT,allocation_projection=p.projection_contract(),diagnostics=NATIVE_ERROR_DIAGNOSTICS,
            schema_sha256=SCHEMA_HASH,task=TASK_VERSION,gameplay=GAMEPLAY_REVISION,support=CARD_SUPPORT_CONTRACT,
            sources=src,runtime=p.runtime(),dependencies_sha256=p.digest(dependencies()),controllers=controller_provenance(),architecture=model.architecture(),model=asdict(ModelConfig()),
            rng=allocation['rng'],actor_sha256=digest,assignments=allocation['assignments'],
            initialization='torch CPU manual_seed inside fork_rng; original CardActorCritic default constructor; no optimizer',
            rng_owner_reservations='owner_reservations.json',rejected_candidates='allocation_plan.json')
        verify_allocations(plan,history,hard,allocation['owners'])
        p.write(directory/'manifest.json',plan)
        artifacts={x.relative_to(directory).as_posix():p.sha(x) for x in directory.rglob('*') if x.is_file() and x.name!='seal.json'}
        p.write(directory/'seal.json',dict(manifest_sha256=p.sha(directory/'manifest.json'),artifacts=artifacts))
        print(json.dumps(dict(manifest=str(directory/'manifest.json'),sha256=p.sha(directory/'manifest.json'),
            accepted=len(allocation['assignments']),rejected=len(allocation['rejected']),rng=allocation['rng'],actor_sha256=digest)))
    except BaseException as error:
        error_path=directory/'preparation_error.json';suffix=2
        while error_path.exists():
            error_path=directory/f'preparation_error_{suffix:03}.json';suffix+=1
        p.write(error_path,exception_diagnostic(error));raise


def main():
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true');mode.add_argument('--check-plan',action='store_true');mode.add_argument('--execute',action='store_true')
    parser.add_argument('--plan',type=Path,default=PLAN/'manifest.json');parser.add_argument('--expected-sha256');parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args()
    if args.prepare:prepare(args.plan.parent,output=args.output);return
    if not args.expected_sha256:parser.error('--expected-sha256 required')
    if args.check_plan:
        verify(args.plan,args.expected_sha256);print('VERIFIED: 256 sealed assignments; no execution');return
    execute(args.plan,args.expected_sha256,args.output)


if __name__=='__main__':main()
