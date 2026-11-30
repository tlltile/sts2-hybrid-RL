"""Phase7F3 metadata-only fresh matched scratch protocol and validation seal.

Accept ascending candidates solely on metadata novelty. No game/reset, model
training, outcome filtering, independent-final allocation or validation execution.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import importlib.metadata
import json
from pathlib import Path
import zipfile

from scripts import train_card_ppo as runner
from sts2_env.gym_env.card_ppo_schedule import MATCHED,verify_schedule
from sts2_env.gym_env.card_selection_observation import MANIFEST
from sts2_env.core.rng import Rng
from sts2_env.core.gameplay_revisions import gameplay_revisions_match
from sts2_env.gym_env.card_ppo_reservations import stopped_card_pilot
from sts2_env.gym_env.boss_prefix import NATIVE_ERROR_DIAGNOSTICS

p=runner.protocol
CHECKPOINTS=[0,8,16,24,32]
ROOTS=['scratch_f3_r1','scratch_f3_r2','scratch_f3_r3']


def allocate(history,hard,origin_start,learner_start,validation_start,validation_origins,*,runs=2048):
    owners={};rejected=[];root_seeds=[]
    def fresh(value):return not p.stream_conflicts({value},history,hard,owners,'new-owner')
    def own(value,owner):
        if type(value) is not int or not 0<=value<=0xFFFFFFFF or not fresh(value):
            raise ValueError(f'Non-novel/colliding fixed learner or validation master: {owner} {value}')
        owners[str(value)]=owner
    for i,name in enumerate(ROOTS):
        seeds=dict(name=name)
        for j,key in enumerate(('init_seed','action_seed','minibatch_seed')):
            value=learner_start+3*i+j;own(value,f'learner:{name}:{key}');seeds[key]=value
        root_seeds.append(seeds)
    own(validation_start,'development-validation-action-master')
    schedule=[];candidate=origin_start
    while len(schedule)<runs:
        if candidate>=origin_start+100000:raise ValueError('Bounded metadata-only candidate scan exhausted; stop')
        if not fresh(candidate):
            rejected.append(dict(external_origin=candidate,reason='historical/hard/previous owner'))
        else:
            streams=p.projected(candidate);conflicts=[v for v in sorted(streams) if not fresh(v)]
            if conflicts:rejected.append(dict(external_origin=candidate,reason='projected stream collision',conflicts=conflicts))
            else:
                for value in streams:own(value,f'matched-training-origin:{candidate}')
                schedule.append(dict(external_origin=candidate,native_origin=p.native_origin(candidate),projected_streams=sorted(streams)))
        candidate+=1
    roots=[dict(r,assignments=[dict(a,index=i,assignment_id=f'{r["name"]}_a{i:04}',role='development-training-only')
        for i,a in enumerate(schedule)]) for r in root_seeds]
    validation_cases=[];validation_rejections=[]
    for root in ROOTS:
        for update in CHECKPOINTS:
            for origin in validation_origins:
                counter=0
                while True:
                    value=int(p.digest(['card-development-validation-actions-1',validation_start,root,update,origin,counter])[:8],16)
                    if fresh(value):break
                    validation_rejections.append(dict(root=root,update=update,external_origin=origin,derivation_counter=counter,proposed_action_seed=value))
                    counter+=1
                    if counter>100:raise ValueError('Validation child novelty derivation exhausted')
                owner=f'development-validation-action:{root}:u{update}:origin:{origin}'
                own(value,owner)
                validation_cases.append(dict(index=len(validation_cases),learner_root=root,checkpoint_update=update,
                    external_origin=origin,native_origin=p.native_origin(origin),action_seed=value,
                    derivation_counter=counter,rng_owner=owner))
    return dict(roots=roots,owner_reservations=owners,schedule=schedule,rejected_origin_candidates=rejected,
        validation_cases=validation_cases,validation_child_rejections=validation_rejections,
        candidate_start=origin_start,candidate_stop_exclusive=candidate,validation_action_master=validation_start,
        ordered_origin_sha256=p.digest([a['external_origin'] for a in schedule]),native_constructors_executed=0)


def resource_estimate():
    smoke=p.ROOT/'output/phase7e2_card_smoke_v1';receipt=p.load(smoke/'receipt.json');update=receipt['updates'][0]
    coverage=p.load(p.ROOT/'output/phase7d3_coverage_v1/receipt.json')
    cases=smoke/'smoke_root1'
    case_bytes=sum(file.stat().st_size for folder in cases.iterdir() if folder.is_dir() for file in folder.rglob('*') if file.is_file())
    checkpoints=[path.stat().st_size for path in cases.glob('checkpoint_*.pt')]
    estimated_cards=6144*26/4
    estimated_steps=96*4*((64*26/4+63)//64)
    return dict(kind='Estimates from retained smoke/coverage only; no new benchmark',
        smoke_seconds=receipt['seconds'],smoke_sampling_seconds=update['sampling_seconds'],smoke_optimization_seconds=update['optimization_seconds'],
        smoke_case_bytes=case_bytes,smoke_checkpoint_bytes=checkpoints,
        estimated_training_sampling_seconds=6144*update['sampling_seconds']/4,
        estimated_training_sampling_coverage_seconds=6144*coverage['seconds']/66,
        estimated_training_optimizer_steps=estimated_steps,
        estimated_training_optimization_seconds=estimated_steps*update['optimization_seconds']/4,
        estimated_training_card_decisions=estimated_cards,
        estimated_validation_sampling_seconds=480*update['sampling_seconds']/4,
        estimated_training_case_storage_bytes=6144*case_bytes/4,
        estimated_validation_case_storage_bytes=480*case_bytes/4,
        estimated_15_checkpoint_storage_bytes=15*max(checkpoints),
        limitations='Tiny unrepresentative smoke, changed policies/run lengths, per-update hashing and IO, startup, later optimizer state, guard/metadata scan costs and machine load are not benchmarked. Counts/steps remain measured. No wall-clock or storage guarantee.')


def prepare(directory,origin_start,learner_start,validation_start,authorization):
    directory=directory.resolve()
    if not directory.is_dir() or (directory/'manifest.json').exists() or (directory/'preparation_error.json').exists():
        raise ValueError('Fresh Phase7F3 capture directory required; no overwrite/retry')
    try:
        if not authorization or not gameplay_revisions_match():raise ValueError('Missing authorization or gameplay drift')
        # The opened smoke is read and hash-checked, never replayed.
        smoke=p.ROOT/'output/phase7e2_card_smoke_v1'
        for name,h in p.load(smoke/'output_hashes.json').items():
            if p.sha(smoke/name)!=h:raise ValueError('Original smoke output drift')
        history,records,census=p.extend_history(exclude_directory=directory)
        retired=stopped_card_pilot(p.ROOT)  # Must reconcile before any proposals.
        hard=p.hard_reservations()
        if not set(retired['reservation_values']).issubset(hard):raise ValueError('Incomplete opened-cohort retirement')
        previous=p.ROOT/'output/phase7d3_allocation_v2'
        previous_seal=p.load(previous/'seal.json')
        for name in ('manifest.json','allocation_check.json'):
            if p.sha(previous/name)!=previous_seal['artifacts'][name]:raise ValueError('Development panel reservation drift')
        old=p.load(previous/'allocation_check.json');hard.update(map(int,old['owner_reservations']))
        hard.update(map(int,p.load(p.ROOT/'output/phase7d3_coverage_v1/runtime_rng_registry.json')))
        # All smoke assignments, projected/learner owners and actual constructors stay reserved.
        hard.update(map(int,p.load(p.ROOT/'output/phase7e2_smoke_plan_v1/owner_reservations.json')))
        hard.update(map(int,p.load(smoke/'runtime_rng_registry.json')))
        validation_origins=[a['external_origin'] for a in old['origins']]
        if len(validation_origins)!=32 or len(set(validation_origins))!=32:raise ValueError('Exact original32 development origins required')
        allocation=allocate(history,hard,origin_start,learner_start,validation_start,validation_origins)
        fresh_ids={a['assignment_id'] for r in allocation['roots'] for a in r['assignments']}
        if fresh_ids.intersection(retired['retired_assignment_ids']):raise ValueError('Historical assignment identity reuse')
        if set(map(int,allocation['owner_reservations'])).intersection(retired['reservation_values']):
            raise ValueError('Historical opened allocation reuse')
        config=runner.PPOConfig();sources=p.source_hashes();architecture=runner.describe()['architecture']
        validation=dict(version='card-development-validation-1',role='opened-development-validation-only',
            reuse_authorization=authorization,source_manifest_sha256=previous_seal['manifest_sha256'],
            origins=validation_origins,root_order=ROOTS,checkpoints=CHECKPOINTS,
            model_count=15,cases_per_model=32,total_assigned_cases=480,
            schedule=allocation['validation_cases'],action_master=validation_start,
            derivation='SHA256 canonical [card-development-validation-actions-1, master, root, update, origin, counter] first32bits; advance counter only on metadata collision',
            action_policy='Stochastic masked learned policy with independent per-case torch Generator; no greedy alternate',
            combat='Frozen historical V1 deterministic masked inference and unchanged strategic armD',
            evaluation_order='After all training completes; root then checkpoint then original32 panel order',
            training_feedback='None: no checkpoint selection, reward/tuning changes or root reinitialization based on validation',
            denominators='Always32 assigned per model,480 assigned total. Report complete/error/unrun separately. Never drop or replace unsupported cases.',
            stopping='First unsupported/native/storage error stops panel for review; no retry or substitution',
            endpoints=['actual Boss clear','death','timeout','unsupported-null','floor','terminal HP','raw return','card/native counts'],
            primary_comparison='Predetermined update32 versus update0 within each root on identical32 origins',
            uncertainty='Per-model Wilson95 intervals; per-root paired clear difference and discordant counts/exact McNemar; root mean/SD with n=3. Shared origins/checkpoints are correlated, not480 independent trials.',
            baselines='Saved Phase7D fixed/uniform results on these32 origins are descriptive development references, not new independent evidence. No baseline rerun allocated.',
            independent_final='Unallocated and unopened; no paths/origins from an independent-final panel belong here',
            evaluator_status='Not implemented/authorized by this task; fixed protocol and RNG allocation only',
            minimum_evaluator='Separate read-only-checkpoint/no-optimizer CLI, canonical one-attempt marker, all15 checkpoint/source/provenance checks, exact480-case schedule, complete streamed records, exclusive reports and frozen V1 verification.',
            reuse_guard_requirement='Explicit dedicated validation guard needed: only the approved32 origins may reuse their own known/projected native streams. Never disable protected/Phase6R/stopped/smoke/training or cross-origin checks. Later novel streams still checked. Existing training hard reservations must remain unchanged.',
            source_timing='Do not change source during training. Implement evaluator after completed training in a separately versioned evaluator seal, or reseal this unopened training protocol if evaluator code is added before execution.')
        manifest=dict(version=runner.PLAN_VERSION,role='development-training-only',authorization_reference=authorization,
            allocation_projection=p.projection_contract(),
            experiment_id='scratch-card-ppo-phase7f3-1',
            canonical_output_directory=str((p.ROOT/'output/phase7f3_scratch_training_v1').resolve()),
            retired_reservations_file='reservation_refresh.json',
            native_error_diagnostics=dict(version=NATIVE_ERROR_DIAGNOSTICS,
                sources={name:p.sha(p.ROOT/name) for name in ('sts2_env/gym_env/boss_prefix.py',
                    'sts2_env/gym_env/card_coverage_logging.py','sts2_env/gym_env/card_coverage_protocol.py','sts2_env/gym_env/card_ppo_journal.py')}),
            execution_authorization='Separate explicit user authorization required',canonical_plan_directory=str(directory),
            schema_sha256=runner.SCHEMA_HASH,task=runner.TASK_VERSION,gameplay=runner.GAMEPLAY_REVISION,support=runner.CARD_SUPPORT_CONTRACT,
            trainer=runner.TRAINER_VERSION,runtime=p.runtime(),learner_sources=runner.learner_sources(),source_manifest=sources,
            controllers=runner.controller_provenance(),model=asdict(runner.ModelConfig()),architecture=architecture,ppo=asdict(config),
            mode='pilot',updates=32,checkpoints=CHECKPOINTS,validation_during_training=False,
            history_file='history_values.json',hard_reservations_file='hard_reservations.json',owner_reservations_file='owner_reservations.json',
            historical_inputs=records,roots=allocation['roots'],origin_contract=dict(version=MATCHED,root_order=ROOTS,
                ordered_origin_sha256=allocation['ordered_origin_sha256'],scheduled_uses_per_origin=3),
            validation_protocol_file='validation_protocol.json',
            budget=dict(unique_training_origins=2048,scheduled_runs_per_root=2048,total_scheduled_runs=6144,
                rollouts_per_root=32,total_rollouts=96,max_native_decisions_per_run=2000,max_combat_turns=200,
                total_native_cap=12288000,checkpoint_count=15),
            reward=dict(boss_clear=1,death=-1,timeout=-1,intermediate=0,unsupported=None,gamma=1.,gae_lambda=1.),
            observation_actions=dict(schema='public-card-selection-1',features=2810,candidate_slots=16,skip=16,actions=17),
            rules=dict(all_loss='Keep every scheduled all-loss rollout; no shaping, dropping, replacement or root restart',
                errors='First failure invalidates partial rollout and stops entire experiment; no retry or resume',
                model_reporting='All predefined checkpoints; final is update32; no best-checkpoint selection',
                matched_reset='Planned identical origin once in each declared learner, not a retry. Same external/native/derived seeds, separate learner RNG and policy state.'),
            allocation_summary=dict(history_values=len(history),hard_reservations=len(hard),owned_values=len(allocation['owner_reservations']),
                unique_training_origins=2048,scheduled_training_assignments=6144,
                rejected_origin_candidates=len(allocation['rejected_origin_candidates']),validation_cases=480,
                validation_child_rejections=len(allocation['validation_child_rejections']),native_constructors_executed=0))
        verify_schedule(manifest,config,history,hard,allocation['owner_reservations'])
        estimates=resource_estimate()
        estimates['owner_registry_json_bytes']=len(json.dumps(allocation['owner_reservations']).encode())
        estimates['estimated_15_checkpoint_storage_with_registry_bytes']=estimates['estimated_15_checkpoint_storage_bytes']+15*estimates['owner_registry_json_bytes']
        estimates['registry_estimate_note']='JSON byte size used as a rough checkpoint owner-registry allowance; actual torch serialization differs.'
        for name,data in [('allocation_plan.json',allocation),('validation_protocol.json',validation),
            ('reservation_refresh.json',retired),
            ('history_values.json',sorted(history)),('hard_reservations.json',sorted(hard)),('owner_reservations.json',allocation['owner_reservations']),
            ('historical_inputs.json',records),('census.json',census),('source_manifest.json',sources),('observation_schema.json',MANIFEST),
            ('runtime_dependencies.json',{d.metadata['Name']:d.version for d in importlib.metadata.distributions() if d.metadata['Name']}),
            ('resource_estimates.json',estimates),('manifest.json',manifest)]:p.write(directory/name,data)
        with zipfile.ZipFile(directory/'source_snapshot.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
            for name in sources:z.write(p.ROOT/name,name)
        artifacts={path.name:p.sha(path) for path in directory.iterdir() if path.is_file()}
        p.write(directory/'seal.json',dict(manifest_sha256=artifacts['manifest.json'],artifacts=artifacts,training_executed=False,validation_executed=False))
        runner.verify_plan(directory/'manifest.json',artifacts['manifest.json'])
        p.write(directory/'preparation_receipt.json',dict(verified=True,manifest_sha256=artifacts['manifest.json'],
            allocation_summary=manifest['allocation_summary'],training_executed=False,validation_executed=False,
            independent_final_allocated=False,opening_marker_present=False))
        return artifacts['manifest.json']
    except BaseException as error:
        p.write(directory/'preparation_error.json',dict(error=f'{type(error).__name__}: {error}',status='STOP_FOR_REVIEW',training_executed=False))
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--origin-start',type=int,required=True)
    parser.add_argument('--learner-start',type=int,required=True);parser.add_argument('--validation-start',type=int,required=True)
    parser.add_argument('--authorization-reference',required=True);args=parser.parse_args()
    original=Rng.__init__
    def forbidden(*_,**__):raise RuntimeError('Metadata preparation cannot construct native RNG')
    Rng.__init__=forbidden
    try:print(prepare(args.output,args.origin_start,args.learner_start,args.validation_start,args.authorization_reference))
    finally:Rng.__init__=original


if __name__=='__main__':main()
