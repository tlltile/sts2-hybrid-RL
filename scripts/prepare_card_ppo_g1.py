"""Phase7G1 approved repeated-origin protocol; metadata only, never gameplay.

128 fresh training origins,16 prespecified passes/root;128 separate development
origins. Every acceptance uses the unchanged full composite RNG projection.
"""
from __future__ import annotations

from dataclasses import asdict
import argparse
import json
from pathlib import Path
import time
import zipfile

import torch

from scripts import train_card_ppo as runner,card_reliability as q
from sts2_env.gym_env import card_role_history as role
from sts2_env.gym_env.card_origin_screen import OriginScreen
from sts2_env.gym_env.card_ppo_schedule import MATCHED_REPEAT,verify_schedule
from sts2_env.gym_env.card_ppo_model import policy_digest
from sts2_env.gym_env import card_training_evaluation as evaluation
from sts2_env.gym_env.card_selection_observation import MANIFEST
from sts2_env.gym_env.card_ppo_reservations import passed_reliability
from sts2_env.gym_env.boss_prefix import NATIVE_ERROR_DIAGNOSTICS
from sts2_env.core.gameplay_revisions import gameplay_revisions_match
from sts2_env.core.rng import Rng

p=runner.protocol
DIRECTORY=p.ROOT/'output/phase7g1_scratch_protocol_v1'
OUTPUT=p.ROOT/'output/phase7g1_scratch_training_v1'
ROOTS=['scratch_g1_r1','scratch_g1_r2','scratch_g1_r3']
AUTHORIZATION='Phase7G1 preparation request and explicit user approval: Approve repeated-origin training and held-out evaluation;128 fresh training origins repeated16 times/root plus128 separate development-evaluation origins; larger metadata-only search budget; unchanged guards/PPO. Training/evaluation execution requires separate authorization.'
RULE=dict(version='ascending-composite-first-novel-1',origin_start=12000000,candidate_limit=1000000,
    learner_start=20000000,evaluation_master_start=21000000,training_origins=128,evaluation_origins=128,
    selection='ascending metadata-only first novel; training panel first, then separate evaluation panel',
    prior_capacity_check='proposal-only; no seeds were allocated by capacity_check.json',
    early_rejection='necessary subset only; every acceptance rechecked with original full composite projection')


def allocate(history,hard,ledger,*,rule=None):
    rule=dict(RULE if rule is None else rule);owners={};roots=[];screen=OriginScreen()
    def fresh(v):return not p.stream_conflicts({v},history,hard,owners,'new-owner')
    def own(v,owner):
        if not fresh(v):raise ValueError('Prospective cross-owner collision')
        owners[str(v)]=owner
    def next_rng(start,owner):
        for v in range(start,start+100000):
            if fresh(v):
                own(v,owner);ledger(dict(kind='rng_reserved',rng_seed=v,rng_owner=owner));return v
            ledger(dict(kind='rng_proposal_rejected',proposed_rng_seed=v,rng_owner=owner))
        raise ValueError('RNG metadata allocation bound exhausted')
    next_value=rule['learner_start']
    for name in ROOTS:
        root=dict(name=name)
        for key in ('init_seed','action_seed','minibatch_seed'):
            root[key]=next_rng(next_value,f'learner:{name}:{key}');next_value=root[key]+1
        roots.append(root)
    master=next_rng(rule['evaluation_master_start'],'development-evaluation-action-master')
    pools=[[],[]];target=rule['training_origins']+rule['evaluation_origins'];rejected=0;begin=time.perf_counter()
    for candidate in range(rule['origin_start'],rule['origin_start']+rule['candidate_limit']):
        training=len(pools[0])<rule['training_origins'];owner=f'{"matched-training" if training else "development-eval"}-origin:{candidate}'
        streams,witness=screen.candidate(candidate,history,hard,owners,owner)
        if streams is None:
            rejected+=1;ledger(dict(kind='origin_proposal_rejected',external_origin=candidate,witness=witness))
        else:
            row=dict(external_origin=candidate,native_origin=p.native_origin(candidate),projected_streams=sorted(streams))
            for v in streams:own(v,owner)
            pools[0 if training else 1].append(row)
            ledger(dict(kind='origin_reserved',rng_owner=owner,reserved_rng_seeds=sorted(streams),**row))
            print(f'Allocated {len(pools[0])+len(pools[1])}/{target}; candidate {candidate}; {time.perf_counter()-begin:.1f}s',flush=True)
        if len(pools[0])+len(pools[1])==target:break
    if len(pools[0])+len(pools[1])!=target:raise ValueError('Declared metadata candidate bound exhausted; stop without guard bypass')
    if screen.finite_contract!=p.finite.contract():raise ValueError('Finite source drift during allocation')
    schedule=pools[0]*16
    for root in roots:
        root['assignments']=[dict(index=i,assignment_id=f'{root["name"]}_a{i:04}',external_origin=a['external_origin'],
            native_origin=a['native_origin'],projected_streams_ref=str(a['external_origin']),pass_index=i//len(pools[0]),
            role='development-training-only') for i,a in enumerate(schedule)]
    cases=[]
    for behavior,root,update in evaluation.arms(roots):
        arm=evaluation.arm_id(behavior,root,update)
        for i,row in enumerate(pools[1]):
            origin=row['external_origin'];seed=None;counter=None
            if behavior!='fixed':
                for counter in range(101):
                    seed=evaluation.child_seed(master,arm,origin,counter)
                    if fresh(seed):break
                    ledger(dict(kind='action_child_proposal_rejected',proposed_rng_seed=seed,arm=arm,external_origin=origin,derivation_counter=counter))
                else:raise ValueError('Evaluation child RNG bound exhausted')
                owner=f'development-eval-action:{arm}:origin:{origin}';own(seed,owner)
                ledger(dict(kind='rng_reserved',rng_seed=seed,rng_owner=owner))
            cases.append(dict(index=len(cases),assignment_id=f'{arm}_e{i:03}',external_origin=origin,native_origin=row['native_origin'],
                rng_owner=f'development-eval-origin:{origin}',behavior=behavior,learner_root=root,checkpoint_update=update,
                action_seed=seed,derivation_counter=counter))
    return dict(rule=rule,training_pool=pools[0],evaluation_pool=pools[1],roots=roots,evaluation_cases=cases,
        action_master=master,owners=owners,rejected_origin_proposals=rejected,candidate_stop_exclusive=candidate+1,
        accepted_origins=target,native_rng_constructors=0)


def evaluation_contract(allocation):
    return dict(version=evaluation.VERSION,checkpoints=evaluation.CHECKPOINTS,cases_per_arm=128,total_cases=2176,
        origins=allocation['evaluation_pool'],action_master=allocation['action_master'],assignments=allocation['evaluation_cases'],
        order='controls once at first root initialization; learned at each root checkpoint',
        feedback='report only; no tuning, selection, replacement or root restart',
        behavior='Independent per-case stochastic masked learned evaluation; fixed priority/deck18; uniform-legal diagnostic',
        ownership='Same evaluation origin retains one native owner across all17 arms. Action RNG distinct per stochastic case, separate from all learner/native streams.',
        stopping='First unsupported/native/storage error halts whole training experiment; preserve128 assigned denominator, completed/error/unrun separately; no retry/replacement',
        primary='Boss Clear; update32 minus fixed reference and minus uniform, plus initialization-to-update32 per root',
        uncertainty='Wilson95 per arm. Paired origin bootstrap95 of root-mean clear difference,10000 resamples using separately authorized analysis RNG after execution. Root mean/SD,n=3; bootstrap conditional on these trained roots. Per-root discordant counts/exact McNemar exploratory; no multiplicity-adjusted discovery claim.',
        dependence='128 independent origin clusters; roots,checkpoints,passes and paired controls are correlated.6144 training episodes are384 root-origin pairs,128 unique training origins,not6144 independent origins.',
        secondary=['death','timeout','floor','terminal HP','terminal return','card/native decisions','pick/skip counts'],
        independent_final='Unallocated and unopened; this panel is development only, never independent-final evidence')


def prepare(directory=DIRECTORY):
    directory=directory.resolve()
    forbidden=('manifest.json','seal.json','prospective_allocations.jsonl','preparation_error.json','owner_reservations.json')
    if any((directory/n).exists() for n in forbidden):raise ValueError('Existing allocation evidence; reconcile without overwrite/retry')
    if OUTPUT.exists():raise ValueError('Canonical training output already exists')
    directory.mkdir(parents=True,exist_ok=True)
    try:
        if not gameplay_revisions_match():raise ValueError('Gameplay source drift')
        sources=p.source_hashes()
        qualification=passed_reliability(p.ROOT)
        history,records,census=role.collect(exclude_directory=directory)
        hard,retired=q.retirement(exclude_directory=directory)
        if not set(qualification['reservation_values']).issubset(hard):raise ValueError('Incomplete qualification retirement')
        for name,value in [('history_values.json',sorted(history)),('hard_reservations.json',sorted(hard)),
            ('historical_inputs.json',records),('census.json',census),('reservation_refresh.json',retired),('qualification_retirement.json',qualification)]:
            p.write(directory/name,value)
        print(f'History={len(history)}, hard={len(hard)}; no native execution',flush=True)
        with (directory/'prospective_allocations.jsonl').open('x',encoding='utf-8') as stream:
            def ledger(row):stream.write(json.dumps(row,sort_keys=True)+'\n');stream.flush()
            allocation=allocate(history,hard,ledger)
        roots=allocation['roots'];owners=allocation.pop('owners')
        for root in roots:
            model=q.initialize(root['init_seed']);root['initial_tensor_sha256']=policy_digest(model)
            root['initial_state_file']=f'{root["name"]}_initial.pt'
            with (directory/root['initial_state_file']).open('xb') as stream:
                torch.save(dict(state_dict=model.state_dict(),initialization_seed=root['init_seed'],tensor_sha256=policy_digest(model)),stream)
        config=runner.PPOConfig();development=evaluation_contract(allocation)
        manifest=dict(version=runner.PLAN_VERSION,experiment_revision='scratch-card-ppo-repeated128-development128-1',
            role='development-training-only',authorization_reference=AUTHORIZATION,canonical_plan_directory=str(directory),
            canonical_output_directory=str(OUTPUT.resolve()),execution_authorization='Separate explicit authorization required',
            allocation_projection=p.projection_contract(),history_contract=role.contract(),diagnostics=NATIVE_ERROR_DIAGNOSTICS,
            schema_sha256=runner.SCHEMA_HASH,task=runner.TASK_VERSION,gameplay=runner.GAMEPLAY_REVISION,support=runner.CARD_SUPPORT_CONTRACT,
            trainer=runner.TRAINER_VERSION,runtime=p.runtime(),learner_sources=runner.learner_sources(),source_manifest=sources,
            dependencies_sha256=p.digest(q.dependencies()),controllers=runner.controller_provenance(),model=asdict(runner.ModelConfig()),
            architecture=model.architecture(),ppo=asdict(config),mode='pilot',updates=32,checkpoints=evaluation.CHECKPOINTS,
            validation_during_training=True,development_evaluation=development,
            history_file='history_values.json',hard_reservations_file='hard_reservations.json',owner_reservations_file='owner_reservations.json',
            historical_inputs=records,roots=roots,training_pool=allocation['training_pool'],
            origin_contract=dict(version=MATCHED_REPEAT,root_order=ROOTS,repeats_per_origin_per_root=16,
                scheduled_uses_per_origin=48,ordered_origin_sha256=p.digest([a['external_origin'] for a in roots[0]['assignments']])),
            budget=dict(unique_training_origins=128,unique_development_eval_origins=128,training_runs=6144,development_eval_runs=2176,
                updates_per_root=32,runs_per_rollout=64,passes_per_root=16,max_native_decisions_per_run=2000,max_combat_turns=200,checkpoints=15),
            reward=dict(boss_clear=1,death=-1,timeout=-1,intermediate=0,unsupported=None,gamma=1.,gae_lambda=1.),
            observation_actions=dict(schema='public-card-selection-1',features=2810,actions=17,candidate_slots=16,skip=16),
            rules=dict(retries=0,replacements=0,first_error_stop=True,invalid_unsupported_per_update=0,
                repeat='All16 ordered passes are prospective training uses, not failure retries. Repeated native stochastic streams, independent learner actions; limited training population.',
                all_loss='Retain legitimate all-loss rollouts; never alter rewards or reinitialize roots',
                final='Update32 is predefined; no best-checkpoint selection; independent final remains unallocated'),
            metrics=dict(training=['complete/error/unrun episodes','Boss Clear Rate','returns/advantage variance','actor/critic/shared changes',
                'entropy','approximate KL','policy/critic losses','explained_variance_preupdate null for constant targets','Adam steps/minibatches',
                'actual card/native counts','pick/skip counts','sampling/optimization seconds'],
                figures=['training Boss Clear Rate versus update','matched development clear curves with Wilson95','entropy/KL','actor/critic loss and preupdate explained variance','returns/advantage statistics','pick versus skip','final paired control comparison']),
            allocation_summary=dict(history_values=len(history),hard_values=len(hard),owned_values=len(owners),
                unique_training_origins=128,unique_development_eval_origins=128,scheduled_training_runs=6144,scheduled_eval_runs=2176,
                learner_rng_streams=9,eval_action_rng_streams=2048,eval_master_streams=1,rejected_origin_proposals=allocation['rejected_origin_proposals'],
                candidate_stop_exclusive=allocation['candidate_stop_exclusive'],native_rng_constructors=0))
        verify_schedule(manifest,config,history,hard,owners);evaluation.verify(manifest,history,hard,owners)
        if sources!=p.source_hashes():raise ValueError('Source changed during allocation; preserve evidence and stop')
        for name,value in [('allocation_plan.json',allocation),('owner_reservations.json',owners),('development_evaluation_protocol.json',development),
            ('runtime_dependencies.json',q.dependencies()),('source_manifest.json',sources),('observation_schema.json',MANIFEST),('manifest.json',manifest)]:p.write(directory/name,value)
        with zipfile.ZipFile(directory/'source_snapshot.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
            for name in sources:z.write(p.ROOT/name,name)
        artifacts={x.relative_to(directory).as_posix():p.sha(x) for x in directory.rglob('*') if x.is_file() and '__pycache__' not in x.parts}
        p.write(directory/'seal.json',dict(manifest_sha256=artifacts['manifest.json'],artifacts=artifacts,training_executed=False,evaluation_executed=False))
        runner.verify_plan(directory/'manifest.json',artifacts['manifest.json'])
        p.write(directory/'preparation_receipt.json',dict(verified=True,manifest_sha256=artifacts['manifest.json'],allocation=manifest['allocation_summary'],
            initial_tensors={r['name']:r['initial_tensor_sha256'] for r in roots},training_executed=False,evaluation_executed=False,
            optimizer_steps=0,independent_final_allocated=False,opening_marker_present=False))
        print(json.dumps(dict(manifest=str(directory/'manifest.json'),sha256=artifacts['manifest.json'],allocation=manifest['allocation_summary'])),flush=True)
        return artifacts['manifest.json']
    except BaseException as error:
        p.write(directory/'preparation_error.json',dict(error=f'{type(error).__name__}: {error}',status='STOP_FOR_REVIEW',gameplay_executed=False))
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',required=True,action='store_true');parser.parse_args()
    def forbidden(*_a,**_k):raise RuntimeError('Preparation forbids native RNG and optimizer construction')
    from sts2_env.gym_env.run_env import STS2RunEnv
    Rng.__init__=forbidden;torch.optim.Optimizer.__init__=forbidden
    STS2RunEnv.__init__=forbidden;STS2RunEnv.reset=forbidden;STS2RunEnv.step=forbidden
    prepare()


if __name__=='__main__':main()
