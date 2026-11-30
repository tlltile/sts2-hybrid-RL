"""Card PPO describe/check-plan/execute CLI. Live learning needs a separate seal.

No allocation mode, seed defaults, final-panel access or automatic resume. The
trainer checkpoint API resumes synthetic/explicitly scheduled clean boundaries;
this CLI never retries interrupted cases or previously opened training plans.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import re
from pathlib import Path
import time

import torch

from sts2_env.core.gameplay_revisions import GAMEPLAY_REVISION,CARD_SUPPORT_CONTRACT
from sts2_env.gym_env.card_decision_env import CardDecisionEnv,TASK_VERSION,check_seed
from sts2_env.gym_env.card_selection_observation import SCHEMA_HASH
from sts2_env.gym_env import card_coverage_protocol as protocol
from sts2_env.gym_env.card_coverage_logging import PublicTraceAdapter,TraceController
from sts2_env.gym_env.card_ppo import CardPPO,PPOConfig,TRAINER_VERSION,CollectionFailure
from sts2_env.gym_env.card_ppo_model import CardActorCritic,ModelConfig
from sts2_env.gym_env.card_ppo_journal import CardPPOJournal
from sts2_env.gym_env.card_ppo_schedule import origin_owner,verify_schedule
from sts2_env.gym_env.card_ppo_accounting import snapshot,summarize
from sts2_env.gym_env import card_role_history
from sts2_env.gym_env import card_training_evaluation as development
from sts2_env.gym_env.card_ppo_model import policy_digest
from sts2_env.gym_env.card_selection_controller import load_frozen_combat,verify_frozen_combat,controller_provenance
from sts2_env.gym_env.matched_strategy_evaluation_v2 import MatchedControllerV2
from sts2_env.gym_env.shop_event_actions import StrategicDispatchRunEnv
from sts2_env.gym_env.act1_env import Act1Env

PLAN_VERSION='card-ppo-training-plan-1'


def learner_sources():
    names=('sts2_env/gym_env/card_ppo_model.py','sts2_env/gym_env/card_ppo.py',
           'sts2_env/gym_env/card_ppo_journal.py','scripts/train_card_ppo.py',
           'sts2_env/gym_env/card_ppo_schedule.py','sts2_env/gym_env/card_ppo_accounting.py')
    return {p:protocol.sha(protocol.ROOT/p) for p in names}


def describe():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)  # Ephemeral architecture metadata, not an experiment allocation.
        model=CardActorCritic()
    return dict(trainer=TRAINER_VERSION,architecture=model.architecture(),ppo_defaults=asdict(PPOConfig()),
        task=TASK_VERSION,gameplay=GAMEPLAY_REVISION,support=CARD_SUPPORT_CONTRACT,
        pilot=dict(learner_roots=3,runs_per_root=2048,rollouts_per_root=32,runs_per_rollout=64,checkpoints=[0,8,16,24,32]),
        native_training_executed=False,allocation_supported=False,
        resume='Checkpoint API only, ready boundary and identical provenance; no interrupted-plan CLI resume')


def verify_plan(path: Path,expected_sha256: str) -> dict:
    """Strict future-plan consumer, not a plan/seeding generator.

    seal.json binds every allocation/history/owner input. All source/runtime and
    controller identities must be frozen AFTER this implementation is complete.
    During-training validation requires the explicit G1 matched-panel contract.
    """
    if protocol.sha(path)!=expected_sha256:raise ValueError('Explicit approved training manifest SHA256 required')
    plan=protocol.load(path);directory=path.resolve().parent
    seal=protocol.load(directory/'seal.json')
    if seal['manifest_sha256']!=expected_sha256:raise ValueError('Training seal identity mismatch')
    for p,h in seal['artifacts'].items():
        target=(directory/p).resolve()
        if not target.is_relative_to(directory) or protocol.sha(target)!=h:raise ValueError('Training artifact/path drift')
    if plan['version']!=PLAN_VERSION or plan['role']!='development-training-only' or not plan['authorization_reference']:
        raise ValueError('Explicit development-training authorization required')
    if Path(plan['canonical_plan_directory']).resolve()!=directory:raise ValueError('Canonical training plan mismatch')
    if plan['schema_sha256']!=SCHEMA_HASH or plan['task']!=TASK_VERSION or plan['gameplay']!=GAMEPLAY_REVISION or plan['support']!=CARD_SUPPORT_CONTRACT:
        raise ValueError('Training schema/task/gameplay/support mismatch')
    if plan['trainer']!=TRAINER_VERSION or plan['runtime']!=protocol.runtime() or plan['learner_sources']!=learner_sources():
        raise ValueError('Learner source/runtime mismatch')
    if plan['source_manifest']!=protocol.source_hashes():raise ValueError('Simulator/source snapshot mismatch')
    if plan['controllers']!=controller_provenance():raise ValueError('Frozen controller drift')
    if protocol.sha(Path(plan['controllers']['combat_checkpoint']))!=plan['controllers']['checkpoint_sha256']:
        raise ValueError('Frozen Combat file drift')
    config=PPOConfig(**plan['ppo']);config.validate();ModelConfig(**plan['model']).validate()
    if plan['mode']=='smoke':
        if plan['updates']!=1 or len(plan['roots'])!=1 or not 1<=config.runs_per_rollout<=8:
            raise ValueError('Smoke scope must be one root, one update, at most eight complete runs')
    elif plan['mode']=='pilot':
        if plan['updates']!=32 or len(plan['roots'])!=3 or config.runs_per_rollout!=64 or plan['checkpoints']!=[0,8,16,24,32]:
            raise ValueError('Pilot scope mismatch')
    else:raise ValueError('Unknown training scope')
    if plan['validation_during_training'] is not False and plan.get('development_evaluation',{}).get('version')!=development.VERSION:
        raise ValueError('Validation RNG/reuse/conditions must be separately sealed; this CLI trains only')
    if not plan['checkpoints'] or plan['checkpoints'][0]!=0 or plan['checkpoints'][-1]!=plan['updates']:
        raise ValueError('Initialization and predefined final checkpoints required')
    files=[plan[k] for k in ('history_file','hard_reservations_file','owner_reservations_file')]
    if any(p not in seal['artifacts'] for p in files):raise ValueError('Unsealed origin/RNG reservation file')
    history=set(protocol.load(directory/plan['history_file']));hard=set(protocol.load(directory/plan['hard_reservations_file']))
    if not protocol.hard_reservations().issubset(hard):raise ValueError('Missing protected/old reservations')
    if plan.get('history_contract')==card_role_history.contract():
        actual_history,_,_=card_role_history.collect(exclude_directory=directory)
    elif 'history_contract' in plan:raise ValueError('Unknown history roles')
    else:actual_history,_,_=protocol.extend_history(exclude_directory=directory)
    if not actual_history.issubset(history):raise ValueError('Incomplete retained-history seed census')
    owners=protocol.load(directory/plan['owner_reservations_file'])
    if not plan['historical_inputs']:raise ValueError('A complete reviewed history census is required')
    bound=set()
    for r in plan['historical_inputs']:
        protocol.check_binding(r);bound.add(r['path'])
    added={p.relative_to(protocol.ROOT).as_posix() for p in protocol.input_paths(exclude_directory=directory)}-bound
    if added:raise ValueError('New retained metadata requires resealing before training')
    verify_schedule(plan,config,history,hard,owners)
    if plan['validation_during_training']:
        development.verify(plan,history,hard,owners)
        from scripts.card_reliability import dependencies,initialize
        if plan['dependencies_sha256']!=protocol.digest(dependencies()):raise ValueError('Dependency drift')
        for root in plan['roots']:
            if root['initial_state_file'] not in seal['artifacts']:raise ValueError('Unsealed initialization artifact')
            payload=torch.load(directory/root['initial_state_file'],map_location='cpu',weights_only=True)
            model=initialize(root['init_seed'])
            if (policy_digest(model)!=root['initial_tensor_sha256'] or model.architecture()!=plan['architecture']
                or payload['initialization_seed']!=root['init_seed'] or payload['tensor_sha256']!=root['initial_tensor_sha256']):
                raise ValueError('Initialization drift')
            model.load_state_dict(payload['state_dict'],strict=True)
            if policy_digest(model)!=root['initial_tensor_sha256']:raise ValueError('Initial state artifact drift')
    if (directory/'training_opened.json').exists():raise ValueError('Training plan already attempted; no automatic retry/resume')
    return plan


def execute(plan_path: Path,output: Path,expected_sha256: str):
    plan=verify_plan(plan_path,expected_sha256)
    if plan.get('canonical_output_directory') and output.resolve()!=Path(plan['canonical_output_directory']).resolve():
        raise ValueError('Sealed training output ownership mismatch')
    if output.exists():raise FileExistsError(output)
    directory=plan_path.resolve().parent
    protocol.write(directory/'training_opened.json',dict(manifest_sha256=expected_sha256,output=str(output.resolve()),attempts=1))
    output.mkdir(parents=True,exist_ok=False)
    protocol.write(output/'configuration.json',plan)
    history=set(protocol.load(directory/plan['history_file']));hard=set(protocol.load(directory/plan['hard_reservations_file']))
    owners=protocol.load(directory/plan['owner_reservations_file']).copy()
    receipts=[];status='complete';error=None;combat=None;begin=time.perf_counter()
    try:
        if plan.get('validation_during_training'):
            from scripts.card_reliability import load_frozen_combat as inference_combat
            combat=inference_combat()
        else:combat=load_frozen_combat()  # One resident model for every learner root.
        for root in plan['roots']:
            root_dir=output/root['name'];root_dir.mkdir(exist_ok=False)
            provenance=dict(manifest_sha256=expected_sha256,controllers=plan['controllers'],
                learner_sources=plan['learner_sources'],runtime=plan['runtime'],root=root['name'])
            trainer=CardPPO(init_seed=root['init_seed'],action_seed=root['action_seed'],minibatch_seed=root['minibatch_seed'],
                config=PPOConfig(**plan['ppo']),model_config=ModelConfig(**plan['model']),provenance=provenance)
            if root.get('initial_tensor_sha256') and policy_digest(trainer.model)!=root['initial_tensor_sha256']:
                raise ValueError('Training initialization differs from seal')
            trainer.save(root_dir/'checkpoint_000.pt',run_state=dict(cursor=0,owner_registry=owners))
            development.at_checkpoint(plan,output,trainer,root['name'],0,combat,history,hard,owners)

            @contextmanager
            def factory(assignment):
                case=root_dir/assignment['assignment_id'];case.mkdir(exist_ok=False)
                journal=CardPPOJournal(case);env=None;case_error=None
                try:
                    with protocol.constructor_guard(history,hard,owners,origin_owner(plan,assignment['external_origin']),journal):
                        native=PublicTraceAdapter(Act1Env(StrategicDispatchRunEnv(character_id='Ironclad',ascension_level=0,
                            max_steps=2000,max_combat_turns=200)),journal,gameplay_revision=GAMEPLAY_REVISION,support_contract=CARD_SUPPORT_CONTRACT)
                        env=CardDecisionEnv(native,TraceController(MatchedControllerV2(combat,'D')),journal=journal,
                            allowed_seeds=(assignment['external_origin'],),run_id_prefix=f"card-ppo:{root['name']}:{assignment['assignment_id']}",max_native_decisions=2000)
                        yield env
                except BaseException as caught:
                    case_error=f'{type(caught).__name__}: {caught}';raise
                finally:
                    try:
                        if env is not None:env.close()
                        else:journal.close()
                    except BaseException as caught:
                        case_error=f'{type(caught).__name__}: {caught}';raise
                    finally:
                        protocol.write(case/'receipt.json',dict(error=case_error,endpoint=journal.endpoint,accounting=journal.accounting(),
                            events=dict(journal.counts),formal_learning=True))

            for update in range(plan['updates']):
                start=update*trainer.config.runs_per_rollout
                rollout=trainer.collect(root['assignments'][start:start+trainer.config.runs_per_rollout],factory)
                if any(e['outcome'] not in development.VALID for e in rollout.episodes):
                    raise CollectionFailure(ValueError('Unsupported endpoint; no optimizer update'),rollout)
                parameters_before=snapshot(trainer.model)
                result=trainer.update(rollout)
                result.update(summarize(parameters_before,trainer.model,rollout,result))
                verify_frozen_combat(combat)
                if controller_provenance()!=plan['controllers']:raise ValueError('Frozen controller changed during learning')
                protocol.write(root_dir/f'update_{update+1:03}.json',dict(result,episodes=rollout.episodes))
                receipts.append(dict(root=root['name'],**result))
                if update+1 in plan['checkpoints']:
                    trainer.save(root_dir/f'checkpoint_{update+1:03}.pt',run_state=dict(cursor=start+len(rollout.episodes),owner_registry=owners))
                    development.at_checkpoint(plan,output,trainer,root['name'],update+1,combat,history,hard,owners)
    except BaseException as caught:
        status='STOP_FOR_REVIEW';error=f'{type(caught).__name__}: {caught}'
        if isinstance(caught,CollectionFailure):
            protocol.write(output/'collection_failure.json',dict(error=error,complete=False,
                completed_episodes=caught.partial.episodes,partial_card_transitions=len(caught.partial.records),training_eligible=False))
    finally:
        frozen_check=None
        if combat is not None:
            try:
                verify_frozen_combat(combat)
                frozen_check=controller_provenance()==plan['controllers'] and protocol.sha(Path(plan['controllers']['combat_checkpoint']))==plan['controllers']['checkpoint_sha256']
                if not frozen_check:raise ValueError('Frozen Combat/controller provenance changed')
            except BaseException as caught:
                status='STOP_FOR_REVIEW';error=f'{error or ""}; {type(caught).__name__}: {caught}'
        protocol.write(output/'runtime_rng_registry.json',owners)
        protocol.write(output/'receipt.json',dict(status=status,error=error,seconds=time.perf_counter()-begin,
            manifest_sha256=expected_sha256,frozen_combat_verified=frozen_check,updates=receipts,
            total_optimizer_steps=sum(r['optimizer_steps'] for r in receipts),
            total_card_transitions=sum(r['card_transitions'] for r in receipts),
            complete_runs_used_in_updates=sum(r['completed_episodes'] for r in receipts),independent_final=False))
        protocol.write(output/'output_hashes.json',{p.relative_to(output).as_posix():protocol.sha(p) for p in output.rglob('*') if p.is_file()})
    if status!='complete':raise RuntimeError(f'{error}; stopped, no retry authorized')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--describe',action='store_true',help='Architecture/defaults only; no env, seed allocation or training')
    mode.add_argument('--check-plan',action='store_true',help='Read-only verification of a future separately sealed training plan')
    mode.add_argument('--execute',action='store_true',help='Live learning, only after separate explicit authorization')
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--expected-sha256')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.describe:
        import json
        print(json.dumps(describe(),indent=2));return
    if args.plan is None or not args.expected_sha256:parser.error('Separately approved --plan/--expected-sha256 required')
    if args.check_plan:
        p=verify_plan(args.plan,args.expected_sha256)
        print(dict(verified=True,mode=p['mode'],updates=p['updates'],execution=False));return
    if args.output is None:parser.error('Fresh --output required')
    execute(args.plan,args.output,args.expected_sha256)


if __name__=='__main__':main()
