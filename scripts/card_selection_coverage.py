"""Prepare/verify sealed development metadata; execute coverage ONLY on authorization.

No PPO learning, reward/prior changes, novel-seed search or final-panel operation.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import numpy as np

from sts2_env.gym_env import card_coverage_protocol as protocol
from sts2_env.gym_env.card_coverage_logging import CoverageJournal, PublicTraceAdapter, TraceController
from sts2_env.gym_env.card_decision_env import CardDecisionEnv, CardDecisionFailure
from sts2_env.gym_env.card_policy_records import PolicyMetadata
from sts2_env.gym_env.card_selection_controller import load_frozen_combat, verify_frozen_combat, controller_provenance
from sts2_env.gym_env.card_selection_observation import SKIP
from sts2_env.gym_env.act1_env import Act1Env
from sts2_env.gym_env.boss_prefix import card_priority
from sts2_env.gym_env.matched_strategy_evaluation_v2 import MatchedControllerV2
from sts2_env.gym_env.shop_event_actions import StrategicDispatchRunEnv


def select(public: dict, mask: np.ndarray, behavior: str, rng=None) -> tuple[int,float]:
    legal=np.flatnonzero(mask)
    if not len(legal):
        raise ValueError('No legal card action; terminal-on-reset must be handled first')
    if behavior=='uniform':
        if rng is None:
            raise ValueError('Uniform behavior requires its separately allocated policy RNG')
        return int(rng.choice(legal)), -math.log(len(legal))
    if behavior!='fixed':
        raise ValueError('Unknown behavior')
    picks=[int(i) for i in legal if i!=SKIP]
    if public['deck_size']>=18 and mask[SKIP]:
        return SKIP,0.0
    if picks:
        return min(picks,key=lambda i:(card_priority(public['candidates'][i]['id']),i)),0.0
    if mask[SKIP]:
        return SKIP,0.0
    raise ValueError('No legal native priority completion')


def make_env(journal, model, assignment, manifest):
    base=StrategicDispatchRunEnv(character_id='Ironclad',ascension_level=0,
        max_steps=manifest['max_native_decisions'],max_combat_turns=200)
    native=PublicTraceAdapter(Act1Env(base),journal, gameplay_revision=manifest['gameplay_revision'],
                              support_contract=manifest['support_contract'])
    controller=TraceController(MatchedControllerV2(model,'D'))
    return CardDecisionEnv(native,controller,journal=journal,
        allowed_seeds=(assignment['external_origin'],),run_id_prefix='coverage:'+assignment['assignment_id'],
        max_native_decisions=manifest['max_native_decisions'])


def frozen_provenance() -> dict:
    record=controller_provenance()
    # controller_provenance includes the expected archive digest; independently
    # measure the current file before/after, including an aborted coverage run.
    record['checkpoint_file_sha256']=protocol.sha(Path(record['combat_checkpoint']))
    return record


def execute(path: Path, output: Path, *, authorized=False, expected_sha256=None,
            _factory=None, _load_model=None, _verify_model=None) -> dict:
    """Dependency injection is for synthetic focused tests, not a CLI bypass."""
    if not authorized:
        raise ValueError('Separate explicit coverage execution authorization required')
    checked=protocol.verify(path)
    if expected_sha256 != checked['manifest_sha256']:
        raise ValueError('Explicit approved manifest SHA256 required')
    if output.exists():
        raise FileExistsError(output)
    manifest=protocol.load(path)
    if len(manifest['assignments'])!=66 or manifest['max_native_decisions']!=2000:
        raise ValueError('Unapproved assignment/bound scope')
    # One attempt per canonical allocation, even after interruption or a copied seal.
    canonical=Path(manifest['canonical_allocation_directory'])
    protocol.write(canonical/'coverage_opened.json',dict(manifest_sha256=checked['manifest_sha256'],
        output=str(output.resolve()),attempts=1))
    output.mkdir(parents=True,exist_ok=False)
    protocol.write(output/'assignments.json',manifest['assignments'])
    history=set(protocol.load(path.parent/'history_values.json'))
    hard=set(protocol.load(path.parent/'hard_reservations.json'))
    owners=protocol.load(path.parent/'allocation_check.json')['owner_reservations'].copy()
    rows=[dict(assignment,status='not_run') for assignment in manifest['assignments']]
    factory=_factory or make_env
    loader=_load_model or load_frozen_combat
    model_check=_verify_model or verify_frozen_combat
    started=time.perf_counter();model=None;error=None;status='complete'
    synthetic = any(hook is not None for hook in (_factory,_load_model,_verify_model))
    provenance=dict(synthetic_test_hooks=synthetic,manifest_sha256=checked['manifest_sha256'],
                    opening_marker_sha256=protocol.sha(canonical/'coverage_opened.json'),
                    before=frozen_provenance(),model_precheck=False,model_postcheck=False)
    protocol.write(output/'provenance_before.json',provenance)
    try:
        model=loader()
        model_check(model)
        provenance['model_precheck']=True
        for row in rows:
            env=None;journal=None
            begin=time.perf_counter();row['status']='started'
            try:
                directory=output/row['assignment_id'];directory.mkdir(exist_ok=False)
                journal=CoverageJournal(directory)
                # Policy RNG is separate from every native constructor and fully recorded.
                rng=np.random.default_rng(row['policy_rng_seed']) if row['behavior']=='uniform' else None
                owner=f"anchor:{row['external_origin']}" if row['anchor'] else f"origin:{row['external_origin']}"
                with protocol.constructor_guard(history,hard,owners,owner,journal,anchor=False):
                    env=factory(journal,model,row,manifest)
                    _,info=env.reset(seed=row['external_origin'])
                    while not info.get('terminal_on_reset',False) and not env._ended:
                        action,log_probability=select(info['public'],env.action_masks(),row['behavior'],rng)
                        env.native_env.module_owner='card-policy:'+row['behavior']
                        _,_,_,_,info=env.step_with_policy(action,PolicyMetadata(
                            'coverage-'+row['behavior']+'-1',log_probability,None,'fixed'))
                    row.update(status='completed',run_id=env.run_id,outcome=info['outcome'],
                        floor=info['floor'],hp=info['hp'],native_decisions=info['native_decisions'],
                        card_decisions=info['card_decisions'],terminal_on_reset=bool(info.get('terminal_on_reset')),
                        boss_reached=bool(info.get('boss_reached')),boss_clear=bool(info['is_success']))
                    if info['outcome'] in ('unsupported','native_error','abandoned'):
                        raise RuntimeError('Non-game endpoint must stop, never count as completed loss')
            except BaseException as caught:
                status='STOP_FOR_REVIEW';error=f'{type(caught).__name__}: {caught}'
                row.update(status=caught.outcome if isinstance(caught,CardDecisionFailure) else
                           'abandoned' if isinstance(caught,KeyboardInterrupt) else 'infrastructure_error',error=error)
                if env is not None:
                    row.update(run_id=env.run_id,native_decisions=env._native_steps,card_decisions=env._card_steps,
                               endpoint=env.last_info.get('outcome'))
            finally:
                if env is not None:
                    try:
                        env.close()
                    except BaseException as close_error:
                        status='STOP_FOR_REVIEW';error=repr(close_error)
                        row.update(status='storage_or_close_error',close_error=error)
                elif journal is not None:
                    journal.close()
                row['seconds']=time.perf_counter()-begin
                if journal is not None:
                    row.update(event_counts=dict(journal.counts),cumulative_emitted_reward=journal.reward,
                               choices=journal.choices,accounting=journal.accounting())
            # A failed result write propagates to outer handler; never starts another assignment.
            try:
                protocol.write(output/row['assignment_id']/'result.json',row)
            except BaseException as storage_error:
                row.update(status='storage_error',error=repr(storage_error))
                raise
            if status!='complete':
                break
        model_check(model)
        provenance['model_postcheck']=True
        if not synthetic and protocol.source_hashes()!=protocol.load(path.parent/'source_manifest.json'):
            raise ValueError('Source drift after execution; preserve evidence and stop')
    except BaseException as caught:
        status='STOP_FOR_REVIEW';error=f'{type(caught).__name__}: {caught}'
    finally:
        provenance['after']=frozen_provenance()
        if provenance['before'] != provenance['after']:
            status='STOP_FOR_REVIEW';error='Frozen controller/checkpoint provenance drift'
        protocol.write(output/'provenance_after.json',provenance)
        protocol.write(output/'results.json',rows)
        protocol.write(output/'runtime_rng_registry.json',owners)
        receipt=dict(status=status,error=error,manifest_sha256=checked['manifest_sha256'],attempts=1,
            assigned=len(rows),completed=sum(r['status']=='completed' for r in rows),
            not_run=sum(r['status']=='not_run' for r in rows),seconds=time.perf_counter()-started,
            native_decisions=sum(r.get('native_decisions',0) for r in rows),
            card_decision_attempts=sum(r.get('card_decisions',0) for r in rows),
            accounting={key:sum(r.get('accounting',{}).get(key,0) for r in rows) for key in
                        ('native_attempted','native_executed','native_wrapper_accepted',
                         'selected_card_actions','completed_card_macro_transitions')},
            formal_training=False,independent_final=False)
        protocol.write(output/'receipt.json',receipt)
        protocol.write(output/'output_hashes.json',{p.relative_to(output).as_posix():protocol.sha(p)
            for p in sorted(output.rglob('*')) if p.is_file()})
    return receipt


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--verify-only',action='store_true')
    parser.add_argument('--execute-coverage',action='store_true')
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--expected-sha256')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--approved-plan',type=Path,help='Separately authorized fresh scope; no implicit seed defaults')
    args=parser.parse_args()
    if sum((args.prepare,args.verify_only,args.execute_coverage))!=1:
        parser.error('Choose exactly one prepare, verify-only or separately authorized execute-coverage')
    if args.prepare:
        if args.output is None:
            parser.error('Fresh --output required')
        print(protocol.prepare(args.output,approved_plan=protocol.load(args.approved_plan) if args.approved_plan else None))
    elif args.verify_only:
        if args.manifest is None:
            parser.error('--manifest required')
        print(protocol.verify(args.manifest))
    else:
        if args.manifest is None or args.output is None or args.expected_sha256 is None:
            parser.error('Approved --manifest/--expected-sha256 and fresh --output required')
        result=execute(args.manifest,args.output,authorized=True,expected_sha256=args.expected_sha256)
        print(result)
        if result['status']!='complete':
            raise SystemExit('Coverage stopped; preserve evidence; no retry is authorized')


if __name__=='__main__':
    main()
