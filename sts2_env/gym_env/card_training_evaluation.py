"""Prespecified development-only evaluation between clean PPO boundaries.

No optimizer is imported or constructed here. Native origin reuse is confined
to the one explicitly matched development panel; learning RNGs are isolated.
"""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import time

import numpy as np
import torch

from scripts import card_reliability as reliability
from scripts.card_selection_coverage import select
from sts2_env.gym_env import card_coverage_protocol as p
from sts2_env.gym_env.card_policy_records import PolicyMetadata
from sts2_env.gym_env.card_ppo_model import policy_digest
from sts2_env.gym_env.card_selection_controller import verify_frozen_combat,controller_provenance
from sts2_env.gym_env.boss_prefix import exception_diagnostic

VERSION='card-during-training-development-evaluation-1'
CHECKPOINTS=[0,8,16,24,32]
VALID=('boss_clear','death','timeout')


def arms(roots):
    return [('fixed',None,None),('uniform',None,None)]+[
        ('learned',r['name'],u) for r in roots for u in CHECKPOINTS]


def arm_id(behavior,root,update):
    return behavior if root is None else f'{root}_u{update:03}'


def child_seed(master,arm,origin,counter):
    return int(p.digest([VERSION,master,arm,origin,counter])[:8],16)


def verify(plan,history,hard,owners):
    """Validate exact denominators, matched ownership and all action RNG roles."""
    contract=plan['development_evaluation']
    if (contract['version']!=VERSION or contract['checkpoints']!=CHECKPOINTS
        or contract['cases_per_arm']!=128 or contract['total_cases']!=2176
        or contract['order']!='controls once at first root initialization; learned at each root checkpoint'
        or contract['feedback']!='report only; no tuning, selection, replacement or root restart'):
        raise ValueError('Unknown development evaluation contract')
    expected={}
    def own(v,owner):
        if str(v) in expected and expected[str(v)]!=owner:raise ValueError('Cross-owner prospective collision')
        if p.stream_conflicts({v},history,hard,{},owner):raise ValueError('Historical/protected prospective RNG')
        expected[str(v)]=owner
    for root in plan['roots']:
        for key in ('init_seed','action_seed','minibatch_seed'):own(root[key],f'learner:{root["name"]}:{key}')
    training={r['external_origin'] for r in plan['training_pool']}
    for row in plan['training_pool']:
        for v in row['projected_streams']:own(v,f'matched-training-origin:{row["external_origin"]}')
    panel=contract['origins'];order=[r['external_origin'] for r in panel]
    if len(order)!=128 or len(set(order))!=128 or training.intersection(order):raise ValueError('Held-out panel separation failed')
    for row in panel:
        o=row['external_origin'];streams=p.projected(o)
        if row['native_origin']!=p.native_origin(o) or row['projected_streams']!=sorted(streams):raise ValueError('Evaluation projection drift')
        for v in streams:own(v,f'development-eval-origin:{o}')
    master=contract['action_master'];own(master,'development-evaluation-action-master')
    schedule=contract['assignments'];cursor=0
    for behavior,root,update in arms(plan['roots']):
        arm=arm_id(behavior,root,update)
        for i,o in enumerate(order):
            row=schedule[cursor];cursor+=1
            if (row['assignment_id']!=f'{arm}_e{i:03}' or row['external_origin']!=o
                or row['behavior']!=behavior or row['learner_root']!=root or row['checkpoint_update']!=update
                or row['rng_owner']!=f'development-eval-origin:{o}' or row['native_origin']!=p.native_origin(o)):
                raise ValueError('Evaluation schedule/order drift')
            if behavior=='fixed':
                if row['action_seed'] is not None or row['derivation_counter'] is not None:raise ValueError('Fixed reference consumes no action RNG')
            else:
                counter=row['derivation_counter']
                if type(counter) is not int or not 0<=counter<=100:raise ValueError('Invalid action derivation')
                if child_seed(master,arm,o,counter)!=row['action_seed']:raise ValueError('Action RNG derivation drift')
                own(row['action_seed'],f'development-eval-action:{arm}:origin:{o}')
    if cursor!=len(schedule) or expected!=owners:raise ValueError('Exact combined owner inventory required')


def collect_case(model,assignment,env):
    """One complete evaluation episode; controls receive exact fixed metadata."""
    behavior=assignment['behavior'];learned=behavior=='learned'
    digest=policy_digest(model) if learned else None
    generator=torch.Generator().manual_seed(assignment['action_seed']) if learned else None
    rng=np.random.default_rng(assignment['action_seed']) if behavior=='uniform' else None
    version=f'{VERSION}:{behavior}:{digest or "reference"}'
    obs,info=env.reset(seed=assignment['external_origin']);run_id=info['run_id']
    done=bool(info.get('terminal_on_reset'));cards=0;picks=Counter();skips=0;emitted=0.
    while not done:
        mask=np.asarray(env.action_masks(),dtype=bool)
        if mask.shape!=(17,) or not mask.any():raise ValueError('Invalid evaluation legal mask')
        if learned:action,logp,value=model.sample(obs,mask,generator)
        else:
            action,logp=select(info['public'],mask,behavior,rng);value=None
        if not mask[action] or not math.isfinite(logp):raise ValueError('Invalid evaluation sample')
        if action==16:skips+=1
        else:picks[info['public']['candidates'][action]['id']]+=1
        metadata=PolicyMetadata(version,logp,value,'learned' if learned else 'fixed')
        obs,reward,done,truncated,info=env.step_with_policy(action,metadata)
        cards+=1;emitted+=reward
        if truncated or info['run_id']!=run_id:raise ValueError('Unexpected evaluation truncation/run change')
        expected=(1 if info['outcome']=='boss_clear' else -1) if done else 0
        if reward!=expected:raise ValueError('Evaluation sparse reward mismatch')
    if info['outcome'] not in VALID:raise ValueError('Unsupported evaluation outcome')
    terminal=1 if info['outcome']=='boss_clear' else -1
    if (cards and emitted!=terminal) or env.journal.endpoint['terminal_reward']!=terminal:raise ValueError('Evaluation endpoint mismatch')
    if learned and policy_digest(model)!=digest:raise ValueError('Evaluation changed model tensors')
    return dict(assignment_id=assignment['assignment_id'],external_origin=assignment['external_origin'],run_id=run_id,
        outcome=info['outcome'],terminal_reward=terminal,card_decisions=cards,skips=skips,picks=dict(picks),
        native_decisions=info['native_decisions'],floor=info['floor'],hp=info['hp'],training_eligible=False)


def wilson(wins,n):
    if not n:return None
    z=1.959963984540054;pct=wins/n;d=1+z*z/n
    center=(pct+z*z/(2*n))/d;radius=z*math.sqrt(pct*(1-pct)/n+z*z/(4*n*n))/d
    return [center-radius,center+radius]


def evaluate_arm(plan,output,rows,model,combat,history,hard,owners,factory=None):
    """First error is final; retain every completed/error case without retry."""
    if len(rows)!=128:raise ValueError('Complete128-case evaluation arm required')
    output.mkdir(exist_ok=False);results=[];attempted=0;error=None;begin=time.perf_counter()
    factory=factory or reliability.native_case
    try:
        for row in rows:
            attempted+=1;case=output/row['assignment_id'];case.mkdir();journal=None;result=None;case_error=None
            try:
                with factory(row,case,combat,history,hard,owners) as env:
                    journal=env.journal;result=collect_case(model,row,env)
                verify_frozen_combat(combat)
                if controller_provenance()!=plan['controllers']:raise ValueError('Evaluation controller drift')
            except BaseException as caught:
                case_error=exception_diagnostic(caught);raise
            finally:
                p.write(case/'receipt.json',dict(assignment=row,result=result,error=case_error,training_eligible=False,
                    terminal_reward=None if case_error or result is None else result['terminal_reward'],
                    endpoint=None if journal is None else journal.endpoint,
                    accounting=None if journal is None else journal.accounting()))
            results.append(result)
    except BaseException as caught:
        error=exception_diagnostic(caught);raise
    finally:
        wins=sum(r['outcome']=='boss_clear' for r in results)
        p.write(output/'summary.json',dict(status='STOP_FOR_REVIEW' if error else 'complete',error=error,
            assigned=128,attempted=attempted,completed=len(results),failed=attempted-len(results),not_run=128-attempted,
            results=results,observed_clears=wins,clear_rate=wins/128 if not error else None,
            wilson95=wilson(wins,128) if not error else None,seconds=time.perf_counter()-begin))


def at_checkpoint(plan,output,trainer,root,update,combat,history,hard,owners):
    """Evaluation must not advance either training generator or alter tensors."""
    if not plan.get('validation_during_training'):return
    before=(policy_digest(trainer.model),trainer.action_rng.get_state().clone(),trainer.minibatch_rng.get_state().clone())
    mode=trainer.model.training;trainer.model.eval()
    directory=output/'development_evaluation';directory.mkdir(exist_ok=True)
    requested=[('learned',root,update)]
    if root==plan['roots'][0]['name'] and update==0:requested=[('fixed',None,None),('uniform',None,None)]+requested
    try:
        for behavior,r,u in requested:
            rows=[a for a in plan['development_evaluation']['assignments']
                if (a['behavior'],a['learner_root'],a['checkpoint_update'])==(behavior,r,u)]
            evaluate_arm(plan,directory/arm_id(behavior,r,u),rows,trainer.model,combat,history,hard,owners)
    finally:
        trainer.model.train(mode)
        if (policy_digest(trainer.model)!=before[0] or not torch.equal(trainer.action_rng.get_state(),before[1])
            or not torch.equal(trainer.minibatch_rng.get_state(),before[2])):
            raise ValueError('Development evaluation altered learner state; stop')
