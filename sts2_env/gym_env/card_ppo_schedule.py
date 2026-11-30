"""Explicit origin ownership for distinct and prospectively matched PPO runs.

Matching permits only the identical ordered schedule once per declared learner.
It grants no historical exemption and never changes native RNG/reset semantics.
"""
import re
from sts2_env.gym_env import card_coverage_protocol as p
from sts2_env.gym_env.card_decision_env import check_seed

MATCHED='matched-training-origin-across-roots-1'
MATCHED_REPEAT='matched-repeat-training-origins-1'
DISTINCT='distinct-training-origins-1'


def origin_owner(plan,origin):
    version=plan.get('origin_contract',{}).get('version',DISTINCT)
    if version==DISTINCT:return f'origin:{origin}'
    if version in (MATCHED,MATCHED_REPEAT):return f'matched-training-origin:{origin}'
    raise ValueError('Unknown training origin ownership contract')


def verify_schedule(plan,config,history,hard,owners):
    if plan.get('allocation_projection') != p.projection_contract():
        raise ValueError('Card allocation projection contract mismatch; fresh seal required')
    roots=plan['roots'];contract=plan.get('origin_contract',{});repeated=contract.get('version')==MATCHED_REPEAT
    matched=contract.get('version',DISTINCT) in (MATCHED,MATCHED_REPEAT)
    origin_owner(plan,0)  # Reject unknown contracts before inspecting projections.
    if not roots or len({r['name'] for r in roots})!=len(roots):raise ValueError('Duplicate/missing learner root')
    reference=[a['external_origin'] for a in roots[0]['assignments']]
    pool={r['external_origin']:r for r in plan.get('training_pool',[])}
    if repeated:
        order=[r['external_origin'] for r in plan['training_pool']]
        if (len(order)!=128 or len(pool)!=128 or contract.get('repeats_per_origin_per_root')!=16
            or reference!=order*16 or contract.get('scheduled_uses_per_origin')!=16*len(roots)):
            raise ValueError('Repeated schedule must be exactly128 fresh origins,16 passes per root')
    if matched and (contract.get('root_order')!=[r['name'] for r in roots]
        or contract.get('ordered_origin_sha256')!=p.digest(reference)
        or contract.get('scheduled_uses_per_origin')!=(16 if repeated else 1)*len(roots)):
        raise ValueError('Matched schedule/root-order contract mismatch')
    learner_values=set();assignment_ids=set();origin_values=set()
    for root in roots:
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',root['name']):raise ValueError('Unsafe learner root path')
        for key in ('init_seed','action_seed','minibatch_seed'):
            seed=root[key]
            if (type(seed) is not int or not 0<=seed<2**64 or seed in learner_values or seed in history or seed in hard or p.protected(seed) or p.opened(seed)
                or owners.get(str(seed))!=f'learner:{root["name"]}:{key}'):
                raise ValueError('Unreviewed/colliding learner RNG')
            learner_values.add(seed)
    verified_origins={}
    for root in roots:
        schedule=[a['external_origin'] for a in root['assignments']]
        if len(schedule)!=plan['updates']*config.runs_per_rollout or (not repeated and len(set(schedule))!=len(schedule)):
            raise ValueError('Exact unique complete-run schedule required within each learner')
        if matched and schedule!=reference:raise ValueError('Matched origins must have identical ordering across roots')
        for a in root['assignments']:
            if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',a['assignment_id']):raise ValueError('Unsafe assignment path')
            origin=a['external_origin']
            if a['assignment_id'] in assignment_ids or origin in learner_values or (not matched and origin in origin_values):
                raise ValueError('Duplicate training assignment/origin or learner collision')
            assignment_ids.add(a['assignment_id']);origin_values.add(origin)
            if check_seed(origin,(origin,))!=a['native_origin']:raise ValueError('External/native reset mapping mismatch')
            if repeated and a.get('projected_streams_ref')!=str(origin):raise ValueError('Repeated projection reference mismatch')
            if origin in verified_origins:
                if not repeated and a.get('projected_streams')!=verified_origins[origin]:raise ValueError('Matched projection drift')
                continue
            streams=p.projected(origin)
            record=pool[origin] if repeated else a
            if (record.get('projected_streams') != sorted(streams)
                or p.stream_conflicts(streams,history,hard,owners,origin_owner(plan,origin))
                or any(owners.get(str(seed))!=origin_owner(plan,origin) for seed in streams)):
                raise ValueError('Non-novel/unowned training origin stream')
            verified_origins[origin]=sorted(streams)
    return dict(contract=MATCHED_REPEAT if repeated else MATCHED if matched else DISTINCT,unique_origins=len(origin_values),
        scheduled_runs=len(assignment_ids),learner_rng_streams=len(learner_values))
