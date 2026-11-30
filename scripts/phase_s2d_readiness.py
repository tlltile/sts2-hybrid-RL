"""Prepare-only S2D gates. CLI never executes an assigned evaluation origin."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
from unittest.mock import patch

import numpy as np

from scripts import phase5_evaluation as historical
from sts2_env.core.rng import INT_MAX_EXCLUSIVE
from sts2_env.gym_env.matched_strategy_evaluation import (
    ARMS, MatchedController, collect, replay, guarded_factory, summarize,
)
from sts2_env.gym_env.shop_event_actions import FORBIDDEN, guard_seed

PROPOSED = tuple(range(910000, 910040))
ROOT = Path('output/diagnostics/phase_s2d_readiness_01')
HISTORICAL_PLAN = Path('output/diagnostics/phase5_corrected_generalization_04/preregistration.json')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)


def seed_gate(output):
    """One task-specific historical artifact search; never constructs an env.

    Reuse the reviewed scanner's archive/numeric/reference handling, restricted
    to output evidence. Do not scan source, decompiled code, dependencies or logs
    unrelated to experiments. The new prepare-only directory excludes itself.
    """
    native = [int(np.random.default_rng(s).integers(0, INT_MAX_EXCLUSIVE)) for s in PROPOSED]
    allocated = set()
    # Protect assessments, opened panels, Phase6 and the still-unexecuted S1 proposals.
    for lo, hi in (*FORBIDDEN, (870000,870039), (880000,880079)):
        allocated.update(range(lo,hi+1))
    forbidden_native = {int(np.random.default_rng(s).integers(0,INT_MAX_EXCLUSIVE)) for s in allocated}
    targets = set(PROPOSED) | set(native)
    for seed in targets: guard_seed(seed)
    collisions = sorted(targets & (allocated | forbidden_native))
    if len(targets) != 2*len(PROPOSED): collisions.append('within-panel collision')
    original_walk = historical.os.walk

    def artifact_walk(_root, **kwargs):
        return original_walk('output', **kwargs)

    with patch.object(historical, 'SEEDS', PROPOSED), patch.object(historical.os, 'walk', artifact_walk):
        receipt = historical.novelty_search(exclude=output)
    receipt.update(schema='s2d-seed-gate-1', scope='All extant output artifacts, including archives; one pass',
        allocated_ranges=[list(x) for x in (*FORBIDDEN,(870000,870039),(880000,880079))],
        allocated_native_count=len(forbidden_native), allocation_collisions=collisions,
        no_environment_construction=True, proposed_origins_executed=[],
        clean=receipt['novelty_established'] and not collisions)
    return receipt


def freeze_sources():
    # Hash the simulator dependency closure, not historical experiment contents.
    paths = [p for p in Path('sts2_env').rglob('*') if p.is_file() and p.suffix in ('.py','.json')]
    paths += [Path(p) for p in ('scripts/phase_s2d_readiness.py','scripts/phase5_evaluation.py',
        'scripts/decision_diagnostics.py','tests/test_phase_s2d_matched_runner.py')]
    return {p.as_posix():sha(p) for p in sorted(paths)}


def replay_gate(proofs):
    """An exactly replayed unsupported endpoint is an accounted outcome."""
    return set(proofs)==set(ARMS) and all(
        p['steps']>0 and p['endpoint'] in ('bounded_prefix','bounded_boss_entry','death','unsupported')
        and len(p['replays'])==2 and all(x['passed'] for x in p['replays'])
        for p in proofs.values())


def prepare(output=ROOT, *, bound=96):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    old = json.loads(HISTORICAL_PLAN.read_text())
    agent = old['agent']
    model = historical.model_load(agent)  # Archive, tensor digest, CPU217/115 strict checks.
    proofs = {}
    for arm in ARMS:
        factory = guarded_factory(42)
        controller = lambda arm=arm: MatchedController(model,arm)
        trace = collect(factory,controller,bound=bound,diagnostic=True)
        write(output/f'dev42_{arm}_trace.json',trace)
        modes = [replay(factory,controller,trace,decisions=x) for x in (False,True)]
        proofs[arm] = dict(endpoint=trace['status'],steps=len(trace['records']),
            token_steps=sum(r['decision']['kind']=='token' for r in trace['records']),replays=modes,
            trace_sha256=sha(output/f'dev42_{arm}_trace.json'))
        print(f'Opened dev42 arm {arm}: {len(trace["records"])} steps, both replays passed',flush=True)
    # Verify the same model tensor digest again, without reloading any optimizer.
    from sts2_env.gym_env.hp_curriculum import policy_digest
    if policy_digest(model) != agent['policy_sha256']:
        raise ValueError('Frozen model mutated during development replay')
    write(output/'replay_readiness.json',proofs)
    novelty = seed_gate(output)
    write(output/'seed_gate.json',novelty)
    # Historical corrected sources are reused as a precise gameplay provenance
    # anchor; added controller/adapter modules are separately frozen below.
    corrected = old['corrected_simulator_sources']
    drift = [p for p,h in corrected.items() if sha(p) != h]
    frozen = freeze_sources()
    replay_ok = replay_gate(proofs)
    plan = dict(schema='s2d-four-arm-preregistration-1',at=datetime.now(timezone.utc).isoformat(),
        evaluation_executed=False, execution_authorized=False,
        go=bool(novelty['clean'] and replay_ok and not drift),
        arms={a:dict(improved_shop=s,improved_event=e) for a,(s,e) in ARMS.items()},
        seeds=list(PROPOSED),native_seeds=novelty['targets_native'],assigned_per_arm=len(PROPOSED),
        execution_order='ascending external seed, then A/B/C/D; fresh reset for each arm and replay',
        agent=agent, historical_corrected_plan_sha256=sha(HISTORICAL_PLAN),
        corrected_source_drift=drift, frozen_sources=frozen,
        versions=dict(python=platform.python_version(),**{p:importlib.metadata.version(p)
            for p in ('numpy','gymnasium','torch','stable-baselines3','sb3-contrib')}),
        settings=dict(character='Ironclad',ascension=0,act_index=0,max_steps=2000,
                      max_combat_turns=200,device='cpu',deterministic=True,torch_threads=1),
        primary='Strict native full Act1 Boss clear / all 40 assigned seeds per arm; no Act2 proxy',
        success='phase5_evaluation.strict_clear: living Act1 Boss combat victory, is_success/boss_defeated, terminated reward1, no truncation',
        endpoints=['boss_clear','death','timeout','unsupported','native_error','replay_error','run_failure','not_executed_error_pause'],
        accounting='All assignments retained. Unsupported/death/timeout/errors/not-executed score zero clears; no replacement/retry/exclusion.',
        error_policy='First native/reset/replay error pauses execution; retain unstarted assignment rows. Resume requires separately reviewed same-manifest procedure.',
        replay='Every executed trajectory gets fresh semantic-token and deterministic decision replay, including endpoint checks; no saved-state reconstruction.',
        secondary=['Boss entry / assigned','Boss clears / Boss entries (null if zero)',
            'Shop purchases by kind','Event native decisions and choices','final/entry HP and gold',
            'deck identities/upgrades','relic identities/runtime','potions and uses',
            'endpoint counts/reasons','both replay agreement rates','Wilson95 clear intervals',
            'all six paired clear discordances and D-minus-A matched clear difference'],
        analysis='D-A primary contrast; B-A, C-A, D-B, D-C and B-C descriptive exploratory ablations. No tuning/adaptive stopping or causal item claims.',
        acceptance='Technical GO requires clean novelty/allocation gate, no corrected source drift, frozen model, passing focused runner tests and all 8 bounded real-model replays. No minimum clears required.',
        limitations='Bounded dev42 prefixes are not complete terminal Act1 replay; component tests cover tokens/endpoints. Full evaluation replays remain mandatory.',
        seed_gate_sha256=sha(output/'seed_gate.json'),replay_readiness_sha256=sha(output/'replay_readiness.json'))
    write(output/'preregistration.json',plan)
    write(output/'preregistration_seal.json',dict(sha256=sha(output/'preregistration.json'),
        go=plan['go'],evaluation_executed=False,proposed_origins_executed=[]))
    print(json.dumps(dict(go=plan['go'],seed_gate_clean=novelty['clean'],
        novelty_blockers=len(novelty['artifact_blockers']),verification_issues=len(novelty['verification_issues']),
        corrected_source_drift=drift,seal=sha(output/'preregistration.json'))),flush=True)


def reseal_readiness(source, destination):
    """Reuse exact bounded traces/one-pass novelty evidence after gate-only repair.

    No actor/simulator/replay changes permitted, no proposed origin construction.
    Keep the initial NO-GO seal untouched; destination must be a new directory.
    """
    source=Path(source); destination=Path(destination)
    old=json.loads((source/'preregistration.json').read_text())
    seal=json.loads((source/'preregistration_seal.json').read_text())
    if sha(source/'preregistration.json')!=seal['sha256']:
        raise ValueError('Original seal drift')
    allowed={'scripts/phase_s2d_readiness.py','tests/test_phase_s2d_matched_runner.py'}
    historical.verify_hashes({p:h for p,h in old['frozen_sources'].items() if p not in allowed})
    historical.verify_hashes({old['agent']['checkpoint']:old['agent']['checkpoint_sha256']})
    for name in ('replay_readiness','seed_gate'):
        if sha(source/(name+'.json'))!=old[name+'_sha256']:
            raise ValueError('Original evidence drift')
    proofs=json.loads((source/'replay_readiness.json').read_text())
    gate=json.loads((source/'seed_gate.json').read_text())
    for arm,p in proofs.items():
        if sha(source/f'dev42_{arm}_trace.json')!=p['trace_sha256']:
            raise ValueError('Recorded development trace drift')
    destination.mkdir(parents=True,exist_ok=False)
    write(destination/'replay_readiness.json',proofs)
    write(destination/'seed_gate.json',gate)
    old.update(at=datetime.now(timezone.utc).isoformat(),
        go=bool(gate['clean'] and replay_gate(proofs) and not old['corrected_source_drift']),
        frozen_sources=freeze_sources(),
        gate_repair='Accept exactly replayed unsupported endpoints; retain replay failures as zero-clear error-pause rows. Initial seal preserved; no actor changes or repeated artifact scan.',
        endpoints=['boss_clear','death','timeout','unsupported','native_error','replay_error','run_failure','not_executed_error_pause'],
        accounting='All assignments retained. Unsupported/death/timeout/native or replay errors/not-executed score zero verified clears; raw native clear is preserved on replay failure. No replacement/retry/exclusion.',
        evidence_directory=source.as_posix(),parent_plan_sha256=seal['sha256'],
        seed_gate_sha256=sha(destination/'seed_gate.json'),
        replay_readiness_sha256=sha(destination/'replay_readiness.json'))
    write(destination/'preregistration.json',old)
    write(destination/'preregistration_seal.json',dict(sha256=sha(destination/'preregistration.json'),
        go=old['go'],evaluation_executed=False,proposed_origins_executed=[]))
    print(json.dumps(dict(go=old['go'],seal=sha(destination/'preregistration.json'))))


def execute_registered(plan_path, output, *, authorized=False):
    """Future explicit invocation only; prepare CLI cannot call this function."""
    if not authorized:
        raise ValueError('Separate explicit evaluation authorization is required')
    plan_path = Path(plan_path)
    plan = json.loads(plan_path.read_text())
    seal = json.loads(plan_path.with_name('preregistration_seal.json').read_text())
    if not plan['go'] or sha(plan_path) != seal['sha256']:
        raise ValueError('Preregistration gate or seal failed')
    historical.verify_hashes(plan['frozen_sources'])
    for name in ('seed_gate','replay_readiness'):
        if sha(plan_path.with_name(name+'.json')) != plan[name+'_sha256']:
            raise ValueError('Readiness evidence drift')
    output = Path(output); output.mkdir(parents=True,exist_ok=False)
    assignments = [(s,a) for s in plan['seeds'] for a in ARMS]
    write(output/'assignments.json',dict(plan_sha256=seal['sha256'],assignments=assignments))
    model = historical.model_load(plan['agent'])
    rows = []
    pause = False
    for seed,arm in assignments:
        if pause:
            rows.append(dict(seed=seed,arm=arm,diagnostic=False,status='not_executed_error_pause',
                             boss_entry=False,boss_clear=False))
            continue
        factory = guarded_factory(seed)
        controller = lambda arm=arm: MatchedController(model,arm)
        with (output/f'{seed}_{arm}.jsonl').open('x',encoding='utf-8') as journal:
            def save(row):
                journal.write(json.dumps(row,sort_keys=True)+'\n'); journal.flush()
            trace = collect(factory,controller,on_record=save)
        write(output/f'{seed}_{arm}_trace.json',trace)
        row = dict(seed=seed,arm=arm,**{k:v for k,v in trace.items() if k!='records'})
        try:
            row['replays'] = [replay(factory,controller,trace,decisions=x) for x in (False,True)]
        except Exception as exc:
            row.update(replay_error=repr(exc),native_boss_clear=row['boss_clear'],
                       boss_clear=False,status='replay_error'); pause=True
        pause |= trace['status']=='native_error'
        rows.append(row); write(output/f'{seed}_{arm}_result.json',row)
    write(output/'results.json',rows)
    write(output/'summary.json',summarize(plan['seeds'],rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT)
    parser.add_argument('--reseal-from',type=Path)
    args=parser.parse_args()
    if args.reseal_from:
        reseal_readiness(args.reseal_from,args.output)
    else:
        prepare(args.output)
