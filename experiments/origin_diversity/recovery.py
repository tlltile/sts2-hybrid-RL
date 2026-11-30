"""Sealed parent/child launcher. Preparation/preflight never execute policies.

Research execution requires a separate explicit --execute-* invocation. Frozen
CardPPO and native/collector primitives own all learning and gameplay logic.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from experiments.origin_diversity import contracts as d
from experiments.origin_diversity import recovery_state as r
from experiments.origin_diversity import development_wave as w
from experiments.origin_diversity.event_admission import EventCatalog, EventAuthority, EVIDENCE, EVIDENCE_SHA
from experiments.origin_diversity.development_reuse import Authority, load, sha
from experiments.origin_diversity.training import write, error_record, verify_snapshot, merge_runtime

VERSION = 'sealed-card-diversity-parent-child-launcher-1'
PROTOCOL = ROOT/'output/phase8e_recovery_protocol_v1'
OUTPUT = ROOT/'output/phase8e_recovery_training_v1'
E2_RECEIPT = 'output/phase8e2_contract_readiness_v1/engineering_preservation_receipt.json'
E2_RECEIPT_SHA = '4ab5fe48eada5a7d3ce269e0f53dc895622dce9242322d9415f81f244ad7a561'


def scalar_roles(history, hard, registry, excluded, forbidden):
    """Fixed scalar set-complement/ranking, not a native-origin search."""
    available = [v for v in range(61000000, 61100000) if v not in history and v not in hard and
                 str(v) not in registry and v not in excluded and not forbidden(v)]
    d.require(len(available) >= 3841, 'Declared scalar capacity insufficient;no fallback')
    master = min(available, key=lambda v: d.digest([VERSION, 'master', v]))
    actions = sorted((v for v in available if v != master), key=lambda v: d.digest([VERSION, 'action', master, v]))[:3840]
    return master, actions


def history_authority(parent):
    e = load(ROOT/EVIDENCE); d.require(sha(ROOT/EVIDENCE) == EVIDENCE_SHA, 'Original authority drift')
    history = set()
    for name in e['history_inputs']:
        d.require(sha(ROOT/name) == e['bindings'][name], 'History input drift')
        history.update(map(int, load(ROOT/name)))
    d.require(len(history) == e['history_count'] and d.digest(sorted(history)) == e['history_digest'], 'Complete retained history identity')
    hard = set(load(ROOT/e['hard_input']))
    return Authority(ROOT, e, history, hard)


def release(manifest_sha, seal_sha):
    return dict(manifest=str(PROTOCOL/'manifest.json'), manifest_sha256=manifest_sha, seal_sha256=seal_sha)


def context(manifest_sha, seal_sha):
    d.require(sha(PROTOCOL/'manifest.json') == manifest_sha and sha(PROTOCOL/'seal.json') == seal_sha, 'Explicit child release identity')
    d.require(not (PROTOCOL/'preparation_error.json').exists(), 'Preparation stopped;review required')
    plan = load(PROTOCOL/'manifest.json'); seal = load(PROTOCOL/'seal.json')
    d.require(sha(ROOT/E2_RECEIPT) == E2_RECEIPT_SHA and plan['phase8e2_evidence_sha256'] == E2_RECEIPT_SHA, 'Verified E2 authority drift')
    for name,h in load(ROOT/E2_RECEIPT)['new_source_bindings'].items():d.require(sha(ROOT/name)==h,'Verified E2 source drift')
    d.require(plan['launcher'] == VERSION and plan['canonical_output'] == str(OUTPUT) and
              plan['canonical_protocol'] == str(PROTOCOL), 'Canonical destination/version drift')
    for name, expected in seal['artifacts'].items():
        path = (PROTOCOL/name).resolve()
        d.require(path.is_relative_to(PROTOCOL) and sha(path) == expected, 'Child sealed artifact drift: '+name)
    for name,h in plan['artifact_bindings'].items():d.require(sha(ROOT/name)==h,'Frozen artifact drift: '+name)
    parent = r.authenticate_parent(ROOT, child_release=release(manifest_sha, seal_sha))
    for key in ('frozen', 'training_pool', 'training_projections', 'native_origins', 'initializations', 'learners',
                'episodes_per_learner', 'updates', 'runs_per_rollout', 'checkpoints'):
        d.require(plan[key] == parent.plan[key], 'Parent/child contract drift: '+key)
    d.require(plan['state_identity'] == parent.expected and plan['owner_continuity'] == parent.registry and
              plan['cursor'] == 1024 and plan['next_update'] == 17 and plan['execution_authorized'] is False, 'Restoration/role continuity')
    d.require(plan['checkpoint_mapping']==checkpoint_roles(plan),'Exact30 checkpoint role mapping')
    if not OUTPUT.exists(): r.validate_child_spec(parent, plan)
    verify_snapshot(PROTOCOL/'source_snapshot.zip', plan['snapshot_sources'])
    base = history_authority(parent); catalog = EventCatalog.load(ROOT)
    owners = load(PROTOCOL/'owner_reservations.json')
    d.require(all(owners.get(k) == v for k, v in parent.registry.items()), 'Original owner reassignment')
    rows = w.validate_wave(plan['development_wave'], parent, catalog, owners, base.history, base.hard, base.forbidden)
    excluded = set().union(*(set(x['projected_values']) for x in parent.plan['all_capacity_witnesses']))
    master, actions = scalar_roles(base.history, base.hard, parent.registry, excluded, base.forbidden)
    d.require(master == plan['development_wave']['master'] and actions == [x['action_seed'] for x in rows], 'Deterministic fresh allocation drift')
    expected = dict(parent.registry); expected[str(master)] = 'phase8-wave2:master'
    for row in rows: expected[str(row['action_seed'])] = w.action_owner(row)
    d.require(owners == expected, 'Exact carry-forward plus3841 role registry')
    ledger = [json.loads(line) for line in (PROTOCOL/'prospective_allocations.jsonl').read_text(encoding='utf-8').splitlines()]
    d.require(len(ledger) == 3841 and ledger == [dict(role='new-development-master', value=master, owner='phase8-wave2:master')] +
              [dict(role='new-development-action', value=x['action_seed'], owner=w.action_owner(x), assignment_id=x['assignment_id']) for x in rows], 'New-allocation ledger drift')
    carry = load(PROTOCOL/'carry_forward_receipt.json')
    d.require(carry['parent_registry_sha256'] == sha(ROOT/'output/phase8d_diversity_training_v1/Sparse64_r1/runtime_rng_registry.json') and
              carry['identities_carried'] == len(parent.registry) and carry['new_native_origins'] == 0 and carry['old_scalar_roles'] == 3856,
              'Carry-forward receipt drift')
    for initial in plan['initializations']: d.require(sha(ROOT/initial['artifact']) == initial['artifact_sha256'], 'Initial artifact drift')
    return plan, parent, base, catalog, owners


def assignments(plan, name):
    learner = next(x for x in plan['learners'] if x['name'] == name)
    start = 1024 if name == d.LEARNERS[0] else 0
    return [dict(assignment_id=f'{name}_a{i:04}', external_origin=o, native_origin=plan['native_origins'][str(o)],
                 rng_owner=d.training_owner(o)) for i, o in enumerate(learner['training_origins']) if i >= start]


def checkpoint_roles(plan):
    return [dict(learner=n, checkpoint=u, path=str((Path(plan['parent_output']) if n == d.LEARNERS[0] and u in (0,8,16) else OUTPUT)/n/f'checkpoint_{u:03}.pt'))
            for n in d.LEARNERS for u in d.CHECKPOINTS]


def verify_index(directory):
    index = load(directory/'output_hashes.json')
    actual = {x.relative_to(directory).as_posix() for x in directory.rglob('*') if x.is_file()}
    d.require(actual == set(index) | {'output_hashes.json'}, 'Output index membership drift')
    for name, expected in index.items():
        path = (directory/name).resolve()
        d.require(path.is_relative_to(directory.resolve()) and sha(path) == expected, 'Committed child evidence drift')


def progress(plan, manifest_sha):
    d.require(not (PROTOCOL/'STOP_FOR_REVIEW.json').exists(), 'Child permanently stopped;no retry/next stage')
    complete = []; missing = False
    for name in d.LEARNERS:
        directory = OUTPUT/name; marker = PROTOCOL/f'{name}_opened.json'
        if not directory.exists():
            d.require(not marker.exists(), 'Interrupted learner opening;no retry'); missing = True; continue
        d.require(not missing and marker.exists() and (directory/'receipt.json').exists(), 'Out-of-order or partial learner')
        verify_index(directory); receipt = load(directory/'receipt.json')
        closed=load(PROTOCOL/f'{name}_complete.json')
        d.require(closed==dict(manifest_sha256=manifest_sha,receipt_sha256=sha(directory/'receipt.json'),output_index_sha256=sha(directory/'output_hashes.json')),
                  'Committed stage closure drift')
        start = 1024 if name == d.LEARNERS[0] else 0
        d.require(receipt['status'] == 'complete' and receipt['manifest_sha256'] == manifest_sha and receipt['episodes'] == 2048 and
                  receipt['updates'] == 32 and receipt['child_complete_runs'] == 2048-start and receipt['frozen_combat_verified'], 'Incomplete learner receipt')
        d.require({p.name for p in directory.iterdir() if p.is_dir()} == {f'{name}_a{i:04}' for i in range(start,2048)}, 'Missing/duplicate/replayed training assignment')
        updates = load(directory/'receipt.json')['update_metrics']
        d.require([x['update'] for x in updates] == list(range(start//64+1,33)) and sum(x['completed_episodes'] for x in updates) == 2048-start, 'Update suffix accounting')
        d.require(receipt['optimizer_steps'] == (400 if start else 0)+sum(x['optimizer_steps'] for x in updates) and
                  receipt['card_transitions'] == (6114 if start else 0)+sum(x['card_transitions'] for x in updates), 'Combined optimizer/sample accounting')
        scheduled={a['assignment_id']:a for a in assignments(plan,name)}
        for u in updates:
            record=load(directory/f"update_{u['update']:03}.json")
            d.require({k:v for k,v in record.items() if k!='episodes'}==u and len(record['episodes'])==64,'Committed update metadata')
            for episode in record['episodes']:
                case=load(directory/episode['assignment_id']/'receipt.json')
                d.require(case['assignment']==scheduled[episode['assignment_id']] and case['error'] is None and
                          case['endpoint']['outcome']==episode['outcome'] and episode['outcome'] in ('boss_clear','death','timeout') and
                          case['terminal_reward']==episode['episodic_return']==(1 if episode['outcome']=='boss_clear' else -1) and
                          case['accounting']['completed_card_macro_transitions']==episode['card_transitions'], 'Committed case/credit/update mismatch')
        complete.append(name)
    if OUTPUT.exists():
        d.require((PROTOCOL/'child_opened.json').exists() and complete, 'Interrupted/unowned child output')
        d.require({x.name for x in OUTPUT.iterdir()} <= set(d.LEARNERS)|{'development_wave'}, 'Foreign child output')
    else: d.require(not (PROTOCOL/'child_opened.json').exists(), 'Interrupted child opening')
    return complete


def verify_checkpoint(path, name, update, plan, parent, manifest_sha):
    import torch
    state = torch.load(path, map_location='cpu', weights_only=True)
    d.require(sha(path) == Path(str(path)+'.sha256').read_text().strip(), 'Checkpoint sidecar drift')
    d.require(state['format']=='card-masked-complete-episode-ppo-1' and state['run_state']['cursor']==update*64 and
              state['phase'] == 'ready' and state['counters']['update_count'] == update and state['counters']['episodes'] == update*64 and
              state['config'] == plan['frozen']['ppo'] and state['architecture'] == plan['frozen']['architecture'] and
              state['gameplay'] == plan['frozen']['gameplay'] and state['task'] == plan['frozen']['task'] and state['support'] == plan['frozen']['support'] and
              state['gamma'] == state['gae_lambda'] == 1 and state['reward'] == 'sparse-terminal-boss-clear-plus1-task-loss-minus1', 'Checkpoint frozen/budget boundary')
    parent_ref = name == d.LEARNERS[0] and update in (0,8,16)
    d.require(state['provenance']['manifest_sha256'] == (r.PARENT_SHA if parent_ref else manifest_sha) and state['provenance']['learner'] == name,
              'Checkpoint protocol provenance')
    digest = d.tensor_identity(state['policy']); d.require(digest == state['policy_sha256'], 'Checkpoint policy digest')
    if update==0:d.require(digest==plan['initializations'][int(name[-1])-1]['tensor_sha256'],'Paired checkpoint000 initialization drift')
    if parent_ref: d.require(sha(path) == parent.bindings[path.relative_to(ROOT).as_posix()], 'Immutable parent checkpoint')
    else:
        prior = 400 if name == d.LEARNERS[0] else 0
        metrics = load(OUTPUT/name/'receipt.json')['update_metrics']
        steps = prior + sum(x['optimizer_steps'] for x in metrics if x['update'] <= update)
        d.require(state['counters']['optimizer_steps'] == steps and len(state['optimizer']['state'])==(20 if steps else 0) and
                  all(int(v['step']) == steps for v in state['optimizer']['state'].values()), 'Checkpoint Adam accounting')
    return dict(learner=name, checkpoint=update, path=str(path), sha256=sha(path), tensor_sha256=digest)


def ready_artifacts(plan, parent, manifest_sha):
    complete = progress(plan, manifest_sha); d.require(tuple(complete) == d.LEARNERS, 'All six learners must complete before development')
    summaries = {n: load(OUTPUT/n/'receipt.json') for n in d.LEARNERS}
    rows = [verify_checkpoint(Path(x['path']), x['learner'], x['checkpoint'], plan, parent, manifest_sha) for x in checkpoint_roles(plan)]
    w.ready_checkpoints(parent, OUTPUT, rows, summaries)
    return rows, summaries


def check_plan(manifest_sha, seal_sha):
    plan, parent, base, catalog, owners = context(manifest_sha, seal_sha)
    complete = progress(plan, manifest_sha)
    for row in checkpoint_roles(plan):
        if row['learner'] in complete and not(row['learner']==d.LEARNERS[0] and row['checkpoint'] in (0,8,16)):
            verify_checkpoint(Path(row['path']),row['learner'],row['checkpoint'],plan,parent,manifest_sha)
    if len(complete) == 6: ready_artifacts(plan, parent, manifest_sha)
    if (PROTOCOL/'wave_opened.json').exists():
        d.require((OUTPUT/'development_wave/receipt.json').exists(), 'Interrupted development wave;no retry')
        verify_index(OUTPUT/'development_wave')
        d.require(load(OUTPUT/'development_wave/receipt.json')['status'] == 'complete', 'Stopped development wave')
    return dict(status='VERIFIED',manifest_sha256=manifest_sha,seal_sha256=seal_sha,completed_learners=complete,
                next_stage= d.LEARNERS[len(complete)] if len(complete)<6 else ('complete' if (PROTOCOL/'wave_opened.json').exists() else 'development-wave'),
                carried_identities=len(parent.registry),new_scalar_roles=3841,remaining_training_episodes=11264,development_cases=3840,
                gameplay_or_inference_executed=False)


def metadata_boundary():
    import torch
    from sts2_env.core.rng import Rng
    def deny(*args, **kwargs): raise RuntimeError('Preflight forbids native RNG, policy inference and optimizer execution')
    Rng.__init__ = deny; torch.nn.Module.__init__ = deny; torch.nn.Module._call_impl = deny
    torch.optim.Optimizer.__init__ = deny; torch.optim.Adam.step = deny; torch.manual_seed = deny


@contextmanager
def lock():
    import msvcrt
    with (PROTOCOL/'execution.lock').open('a+b') as f:
        if f.tell() == 0: f.write(b'0'); f.flush()
        f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        try: yield
        finally: f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def stop(error, stage):
    if not (PROTOCOL/'STOP_FOR_REVIEW.json').exists():
        write(PROTOCOL/'STOP_FOR_REVIEW.json', dict(stage=stage,error=error_record(error),no_retry=True))


def preflight_child(manifest_sha, seal_sha):
    result = subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--check-plan','--manifest-sha256',manifest_sha,'--seal-sha256',seal_sha],
                            check=True,capture_output=True,text=True)
    return json.loads(result.stdout)


def run_suffix(trainer, rows, factory, update, checkpoint):
    start = trainer.update_count
    d.require(start in (0,16) and len(rows) == (32-start)*64, 'Exact suffix only')
    for cursor in range(0,len(rows),64):
        rollout = trainer.collect(rows[cursor:cursor+64], factory)
        d.require(len(rollout.episodes) == 64 and all(x['outcome'] in ('boss_clear','death','timeout') for x in rollout.episodes), 'Unsupported/incomplete rollout;no update')
        update(rollout)
        if trainer.update_count in d.CHECKPOINTS: checkpoint(trainer.update_count)


def execute_learner(name, manifest_sha, seal_sha):
    d.require(preflight_child(manifest_sha,seal_sha)['next_stage'] == name, 'Exact next stage only')
    with lock():
        plan,parent,base,catalog,owners = context(manifest_sha,seal_sha)
        complete = progress(plan,manifest_sha); d.require(d.LEARNERS[len(complete)] == name, 'Concurrent/out-of-order stage')
        marker = PROTOCOL/f'{name}_opened.json'
        write(marker,dict(manifest_sha256=manifest_sha,learner=name,attempts=1))
        try:
            train_opened(name,plan,parent,base,owners,complete,manifest_sha)
            write(PROTOCOL/f'{name}_complete.json',dict(manifest_sha256=manifest_sha,receipt_sha256=sha(OUTPUT/name/'receipt.json'),
                                                       output_index_sha256=sha(OUTPUT/name/'output_hashes.json')))
        except BaseException as error: stop(error,name); raise


def train_opened(name,plan,parent,base,owners,complete,manifest_sha):
    import torch
    from sts2_env.gym_env.card_ppo import CardPPO,PPOConfig
    from sts2_env.gym_env.card_ppo_model import ModelConfig
    from sts2_env.gym_env.card_ppo_accounting import snapshot,summarize
    from scripts import card_reliability as q
    begin=time.perf_counter(); trainer=None; combat=None; directory=OUTPUT/name; attempted=completed=0; metrics=[]
    status='STOP_FOR_REVIEW'; caught=None
    for prior in complete: merge_runtime(owners,load(OUTPUT/prior/'runtime_rng_registry.json'),plan['training_pool'])
    initial=plan['initializations'][int(name[-1])-1]; learner=next(x for x in plan['learners'] if x['name']==name)
    try:
        torch.set_num_threads(1)
        trainer=CardPPO(init_seed=initial['seed'],action_seed=learner['action_seed'],minibatch_seed=learner['minibatch_seed'],
                        config=PPOConfig(**plan['frozen']['ppo']),model_config=ModelConfig(**plan['frozen']['model']),
                        provenance=dict(manifest_sha256=manifest_sha,parent_manifest_sha256=r.PARENT_SHA,learner=name,pair=int(name[-1])))
        payload=torch.load(ROOT/initial['artifact'],map_location='cpu',weights_only=True)
        d.verify_initial_tensors(trainer.model.state_dict(),payload['policy'],initial['tensor_sha256'])
        if name==d.LEARNERS[0]:
            r.restore_into(trainer,parent,plan)  # OUTPUT must still not exist.
            write(PROTOCOL/'restoration_receipt.json',dict(parent_state_identity=parent.expected,restored_before_output_open=True,cursor=trainer.episodes,next_update=trainer.update_count+1))
        if not OUTPUT.exists():
            write(PROTOCOL/'child_opened.json',dict(manifest_sha256=manifest_sha,parent_manifest_sha256=r.PARENT_SHA))
            OUTPUT.mkdir(exist_ok=False)
        directory.mkdir(exist_ok=False)
        combat=q.load_frozen_combat()
        def frozen():
            q.verify_frozen_combat(combat); d.require(q.controller_provenance()==plan['frozen']['controllers'],'Frozen controller drift')
            for n,h in plan['source_bindings'].items(): d.require(sha(ROOT/n)==h,'Runtime source drift: '+n)
        def checkpoint(u):
            trainer.save(directory/f'checkpoint_{u:03}.pt',run_state=dict(cursor=u*64,owner_registry=owners))
        @contextmanager
        def factory(assignment):
            nonlocal attempted,completed
            d.require(assignment in rows and assignment['external_origin'] not in base.scopes,'Exact training assignment/separation')
            attempted+=1; case=directory/assignment['assignment_id'];case.mkdir(exist_ok=False);journal=None;error=None
            try:
                with q.native_case(assignment,case,combat,base.history,base.hard,owners) as env:
                    journal=env.journal;yield env
            except BaseException as exc: error=q.exception_diagnostic(exc);raise
            finally:
                endpoint=None if journal is None else journal.endpoint
                if error is None and endpoint and endpoint['outcome'] in ('boss_clear','death','timeout'):completed+=1
                write(case/'receipt.json',dict(assignment=assignment,error=error,endpoint=endpoint,accounting=None if journal is None else journal.accounting(),
                                              terminal_reward=None if error or endpoint is None else endpoint['terminal_reward']))
        def update(rollout):
            before=snapshot(trainer.model);value=trainer.update(rollout);value.update(summarize(before,trainer.model,rollout,value));frozen()
            write(directory/f'update_{trainer.update_count:03}.json',dict(value,episodes=rollout.episodes));metrics.append(value)
        rows=assignments(plan,name)
        if name!=d.LEARNERS[0]:checkpoint(0)
        run_suffix(trainer,rows,factory,update,checkpoint)
        frozen();parent.assert_live()
        d.require(trainer.episodes==2048 and trainer.update_count==32 and completed==len(rows),'Learner budget incomplete')
        status='complete'
    except BaseException as error:
        caught=error_record(error)
        partial=getattr(error,'partial',None)
        if partial is not None and directory.exists():write(directory/'collection_failure.json',dict(training_eligible=False,completed_episodes=partial.episodes,partial_card_transitions=len(partial.records)))
        raise
    finally:
        if directory.exists():
            verified=False
            if combat is not None:
                try:q.verify_frozen_combat(combat);verified=True
                except BaseException as error:status='STOP_FOR_REVIEW';caught=error_record(error)
            write(directory/'runtime_rng_registry.json',owners)
            parent_runs=1024 if name==d.LEARNERS[0] else 0
            write(directory/'receipt.json',dict(status=status,error=caught,manifest_sha256=manifest_sha,parent_manifest_sha256=r.PARENT_SHA,
                learner=name,episodes=0 if trainer is None else trainer.episodes,updates=0 if trainer is None else trainer.update_count,
                parent_complete_runs=parent_runs,child_complete_runs=completed,child_attempted=attempted,child_failed=attempted-completed,
                child_not_run=2048-parent_runs-attempted,optimizer_steps=0 if trainer is None else trainer.optimizer_steps,
                child_optimizer_steps=(0 if trainer is None else trainer.optimizer_steps)-(400 if parent_runs else 0),
                card_transitions=0 if trainer is None else trainer.card_transitions,update_metrics=metrics,frozen_combat_verified=verified,seconds=time.perf_counter()-begin))
            write(directory/'output_hashes.json',{x.relative_to(directory).as_posix():sha(x) for x in directory.rglob('*') if x.is_file()})
            if status!='complete':stop(RuntimeError(str(caught)),name)
    d.require(status=='complete','Child permanently stopped;review required')


def execute_wave(manifest_sha,seal_sha):
    d.require(preflight_child(manifest_sha,seal_sha)['next_stage']=='development-wave','Training must finish first;no repeat wave')
    with lock():
        plan,parent,base,catalog,owners=context(manifest_sha,seal_sha)
        bindings,summaries=ready_artifacts(plan,parent,manifest_sha)
        authority=EventAuthority.from_verified_base(base,catalog)
        study=authority.authorize_wave(parent,plan['development_wave'],owners,bindings,summaries)
        write(PROTOCOL/'wave_opened.json',dict(manifest_sha256=manifest_sha,cases=3840,attempts=1))
        try: wave_opened(plan,parent,authority,study,owners,bindings,manifest_sha)
        except BaseException as error:stop(error,'development-wave');raise


def wave_opened(plan,parent,authority,study,owners,bindings,manifest_sha):
    import torch
    from sts2_env.gym_env.card_ppo_model import CardActorCritic,ModelConfig,policy_digest
    from sts2_env.gym_env.card_training_evaluation import collect_case
    from experiments.origin_diversity.evaluation import native_case
    from scripts import card_reliability as q
    torch.set_num_threads(1); output=OUTPUT/'development_wave';output.mkdir(exist_ok=False)
    ledger=w.WaveLedger(study.evaluation,readiness_verified=True);caught=None;combat=None;model=None;active=None
    try:
        combat=q.load_frozen_combat()
        for binding in bindings:
            initial=plan['initializations'][int(binding['learner'][-1])-1]
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(initial['seed']);model=CardActorCritic(ModelConfig(**plan['frozen']['model']))
            state=torch.load(binding['path'],map_location='cpu',weights_only=True);model.load_state_dict(state['policy']);del state
            model.eval();before=policy_digest(model);d.require(before==binding['tensor_sha256'],'Loaded wave model mismatch')
            rows=[dict(x) for x in study.evaluation if x['learner']==binding['learner'] and x['checkpoint']==binding['checkpoint']]
            for row in rows:
                ledger.claim(row);active=output/row['assignment_id'];active.mkdir(exist_ok=False);endpoint=None;accounting=None;result=None;error=None
                try:
                    ticket=authority.ticket(study,row,owners,authority.forbidden)
                    assignment=dict(row,native_origin=ticket.native_origin,rng_owner=ticket.owner)
                    with native_case(authority,ticket,active,combat,owners,authority.forbidden) as env:
                        try: result=collect_case(model,assignment,env)
                        finally:endpoint=env.journal.endpoint;accounting=env.journal.accounting()
                    d.require(policy_digest(model)==before,'Wave mutated policy');q.verify_frozen_combat(combat)
                    ledger.finish(result=result)
                except BaseException as exc:
                    error=q.exception_diagnostic(exc)
                    if ledger.pending is not None:
                        try:ledger.finish(error=error)
                        except ValueError:pass
                    raise
                finally:
                    write(active/'receipt.json',dict(assignment=row,result=result,error=error,endpoint=endpoint,accounting=accounting,
                                                     training_eligible=False,terminal_reward=None if error or result is None else result['terminal_reward']))
            authority.assert_live();model=None
        d.require(ledger.accounting()['complete'],'Incomplete new wave')
    except BaseException as error:caught=error_record(error);raise
    finally:
        receipt=dict(ledger.accounting(),manifest_sha256=manifest_sha,error=caught,results=ledger.results,independent_final=False)
        if caught is not None:receipt['status']='STOP_FOR_REVIEW'
        write(output/'receipt.json',receipt)
        write(output/'output_hashes.json',{x.relative_to(output).as_posix():sha(x) for x in output.rglob('*') if x.is_file()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest-sha256',required=True);parser.add_argument('--seal-sha256',required=True)
    modes=parser.add_mutually_exclusive_group(required=True);modes.add_argument('--check-plan',action='store_true')
    modes.add_argument('--execute-learner',choices=d.LEARNERS);modes.add_argument('--execute-development-wave',action='store_true')
    args=parser.parse_args()
    if args.check_plan:
        metadata_boundary();print(json.dumps(check_plan(args.manifest_sha256,args.seal_sha256),sort_keys=True));return
    if args.execute_learner:execute_learner(args.execute_learner,args.manifest_sha256,args.seal_sha256)
    else:execute_wave(args.manifest_sha256,args.seal_sha256)


if __name__=='__main__':main()
