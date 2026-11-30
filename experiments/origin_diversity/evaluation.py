"""Exploratory3840-case orchestration using the frozen G1 case collector.

No CLI execution path. Future plan/owner allocation and separate execution
authorization are prerequisites. Importing this module imports no gameplay.
"""
from contextlib import contextmanager
import json
from pathlib import Path

from experiments.origin_diversity.contracts import require,LEARNERS,CHECKPOINTS,EVALUATOR_VERSION
from experiments.origin_diversity.development_reuse import sha

def write(path,value):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')

@contextmanager
def native_case(authority,ticket,case,combat,owners,forbidden):
    """Narrow replacement of the frozen factory's novelty-only guard port."""
    from scripts import card_reliability as q
    from sts2_env.core.rng import Rng
    from sts2_env.gym_env.compact_ppo_protocol import named_seed
    from sts2_env.core.gameplay_revisions import GAMEPLAY_REVISION,CARD_SUPPORT_CONTRACT
    journal=q.ReliabilityJournal(case);env=None
    try:
        with authority.guard(ticket,owners,journal,Rng,named_seed,forbidden):
            native=q.PublicTraceAdapter(q.Act1Env(q.StrategicDispatchRunEnv(character_id='Ironclad',ascension_level=0,
                max_steps=2000,max_combat_turns=200)),journal,gameplay_revision=GAMEPLAY_REVISION,support_contract=CARD_SUPPORT_CONTRACT)
            env=q.CardDecisionEnv(native,q.TraceController(q.MatchedControllerV2(combat,'D')),journal=journal,
                allowed_seeds=(ticket.external_origin,),run_id_prefix=ticket.assignment_id,max_native_decisions=2000)
            yield env
    finally:
        if env is not None:env.close()
        else:journal.close()

def evaluate_checkpoint(study,learner,checkpoint,model,combat,authority,owners,forbidden,output,
                        active_bindings,checkpoint_binding,learner_rng_snapshot,case_factory=None,collector=None,provenance_check=None,model_digest=None):
    """Exactly128 scheduled cases or first error. No training generator access."""
    require(learner in LEARNERS and checkpoint in CHECKPOINTS,'Unscheduled model/checkpoint')
    rows=[r for r in study.evaluation if r['learner']==learner and r['checkpoint']==checkpoint]
    require(len(rows)==128,'Complete128-origin denominator required')
    output=Path(output).resolve();expected=Path(study.canonical_output).resolve()/'development_evaluation'/f'{learner}_u{checkpoint:03}'
    require(output==expected,'Wrong canonical evaluation output')
    require(not output.exists(),'No evaluation retry/resume/overwrite');output.mkdir(parents=True)
    results=[];attempted=0;error=None;mode=getattr(model,'training',None)
    try:
        authority.assert_live(active_bindings)
        artifact=Path(study.canonical_output)/learner/f'checkpoint_{checkpoint:03}.pt'
        require(checkpoint_binding['learner']==learner and checkpoint_binding['update']==checkpoint and
            Path(checkpoint_binding['path']).resolve()==artifact.resolve() and sha(artifact)==checkpoint_binding['sha256'],'Checkpoint identity mismatch')
        if collector is None:
            from sts2_env.gym_env.card_training_evaluation import collect_case
            collector=collect_case
        if provenance_check is None:
            from sts2_env.gym_env.card_selection_controller import verify_frozen_combat,controller_provenance
            def provenance_check():
                verify_frozen_combat(combat)
                require(controller_provenance()==authority.evidence['frozen']['controllers'],'Frozen controller drift')
        if model_digest is None:
            from sts2_env.gym_env.card_ppo_model import policy_digest
            model_digest=lambda:policy_digest(model)
        if case_factory is None:
            case_factory=lambda ticket,case:native_case(authority,ticket,case,combat,owners,forbidden)
        before=model_digest();require(before==checkpoint_binding['tensor_sha256'],'Loaded model/checkpoint tensor mismatch')
        rng_before=learner_rng_snapshot()
        if mode is not None:model.eval()
        for row in rows:
            attempted+=1;case=output/row['assignment_id'];case.mkdir(exist_ok=False)
            result=None;caught=None;endpoint=None;accounting=None
            try:
                ticket=authority.ticket(study,row,owners,forbidden)
                # The original frozen collector owns policy metadata,terminal
                # reward and zero-card handling. No new gameplay evaluator.
                assignment=dict(row,native_origin=ticket.native_origin,rng_owner=ticket.owner)
                with case_factory(ticket,case) as env:
                    try:result=collector(model,assignment,env)
                    finally:endpoint=env.journal.endpoint;accounting=env.journal.accounting()
                require(result['outcome'] in ('boss_clear','death','timeout') and result['training_eligible'] is False,'Unsupported/incomplete result')
                require(result['assignment_id']==row['assignment_id'] and result['external_origin']==row['external_origin'],'Evaluation identity mismatch')
                require(result['terminal_reward']==(1 if result['outcome']=='boss_clear' else -1),'Frozen sparse reward mismatch')
                require(result['card_decisions']>=0 and endpoint is not None and endpoint['terminal_reward']==result['terminal_reward'],'Missing complete terminal/zero-card evidence')
                provenance_check();require(model_digest()==before,'Evaluation changed model tensors')
                require(learner_rng_snapshot()==rng_before,'Evaluation advanced learner RNG streams')
            except BaseException as exc:caught=dict(type=type(exc).__name__,message=str(exc));raise
            finally:write(case/'receipt.json',dict(assignment=dict(row),result=result,error=caught,endpoint=endpoint,accounting=accounting,
                training_eligible=False,terminal_reward=None if caught or result is None else result['terminal_reward']))
            results.append(result)
        authority.assert_live(active_bindings);provenance_check();require(model_digest()==before,'Final model drift')
        require(learner_rng_snapshot()==rng_before,'Final learner RNG drift')
    except BaseException as exc:
        authority._failed=True;error=dict(type=type(exc).__name__,message=str(exc))
    finally:
        if mode is not None:model.train(mode)
    receipt=dict(version=EVALUATOR_VERSION,label='exploratory-opened-development-not-independent-final',
        learner=learner,checkpoint=checkpoint,study_plan_sha256=study.plan_digest,assigned=128,attempted=attempted,
        completed=len(results),failed=attempted-len(results),not_run=128-attempted,error=error,
        status='complete' if error is None else 'STOP_FOR_REVIEW',results=results,training_eligible=False,
        clear_rate=sum(r['outcome']=='boss_clear' for r in results)/128 if error is None else None,
        paired_origin_reporting_required=True,no_checkpoint_selection=True)
    write(output/'summary.json',receipt)
    write(output/'output_hashes.json',{p.relative_to(output).as_posix():sha(p) for p in output.rglob('*') if p.is_file()})
    require(error is None,'STOP_FOR_REVIEW; preserve evidence and do not retry')
    return receipt

def progress_accounting(study,summaries):
    """Fixed3840 denominator,including future/unrun checkpoints and first error."""
    order=[(learner,checkpoint) for learner in LEARNERS for checkpoint in CHECKPOINTS]
    require(len(study.evaluation)==3840 and len(summaries)<=30,'Fixed evaluation denominator')
    failed=False;completed=attempted=0
    for summary,expected in zip(summaries,order):
        require(not failed and (summary['learner'],summary['checkpoint'])==expected and summary['assigned']==128,'Skipped/repeated checkpoint or continuation after error')
        require(summary['completed']+summary['failed']==summary['attempted'] and summary['attempted']+summary['not_run']==128,'Panel accounting mismatch')
        require(summary['status']!='complete' or summary['completed']==128 and summary['failed']==summary['not_run']==0,'Incomplete panel claimed complete')
        completed+=summary['completed'];attempted+=summary['attempted'];failed=summary['status']!='complete'
    return dict(assigned=3840,attempted=attempted,completed=completed,failed=attempted-completed,
        not_run=3840-attempted,complete=len(summaries)==30 and not failed,label='exploratory-development')
