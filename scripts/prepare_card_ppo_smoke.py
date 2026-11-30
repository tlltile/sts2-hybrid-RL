"""Phase7E2 metadata-only one-block smoke allocator. Never executes training.

Explicit proposal arguments are checked once; collisions stop without searching
or replacing candidates. Current allocation directory is the only census exclusion.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
from pathlib import Path
import zipfile

from scripts import train_card_ppo as runner
from sts2_env.core.rng import Rng
from sts2_env.core.gameplay_revisions import gameplay_revisions_match
from sts2_env.gym_env.card_selection_observation import MANIFEST

p=runner.protocol


def allocation(origins,learner_seeds,history,hard):
    if len(origins)!=4 or len(set(origins))!=4 or len(learner_seeds)!=3:
        raise ValueError('Exactly four distinct origins and three learner RNG streams required')
    if list(origins)!=list(range(origins[0],origins[0]+4)):
        raise ValueError('The single prospective proposal must be an ascending consecutive block')
    owners={};rows=[]
    def reserve(values,owner):
        for value in sorted(values):
            if type(value) is not int or not 0<=value<=0xFFFFFFFF or p.stream_conflicts({value},history,hard,owners,owner):
                raise ValueError(f'Historical/protected/reserved proposal collision: {owner} {value}; no replacement')
            if str(value) in owners:raise ValueError(f'Cross-owner proposal collision: {value}; no replacement')
            owners[str(value)]=owner
    for key,value in zip(('init_seed','action_seed','minibatch_seed'),learner_seeds):
        reserve({value},f'learner:smoke_root1:{key}')
    for i,origin in enumerate(origins):
        if type(origin) is not int or origin<0 or origin in history or origin in hard:
            raise ValueError('Non-novel origin; stop before projection')
        streams=p.projected(origin);reserve(streams,f'origin:{origin}')
        rows.append(dict(index=i,assignment_id=f'smoke_{i:02}',external_origin=origin,
            native_origin=p.native_origin(origin),projected_streams=sorted(streams),role='development-training-only'))
    return rows,owners


def prepare(directory: Path,origins,learner_seeds,authorization: str):
    directory=directory.resolve()
    directory.mkdir(parents=True,exist_ok=False)
    # Exclude this fresh prospective directory only, including partial failure evidence.
    preserve=['sts2_env/gym_env/card_ppo.py','sts2_env/gym_env/card_ppo_model.py',
        'scripts/train_card_ppo.py','sts2_env/gym_env/card_decision_env.py',
        'sts2_env/gym_env/card_selection_observation.py','sts2_env/core/gameplay_revisions.py',
        'output/phase7d3_allocation_v2/manifest.json','output/phase7d3_allocation_v2/seal.json',
        'output/phase7d3_coverage_v1/receipt.json','output/phase7e1_card_ppo_v1/finalization.json']
    preserve += [runner.controller_provenance()['combat_checkpoint']]
    preservation={name:p.sha(p.ROOT/name) for name in preserve}
    p.write(directory/'preservation_before.json',preservation)
    try:
        if not authorization or not gameplay_revisions_match():raise ValueError('Missing authorization or gameplay contract mismatch')
        history,records,census=p.extend_history(exclude_directory=directory)
        hard=p.hard_reservations()
        # All opened Phase7D paired/anchor/diagnostic streams are unavailable to training.
        prior=p.ROOT/'output/phase7d3_allocation_v2'
        prior_seal=p.load(prior/'seal.json')
        for name in ('manifest.json','allocation_check.json'):
            if p.sha(prior/name)!=prior_seal['artifacts'][name]:raise ValueError('Phase7D reservation evidence drift')
        validation_owners=p.load(prior/'allocation_check.json')['owner_reservations']
        hard.update(map(int,validation_owners))
        registry=p.ROOT/'output/phase7d3_coverage_v1/runtime_rng_registry.json'
        hard.update(map(int,p.load(registry)))
        rows,owners=allocation(origins,learner_seeds,history,hard)
        architecture=runner.describe()['architecture']
        sources=p.source_hashes()
        sources['scripts/report_card_ppo_smoke.py']=p.sha(p.ROOT/'scripts/report_card_ppo_smoke.py')
        p.write(directory/'allocation_plan.json',dict(authorization_reference=authorization,
            rule='One fixed explicit proposal: ascending consecutive origin block; learner streams supplied in init/action/minibatch order. No search, retries or gameplay.',
            origins=list(origins),learner_seeds=list(learner_seeds),assignments=rows,
            native_constructors_executed=0,training_executed=False))
        for name,value in [('history_values.json',sorted(history)),('hard_reservations.json',sorted(hard)),
            ('owner_reservations.json',owners),('historical_inputs.json',records),('census.json',census),
            ('observation_schema.json',MANIFEST),('source_manifest.json',sources),
            ('runtime_dependencies.json',{d.metadata['Name']:d.version for d in importlib.metadata.distributions() if d.metadata['Name']})]:
            p.write(directory/name,value)
        with zipfile.ZipFile(directory/'source_snapshot.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
            for name in sources:z.write(p.ROOT/name,name)
        root=dict(name='smoke_root1',**dict(zip(('init_seed','action_seed','minibatch_seed'),learner_seeds)),assignments=rows)
        manifest=dict(version=runner.PLAN_VERSION,role='development-training-only',authorization_reference=authorization,
            allocation_projection=p.projection_contract(),
            execution_authorization='NOT GRANTED: separate user instruction required',
            canonical_plan_directory=str(directory),schema_sha256=runner.SCHEMA_HASH,
            task=runner.TASK_VERSION,gameplay=runner.GAMEPLAY_REVISION,support=runner.CARD_SUPPORT_CONTRACT,
            trainer=runner.TRAINER_VERSION,runtime=p.runtime(),learner_sources=runner.learner_sources(),
            source_manifest=p.source_hashes(),controllers=runner.controller_provenance(),architecture=architecture,
            model=asdict(runner.ModelConfig()),ppo=asdict(runner.PPOConfig(runs_per_rollout=4)),
            mode='smoke',updates=1,checkpoints=[0,1],validation_during_training=False,
            history_file='history_values.json',hard_reservations_file='hard_reservations.json',
            owner_reservations_file='owner_reservations.json',historical_inputs=records,roots=[root],
            budget=dict(assigned_runs=4,max_native_decisions_per_run=2000,max_combat_turns=200,
                maximum_total_native_decisions=8000,rollouts=1,updates=1,retries=0,replacements=0),
            actions=dict(candidate_slots=16,skip=16,total=17,legal_mask='exact CardDecisionEnv semantic mask'),
            reward=dict(boss_clear=1,death=-1,timeout=-1,intermediate=0,unsupported=None,
                gamma=1.,gae_lambda=1.,zero_card='Count endpoint without fabricated actions'),
            reporting=dict(script='scripts/report_card_ppo_smoke.py',source_sha256=p.sha(p.ROOT/'scripts/report_card_ppo_smoke.py'),
                parameter_groups=['actor_heads','critic_head','shared_encoder'],
                no_performance_claim_from_parameter_movement=True),
            stop='First unsupported/native/storage/interruption error: preserve partial evidence; no retry or replacement',
            novelty=dict(proposed_blocks=1,collisions=0,replacements=0,owned_stream_values=len(owners),
                history_values=len(history),hard_reservations=len(hard),phase7d_reserved_values=len(validation_owners),
                later_native_constructors='Runtime constructor guard checks unprojected later streams; no universal no-collision claim'))
        p.write(directory/'manifest.json',manifest)
        artifacts={file.name:p.sha(file) for file in directory.iterdir() if file.is_file()}
        p.write(directory/'seal.json',dict(manifest_sha256=artifacts['manifest.json'],artifacts=artifacts,
            training_executed=False,allocation_only=True))
        runner.verify_plan(directory/'manifest.json',artifacts['manifest.json'])
        unchanged={name:p.sha(p.ROOT/name)==h for name,h in preservation.items()}
        if not all(unchanged.values()):raise ValueError('Preservation drift')
        p.write(directory/'preparation_receipt.json',dict(verified=True,manifest_sha256=artifacts['manifest.json'],
            assigned_runs=4,novelty=manifest['novelty'],preservation_unchanged=unchanged,
            native_constructors_executed=0,training_executed=False,opening_marker_present=False))
        return artifacts['manifest.json']
    except BaseException as error:
        p.write(directory/'preparation_error.json',dict(error=f'{type(error).__name__}: {error}',
            training_executed=False,replacements=0,status='STOP_FOR_REVIEW'))
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--origins',type=int,nargs=4,required=True)
    parser.add_argument('--learner-streams',type=int,nargs=3,required=True)
    parser.add_argument('--authorization-reference',required=True)
    args=parser.parse_args()
    original=Rng.__init__
    def forbidden(*_,**__):raise RuntimeError('Metadata preparation cannot construct native RNG')
    Rng.__init__=forbidden
    try:print(prepare(args.output,args.origins,args.learner_streams,args.authorization_reference))
    finally:Rng.__init__=original


if __name__=='__main__':main()
