"""Read-only, post-execution smoke diagnostics. Never constructs a game or updates PPO."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np
import torch

from scripts import train_card_ppo as runner
from sts2_env.gym_env.card_ppo import CardPPO,mask_hash
from sts2_env.gym_env.card_ppo_model import observation_tensors,policy_digest
from sts2_env.gym_env.card_selection_observation import observation_hash

p=runner.protocol


def jsonl(path):
    if not path.exists():return []
    import json
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def parameter_changes(before,after):
    """Disjoint heads and shared parameters; report shared actor/value influence explicitly."""
    groups={'actor_heads':('actor.','skip.'),'critic_head':('critic.',),
        'shared_encoder':('card_embedding.','relic_embedding.','type_embedding.','rarity_embedding.','context.')}
    result={}
    a=dict(before.named_parameters());b=dict(after.named_parameters())
    for group,prefixes in groups.items():
        names=sorted(n for n in a if n.startswith(prefixes))
        vectors=[(b[n].detach().double()-a[n].detach().double()).flatten() for n in names]
        delta=torch.cat(vectors)
        def digest(model):
            h=hashlib.sha256()
            for n in names:h.update(n.encode());h.update(dict(model.named_parameters())[n].detach().contiguous().numpy().tobytes())
            return h.hexdigest()
        result[group]=dict(before_sha256=digest(before),after_sha256=digest(after),
            changed_elements=int(torch.count_nonzero(delta)),total_elements=delta.numel(),
            l2_delta=float(delta.norm()),max_abs_delta=float(delta.abs().max()))
    return result


def analyze(plan_path: Path,output: Path,expected_sha256: str):
    if p.sha(plan_path)!=expected_sha256:raise ValueError('Approved manifest hash mismatch')
    plan=p.load(plan_path);seal=p.load(plan_path.parent/'seal.json')
    if seal['manifest_sha256']!=expected_sha256:raise ValueError('Seal identity mismatch')
    for name,h in seal['artifacts'].items():
        target=(plan_path.parent/name).resolve()
        if not target.is_relative_to(plan_path.parent.resolve()) or p.sha(target)!=h:raise ValueError('Sealed artifact drift')
    receipt=p.load(output/'receipt.json')
    if receipt['manifest_sha256']!=expected_sha256:raise ValueError('Output manifest identity mismatch')
    for name,h in p.load(output/'output_hashes.json').items():
        target=(output/name).resolve()
        if not target.is_relative_to(output.resolve()) or p.sha(target)!=h:raise ValueError('Output evidence hash mismatch')
    root=plan['roots'][0];folder=output/root['name']
    provenance=dict(manifest_sha256=expected_sha256,controllers=plan['controllers'],
        learner_sources=plan['learner_sources'],runtime=plan['runtime'],root=root['name'])
    checkpoint0=folder/'checkpoint_000.pt';checkpoint1=folder/'checkpoint_001.pt'
    before=None;after=None;checkpoints={}
    for name,path in [('before',checkpoint0),('after',checkpoint1)]:
        if path.exists():
            loaded,_=CardPPO.load(path,expected_provenance=provenance)
            if loaded.model.architecture()!=plan['architecture'] or loaded.config!=runner.PPOConfig(**plan['ppo']):
                raise ValueError('Checkpoint model/optimizer configuration mismatch')
            checkpoints[name]=dict(sha256=p.sha(path),policy_sha256=policy_digest(loaded.model),
                optimizer_steps=loaded.optimizer_steps,verified=True)
            if name=='before':before=loaded
            else:after=loaded
    cases=[];returns=[];advantages=[];max_lp_error=0.;max_value_error=0.;verified_decisions=0
    outcomes=Counter();accounting=Counter();unpaired_samples=0
    for assignment in root['assignments']:
        case=folder/assignment['assignment_id'];case_receipt=case/'receipt.json'
        if not case_receipt.exists():
            cases.append(dict(assignment_id=assignment['assignment_id'],status='not_run_or_incomplete_receipt'));continue
        row=p.load(case_receipt);endpoint=row['endpoint'];events=jsonl(case/'events.jsonl')
        observations={v['sha256']:v['value'] for v in jsonl(case/'observations.jsonl')}
        if any(p.digest(v)!=h for h,v in observations.items()):raise ValueError('Observation object hash mismatch')
        samples=[e for e in events if e['kind']=='ppo_sample'];decisions=[e for e in events if e['kind']=='decision']
        transitions=[e for e in events if e['kind']=='transition'];episodes=[e for e in events if e['kind']=='ppo_episode']
        if len(samples)<len(decisions):raise ValueError('Dispatched action lacks original sample')
        unpaired_samples+=len(samples)-len(decisions)
        for sample,decision in zip(samples,decisions):
            for s,d in [('selected_action','selected_action'),('policy_version','policy_version'),
                ('observation_ref','observation_ref'),('action_mask','action_mask'),
                ('old_log_probability','log_probability'),('old_value','value_estimate')]:
                if sample[s]!=decision[d]:raise ValueError(f'Sampled/dispatched metadata mismatch: {s}')
            obs={k:np.asarray(v,np.float32) for k,v in observations[sample['observation_ref']].items()}
            mask=np.asarray(sample['action_mask'],bool);action=sample['selected_action']
            if (sample['mask_sha256']!=mask_hash(mask) or observation_hash(obs)!=sample['observation_sha256']
                or not mask[action] or before is None):raise ValueError('Old state/mask/legal action mismatch')
            if sample['policy_version']!=before.version():raise ValueError('Rollout used a different policy version')
            with torch.no_grad():
                dist,value=before.model(observation_tensors(obs),mask[None])
                lp=float(dist.log_prob(torch.tensor([action])));v=float(value)
            max_lp_error=max(max_lp_error,abs(lp-sample['old_log_probability']))
            max_value_error=max(max_value_error,abs(v-sample['old_value']))
            if abs(lp-sample['old_log_probability'])>2e-5 or abs(v-sample['old_value'])>2e-5:
                raise ValueError('Old actor/critic recomputation mismatch')
            verified_decisions+=1
        if episodes:
            if len(episodes)!=1 or endpoint is None or len(transitions)!=len(decisions):raise ValueError('Episode accounting mismatch')
            ep=episodes[0];returns.append(ep['episodic_return'])
            if transitions:
                if (any(t['reward']!=0 or t['terminated'] for t in transitions[:-1])
                    or not transitions[-1]['terminated'] or sum(t['reward'] for t in transitions)!=ep['episodic_return']):
                    raise ValueError('Terminal reward was duplicated or episode incomplete')
            elif decisions or not ep['terminal_on_reset']:raise ValueError('Zero-card episode accounting mismatch')
            advantages += [ep['episodic_return']-d['value_estimate'] for d in decisions]
        if endpoint:outcomes[endpoint['outcome']]+=1
        accounting.update(row['accounting'])
        cases.append(dict(assignment_id=assignment['assignment_id'],error=row['error'],endpoint=endpoint,
            completed_episode=bool(episodes),samples=len(samples),decisions=len(decisions),transitions=len(transitions)))
    update_path=folder/'update_001.json';update=p.load(update_path) if update_path.exists() else None
    complete=receipt['status']=='complete'
    if complete:
        if (len(returns)!=len(root['assignments']) or after is None or update is None
            or unpaired_samples or verified_decisions!=receipt['total_card_transitions']):raise ValueError('Completed smoke accounting mismatch')
        if (policy_digest(before.model)!=update['policy_before'] or policy_digest(after.model)!=update['policy_after']
            or after.optimizer_steps!=receipt['total_optimizer_steps']):raise ValueError('Checkpoint/update counters mismatch')
    return dict(status=receipt['status'],assigned_runs=len(root['assignments']),completed_runs=len(returns),
        failed_runs=sum(bool(c.get('error')) for c in cases),not_completed_runs=len(cases)-len(returns),
        outcomes=dict(outcomes),boss_clears=outcomes['boss_clear'],deaths=outcomes['death'],timeouts=outcomes['timeout'],
        accounting=dict(accounting),card_decisions=verified_decisions,
        native_decisions=accounting['native_wrapper_accepted'],cases=cases,checkpoint_verification=checkpoints,
        parameter_changes=parameter_changes(before.model,after.model) if before is not None and after is not None else None,
        shared_parameters_affect_both_actor_and_critic=True,
        old_metadata_verification=dict(decisions_verified=verified_decisions,unpaired_samples=unpaired_samples,
            max_log_probability_abs_error=max_lp_error,max_value_abs_error=max_value_error,legal_masks_consistent=True),
        episode_returns=returns,episode_return_counts=dict(Counter(map(str,returns))),
        advantage_variance=float(np.var(advantages)) if advantages else None,
        all_loss=bool(returns) and all(r==-1 for r in returns),
        degenerate_policy_gradient_signal=not advantages or float(np.var(advantages))<1e-16,
        optimizer_and_timing=update,run_receipt=receipt,
        gameplay_improvement_claim=False,
        interpretation='Bounded wiring/finite-update smoke only. Parameter movement and critic fitting are not evidence of gameplay improvement. No automatic reward changes or retry.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',required=True,type=Path);parser.add_argument('--expected-sha256',required=True)
    parser.add_argument('--run-output',required=True,type=Path);parser.add_argument('--report',required=True,type=Path)
    args=parser.parse_args()
    if args.report.resolve().is_relative_to(args.run_output.resolve()):raise ValueError('Preserve run output: report must be outside it')
    p.write(args.report,analyze(args.plan,args.run_output,args.expected_sha256))
    print(args.report)


if __name__=='__main__':main()
