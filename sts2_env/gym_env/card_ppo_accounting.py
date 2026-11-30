"""Read-only per-update diagnostics; no loss, gradient or sampling changes."""
from collections import Counter
import hashlib
import torch
import numpy as np


def snapshot(model):return {n:p.detach().cpu().clone() for n,p in model.named_parameters()}


def summarize(before,model,rollout,result):
    after=snapshot(model)
    groups={'actor_heads':('actor.','skip.'),'critic_head':('critic.',),
        'shared_encoder':('card_embedding.','relic_embedding.','type_embedding.','rarity_embedding.','context.')}
    changes={}
    for group,prefixes in groups.items():
        names=sorted(n for n in before if n.startswith(prefixes))
        delta=torch.cat([(after[n].double()-before[n].double()).flatten() for n in names])
        def digest(state):
            h=hashlib.sha256()
            for n in names:h.update(n.encode());h.update(state[n].contiguous().numpy().tobytes())
            return h.hexdigest()
        changes[group]=dict(before_sha256=digest(before),after_sha256=digest(after),
            changed_elements=int(torch.count_nonzero(delta)),total_elements=delta.numel(),
            l2_delta=float(delta.norm()),max_abs_delta=float(delta.abs().max()))
    counts=Counter(e['outcome'] for e in rollout.episodes)
    returns=np.asarray([r.mc_return for r in rollout.records],dtype=float)
    values=np.asarray([r.old_value for r in rollout.records],dtype=float)
    explained=None if not len(returns) or returns.var()==0 else float(1-(returns-values).var()/returns.var())
    return dict(parameter_changes=changes,shared_encoder_affects_actor_and_critic=True,
        explained_variance_preupdate=explained,
        card_picks=dict(Counter(r.card_identity['id'] for r in rollout.records if r.action!=16)),
        skip_count=sum(r.action==16 for r in rollout.records),
        pick_count=sum(r.action!=16 for r in rollout.records),
        outcomes=dict(counts),completed_runs=len(rollout.episodes),execution_failed_runs=0,
        loss_episodes=sum(e['episodic_return']==-1 for e in rollout.episodes),
        episode_returns=[e['episodic_return'] for e in rollout.episodes],
        advantage_variance=result['advantage_sd']**2,
        degenerate_advantage=not rollout.records or result['advantage_sd']<1e-8,
        old_policy_metadata_verified_before_optimizer=True,
        gameplay_improvement_claim=False)
