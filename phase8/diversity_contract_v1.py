"""Pure metadata contracts for Sparse64/Sparse128; no RNG derivation or PPO."""
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from types import MappingProxyType

VERSION='phase8-sparse64-sparse128-1'
EVALUATOR_VERSION='phase8-exploratory-development-1'
CONDITIONS=('Sparse64','Sparse128')
LEARNERS=tuple(f'{condition}_r{pair}' for pair in (1,2,3) for condition in CONDITIONS)
CHECKPOINTS=(0,8,16,24,32)
FROZEN_KEYS=('gameplay','task','support','schema_sha256','observation_actions','reward','model','architecture','ppo','controllers','runtime','dependencies_sha256')

def require(ok,message):
    if not ok:raise ValueError(message)
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)
def digest(value):return hashlib.sha256(canonical(value).encode()).hexdigest()

def exposure_indices(condition):
    require(condition in CONDITIONS,'Unknown condition')
    result=[]
    for block in range(16):
        for q in range(2):
            group=(block+q)%2
            for k in range(32):
                j=(k+5*block)%32;shared=2*(32*group+j)
                result.extend((shared,shared+1 if condition=='Sparse128' else 2*(32*(1-group)+j)))
    counts=Counter(result)
    require(len(result)==2048 and len(counts)==(64 if condition=='Sparse64' else 128),'Exposure count')
    require(set(counts.values())=={32 if condition=='Sparse64' else 16},'Exposure repetitions')
    for start in range(0,2048,64):require(len(set(result[start:start+64]))==64,'Within-rollout duplication')
    return tuple(result)

def training_owner(origin):return f'phase8-matched-training-origin:{origin}'
def init_owner(pair):return f'phase8-pair:{pair}:initialization'
def action_owner(learner):return f'phase8-learner:{learner}:action'
def minibatch_owner(learner):return f'phase8-learner:{learner}:minibatch'
def evaluation_owner(learner,checkpoint,origin):return f'phase8-evaluation:{learner}:u{checkpoint:03}:{origin}'

def evaluation_slots(development):
    require(len(development)==128 and len(set(development))==128,'Exact development denominator')
    return tuple(dict(learner=learner,checkpoint=checkpoint,external_origin=origin,
        assignment_id=f'{learner}_u{checkpoint:03}_e{i:03}',role='exploratory-development')
        for learner in LEARNERS for checkpoint in CHECKPOINTS for i,origin in enumerate(development))

def tensor_identity(state):
    """Same named dtype/shape/byte identity as frozen model digest; no inference."""
    h=hashlib.sha256()
    for name,tensor in sorted(state.items()):
        tensor=tensor.detach().cpu().contiguous()
        h.update(name.encode());h.update(str(tensor.dtype).encode());h.update(str(tuple(tensor.shape)).encode());h.update(tensor.numpy().tobytes())
    return h.hexdigest()

def verify_initial_tensors(left,right,expected):
    require(tensor_identity(left)==tensor_identity(right)==expected,'Matched initialization tensors differ')

@dataclass(frozen=True)
class ValidatedStudy:
    plan_digest:str
    learners:tuple
    evaluation:tuple
    canonical_output:str

def validate_study(plan,evidence,history,hard,owners,forbidden):
    """Future allocated plan consumer. This function never allocates or derives."""
    require(plan['version']==VERSION and plan['role']=='development-training-only','Wrong Phase8 role')
    require(plan['checkpoints']==list(CHECKPOINTS) and plan['episodes_per_learner']==2048 and
        plan['updates']==32 and plan['runs_per_rollout']==64,'Budget/checkpoint change')
    require(plan['frozen']==evidence['frozen'],'Frozen PPO/model/reward/controller/runtime contract drift')
    pool=plan['training_pool'];require(pool==evidence['hypothetical_training_pool'] and len(pool)==128,'Exact discovered first128 pool required')
    development=tuple(r['external_origin'] for r in evidence['development'])
    require(not set(pool)&set(development),'Training/development origin collision')
    require(tuple(r['name'] for r in plan['learners'])==LEARNERS,'Exact six learner order')
    fresh=set()
    def scalar(value,owner):
        require(type(value) is int and 0<=value<2**64 and value not in history and value not in hard and not forbidden(value),'Historical/protected learner/action RNG')
        require(value not in fresh and owners.get(str(value))==owner,'Foreign/duplicate RNG ownership')
        fresh.add(value)
    require(len(plan['initializations'])==3,'Three pair-owned initializations required')
    for i,initial in enumerate(plan['initializations'],1):
        require(initial['pair']==i and initial['tensor_sha256'] and initial['artifact_sha256'],'Unbound initialization artifact')
        scalar(initial['seed'],init_owner(i))
    for learner in plan['learners']:
        name=learner['name'];pair=int(name[-1]);condition=name[:-3];initial=plan['initializations'][pair-1]
        require(learner['initial_artifact']==initial['artifact'] and learner['initial_tensor_sha256']==initial['tensor_sha256'],'Pair initialization binding')
        scalar(learner['action_seed'],action_owner(name));scalar(learner['minibatch_seed'],minibatch_owner(name))
        expected=[pool[i] for i in exposure_indices(condition)]
        require(learner['training_origins']==expected,'Exact exposure order required')
    require(len(fresh)==15,'15 learner RNG roles required')
    # Native projections must be supplied from a future reviewed allocation,
    # and retain one native owner for every use,never a learner RNG owner.
    require(plan['training_projections']==evidence['hypothetical_training_projections'],'Training projection binding')
    for origin,values in plan['training_projections'].items():
        for value in values:
            require(value not in history and value not in hard and not forbidden(value) and owners.get(str(value))==training_owner(origin),'Training native history/owner conflict')
    expected=evaluation_slots(development)
    require(len(plan['evaluation'])==len(expected)==3840,'Complete3840 evaluation cases required')
    require(plan['evaluation_label']=='exploratory-opened-development-not-independent-final','Explicit exploratory label required')
    scalar(plan['evaluation_master'],'phase8-evaluation-master')
    for row,slot in zip(plan['evaluation'],expected):
        require(all(row[k]==v for k,v in slot.items()),'Evaluation role/order/checkpoint mismatch')
        require(row['behavior']=='learned','Historical controls must not be replayed')
        scalar(row['action_seed'],evaluation_owner(row['learner'],row['checkpoint'],row['external_origin']))
    require(len(fresh)==3856,'15 learner plus3841 evaluation scalar roles required')
    require(isinstance(plan['canonical_output'],str) and plan['canonical_output'],'Canonical study output required')
    return ValidatedStudy(digest(plan),LEARNERS,tuple(MappingProxyType(dict(r)) for r in plan['evaluation']),plan['canonical_output'])
