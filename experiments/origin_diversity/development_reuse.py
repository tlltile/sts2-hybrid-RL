"""Exact owned-stream development replay,without subtracting historical values.

This is a NEW operation-specific constructor gate,not a successful invocation of
the frozen novelty-only guard. Training continues to use that original guard.
Unknown signatures are rejected even if otherwise fresh. No native RNG is
constructed when this module or its evidence loader is used.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import ast
import __future__
import hashlib
import importlib.metadata
import json
import marshal
from pathlib import Path
import platform
from numbers import Integral
import threading
from types import MappingProxyType

from experiments.origin_diversity.contracts import require,digest,evaluation_owner,ValidatedStudy,validate_study,FROZEN_KEYS,training_owner

VERSION='phase8-exact-owned-development-reuse-1'
DISCOVERY_VERSION='capacity-hypothesis-input-role-1'
G1_SHA='dd2cd2edf7f177f3a83995f429fbd64f86a0bacd0c3b31c263c411a74e7a9458'
DISCOVERY_B='409dcbad8593aeb6f46eb38a91474b21ee87612e3137bee5d5d88f50797d7eaf'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def runtime():
    return dict(python=platform.python_version(),platform=platform.platform(),
        dependencies={d.metadata['Name']:d.version for d in importlib.metadata.distributions() if d.metadata['Name']})
def constructor_identity(fn):
    return dict(qualname=fn.__qualname__,code_sha256=hashlib.sha256(marshal.dumps(fn.__code__)).hexdigest(),defaults=list(fn.__defaults__ or ()))
def inventory(root):
    patterns=('*/manifest.json','*/owner_reservations.json','*/runtime_rng_registry.json','*/allocation_check.json','*/allocation_plan.json','*/prospective_allocations*.jsonl')
    paths={p for pattern in patterns for p in (root/'output').glob(pattern) if p.is_file()}
    return {p.relative_to(root).as_posix():dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in sorted(paths)}
def safe(root,name):
    path=(root/name).resolve();require(path.is_relative_to(root.resolve()),'Unsafe bound evidence path');return path

@dataclass(frozen=True)
class Ticket:
    authority:object
    study_digest:str
    assignment_id:str
    external_origin:int
    native_origin:int
    owner:str
    action_seed:int

class Authority:
    """Source-authenticated immutable evidence; no training/evaluation permit alone."""
    def __init__(self,root,evidence,history,hard):
        self.root=Path(root);self.evidence=evidence
        self.history=frozenset(history);self.hard=frozenset(hard)
        self.scopes=MappingProxyType({r['external_origin']:MappingProxyType(dict(r)) for r in evidence['development']})
        self.signatures=MappingProxyType({r['external_origin']:frozenset(tuple(s) for s in r['constructors']) for r in evidence['development']})
        self.key=object()
        self._studies={};self._owner_maps={};self._issued={};self._used=set();self._active=None;self._failed=False;self._context=None;self._predicate=None

    @classmethod
    def from_file(cls,root,path,expected_sha256,*,active_plan=None):
        root=Path(root).resolve();require(sha(path)==expected_sha256,'Explicit exact reuse evidence SHA required')
        e=load(path);require(e['version']==VERSION and e['g1_manifest_sha256']==G1_SHA,'Wrong reuse contract/G1 identity')
        e['_external_evidence_sha256']=expected_sha256
        require(e['authorization']=='Phase8D-2: exact original G1 development reuse only; no training/final access','Wrong reuse authorization')
        require(len(e['development'])==len({r['external_origin'] for r in e['development']})==128,'Exact128 development origins')
        original_path=root/'output/phase7g1_scratch_protocol_v1/manifest.json'
        require(sha(original_path)==G1_SHA,'Original G1 manifest drift')
        original=load(original_path)
        require(set(e['frozen'])==set(FROZEN_KEYS) and e['frozen']=={k:original[k] for k in FROZEN_KEYS},'Frozen model/PPO/reward/controller contract mismatch')
        for scope,old in zip(e['development'],original['development_evaluation']['origins']):
            require(scope['external_origin']==old['external_origin'] and scope['native_origin']==old['native_origin'] and
                scope['projected_values']==old['projected_streams'] and scope['owner']==f'development-eval-origin:{old["external_origin"]}',
                'Exact original panel identity/order required')
        history=set()
        for name in e['history_inputs']:history.update(map(int,load(safe(root,name))))
        hard=set(load(safe(root,e['hard_input'])))
        require(len(history)==e['history_count'] and digest(sorted(history))==e['history_digest'],'Full historical reservation mismatch')
        authority=cls(root,e,history,hard)
        if active_plan is None:authority.assert_live()
        else:
            require(set(active_plan)=={'path','sha256','owners_path','owners_sha256'},'Exact future plan identity fields required')
            authority.authorize_plan(active_plan['path'],active_plan['sha256'],active_plan['owners_path'],active_plan['owners_sha256'],authority.forbidden)
        return authority

    def forbidden(self,value):
        # Compile only the two exact source-pinned PURE predicates. Importing
        # their old module would eagerly import gameplay modules during metadata
        # verification. No RNG or environment code is compiled or executed here.
        if self._predicate is None:
            path=self.root/'sts2_env/gym_env/compact_ppo_protocol.py'
            require(sha(path)==self.evidence['bindings'][path.relative_to(self.root).as_posix()],'Protected predicate source drift')
            tree=ast.parse(path.read_text(encoding='utf-8'));functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('protected','opened')]
            require(len(functions)==2 and not any(n.decorator_list for n in functions),'Unexpected protected predicate definitions')
            opened=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='OPENED' for t in n.targets)))
            namespace={'OPENED':opened,'any':any,'__builtins__':{}}
            exec(compile(ast.Module(body=functions,type_ignores=[]),str(path),'exec',
                flags=__future__.annotations.compiler_flag,dont_inherit=True),namespace)
            self._predicate=lambda v:namespace['protected'](v) or namespace['opened'](v)
        return self._predicate(value)

    @property
    def authorized_context(self):
        require(self._context is not None,'No future study authorized')
        return self._context

    def assert_live(self,approved_active_files=None):
        """Full checks at batch boundaries; no historical registry is edited."""
        require(not self._failed,'Reuse session stopped after first error')
        require(self.evidence['runtime']==runtime(),'Reuse runtime/dependency drift')
        for name,h in self.evidence['bindings'].items():require(sha(safe(self.root,name))==h,'Reuse source/history/evidence drift: '+name)
        current=inventory(self.root)
        # A future sealed study can bind its exact own metadata identities.
        # No arbitrary foreign file or history value can be self-excluded.
        for name,h in (approved_active_files or {}).items():
            require(name.startswith('output/phase8d_') and Path(name).name in ('manifest.json','owner_reservations.json','prospective_allocations.jsonl'),'Unapproved active metadata role')
            require(name in current and sha(safe(self.root,name))==h,'Active study metadata drift');current.pop(name)
        require(current==self.evidence['inventory'],'Current ownership inventory differs')

    def authorize_plan(self,path,expected_sha256,owners_path,owners_sha256,forbidden):
        """Future externally approved allocated files only; never creates them."""
        require(not self._studies,'One study per authority;repeated authorization forbidden')
        require(sha(path)==expected_sha256 and sha(owners_path)==owners_sha256,'Exact future plan/owner artifact identity required')
        plan=load(path);owners=load(owners_path)
        destination=Path(plan['canonical_output']).resolve()
        require(destination.parent==self.root/'output' and destination.name.startswith('phase8d_'),'Foreign/historical study output forbidden')
        active={Path(path).resolve().relative_to(self.root.resolve()).as_posix():expected_sha256,
                Path(owners_path).resolve().relative_to(self.root.resolve()).as_posix():owners_sha256}
        for n,h in plan.get('active_metadata_bindings',{}).items():
            require(safe(self.root,n).parent==Path(path).resolve().parent and sha(safe(self.root,n))==h,'Foreign/changed active allocation metadata')
            active[n]=h
        self.assert_live(active)
        require(plan['reuse_evidence_sha256']==self.evidence['_external_evidence_sha256'],'Plan must bind exact reuse authority')
        require(plan['source_bindings'] and all(sha(safe(self.root,n))==h for n,h in plan['source_bindings'].items()),'Phase8 source drift')
        require(all(plan['source_bindings'].get(n)==h for n,h in self.evidence['phase8_sources'].items()),'Missing pinned Phase8 contract source')
        study=validate_study(plan,self.evidence,self.history,self.hard,owners,forbidden)
        for initial in plan['initializations']:
            require(sha(safe(self.root,initial['artifact']))==initial['artifact_sha256'],'Initial tensor artifact file drift')
        for scope in self.scopes.values():
            values=set(scope['projected_values'])|{s[2] for s in scope['constructors']}
            require(all(owners.get(str(v))==scope['owner'] for v in values),'Historical projected/observed constructor ownership must remain unchanged')
        require(study.plan_digest not in self._studies,'Repeated study authorization')
        self._studies[study.plan_digest]=study;self._owner_maps[study.plan_digest]=owners
        self._context=(study,owners,active)
        return self._context

    def ticket(self,study,row,owners,forbidden):
        require(not self._failed,'Reuse session stopped after first error')
        require(isinstance(study,ValidatedStudy) and self._studies.get(study.plan_digest) is study and
            self._owner_maps.get(study.plan_digest) is owners and any(dict(r)==dict(row) for r in study.evaluation),'Exact authorized evaluation case required')
        scope=self.scopes.get(row['external_origin']);require(scope is not None,'Not an authorized G1 development origin')
        seed=row['action_seed']
        require(seed not in self.history and seed not in self.hard and not forbidden(seed) and
            owners.get(str(seed))==evaluation_owner(row['learner'],row['checkpoint'],row['external_origin']),'Fresh independent evaluation action owner required')
        key=(study.plan_digest,row['assignment_id']);require(key not in self._issued,'No repeated case ticket/retry')
        ticket=Ticket(self.key,study.plan_digest,row['assignment_id'],row['external_origin'],scope['native_origin'],scope['owner'],seed)
        self._issued[key]=ticket;return ticket

    def admit(self,ticket,supplied_seed,name,counter,effective,owners,forbidden):
        require(not self._failed,'Reuse session stopped after first error')
        require(isinstance(ticket,Ticket) and ticket.authority is self.key,'Forged/foreign reuse capability')
        require(self._active is ticket and self._issued.get((ticket.study_digest,ticket.assignment_id)) is ticket,'Inactive or forged ticket')
        scope=self.scopes.get(ticket.external_origin)
        require(scope and ticket.native_origin==scope['native_origin'] and ticket.owner==scope['owner'],'Scope identity mismatch')
        require(isinstance(supplied_seed,Integral) and not isinstance(supplied_seed,bool) and
            (name is None or type(name) is str) and isinstance(counter,Integral) and not isinstance(counter,bool) and counter==0,'Unapproved constructor parameters/counter')
        require(effective not in self.hard and not forbidden(effective),'Hard/protected/opened constructor rejected')
        require((int(supplied_seed),name,int(effective)) in self.signatures[ticket.external_origin],'Unknown constructor signature for this origin')
        require(effective in self.history,'Historical constructor provenance missing')
        require(owners.get(str(effective))==scope['owner'],'Missing/foreign prior owner;never rewrite it')
        return scope['owner']

    def guard(self,ticket,owners,journal,rng_class,named_seed,forbidden):
        return exact_constructor_guard(self,ticket,owners,journal,rng_class,named_seed,forbidden)

    def training_guard(self,study,origin,owners,journal):
        require(self._studies.get(study.plan_digest) is study and self._owner_maps.get(study.plan_digest) is owners,'Exact authorized training study required')
        require(origin in self.evidence['hypothetical_training_pool'] and origin not in self.scopes and origin not in self.history,'Training cannot reuse historical development')
        from sts2_env.gym_env.card_coverage_protocol import constructor_guard
        return constructor_guard(self.history,self.hard,owners,training_owner(origin),journal)

@contextmanager
def exact_constructor_guard(authority,ticket,owners,journal,rng_class,named_seed,forbidden):
    require(not authority._failed and authority._active is None and
        authority._issued.get((ticket.study_digest,ticket.assignment_id)) is ticket,'Inactive/forged/nested reuse ticket')
    key=(ticket.study_digest,ticket.assignment_id);require(key not in authority._used,'Constructor case already attempted')
    original=rng_class.__init__
    require(constructor_identity(original)==authority.evidence['native_constructor_identity'],'Existing constructor guard/wrapper or source drift; nesting forbidden')
    authority._used.add(key);authority._active=ticket
    thread=threading.get_ident()
    def guarded(instance,seed=0,name=None,counter=0):
        effective=None
        try:
            require(threading.get_ident()==thread,'Cross-thread reuse constructor forbidden')
            effective=named_seed(seed,name)
            owner=authority.admit(ticket,seed,name,counter,effective,owners,forbidden)
        except BaseException as error:
            authority._failed=True
            journal.append('rng_constructor_rejected',effective_seed=effective,supplied_seed=int(seed) if isinstance(seed,Integral) else repr(seed),name=name,counter=counter,
                owner=ticket.owner,reason='phase8-exact-development-admission',error=str(error));raise
        journal.append('rng_constructor',effective_seed=int(effective),supplied_seed=int(seed),name=name,owner=owner,
            historical_anchor_exception=False,development_reuse_contract=VERSION,study_plan_sha256=ticket.study_digest)
        # Admission succeeded without changing history or owner maps. This is
        # the original native initializer,not a disabled/no-op initializer.
        original(instance,seed,name,counter)
    rng_class.__init__=guarded
    try:yield
    except BaseException:
        authority._failed=True;raise
    finally:rng_class.__init__=original;authority._active=None

class DiscoveryClassifier:
    """Classify files BEFORE seed parsing; never subtract an existing reservation."""
    def __init__(self,root,evidence):self.root=Path(root);self.evidence=evidence
    def classify(self,path,authoritative_paths=()):
        path=Path(path).resolve();relative=path.relative_to(self.root.resolve()).as_posix()
        bindings=self.evidence['discovery_bindings']
        if relative not in bindings:return None
        require(relative not in authoritative_paths,'Authoritative reservation cannot be reclassified')
        require(relative.startswith('output/phase8c1_capacity_discovery_v1/') and
            self.evidence['discovery_b_receipt_sha256']==DISCOVERY_B,'Wrong discovery provenance')
        require(sha(path)==bindings[relative],'Discovery hypothesis source/hash drift')
        return DISCOVERY_VERSION
    def ingest(self,path,history,leaf_parser,authoritative_paths=()):
        role=self.classify(path,authoritative_paths)
        if role is None:leaf_parser(path,history)
        return role  # history is never reduced,including on recognized inputs.
