"""Synthetic contracts only. No environment,policy,RNG draw or PPO update."""
from contextlib import contextmanager
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.origin_diversity import contracts as d
from experiments.origin_diversity import development_reuse as r
from experiments.origin_diversity import evaluation as e

class FakeRng:
    calls=[]
    def __init__(self,seed=0,name=None,counter=0):
        self.args=(seed,name,counter);FakeRng.calls.append(self.args)

class Journal:
    def __init__(self):self.rows=[];self.endpoint=None
    def append(self,kind,**row):self.rows.append(dict(kind=kind,**row))
    def accounting(self):return dict(selected_card_actions=0,completed_card_macro_transitions=0)

def fixture(root):
    # These are symbolic scalar placeholders,not research RNG allocations.
    pool=list(range(10000,10128));development=list(range(20000,20128))
    scopes=[dict(external_origin=o,native_origin=o+10000,owner=f'development-eval-origin:{o}',
        projected_values=[o,o+10000],constructors=[[o+10000,None,o+10000]]) for o in development]
    history=set(development)|{o+10000 for o in development}|{77};hard={88}
    evidence=dict(development=scopes,native_constructor_identity=r.constructor_identity(FakeRng.__init__),
        hypothetical_training_pool=pool,hypothetical_training_projections={str(o):[o,o+100000] for o in pool},
        frozen={'reward':'sparse','model':'unchanged','ppo':{'gamma':1,'gae_lambda':1}},
        phase8_sources={},_external_evidence_sha256='fixture',bindings={},inventory={},runtime=r.runtime())
    authority=r.Authority(root,evidence,history,hard)
    owners={str(v):scope['owner'] for scope in scopes for v in scope['projected_values']}
    owners.update({str(v):d.training_owner(o) for o in pool for v in [o,o+100000]})
    plan=dict(version=d.VERSION,role='development-training-only',checkpoints=list(d.CHECKPOINTS),episodes_per_learner=2048,
        updates=32,runs_per_rollout=64,frozen=copy.deepcopy(evidence['frozen']),training_pool=pool,
        training_projections=copy.deepcopy(evidence['hypothetical_training_projections']),initializations=[],learners=[],
        evaluation_label='exploratory-opened-development-not-independent-final',evaluation=[],
        canonical_output=str(Path(root)/'output/phase8d_fixture_run'))
    value=1
    for pair in (1,2,3):
        plan['initializations'].append(dict(pair=pair,seed=value,artifact=f'initial_{pair}',artifact_sha256=f'archive{pair}',tensor_sha256=f'tensor{pair}'))
        owners[str(value)]=d.init_owner(pair);value+=1
    for name in d.LEARNERS:
        pair=int(name[-1]);initial=plan['initializations'][pair-1]
        row=dict(name=name,initial_artifact=initial['artifact'],initial_tensor_sha256=initial['tensor_sha256'],
            action_seed=value,minibatch_seed=value+1,training_origins=[pool[i] for i in d.exposure_indices(name[:-3])])
        owners[str(value)]=d.action_owner(name);owners[str(value+1)]=d.minibatch_owner(name);value+=2;plan['learners'].append(row)
    plan['evaluation_master']=value;owners[str(value)]='phase8-evaluation-master';value+=1
    for slot in d.evaluation_slots(tuple(development)):
        row=dict(slot,behavior='learned',action_seed=value);plan['evaluation'].append(row)
        owners[str(value)]=d.evaluation_owner(row['learner'],row['checkpoint'],row['external_origin']);value+=1
    # Avoid the symbolic blocked values without inventing a real seed schedule.
    # Fixture history77/hard88 would intersect sequential scalar placeholders;
    # use different symbolic historical sentinels instead.
    history.discard(77);hard.clear();hard.add(999998);history.add(999997)
    authority.history=frozenset(history);authority.hard=frozenset(hard)
    study=d.validate_study(plan,evidence,history,hard,owners,lambda v:v==999999)
    authority._studies[study.plan_digest]=study;authority._owner_maps[study.plan_digest]=owners
    return authority,plan,study,owners

class ContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.a,self.plan,self.study,self.owners=fixture(self.tmp.name)
    def test_exposure_order_and_counts(self):
        c=d.exposure_indices('Sparse64');t=d.exposure_indices('Sparse128')
        self.assertEqual(c[:4],(0,64,2,66));self.assertEqual(t[:4],(0,1,2,3))
        self.assertEqual(len(self.study.evaluation),3840)
    def test_initial_tensor_byte_identity(self):
        import torch
        left={'w':torch.tensor([[1.,2.]],dtype=torch.float32)};right={k:v.clone() for k,v in left.items()}
        d.verify_initial_tensors(left,right,d.tensor_identity(left))
        right['w'][0,0]=3
        with self.assertRaises(ValueError):d.verify_initial_tensors(left,right,d.tensor_identity(left))
    def test_independent_rng_and_init_binding(self):
        for field in ('action_seed','minibatch_seed','initial_tensor_sha256'):
            plan=copy.deepcopy(self.plan);plan['learners'][1][field]=plan['learners'][0][field] if field!='initial_tensor_sha256' else 'wrong'
            with self.subTest(field=field),self.assertRaises(ValueError):
                d.validate_study(plan,self.a.evidence,self.a.history,self.a.hard,self.owners,lambda v:False)
    def test_training_development_separation(self):
        with self.assertRaises(ValueError):self.a.training_guard(self.study,next(iter(self.a.scopes)),self.owners,Journal())
        plan=copy.deepcopy(self.plan);plan['learners'][0]['training_origins'][0]=next(iter(self.a.scopes))
        with self.assertRaises(ValueError):d.validate_study(plan,self.a.evidence,self.a.history,self.a.hard,self.owners,lambda v:False)
    def test_frozen_reward_model_optimizer(self):
        for key in ('reward','model','ppo'):
            plan=copy.deepcopy(self.plan);plan['frozen'][key]='changed'
            with self.subTest(key=key),self.assertRaises(ValueError):
                d.validate_study(plan,self.a.evidence,self.a.history,self.a.hard,self.owners,lambda v:False)
    def test_all_checkpoint_accounting(self):
        summaries=[dict(learner=n,checkpoint=u,assigned=128,attempted=128,completed=128,failed=0,not_run=0,status='complete') for n in d.LEARNERS for u in d.CHECKPOINTS]
        self.assertTrue(e.progress_accounting(self.study,summaries)['complete'])
        self.assertEqual(e.progress_accounting(self.study,summaries[:2])['not_run'],3584)
        summaries[0]['checkpoint']=32
        with self.assertRaises(ValueError):e.progress_accounting(self.study,summaries)
    def test_unknown_protected_or_historical_action(self):
        for seed in (next(iter(self.a.history)),999998,999999):
            row=dict(self.study.evaluation[0]);row['action_seed']=seed
            with self.assertRaises(ValueError):self.a.ticket(self.study,row,self.owners,lambda v:v==999999)

    def test_forged_study_and_missing_checkpoint_rejected(self):
        forged=d.ValidatedStudy(self.study.plan_digest,self.study.learners,self.study.evaluation,self.study.canonical_output)
        with self.assertRaises(ValueError):self.a.ticket(forged,forged.evaluation[0],self.owners,lambda v:False)
        plan=copy.deepcopy(self.plan);plan['evaluation'].pop()
        with self.assertRaises(ValueError):d.validate_study(plan,self.a.evidence,self.a.history,self.a.hard,self.owners,lambda v:False)

    def test_future_plan_identity_and_repeated_authorization(self):
        self.a._studies.clear();self.a._owner_maps.clear()
        root=Path(self.tmp.name);source=root/'bound.py';source.write_text('source fixture')
        rel=source.relative_to(root).as_posix();self.a.evidence['phase8_sources']={rel:r.sha(source)}
        self.a.evidence['bindings']={rel:r.sha(source)}
        self.a.evidence['inventory']=r.inventory(root)
        directory=root/'output/phase8d_fixture';directory.mkdir(parents=True)
        self.plan['source_bindings']={rel:r.sha(source)};self.plan['reuse_evidence_sha256']='fixture'
        for initial in self.plan['initializations']:
            artifact=root/initial['artifact'];artifact.write_bytes(b'synthetic initial tensor archive')
            initial['artifact_sha256']=r.sha(artifact)
        path=directory/'manifest.json';owners_path=directory/'owner_reservations.json'
        path.write_text(json.dumps(self.plan));owners_path.write_text(json.dumps(self.owners))
        with self.assertRaises(ValueError):self.a.authorize_plan(path,'wrong',owners_path,r.sha(owners_path),lambda v:False)
        study,owners,active=self.a.authorize_plan(path,r.sha(path),owners_path,r.sha(owners_path),lambda v:False)
        self.assertEqual(len(study.evaluation),3840);self.a.ticket(study,study.evaluation[0],owners,lambda v:False)
        with self.assertRaises(ValueError):self.a.authorize_plan(path,r.sha(path),owners_path,r.sha(owners_path),lambda v:False)

    def test_active_allocated_plan_loads_without_inventory_bypass(self):
        root=Path(self.tmp.name);source=root/'bound.py';source.write_text('source fixture')
        predicate=root/'sts2_env/gym_env/compact_ppo_protocol.py';predicate.parent.mkdir(parents=True)
        predicate.write_text('OPENED = ((999990,999991),)\ndef protected(v: int) -> bool: return v == 999999\ndef opened(v: int) -> bool: return any(a<=v<=b for a,b in OPENED)\n')
        original=root/'output/phase7g1_scratch_protocol_v1/manifest.json';original.parent.mkdir(parents=True)
        original.write_text(json.dumps(dict(self.a.evidence['frozen'],development_evaluation=dict(origins=[dict(external_origin=s['external_origin'],native_origin=s['native_origin'],projected_streams=s['projected_values']) for s in self.a.scopes.values()]))))
        hist=root/'fixture_history.json';hist.write_text(json.dumps(sorted(self.a.history)))
        hard=root/'fixture_hard.json';hard.write_text(json.dumps(sorted(self.a.hard)))
        evidence=copy.deepcopy(self.a.evidence);evidence.update(version=r.VERSION,g1_manifest_sha256=r.sha(original),
            authorization='Phase8D-2: exact original G1 development reuse only; no training/final access',
            history_inputs=['fixture_history.json'],history_count=len(self.a.history),history_digest=d.digest(sorted(self.a.history)),hard_input='fixture_hard.json',inventory=r.inventory(root))
        evidence['bindings']={p.relative_to(root).as_posix():r.sha(p) for p in (source,predicate,original,hist,hard)}
        evidence['phase8_sources']={'bound.py':r.sha(source)}
        ep=root/'evidence.json';ep.write_text(json.dumps(evidence));eh=r.sha(ep)
        self.plan['source_bindings']={'bound.py':r.sha(source)};self.plan['reuse_evidence_sha256']=eh
        for initial in self.plan['initializations']:
            artifact=root/initial['artifact'];artifact.write_bytes(b'synthetic initial tensor archive');initial['artifact_sha256']=r.sha(artifact)
        folder=root/'output/phase8d_fixture';folder.mkdir(parents=True)
        path=folder/'manifest.json';path.write_text(json.dumps(self.plan));op=folder/'owner_reservations.json';op.write_text(json.dumps(self.owners))
        active=dict(path=path,sha256=r.sha(path),owners_path=op,owners_sha256=r.sha(op))
        with patch.object(r,'G1_SHA',r.sha(original)),patch.object(r,'FROZEN_KEYS',tuple(evidence['frozen'])):
            with self.assertRaises(ValueError):r.Authority.from_file(root,ep,eh)
            authority=r.Authority.from_file(root,ep,eh,active_plan=active)
            study,owners,bindings=authority.authorized_context
            self.assertEqual(len(study.evaluation),3840)
            self.assertEqual(len(bindings),2)
            self.assertEqual(len(authority._issued),0)

    def test_real_frozen_predicate_source_compiles_without_gameplay_import(self):
        self.a.root=ROOT
        path=ROOT/'sts2_env/gym_env/compact_ppo_protocol.py'
        self.a.evidence['bindings']={path.relative_to(ROOT).as_posix():r.sha(path)}
        # Pure scalar metadata predicate; not a protected-origin projection/reset.
        self.assertFalse(self.a.forbidden(123456789))

class ReuseTests(ContractTests):
    def ticket(self):return self.a.ticket(self.study,self.study.evaluation[0],self.owners,lambda v:v==999999)
    def test_exact_owned_constructor_and_preservation(self):
        ticket=self.ticket();before=dict(self.owners);history=self.a.history;j=Journal();FakeRng.calls=[]
        with self.a.guard(ticket,self.owners,j,FakeRng,lambda seed,name:seed,lambda v:False):
            instance=FakeRng(ticket.native_origin);self.assertEqual(instance.args,(ticket.native_origin,None,0))
        self.assertEqual(self.owners,before);self.assertIs(self.a.history,history)
        self.assertIn(ticket.native_origin,history);self.assertFalse(j.rows[0]['historical_anchor_exception'])
        self.assertEqual(len(FakeRng.calls),1)
    def test_unknown_constructor_even_fresh_rejected(self):
        ticket=self.ticket();FakeRng.calls=[]
        with self.assertRaises(ValueError):
            with self.a.guard(ticket,self.owners,Journal(),FakeRng,lambda seed,name:seed,lambda v:False):FakeRng(123456)
        self.assertFalse(FakeRng.calls);self.assertTrue(self.a._failed)
    def test_foreign_owner_and_hard_protected_counter(self):
        for kind in ('foreign','hard','protected','counter','name'):
            a,plan,study,owners=fixture(self.tmp.name);ticket=a.ticket(study,study.evaluation[0],owners,lambda v:False)
            if kind=='foreign':owners[str(ticket.native_origin)]='foreign'
            if kind=='hard':a.hard=frozenset({ticket.native_origin})
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                with a.guard(ticket,owners,Journal(),FakeRng,lambda seed,name:seed,lambda v:kind=='protected'):
                    FakeRng(ticket.native_origin,'changed' if kind=='name' else None,1 if kind=='counter' else 0)
    def test_forged_or_repeated_ticket(self):
        ticket=self.ticket()
        forged=r.Ticket(object(),ticket.study_digest,ticket.assignment_id,ticket.external_origin,ticket.native_origin,ticket.owner,ticket.action_seed)
        with self.assertRaises(ValueError):
            with self.a.guard(forged,self.owners,Journal(),FakeRng,lambda seed,name:seed,lambda v:False):pass
        with self.a.guard(ticket,self.owners,Journal(),FakeRng,lambda seed,name:seed,lambda v:False):pass
        with self.assertRaises(ValueError):
            with self.a.guard(ticket,self.owners,Journal(),FakeRng,lambda seed,name:seed,lambda v:False):pass
    def test_existing_guard_is_not_bypassed(self):
        ticket=self.ticket()
        with patch.object(FakeRng,'__init__',lambda self,*a,**k:None):
            with self.assertRaises(ValueError):
                with self.a.guard(ticket,self.owners,Journal(),FakeRng,lambda seed,name:seed,lambda v:False):pass
    def test_source_and_history_drift(self):
        root=Path(self.tmp.name);path=root/'bound';path.write_text('original')
        self.a.evidence['bindings']={'bound':r.sha(path)};self.a.evidence['inventory']=r.inventory(root)
        self.a.assert_live();path.write_text('changed')
        with self.assertRaises(ValueError):self.a.assert_live()

class DiscoveryTests(unittest.TestCase):
    def test_exact_hash_classification_no_subtraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'output/phase8c1_capacity_discovery_v1/stage_a/attempt_000000/commit_000000.json';path.parent.mkdir(parents=True)
            path.write_text('{"witnesses":[]}');rel=path.relative_to(root).as_posix()
            classifier=r.DiscoveryClassifier(root,dict(discovery_bindings={rel:r.sha(path)},discovery_b_receipt_sha256=r.DISCOVERY_B))
            history={1,2};parser=lambda path,values:values.add(3)
            self.assertEqual(classifier.ingest(path,history,parser),r.DISCOVERY_VERSION);self.assertEqual(history,{1,2})
            with self.assertRaises(ValueError):classifier.classify(path,{rel})
            path.write_text('tampered')
            with self.assertRaises(ValueError):classifier.ingest(path,history,parser)
    def test_unknown_input_not_exempted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'ordinary.json';path.write_text('{}');values={1}
            r.DiscoveryClassifier(Path(tmp),dict(discovery_bindings={})).ingest(path,values,lambda p,s:s.add(2))
            self.assertEqual(values,{1,2})

class EvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.a,self.plan,self.study,self.owners=fixture(self.tmp.name);self.a.assert_live=lambda active=None:None
        self.learner=d.LEARNERS[0];self.output=Path(self.study.canonical_output)/'development_evaluation'/f'{self.learner}_u000'
        p=Path(self.study.canonical_output)/self.learner/'checkpoint_000.pt';p.parent.mkdir(parents=True);p.write_bytes(b'fixture checkpoint')
        self.cp=dict(learner=self.learner,update=0,path=str(p),sha256=r.sha(p),tensor_sha256='fixture-digest')
        self.calls=0
    @contextmanager
    def factory(self,ticket,path):
        journal=Journal();journal.endpoint=dict(terminal_reward=-1);yield types.SimpleNamespace(journal=journal)
    def collect(self,model,assignment,env):
        self.calls+=1
        return dict(assignment_id=assignment['assignment_id'],external_origin=assignment['external_origin'],
            outcome='death',terminal_reward=-1,card_decisions=0,training_eligible=False)
    def run_panel(self,collector=None):
        return e.evaluate_checkpoint(self.study,self.learner,0,None,None,self.a,self.owners,lambda v:False,self.output,{},self.cp,lambda:(b'action',b'minibatch'),
            case_factory=self.factory,collector=collector or self.collect,provenance_check=lambda:None,model_digest=lambda:'fixture-digest')
    def test_zero_card_complete_panel_no_fabricated_actions(self):
        result=self.run_panel();self.assertEqual(result['completed'],128);self.assertTrue(all(r['card_decisions']==0 for r in result['results']))
        with self.assertRaises(ValueError):self.run_panel()
    def test_first_error_null_and_no_retry(self):
        def error(*args):self.calls+=1;raise RuntimeError('synthetic native/storage error')
        with self.assertRaises(ValueError):self.run_panel(error)
        summary=r.load(self.output/'summary.json');self.assertEqual((summary['completed'],summary['failed'],summary['not_run']),(0,1,127))
        case=r.load(next(self.output.glob('*/receipt.json')));self.assertIsNone(case['terminal_reward']);self.assertEqual(self.calls,1)
    def test_incomplete_episode_rejected(self):
        def incomplete(*args):return dict(outcome='unsupported',training_eligible=False)
        with self.assertRaises(ValueError):self.run_panel(incomplete)
        self.assertEqual(r.load(self.output/'summary.json')['status'],'STOP_FOR_REVIEW')
    def test_checkpoint_and_wrong_output_rejected(self):
        self.cp['tensor_sha256']='changed'
        with self.assertRaises(ValueError):self.run_panel()
        self.assertEqual(r.load(self.output/'summary.json')['not_run'],128)

    def test_storage_failure_preserves_stop_summary(self):
        original=e.write
        def fail_case(path,value):
            if Path(path).name=='receipt.json':raise OSError('synthetic receipt storage failure')
            return original(path,value)
        with patch.object(e,'write',side_effect=fail_case),self.assertRaises(ValueError):self.run_panel()
        self.assertEqual(r.load(self.output/'summary.json')['status'],'STOP_FOR_REVIEW')
        self.assertEqual(self.calls,1)

if __name__=='__main__':unittest.main()
