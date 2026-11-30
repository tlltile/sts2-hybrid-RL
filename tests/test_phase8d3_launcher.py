"""Synthetic launcher checks: no gameplay, model inference or PPO updates."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.origin_diversity import training as l
from experiments.origin_diversity import contracts as d

class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.protocol=self.root/'protocol';self.protocol.mkdir()
        self.output=self.root/'run'
        self.enterContext(patch.object(l,'PROTOCOL',self.protocol))
        self.enterContext(patch.object(l,'OUTPUT',self.output))

    def test_scalar_rule_deterministic_and_complete(self):
        h={60000001,60000002};excluded={60000003};forbidden=lambda v:v==60000004
        a=l.scalar_proposal(h,excluded,forbidden);b=l.scalar_proposal(h,excluded,forbidden)
        self.assertEqual(a,b);flat=a[0]+[a[1]]+a[2]
        self.assertEqual(len(flat),3856);self.assertEqual(len(set(flat)),3856)
        self.assertFalse(set(flat)&(h|excluded|{60000004}))

    def test_scalar_namespace_exhaustion_stops(self):
        with self.assertRaisesRegex(ValueError,'namespace insufficient'):
            l.scalar_proposal(set(range(60000000,60100000)),set(),lambda v:False)

    def fixture_owners(self):
        e=dict(development=[dict(projected_values=[1],constructors=[[1,None,2]],owner='old-development')])
        p=dict(training_projections={'3':[3,4]},initializations=[dict(seed=5,pair=1)],
            learners=[dict(name='Sparse64_r1',action_seed=6,minibatch_seed=7)],evaluation_master=8,
            evaluation=[dict(action_seed=9,learner='Sparse64_r1',checkpoint=0,external_origin=1)])
        return e,p

    def test_original_observed_and_projected_development_owner_preserved(self):
        e,p=self.fixture_owners();owners=l.exact_owner_map(e,p)
        self.assertEqual(owners['1'],owners['2']);self.assertEqual(owners['1'],'old-development')
        self.assertEqual(owners['3'],d.training_owner(3));self.assertEqual(len(owners),9)

    def test_cross_owner_collision_rejected(self):
        e,p=self.fixture_owners();p['learners'][0]['action_seed']=2
        with self.assertRaisesRegex(ValueError,'cross-owner'):l.exact_owner_map(e,p)

    def test_runtime_registry_extends_only_declared_training_owner(self):
        owners={'1':'prior'};l.merge_runtime(owners,{'1':'prior','2':d.training_owner(3)},[3])
        self.assertEqual(owners['2'],d.training_owner(3))
        for wrong in ({'1':'changed'},{'1':'prior','2':'unknown'},{}):
            with self.subTest(wrong=wrong),self.assertRaises(ValueError):l.merge_runtime({'1':'prior'},wrong,[3])

    def test_assignments_exact_order_and_native_binding(self):
        pool=list(range(10000,10128))
        for name in d.LEARNERS:
            p=dict(learners=[dict(name=name,training_origins=[pool[i] for i in d.exposure_indices(name[:-3])])],
                native_origins={str(o):o+100000 for o in pool})
            rows=l.training_assignments(p,name)
            self.assertEqual(len(rows),2048);self.assertEqual(len({r['assignment_id'] for r in rows}),2048)
            self.assertEqual([r['external_origin'] for r in rows],p['learners'][0]['training_origins'])
            self.assertTrue(all(r['rng_owner']==d.training_owner(r['external_origin']) for r in rows))
            self.assertTrue(all(r['native_origin']==r['external_origin']+100000 for r in rows))

    def test_update_orchestration_32_complete_rollouts_only(self):
        batches=[];updates=[];checkpoints=[]
        def collect(rows,factory):
            batches.append(rows);return SimpleNamespace(episodes=[dict(outcome='death') for _ in rows])
        fake=SimpleNamespace(collect=collect)
        l.run_updates(fake,list(range(2048)),None,lambda r:updates.append(r),checkpoints.append)
        self.assertEqual(len(updates),32);self.assertTrue(all(len(b)==64 for b in batches))
        self.assertEqual(sum(batches,[]),list(range(2048)));self.assertEqual(checkpoints,[8,16,24,32])

    def test_no_update_on_partial_or_invalid_endpoint(self):
        for episodes in ([dict(outcome='death')]*63,[dict(outcome='run_failure')]*64):
            updates=[]
            fake=SimpleNamespace(collect=lambda *args:SimpleNamespace(episodes=episodes))
            with self.assertRaises(ValueError):l.run_updates(fake,list(range(2048)),None,updates.append,lambda u:None)
            self.assertEqual(updates,[])

    def test_collection_exception_does_not_update(self):
        def collect(*args):raise RuntimeError('synthetic native failure')
        update=[]
        with self.assertRaises(RuntimeError):l.run_updates(SimpleNamespace(collect=collect),list(range(2048)),None,update.append,lambda u:None)
        self.assertEqual(update,[])

    def test_exclusive_writes_preserve_evidence(self):
        path=self.root/'record.json';l.write(path,{'a':1});h=l.sha(path)
        with self.assertRaises(FileExistsError):l.write(path,{'a':2})
        self.assertEqual(h,l.sha(path))

    def test_snapshot_members_and_hashes(self):
        path=self.root/'snapshot.zip';data=b'synthetic source';sources={'phase8/source.py':l.sha_bytes(data)}
        with zipfile.ZipFile(path,'x') as z:z.writestr('phase8/source.py',data)
        l.verify_snapshot(path,sources)
        for wrong in ({'phase8/source.py':'wrong'},{'other.py':l.sha_bytes(data)},{'../source.py':l.sha_bytes(data)},{'phase8\\source.py':l.sha_bytes(data)}):
            with self.subTest(wrong=wrong),self.assertRaises(ValueError):l.verify_snapshot(path,wrong)

    def test_snapshot_duplicate_members_rejected(self):
        path=self.root/'snapshot.zip'
        with zipfile.ZipFile(path,'x') as z:
            z.writestr('a.py',b'a');z.writestr('a.py',b'a')
        with self.assertRaises(ValueError):l.verify_snapshot(path,{'a.py':l.sha_bytes(b'a')})

    def test_unopened_study_has_no_completed_learners(self):
        self.assertEqual(l.previous_status({}),[])

    def test_incomplete_or_unowned_output_fail_stop(self):
        self.output.mkdir()
        with self.assertRaises(ValueError):l.previous_status({})
        (self.output/d.LEARNERS[0]).mkdir()
        with self.assertRaisesRegex(ValueError,'Interrupted/incomplete'):l.previous_status({})

    def test_global_stop_and_interrupted_opening_rejected(self):
        l.write(self.protocol/'study_opened.json',{})
        with self.assertRaises(ValueError):l.previous_status({})
        l.write(self.protocol/'STOP_FOR_REVIEW.json',{})
        with self.assertRaisesRegex(ValueError,'permanently stopped'):l.previous_status({})

    def test_out_of_order_learner_rejected(self):
        (self.output/d.LEARNERS[1]).mkdir(parents=True)
        with self.assertRaisesRegex(ValueError,'Out-of-order'):l.previous_status({})

    def completed_fixture(self):
        l.write(self.protocol/'manifest.json',{});l.write(self.protocol/'study_opened.json',{})
        name=d.LEARNERS[0];directory=self.output/name;directory.mkdir(parents=True)
        l.write(directory/'learner_opened.json',{})
        l.write(directory/'receipt.json',dict(status='complete',manifest_sha256=l.sha(self.protocol/'manifest.json'),
            complete_runs_used_in_updates=2048,completed_updates=32,development_cases=640,frozen_combat_verified=True))
        files=list(directory.rglob('*'))
        for u in d.CHECKPOINTS:
            path=directory/f'checkpoint_{u:03}.pt';path.write_bytes(b'synthetic checkpoint')
            Path(str(path)+'.sha256').write_text(l.sha(path))
            panel=self.output/'development_evaluation'/f'{name}_u{u:03}';panel.mkdir(parents=True)
            l.write(panel/'summary.json',dict(status='complete',completed=128));files.extend(panel.rglob('*'))
        files.extend(directory.rglob('*'))
        l.write(directory/'output_hashes.json',{p.relative_to(self.output).as_posix():l.sha(p) for p in files if p.is_file()})
        return name,directory

    def test_prior_complete_learner_hashes_verified(self):
        name,directory=self.completed_fixture();self.assertEqual(l.previous_status({}),[name])
        (directory/'receipt.json').write_text('{}')
        with self.assertRaises((ValueError,KeyError)):l.previous_status({})

    def test_unindexed_artifact_prevents_next_learner(self):
        name,directory=self.completed_fixture();(directory/'unexpected').write_text('x')
        with self.assertRaisesRegex(ValueError,'Unindexed'):l.previous_status({})

    def test_missing_checkpoint_or_panel_rejected(self):
        name,directory=self.completed_fixture()
        (directory/'checkpoint_016.pt').write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError,'checkpoint'):l.previous_status({})

    def test_execution_rejects_out_of_order_before_opening(self):
        with patch.object(l.subprocess,'run',return_value=SimpleNamespace(stdout='{"next_learner":"Sparse64_r1"}')):
            with self.assertRaisesRegex(ValueError,'Exact next learner'):l.execute_learner('fixture','Sparse128_r1')
        self.assertFalse(self.output.exists());self.assertFalse((self.protocol/'study_opened.json').exists())

if __name__=='__main__':unittest.main()
