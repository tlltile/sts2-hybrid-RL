"""Synthetic launcher/metadata integration; no gameplay, inference or PPO step."""
from __future__ import annotations

from collections import Counter
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tests'))
from experiments.origin_diversity import recovery as l
from experiments.origin_diversity import contracts as d
from experiments.origin_diversity import recovery_state as r
from experiments.origin_diversity import development_wave as w
from experiments.origin_diversity.training import write
from experiments.origin_diversity.development_reuse import sha,load
from test_origin_diversity_recovery_contracts import fixture,target,denied


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);root=Path(self.tmp.name)
        self.parent,self.child=fixture(root)
        self.child['native_origins']={str(o):o+100000 for o in self.child['training_pool']}
        self.protocol=root/'protocol';self.protocol.mkdir();self.output=root/'output/phase8e_fixture'
        self.enterContext(patch.object(l,'PROTOCOL',self.protocol));self.enterContext(patch.object(l,'OUTPUT',self.output))

    def test_exact_suffix_and_remaining_five_full_schedules(self):
        rows=l.assignments(self.child,d.LEARNERS[0])
        self.assertEqual(len(rows),1024);self.assertEqual(rows[0]['assignment_id'],'Sparse64_r1_a1024')
        self.assertEqual(rows[-1]['assignment_id'],'Sparse64_r1_a2047')
        self.assertEqual(set(Counter(x['external_origin'] for x in rows).values()),{16})
        for name in d.LEARNERS[1:]:
            rows=l.assignments(self.child,name);self.assertEqual(len(rows),2048)
            self.assertEqual(rows[0]['assignment_id'],f'{name}_a0000')

    def test_30_checkpoint_mapping_exact_parent_refs(self):
        plan=dict(self.child,parent_output=self.parent.plan['canonical_output'])
        rows=l.checkpoint_roles(plan);self.assertEqual(len(rows),30)
        parents=[x for x in rows if Path(x['path']).is_relative_to(Path(plan['parent_output']))]
        self.assertEqual([(x['learner'],x['checkpoint']) for x in parents],[(d.LEARNERS[0],u) for u in (0,8,16)])

    def test_fixed_scalar_rule_and_no_parent_or_history_reuse(self):
        blocked={61000000,61000001};hard={61000002};registry={'61000003':'parent'};excluded={61000004}
        args=(blocked,hard,registry,excluded,lambda v:v==61000005)
        first=l.scalar_roles(*args);self.assertEqual(first,l.scalar_roles(*args))
        values={first[0],*first[1]};self.assertEqual(len(values),3841)
        self.assertFalse(values & set(range(61000000,61000006)))
        with self.assertRaises(ValueError):l.scalar_roles(set(range(61000000,61100000)),set(),{},set(),lambda v:False)

    def test_suffix_routes_no_replay_and_checkpoint_schedule(self):
        for start in (0,16):
            trainer=SimpleNamespace(update_count=start);calls=[];cps=[]
            def collect(rows,factory):calls.extend(rows);return SimpleNamespace(episodes=[dict(outcome='death') for _ in rows])
            trainer.collect=collect
            def update(rollout):trainer.update_count+=1
            l.run_suffix(trainer,list(range(start*64,2048)),None,update,cps.append)
            self.assertEqual(calls,list(range(start*64,2048)))
            self.assertEqual(cps,[u for u in (8,16,24,32) if u>start]);self.assertEqual(trainer.update_count,32)

    def test_incomplete_or_unsupported_rollout_never_updates(self):
        for episodes in ([dict(outcome='death')]*63,[dict(outcome='run_failure')]*64):
            t=SimpleNamespace(update_count=16,collect=lambda *args:SimpleNamespace(episodes=episodes));updates=[]
            with self.assertRaises(ValueError):l.run_suffix(t,list(range(1024)),None,updates.append,lambda u:None)
            self.assertEqual(updates,[])

    def test_foreign_next_stage_rejected_before_any_opening(self):
        with patch.object(l,'preflight_child',return_value={'next_stage':d.LEARNERS[0]}):
            with self.assertRaises(ValueError):l.execute_learner(d.LEARNERS[1],'manifest','seal')
        self.assertFalse(self.output.exists());self.assertFalse((self.protocol/'Sparse128_r1_opened.json').exists())

    def test_wave_rejected_before_training_complete(self):
        with patch.object(l,'preflight_child',return_value={'next_stage':d.LEARNERS[0]}):
            with self.assertRaises(ValueError):l.execute_wave('manifest','seal')
        self.assertFalse((self.protocol/'wave_opened.json').exists())

    def test_fail_stop_and_no_partial_retry(self):
        self.assertEqual(l.progress(self.child,'test'),[])
        write(self.protocol/f'{d.LEARNERS[0]}_opened.json',{'attempts':1})
        with self.assertRaises(ValueError):l.progress(self.child,'test')
        l.stop(RuntimeError('synthetic error'),'fixture')
        before=sha(self.protocol/'STOP_FOR_REVIEW.json');l.stop(RuntimeError('replacement'),'fixture')
        self.assertEqual(before,sha(self.protocol/'STOP_FOR_REVIEW.json'))
        with self.assertRaises(ValueError):l.progress(self.child,'test')

    def test_completed_zero_card_prefix_is_counted_without_fabricated_actions(self):
        name=d.LEARNERS[0];directory=self.output/name;directory.mkdir(parents=True)
        write(self.protocol/'child_opened.json',{});write(self.protocol/f'{name}_opened.json',{})
        rows=l.assignments(self.child,name);metrics=[]
        for start in range(0,len(rows),64):
            u=17+start//64;episodes=[]
            for assignment in rows[start:start+64]:
                case=directory/assignment['assignment_id'];case.mkdir()
                episode=dict(assignment_id=assignment['assignment_id'],outcome='death',episodic_return=-1,card_transitions=0)
                write(case/'receipt.json',dict(assignment=assignment,error=None,endpoint={'outcome':'death'},terminal_reward=-1,
                    accounting={'completed_card_macro_transitions':0}));episodes.append(episode)
            metric=dict(update=u,completed_episodes=64,card_transitions=0,optimizer_steps=0)
            write(directory/f'update_{u:03}.json',dict(metric,episodes=episodes));metrics.append(metric)
        write(directory/'receipt.json',dict(status='complete',manifest_sha256='test',episodes=2048,updates=32,
            child_complete_runs=1024,frozen_combat_verified=True,optimizer_steps=400,card_transitions=6114,update_metrics=metrics))
        write(directory/'output_hashes.json',{p.relative_to(directory).as_posix():sha(p) for p in directory.rglob('*') if p.is_file()})
        write(self.protocol/f'{name}_complete.json',dict(manifest_sha256='test',receipt_sha256=sha(directory/'receipt.json'),output_index_sha256=sha(directory/'output_hashes.json')))
        self.assertEqual(l.progress(self.child,'test'),[name])
        (directory/f'{name}_a0000').mkdir()
        with self.assertRaises(ValueError):l.progress(self.child,'test')

    def test_source_snapshot_members_and_no_overwrite(self):
        path=self.parent.root/'source.zip';data=b'original source';h=__import__('hashlib').sha256(data).hexdigest()
        with zipfile.ZipFile(path,'x') as z:z.writestr('phase8/example.py',data)
        l.verify_snapshot(path,{'phase8/example.py':h})
        with self.assertRaises(ValueError):l.verify_snapshot(path,{'missing.py':h})
        file=self.parent.root/'record.json';write(file,{'a':1})
        with self.assertRaises(FileExistsError):write(file,{'a':2})

    def test_real_checkpoint_reader_accepts_zero_card_init_and_rejects_wrong_pair(self):
        import torch
        name=d.LEARNERS[1];directory=self.output/name;directory.mkdir(parents=True)
        state=copy.deepcopy(self.parent.state)
        state.update(provenance=dict(manifest_sha256='test',learner=name),
            counters=dict(update_count=0,optimizer_steps=0,episodes=0,card_transitions=0),
            run_state=dict(cursor=0,owner_registry={}),optimizer={'state':{},'param_groups':[]})
        self.child['initializations'][0]['tensor_sha256']=state['policy_sha256']
        path=directory/'checkpoint_000.pt'
        with path.open('xb') as f:torch.save(state,f)
        Path(str(path)+'.sha256').write_text(sha(path))
        write(directory/'receipt.json',{'update_metrics':[]})
        binding=l.verify_checkpoint(path,name,0,self.child,self.parent,'test')
        self.assertEqual(binding['tensor_sha256'],state['policy_sha256'])
        self.child['initializations'][0]['tensor_sha256']='wrong pair'
        with self.assertRaises(ValueError):l.verify_checkpoint(path,name,0,self.child,self.parent,'test')


class ActualStateTests(unittest.TestCase):
    def test_real_adam_loads_actual_checkpoint_without_rng_or_step(self):
        import torch
        from sts2_env.core.rng import Rng
        parent=r.authenticate_parent(ROOT)
        child=dict(parent.plan,version=r.VERSION,parent_manifest_sha256=r.PARENT_SHA,parent_checkpoint_sha256=sha(parent.checkpoint_path),
                   state_identity=parent.expected,owner_continuity=parent.registry,canonical_output=str(l.OUTPUT),cursor=1024,next_update=17,execution_authorized=False)
        holder=target(parent);holder.optimizer=torch.optim.Adam(holder.model.parameters(),lr=parent.plan['frozen']['ppo']['learning_rate'])
        before=torch.get_rng_state().clone()
        with patch.object(Rng,'__init__',denied),patch.object(torch.nn.Module,'_call_impl',denied),patch.object(torch.optim.Adam,'step',denied):
            r.restore_into(holder,parent,child)
        self.assertEqual(r.structure_digest(holder.optimizer.state_dict()),parent.expected['optimizer'])
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertEqual(holder.episodes,1024);self.assertEqual(holder.update_count+1,17)

    def test_existing_generator_state_bytes_load_without_sampling_or_seeding(self):
        import torch
        state=torch.load(ROOT/'output/phase8d_diversity_training_v1/Sparse64_r1/checkpoint_016.pt',map_location='cpu',weights_only=True)
        before=torch.get_rng_state().clone()
        # No manual_seed, multinomial, random draw or new ownership role.
        for key in ('action_rng','minibatch_rng'):
            generator=torch.Generator(device='cpu');generator.set_state(state[key])
            self.assertTrue(torch.equal(generator.get_state(),state[key]))
        self.assertTrue(torch.equal(before,torch.get_rng_state()))


if __name__=='__main__':unittest.main()
