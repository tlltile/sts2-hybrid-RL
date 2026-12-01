"""Synthetic/state-file tests only: no native RNG, inference or optimizer step."""
from __future__ import annotations

import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace, MappingProxyType
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from experiments.origin_diversity import event_admission as e
from experiments.origin_diversity import recovery_state as r
from experiments.origin_diversity import development_wave as w
from experiments.origin_diversity import contracts as d
from experiments.origin_diversity.development_reuse import Authority, Ticket, constructor_identity, inventory, sha


class FakeRng:
    calls = []
    def __init__(self, seed=0, name=None, counter=0):
        self.calls.append((seed, name, counter))


class Journal:
    def __init__(self): self.rows = []
    def append(self, kind, **row): self.rows.append(dict(kind=kind, **row))


def denied(*args, **kwargs):
    raise AssertionError('Tests prohibit native RNG, model construction/inference and optimizer steps')


class NoExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sts2_env.core.rng import Rng
        cls.tripwires = [patch.object(Rng, '__init__', denied), patch.object(torch.nn.Module, '__init__', denied),
                        patch.object(torch.nn.Module, '_call_impl', denied), patch.object(torch.optim.Optimizer, '__init__', denied),
                        patch.object(torch.optim.Adam, 'step', denied)]
        for tripwire in cls.tripwires: tripwire.start()
        cls.addClassCleanup(lambda: [p.stop() for p in reversed(cls.tripwires)])


class EventTests(NoExecutionTests):
    @classmethod
    def setUpClass(cls):
        super().setUpClass(); cls.catalog = e.EventCatalog.load(ROOT)
        cls.owners = {str(v): s['owner'] for s in cls.catalog.evidence['development']
                      for v in set(s['projected_values']) | {x[2] for x in s['constructors']}}
        cls.history = frozenset(map(int, cls.owners))

    def authority(self):
        evidence = dict(self.catalog.evidence, native_constructor_identity=constructor_identity(FakeRng.__init__))
        base = Authority(ROOT, evidence, self.history, set())
        return e.EventAuthority.from_verified_base(base, self.catalog)

    def activate(self, a, origin=12293738):
        s = a.scopes[origin]
        t = Ticket(a.key, 'metadata-test', 'symbolic-case', origin, s['native_origin'], s['owner'], 0)
        a._issued[(t.study_digest, t.assignment_id)] = t; a._active = t
        return t

    def test_all_8704_existing_source_tuples(self):
        a = self.authority(); count = 0
        for origin, rows in self.catalog.tuples.items():
            t = self.activate(a, origin)
            for raw, name, effective in rows:
                self.assertEqual(a.admit(t, raw, name, 0, effective, self.owners, a.forbidden), t.owner); count += 1
        self.assertEqual(count, 8704)

    def test_byrdonis_signed_raw_and_no_alias(self):
        a = self.authority(); t = self.activate(a)
        self.assertEqual(self.catalog.tuples[t.external_origin][(-1002469614, None, 3292497682)], 'ByrdonisNest')
        self.assertEqual(a.admit(t, -1002469614, None, 0, 3292497682, self.owners, lambda v: False), t.owner)
        with self.assertRaises(ValueError): a.admit(t, -1002469614 + 2**32, None, 0, 3292497682, self.owners, lambda v: False)

    def test_source_family_raw_aliases_rejected_for_all_origins(self):
        a = self.authority()
        for origin, rows in self.catalog.tuples.items():
            t = self.activate(a, origin)
            for raw, name, effective in rows:
                for alias in (raw + 2**32, raw - 2**32):
                    with self.assertRaises(ValueError): a.admit(t, alias, name, 0, effective, self.owners, lambda v: False)

    def test_all_observed_signatures_preserved(self):
        a = self.authority()
        for origin, signatures in a.observed.items():
            t = self.activate(a, origin)
            for raw, name, effective in signatures:
                self.assertEqual(a.admit(t, raw, name, 0, effective, self.owners, a.forbidden), t.owner)

    def test_no_old_case_capabilities_copied(self):
        a = self.authority()
        self.assertEqual(a._studies, {}); self.assertEqual(a._issued, {})
        with self.assertRaises(ValueError): e.EventAuthority.from_file(ROOT, 'anything', 'anything')

    def test_wrong_owner_origin_name_counter_capability(self):
        for kind in ('owner', 'origin', 'name', 'counter', 'capability', 'inactive'):
            a = self.authority(); t = self.activate(a); owners = dict(self.owners)
            if kind == 'owner': owners['3292497682'] = 'foreign'
            if kind == 'origin': t = replace(t, external_origin=next(o for o in a.scopes if o != t.external_origin))
            if kind == 'capability': t = replace(t, authority=object())
            if kind == 'inactive': a._active = None
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                a.admit(t, -1002469614, 'changed' if kind == 'name' else None,
                        1 if kind == 'counter' else 0, 3292497682, owners, lambda v: False)

    def test_hard_protected_unknown_nonhistorical_nonprojected(self):
        for kind in ('hard', 'protected', 'unknown', 'history', 'projection'):
            a = self.authority(); t = self.activate(a); raw = -1002469614; value = 3292497682
            if kind == 'hard': a.hard = frozenset({value})
            if kind == 'unknown': raw += 1; value += 1
            if kind == 'history': a.history = a.history - {value}
            if kind == 'projection': a.projected[t.external_origin] = frozenset()
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                a.admit(t, raw, None, 0, value, self.owners, lambda v: kind == 'protected')

    def test_guard_original_called_once_and_no_owner_mutation(self):
        a = self.authority(); t = self.activate(a); a._active = None; owners = dict(self.owners)
        before = dict(owners); history = a.history; j = Journal(); FakeRng.calls = []
        with a.guard(t, owners, j, FakeRng, lambda raw, name: raw & 0xffffffff, lambda v: False):
            FakeRng(-1002469614)
        self.assertEqual(FakeRng.calls, [(-1002469614, None, 0)])
        self.assertEqual(owners, before); self.assertIs(a.history, history)
        self.assertEqual(j.rows[0]['development_reuse_contract'], e.VERSION)
        self.assertEqual(j.rows[0]['admission_proof'], 'ByrdonisNest')

    def test_rejection_precedes_initializer_and_fail_stops(self):
        a = self.authority(); t = self.activate(a); a._active = None; FakeRng.calls = []; j = Journal()
        with self.assertRaises(ValueError):
            with a.guard(t, self.owners, j, FakeRng, lambda raw, name: raw & 0xffffffff, lambda v: False): FakeRng(123)
        self.assertFalse(FakeRng.calls); self.assertTrue(a._failed)
        with self.assertRaises(ValueError):
            with a.guard(t, self.owners, j, FakeRng, lambda raw, name: raw, lambda v: False): pass

    def test_source_and_catalog_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); file = root / 'catalog'; file.write_text('original')
            c = e.EventCatalog(root, {}, {'catalog': sha(file)}, {})
            c.assert_live(); file.write_text('changed')
            with self.assertRaises(ValueError): c.assert_live()
        with patch.object(e, 'TABLE_SHA', 'wrong'):
            with self.assertRaises(ValueError): e.EventCatalog.load(ROOT)


def fixture(root):
    names = [f'p{i}' for i in range(20)]
    policy = {n: torch.tensor([float(i)]) for i, n in enumerate(names)}
    optimizer = dict(state={i: dict(step=torch.tensor(400.), exp_avg=torch.tensor([1.]), exp_avg_sq=torch.tensor([2.])) for i in range(20)},
                     param_groups=[dict(params=list(range(20)), lr=.0003)])
    pool = list(range(10000, 10128)); registry = {'1': 'symbolic-original-owner'}
    plan = dict(canonical_output=str(root/'output/parent_run'), canonical_protocol=str(root/'output/parent_protocol'),
                frozen=dict(ppo={'learning_rate': .0003}, architecture={'trainable_names': names}, gameplay='frozen', task='task', support='support'),
                training_pool=pool, training_projections={}, native_origins={}, initializations=[{'pair': i} for i in (1, 2, 3)],
                learners=[dict(name=n, training_origins=[pool[i] for i in d.exposure_indices(n[:-3])], action_seed=i, minibatch_seed=i+6)
                          for i, n in enumerate(d.LEARNERS)], episodes_per_learner=2048, updates=32, runs_per_rollout=64, checkpoints=list(d.CHECKPOINTS))
    state = dict(format='card-masked-complete-episode-ppo-1', policy=policy, optimizer=optimizer, action_rng=torch.tensor([1, 2], dtype=torch.uint8),
                 minibatch_rng=torch.tensor([3, 4], dtype=torch.uint8), phase='ready',
                 counters=dict(update_count=16, optimizer_steps=400, episodes=1024, card_transitions=6114),
                 run_state=dict(cursor=1024, owner_registry=registry), config=plan['frozen']['ppo'], architecture=plan['frozen']['architecture'],
                 gameplay='frozen', task='task', support='support', gamma=1, gae_lambda=1,
                 reward='sparse-terminal-boss-clear-plus1-task-loss-minus1',
                 provenance=dict(manifest_sha256=r.PARENT_SHA, learner=d.LEARNERS[0]), policy_sha256=d.tensor_identity(policy))
    cp = root/'parent.pt'; cp.write_bytes(b'fixture checkpoint')
    parent = r.ParentState(root, plan, registry, state, r.checkpoint_identity(state), {'parent.pt': sha(cp)}, inventory(root), cp,
                           {'manifest_sha256': r.PARENT_SHA})
    child = dict(plan, version=r.VERSION, parent_manifest_sha256=r.PARENT_SHA, parent_checkpoint_sha256=sha(cp),
                 state_identity=parent.expected, owner_continuity=registry, canonical_output=str(root/'output/phase8e_fixture'),
                 cursor=1024, next_update=17, execution_authorized=False)
    return parent, child


class FakeModel:
    def __init__(self, state, architecture):
        self.params = {k: torch.zeros_like(v) for k, v in state.items()}; self.arch = architecture
    def parameters(self): return [self.params[n] for n in self.arch['trainable_names']]
    def state_dict(self): return self.params
    def architecture(self): return self.arch
    def load_state_dict(self, state):
        for k, v in state.items(): self.params[k].copy_(v)


class FakeOptimizer:
    def __init__(self, model): self.state = {}; self.param_groups = [{'params': list(model.parameters())}]; self.saved = {}
    def load_state_dict(self, state): self.saved = copy.deepcopy(state); self.state = self.saved['state']
    def state_dict(self): return self.saved


class ByteState:
    def __init__(self): self.value = torch.tensor([0], dtype=torch.uint8)
    def get_state(self): return self.value.clone()
    def set_state(self, value): self.value = value.clone()


def target(parent):
    model = FakeModel(parent.state['policy'], parent.plan['frozen']['architecture'])
    return SimpleNamespace(model=model, optimizer=FakeOptimizer(model), config=parent.plan['frozen']['ppo'],
                           action_rng=ByteState(), minibatch_rng=ByteState(), update_count=0, optimizer_steps=0,
                           episodes=0, card_transitions=0, phase='ready')


class StateTests(NoExecutionTests):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.parent, self.child = fixture(Path(self.temp.name))

    def test_actual_state_transfer_without_constructors_or_steps(self):
        t = target(self.parent); r.restore_into(t, self.parent, self.child)
        self.assertEqual((t.update_count, t.optimizer_steps, t.episodes, t.card_transitions), (16, 400, 1024, 6114))
        self.assertEqual(r.structure_digest(t.optimizer.state_dict()), self.parent.expected['optimizer'])
        self.assertEqual(r.structure_digest(t.action_rng.get_state()), self.parent.expected['action_rng'])

    def test_checkpoint_optimizer_rng_cursor_and_shape_rejection(self):
        for kind in ('policy', 'optimizer', 'rng', 'cursor', 'update', 'steps', 'shape'):
            state = copy.deepcopy(self.parent.state)
            if kind == 'policy': state['policy']['p0'][0] = 99
            if kind == 'optimizer': state['optimizer']['state'][0]['exp_avg'][0] = 99
            if kind == 'rng': state['action_rng'][0] = 99
            if kind == 'cursor': state['run_state']['cursor'] = 1023
            if kind == 'update': state['counters']['update_count'] = 15
            if kind == 'steps': state['optimizer']['state'][0]['step'] = torch.tensor(399.)
            if kind == 'shape': state['optimizer']['state'][0]['exp_avg'] = torch.tensor([1., 2.])
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                r.validate_checkpoint(state, self.parent.plan, self.parent.registry, self.parent.expected)

    def test_foreign_registry_and_frozen_contract_rejection(self):
        for key in ('owner_continuity', 'learners', 'frozen', 'initializations', 'updates'):
            child = copy.deepcopy(self.child); child[key] = {} if key != 'updates' else 16
            with self.subTest(key=key), self.assertRaises(ValueError): r.validate_child_spec(self.parent, child)

    def test_parent_output_and_overwrite_rejected(self):
        for destination in (self.parent.plan['canonical_output'], self.parent.plan['canonical_protocol'], str(self.parent.root)):
            child = dict(self.child, canonical_output=destination)
            with self.assertRaises(ValueError): r.validate_child_spec(self.parent, child)
        Path(self.child['canonical_output']).mkdir(parents=True)
        with self.assertRaises(ValueError): r.validate_child_spec(self.parent, self.child)

    def test_foreign_reservation_or_parent_drift(self):
        p = self.parent.root/'output/foreign'; p.mkdir(parents=True); (p/'manifest.json').write_text('{}')
        with self.assertRaises(ValueError): self.parent.assert_live()

    def test_future_metadata_requires_exact_external_release_and_never_reclassifies_old(self):
        root = self.parent.root; directory = root/'output/phase8e_synthetic_protocol'; directory.mkdir(parents=True)
        names = ('experiments/origin_diversity/event_admission.py', 'experiments/origin_diversity/recovery_state.py', 'experiments/origin_diversity/development_wave.py')
        for name in names:
            path = root/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes((ROOT/name).read_bytes())
        source = {name: sha(root/name) for name in names}
        manifest = directory/'manifest.json'
        manifest.write_text(json.dumps(dict(version=r.VERSION, parent_manifest_sha256=r.PARENT_SHA, source_bindings=source)))
        (directory/'owner_reservations.json').write_text('{}'); (directory/'prospective_allocations.jsonl').write_text('')
        seal = directory/'seal.json'; seal.write_text(json.dumps(dict(manifest_sha256=sha(manifest), artifacts={n: sha(directory/n) for n in
                                ('manifest.json', 'owner_reservations.json', 'prospective_allocations.jsonl')})))
        release = dict(manifest=str(manifest), manifest_sha256=sha(manifest), seal_sha256=sha(seal))
        active = r.authenticated_child_metadata(root, release, {})
        self.assertEqual(len(active), 3)
        with self.assertRaises(ValueError): r.authenticated_child_metadata(root, release, inventory(root))
        with self.assertRaises(ValueError): r.authenticated_child_metadata(root, dict(release, seal_sha256='wrong'), {})

    def test_target_must_be_fresh_and_own_model_parameters(self):
        t = target(self.parent); t.optimizer.param_groups = [{'params': []}]
        with self.assertRaises(ValueError): r.restore_into(t, self.parent, self.child)
        t = target(self.parent); t.optimizer_steps = 1
        with self.assertRaises(ValueError): r.restore_into(t, self.parent, self.child)

    def test_combined_counts_and_no_replay_or_failure_continuation(self):
        rows = []
        for name in d.LEARNERS:
            for u in range(17 if name == d.LEARNERS[0] else 1, 33):
                rows.append(dict(learner=name, update=u, assignments=[f'{name}_a{i:04}' for i in range((u-1)*64, u*64)],
                                 status='complete', complete_episodes=64, training_eligible=True))
        result = r.combined_training_accounting(self.parent, rows)
        self.assertTrue(result['complete']); self.assertEqual(result['combined_completed'], 12288)
        bad = copy.deepcopy(rows); bad[0]['assignments'][0] = 'Sparse64_r1_a0000'
        with self.assertRaises(ValueError): r.combined_training_accounting(self.parent, bad)
        bad = copy.deepcopy(rows[:2]); bad[0].update(status='STOP_FOR_REVIEW', complete_episodes=10, attempted_episodes=11, training_eligible=False)
        with self.assertRaises(ValueError): r.combined_training_accounting(self.parent, bad)
        partial = r.combined_training_accounting(self.parent, bad[:1])
        self.assertEqual(partial['combined_completed'], 1034)
        self.assertEqual(partial['combined_used_in_updates'], 1024)
        self.assertEqual(partial['failed_episodes'], 1)


class WaveTests(NoExecutionTests):
    setUp = StateTests.setUp
    def wave(self):
        # Symbolic action-role placeholders, not research RNG derivation/allocation.
        catalog = SimpleNamespace(tuples={o: {} for o in range(20000, 20128)})
        rows = [dict(row, action_seed=1000000+i) for i, row in enumerate(w.slots(tuple(catalog.tuples)))]
        owners = {str(row['action_seed']): w.action_owner(row) for row in rows}; owners['999999'] = 'phase8-wave2:master'
        spec = dict(version=w.VERSION, admission=e.VERSION, label=w.LABEL, sequencing='after-all-six-training-artifacts-ready',
                    parent_manifest_sha256=r.PARENT_SHA, frozen=self.parent.plan['frozen'], master=999999, cases=rows)
        return spec, catalog, owners

    def test_complete_wave_slots_and_fresh_roles(self):
        spec, catalog, owners = self.wave()
        rows = w.validate_wave(spec, self.parent, catalog, owners, set(), set(), lambda v: False)
        self.assertEqual(len(rows), 3840); self.assertEqual(len({r['action_seed'] for r in rows}), 3840)
        self.assertTrue(all(r['assignment_id'].startswith('wave2_') for r in rows))

    def test_old_action_or_foreign_or_duplicate_roles_rejected(self):
        for kind in ('history', 'old', 'owner', 'duplicate', 'protected', 'count', 'order'):
            spec, catalog, owners = self.wave(); seed = spec['cases'][0]['action_seed']; history = set()
            parent = self.parent
            if kind == 'history': history.add(seed)
            if kind == 'old': parent = replace(parent, registry={**parent.registry, str(seed): 'old'})
            if kind == 'owner': owners[str(seed)] = 'foreign'
            if kind == 'duplicate': spec['cases'][1]['action_seed'] = seed
            if kind == 'count': spec['cases'].pop()
            if kind == 'order': spec['cases'][0], spec['cases'][1] = spec['cases'][1], spec['cases'][0]
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                w.validate_wave(spec, parent, catalog, owners, history, set(), lambda v: kind == 'protected')

    def test_complete_denominator_and_first_error_stop(self):
        spec, _, _ = self.wave(); ledger = w.WaveLedger(spec['cases'], readiness_verified=True)
        for row in spec['cases'][:2]:
            ledger.claim(row); ledger.finish(dict(assignment_id=row['assignment_id'], external_origin=row['external_origin'],
                                                 training_eligible=False, outcome='death', terminal_reward=-1))
        ledger.claim(spec['cases'][2])
        with self.assertRaises(ValueError): ledger.finish(error='synthetic error')
        self.assertEqual(ledger.accounting()['completed'], 2); self.assertEqual(ledger.accounting()['failed'], 1)
        self.assertEqual(ledger.results[-1]['terminal_reward'], None)
        with self.assertRaises(ValueError): ledger.claim(spec['cases'][3])
        self.assertEqual(ledger.accounting()['old_wave'], dict(completed=345, failed=1, not_run=3494))

    def test_all_3840_synthetic_results_and_no_duplicate_completion(self):
        spec, _, _ = self.wave(); ledger = w.WaveLedger(spec['cases'], readiness_verified=True)
        for row in spec['cases']:
            ledger.claim(row); ledger.finish(dict(assignment_id=row['assignment_id'], external_origin=row['external_origin'],
                                                 training_eligible=False, outcome='death', terminal_reward=-1))
        self.assertEqual(ledger.accounting()['status'], 'complete')
        self.assertEqual(ledger.accounting()['completed'], 3840)
        self.assertEqual(ledger.accounting()['not_run'], 0)
        with self.assertRaises(ValueError): ledger.claim(spec['cases'][0])

    def test_no_wave_until_ready_or_with_old_case_ticket(self):
        spec, _, _ = self.wave()
        with self.assertRaises(ValueError): w.WaveLedger(spec['cases'])
        ledger = w.WaveLedger(spec['cases'], readiness_verified=True)
        old = dict(spec['cases'][0], assignment_id='Sparse64_r1_u000_e000')
        with self.assertRaises(ValueError): ledger.claim(old)
        with self.assertRaises(ValueError): ledger.claim(spec['cases'][0])
        self.assertEqual(ledger.accounting()['attempted'], 0)

    def test_no_research_wave_authorization_without_future_sealed_release(self):
        spec, _, owners = self.wave()
        with self.assertRaises(ValueError):
            w.authorize_case_contract(SimpleNamespace(_studies={}), self.parent, spec, owners, [], {})

    def test_exact_new_wave_ticket_uses_existing_capability_schema(self):
        row = dict(learner=d.LEARNERS[0], checkpoint=0, external_origin=2, assignment_id='symbolic-wave-case', action_seed=7)
        owners = {'7': w.action_owner(row)}
        study = d.ValidatedStudy('symbolic-digest', d.LEARNERS, (MappingProxyType(row),), str(self.parent.root/'wave'))
        authority = SimpleNamespace(_failed=False, _studies={study.plan_digest: study}, _owner_maps={study.plan_digest: owners},
            scopes={2: dict(native_origin=3, owner='symbolic-original-owner')}, history={12}, hard={13}, _issued={}, key=object())
        ticket = w.issue_ticket(authority, study, row, owners, lambda v: False)
        self.assertIsInstance(ticket, Ticket); self.assertIs(ticket.authority, authority.key)
        with self.assertRaises(ValueError): w.issue_ticket(authority, study, row, owners, lambda v: False)
        with self.assertRaises(ValueError): w.issue_ticket(authority, study, dict(row, assignment_id='old-case'), owners, lambda v: False)

    def test_all_30_checkpoint_sources_required_after_training(self):
        bindings = []; child = Path(self.child['canonical_output'])
        for name in d.LEARNERS:
            for u in d.CHECKPOINTS:
                path = (Path(self.parent.plan['canonical_output']) if name == d.LEARNERS[0] and u in (0, 8, 16) else child)/name/f'checkpoint_{u:03}.pt'
                path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(f'{name}:{u}'.encode())
                if name == d.LEARNERS[0] and u in (0, 8, 16):
                    self.parent.bindings[path.relative_to(self.parent.root).as_posix()] = sha(path)
                bindings.append(dict(learner=name, checkpoint=u, path=str(path), sha256=sha(path)))
        summaries = {n: dict(status='complete', episodes=2048, updates=32, frozen_combat_verified=True) for n in d.LEARNERS}
        w.ready_checkpoints(self.parent, child, bindings, summaries)
        bad = copy.deepcopy(summaries); bad[d.LEARNERS[-1]]['updates'] = 16
        with self.assertRaises(ValueError): w.ready_checkpoints(self.parent, child, bindings, bad)
        with self.assertRaises(ValueError): w.ready_checkpoints(self.parent, child, bindings[:-1], summaries)
        bad = copy.deepcopy(bindings); bad[0]['sha256'] = 'changed-parent'
        with self.assertRaises(ValueError): w.ready_checkpoints(self.parent, child, bad, summaries)

    def test_isolation_checks_success_and_error_paths(self):
        t = target(self.parent); r.restore_into(t, self.parent, self.child)
        model_digest = lambda model: d.tensor_identity(model.state_dict())
        with w.evaluation_isolation([t], model_digest): pass
        for key in ('rng', 'optimizer', 'model'):
            t = target(self.parent); r.restore_into(t, self.parent, self.child)
            with self.subTest(key=key), self.assertRaises(ValueError):
                with w.evaluation_isolation([t], model_digest):
                    if key == 'rng': t.action_rng.value[0] += 1
                    if key == 'optimizer': t.optimizer.saved['state'][0]['exp_avg'][0] += 1
                    if key == 'model': t.model.params['p0'][0] += 1
                    raise RuntimeError('synthetic collector error')


class ActualParentTests(NoExecutionTests):
    @classmethod
    def setUpClass(cls):
        super().setUpClass(); cls.parent = r.authenticate_parent(ROOT)

    def test_real_anchored_checkpoint_and_all_committed_files(self):
        self.assertEqual(self.parent.state['counters']['optimizer_steps'], 400)
        self.assertEqual(self.parent.state['run_state']['cursor'], 1024)
        self.assertEqual(len(self.parent.state['optimizer']['state']), 20)
        self.assertEqual(self.parent.expected['policy'], 'ae8f647eaaa69dbd3c8988b64db4344c78b56249ef016ddd23962734b687e14a')

    def test_real_wrong_checkpoint_and_optimizer_rejected(self):
        state = dict(self.parent.state, run_state=dict(self.parent.state['run_state'], cursor=512))
        with self.assertRaises(ValueError): r.validate_checkpoint(state, self.parent.plan, self.parent.registry, self.parent.expected)
        state = dict(self.parent.state, optimizer={'state': {}, 'param_groups': []})
        with self.assertRaises(ValueError): r.validate_checkpoint(state, self.parent.plan, self.parent.registry, self.parent.expected)

    def test_real_checkpoint_bytes_restore_into_nonexecutable_holders(self):
        # Actual parent tensors/moments/RNG bytes; holder classes are not a
        # policy or Adam and cannot collect, infer or optimize.
        child = dict(self.parent.plan, version=r.VERSION, parent_manifest_sha256=r.PARENT_SHA,
                     parent_checkpoint_sha256=sha(self.parent.checkpoint_path), state_identity=self.parent.expected,
                     owner_continuity=self.parent.registry, canonical_output=str(ROOT/'output/phase8e_unallocated_test_only'),
                     cursor=1024, next_update=17, execution_authorized=False)
        t = target(self.parent); r.restore_into(t, self.parent, child)
        self.assertEqual(d.tensor_identity(t.model.state_dict()), self.parent.expected['policy'])
        self.assertEqual(r.structure_digest(t.optimizer.state_dict()), self.parent.expected['optimizer'])
        self.assertEqual(r.structure_digest(t.action_rng.get_state()), self.parent.expected['action_rng'])
        self.assertEqual(r.structure_digest(t.minibatch_rng.get_state()), self.parent.expected['minibatch_rng'])


if __name__ == '__main__': unittest.main()
