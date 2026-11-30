"""Authenticated parent/child state contracts; no launcher or execution grant."""
from __future__ import annotations

from collections import Counter
import copy
from dataclasses import asdict, dataclass, field
import hashlib
from pathlib import Path

from experiments.origin_diversity.contracts import CHECKPOINTS, LEARNERS, digest, require, tensor_identity
from experiments.origin_diversity.development_reuse import inventory, load, runtime, sha

VERSION = 'phase8-parent-child-recovery-state-1'
PARENT_SHA = '3556c57422c6c3359512c5829a913d011cbc322049af60116638d9abd1c97c3b'
PARENT_SEAL_SHA = '332422d42f01a6e313b83ef841f6a51607583143ff2102646df941b42751108e'
FORENSIC_SHA = '16712c9bd8de341691dfcac4c7ee60cb76b194adfe18f41259f94d41d0ccb338'


def authenticated_child_metadata(root: Path, release: dict, baseline: dict) -> dict:
    """Read an externally pinned FUTURE release; never creates/seals one.

    This admits only exact new child metadata to inventory accounting. It does
    not remove identities from history or replace full child/wave validation.
    """
    require(set(release) == {'manifest', 'manifest_sha256', 'seal_sha256'}, 'Exact child release fields')
    root = Path(root).resolve(); manifest = Path(release['manifest']).resolve(); directory = manifest.parent
    require(directory.parent == root/'output' and directory.name.startswith('phase8e_') and manifest.name == 'manifest.json',
            'Foreign child protocol location')
    require(sha(manifest) == release['manifest_sha256'] and sha(directory/'seal.json') == release['seal_sha256'], 'Child release hash drift')
    seal = load(directory/'seal.json'); plan = load(manifest)
    require(seal['manifest_sha256'] == release['manifest_sha256'] and plan['version'] == VERSION and
            plan['parent_manifest_sha256'] == PARENT_SHA, 'Child release parent/version')
    required_sources = ('experiments/origin_diversity/event_admission.py', 'experiments/origin_diversity/recovery_state.py', 'experiments/origin_diversity/development_wave.py')
    require(all(plan['source_bindings'].get(n) == sha(root/n) for n in required_sources), 'Child contract source identity')
    require(all((root/n).resolve().is_relative_to(root) and sha(root/n) == h
                for n, h in plan['source_bindings'].items()), 'Child source drift/unsafe path')
    active = {}
    for name in ('manifest.json', 'owner_reservations.json', 'prospective_allocations.jsonl'):
        path = directory/name; key = path.relative_to(root).as_posix()
        require(key not in baseline and sha(path) == seal['artifacts'][name], 'Existing reservation reclassification or child metadata drift')
        active[key] = sha(path)
    return active


def structure_digest(value) -> str:
    """Type/name/shape/byte digest including Adam moments and parameter groups."""
    h = hashlib.sha256()
    def visit(item):
        if hasattr(item, 'detach'):
            t = item.detach().cpu().contiguous()
            h.update(b'tensor'); h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode())
            h.update(t.numpy().tobytes())
        elif isinstance(item, dict):
            h.update(b'dict')
            for key in sorted(item, key=lambda k: (type(k).__name__, repr(k))): visit(key); visit(item[key])
        elif isinstance(item, (tuple, list)):
            h.update(type(item).__name__.encode()); h.update(str(len(item)).encode())
            for child in item: visit(child)
        else:
            h.update(type(item).__name__.encode()); h.update(repr(item).encode()); h.update(b'\0')
    visit(value)
    return h.hexdigest()


def checkpoint_identity(state) -> dict:
    return dict(policy=tensor_identity(state['policy']), optimizer=structure_digest(state['optimizer']),
                action_rng=structure_digest(state['action_rng']), minibatch_rng=structure_digest(state['minibatch_rng']),
                counters=digest(state['counters']), owners=digest(state['run_state']['owner_registry']))


def validate_checkpoint(state, plan, registry, expected: dict) -> None:
    require(checkpoint_identity(state) == expected, 'Checkpoint tensor/optimizer/RNG/owner digest drift')
    require(state['format'] == 'card-masked-complete-episode-ppo-1', 'Checkpoint format drift')
    require(state['phase'] == 'ready' and state['run_state']['cursor'] == 1024, 'Recovery cursor/phase')
    require(state['counters'] == dict(update_count=16, optimizer_steps=400, episodes=1024, card_transitions=6114),
            'Recovery update/episode/Adam accounting')
    require(state['config'] == plan['frozen']['ppo'] and state['architecture'] == plan['frozen']['architecture'],
            'Frozen PPO/model drift')
    require(state['gameplay'] == plan['frozen']['gameplay'] and state['task'] == plan['frozen']['task'] and
            state['support'] == plan['frozen']['support'] and state['gamma'] == state['gae_lambda'] == 1,
            'Frozen gameplay/reward estimator drift')
    require(state['reward'] == 'sparse-terminal-boss-clear-plus1-task-loss-minus1', 'Sparse reward drift')
    require(state['provenance']['manifest_sha256'] == PARENT_SHA and state['provenance']['learner'] == LEARNERS[0],
            'Wrong parent/learner checkpoint')
    require(state['run_state']['owner_registry'] == registry, 'Parent owner continuity')
    require(tensor_identity(state['policy']) == state['policy_sha256'], 'Policy payload digest')
    opt = state['optimizer']; ids = [i for g in opt['param_groups'] for i in g['params']]
    require(len(ids) == len(set(ids)) == len(opt['state']) == 20 and set(ids) == set(opt['state']), 'Exact20 Adam states')
    names = plan['frozen']['architecture']['trainable_names']
    require(len(names) == 20 and len(set(names)) == 20, 'Exact20 named trainable parameters')
    for group in opt['param_groups']:
        require(group['lr'] == plan['frozen']['ppo']['learning_rate'], 'Adam learning rate drift')
    for index, name in zip(ids, names):
        item = opt['state'][index]
        require(set(item) == {'step', 'exp_avg', 'exp_avg_sq'} and float(item['step']) == 400, 'Adam step/state drift')
        parameter = state['policy'][name]
        require(all(item[key].shape == parameter.shape and item[key].dtype == parameter.dtype
                    for key in ('exp_avg', 'exp_avg_sq')), 'Adam moment parameter shape/dtype')


@dataclass(frozen=True)
class ParentState:
    root: Path
    plan: dict
    registry: dict
    state: dict
    expected: dict
    bindings: dict
    ownership_inventory: dict
    checkpoint_path: Path
    receipt: dict
    approved_child_metadata: dict = field(default_factory=dict)

    def assert_live(self) -> None:
        current = inventory(self.root)
        for name, expected in self.approved_child_metadata.items():
            require(name in current and sha(self.root/name) == expected, 'Approved child metadata drift')
            current.pop(name)
        require(current == self.ownership_inventory, 'New/changed foreign ownership reservation')
        for name, expected in self.bindings.items():
            require(sha(self.root / name) == expected, 'Authenticated parent/source drift: ' + name)
        validate_checkpoint(self.state, self.plan, self.registry, self.expected)


def authenticate_parent(root: Path, *, child_release: dict | None = None) -> ParentState:
    """Read-only transitive reauthentication of the E1-verified committed prefix."""
    root = Path(root).resolve(); p = root / 'output/phase8d_diversity_protocol_v1'
    run = root / 'output/phase8d_diversity_training_v1'; learner = run / LEARNERS[0]
    forensic = root / 'docs/phase8e1_failure_evidence_v1.json'
    require(sha(forensic) == FORENSIC_SHA and sha(p / 'manifest.json') == PARENT_SHA and
            sha(p / 'seal.json') == PARENT_SEAL_SHA, 'Authoritative parent identities')
    report = load(forensic); plan = load(p / 'manifest.json'); receipt = load(learner / 'receipt.json')
    require(runtime() == plan['runtime'], 'Runtime/dependency identity drift')
    require(receipt['status'] == 'STOP_FOR_REVIEW' and receipt['error'] is not None and
            receipt['attempted_runs'] == receipt['completed_runs'] == receipt['complete_runs_used_in_updates'] == 1024 and
            receipt['failed_runs'] == 0 and receipt['completed_updates'] == 16 and receipt['total_optimizer_steps'] == 400,
            'Parent terminated-prefix accounting')
    require(load(p / 'STOP_FOR_REVIEW.json') == dict(learner=LEARNERS[0], error=receipt['error'], no_retry=True), 'STOP identity')
    opened = load(p / 'study_opened.json'); require(opened['manifest_sha256'] == PARENT_SHA and opened['one_learner_per_invocation'] is True, 'Opening identity')
    require(load(learner / 'learner_opened.json') == dict(manifest_sha256=PARENT_SHA, learner=LEARNERS[0], attempts=1), 'Learner opening identity')
    bindings = dict(plan['source_bindings'])
    for index_name in ('seal.json', 'preparation_completion_hashes.json'):
        index = load(p / index_name)
        if index_name == 'seal.json': index = index['artifacts']
        for n, expected in index.items(): bindings[(p / n).relative_to(root).as_posix()] = expected
    require(sha(learner / 'output_hashes.json') == report['output_index_sha256'] and
            sha(learner / 'receipt.json') == report['learner_receipt_sha256'] and
            sha(learner / 'runtime_rng_registry.json') == report['runtime_registry_sha256'], 'Committed E1 index/receipt/registry drift')
    index = load(learner / 'output_hashes.json')
    require(len(index) == 4141 and {x.relative_to(run).as_posix() for x in run.rglob('*') if x.is_file()} ==
            set(index) | {f'{LEARNERS[0]}/output_hashes.json'}, 'Exact committed parent output membership')
    for name, expected in index.items():
        target = (run / name).resolve(); require(target.is_relative_to(run), 'Unsafe parent index path')
        bindings[target.relative_to(root).as_posix()] = expected
    for path in (forensic, p / 'manifest.json', p / 'seal.json', p / 'STOP_FOR_REVIEW.json', p / 'study_opened.json', learner / 'output_hashes.json'):
        bindings[path.relative_to(root).as_posix()] = sha(path)
    authority_path = root / 'output/phase8d2_contract_readiness_v1/development_reuse_evidence_release.json'
    require(sha(authority_path) == plan['reuse_evidence_sha256'], 'Original reuse authority drift')
    authority = load(authority_path)
    bindings[authority_path.relative_to(root).as_posix()] = plan['reuse_evidence_sha256']
    for n in authority['history_inputs']: bindings[n] = authority['bindings'][n]
    expected_inventory = dict(authority['inventory'])
    current = inventory(root)
    for n in ('manifest.json', 'owner_reservations.json', 'prospective_allocations.jsonl'):
        key = (p / n).relative_to(root).as_posix(); expected_inventory[key] = current[key]
    approved_child = authenticated_child_metadata(root, child_release, expected_inventory) if child_release else {}
    for name in approved_child:
        require(name in current, 'Missing approved child inventory entry'); current.pop(name)
    if child_release:
        child_manifest = Path(child_release['manifest']).resolve()
        for name, expected in load(child_manifest)['source_bindings'].items():
            require(name not in bindings or bindings[name] == expected, 'Child cannot replace frozen parent source')
            bindings[name] = expected
        bindings[(child_manifest.parent/'seal.json').relative_to(root).as_posix()] = child_release['seal_sha256']
    require(current == expected_inventory, 'Foreign ownership inventory changed since parent')
    registry = load(learner / 'runtime_rng_registry.json'); static = load(p / 'owner_reservations.json')
    require(all(registry.get(k) == v for k, v in static.items()) and len(registry) - len(static) == 16, 'Owner registry extensions')
    owners = {f'phase8-matched-training-origin:{o}' for o in plan['training_pool']}
    require(all(v in owners for k, v in registry.items() if k not in static), 'Foreign runtime owner')
    # E1's authenticated per-file index includes every case/update/event record;
    # unchanged hashes preserve its complete-prefix proof without replaying it.
    for n, expected in bindings.items(): require(sha(root / n) == expected, 'Parent artifact drift: ' + n)
    import torch
    checkpoint = learner / 'checkpoint_016.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    expected = checkpoint_identity(state)
    require(expected['policy'] == report['checkpoints'][2]['tensor_sha256'], 'E1 checkpoint tensor anchor')
    validate_checkpoint(state, plan, registry, expected)
    return ParentState(root, plan, registry, state, expected, bindings, current, checkpoint, receipt, approved_child)


def validate_child_spec(parent: ParentState, child: dict) -> dict:
    """Checks provided prospective metadata; does not allocate/create/authorize."""
    require(child['version'] == VERSION and child['parent_manifest_sha256'] == PARENT_SHA and
            child['parent_checkpoint_sha256'] == sha(parent.checkpoint_path), 'Child parent identity')
    require(child['state_identity'] == parent.expected, 'Child recovery state identity')
    for key in ('frozen', 'training_pool', 'training_projections', 'native_origins', 'initializations', 'learners',
                'episodes_per_learner', 'updates', 'runs_per_rollout', 'checkpoints'):
        require(child[key] == parent.plan[key], 'Changed matched budget/schedule/role/initialization: ' + key)
    require(child['owner_continuity'] == parent.registry, 'Consumed/unopened owner continuity')
    destination = Path(child['canonical_output']).resolve()
    old = Path(parent.plan['canonical_output']).resolve()
    protocol = Path(parent.plan['canonical_protocol']).resolve()
    require(destination.parent == parent.root / 'output' and destination.name.startswith('phase8e_') and
            not destination.exists() and not any(destination.is_relative_to(x) or x.is_relative_to(destination) for x in (old, protocol)),
            'Child output must be new and separated from parent')
    require(child['cursor'] == 1024 and child['next_update'] == 17 and child['execution_authorized'] is False,
            'Recovery cursor/contract-only role')
    return dict(parent_episodes=1024, child_training_episodes=11264, combined_episodes=12288,
                parent_updates=16, child_updates=176, combined_updates=192, next_assignment='Sparse64_r1_a1024',
                old_development=dict(completed=345, failed=1, not_run=3494), execution_authorized=False)


def restore_into(target, parent: ParentState, child: dict) -> None:
    """State transfer only; caller supplies a fresh target. No constructor/step.

    This function is not a research execution permit. Future sealed integration
    must authorize the target/child before collection can be exposed.
    """
    validate_child_spec(parent, child)
    parent.assert_live()
    validate_checkpoint(parent.state, parent.plan, parent.registry, parent.expected)
    config = asdict(target.config) if hasattr(target.config, '__dataclass_fields__') else target.config
    require(config == parent.plan['frozen']['ppo'] and target.model.architecture() == parent.plan['frozen']['architecture'], 'Target config/architecture')
    require(target.phase == 'ready' and not target.optimizer.state and
            all(getattr(target, n) == 0 for n in ('update_count', 'optimizer_steps', 'episodes', 'card_transitions')), 'Target must be fresh')
    require({id(p) for g in target.optimizer.param_groups for p in g['params']} ==
            {id(p) for p in target.model.parameters()}, 'Target optimizer/model ownership')
    state = copy.deepcopy(parent.state)
    target.model.load_state_dict(state['policy']); target.optimizer.load_state_dict(state['optimizer'])
    target.action_rng.set_state(state['action_rng']); target.minibatch_rng.set_state(state['minibatch_rng'])
    for name, value in state['counters'].items(): setattr(target, name, value)
    target.phase = 'ready'; target._pending = None
    require(tensor_identity(target.model.state_dict()) == parent.expected['policy'] and
            structure_digest(target.optimizer.state_dict()) == parent.expected['optimizer'] and
            structure_digest(target.action_rng.get_state()) == parent.expected['action_rng'] and
            structure_digest(target.minibatch_rng.get_state()) == parent.expected['minibatch_rng'], 'Restoration mismatch')
    require(checkpoint_identity(parent.state) == parent.expected, 'Restoration mutated parent memory')


def combined_training_accounting(parent: ParentState, rows: list[dict]) -> dict:
    """Exact next update/assignment admission; no replay, skips or replacement."""
    expected = [(name, u) for name in LEARNERS for u in range(17 if name == LEARNERS[0] else 1, 33)]
    require(len(rows) <= len(expected), 'Excess recovery updates')
    failed = False; used = completed = attempted = 0
    for row, (name, update) in zip(rows, expected):
        require(not failed and (row['learner'], row['update']) == (name, update), 'Skipped/replayed update or continuation after failure')
        ids = [f'{name}_a{i:04}' for i in range((update - 1) * 64, update * 64)]
        require(row['assignments'] == ids, 'Training prefix replay/assignment drift')
        require(row['status'] in ('complete', 'STOP_FOR_REVIEW'), 'Unknown update status')
        require(row['status'] != 'complete' or row['complete_episodes'] == 64, 'Incomplete update admitted')
        require(row['status'] == 'complete' or row['training_eligible'] is False, 'Failed update training eligibility')
        count = row['complete_episodes']
        tries = row.get('attempted_episodes', 64 if row['status'] == 'complete' else None)
        require(type(count) is int and type(tries) is int and 0 <= count <= tries <= 64 and tries-count <= 1,
                'Exact failed/complete episode accounting')
        completed += count; attempted += tries
        failed = row['status'] != 'complete'
        if not failed: used += 64
    return dict(parent_completed=1024, child_completed=completed, combined_completed=1024 + completed,
                child_used_in_updates=used, combined_used_in_updates=1024 + used,
                assigned=12288, attempted=1024+attempted, failed_episodes=attempted-completed,
                not_run=12288-1024-attempted, failed_update=failed, complete=len(rows) == 176 and not failed)
