"""Prospective complete deferred wave; validates supplied roles, never derives RNG.

No model loader or gameplay evaluator is implemented here. Future sealed
integration can reuse the frozen collector with EventAuthority v2.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import MappingProxyType

from experiments.origin_diversity.contracts import CHECKPOINTS, LEARNERS, ValidatedStudy, digest, require
from experiments.origin_diversity.development_reuse import Ticket, load, sha
from experiments.origin_diversity.event_admission import VERSION as ADMISSION_VERSION
from experiments.origin_diversity.recovery_state import structure_digest

VERSION = 'phase8-complete-deferred-development-wave-2'
LABEL = 'exploratory-opened-development-not-independent-final'


def slots(development: tuple[int, ...]) -> tuple[dict, ...]:
    require(len(development) == len(set(development)) == 128, 'Exact128 development origins')
    return tuple(dict(learner=name, checkpoint=u, external_origin=o,
                      assignment_id=f'wave2_{name}_u{u:03}_e{i:03}', role=LABEL, behavior='learned')
                 for name in LEARNERS for u in CHECKPOINTS for i, o in enumerate(development))


def action_owner(row: dict) -> str:
    return f"phase8-wave2:{row['learner']}:u{row['checkpoint']:03}:{row['external_origin']}"


def validate_wave(spec, parent, catalog, owners, history, hard, forbidden) -> tuple:
    require(spec['version'] == VERSION and spec['admission'] == ADMISSION_VERSION and
            spec['label'] == LABEL and spec['sequencing'] == 'after-all-six-training-artifacts-ready', 'Wave contract drift')
    require(spec['parent_manifest_sha256'] == parent.receipt['manifest_sha256'] and
            spec['frozen'] == parent.plan['frozen'], 'Wave parent/frozen contract')
    expected = slots(tuple(catalog.tuples))
    require(len(spec['cases']) == 3840 and len(spec['cases']) == len(expected), 'Full3840 denominator')
    used = set()
    def admit(value, owner):
        require(type(value) is int and 0 <= value < 2**32 and value not in used and
                value not in history and value not in hard and str(value) not in parent.registry and
                not forbidden(value) and owners.get(str(value)) == owner, 'Wave fresh independent action ownership')
        used.add(value)
    admit(spec['master'], 'phase8-wave2:master')
    for row, slot in zip(spec['cases'], expected):
        require(set(row) == set(slot) | {'action_seed'} and all(row[k] == v for k, v in slot.items()), 'Wave case/order/capability identity')
        admit(row['action_seed'], action_owner(row))
    return tuple(dict(row) for row in spec['cases'])


def ready_checkpoints(parent, child_output, bindings, training_summary) -> None:
    """All30 artifacts must exist before any new wave case can be claimed."""
    expected = [(name, u) for name in LEARNERS for u in CHECKPOINTS]
    require(len(bindings) == 30 and [(r['learner'], r['checkpoint']) for r in bindings] == expected, 'All checkpoints required')
    require(set(training_summary) == set(LEARNERS), 'All six training completions required')
    child_output = Path(child_output).resolve()
    require(child_output != Path(parent.plan['canonical_output']).resolve() and
            not child_output.is_relative_to(Path(parent.plan['canonical_output']).resolve()), 'Separate child output')
    for name in LEARNERS:
        s = training_summary[name]
        require(s['status'] == 'complete' and s['episodes'] == 2048 and s['updates'] == 32 and
                s['frozen_combat_verified'], 'Wave cannot precede training completion')
    for row in bindings:
        name, u = row['learner'], row['checkpoint']
        if name == LEARNERS[0] and u in (0, 8, 16):
            path = Path(parent.plan['canonical_output']) / name / f'checkpoint_{u:03}.pt'
            key = path.relative_to(parent.root).as_posix()
            require(row['sha256'] == parent.bindings[key], 'Immutable parent checkpoint reference')
        else:
            path = child_output / name / f'checkpoint_{u:03}.pt'
        require(Path(row['path']).resolve() == path.resolve() and sha(path) == row['sha256'], 'Checkpoint location/hash drift')


def authorize_case_contract(authority, parent, spec, owners, checkpoints, training_summary):
    """Read-only FUTURE sealed-release consumer. No current release exists.

    This creates in-memory case capabilities only after the new protocol,
    reservations and all training artifacts exist; it neither allocates nor
    opens a wave or constructs any environment/model.
    """
    require(not authority._studies and parent.approved_child_metadata, 'Future pinned child release required')
    parent.assert_live(); authority.catalog.assert_live()
    require(len(authority.history) == authority.evidence['history_count'] and
            digest(sorted(authority.history)) == authority.evidence['history_digest'], 'Full retained history identity')
    manifest = next(n for n in parent.approved_child_metadata if Path(n).name == 'manifest.json')
    child = load(parent.root/manifest)
    require(child['development_wave'] == spec and child['owner_continuity'] == parent.registry, 'Sealed exact wave/owner continuity')
    for key in ('frozen', 'training_pool', 'training_projections', 'native_origins', 'initializations', 'learners',
                'episodes_per_learner', 'updates', 'runs_per_rollout', 'checkpoints'):
        require(child[key] == parent.plan[key], 'Sealed matched contract drift: '+key)
    registry_file = next(n for n in parent.approved_child_metadata if Path(n).name == 'owner_reservations.json')
    require(load(parent.root/registry_file) == owners and all(owners.get(k) == v for k, v in parent.registry.items()),
            'Sealed new action registry or retained owner drift')
    expected = validate_wave(spec, parent, authority.catalog, owners, authority.history, authority.hard, authority.forbidden)
    known = set(parent.registry) | {str(spec['master'])} | {str(r['action_seed']) for r in expected}
    require(set(owners) == known, 'Unexpected/unallocated new owner role')
    destination = Path(child['canonical_output']).resolve()/'development_wave'
    require(not destination.exists(), 'New wave already opened;no retry')
    ready_checkpoints(parent, child['canonical_output'], checkpoints, training_summary)
    study = ValidatedStudy(digest(spec), LEARNERS, tuple(MappingProxyType(r) for r in expected), str(destination))
    authority._studies[study.plan_digest] = study; authority._owner_maps[study.plan_digest] = owners
    authority._wave_parent = parent
    return study


def issue_ticket(authority, study, row, owners, forbidden):
    """Same exact Ticket schema/key checks; wave2 independently owned action role."""
    require(not authority._failed and isinstance(study, ValidatedStudy) and
            authority._studies.get(study.plan_digest) is study and authority._owner_maps.get(study.plan_digest) is owners and
            any(dict(r) == dict(row) for r in study.evaluation), 'Exact authorized new-wave case capability')
    scope = authority.scopes.get(row['external_origin']); require(scope is not None, 'Foreign wave origin')
    seed = row['action_seed']
    require(type(seed) is int and 0 <= seed < 2**32 and seed not in authority.history and seed not in authority.hard and not forbidden(seed) and
            owners.get(str(seed)) == action_owner(row), 'Fresh wave action ownership')
    key = (study.plan_digest, row['assignment_id']); require(key not in authority._issued, 'Repeated case ticket/retry')
    ticket = Ticket(authority.key, study.plan_digest, row['assignment_id'], row['external_origin'], scope['native_origin'], scope['owner'], seed)
    authority._issued[key] = ticket
    return ticket


@contextmanager
def evaluation_isolation(targets, model_digest):
    """Runtime assertion port, not an evaluator; includes failure paths.

    Deferred evaluation cannot causally change prior completed training. This
    additional guard rejects mutation of live models/Adam/RNG/counters if a
    future caller nevertheless retains training objects during evaluation.
    """
    def snapshot():
        return [(model_digest(t.model), structure_digest(t.optimizer.state_dict()),
                 structure_digest(t.action_rng.get_state()), structure_digest(t.minibatch_rng.get_state()),
                 t.update_count, t.optimizer_steps, t.episodes, t.card_transitions) for t in targets]
    before = snapshot()
    try: yield
    finally: require(snapshot() == before, 'Development altered training state/optimizer/RNG trajectory')


class WaveLedger:
    """One attempt per exact supplied case. No old outcome is a new completion."""
    def __init__(self, validated_rows, *, readiness_verified=False):
        require(len(validated_rows) == 3840 and readiness_verified, 'Deferred artifacts not ready')
        self.rows = tuple(dict(r) for r in validated_rows)
        self.cursor = 0; self.pending = None; self.failed = False; self.results = []

    def claim(self, row):
        try:
            require(not self.failed and self.pending is None and self.cursor < 3840 and
                    row == self.rows[self.cursor], 'Repeated/foreign/out-of-order wave case')
        except BaseException:
            self.failed = True
            raise
        self.pending = dict(row)

    def finish(self, result=None, error=None):
        if self.failed or self.pending is None:
            self.failed = True
            raise ValueError('No active wave case')
        try:
            require(error is None and result is not None and result['assignment_id'] == self.pending['assignment_id'] and
                    result['external_origin'] == self.pending['external_origin'] and result['training_eligible'] is False and
                    result['outcome'] in ('boss_clear', 'death', 'timeout') and
                    result['terminal_reward'] == (1 if result['outcome'] == 'boss_clear' else -1), 'Wave failure/unsupported/credit')
        except BaseException:
            self.failed = True
            self.results.append(dict(assignment=self.pending, error=str(error or 'Invalid wave result'), terminal_reward=None,
                                     training_eligible=False))
            self.pending = None
            raise
        self.results.append(dict(assignment=self.pending, result=dict(result), training_eligible=False))
        self.cursor += 1; self.pending = None

    def accounting(self):
        attempted = len(self.results) + int(self.pending is not None)
        return dict(assigned=3840, attempted=attempted, completed=self.cursor,
                    failed=sum('error' in r for r in self.results),
                    status='STOP_FOR_REVIEW' if self.failed else ('complete' if self.cursor == 3840 else 'pending'),
                    not_run=3840-attempted, pending=int(self.pending is not None),
                    complete=self.cursor == 3840 and not self.failed, label=LABEL,
                    old_wave=dict(completed=345, failed=1, not_run=3494))
