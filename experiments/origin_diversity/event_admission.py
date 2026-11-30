"""Source-bound extension of exact development admission; no allocation/CLI.

Only existing reserved Event identities are reconstructed. The frozen v1
capability, native initializer, history and owner checks remain in force.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from experiments.origin_diversity.contracts import require
from experiments.origin_diversity.development_reuse import Authority, exact_constructor_guard, load, sha

VERSION = 'phase8-source-bound-event-admission-2'
EVIDENCE = 'output/phase8d2_contract_readiness_v1/development_reuse_evidence_release.json'
EVIDENCE_SHA = 'db8c70d87670ab1b8c5d1e11a3875dbc7867352e83780cd3b6c9731648fc25cd'
TABLE = 'sts2_env/gym_env/schemas/card_event_identities_v1.json'
TABLE_SHA = '146787fe217b6cc3ed9af4db97b16237c96971658d53db93bd47d84ec6434d75'


@dataclass(frozen=True)
class EventCatalog:
    root: Path
    evidence: dict
    bindings: object
    tuples: object

    def assert_live(self) -> None:
        for name, expected in self.bindings.items():
            require(sha(self.root / name) == expected, 'Event source/catalog drift: ' + name)

    @classmethod
    def load(cls, root: Path) -> EventCatalog:
        root = Path(root).resolve()
        require(sha(root / EVIDENCE) == EVIDENCE_SHA, 'Original reuse evidence drift')
        require(sha(root / TABLE) == TABLE_SHA, 'Event catalog drift')
        evidence = load(root / EVIDENCE)
        table = load(root / TABLE)
        g1_path = root / 'output/phase7g1_scratch_protocol_v1/manifest.json'
        require(sha(g1_path) == evidence['g1_manifest_sha256'], 'G1 panel provenance drift')
        original = load(g1_path)['development_evaluation']['origins']
        require(len(original) == len(evidence['development']) == 128, 'Exact128 origins')
        rows = table['events']
        require(len(rows) == len({r['registry_id'] for r in rows}) == 68, 'Exact68 Event families')
        bindings = dict(table['source_sha256'])
        bindings.update({TABLE: TABLE_SHA, EVIDENCE: EVIDENCE_SHA,
                         g1_path.relative_to(root).as_posix(): evidence['g1_manifest_sha256']})
        for name, expected in bindings.items():
            require(sha(root / name) == expected, 'Event source drift: ' + name)
        # The fixed table binds each class AST plus base methods and complete
        # source bytes. Compile only the two pure hash functions, never Events.
        tree = ast.parse((root / 'sts2_env/core/rng.py').read_text(encoding='utf-8'))
        funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ('_to_int32', 'deterministic_hash_code')]
        namespace = {'UINT_MASK': 0xffffffff}
        exec(compile(ast.Module(body=funcs, type_ignores=[]), '<pinned-hash-arithmetic>', 'exec'), namespace)
        hashed = namespace['deterministic_hash_code']
        owners_path = root / 'output/phase7g1_scratch_protocol_v1/owner_reservations.json'
        key = owners_path.relative_to(root).as_posix()
        require(key in evidence['history_inputs'] and sha(owners_path) == evidence['bindings'][key],
                'Original Event ownership/history provenance')
        bindings[key] = evidence['bindings'][key]
        original_owners = load(owners_path)
        tuples = {}
        for scope, old in zip(evidence['development'], original):
            require((scope['external_origin'], scope['native_origin'], scope['projected_values']) ==
                    (old['external_origin'], old['native_origin'], old['projected_streams']), 'Original panel drift')
            require(scope['owner'] == f"development-eval-origin:{scope['external_origin']}", 'Original owner drift')
            base = hashed(str(scope['native_origin']))
            projected = set(scope['projected_values'])
            allowed = {}
            for row in rows:
                require(row['entry_hash'] == hashed(row['canonical_entry']) and
                        row['player_offset'] == (0 if row['is_shared'] else 1), 'Event formula drift')
                raw = base + row['player_offset'] + row['entry_hash']
                effective = raw & 0xffffffff
                require(effective in projected and original_owners.get(str(effective)) == scope['owner'],
                        'Event original projection/owner mismatch')
                allowed[(raw, None, effective)] = row['registry_id']
            require(len(allowed) == 68, 'Ambiguous Event constructor identity')
            tuples[scope['external_origin']] = MappingProxyType(allowed)
        return cls(root, evidence, MappingProxyType(bindings), MappingProxyType(tuples))


class EventAuthority(Authority):
    """No study/ticket authority is granted by loading a catalog.

    Future sealed child integration must register its exact validated wave and
    owner map. The inherited Ticket and exact-case checks are unchanged.
    """
    @classmethod
    def from_file(cls, *args, **kwargs):
        raise ValueError('Use separately authenticated base and catalog; child execution is not authorized')

    @classmethod
    def from_verified_base(cls, base: Authority, catalog: EventCatalog) -> EventAuthority:
        catalog.assert_live()
        require(base.root.resolve() == catalog.root, 'Foreign catalog root')
        require(base.evidence['development'] == catalog.evidence['development'], 'Foreign development panel')
        result = cls(base.root, base.evidence, base.history, base.hard)
        result.catalog = catalog
        result.observed = result.signatures
        result.projected = {o: frozenset(s['projected_values']) for o, s in result.scopes.items()}
        result.signatures = MappingProxyType({o: frozenset(result.observed[o] | set(catalog.tuples[o]))
                                             for o in result.scopes})
        # Nothing is copied from base._studies/_issued/_used; old attempted
        # case tickets cannot become new-wave capabilities by accident.
        return result

    def admit(self, ticket, supplied_seed, name, counter, effective, owners, forbidden):
        origin = getattr(ticket, 'external_origin', None)
        signature = (supplied_seed, name, effective)
        if origin in self.observed and signature not in self.observed[origin]:
            require(signature in self.catalog.tuples[origin], 'Unknown source-bound Event constructor')
            require(effective in self.projected[origin], 'Event outside original projection')
        return super().admit(ticket, supplied_seed, name, counter, effective, owners, forbidden)

    def authorize_wave(self, parent, spec, owners, checkpoints, training_summary):
        from experiments.origin_diversity.development_wave import authorize_case_contract
        return authorize_case_contract(self, parent, spec, owners, checkpoints, training_summary)

    def ticket(self, study, row, owners, forbidden):
        from experiments.origin_diversity.development_wave import issue_ticket
        return issue_ticket(self, study, row, owners, forbidden)

    def assert_live(self, approved_active_files=None):
        require(not self._failed and hasattr(self, '_wave_parent'), 'No future sealed wave authority')
        require(approved_active_files is None or approved_active_files == self._wave_parent.approved_child_metadata,
                'Foreign active metadata')
        self._wave_parent.assert_live(); self.catalog.assert_live()

    @contextmanager
    def guard(self, ticket, owners, journal, rng_class, named_seed, forbidden):
        catalog = self.catalog
        catalog.assert_live()

        class TaggedJournal:
            def append(_, kind, **row):
                row['development_reuse_contract'] = VERSION
                row['event_catalog_sha256'] = TABLE_SHA
                if kind == 'rng_constructor':
                    signature = (row['supplied_seed'], row['name'], row['effective_seed'])
                    row['admission_proof'] = ('observed' if signature in self.observed[ticket.external_origin]
                                              else catalog.tuples[ticket.external_origin][signature])
                journal.append(kind, **row)
        try:
            with exact_constructor_guard(self, ticket, owners, TaggedJournal(), rng_class, named_seed, forbidden):
                yield
            catalog.assert_live()
        except BaseException:
            self._failed = True
            raise
