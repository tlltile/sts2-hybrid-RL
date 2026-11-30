"""Source-bound finite constructor identities; no native RNG or Event execution."""
from __future__ import annotations

import ast
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from sts2_env.core.rng import deterministic_hash_code
from sts2_env.run.events import EventModel

ROOT=Path(__file__).resolve().parents[2]
TABLE=ROOT/'sts2_env/gym_env/schemas/card_event_identities_v1.json'
TABLE_SHA256='146787fe217b6cc3ed9af4db97b16237c96971658d53db93bd47d84ec6434d75'
EVENT_VERSION='card-event-identity-projection-1'
COMPOSITE_VERSION='card-finite-identity-projection-1'


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def event_seed(run_seed: int,entry: str,is_shared: bool,*,player_id=1) -> int:
    """Effective unsigned identity from the exact signed run-seed formula."""
    if type(player_id) is not int or player_id!=1 or type(is_shared) is not bool:
        raise ValueError('Unreviewed solo player-ID/shared contract')
    return (run_seed+(0 if is_shared else player_id)+deterministic_hash_code(entry))&0xffffffff


def validate_catalog(table: dict,sources: dict[str,str]) -> None:
    """Validate finite registration/identity closure without importing subclasses."""
    if table['version']!=EVENT_VERSION or table['solo_player_id']!=1 or table['registry_count']!=68:
        raise ValueError('Unreviewed Event registry/player contract')
    for name,h in table['source_sha256'].items():
        if digest(sources[name].encode('utf-8'))!=h:raise ValueError(f'Finite identity source drift: {name}')
    classes={};registered=[];trees={n:ast.parse(s) for n,s in sources.items()}
    for name,tree in trees.items():
        if not name.startswith('sts2_env/events/') or name.endswith('__init__.py'):continue
        for node in tree.body:
            if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and getattr(node.value.func,'id',None)=='register_event':
                call=node.value
                if len(call.args)!=1 or not isinstance(call.args[0],ast.Call) or not isinstance(call.args[0].func,ast.Name):
                    raise ValueError('Dynamic Event registration')
                registered.append(call.args[0].func.id)
            if not isinstance(node,ast.ClassDef):continue
            attrs={}
            for child in node.body:
                if isinstance(child,ast.Assign):
                    for target in child.targets:
                        if isinstance(target,ast.Name) and target.id in ('event_id','is_shared'):
                            if not isinstance(child.value,ast.Constant):raise ValueError('Dynamic Event identity')
                            attrs[target.id]=child.value.value
            if 'event_id' not in attrs:continue
            if [ast.unparse(b) for b in node.bases]!=['EventModel']:raise ValueError('Unreviewed Event inheritance')
            if any(isinstance(c,ast.FunctionDef) and c.name in ('event_entry','create_event_rng','reset_rng_for_run','__getattribute__','__getattr__','event_id','is_shared') for c in node.body):
                raise ValueError('Unreviewed Event identity/method override')
            if any(isinstance(n,ast.Attribute) and isinstance(n.ctx,ast.Store) and n.attr in ('event_id','is_shared') for n in ast.walk(node)):
                raise ValueError('Dynamic Event instance identity')
            if node.name in classes:raise ValueError('Ambiguous Event class')
            classes[node.name]=(name,node,attrs)
    if len(registered)!=68 or len(set(registered))!=68 or set(registered)!=set(classes):
        raise ValueError('Missing/new/ambiguous registered Event identity')
    rows=table['events']
    if len(rows)!=68 or {e['class_name'] for e in rows}!=set(classes) or len({e['registry_id'] for e in rows})!=68 or len({e['canonical_entry'] for e in rows})!=68:
        raise ValueError('Incomplete finite identity table')
    for e in rows:
        name,node,attrs=classes[e['class_name']]
        identity=attrs['event_id'];shared=attrs.get('is_shared',False)
        canonical=EventModel.event_entry(SimpleNamespace(event_id=identity))
        if (not isinstance(identity,str) or not identity or type(shared) is not bool or e['source']!=name
            or e['registry_id']!=identity or e['canonical_entry']!=canonical or e['is_shared'] is not shared
            or e['player_offset']!=(0 if shared else 1) or e['entry_hash']!=deterministic_hash_code(canonical)
            or e['class_ast_sha256']!=digest(ast.dump(node,include_attributes=False).encode())):
            raise ValueError('Event class/canonical/shared fingerprint drift')
    for key,h in table['base_method_ast_sha256'].items():
        name,method=key.split(':');owner,method=method.split('.')
        body=trees[name].body if owner=='module' else next(n for n in trees[name].body if isinstance(n,ast.ClassDef) and n.name==owner).body
        node=next(n for n in body if isinstance(n,ast.FunctionDef) and n.name==method)
        if digest(ast.dump(node,include_attributes=False).encode())!=h:raise ValueError('Base constructor method drift')
    if table['literal_families']!=[dict(name='FurCoat',player_offset=1,named=False),dict(name='spoils_map',player_offset=0,named=True)]:
        raise ValueError('Unreviewed finite literal families')


@lru_cache(maxsize=1)
def _validated(payload: bytes,source_bytes: tuple) -> tuple:
    table=json.loads(payload)
    # read_text universal-newline normalization is intentionally avoided: bind
    # exact checked-in bytes, then parse their decoded text.
    for name,data in source_bytes:
        if digest(data)!=table['source_sha256'][name]:raise ValueError(f'Finite identity source drift: {name}')
    sources={name:data.decode('utf-8-sig') for name,data in source_bytes}
    # validate_catalog also accepts synthetic texts; fingerprint exact original
    # bytes above and normalized text consistently below.
    normalized=dict(table,source_sha256={n:digest(s.encode()) for n,s in sources.items()})
    validate_catalog(normalized,sources)
    return tuple((e['canonical_entry'],e['is_shared']) for e in table['events'])


def identities() -> tuple:
    payload=TABLE.read_bytes()
    if digest(payload)!=TABLE_SHA256:raise ValueError('Unreviewed finite identity table digest')
    table=json.loads(payload)
    files=tuple((n,(ROOT/n).read_bytes()) for n in sorted(table['source_sha256']))
    return _validated(payload,files)


def contract() -> dict:
    rows=identities()
    return dict(version=EVENT_VERSION,registry_count=len(rows),registry_sha256=TABLE_SHA256,
        solo_player_id=1,literal_families=['FurCoat','spoils_map'],
        complete_family='68 frozen registered base Event constructors and two reviewed literals; no eligibility execution')


def finite_values(native: int) -> set[int]:
    run_seed=deterministic_hash_code(str(native))
    values={event_seed(run_seed,entry,shared) for entry,shared in identities()}
    values.add((run_seed+1+deterministic_hash_code('FurCoat'))&0xffffffff)
    values.add((run_seed+deterministic_hash_code('spoils_map'))&0xffffffff)
    return values
