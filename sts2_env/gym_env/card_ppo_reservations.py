"""Metadata-only retirement of the permanently stopped Phase7E3 cohort.

Reconcile declared allocations with the actual constructor registry. Unused
assignments and validation RNG streams remain reserved; no game/model imports.
"""
import hashlib
import json
from pathlib import Path

IDENTITY=dict(manifest='3d9a864461534c036b8064fde32e111a93946402aae8ddf2c434052f0195fda6',
    seal='5e07013602774ee7a71a00c84fd05c43581659a469f5fbfa043f0086a88bcd46',
    opening='98bbf0bc477d102679c737850171c4cd49fb62077fdf2aa9196c39127962d52c',
    output_index='819c8b7d2b248052d723e6257308c1fb272ea2813aa276c3ceff907f8952e91d')


def load(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def passed_reliability(root: Path) -> dict:
    """Immutable PASS evidence and full retirement of the256 qualification origins."""
    plan=root/'output/phase7f10_reliability_protocol_v1';run=root/'output/phase7f10_reliability_v1'
    identity='c579375f7e4625ccda77f859c288f8243fa7869af2bd4dbc979c7b87829b8a12'
    index_hash='efb54a1b8f2370678e85c82649acfe35ba2008ac6ec161c9a3fa412228a9d2b9'
    if sha(plan/'manifest.json')!=identity or sha(run/'output_hashes.json')!=index_hash:raise ValueError('Qualification PASS identity drift')
    manifest=load(plan/'manifest.json');seal=load(plan/'seal.json');opening=load(plan/'qualification_opened.json')
    if seal['manifest_sha256']!=identity or opening['manifest_sha256']!=identity or opening['attempts']!=1:
        raise ValueError('Qualification seal/opening drift')
    if Path(opening['output']).resolve()!=run.resolve():raise ValueError('Qualification output drift')
    for name,h in load(run/'output_hashes.json').items():
        if sha(run/name)!=h:raise ValueError('Qualification PASS output drift')
    for name in ('owner_reservations.json','source_snapshot.zip','role_history_values.json','role_hard_reservations.json'):
        if sha(plan/name)!=seal['artifacts'][name]:raise ValueError('Qualification sealed ownership/source drift')
    receipt=load(run/'receipt.json')
    if (receipt['status']!='PASS' or (receipt['assigned'],receipt['completed'],receipt['failed'],receipt['not_run'])!=(256,256,0,0)
        or not receipt['actor_unchanged'] or receipt['optimizer_steps'] or receipt['policy_updates']):raise ValueError('Qualification PASS disposition drift')
    owners=load(plan/'owner_reservations.json');runtime=load(run/'runtime_rng_registry.json')
    if any(runtime.get(k)!=v for k,v in owners.items()):raise ValueError('Qualification PASS owner drift')
    allowed={a['rng_owner'] for a in manifest['assignments']}
    if any(v not in allowed for k,v in runtime.items() if k not in owners):raise ValueError('Qualification PASS unknown runtime owner')
    return dict(version='retired-passed-reliability-1',manifest_sha256=identity,output_index_sha256=index_hash,
        assignment_count=256,retired_assignment_ids=[a['assignment_id'] for a in manifest['assignments']],
        reservation_values=sorted(set(map(int,owners))|set(map(int,runtime))),output_hashes_verified=len(load(run/'output_hashes.json')))


def stopped_reliability(root: Path) -> dict:
    """Retire the entire F7 qualification, including all 147 unrun assignments."""
    plan=root/'output/phase7f7_reliability_protocol_v1';run=root/'output/phase7f7_reliability_v1'
    identity='d27954d6f4e63210fbead49f94e5bb6690ce345df4909fd6655be869ff5300ea'
    index_identity='cfebf0786e9ef67bff265ae13a85f3280e7a0bfe0f5c375681e306a3d4281a51'
    if sha(plan/'manifest.json')!=identity or sha(run/'output_hashes.json')!=index_identity:
        raise ValueError('Stopped qualification manifest/output index drift')
    manifest=load(plan/'manifest.json');seal=load(plan/'seal.json');opening=load(plan/'qualification_opened.json')
    if (seal['manifest_sha256']!=identity or opening['manifest_sha256']!=identity or opening['attempts']!=1
        or Path(opening['output']).resolve()!=run.resolve()):raise ValueError('Stopped qualification seal/opening drift')
    bindings={}
    for name in ('manifest.json','owner_reservations.json','source_snapshot.zip'):
        if sha(plan/name)!=seal['artifacts'][name]:raise ValueError('Stopped qualification sealed artifact drift')
        bindings[(plan/name).relative_to(root).as_posix()]=sha(plan/name)
    index=load(run/'output_hashes.json')
    for name,h in index.items():
        if sha(run/name)!=h:raise ValueError('Stopped qualification output drift')
    receipt=load(run/'receipt.json')
    if (receipt['status']!='STOP_FOR_REVIEW' or receipt['optimizer_steps'] or receipt['policy_updates']
        or (receipt['assigned'],receipt['attempted'],receipt['completed'],receipt['failed'],receipt['not_run'])!=(256,109,108,1,147)):
        raise ValueError('Stopped qualification disposition drift')
    rows=manifest['assignments'];owners=load(plan/'owner_reservations.json');runtime=load(run/'runtime_rng_registry.json')
    if len(rows)!=256 or len({a['external_origin'] for a in rows})!=256 or len({a['assignment_id'] for a in rows})!=256:
        raise ValueError('Stopped qualification scope drift')
    expected={str(v):f'qualification:{k}' for k,v in manifest['rng'].items()}
    for a in rows:
        for seed in a['projected_streams']:
            if str(seed) in expected and expected[str(seed)]!=a['rng_owner']:raise ValueError('Stopped qualification owner collision')
            expected[str(seed)]=a['rng_owner']
    if expected!=owners or any(runtime.get(k)!=v for k,v in owners.items()):raise ValueError('Stopped qualification prospective ownership drift')
    if any(v not in {a['rng_owner'] for a in rows} for k,v in runtime.items() if k not in owners):
        raise ValueError('Unrecognized stopped qualification runtime owner')
    for path in (plan/'seal.json',plan/'qualification_opened.json',run/'output_hashes.json',run/'runtime_rng_registry.json'):
        bindings[path.relative_to(root).as_posix()]=sha(path)
    return dict(version='retired-card-reliability-reservations-1',manifest_sha256=identity,
        output_hashes_verified=len(index),assignment_count=256,unattempted=147,
        original_owner_values=len(owners),runtime_owner_values=len(runtime),
        reservation_values=sorted(set(map(int,owners))|set(map(int,runtime))),
        retired_assignment_ids=[a['assignment_id'] for a in rows],evidence_bindings=bindings)


def second_stopped_values(root: Path) -> set[int]:
    """Retire every F3 prospective and actual owner, including unused streams.

    This reads sealed metadata only, without projecting/replaying old origins.
    """
    plan=root/'output/phase7f3_scratch_protocol_v1'
    run=root/'output/phase7f3_scratch_training_v1'
    identity='d90ca82acec002fb481540f4ac12d9a06d2fb4bf8d14e7920652702b0208002d'
    if sha(plan/'manifest.json')!=identity:raise ValueError('Second stopped manifest drift')
    seal=load(plan/'seal.json');opening=load(plan/'training_opened.json')
    if seal['manifest_sha256']!=identity or opening['manifest_sha256']!=identity or opening['attempts']!=1:
        raise ValueError('Second stopped seal/opening drift')
    if sha(plan/'owner_reservations.json')!=seal['artifacts']['owner_reservations.json']:
        raise ValueError('Second stopped owners drift')
    index=load(run/'output_hashes.json')
    if sha(run/'output_hashes.json')!='5d593e29ec46185d56c58a3821d22ee26d3dfa384a7e3dc8c8a617be33160d97':
        raise ValueError('Second stopped evidence index drift')
    for name in ('receipt.json','runtime_rng_registry.json','collection_failure.json'):
        if sha(run/name)!=index[name]:raise ValueError('Second stopped runtime evidence drift')
    if load(run/'receipt.json')['status']!='STOP_FOR_REVIEW' or load(run/'collection_failure.json')['training_eligible']:
        raise ValueError('Second stopped disposition drift')
    return set(map(int,load(plan/'owner_reservations.json')))|set(map(int,load(run/'runtime_rng_registry.json')))


def stopped_card_pilot(root: Path,*,identity=None,scope=(2048,3,480)):
    identity=IDENTITY if identity is None else identity
    plan=root/'output/phase7e3_scratch_protocol_v1';run=root/'output/phase7e3_scratch_training_v1'
    paths=dict(manifest=plan/'manifest.json',seal=plan/'seal.json',opening=plan/'training_opened.json',output_index=run/'output_hashes.json')
    for name,path in paths.items():
        if sha(path)!=identity[name]:raise ValueError(f'Stopped cohort identity drift: {name}')
    manifest=load(paths['manifest']);seal=load(paths['seal']);opening=load(paths['opening']);index=load(paths['output_index'])
    if seal['manifest_sha256']!=identity['manifest'] or opening['manifest_sha256']!=identity['manifest'] or opening['attempts']!=1:
        raise ValueError('Stopped cohort seal/opening identity mismatch')
    if Path(opening['output']).resolve()!=run.resolve():raise ValueError('Stopped cohort canonical output mismatch')
    bindings={p.relative_to(root).as_posix():sha(p) for p in paths.values()}
    for name in ('owner_reservations.json','validation_protocol.json','source_manifest.json','source_snapshot.zip'):
        path=plan/name
        if sha(path)!=seal['artifacts'][name]:raise ValueError(f'Stopped sealed reservation/source drift: {name}')
        bindings[path.relative_to(root).as_posix()]=sha(path)
    if load(plan/'source_manifest.json')!=manifest['source_manifest']:raise ValueError('Stopped source inventory mismatch')
    for name in ('runtime_rng_registry.json','receipt.json','collection_failure.json','configuration.json'):
        path=run/name
        if sha(path)!=index[name]:raise ValueError(f'Stopped runtime evidence drift: {name}')
        bindings[path.relative_to(root).as_posix()]=sha(path)
    if sha(run/'configuration.json')!=identity['manifest']:raise ValueError('Stopped configuration identity mismatch')
    receipt=load(run/'receipt.json');failure=load(run/'collection_failure.json')
    if (receipt['status']!='STOP_FOR_REVIEW' or receipt['total_optimizer_steps']!=0 or receipt['updates']
        or failure['training_eligible'] or failure['complete']):raise ValueError('Stopped cohort disposition mismatch')
    owners=load(plan/'owner_reservations.json');runtime=load(run/'runtime_rng_registry.json')
    roots=manifest['roots'];expected_origins,expected_roots,expected_children=scope
    origins=[a['external_origin'] for a in roots[0]['assignments']];assignments=[];expected={}
    if len(roots)!=expected_roots or len(origins)!=expected_origins or len(set(origins))!=expected_origins:
        raise ValueError('Stopped cohort schedule scope mismatch')
    for r in roots:
        if [a['external_origin'] for a in r['assignments']]!=origins:raise ValueError('Stopped matched schedule mismatch')
        assignments.extend(a['assignment_id'] for a in r['assignments'])
        for key in ('init_seed','action_seed','minibatch_seed'):expected[str(r[key])]=f'learner:{r["name"]}:{key}'
        for a in r['assignments']:
            for seed in a['projected_streams']:
                owner=f'matched-training-origin:{a["external_origin"]}'
                if str(seed) in expected and expected[str(seed)]!=owner:raise ValueError('Stopped cross-owner declaration collision')
                expected[str(seed)]=owner
    if len(set(assignments))!=expected_origins*expected_roots:raise ValueError('Stopped assignment identity duplication')
    validation=load(plan/'validation_protocol.json');master=validation['action_master']
    expected[str(master)]='development-validation-action-master'
    if len(validation['schedule'])!=expected_children:raise ValueError('Stopped validation schedule scope mismatch')
    for c in validation['schedule']:
        value=str(c['action_seed'])
        if value in expected:raise ValueError('Stopped validation stream collision')
        expected[value]=c['rng_owner']
    if expected!=owners:raise ValueError('Stopped declared owners do not reconcile with all assignments/validation')
    for value,owner in runtime.items():
        if value in owners:
            if owners[value]!=owner:raise ValueError('Stopped runtime owner drift')
        elif owner not in {f'matched-training-origin:{o}' for o in origins}:raise ValueError('Unrecognized stopped runtime owner')
    values=set(map(int,owners))|set(map(int,runtime))
    return dict(version='retired-card-training-reservations-1',manifest_sha256=identity['manifest'],
        declared_owner_values=len(owners),runtime_owner_values=len(runtime),reserved_value_count=len(values),
        unique_origins=len(origins),retired_assignment_count=len(assignments),learner_streams=3*len(roots),
        validation_action_master=master,validation_child_streams=len(validation['schedule']),
        unconsumed_allocations_retired=True,reservation_values=sorted(values),
        retired_assignment_ids=sorted(assignments),original_origins=origins,evidence_bindings=bindings,
        original_training_eligible=False,original_optimizer_steps=0)
