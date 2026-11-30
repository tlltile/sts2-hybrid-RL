"""Role-aware retained reservations: derived values are leaves, never new runs."""
from __future__ import annotations

from pathlib import Path
from sts2_env.gym_env import card_coverage_protocol as p

VERSION='card-role-aware-history-1'


def contract() -> dict:
    return dict(version=VERSION,sealed_sets='preserve every authoritative previously sealed history/hard/inventory value',
        current_metadata='preserve all directly mentioned, constructed and prospectively owned values',
        historical_projection='no reinterpretation of derived/learner/action RNG values as external run origins',
        candidate_projection='unchanged complete card-finite-identity-projection-1 union for each new external candidate')


def inventory_values(value) -> set[int]:
    if isinstance(value,list):
        if any(type(v) is not int or not 0<=v<=0xffffffff for v in value):raise ValueError('Unreviewed sealed reservation array')
        return set(value)
    if isinstance(value,dict) and all(k in value for k in ('origin_seeds','rng_seeds','learner_seeds')):
        return set().union(*(inventory_values(value[k]) for k in ('origin_seeds','rng_seeds','learner_seeds')))
    raise ValueError('Unreviewed sealed reservation roles')


def add_leaf_values(history: set[int],values) -> None:
    """Direct reservation only; deliberately no reset/RNG constructor projection."""
    history.update(values)


def collect(*,exclude_directory: Path):
    """One bounded input pass plus verbatim old sealed sets, no arithmetic expansion."""
    base=p.load(p.BASE)
    if not base.get('complete') or p.sha(p.BASE)!=p.load(p.BASE.parent/'seal.json')['artifacts']['seed_inventory.json']:
        raise ValueError('Inherited inventory drift/incompleteness')
    base_hash=p.sha(p.BASE)
    history=inventory_values(base);inherited={}
    for record in base['artifacts']:
        p.check_binding(record);inherited[Path(record['path']).resolve()]=record['sha256']
    contexts=[];archives={};seedless_tests={}
    for seal_path in sorted((p.ROOT/'output').glob('*/seal.json')):
        directory=seal_path.parent
        if directory.resolve()==exclude_directory.resolve():continue
        seal=p.load(seal_path);manifest_path=directory/'manifest.json'
        manifest=p.load(manifest_path) if manifest_path.exists() else {}
        contexts.append((directory,seal,manifest))
        for name,expected in seal.get('artifacts',{}).items():
            path=(directory/name).resolve()
            if (not path.is_relative_to(directory.resolve()) or path.suffix not in ('.json','.jsonl','.zip')
                or not any(part.startswith('test_') for part in Path(name).parts) or path.stat().st_size>32):continue
            data=path.read_bytes()
            if data in (b'synthetic-only',b'{partial\n',b'{partial\r\n',b'synthetic interrupted evidence'):
                if p.sha(path)!=expected:raise ValueError('Sealed synthetic negative fixture drift')
                seedless_tests[path]=expected
        if manifest.get('history_contract',{}).get('version')==VERSION and manifest.get('failed_computation_archive'):
            name=manifest['failed_computation_archive'];path=(directory/name).resolve()
            if not path.is_relative_to(directory.resolve()) or name not in seal['artifacts']:
                raise ValueError('Unreviewed archived computation role')
            archives[path]=seal['artifacts'][name]
    records={};found=set()
    for path in p.input_paths(exclude_directory=exclude_directory):
        relative=path.relative_to(p.ROOT).as_posix();actual=p.sha(path)
        record=dict(path=relative,sha256=actual)
        if relative=='docs/final_report_research_log.md':record['prefix_bytes']=path.stat().st_size
        if path.resolve() in seedless_tests:
            if actual!=seedless_tests[path.resolve()]:raise ValueError('Sealed synthetic fixture drift')
            record['metadata']='sealed test-path negative fixture; exact hash/known seedless bytes; no seed-value exemption'
        elif path.resolve() in archives:
            if actual!=archives[path.resolve()]:raise ValueError('Archived failed computation drift')
            record['metadata']='explicitly role-classified failed computation archive; no allocated ownership'
        elif path.resolve() in inherited:
            if actual!=inherited[path.resolve()]:raise ValueError(f'Inherited input drift: {relative}')
            record['metadata']='inherited reviewed binding'
        elif actual==base_hash:record['metadata']='byte-identical inherited inventory copy'
        else:
            p.file_seeds(path,found);record['metadata']='direct retained values; roles not reinterpreted as new origins'
        records[relative]=record
    add_leaf_values(history,found)
    sealed=[]
    for directory,seal,manifest in contexts:
        artifacts=seal.get('artifacts',{})
        # In role-aware plans, archived failed computations are bound evidence,
        # not authoritative reservation sets. Only declared role files qualify.
        if manifest.get('history_contract',{}).get('version')==VERSION:
            targets={manifest['history_file'],manifest['hard_reservations_file']}
        else:targets={n for n in artifacts if Path(n).name in ('history_values.json','hard_reservations.json','seed_inventory.json')}
        for name in sorted(targets):
            path=(directory/name).resolve()
            if not path.is_relative_to(directory.resolve()) or name not in artifacts or p.sha(path)!=artifacts[name]:
                raise ValueError('Authoritative sealed reservation drift')
            values=inventory_values(p.load(path));add_leaf_values(history,values)
            relative=path.relative_to(p.ROOT).as_posix()
            record=dict(path=relative,sha256=artifacts[name],metadata='previously sealed authoritative reservation set retained verbatim')
            records[relative]=record
            sealed.append(dict(path=relative,sha256=artifacts[name],values=len(values)))
    return history,list(records.values()),dict(version=VERSION,history_values=len(history),
        directly_found_values=len(found),sealed_set_inputs=sealed,retained_inputs=len(records),
        historical_rng_arithmetic_projections=0,native_rng_constructors_executed=0,
        compatibility='All old sealed reservation sets and direct current values retained; unsealed failed hypothetical expansions remain archived, not reclassified as owned allocations')
