"""Metadata-only development allocation/seal; no environment or native RNG execution.

One fixed 32-origin proposal is checked, never searched/replaced on outcomes or
collisions. The inherited retained-history census is extended, not rescanned from
scratch. Known stream projection is supplemented by a run-time constructor guard.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import platform
import sqlite3
import zipfile

import numpy as np

from scripts.prepare_compact_protocol import candidate_streams, read_metadata
from sts2_env.core.rng import Rng, _DotNetCompatRandom, _to_int32, INT_MAX
from sts2_env.gym_env import card_finite_rng_projection as finite
from sts2_env.gym_env.compact_ppo_protocol import named_seed, opened, protected
from sts2_env.relics.pen_nib_contract import PEN_NIB_REFERENCE_SHA256
from sts2_env.core.gameplay_revisions import (
    GAMEPLAY_REVISION, GAMEPLAY_COMPONENTS, CARD_SUPPORT_CONTRACT, PLATING_REFERENCE_SHA256,
    gameplay_revisions_match,
)

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "output/phase6r3_compact_protocol_v2/seed_inventory.json"
VERSION = "card-development-coverage-3"
PROJECTION_VERSION = 'card-manager-prefix-projection-1'
MANAGER_OUTPUTS = 2 * 2000


def manager_projection_contract() -> dict:
    """Conservative budget envelope, not complete constructor prediction.

    Both RunManager combat entry methods draw combat then encounter seeds.
    One entry per dispatched native action and 2000 actions motivate 4000
    manager outputs. Event fights need not advance a map floor. Boss-relic
    shuffling also consumes this generator; event and descendant RNGs do not.
    """
    return dict(version=PROJECTION_VERSION,manager_outputs=MANAGER_OUTPUTS,
                max_native_actions=2000,complete=False,
                limitation='Conservative manager prefix only; state-dependent event/descendant constructors remain runtime guarded.')


def projection_contract() -> dict:
    return dict(version=finite.COMPOSITE_VERSION,manager=manager_projection_contract(),
                event=finite.contract(),manager_outputs=MANAGER_OUTPUTS,max_native_actions=2000,complete=False)


def manager_outputs(native: int) -> set[int]:
    """Pure arithmetic; never constructs native Rng or plays an episode."""
    generator = _DotNetCompatRandom(_to_int32(named_seed(native + 9999)))
    return {int(generator.get_sample_for_large_range() * (INT_MAX + 1))
            for _ in range(MANAGER_OUTPUTS)}


def stream_conflicts(values, history, hard, owners, owner):
    """Reject historical, hard, protected, opened and cross-owner values."""
    return [v for v in sorted(values) if v in history or v in hard or protected(v)
            or opened(v) or (str(v) in owners and owners[str(v)] != owner)]
# Legacy math defaults only; v2 prepare requires an explicit separately approved
# plan and hard-reserves the entire stopped cohort before checking any proposal.
PROPOSED_ORIGINS = tuple(range(1600000, 1600032))
POLICY_RNG_ROOT = 1601000
OWN_SOURCE = {"sts2_env/gym_env/card_coverage_protocol.py", "scripts/card_selection_coverage.py",
              "tests/test_card_coverage.py", "docs/phase7c3_coverage_design.md"}
FORMATS = {".json", ".jsonl", ".csv", ".log", ".txt", ".md", ".py", ".sqlite", ".npz", ".zip"}
# Retained negative parser fixtures, reviewed during Phase7D-3. These are not
# seed inventories: each exact payload is a brace or incomplete seed key, with
# no seed value or numeric data. Keep their
# path/hash in historical_inputs; reject every unreviewed or changed payload.
REVIEWED_EMPTY_NEGATIVE_JSON = {
    f"output/phase7d1_pen_nib_v1/tmp_0{i}/test_unknown_metadata_parse_fa0/bad.json":
        "021fb596db81e6d02bf3d2586ee3981fe519f275c0ac9ca76bbcf2ebb4097d96"
    for i in range(2, 7)
}
REVIEWED_EMPTY_NEGATIVE_JSON["output/phase7d2f_plating_v1/tmp_02/test_unknown_metadata_parse_fa0/bad.json"] = (
    "021fb596db81e6d02bf3d2586ee3981fe519f275c0ac9ca76bbcf2ebb4097d96"
)
REVIEWED_EMPTY_NEGATIVE_JSON.update({
    "output/phase7d3_metadata_checks_v1/tmp_02/test_any_changed_reviewed_fixt1/bad.json":
        "bca4d91b46ad8074b4202ed5f4b1dab35c1aa2272ebcafc687453a60689f7ee7",
    "output/phase7d3_metadata_checks_v1/tmp_02/test_any_changed_reviewed_fixt2/bad.json":
        "a6fb08fda1acb957b6116bd37811a1fe41a01611c0631edbf786d6889a27a55c",
    "output/phase7d3_metadata_checks_v1/tmp_02/test_only_reviewed_one_byte_fi0/output/known/bad.json":
        "021fb596db81e6d02bf3d2586ee3981fe519f275c0ac9ca76bbcf2ebb4097d96",
    "output/phase7d3_metadata_checks_v1/tmp_02/test_unknown_malformed_json_st0/bad.json":
        "021fb596db81e6d02bf3d2586ee3981fe519f275c0ac9ca76bbcf2ebb4097d96",
    "output/phase7d3_metadata_checks_v1/tmp_02/test_unknown_metadata_parse_fa0/bad.json":
        "021fb596db81e6d02bf3d2586ee3981fe519f275c0ac9ca76bbcf2ebb4097d96",
})


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path: Path, value) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def native_origin(external: int) -> int:
    """Declared legacy reset projection only; never calls native Rng/reset."""
    return int(np.random.default_rng(external).integers(0, 2**31))


def projected(external: int) -> set[int]:
    native = native_origin(external)
    return {external, native} | candidate_streams(native) | manager_outputs(native) | finite.finite_values(native)


def policy_seed(root: int, external: int) -> int:
    return int(digest([VERSION, "uniform-legal", root, external])[:8], 16)


def input_paths(*, exclude_directory: Path | None = None) -> list[Path]:
    paths = []
    for directory in ("output", "docs"):
        for p in (ROOT/directory).rglob("*"):
            if not p.is_file() or p.suffix not in FORMATS:
                continue
            relative = p.relative_to(ROOT).as_posix()
            if exclude_directory is not None and p.resolve().is_relative_to(exclude_directory.resolve()):
                continue  # Exact current allocation only, never other new cohorts.
            if relative in OWN_SOURCE or (directory == "output" and p.relative_to(ROOT/"output").parts[0].startswith("phase7c3_")):
                continue
            paths.append(p)
    for directory in ("sts2_env", "scripts"):
        paths.extend(p for p in (ROOT/directory).rglob("*.py") if p.relative_to(ROOT).as_posix() not in OWN_SOURCE)
    return sorted(set(paths))


def check_binding(record: dict) -> None:
    path = Path(record["path"])
    if not path.is_absolute():
        path = ROOT/path
    if "prefix_bytes" in record:
        with path.open("rb") as stream:
            actual = hashlib.sha256(stream.read(record["prefix_bytes"])).hexdigest()
    else:
        actual = sha(path)
    if actual != record["sha256"]:
        raise ValueError(f"Historical input drift: {path}")


def reviewed_empty_negative_json(path: Path) -> bool:
    try:
        relative = path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return False
    expected = REVIEWED_EMPTY_NEGATIVE_JSON.get(relative)
    if expected is None:
        return False
    if path.read_bytes() not in (b'{', b'{\n', b'{"seed":') or sha(path) != expected:
        raise ValueError(f'Reviewed negative metadata fixture changed: {path}')
    return True


def reviewed_seedless_parser_fixture(path: Path) -> bool:
    # Exact retained unit-test payloads, reviewed as containing no seed data.
    # This exempts no seed value: changed bytes or any unreviewed path still fail.
    repository=Path(__file__).resolve().parents[2]
    try:relative=path.resolve().relative_to(repository).as_posix()
    except ValueError:return False
    fixtures=repository/'sts2_env/gym_env/schemas/reviewed_seedless_parser_fixtures_v1.json'
    if sha(fixtures)!='9b0d266519a22d09ad8220438deb74318059f8240ec0512afcb35058896b231b':
        raise ValueError('Reviewed seedless fixture catalogue drift')
    expected=load(fixtures).get(relative)
    if expected is not None:
        if sha(path)!=expected or path.read_bytes() not in (b'synthetic-only',b'{partial\n',b'{partial\r\n',b'synthetic interrupted evidence'):
            raise ValueError('Reviewed seedless parser fixture changed')
        return True
    return False


def file_seeds(path: Path, values: set[int]) -> None:
    """Read retained seed metadata, without model unpickling or native constructors."""
    if reviewed_seedless_parser_fixture(path):return
    if reviewed_empty_negative_json(path):
        return  # Reviewed exact seedless payload has no integers/seed values.
    if path.suffix == ".sqlite":
        with sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True) as db:
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "rng" in tables:
                values.update(int(r[0]) for r in db.execute("SELECT seed FROM rng"))
    elif path.suffix == ".npz":
        from scripts.prepare_compact_protocol import seed_fields, SEED_KEY
        with np.load(path, allow_pickle=False) as data:
            for key in data.files:
                if SEED_KEY.search(key):
                    seed_fields(data[key].tolist(), values, active=True)
    elif path.suffix == ".zip":
        if not zipfile.is_zipfile(path):
            # Unreviewed new binary payloads must stop, not disappear from census.
            raise ValueError(f"Unreviewed new non-ZIP artifact: {path}")
        with zipfile.ZipFile(path) as archive:
            for member in archive.namelist():
                suffix = Path(member).suffix
                if member == "data" or suffix in FORMATS-{'.zip', '.npz', '.sqlite'}:
                    with archive.open(member) as raw:
                        read_metadata(io.TextIOWrapper(raw, encoding="utf-8-sig"), '.json' if member == 'data' else suffix, values)
    else:
        with path.open('rb') as stream:
            encoding = 'utf-16' if stream.read(2) in (b'\xff\xfe', b'\xfe\xff') else 'utf-8-sig'
        with path.open(encoding=encoding) as stream:
            read_metadata(stream, path.suffix, values)


def extend_history(*, exclude_directory: Path | None = None) -> tuple[set[int], list[dict], dict]:
    base = load(BASE)
    if not base.get("complete"):
        raise ValueError("Inherited reviewed inventory is incomplete")
    base_hash = sha(BASE)
    expected = load(BASE.parent/'seal.json')['artifacts']['seed_inventory.json']
    if base_hash != expected:
        raise ValueError("Authoritative inherited inventory changed")
    history = set(base['origin_seeds']) | set(base['rng_seeds']) | set(base['learner_seeds'])
    bound = {}
    for record in base['artifacts']:
        check_binding(record)
        bound[Path(record['path']).resolve()] = record['sha256']
    records, found = [], set()
    for path in input_paths(exclude_directory=exclude_directory):
        relative = path.relative_to(ROOT).as_posix()
        actual = sha(path)
        record = dict(path=relative, sha256=actual)
        if relative == 'docs/final_report_research_log.md':
            record['prefix_bytes'] = path.stat().st_size
        if path.resolve() in bound:
            if actual != bound[path.resolve()]:
                raise ValueError(f"Inherited input drift: {path}")
            record['metadata'] = 'inherited reviewed binding'
        elif actual == base_hash:
            record['metadata'] = 'byte-identical inherited inventory copy'
        else:
            file_seeds(path, found)
            record['metadata'] = ('reviewed seedless invalid-JSON parser-test fixture; exact bytes/hash; zero seed data'
                                  if reviewed_empty_negative_json(path) else 'incremental retained seed metadata')
        records.append(record)
    # Expand only incremental values not already covered by inherited projection.
    new = found-history
    for value in new:
        history.add(value)
        history.update(candidate_streams(value))
        if not protected(value) and not opened(value):
            mapped = native_origin(value)
            history.add(mapped)
            history.update(candidate_streams(mapped))
    return history, records, dict(base_path=str(BASE.relative_to(ROOT)), base_sha256=base_hash,
        inherited_files=len(base['artifacts']), incremental_values=len(new), retained_inputs=len(records),
        coverage='Inherited reviewed census plus incremental retained output/docs/source seed metadata; mentions conservatively reserved. No deleted/external/opaque tensor seed reconstruction or universal later-stream proof.',
        exclusions='Legacy phase7c3_* bulk metadata (all allocated/runtime streams separately hard-reserved), exact current allocation directory and exact OWN_SOURCE entries; not other new cohorts.',
        native_constructors_executed=0)


def hard_reservations() -> set[int]:
    """Protected/opened IDs plus all Phase6R reserved/actual streams, even for anchors."""
    from sts2_env.gym_env.compact_ppo_protocol import OPENED
    hard = set(range(400000, 400100))
    for a,b in OPENED:
        hard.update(range(a,b+1))
    config = load(ROOT/'output/phase6r3_compact_protocol_v2/protocol.json')
    for split in config['splits'].values():
        for origin in split['origins']:
            hard.update(candidate_streams(origin))
    for root in config['roots']:
        hard.update(range(root['learner_seed'], root['learner_seed']+config['ppo']['n_envs']))
        hard.add(root['schedule_seed'])
    hard.add(config['random_seed'])
    for path in (ROOT/'output/phase6r4_compact_main_v1/rng_registry.sqlite',
                 ROOT/'output/phase6r6_independent_final_v1/rng_registry.sqlite',
                 ROOT/'output/phase6r3_compact_protocol_v2/declared_rng_registry.sqlite'):
        file_seeds(path, hard)
    # Every old allocation is reserved, including all not-run origins and policy
    # streams. Never infer availability from the stopped result prefix.
    old = ROOT/'output/phase7c3_allocation_v3'
    seal = load(old/'seal.json')
    if sha(old/'manifest.json') != seal['manifest_sha256']:
        raise ValueError('Stopped Phase7C-3 manifest drift')
    hard.update(int(k) for k in load(old/'allocation_check.json')['owner_reservations'])
    hard.update(int(k) for k in load(ROOT/'output/phase7c3_coverage_v1/runtime_rng_registry.json'))
    # All opened7E3 allocations, including unused learner/validation streams and
    # actual later constructors, are permanently retired for fresh training.
    from sts2_env.gym_env.card_ppo_reservations import stopped_card_pilot, second_stopped_values, stopped_reliability, passed_reliability
    hard.update(stopped_card_pilot(ROOT)['reservation_values'])
    hard.update(second_stopped_values(ROOT))
    hard.update(stopped_reliability(ROOT)['reservation_values'])
    hard.update(passed_reliability(ROOT)['reservation_values'])
    return hard


def allocate(history: set[int], hard: set[int], origins=PROPOSED_ORIGINS, root=POLICY_RNG_ROOT,
             *, anchors=(42,42)) -> dict:
    if len(origins) != 32 or len(set(origins)) != 32:
        raise ValueError("Exactly32 distinct prospective origins required")
    owners, allocations, collisions = {}, [], []
    def reserve(values, owner, fresh=True):
        for value in values:
            if value in hard or protected(value) or opened(value) or (fresh and value in history):
                collisions.append(dict(owner=owner, value=value, reason='historical/protected/reserved/opened'))
            if value in owners and owners[value] != owner:
                collisions.append(dict(owner=owner, value=value, reason='cross-origin/policy collision', other=owners[value]))
            owners[value] = owner
    if len(anchors) != 2 or any(type(a) is not int or a < 0 or protected(a) or opened(a) for a in anchors):
        raise ValueError('Two explicit nonprotected anchor origins required')
    for anchor in anchors:
        reserve(projected(anchor), f'anchor:{anchor}')
    reserve({root}, 'policy_rng_root')
    for external in origins:
        if type(external) is not int or external < 0 or protected(external) or opened(external):
            raise ValueError('Invalid/protected candidate; no constructor projection allowed')
        seeds = projected(external)
        child = policy_seed(root, external)
        reserve(seeds, f'origin:{external}')
        reserve({child}, f'policy:{external}')
        allocations.append(dict(external_origin=external, native_origin=native_origin(external),
                                projected_streams=sorted(seeds), policy_rng_seed=child))
    return dict(clean=not collisions, collisions=collisions, origins=allocations,
                policy_rng_root=root, anchor_origins=list(anchors), owner_reservations={str(k):v for k,v in owners.items()},
                native_constructors_executed=0, candidate_blocks_checked=1, replacements=0)


def assignments(allocations: dict) -> list[dict]:
    anchors = allocations['anchor_origins']
    pairs = [(anchors[0],'fixed',None,True)]
    for row in allocations['origins']:
        pairs += [(row['external_origin'],'fixed',None,False),
                  (row['external_origin'],'uniform',row['policy_rng_seed'],False)]
    pairs.append((anchors[1],'fixed',None,True))
    return [dict(index=i, assignment_id=f'a{i:03}', external_origin=origin, native_origin=native_origin(origin),
                 behavior=behavior, policy_rng_seed=rng, anchor=anchor, role='development-only')
            for i,(origin,behavior,rng,anchor) in enumerate(pairs)]


def source_hashes() -> dict:
    paths = [p for directory in ('sts2_env','scripts') for p in (ROOT/directory).rglob('*')
             if p.is_file() and p.suffix in ('.py','.json')]
    paths += [ROOT/p for p in ('decompiled/MegaCrit.Sts2.Core.Models.Relics/PenNib.cs',
        'decompiled/MegaCrit.Sts2.Core.Models.Powers/PlatingPower.cs',
        'decompiled/MegaCrit.Sts2.Core.Models.Monsters/Wriggler.cs',
        'decompiled/MegaCrit.Sts2.Core.Models.Events/DenseVegetation.cs',
        'decompiled/MegaCrit.Sts2.Core.Models.Encounters/DenseVegetationEventEncounter.cs','tests/test_plating_lifecycle.py',
        'tests/test_card_coverage_metadata.py',
        'tests/test_card_coverage.py','tests/test_pen_nib_source_binding.py',
        'tests/test_fresh_card_ppo_reservations.py','tests/test_card_ppo_matched_protocol.py',
        'tests/test_dense_vegetation_rng_diagnostics.py','tests/test_card_later_projection_diagnostics.py',
        'tests/test_card_finite_identity_and_refs.py','tests/test_card_role_history.py','tests/test_card_ppo.py','tests/test_card_training_g1.py',
        'tests/test_pen_nib_card_support.py','tests/test_card_selection_readiness.py',
        'tests/test_relic_uncommon_turn_counter_block_hooks_parity.py',
        'pyproject.toml','uv.lock','AGENTS.md','CONTRIBUTING.md')]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(paths)}


def runtime() -> dict:
    return dict(python=platform.python_version(), platform=platform.platform(),
        packages={name:importlib.metadata.version(name) for name in ('numpy','torch','gymnasium','stable-baselines3','sb3-contrib')})


def prepare(output: Path, *, approved_plan: dict | None = None) -> Path:
    from sts2_env.gym_env.card_selection_controller import controller_provenance, CHECKPOINT, CHECKPOINT_SHA256
    from sts2_env.gym_env.card_selection_observation import SCHEMA_HASH, MANIFEST
    from sts2_env.gym_env.card_decision_env import TASK_VERSION
    if approved_plan is None or not approved_plan.get('authorization_reference'):
        raise ValueError('Separately approved fresh allocation plan required; no Phase7C-3 defaults/reuse')
    if sha(ROOT/'decompiled/MegaCrit.Sts2.Core.Models.Relics/PenNib.cs') != PEN_NIB_REFERENCE_SHA256:
        raise ValueError('Pen Nib reference source drift')
    if sha(ROOT/'decompiled/MegaCrit.Sts2.Core.Models.Powers/PlatingPower.cs') != PLATING_REFERENCE_SHA256 or not gameplay_revisions_match():
        raise ValueError('Plating reference/registered gameplay drift')
    origins=tuple(approved_plan['origins']);anchors=tuple(approved_plan['anchors'])
    root=approved_plan['policy_rng_root']
    if type(root) is not int or root < 0:
        raise ValueError('Explicit nonnegative policy RNG root required')
    output.mkdir(parents=True, exist_ok=False)
    try:
        history, inputs, census = extend_history(exclude_directory=output)
        hard = hard_reservations()
        allocation = allocate(history, hard, origins, root, anchors=anchors)
        write(output/'allocation_check.json', allocation)
        write(output/'census.json', census)
        if not allocation['clean']:
            raise ValueError('Fixed candidate proposal collides; STOP, no replacement search')
        if sha(CHECKPOINT) != CHECKPOINT_SHA256:
            raise ValueError('Pinned checkpoint changed')
        write(output/'history_values.json', sorted(history))
        write(output/'historical_inputs.json', inputs)
        write(output/'hard_reservations.json', sorted(hard))
        sources = source_hashes()
        write(output/'source_manifest.json', sources)
        with zipfile.ZipFile(output/'source_snapshot.zip','x',compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sources:
                archive.write(ROOT/path,path)
        manifest = dict(version=VERSION, role='development-only', assignments=assignments(allocation),
            allocation_projection=projection_contract(),
            preparation_revision='phase7d3-reviewed-negative-metadata-fixtures-v1', approved_plan=approved_plan,
            task_version=TASK_VERSION, gameplay_revision=GAMEPLAY_REVISION, gameplay_components=GAMEPLAY_COMPONENTS,
            plating_reference_sha256=PLATING_REFERENCE_SHA256,
            pen_nib_reference_sha256=PEN_NIB_REFERENCE_SHA256, anchor_origins=list(anchors),
            canonical_allocation_directory=str(output.resolve()),
            support_contract=CARD_SUPPORT_CONTRACT,
            fresh_origins=len(allocation['origins']), policy_rng_root=allocation['policy_rng_root'],
            max_runs=66, max_native_decisions=2000, max_total_native_decisions=132000,
            reward='unchanged sparse terminal Act1 +1/-1, intermediate0; no learning',
            controllers=controller_provenance(), observation_schema_sha256=SCHEMA_HASH, observation_manifest=MANIFEST,
            order='approved anchor0; approved origin order, fixed then uniform; approved anchor1',
            on_error='stop on first unsupported/native/storage error; no retry/replacement; retain all assignments',
            known_stream_limit='Static projections do not reconstruct every later native constructor; runtime guard checks each actual constructor.',
            runtime=runtime(), actual_coverage_runs=0, allocations=allocation['origins'])
        write(output/'manifest.json', manifest)
        artifacts = {p.name:sha(p) for p in output.iterdir() if p.is_file()}
        write(output/'seal.json', dict(manifest_sha256=sha(output/'manifest.json'), artifacts=artifacts,
                                     native_constructors_executed=0, coverage_executed=False))
        return output/'manifest.json'
    except Exception as error:
        write(output/'preparation_failed.json', dict(error=repr(error), coverage_executed=False))
        raise


def verify(path: Path) -> dict:
    directory = path.parent
    seal = load(directory/'seal.json')
    for name, expected in seal['artifacts'].items():
        if sha(directory/name) != expected:
            raise ValueError(f'Allocation artifact drift: {name}')
    manifest = load(path)
    if manifest.get('allocation_projection') != projection_contract():
        raise ValueError('Card allocation projection contract mismatch; fresh seal required')
    if sha(path) != seal['manifest_sha256'] or manifest['version'] != VERSION or manifest['role'] != 'development-only':
        raise ValueError('Manifest identity mismatch')
    from sts2_env.gym_env.card_decision_env import TASK_VERSION
    if (manifest.get('task_version') != TASK_VERSION
            or manifest.get('gameplay_revision') != GAMEPLAY_REVISION
            or manifest.get('gameplay_components') != list(GAMEPLAY_COMPONENTS)
            or manifest.get('support_contract') != CARD_SUPPORT_CONTRACT
            or manifest.get('pen_nib_reference_sha256') != PEN_NIB_REFERENCE_SHA256
            or manifest.get('plating_reference_sha256') != PLATING_REFERENCE_SHA256
            or not gameplay_revisions_match()):
        raise ValueError('Unverified gameplay/task/support revision')
    if sha(ROOT/'decompiled/MegaCrit.Sts2.Core.Models.Relics/PenNib.cs') != PEN_NIB_REFERENCE_SHA256:
        raise ValueError('Pen Nib reference source drift')
    if sha(ROOT/'decompiled/MegaCrit.Sts2.Core.Models.Powers/PlatingPower.cs') != PLATING_REFERENCE_SHA256:
        raise ValueError('Plating reference source drift')
    if path.parent.resolve() != Path(manifest['canonical_allocation_directory']).resolve():
        raise ValueError('Canonical allocation path mismatch; copied allocations cannot open another attempt')
    for record in load(directory/'historical_inputs.json'):
        check_binding(record)
    bound_paths = {record['path'] for record in load(directory/'historical_inputs.json')}
    added = {p.relative_to(ROOT).as_posix() for p in input_paths(exclude_directory=directory)}-bound_paths
    if added:
        raise ValueError(f'New retained seed-bearing inputs require review: {sorted(added)[:10]}')
    if source_hashes() != load(directory/'source_manifest.json') or runtime() != manifest['runtime']:
        raise ValueError('Source/runtime drift')
    with zipfile.ZipFile(directory/'source_snapshot.zip') as archive:
        sources = load(directory/'source_manifest.json')
        if set(archive.namelist()) != set(sources) or any(hashlib.sha256(archive.read(p)).hexdigest()!=h for p,h in sources.items()):
            raise ValueError('Recoverable source archive mismatch')
    history, hard = set(load(directory/'history_values.json')), set(load(directory/'hard_reservations.json'))
    if not hard_reservations().issubset(hard):
        raise ValueError('Missing protected/stopped-cohort reservations')
    plan=manifest['approved_plan']
    if (not plan.get('authorization_reference') or list(plan['origins']) != [r['external_origin'] for r in manifest['allocations']]
            or plan['anchors'] != manifest['anchor_origins'] or plan['policy_rng_root'] != manifest['policy_rng_root']):
        raise ValueError('Approved fresh scope mismatch')
    allocation = allocate(history, hard, tuple(r['external_origin'] for r in manifest['allocations']), manifest['policy_rng_root'],
                          anchors=tuple(manifest['anchor_origins']))
    if not allocation['clean'] or allocation['origins'] != manifest['allocations'] or assignments(allocation) != manifest['assignments']:
        raise ValueError('Allocation/order/stream verification failed')
    if (directory/'coverage_opened.json').exists():
        raise ValueError('This development coverage allocation already has an execution attempt')
    return dict(verified=True, manifest_sha256=sha(path), runs=66, coverage_executed=False,
                native_constructors_executed=0, historical_inputs=len(bound_paths))


@contextmanager
def constructor_guard(history: set[int], hard: set[int], owners: dict, owner: str, journal, *, anchor=False):
    """Serial observational guard: no argument/draw changes, no counter restoration."""
    original = Rng.__init__
    def guarded(instance, seed=0, name=None, counter=0):
        effective = named_seed(seed,name)
        if counter != 0 or effective in hard or protected(effective) or opened(effective) or (not anchor and effective in history):
            journal.append('rng_constructor_rejected',effective_seed=effective,supplied_seed=int(seed),name=name,
                counter=counter,owner=owner,reason='historical/protected/reserved/counter',
                historical=effective in history,hard_reserved=effective in hard,
                protected=protected(effective),opened=opened(effective))
            raise ValueError('Historical/protected/reserved native RNG constructor')
        previous = owners.get(str(effective))
        if previous is not None and previous != owner:
            journal.append('rng_constructor_rejected',effective_seed=effective,supplied_seed=int(seed),name=name,
                counter=counter,owner=owner,previous_owner=previous,reason='cross-owner')
            raise ValueError('Runtime cross-origin/policy RNG collision')
        owners[str(effective)] = owner
        journal.append('rng_constructor', effective_seed=effective, supplied_seed=int(seed), name=name,
                       owner=owner, historical_anchor_exception=bool(anchor))
        original(instance,seed,name,counter)
    Rng.__init__ = guarded
    try:
        yield
    finally:
        Rng.__init__ = original
