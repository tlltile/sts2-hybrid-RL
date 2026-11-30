"""Finite constructor/receipt references: synthetic numbers, no native gameplay."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from sts2_env.core.rng import Rng,deterministic_hash_code
from sts2_env.gym_env import card_finite_rng_projection as f
from sts2_env.gym_env import card_coverage_protocol as p
from sts2_env.gym_env.card_reliability_error_refs import evidence_reference,VERSION


@pytest.fixture(autouse=True)
def no_native(monkeypatch):
    monkeypatch.setattr(Rng,'__init__',lambda *_a,**_k:pytest.fail('No native RNG construction'))


def catalog_fixture():
    table=json.loads(f.TABLE.read_text(encoding='utf-8'))
    sources={n:(f.ROOT/n).read_bytes().decode('utf-8-sig') for n in table['source_sha256']}
    table['source_sha256']={n:f.digest(s.encode()) for n,s in sources.items()}
    return table,sources


def test_all_source_bound_identities_and_actual_flags():
    assert len(f.identities())==68
    t,s=catalog_fixture();f.validate_catalog(t,s)
    e={e['registry_id']:e for e in t['events']}
    assert e['TheLegendsWereTrue']['canonical_entry']=='THE_LEGENDS_WERE_TRUE'
    assert e['TheLegendsWereTrue']['entry_hash']==2008071415
    assert e['TabletOfTruth']['entry_hash']==1990547960
    assert not e['TheLegendsWereTrue']['is_shared'] and e['TheLegendsWereTrue']['player_offset']==1
    assert any(e['is_shared'] and e['player_offset']==0 for e in t['events'])
    assert f.contract()['registry_sha256']==f.TABLE_SHA256


@pytest.mark.parametrize('base',[-2147483648,-10,0,2147483647,4294967295])
@pytest.mark.parametrize('shared',[False,True])
def test_signed_unsigned_event_math(base,shared):
    entry='SYNTHETIC_EVENT'
    assert f.event_seed(base,entry,shared)==(base+(0 if shared else 1)+deterministic_hash_code(entry))&0xffffffff
    assert 0<=f.event_seed(base,entry,shared)<2**32


def test_unknown_player_and_shared_types_fail_closed():
    with pytest.raises(ValueError):f.event_seed(0,'X',False,player_id=2)
    with pytest.raises(ValueError):f.event_seed(0,'X',1)


@pytest.mark.parametrize('kind',['new','missing','entry','shared','override','dynamic','player','source'])
def test_registry_or_source_drift_is_rejected(kind):
    t,s=catalog_fixture();path='sts2_env/events/act1.py'
    if kind=='new':s[path]+='\nclass NewEvent(EventModel):\n event_id="NewEvent"\nregister_event(NewEvent())\n'
    if kind=='missing':s[path]=s[path].replace('register_event(BrainLeech())','')
    if kind=='entry':t['events'][0]['canonical_entry']='CHANGED'
    if kind=='shared':t['events'][0]['is_shared']=not t['events'][0]['is_shared']
    if kind=='override':s[path]=s[path].replace('class BrainLeech(EventModel):','class BrainLeech(EventModel):\n    def create_event_rng(self, state): return None')
    if kind=='dynamic':s[path]=s[path].replace('event_id = "BrainLeech"','event_id = str("BrainLeech")')
    if kind=='player':t['solo_player_id']=2
    if kind=='source':s[path]+='\n# unreviewed drift\n'
    # Structural failures remain rejected even when a fixture updates its file
    # fingerprints. Production also pins the entire table file digest.
    if kind!='source':t['source_sha256']={n:f.digest(v.encode()) for n,v in s.items()}
    with pytest.raises(ValueError):f.validate_catalog(t,s)


def test_table_digest_drift_rejected(tmp_path,monkeypatch):
    path=tmp_path/'table.json';path.write_text('{}');monkeypatch.setattr(f,'TABLE',path)
    with pytest.raises(ValueError,match='table digest'):f.identities()


def test_fur_coat_and_spoils_map_finite_values():
    # Synthetic native value only, with no reset/projection of a run trajectory.
    native=123;base=deterministic_hash_code(str(native));values=f.finite_values(native)
    assert (base+1+deterministic_hash_code('FurCoat'))&0xffffffff in values
    assert (base+deterministic_hash_code('spoils_map'))&0xffffffff in values
    assert len(values)==70


@pytest.mark.parametrize('reverse',[False,True])
def test_joint_cross_family_conflicts_in_both_directions(monkeypatch,reverse):
    monkeypatch.setattr(p,'native_origin',lambda n:n)
    monkeypatch.setattr(p,'candidate_streams',lambda n:{n+100})
    monkeypatch.setattr(p,'manager_outputs',lambda n:({900} if n==1 else {901}) if not reverse else ({901} if n==1 else {900}))
    monkeypatch.setattr(f,'finite_values',lambda n:({902} if n==1 else {900}) if not reverse else ({900} if n==1 else {902}))
    old=p.projected(1);owners={str(v):'origin:1' for v in old}
    assert 900 in p.stream_conflicts(p.projected(2),set(),set(),owners,'origin:2')
    assert not p.stream_conflicts(old,set(),set(),owners,'origin:1')
    assert len(p.projected(1))==len(set(p.projected(1)))


def test_same_origin_cross_family_value_is_deduplicated(monkeypatch):
    monkeypatch.setattr(p,'native_origin',lambda n:n)
    monkeypatch.setattr(p,'candidate_streams',lambda n:{50})
    monkeypatch.setattr(p,'manager_outputs',lambda n:{900})
    monkeypatch.setattr(f,'finite_values',lambda n:{900})
    values=p.projected(1)
    assert values=={1,50,900}
    assert not p.stream_conflicts(values,set(),set(),{str(v):'origin:1' for v in values},'origin:1')


@pytest.mark.parametrize('kind',['history','hard','protected','opened','owner'])
def test_finite_values_obey_all_restrictions(monkeypatch,kind):
    history={123} if kind=='history' else set();hard={123} if kind=='hard' else set()
    owners={'123':'other'} if kind=='owner' else {}
    if kind=='protected':monkeypatch.setattr(p,'protected',lambda n:n==123)
    if kind=='opened':monkeypatch.setattr(p,'opened',lambda n:n==123)
    assert p.stream_conflicts({123},history,hard,owners,'own')==[123]


def test_full_stopped_qualification_is_retired():
    from sts2_env.gym_env.card_ppo_reservations import stopped_reliability
    r=stopped_reliability(p.ROOT)
    original=p.load(p.ROOT/'output/phase7f7_reliability_protocol_v1/owner_reservations.json')
    actual=p.load(p.ROOT/'output/phase7f7_reliability_v1/runtime_rng_registry.json')
    assert r['assignment_count']==256 and r['unattempted']==147
    assert len(r['retired_assignment_ids'])==256
    assert set(r['reservation_values'])==set(map(int,original))|set(map(int,actual))
    assert r['runtime_owner_values']==1029927 and r['output_hashes_verified']==330


def test_hard_gate_includes_every_stopped_qualification_value():
    from sts2_env.gym_env.card_ppo_reservations import stopped_reliability
    assert set(stopped_reliability(p.ROOT)['reservation_values']).issubset(p.hard_reservations())


def test_composite_retains_manager_contract_and_old_plan_rejected():
    assert p.MANAGER_OUTPUTS==4000
    c=p.projection_contract()
    assert c['version']=='card-finite-identity-projection-1'
    assert c['manager']['version']=='card-manager-prefix-projection-1'
    assert c['event']['version']=='card-event-identity-projection-1'
    from sts2_env.gym_env.card_ppo_schedule import verify_schedule
    with pytest.raises(ValueError,match='projection contract'):
        verify_schedule({'allocation_projection':p.manager_projection_contract()},None,set(),set(),{})


@pytest.mark.parametrize('phase',['MAP_CHOICE','EVENT'])
def test_closed_error_references_without_duplicate_records(tmp_path,phase):
    case=tmp_path/'case';case.mkdir()
    records=[dict(kind='rng_constructor_rejected',run_id='synthetic',effective_seed=123,reason='cross-owner'),
             dict(kind='native_step_error',run_id='synthetic',phase=phase,diagnostic=dict(native_errors=[dict(traceback='original synthetic traceback')]))]
    path=case/'events.jsonl';path.write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf-8')
    (case/'receipt.json').write_text('{}')
    before=path.read_bytes();r=evidence_reference(tmp_path,case,dict(assignment_id='case'))
    assert r['version']==VERSION and r['run_id']=='synthetic'
    assert r['events']['path']=='case/events.jsonl' and r['events']['sha256']==hashlib.sha256(before).hexdigest()
    assert r['case_receipt']['path']=='case/receipt.json'
    assert len(r['error_records'])==len(r['constructor_rejections'])==1
    assert r['error_records'][0]['line']==2 and r['constructor_rejections'][0]['line']==1
    assert r['error_records'][0]['original_traceback_available']
    assert r['error_records'][0]['sha256']==hashlib.sha256(json.dumps(records[1],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert path.read_bytes()==before and not r['missing_evidence']


def test_missing_evidence_is_explicit(tmp_path):
    case=tmp_path/'case';case.mkdir()
    r=evidence_reference(tmp_path,case,dict(assignment_id='case'))
    assert r['events'] is r['case_receipt'] is None
    assert r['missing_evidence'] and not r['error_records']
    (case/'events.jsonl').write_text('{partial\n')
    assert 'journal_parse_error_line:1' in evidence_reference(tmp_path,case,dict(assignment_id='case'))['missing_evidence']
    assert 'no_valid_case_directory' in evidence_reference(tmp_path,tmp_path.parent,dict(assignment_id='bad'))['missing_evidence']


def test_damaged_diagnostic_shape_does_not_mask_failure(tmp_path):
    case=tmp_path/'case';case.mkdir()
    (case/'events.jsonl').write_text('null\n'+json.dumps(dict(kind='native_step_error',diagnostic=None))+'\n')
    r=evidence_reference(tmp_path,case,dict(assignment_id='case'))
    assert 'journal_nonobject_line:1' in r['missing_evidence']
    assert not r['error_records'][0]['original_traceback_available']
