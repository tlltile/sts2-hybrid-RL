"""Role-aware metadata collection, no native reset, RNG or historical replay."""
import json
import pytest
from sts2_env.gym_env import card_role_history as h
from sts2_env.core.rng import Rng


@pytest.fixture(autouse=True)
def no_native(monkeypatch):
    monkeypatch.setattr(Rng,'__init__',lambda *_a,**_k:pytest.fail('No native RNG'))
    monkeypatch.setattr(h.p,'candidate_streams',lambda *_:pytest.fail('Historical values must not be expanded'))
    monkeypatch.setattr(h.p,'native_origin',lambda *_:pytest.fail('Historical RNG values are not run origins'))


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


def test_direct_values_are_leaf_reservations():
    history={10};h.add_leaf_values(history,{123,124,10})
    assert history=={10,123,124}


@pytest.fixture
def inventory(tmp_path,monkeypatch):
    p=h.p;monkeypatch.setattr(p,'ROOT',tmp_path)
    base=tmp_path/'output/base/seed_inventory.json'
    write(base,dict(complete=True,origin_seeds=[10],rng_seeds=[20],learner_seeds=[30],artifacts=[]))
    write(base.parent/'seal.json',dict(artifacts={'seed_inventory.json':p.sha(base)}))
    monkeypatch.setattr(p,'BASE',base)
    source=tmp_path/'new_metadata.json'
    write(source,dict(external_origin=17,native_origin=18,reserved_rng_seeds=[123,124]))
    old=tmp_path/'output/old'
    write(old/'history_values.json',[40,41]);write(old/'hard_reservations.json',[42])
    write(old/'seal.json',dict(artifacts={n:p.sha(old/n) for n in ('history_values.json','hard_reservations.json')}))
    monkeypatch.setattr(p,'input_paths',lambda **_:[source])
    return tmp_path,old,source


def test_all_old_sealed_sets_and_raw_roles_retained_without_expansion(inventory):
    root,old,source=inventory
    values,records,census=h.collect(exclude_directory=root/'output/current')
    assert values=={10,20,30,40,41,42,17,18,123,124}
    assert census['historical_rng_arithmetic_projections']==0
    assert any(r['path']=='output/old/history_values.json' for r in records)


def test_sealed_reservation_drift_fails_closed(inventory):
    root,old,_=inventory;(old/'history_values.json').write_text('[99]')
    with pytest.raises(ValueError,match='sealed reservation drift'):h.collect(exclude_directory=root/'output/current')


def test_explicit_failed_computation_archive_is_not_an_owned_set(inventory,monkeypatch):
    root,old,source=inventory;p=h.p
    write(old/'role_history_values.json',[40,41]);write(old/'role_hard_reservations.json',[42])
    write(old/'history_values.json',[888,889])
    write(old/'manifest.json',dict(history_contract=h.contract(),history_file='role_history_values.json',hard_reservations_file='role_hard_reservations.json',failed_computation_archive='history_values.json'))
    names=('history_values.json','role_history_values.json','role_hard_reservations.json')
    write(old/'seal.json',dict(artifacts={n:p.sha(old/n) for n in names}))
    monkeypatch.setattr(p,'input_paths',lambda **_:[source,old/'history_values.json'])
    values,records,_=h.collect(exclude_directory=root/'output/current')
    assert {40,41,42,123,124}<=values and not {888,889}&values
    assert any('archive' in r['metadata'] for r in records)


def test_unreviewed_sealed_array_shape_rejected():
    with pytest.raises(ValueError):h.inventory_values([123,'124'])
