"""Phase7C-3 metadata/synthetic harness contracts; no multi-seed gameplay.

Only explicit logger/map parity components use existing seed42. All allocation
and execution-harness tests forbid native Rng construction and inject fake envs.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from scripts import card_selection_coverage as coverage
from sts2_env.gym_env import card_coverage_protocol as p
from sts2_env.gym_env.card_coverage_logging import CoverageJournal, PublicTraceAdapter, visible_draws
from sts2_env.gym_env.card_decision_env import CardDecisionFailure
from sts2_env.gym_env.card_selection_observation import SKIP


@pytest.fixture
def no_native(monkeypatch):
    from sts2_env.core.rng import Rng
    monkeypatch.setattr(Rng,'__init__',lambda *_a,**_k:pytest.fail('Native RNG forbidden in metadata/synthetic tests'))


def test_projection_and_policy_rng_are_metadata_only_reproducible(no_native):
    assert p.native_origin(42)==191664964
    a=p.projected(42)
    assert 42 in a and 191664964 in a and a==p.projected(42)
    assert p.policy_seed(123,42)==p.policy_seed(123,42)
    assert p.policy_seed(124,42)!=p.policy_seed(123,42)


@pytest.fixture
def allocation_math(monkeypatch,no_native):
    monkeypatch.setattr(p,'projected',lambda origin:{origin,origin+100000})
    monkeypatch.setattr(p,'native_origin',lambda origin:origin+100000)
    return tuple(range(100,132))


def test_exact_order_roles_and_two_fresh_anchors(allocation_math):
    result=p.allocate(set(),set(),allocation_math,root=50000)
    assert result['clean'] and result['native_constructors_executed']==0
    rows=p.assignments(result)
    assert len(rows)==66 and rows[0]['anchor'] and rows[-1]['anchor']
    assert all(r['role']=='development-only' for r in rows)
    assert [(r['external_origin'],r['behavior']) for r in rows[1:5]]==[(100,'fixed'),(100,'uniform'),(101,'fixed'),(101,'uniform')]
    assert rows==p.assignments(result)
    assert len({r['policy_rng_seed'] for r in rows if r['behavior']=='uniform'})==32


@pytest.mark.parametrize('kind',['history','hard','policy_collision'])
def test_novelty_collisions_stop_without_candidate_replacement(allocation_math,monkeypatch,kind):
    history={100100} if kind=='history' else set()
    hard={100100} if kind=='hard' else set()
    if kind=='policy_collision':monkeypatch.setattr(p,'policy_seed',lambda *_:90000)
    result=p.allocate(history,hard,allocation_math,root=50000)
    assert not result['clean'] and result['collisions']
    assert result['candidate_blocks_checked']==1 and result['replacements']==0
    assert [r['external_origin'] for r in result['origins']]==list(allocation_math)


def test_anchor_cannot_bypass_hard_reservations(allocation_math):
    assert not p.allocate({42,100042},{100042},allocation_math,root=50000)['clean']


def test_bad_origin_count_and_protected_proposal_rejected(allocation_math):
    with pytest.raises(ValueError):p.allocate(set(),set(),allocation_math[:-1])
    with pytest.raises(ValueError):p.allocate(set(),set(),(400000,*allocation_math[1:]))


def test_uniform_legal_sampling_reproducible_and_not_global_rng(no_native):
    mask=np.zeros(17,bool);mask[[0,2,16]]=True
    before=np.random.get_state()
    def sample():
        rng=np.random.default_rng(42)
        return [coverage.select({},mask,'uniform',rng) for _ in range(50)]
    a=sample();assert a==sample() and all(mask[i] and prob==-math.log(3) for i,prob in a)
    after=np.random.get_state()
    assert before[0]==after[0] and np.array_equal(before[1],after[1]) and before[2:]==after[2:]
    with pytest.raises(ValueError):coverage.select({},mask,'uniform')


@pytest.mark.parametrize('size,skip,expected',[(17,True,2),(18,True,16),(18,False,2)])
def test_fixed_priority_preserves_native_indices_and_mandatory_picks(size,skip,expected,no_native):
    public=dict(deck_size=size,candidates=[dict(id='BASH'),dict(id='INFLAME'),dict(id='SHRUG_IT_OFF')])
    mask=np.zeros(17,bool);mask[[0,2]]=True;mask[16]=skip
    assert coverage.select(public,mask,'fixed')==(expected,0.)
    with pytest.raises(ValueError):coverage.select(public,np.zeros(17,bool),'fixed')


def test_streamed_observations_deduplicate_and_round_trip_without_ram_events(tmp_path):
    j=CoverageJournal(tmp_path);obs={'run':[1.,2.],'candidates':[[0.]]}
    for i in range(2):
        j.append('test_observation',observation=obs,observation_sha256=p.digest(obs))
    j.append('test_next',next_observation=obs);j.close()
    events=[json.loads(line) for line in (tmp_path/'events.jsonl').read_text().splitlines()]
    objects=[json.loads(line) for line in (tmp_path/'observations.jsonl').read_text().splitlines()]
    assert len(objects)==1 and objects[0]['value']==obs and objects[0]['sha256']==p.digest(obs)
    assert all(e.get('observation_ref',e.get('next_observation_ref'))==p.digest(obs) for e in events)
    assert not hasattr(j,'events') and len(j.seen)==1
    with pytest.raises(FileExistsError):CoverageJournal(tmp_path)


def test_streaming_storage_failure_propagates(tmp_path):
    j=CoverageJournal(tmp_path);j.close()
    with pytest.raises(ValueError):j.append('failure_is_not_silently_ignored')


def test_draw_hook_forwards_once_after_native_delivery_without_hidden_reads(monkeypatch,no_native):
    from sts2_env.cards.factory import create_card
    from sts2_env.core.enums import CardId
    from sts2_env.core.combat import CombatState
    calls=[]
    def original(combat,card,owner):calls.append((combat,card,owner));return 'original-result'
    monkeypatch.setattr(CombatState,'_apply_card_after_card_drawn_early',original)
    card=create_card(CardId.INFLAME);owner=NS(is_player=True);events=[]
    with visible_draws(events):
        assert CombatState._apply_card_after_card_drawn_early(None,card,owner)=='original-result'
    assert len(calls)==1 and events[0]['id']=='INFLAME' and events[0]['type']=='POWER'
    assert CombatState._apply_card_after_card_drawn_early is original


def test_constructor_guard_rejects_before_forwarding_and_restores(monkeypatch,no_native):
    from sts2_env.core.rng import Rng
    original=Rng.__init__;journal=NS(append=lambda *_a,**_k:None)
    for kwargs in (dict(history={123},hard=set(),anchor=False),dict(history=set(),hard={123},anchor=True)):
        with p.constructor_guard(owners={},owner='synthetic',journal=journal,**kwargs):
            with pytest.raises(ValueError):Rng(123)
        assert Rng.__init__ is original
    with p.constructor_guard(set(),set(),{'123':'other'},'synthetic',journal):
        with pytest.raises(ValueError,match='cross-origin'):Rng(123)


def test_unknown_metadata_parse_fails_closed(tmp_path,no_native):
    path=tmp_path/'bad.json';path.write_text('{')
    with pytest.raises(json.JSONDecodeError):p.file_seeds(path,set())


def test_missing_corrected_gameplay_contract_is_unsupported(no_native):
    from sts2_env.gym_env.card_coverage_logging import check_public_support
    from sts2_env.gym_env.card_selection_observation import CardSelectionUnsupported
    from sts2_env.core.gameplay_revisions import GAMEPLAY_REVISION, CARD_SUPPORT_CONTRACT
    check_public_support(['BURNING_BLOOD','BLOOD_VIAL'],gameplay_revision=GAMEPLAY_REVISION,support_contract=CARD_SUPPORT_CONTRACT)
    with pytest.raises(CardSelectionUnsupported,match='Unverified'):
        check_public_support(['BURNING_BLOOD','PEN_NIB'])


@pytest.fixture
def prepared(tmp_path,monkeypatch,no_native):
    monkeypatch.setattr(p,'extend_history',lambda **_:(set(),[],{'synthetic':True}))
    monkeypatch.setattr(p,'hard_reservations',lambda:set())
    monkeypatch.setattr(p,'input_paths',lambda **_:[])
    source='sts2_env/gym_env/card_coverage_protocol.py'
    monkeypatch.setattr(p,'source_hashes',lambda:{source:p.sha(p.ROOT/source)})
    plan=dict(origins=list(range(100,132)),anchors=[200,201],policy_rng_root=50000,
              authorization_reference='synthetic metadata fixture; no native RNG')
    path=p.prepare(tmp_path/'allocation',approved_plan=plan)
    return path


def test_prepare_verify_recoverable_seal_no_native_or_overwrite(prepared):
    result=p.verify(prepared)
    assert result['verified'] and result['runs']==66 and result['native_constructors_executed']==0
    with pytest.raises(FileExistsError):p.prepare(prepared.parent,approved_plan=p.load(prepared)['approved_plan'])
    manifest=p.load(prepared);manifest['max_native_decisions']=2
    prepared.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='drift'):p.verify(prepared)


def test_resealed_wrong_support_contract_rejected(prepared):
    manifest=p.load(prepared);manifest['support_contract']='old-blanket-gate'
    prepared.write_text(json.dumps(manifest))
    seal=p.load(prepared.parent/'seal.json')
    seal['manifest_sha256']=seal['artifacts']['manifest.json']=p.sha(prepared)
    (prepared.parent/'seal.json').write_text(json.dumps(seal))
    with pytest.raises(ValueError,match='support revision'):p.verify(prepared)


def test_verify_rejects_new_historical_inputs_and_opened_marker(prepared,monkeypatch):
    monkeypatch.setattr(p,'input_paths',lambda **_:[p.ROOT/'docs/new_unreviewed_seed_file.json'])
    with pytest.raises(ValueError,match='New retained'):p.verify(prepared)
    monkeypatch.setattr(p,'input_paths',lambda **_:[])
    p.write(prepared.parent/'coverage_opened.json',{'synthetic':True})
    with pytest.raises(ValueError,match='execution attempt'):p.verify(prepared)


def test_copying_seal_cannot_bypass_canonical_attempt_marker(prepared,tmp_path):
    import shutil
    copied=tmp_path/'copied';shutil.copytree(prepared.parent,copied)
    with pytest.raises(ValueError,match='Canonical allocation'):
        p.verify(copied/'manifest.json')


@pytest.fixture
def fake_execution(tmp_path,monkeypatch,no_native):
    root=tmp_path/'synthetic_allocation';root.mkdir();path=root/'manifest.json'
    allocations=p.allocate(set(),set(),tuple(range(100,132)),50000,anchors=(200,201))
    manifest=dict(assignments=p.assignments(allocations),max_native_decisions=2000,
                  canonical_allocation_directory=str(root.resolve()))
    p.write(path,manifest);p.write(root/'history_values.json',[]);p.write(root/'hard_reservations.json',[])
    p.write(root/'allocation_check.json',{'owner_reservations':{}})
    monkeypatch.setattr(p,'verify',lambda _path:dict(manifest_sha256='synthetic-seal'))
    class FakeEnv:
        def __init__(self,journal,row,error_index):
            self.journal=journal;self.row=row;self.error_index=error_index
            self.run_id=row['assignment_id'];self._native_steps=2;self._card_steps=0
            self.last_info={};self._ended=False;self.native_env=NS(module_owner='')
        def reset(self,seed):
            self.journal.append('run_start',run_id=self.run_id,external_seed=seed)
            self._ended=True
            if self.row['index']==self.error_index:
                self.last_info=dict(outcome='unsupported',error='synthetic')
                self.journal.append('run_end',run_id=self.run_id,outcome='unsupported',terminal_reward=None)
                raise CardDecisionFailure('unsupported',self.last_info)
            self.journal.append('run_end',run_id=self.run_id,outcome='death',terminal_reward=-1.)
            return {},dict(terminal_on_reset=True,outcome='death',floor=1,hp=0,native_decisions=2,card_decisions=0,is_success=False)
        def close(self):self.journal.close()
    def run(output,error_index=-1,**kwargs):
        return coverage.execute(path,output,authorized=True,expected_sha256='synthetic-seal',
            _factory=lambda j,m,row,manifest:FakeEnv(j,row,error_index),_load_model=lambda:object(),_verify_model=lambda m:None,**kwargs)
    return path,run


def test_no_authorization_or_wrong_seal_cannot_open_or_create_output(fake_execution,tmp_path):
    path,_=fake_execution
    with pytest.raises(ValueError,match='authorization'):coverage.execute(path,tmp_path/'no')
    with pytest.raises(ValueError,match='SHA256'):coverage.execute(path,tmp_path/'wrong',authorized=True,expected_sha256='wrong')
    assert not (path.parent/'coverage_opened.json').exists()


def test_stop_first_unsupported_keeps_every_assignment_no_replacement(fake_execution,tmp_path):
    path,run=fake_execution;output=tmp_path/'coverage'
    receipt=run(output,error_index=1)
    rows=p.load(output/'results.json')
    assert receipt['status']=='STOP_FOR_REVIEW' and len(rows)==66
    assert rows[0]['status']=='completed' and rows[1]['status']=='unsupported'
    assert all(r['status']=='not_run' for r in rows[2:])
    assert rows[0]['card_decisions']==0 and rows[0]['terminal_on_reset']
    with pytest.raises(FileExistsError):run(tmp_path/'retry')


def test_storage_failure_stops_before_next_assignment(fake_execution,tmp_path,monkeypatch):
    _,run=fake_execution;original=p.write
    def write(path,value):
        if path.name=='result.json':raise OSError('synthetic storage failure')
        return original(path,value)
    monkeypatch.setattr(p,'write',write)
    output=tmp_path/'storage';receipt=run(output)
    rows=p.load(output/'results.json')
    assert receipt['status']=='STOP_FOR_REVIEW' and rows[0]['status']=='storage_error'
    assert all(r['status']=='not_run' for r in rows[1:])


def test_zero_card_runs_count_without_fabricated_action(fake_execution,tmp_path):
    _,run=fake_execution;receipt=run(tmp_path/'zero')
    assert receipt['status']=='complete' and receipt['completed']==66
    assert receipt['card_decision_attempts']==0 and receipt['native_decisions']==132
    # These injected environments emit no native trace events: the new counters
    # must not fabricate executed actions from the wrapper's synthetic total.
    assert all(value==0 for value in receipt['accounting'].values())
    provenance=p.load(tmp_path/'zero/provenance_after.json')
    assert provenance['synthetic_test_hooks'] and provenance['model_precheck'] and provenance['model_postcheck']
    assert provenance['before']['checkpoint_file_sha256']==provenance['before']['checkpoint_sha256']
    assert provenance['after']['checkpoint_file_sha256']==provenance['before']['checkpoint_file_sha256']
    for relative,expected in p.load(tmp_path/'zero/output_hashes.json').items():
        assert p.sha(tmp_path/'zero'/relative)==expected


def test_public_logging_preserves_seed42_native_state_and_rng(tmp_path):
    from sts2_env.core.enums import RoomType
    from sts2_env.gym_env.act1_env import Act1Env
    from sts2_env.gym_env.boss_prefix import rng_receipt
    from sts2_env.gym_env.shop_event_actions import StrategicDispatchRunEnv,make_shop_event_env
    results=[]
    for observed in (True,False):
        journal=CoverageJournal(tmp_path) if observed else None
        from sts2_env.core.gameplay_revisions import GAMEPLAY_REVISION, CARD_SUPPORT_CONTRACT
        env=PublicTraceAdapter(Act1Env(StrategicDispatchRunEnv()),journal,
            gameplay_revision=GAMEPLAY_REVISION,support_contract=CARD_SUPPORT_CONTRACT) if observed else make_shop_event_env()
        try:
            env.reset(seed=42);env.unwrapped._mgr._enter_room(RoomType.MONSTER)
            result=env.step(0)  # One existing opened fixture end-turn, no full-run sampling.
            results.append((result[0],result[1:4],rng_receipt(env)))
        finally:
            env.close()
            if journal:journal.close()
    assert np.array_equal(results[0][0],results[1][0]) and results[0][1:]==results[1][1:]
    events=[json.loads(line) for line in (tmp_path/'events.jsonl').read_text().splitlines()]
    assert sum(e['kind']=='native_transition' for e in events)==1
    assert any(e['kind']=='combat_entry' for e in events)


def test_native_act1_map_preboss_rest_is_public_fixed_rule():
    from sts2_env.core.enums import MapPointType
    from sts2_env.core.rng import Rng
    from sts2_env.map.generator import generate_act_map
    game_map=generate_act_map(15,Rng(42))
    top=game_map.get_row(game_map.map_length-1)
    assert top and all(point.point_type==MapPointType.REST_SITE and not point.can_be_modified for point in top)
    assert all(game_map.boss_point in point.children for point in top)
