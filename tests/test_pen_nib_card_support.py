"""Version gate, settled public schema and exact accounting; no fresh coverage."""
import json

import pytest

from tests.test_card_selection_readiness import fake_boundary, native_reward, META
from sts2_env.gym_env.card_coverage_logging import CoverageJournal, PublicTraceAdapter, check_public_support
from sts2_env.gym_env.card_decision_env import TASK_VERSION, CardDecisionFailure
from sts2_env.gym_env.card_selection_observation import SCHEMA_HASH, RELIC_INDEX, read_card_menu, CardSelectionUnsupported
from sts2_env.gym_env import card_coverage_protocol as protocol
from sts2_env.core.gameplay_revisions import GAMEPLAY_REVISION, CARD_SUPPORT_CONTRACT
from sts2_env.relics.uncommon import PenNib


def test_versions_and_fail_closed_support(monkeypatch):
    assert TASK_VERSION=='ironclad-a0-act1-card-decisions-3'
    assert protocol.VERSION=='card-development-coverage-3'
    kw=dict(gameplay_revision=GAMEPLAY_REVISION,support_contract=CARD_SUPPORT_CONTRACT)
    check_public_support(['PEN_NIB'],**kw)
    for bad in ({},dict(kw,gameplay_revision='old'),dict(kw,support_contract='old')):
        with pytest.raises(CardSelectionUnsupported):check_public_support(['PEN_NIB'],**bad)
    monkeypatch.setattr(PenNib,'GAMEPLAY_REVISION','old')
    with pytest.raises(CardSelectionUnsupported):check_public_support(['PEN_NIB'],**kw)


def test_schema_unchanged_and_private_binding_not_exposed(native_reward):
    assert SCHEMA_HASH=='6615eefbbad09712a06eaf8cd16d14c30db7424f8749da58ce1cd3a38929210c'
    p=native_reward.unwrapped._mgr.run_state.player;p.obtain_relic('PEN_NIB')
    relic=next(r for r in p.relic_objects if isinstance(r,PenNib));relic._attacks_played=9
    menu=read_card_menu(native_reward)
    assert sum(v.size for v in menu.observation.values())==2810
    assert menu.observation['relics'][RELIC_INDEX['PEN_NIB']].tolist()==[1,1,9]
    assert '_attack_to_double' not in json.dumps(menu.public)
    relic._attack_to_double=object()
    with pytest.raises(CardSelectionUnsupported,match='Unsettled'):read_card_menu(native_reward)
    relic._attack_to_double=None
    assert read_card_menu(native_reward).context_hash==menu.context_hash


def test_native_fresh_reset_does_not_retain_counter_or_binding(native_reward):
    p=native_reward.unwrapped._mgr.run_state.player;p.obtain_relic('PEN_NIB')
    old=next(r for r in p.relic_objects if isinstance(r,PenNib));old._attacks_played=9
    native_reward.reset(seed=42)
    q=native_reward.unwrapped._mgr.run_state.player
    assert q is not p and 'PEN_NIB' not in q.relics
    q.obtain_relic('PEN_NIB');new=next(r for r in q.relic_objects if isinstance(r,PenNib))
    assert new is not old and new._attacks_played==0 and new._attack_to_double is None


def test_wrapper_acceptance_and_incomplete_macro_credit(fake_boundary):
    env=fake_boundary(('unsupported',));env.reset(seed=42)
    with pytest.raises(CardDecisionFailure):env.step_with_policy(0,META)
    events=env.journal.events
    assert sum(e['kind']=='decision' for e in events)==1
    assert sum(e['kind']=='native_accepted' for e in events)==1
    assert not any(e['kind']=='transition' for e in events)
    assert events[-1]['kind']=='run_end' and events[-1]['terminal_reward'] is None
    assert env.last_info['gameplay_revision']==GAMEPLAY_REVISION
    env.close()


def test_post_native_support_failure_counts_execution_not_acceptance(native_reward,tmp_path):
    j=CoverageJournal(tmp_path)
    adapter=PublicTraceAdapter(native_reward,j,gameplay_revision=GAMEPLAY_REVISION,support_contract=CARD_SUPPORT_CONTRACT)
    def acquire():
        native_reward.unwrapped._mgr.run_state.player.obtain_relic('PEN_NIB')
        adapter.support_contract='old'  # Synthetic post-call declaration failure.
        return None,0.,False,False,{}
    with pytest.raises(CardSelectionUnsupported):adapter._observed_step(acquire,{'action':'synthetic-acquire'})
    assert j.accounting()==dict(native_attempted=1,native_executed=1,native_wrapper_accepted=0,
                               selected_card_actions=0,completed_card_macro_transitions=0)
    j.close()


def test_completed_macro_has_distinct_acceptance_events(fake_boundary):
    env=fake_boundary(('death',));env.reset(seed=42);env.step_with_policy(0,META)
    events=env.journal.events
    assert sum(e['kind']=='decision' for e in events)==1
    assert sum(e['kind']=='transition' for e in events)==1
    assert sum(e['kind']=='native_accepted' for e in events)==2
    env.close()


def test_no_default_seed_plan_or_allocation_created(tmp_path):
    output=tmp_path/'must-not-exist'
    with pytest.raises(ValueError,match='Separately approved'):protocol.prepare(output)
    assert not output.exists()


def test_all_old_allocated_streams_reserved_even_not_run():
    directory=protocol.ROOT/'output/phase7c3_allocation_v3'
    manifest=protocol.load(directory/'manifest.json')
    hard=protocol.hard_reservations()
    assert set(int(k) for k in protocol.load(directory/'allocation_check.json')['owner_reservations']).issubset(hard)
    assert len(manifest['assignments'])==66
    for a in manifest['assignments']:
        assert a['external_origin'] in hard and a['native_origin'] in hard
        if a['policy_rng_seed'] is not None:assert a['policy_rng_seed'] in hard


def test_old_manifest_cannot_verify_or_open_again():
    path=protocol.ROOT/'output/phase7c3_allocation_v3/manifest.json'
    with pytest.raises(ValueError,match='identity mismatch'):protocol.verify(path)


def test_default_math_proposal_is_reserved():
    result=protocol.allocate(set(),protocol.hard_reservations())
    assert not result['clean'] and result['replacements']==0


def test_census_excludes_only_current_new_directory(tmp_path,monkeypatch):
    monkeypatch.setattr(protocol,'ROOT',tmp_path)
    current=tmp_path/'output/current-allocation';other=tmp_path/'output/other-cohort'
    current.mkdir(parents=True);other.mkdir()
    (current/'manifest.json').write_text('{}');(other/'receipt.json').write_text('{}')
    paths=protocol.input_paths(exclude_directory=current)
    assert current/'manifest.json' not in paths and other/'receipt.json' in paths
