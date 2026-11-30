"""Focused Phase7B contracts; seed42 components only, no full-run evaluation.

Synthetic backends test routing/credit without gameplay. Native fixtures test
actual reward transactions and bounded historical V1 inference, not performance.
"""
from __future__ import annotations

import copy
from dataclasses import replace
import json
from types import SimpleNamespace as NS

import gymnasium as gym
import numpy as np
import pytest

from sts2_env.cards.factory import create_card
from sts2_env.core.enums import CardId, RoomType
from sts2_env.gym_env.card_decision_env import CardDecisionEnv, CardDecisionFailure, check_seed
from sts2_env.gym_env.card_policy_records import CardPolicyJournal, PolicyMetadata, training_records
from sts2_env.gym_env.card_selection_observation import (
    CARD_INDEX, MAX_OFFERS, RELIC_INDEX, SCHEMA_HASH, SKIP, CardMenu, CardSelectionUnsupported,
    canonical, empty_observation, encode_public, observation_hash, ordinary_reward, read_card_menu,
)
from sts2_env.gym_env.shop_event_actions import MenuToken, make_shop_event_env
from sts2_env.gym_env.state_aware_shop_event import UnsupportedStrategicState
from sts2_env.run.reward_objects import CardReward, RewardsSet


def public_fixture():
    def card(identity="BASH", upgraded=False):
        return dict(id=identity, upgraded=upgraded, cost=2, star_cost=0, damage=8, block=0,
                    type="ATTACK", rarity="BASIC", enchantments={})
    return dict(hp=60, max_hp=80, gold=99, act_index=0, total_floor=3, act_floor=3, ascension=0,
                deck_size=2, relic_count=1, held_potions=0,
                deck=[card(), card(upgraded=True)], relics=[dict(id="BURNING_BLOOD", counter=None)],
                candidates=[card(), card("SHRUG_IT_OFF")])


def test_public_observation_identity_upgrades_candidates_and_padding():
    p=public_fixture(); obs=encode_public(p)
    assert obs["deck"][CARD_INDEX["BASH"]].tolist()==[1,1,0]
    assert obs["relics"][RELIC_INDEX["BURNING_BLOOD"]].tolist()==[1,0,0]
    assert obs["candidates"][1,1]==CARD_INDEX["SHRUG_IT_OFF"]+1
    assert not obs["candidates"][2:].any() and obs["run"][4]==3


def test_encoder_ignores_hidden_channels_and_is_pure():
    class Unreadable:
        def __getattribute__(self, name): raise AssertionError("Hidden state read")
    p=public_fixture(); before=copy.deepcopy(p); a=encode_public(p)
    p.update(draw_order=Unreadable(), rng=Unreadable(), future_encounters=Unreadable(), outcome=Unreadable())
    b=encode_public(p)
    assert all(np.array_equal(a[k],b[k]) for k in a)
    assert {k:p[k] for k in before}==before


@pytest.mark.parametrize("mutation",["unknown_card","unknown_relic","upgrade","overflow","nan"])
def test_observation_rejects_unrepresentable_features(mutation):
    p=public_fixture()
    if mutation=="unknown_card": p["deck"][0]["id"]="NEW_ID"
    elif mutation=="unknown_relic": p["relics"][0]["id"]="NEW_RELIC"
    elif mutation=="upgrade": p["candidates"][0]["upgraded"]=2
    elif mutation=="overflow": p["candidates"]*=MAX_OFFERS
    else: p["hp"]=float("nan")
    with pytest.raises(CardSelectionUnsupported): encode_public(p)


def install_reward(native, *, count=3, skippable=True):
    mgr=native.unwrapped._mgr; p=mgr.run_state.player
    cards=[create_card(CardId.BASH),create_card(CardId.SHRUG_IT_OFF,upgraded=True)]
    cards += [create_card(CardId.DEFEND_IRONCLAD) for _ in range(max(0,count-2))]
    cards=cards[:count]
    reward=CardReward(p.player_id,cards=cards,skippable=skippable)
    mgr._current_room_type=RoomType.MONSTER
    mgr._current_rewards=RewardsSet(p.player_id).with_custom_rewards([reward])
    mgr._pending_rewards=mgr._current_rewards.generate_without_offering(mgr.run_state)
    mgr._phase=mgr.PHASE_CARD_REWARD
    mgr._advance_post_combat_rewards()


@pytest.fixture
def native_reward():
    env=make_shop_event_env(); env.reset(seed=42); install_reward(env)
    yield env
    env.close()


def test_native_semantic_mask_does_not_inherit_unconditional_skip(native_reward):
    install_reward(native_reward,skippable=False)
    assert native_reward.action_masks()[123]  # Existing legacy defect is preserved.
    view=read_card_menu(native_reward)
    assert view.mask[:3].all() and not view.mask[SKIP] and view.tokens[SKIP] is None
    assert not view.mask[3:SKIP].any()


def test_native_encoder_reproducible_no_rng_draws_and_visible_relic_counter(native_reward):
    from sts2_env.gym_env.boss_prefix import rng_receipt
    p=native_reward.unwrapped._mgr.run_state.player
    p.obtain_relic("Nunchaku")
    relic=next(r for r in p.relic_objects if r.relic_id.name=="NUNCHAKU"); relic._attacks_played=13
    before=rng_receipt(native_reward)
    a=read_card_menu(native_reward); b=read_card_menu(native_reward)
    assert observation_hash(a.observation)==observation_hash(b.observation)
    assert rng_receipt(native_reward)==before
    assert a.observation["relics"][RELIC_INDEX["NUNCHAKU"]].tolist()==[1,1,3]
    assert all("instance_id" not in c for c in a.public["deck"]+a.public["candidates"])


@pytest.mark.parametrize("count",[7,16,17])
def test_native_offer_capacity_is_explicit(native_reward,count):
    install_reward(native_reward,count=count)
    if count>MAX_OFFERS:
        with pytest.raises(CardSelectionUnsupported,match="capacity"): read_card_menu(native_reward)
    else:
        view=read_card_menu(native_reward)
        assert view.mask[:count].all()


@pytest.mark.parametrize("mode",["event_room","event_source","multi_pick","pending"])
def test_event_and_other_selection_ownership_remains_frozen(native_reward,mode):
    mgr=native_reward.unwrapped._mgr
    if mode=="event_room": mgr._current_room_type=RoomType.EVENT
    elif mode=="event_source": mgr._current_reward.card_creation_source="other"
    elif mode=="multi_pick": mgr._current_reward.cards_to_pick=2
    else: mgr.run_state.pending_choice=object()
    assert not ordinary_reward(native_reward)


def test_native_mask_respects_disabled_options(native_reward,monkeypatch):
    original=native_reward.menu()
    altered=replace(original,options=tuple(replace(o,enabled=False) if o.native_action.get("index")==1 else o for o in original.options))
    monkeypatch.setattr(native_reward,"menu",lambda:altered)
    view=read_card_menu(native_reward)
    assert view.mask[0] and not view.mask[1] and view.mask[SKIP]


META=PolicyMetadata("synthetic-test-policy-1",-.7,.25)


class FakeNative:
    """No RNG/native environment constructed; synthetic credit/routing only."""
    def __init__(self, steps=("death",), initially_card=True):
        self.unwrapped=self; self._character_id="Ironclad"; self.steps=list(steps)
        self.initially_card=initially_card; self.selected=[]; self.closed=False
        player=NS(current_hp=60,max_hp=80)
        self._mgr=NS(run_state=NS(player=player,total_floor=3,current_act_index=0,seed=191664964),
                     _current_room_type=RoomType.MONSTER,get_combat_state=lambda:self.combat)
        self.combat=None; self.ready=initially_card; self.public=public_fixture()

    def reset(self,seed):
        self.ready=self.initially_card
        return np.zeros(237,np.float32),{}

    def step_option(self,token):
        self.selected.append(json.loads(token.command_json)); self.ready=False
        return np.zeros(237,np.float32),0.,False,False,{}

    def close(self): self.closed=True


class FakeController:
    def __init__(self): self.calls=[]
    def choose(self,env,obs):
        self.calls.append("choose")
        if env.steps[0]=="boss_clear":
            env._mgr._current_room_type=RoomType.BOSS
            env.combat=NS(is_over=False,player_won=False,player=NS(current_hp=20))
        return NS(source="synthetic-frozen-controller")
    def step(self,env,decision):
        self.calls.append("step"); outcome=env.steps.pop(0)
        if outcome=="unsupported": raise UnsupportedStrategicState("synthetic unsupported")
        if outcome=="native_error": raise RuntimeError("synthetic native error")
        if outcome=="card":
            env.ready=True
            return np.zeros(237,np.float32),0.,False,False,{}
        if outcome=="boss_clear":
            env.combat.is_over=env.combat.player_won=True
            return np.zeros(237,np.float32),1.,True,False,dict(is_success=True,boss_defeated=True,boss_reached=True,termination_reason="act1_boss_defeated")
        if outcome=="unverified_clear":
            return np.zeros(237,np.float32),1.,True,False,dict(is_success=True,boss_defeated=True,termination_reason="act1_boss_defeated")
        if outcome=="death": env._mgr.run_state.player.current_hp=0
        return np.zeros(237,np.float32),-1.,outcome!="timeout",outcome=="timeout",dict(termination_reason=outcome)


@pytest.fixture
def fake_boundary(monkeypatch):
    import sts2_env.gym_env.card_decision_env as module
    monkeypatch.setattr(module,"ordinary_reward",lambda env:env.ready)
    def view(env):
        mask=np.zeros(MAX_OFFERS+1,bool); mask[:2]=True; mask[SKIP]=True
        tokens=[None]*(MAX_OFFERS+1)
        for i in (0,1,SKIP):
            command=dict(action="skip") if i==SKIP else dict(action="pick_card",index=i,card_id=env.public["candidates"][i]["id"])
            tokens[i]=MenuToken("synthetic",1,"context",canonical(command))
        return CardMenu(encode_public(env.public),copy.deepcopy(env.public),mask,tuple(tokens),"context")
    monkeypatch.setattr(module,"read_card_menu",view)
    def factory(steps=("death",),initially_card=True,**kwargs):
        native=FakeNative(steps,initially_card); controller=FakeController()
        return CardDecisionEnv(native,controller,**kwargs)
    return factory


@pytest.mark.parametrize("outcome",["boss_clear","death","timeout","run_failure"])
def test_actual_endpoint_reward_is_delayed_until_terminal(fake_boundary,outcome):
    env=fake_boundary(("card",outcome)); env.reset(seed=42)
    _,reward,done,trunc,_=env.step_with_policy(0,META)
    assert (reward,done,trunc)==(0.,False,False)
    _,reward,done,trunc,info=env.step_with_policy(SKIP,META)
    assert (reward,done,trunc)==(1. if outcome=="boss_clear" else -1.,True,False)
    assert info["outcome"]==outcome and info["base_truncated"]==(outcome=="timeout")
    records=training_records(env.journal.events)
    assert len(records)==2 and all(r["terminal_outcome"]==outcome and r["undiscounted_return"]==reward and r["training_eligible"] for r in records)
    assert records[0]["observation"]["run"][4]==3 and records[0]["log_probability"]==-.7
    assert records[1]["card_identity"] is None and records[0]["card_identity"]["id"]=="BASH"
    assert env.controller.calls==["choose","step"]*2
    with pytest.raises(gym.error.ClosedEnvironmentError): env.step_with_policy(0,META)
    env.close()


def test_death_before_first_card_remains_an_assigned_run(fake_boundary):
    env=fake_boundary(("death",),initially_card=False)
    obs,info=env.reset(seed=42)
    assert info["terminal_on_reset"] and info["needs_reset"] and info["outcome"]=="death"
    assert not env.action_masks().any() and not training_records(env.journal.events)
    assert env.observation_space.contains(obs)
    assert len([r for r in env.journal.events if r["kind"]=="run_end"])==1
    env.close()


@pytest.mark.parametrize("outcome",["unsupported","native_error","unverified_clear"])
def test_errors_raise_without_a_fabricated_loss_or_trainable_transition(fake_boundary,outcome):
    env=fake_boundary((outcome,)); env.reset(seed=42)
    with pytest.raises(CardDecisionFailure) as failure: env.step_with_policy(0,META)
    assert failure.value.outcome==("native_error" if outcome=="native_error" else "unsupported")
    r=training_records(env.journal.events)[0]
    assert not r["training_eligible"] and r["undiscounted_return"] is None and r["transition"] is None
    env.close()


def test_illegal_action_and_missing_policy_metadata_do_not_advance(fake_boundary):
    env=fake_boundary(); obs,_=env.reset(seed=42)
    for action in (-1,2,17,True,1.5):
        with pytest.raises(ValueError): env.step_with_policy(action,META)
    with pytest.raises(ValueError,match="metadata"): env.step(0)
    assert not env.native_env.selected and not env.controller.calls
    assert observation_hash(obs)==observation_hash(env._menu.observation)
    env.close()


def test_stale_observation_is_not_silently_replaced(fake_boundary):
    env=fake_boundary(); env.reset(seed=42); env.native_env.public["gold"]+=1
    with pytest.raises(CardDecisionFailure,match="Stale"): env.step_with_policy(0,META)
    assert not env.native_env.selected
    env.close()


def test_returned_public_state_has_no_alias_to_internal_record(fake_boundary):
    env=fake_boundary(); obs,info=env.reset(seed=42)
    info["public"]["gold"]=999; obs["run"][:]=0
    env.step_with_policy(0,META)
    record=training_records(env.journal.events)[0]
    assert record["public"]["gold"]==99 and record["observation"]["run"][0]==60
    env.close()


def test_active_reset_cannot_drop_pending_credit_and_close_marks_abandoned(fake_boundary):
    env=fake_boundary(("card","death")); env.reset(seed=42); env.step_with_policy(0,META)
    with pytest.raises(RuntimeError): env.reset(seed=42)
    env.close(); env.close()
    row=training_records(env.journal.events)[0]
    assert row["terminal_outcome"]=="abandoned" and not row["training_eligible"]


@pytest.mark.parametrize("metadata",[PolicyMetadata("",0.,1.),PolicyMetadata("v",.1,1.),
    PolicyMetadata("v",float("nan"),1.),PolicyMetadata("v",0.,None),PolicyMetadata("v",0.,float("inf"))])
def test_invalid_policy_metadata_rejected_before_native_action(fake_boundary,metadata):
    env=fake_boundary(); env.reset(seed=42)
    with pytest.raises(ValueError): env.step_with_policy(0,metadata)
    assert not env.native_env.selected
    env.close()


def test_journal_exact_round_trip_fixed_policy_is_not_learned_data(fake_boundary,tmp_path):
    path=tmp_path/"cards.jsonl"; journal=CardPolicyJournal(path)
    env=fake_boundary(journal=journal); env.reset(seed=42)
    env.step_with_policy(0,PolicyMetadata("fixed",0.,None,"fixed")); env.close()
    events=[json.loads(line) for line in path.read_text().splitlines()]
    assert events==journal.events
    assert training_records(events)[0]["value_estimate"] is None
    assert not training_records(events)[0]["training_eligible"]
    with pytest.raises(FileExistsError): CardPolicyJournal(path)


def test_duplicate_run_and_credit_identities_cannot_silently_alias(fake_boundary):
    journal=CardPolicyJournal()
    env=fake_boundary(journal=journal); env.reset(seed=42); env.step_with_policy(0,META); env.close()
    first=next(e for e in journal.events if e["kind"]=="run_start")
    with pytest.raises(ValueError,match="Duplicate run"):
        journal.append("run_start",run_id=first["run_id"])
    last=next(e for e in journal.events if e["kind"]=="run_end")
    with pytest.raises(ValueError,match="Duplicate run_end"):
        training_records(journal.events+[last])


def test_compact_model_is_rejected_without_loading_any_phase6r_artifact():
    from sts2_env.gym_env.card_selection_controller import verify_frozen_combat
    compact_stub=NS(observation_space=NS(shape=(482,)),action_space=NS(n=115))
    with pytest.raises(ValueError,match="Pinned V1"):
        verify_frozen_combat(compact_stub)


def test_reproducibility_and_schema_binding(fake_boundary):
    traces=[]
    for _ in range(2):
        env=fake_boundary(); env.reset(seed=42); env.step_with_policy(1,META); env.close()
        traces.append(env.journal.events)
    assert traces[0]==traces[1]
    assert next(r for r in traces[0] if r["kind"]=="decision")["observation_schema_sha256"]==SCHEMA_HASH


@pytest.mark.parametrize("seed",[400000,400099,770000,1300000,1300007,1100000,1200000])
def test_protected_and_phase6r_seeds_rejected_before_reset(seed,monkeypatch):
    monkeypatch.setattr(np.random,"default_rng",lambda *_:pytest.fail("Denied seed reached NumPy constructor"))
    with pytest.raises(ValueError): check_seed(seed,(seed,))


def test_no_implicit_or_unapproved_seed(fake_boundary):
    env=fake_boundary()
    with pytest.raises(ValueError): env.reset()
    with pytest.raises(ValueError): env.reset(seed=43)
    with pytest.raises(ValueError): env.reset(seed=42,options={"deck":"injected"})
    assert not env.journal.events
    env.close()


def test_native_seed_mismatch_and_reset_unsupported_are_retained(fake_boundary,monkeypatch):
    env=fake_boundary()
    env.native_env._mgr.run_state.seed=123
    with pytest.raises(CardDecisionFailure,match="provenance mismatch"): env.reset(seed=42)
    assert env.last_info["outcome"]=="unsupported" and not training_records(env.journal.events)
    env.close()


def test_reset_native_error_is_not_death(fake_boundary,monkeypatch):
    env=fake_boundary()
    def broken(seed): raise RuntimeError("reset fixture failure")
    monkeypatch.setattr(env.native_env,"reset",broken)
    with pytest.raises(CardDecisionFailure) as error: env.reset(seed=42)
    assert error.value.outcome=="native_error"
    assert env.journal.events[-1]["terminal_reward"] is None
    env.close()


def test_mask_and_observation_padding_do_not_offer_terminal_fake_action(fake_boundary):
    env=fake_boundary(); env.reset(seed=42); env.step_with_policy(0,META)
    assert not env.action_masks().any()
    assert not any(v.any() for v in empty_observation().values())
    env.close()


def test_three_act_task_cannot_be_silently_enabled():
    with pytest.raises(ValueError,match="Act2/3"):
        CardDecisionEnv(FakeNative(),FakeController(),task_version="three-acts")


@pytest.mark.parametrize("action",[1,SKIP])
def test_native_transaction_through_wrapper_and_absorbing_bound(action,monkeypatch):
    native=make_shop_event_env(); original=native.reset
    def reset(seed):
        original(seed=seed); install_reward(native)
        return native.unwrapped._encode_obs(),{}
    monkeypatch.setattr(native,"reset",reset)
    env=CardDecisionEnv(native,FakeController(),max_native_decisions=1)
    _,_=env.reset(seed=42); p=native.unwrapped._mgr.run_state.player; n=len(p.deck)
    _,r,done,trunc,info=env.step_with_policy(action,META)
    assert len(p.deck)==n+(action!=SKIP)
    if action!=SKIP: assert p.deck[-1].card_id.name=="SHRUG_IT_OFF" and p.deck[-1].upgraded
    assert (r,done,trunc)==(-1.,True,False) and info["outcome"]=="timeout"
    assert not env.controller.calls and training_records(env.journal.events)[0]["undiscounted_return"]==-1
    env.close()


@pytest.mark.parametrize("native_limit,expected",[(2000,"boss_clear"),(2,"timeout")])
def test_native_boss_terminal_credit_and_timeout_precedence(monkeypatch,native_limit,expected):
    from sts2_env.core.constants import POTION_ACTION_START
    from sts2_env.gym_env.boss_prefix import native_step
    from sts2_env.potions.base import create_potion
    native=make_shop_event_env(max_steps=native_limit); original=native.reset
    def reset(seed):
        original(seed=seed); install_reward(native)
        return native.unwrapped._encode_obs(),{}
    monkeypatch.setattr(native,"reset",reset)
    class BossFixtureController:
        def choose(self,env,obs):
            # Synthetic direct Boss entry/lethal setup, not a sampled run.
            mgr=env.unwrapped._mgr; mgr._enter_room(RoomType.BOSS)
            combat=mgr.get_combat_state(); combat.potions[:]=[create_potion("ExplosiveAmpoule")]
            for enemy in combat.enemies: enemy.current_hp=1
            return NS(action=POTION_ACTION_START,source="synthetic-native-boss-terminal")
        def step(self,env,decision): return native_step(env,decision.action)
    env=CardDecisionEnv(native,BossFixtureController())
    env.reset(seed=42)
    _,reward,done,truncated,info=env.step_with_policy(0,META)
    assert info["outcome"]==expected and done and not truncated
    assert reward==(1. if expected=="boss_clear" else -1.)
    assert training_records(env.journal.events)[0]["undiscounted_return"]==reward
    env.close()


def test_pilot_requires_explicit_authorization_before_any_output_or_load(monkeypatch,tmp_path):
    from scripts import card_selection_pilot as pilot
    monkeypatch.setattr(pilot,"load_frozen_combat",lambda:pytest.fail("Unauthorized model load"))
    output=tmp_path/"unauthorized"
    monkeypatch.setattr("sys.argv",["card_selection_pilot","--output",str(output)])
    with pytest.raises(SystemExit): pilot.main()
    assert not output.exists()


@pytest.mark.parametrize("arguments",[["--seed","43"],["--episodes","9"],["--max-native-decisions","2001"]])
def test_pilot_rejects_expansion_before_constructing_environment(monkeypatch,tmp_path,arguments):
    from scripts import card_selection_pilot as pilot
    monkeypatch.setattr(pilot,"load_frozen_combat",lambda:pytest.fail("Expanded pilot model load"))
    output=tmp_path/"expanded"
    monkeypatch.setattr("sys.argv",["pilot","--execute-pilot","--output",str(output),*arguments])
    with pytest.raises(SystemExit): pilot.main()
    assert not output.exists()


def test_pilot_description_writes_metadata_only(monkeypatch,tmp_path):
    from scripts import card_selection_pilot as pilot
    monkeypatch.setattr(pilot,"load_frozen_combat",lambda:pytest.fail("Describe must not load model"))
    output=tmp_path/"describe.json"
    monkeypatch.setattr("sys.argv",["pilot","--describe","--output",str(output)])
    pilot.main()
    receipt=json.loads(output.read_text())
    assert receipt["episodes_executed"]==0 and receipt["schema_hash"]==SCHEMA_HASH


@pytest.fixture(scope="module")
def historical_model():
    from sts2_env.gym_env.card_selection_controller import load_frozen_combat
    return load_frozen_combat()


@pytest.mark.parametrize("encounter",["weak","normal","boss"])
def test_pinned_historical_v1_actual_masked_native_inference_current_simulator(historical_model,encounter):
    import torch
    from sts2_env.encounters.act1 import WEAK_ENCOUNTERS,NORMAL_ENCOUNTERS,BOSS_ENCOUNTERS
    from sts2_env.gym_env.boss_prefix import NativeCollector,native_step
    from sts2_env.gym_env.card_selection_controller import POLICY_SHA256,verify_frozen_combat
    from sts2_env.gym_env.hp_curriculum import policy_digest
    from sts2_env.gym_env.run_native_combat import RunNativeCombatEnv,CombatScenario
    def prepare(mgr):
        # Labeled synthetic acquired-build fixture; not a natural-run sample.
        p=mgr.run_state.player
        p.add_card_instance_to_deck(create_card(CardId.BODY_SLAM,upgraded=True))
        p.add_card_instance_to_deck(create_card(CardId.INFLAME))
        p.obtain_relic("Vajra")
    setup={"weak":WEAK_ENCOUNTERS[0],"normal":NORMAL_ENCOUNTERS[0],"boss":BOSS_ENCOUNTERS[0]}[encounter]
    env=RunNativeCombatEnv(scenarios=(CombatScenario("compatibility_fixture","fixture",setup,prepare),))
    optimizer=copy.deepcopy(historical_model.policy.optimizer.state_dict()); updates=historical_model._n_updates
    try:
        env.reset(seed=42)
        collector=NativeCollector(historical_model)
        for _ in range(2):
            obs=env.run_env._encode_obs(); mask=env.run_env.action_masks()
            action,source=collector.choose(env.run_env,obs)
            assert source=="frozen-combat-v1" and 0<=action<115 and mask[action]
            assert collector.choose(env.run_env,obs)[0]==action
            _,_,done,truncated,_=native_step(env.run_env,action)
            if done or truncated: break
        verify_frozen_combat(historical_model)
        assert policy_digest(historical_model)==POLICY_SHA256 and historical_model._n_updates==updates
        def equal(a,b):
            if isinstance(a,torch.Tensor): return torch.equal(a,b)
            if isinstance(a,dict): return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
            if isinstance(a,(tuple,list)): return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
            return a==b
        assert equal(optimizer,historical_model.policy.optimizer.state_dict())
    finally: env.close()
