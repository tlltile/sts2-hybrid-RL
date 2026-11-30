"""Native seed42 reward components; no PPO load or independent evaluation."""
from __future__ import annotations

import copy
from dataclasses import replace

import pytest

from tests import test_state_aware_shop_event as s2b
from sts2_env.cards.factory import create_card
from sts2_env.core.enums import CardId, RoomType
from sts2_env.gym_env.boss_prefix import NativeCollector, card_priority, rng_receipt
from sts2_env.gym_env.matched_strategy_evaluation import ARMS, collect, replay
from sts2_env.gym_env.matched_strategy_evaluation_v2 import MatchedControllerV2, select_card_reward
from sts2_env.gym_env.shop_event_actions import MenuToken
from sts2_env.gym_env.state_aware_shop_event import UnsupportedStrategicState
from sts2_env.run.reward_objects import CardReward, RewardsSet


def reward_fixture(n=8, *, preferred=6, picks=1, skippable=False, deck_size=10):
    env=s2b.fixture(shop=False); mgr=env.unwrapped._mgr; p=mgr.run_state.player
    while len(p.deck)<deck_size: p.deck.append(create_card(CardId.STRIKE_IRONCLAD))
    cards=[create_card(CardId.DEFEND_IRONCLAD) for _ in range(n)]
    cards[preferred]=create_card(CardId.SHRUG_IT_OFF)
    reward=CardReward(p.player_id,cards=cards,cards_to_pick=picks,skippable=skippable)
    mgr._current_rewards=RewardsSet(p.player_id).with_custom_rewards([reward])
    mgr._pending_rewards=mgr._current_rewards.generate_without_offering(mgr.run_state)
    mgr._phase=mgr.PHASE_CARD_REWARD; mgr._advance_post_combat_rewards()
    return env


def controller(arm): return MatchedControllerV2(s2b.Model(),arm)


def cheese_reward_fixture():
    env=s2b.fixture(shop=False); mgr=env.unwrapped._mgr
    mgr.run_state.current_act.event_ids[:]=['RoomFullOfCheese']; mgr._enter_room(RoomType.EVENT)
    env.step_option(next(o.token for o in env.menu().options if o.native_action.get('option_id')=='gorge'))
    return env


@pytest.mark.parametrize('arm',ARMS)
@pytest.mark.parametrize('n,index',[(6,5),(7,6),(8,7),(12,11)])
def test_all_arms_dispatch_six_plus_native_candidates_and_deliver_selected_object(arm,n,index):
    env=reward_fixture(n,preferred=index)
    try:
        mgr=env.unwrapped._mgr; chosen=mgr._offered_cards[index]; c=controller(arm)
        d=c.choose(env,s2b.observation(env))
        original,source=NativeCollector(s2b.Model(),strategy='survival').choose(env,s2b.observation(env))
        assert source==d.source=='native-card-reward'
        assert original==(120+index if index<3 else 124+index-3)
        assert isinstance(d.action,MenuToken) and s2b.command(d)['index']==index
        assert d.action in [o.token for o in env.menu().options if o.enabled]
        c.step(env,d)
        assert mgr.run_state.player.deck[-1] is chosen and len(mgr.run_state.player.deck)==11
        assert mgr.phase==mgr.PHASE_MAP_CHOICE
    finally: env.close()


@pytest.mark.parametrize('arm',ARMS)
def test_native_cheese_two_required_picks_and_both_replay_modes(arm):
    def factory():
        env=s2b.fixture(shop=False); mgr=env.unwrapped._mgr
        mgr.run_state.current_act.event_ids[:]=['RoomFullOfCheese']; mgr._enter_room(RoomType.EVENT)
        return env,s2b.observation(env)
    cf=lambda:controller(arm)
    trace=collect(factory,cf,bound=3,diagnostic=True)
    assert len(trace['records'])==3 and trace['final']['public']['phase']=='MAP_CHOICE'
    assert len(trace['final']['public']['deck'])==12
    assert [r['decision']['command']['action'] for r in trace['records']]==['event_choice','pick_card','pick_card']
    assert trace['records'][1]['decision']['command']['index']==6  # Old scalar127 defect.
    assert all(replay(factory,cf,trace,decisions=x)['passed'] for x in (False,True))


@pytest.mark.parametrize('arm',ARMS)
def test_ordinary_required_multi_pick_replays_without_event_ownership(arm):
    def factory():
        env=reward_fixture(8,picks=2,deck_size=18)
        return env,s2b.observation(env)
    cf=lambda:controller(arm)
    trace=collect(factory,cf,bound=2,diagnostic=True)
    assert len(trace['final']['public']['deck'])==20 and trace['final']['public']['phase']=='MAP_CHOICE'
    assert all(replay(factory,cf,trace,decisions=x)['passed'] for x in (False,True))


@pytest.mark.parametrize('arm',ARMS)
@pytest.mark.parametrize('deck_size,skip',[(17,False),(18,True),(22,True)])
def test_optional_skip_keeps_frozen_deck_threshold_and_actual_native_effect(arm,deck_size,skip):
    env=reward_fixture(8,skippable=True,deck_size=deck_size)
    try:
        mgr=env.unwrapped._mgr; reward=mgr._current_reward
        d=controller(arm).choose(env,s2b.observation(env))
        assert s2b.command(d)['action']==('skip' if skip else 'pick_card')
        controller(arm).step(env,d)
        assert len(mgr.run_state.player.deck)==deck_size+(not skip)
        assert reward not in mgr.run_state.active_card_rewards and mgr.phase==mgr.PHASE_MAP_CHOICE
    finally: env.close()


@pytest.mark.parametrize('arm',ARMS)
def test_invalid_mandatory_skip_is_atomic_before_and_after_first_pick_then_resume(arm):
    env=cheese_reward_fixture()
    try:
        mgr=env.unwrapped._mgr; reward=mgr._current_reward; c=controller(arm)
        assert reward in mgr.run_state.active_card_rewards
        for completed in (0,1):
            before=copy.deepcopy(env.menu().public),rng_receipt(env),list(reward.cards),list(mgr.run_state.active_card_rewards)
            result=mgr.take_action(dict(action='skip'))
            assert result['success'] is False and mgr.phase==mgr.PHASE_CARD_REWARD
            assert reward is mgr._current_reward and reward.cards_picked==completed
            assert (env.menu().public,rng_receipt(env),reward.cards,mgr.run_state.active_card_rewards)==before
            c=controller(arm)  # Fresh controller can continue the interrupted live offer.
            c.step(env,c.choose(env,s2b.observation(env)))
        assert len(mgr.run_state.player.deck)==12 and mgr.phase==mgr.PHASE_MAP_CHOICE
        assert reward not in mgr.run_state.active_card_rewards
    finally: env.close()


@pytest.mark.parametrize('mode',['reorder','replace'])
def test_stale_candidate_identity_is_rejected_without_deck_changes(mode):
    env=reward_fixture()
    try:
        mgr=env.unwrapped._mgr; c=controller('A'); d=c.choose(env,s2b.observation(env))
        if mode=='reorder': mgr._offered_cards.reverse()
        else: mgr._offered_cards[6]=create_card(CardId.SHRUG_IT_OFF)
        before=len(mgr.run_state.player.deck),list(mgr._offered_cards)
        with pytest.raises(ValueError,match='Stale'): c.step(env,d)
        assert (len(mgr.run_state.player.deck),mgr._offered_cards)==before
    finally: env.close()


def test_ranking_and_index_ties_ignore_upgrade_and_keep_frozen_preference():
    env=reward_fixture(8,preferred=0)
    try:
        mgr=env.unwrapped._mgr
        mgr._offered_cards[7]=create_card(CardId.SHRUG_IT_OFF,upgraded=True)
        before=rng_receipt(env)
        for arm in ARMS:
            d=controller(arm).choose(env,s2b.observation(env))
            assert s2b.command(d)['index']==0
        assert NativeCollector(s2b.Model(),strategy='survival').choose(env,s2b.observation(env))[0]==120
        assert rng_receipt(env)==before
    finally: env.close()


def test_native_semantic_mask_and_no_invalid_selection_to_skip():
    env=reward_fixture(skippable=True)
    try:
        menu=env.menu()
        blocked=replace(menu,options=tuple(replace(o,enabled=False) if o.native_action['action']=='pick_card' else o for o in menu.options))
        with pytest.raises(UnsupportedStrategicState,match='No enabled'): select_card_reward(blocked)
        masked=replace(menu,options=tuple(replace(o,enabled=False) if o.native_action.get('index')==6 else o for o in menu.options))
        chosen=select_card_reward(masked)
        assert chosen.enabled and chosen.native_action['index']==0
    finally: env.close()


def test_legacy127_is_no_longer_allowed_to_destroy_a_required_reward():
    env=cheese_reward_fixture()
    try:
        mgr=env.unwrapped._mgr; reward=mgr._current_reward
        env.step(127)  # Historical decoder is unchanged; native Skip now rejects.
        assert mgr.phase==mgr.PHASE_CARD_REWARD and len(mgr.run_state.player.deck)==10
        assert reward is mgr._current_reward and reward in mgr.run_state.active_card_rewards
        assert len(mgr._offered_cards)==8 and reward.cards_picked==0
    finally: env.close()


def test_existing_owned_transaction_bound_is_not_bypassed_by_common_bridge():
    env=reward_fixture()
    try:
        c=controller('D'); c.improved._sync(env); c.improved._owner='event'
        c.improved._steps=c.improved._config['limits']['transaction_steps']
        before=copy.deepcopy(env.menu().public)
        with pytest.raises(UnsupportedStrategicState,match='progress limit'):
            c.choose(env,s2b.observation(env))
        assert env.menu().public==before
    finally: env.close()
