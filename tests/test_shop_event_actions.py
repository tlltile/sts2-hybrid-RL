"""Isolated native component fixtures, not full-run or performance evaluations.

Native seed42 is an explicitly opened fixture from existing run/shop suites.
Inventory/HP setup below is labeled test setup, never an evaluation outcome.
"""
from dataclasses import replace
import json

import numpy as np
import pytest

from sts2_env.core.enums import RoomType
from sts2_env.events.act1 import BrainLeech, RoomFullOfCheese, TeaMaster
from sts2_env.events.act2 import SlipperyBridge, LuminousChoir
from sts2_env.events.shared import DenseVegetation
from sts2_env.gym_env.act1_env import Act1Env
from sts2_env.gym_env.boss_prefix import NativeCollector, rng_receipt, state_record
from sts2_env.gym_env.run_env import STS2RunEnv, _LAYOUT
from sts2_env.gym_env.shop_event_actions import (
    ShopEventActionAdapter, StrategicDispatchRunEnv, make_shop_event_env,
)
from sts2_env.potions.base import create_potion
from sts2_env.run.run_manager import RunManager, FOUL_POTION_GOLD
from sts2_env.run.shop import SHOP_ENTRY_SOLD_OUT_PRICE, ShopRelicEntry
from sts2_env.core.enums import RelicRarity


def fixture(*, shop=True, max_steps=2000, legacy=False):
    base = STS2RunEnv(max_steps=max_steps) if legacy else StrategicDispatchRunEnv(max_steps=max_steps)
    base._mgr = RunManager(seed=42, character_id='Ironclad')
    base._mgr.run_state.player.gold = 10000
    if shop:
        base._mgr._enter_shop()
    outer = Act1Env(base)
    return outer if legacy else ShopEventActionAdapter(outer)


def event_fixture(event, **kwargs):
    env = fixture(shop=False, **kwargs)
    mgr = env.unwrapped._mgr
    mgr._phase = mgr.PHASE_EVENT
    mgr._event_model = event
    event.reset_rng_for_run(mgr.run_state)
    event.before_event_started(mgr.run_state)
    mgr._event_started = True
    mgr._event_options = event.generate_initial_options(mgr.run_state)
    return env


def option(env, kind, **criteria):
    return next(o for o in env.menu().options if o.enabled and o.native_action['action']==kind
                and all(o.native_action.get(k)==v for k,v in criteria.items()))


@pytest.mark.parametrize('kind,index', [('buy_card',i) for i in range(7)]
                         + [('buy_relic',i) for i in range(3)]
                         + [('buy_potion',i) for i in range(3)])
def test_every_generated_purchase_changes_native_inventory_and_gold(kind,index):
    env=fixture(); p=env.unwrapped._mgr.run_state.player
    selected=option(env,kind,index=index); a=selected.native_action
    before=(p.gold,len(p.deck),len(p.relics),len(p.held_potions()))
    _,reward,done,trunc,info=env.step_option(selected.token)
    assert p.gold==before[0]-a['price'] and reward==0 and not done and not trunc
    assert info['strategic_action_receipt']['native_action']==a
    if kind=='buy_card':
        assert len(p.deck)==before[1]+1 and p.deck[-1].card_id.name==a['card_id']
    elif kind=='buy_relic':
        assert len(p.relics)==before[2]+1 and a['relic_id'] in p.relics
    else:
        assert len(p.held_potions())==before[3]+1 and any(x.potion_id==a['potion_id'] for x in p.held_potions())
    env.close()


def test_over_nine_offers_and_exit_preserve_old_numeric_spaces():
    env=fixture(); menu=env.menu()
    assert len(menu.options)==15  # leave +13 merchandise +removal
    assert sum(env.action_masks()[131:140])==9
    assert env.action_space.n==157 and env.observation_space.shape==(237,)
    assert len(menu.mask)==15 and all(menu.mask)
    env.step_option(option(env,'leave_shop').token)
    assert env.unwrapped._mgr.phase==RunManager.PHASE_MAP_CHOICE


@pytest.mark.parametrize('gold',[99,100,101])
def test_affordability_boundary_and_exact_gold_deduction(gold):
    env=fixture(); mgr=env.unwrapped._mgr; p=mgr.run_state.player
    mgr._shop_inventory.cards[0].price=100
    p.gold=gold
    candidates=[o for o in env.menu().options if o.native_action['action']=='buy_card'
                and o.native_action['index']==0]
    assert bool(candidates)==(gold>=100)
    if candidates:
        n=len(p.deck); env.step_option(candidates[0].token)
        assert p.gold==gold-100 and len(p.deck)==n+1


def test_empty_item_is_a_visible_blocker_without_charging():
    env=fixture(); mgr=env.unwrapped._mgr
    mgr._shop_inventory.potions[0].potion_id=''
    o=next(o for o in env.menu().options if o.native_action['action']=='buy_potion' and o.native_action['index']==0)
    assert o.reason=='empty_item' and not o.enabled
    before=mgr.run_state.player.gold
    with pytest.raises(ValueError): env.step_option(o.token)
    assert mgr.run_state.player.gold==before


def test_removal_is_charged_once_and_native_choice_returns_to_shop():
    env=fixture(); mgr=env.unwrapped._mgr; p=mgr.run_state.player
    before=(p.gold,len(p.deck)); price=option(env,'remove_card').native_action['price']
    env.step_option(option(env,'remove_card').token)
    assert p.gold==before[0]-price and mgr.run_state.pending_choice is not None
    assert not any(o.native_action['action']=='leave_shop' for o in env.menu().options)
    env.step_option(option(env,'choose',index=0).token)
    assert p.gold==before[0]-price and len(p.deck)==before[1]-1
    assert mgr.phase==mgr.PHASE_SHOP and mgr._shop_inventory.removal_used
    assert p.card_shop_removals_used==1 and mgr._shop_inventory.removal_cost==100


@pytest.mark.parametrize('mode', ['full','veto'])
def test_unsafe_potion_offers_cannot_charge_or_dispatch(mode):
    env=fixture(); p=env.unwrapped._mgr.run_state.player
    if mode=='full':
        for _ in range(p.max_potion_slots):
            assert p.add_potion(create_potion('FirePotion'))
    else:
        assert p.obtain_relic('SOZU')
    o=next(o for o in env.menu().options if o.native_action['action']=='buy_potion')
    assert not o.enabled and o.reason==('potion_capacity' if mode=='full' else 'potion_procurement_veto')
    before=(p.gold,env.unwrapped._step_count,rng_receipt(env))
    with pytest.raises(ValueError,match='Unsafe'):
        env.step_option(o.token)
    assert before==(p.gold,env.unwrapped._step_count,rng_receipt(env))


def test_sold_out_large_gold_stays_disabled_and_cannot_repurchase():
    env=fixture(); mgr=env.unwrapped._mgr
    mgr.run_state.player.gold=2000000
    env.step_option(option(env,'buy_card',index=0).token)
    assert mgr._shop_inventory.cards[0].price==SHOP_ENTRY_SOLD_OUT_PRICE
    o=next(o for o in env.menu().options if o.native_action.get('action')=='buy_card' and o.native_action['index']==0)
    assert not o.enabled and o.reason=='sold_out'
    gold=mgr.run_state.player.gold
    with pytest.raises(ValueError): env.step_option(o.token)
    assert mgr.run_state.player.gold==gold


@pytest.mark.parametrize('change', ['reorder','affordability','same_public_replacement'])
def test_stale_token_never_redirects_even_if_public_item_is_identical(change):
    from copy import deepcopy
    env=fixture(); mgr=env.unwrapped._mgr; p=mgr.run_state.player
    old=option(env,'buy_card',index=0).token
    inv=mgr._shop_inventory
    if change=='reorder': inv.cards[0],inv.cards[1]=inv.cards[1],inv.cards[0]
    elif change=='affordability': p.gold=0
    else: inv.cards[0]=deepcopy(inv.cards[0])
    before=(p.gold,len(p.deck),env.unwrapped._step_count)
    env.menu()  # Even refresh-before-use must not reauthorize the old token.
    with pytest.raises(ValueError,match='Stale'): env.step_option(old)
    assert before==(p.gold,len(p.deck),env.unwrapped._step_count)


def test_courier_refill_invalidates_old_token_and_current_token_buys_new_stock():
    env=fixture(); p=env.unwrapped._mgr.run_state.player
    p.obtain_relic('THE_COURIER')
    old=option(env,'buy_card',index=0).token
    env.step_option(old)
    with pytest.raises(ValueError): env.step_option(old)
    fresh=option(env,'buy_card',index=0)
    before=len(p.deck); env.step_option(fresh.token)
    assert len(p.deck)==before+1


def test_native_foul_potion_command_is_mapped_and_consumed():
    env=fixture(); p=env.unwrapped._mgr.run_state.player
    assert p.add_potion(create_potion('FoulPotion'))
    gold=p.gold; env.step_option(option(env,'use_potion').token)
    assert p.gold==gold+FOUL_POTION_GOLD and not p.held_potions()


def test_bought_anchor_survives_normal_and_event_combat_with_same_object():
    env=fixture(); mgr=env.unwrapped._mgr; p=mgr.run_state.player
    mgr._shop_inventory.relics=[ShopRelicEntry(RelicRarity.COMMON,'ANCHOR',100)]
    env.step_option(option(env,'buy_relic',index=0).token)
    anchor=next(r for r in p.relic_objects if r.relic_id.name=='ANCHOR')
    for enter in (lambda:mgr._enter_combat(RoomType.MONSTER), lambda:mgr._enter_event_combat('battleworn_dummy_v1')):
        enter(); c=mgr.get_combat_state()
        assert any(r is anchor for r in c.relics) and c.player.block==10
        assert mgr.run_state.relics is p.relics


def test_relic_obtain_interrupts_shop_and_continuation_completes():
    env=fixture(); mgr=env.unwrapped._mgr; p=mgr.run_state.player
    # Native obtain hook: Whetstone offers/executes upgrades through the manager.
    mgr._shop_inventory.relics=[ShopRelicEntry(RelicRarity.COMMON,'WHETSTONE',100)]
    before=(p.gold,sum(c.upgraded for c in p.deck))
    env.step_option(option(env,'buy_relic',index=0).token)
    for _ in range(8):
        if mgr.phase==mgr.PHASE_SHOP and mgr.run_state.pending_choice is None: break
        menu=env.menu()
        o=next((o for o in menu.options if o.enabled and o.native_action['action']=='confirm_choice'),None)
        if o is None:
            o=next((o for o in menu.options if o.enabled and o.native_action['action']=='choose'
                    and not o.native_action.get('selected')),None)
        if o is None: o=next(o for o in menu.options if o.enabled)
        env.step_option(o.token)
    assert p.gold==before[0]-100 and sum(c.upgraded for c in p.deck)>before[1]
    assert mgr.phase==mgr.PHASE_SHOP and 'WHETSTONE' in p.relics


def test_event_disabled_unadvertised_and_unissued_commands_are_rejected():
    env=event_fixture(TeaMaster()); mgr=env.unwrapped._mgr
    assert mgr._event_model.is_allowed(mgr.run_state)
    mgr._event_options[1].enabled=False  # Isolated disabled-option witness.
    menu=env.menu(); token=menu.options[0].token
    assert not any(o.native_action.get('option_id')=='ember_tea' for o in menu.options)
    for command in ({'action':'event_choice','option_id':'ember_tea'}, {'action':'event_choice','option_id':'leave'}):
        bad=replace(token,command_json=json.dumps(command,sort_keys=True))
        gold=mgr.run_state.player.gold
        with pytest.raises(ValueError): env.step_option(bad)
        assert mgr.run_state.player.gold==gold


def test_event_eight_card_offer_and_required_two_picks_are_fully_mapped():
    env=event_fixture(RoomFullOfCheese()); p=env.unwrapped._mgr.run_state.player
    n=len(p.deck); env.step_option(option(env,'event_choice',option_id='gorge').token)
    assert sum(o.native_action['action']=='pick_card' for o in env.menu().options)==8
    env.step_option(option(env,'pick_card',index=7).token)
    assert len(p.deck)==n+1 and env.unwrapped._mgr.phase==RunManager.PHASE_CARD_REWARD
    env.step_option(option(env,'pick_card').token)
    assert len(p.deck)==n+2 and env.unwrapped._mgr.phase==RunManager.PHASE_MAP_CHOICE


def test_multi_select_capacity_and_completion_preserve_native_curse_and_removal():
    env=event_fixture(LuminousChoir()); p=env.unwrapped._mgr.run_state.player
    before=len(p.deck); env.step_option(option(env,'event_choice',option_id='reach').token)
    env.step_option(option(env,'choose',index=0).token)
    env.step_option(option(env,'choose',index=1).token)
    snapshot=env.menu()
    assert any(not o.enabled and o.reason=='cannot_toggle' for o in snapshot.options)
    env.step_option(option(env,'confirm_choice').token)
    # Resolve explicit curse reward if native reward chain exposes it.
    for _ in range(4):
        if env.unwrapped._mgr.phase==RunManager.PHASE_MAP_CHOICE: break
        env.step_option(next(o for o in env.menu().options if o.enabled).token)
    assert len(p.deck)==before-1  # Two removals plus one native curse.
    assert any(c.card_id.name=='SPORE_MIND' for c in p.deck)


def test_menu_purity_hidden_victim_invariance_and_deterministic_semantic_replay():
    def run():
        env=event_fixture(SlipperyBridge()); mgr=env.unwrapped._mgr
        before=state_record(env); a=env.menu()
        for _ in range(5): assert env.menu()==a
        assert state_record(env)==before
        mgr._event_model._random_card_to_lose=mgr.run_state.player.deck[-1]
        assert env.menu()==a  # No hidden victim leak in tokens or public data.
        return env,a
    a,ma=run(); b,mb=run()
    assert ma.public_json==mb.public_json
    for env in (a,b): env.step_option(option(env,'event_choice',option_id='overcome').token)
    assert state_record(a)==state_record(b)
    assert a.last_transition==b.last_transition


def test_deferred_lethal_event_cost_is_real_terminal_failure():
    env=event_fixture(DenseVegetation()); mgr=env.unwrapped._mgr; p=mgr.run_state.player
    p.current_hp=5; before=len(p.deck)
    env.step_option(option(env,'event_choice',option_id='trudge_on').token)
    _,reward,done,truncated,info=env.step_option(option(env,'choose',index=0).token)
    assert len(p.deck)==before-1 and p.current_hp==0 and mgr.is_over
    assert done and not truncated and reward==-1 and info['termination_reason']=='death'
    with pytest.raises(Exception): env.menu()


def test_timeout_is_not_hidden_by_native_menu_transport():
    env=fixture(max_steps=1)
    _,reward,done,truncated,info=env.step_option(option(env,'leave_shop').token)
    assert not done and truncated and reward==-1 and info['termination_reason']=='timeout'
    with pytest.raises(Exception): env.menu()


def test_engine_exception_surfaces_and_adapter_fails_closed(monkeypatch):
    env=fixture(); mgr=env.unwrapped._mgr
    token=option(env,'buy_card',index=0).token
    def broken(_): raise RuntimeError('native test failure')
    monkeypatch.setattr(mgr,'take_action',broken)
    with pytest.raises(RuntimeError,match='Native engine error'): env.step_option(token)
    assert mgr.is_over and 'error' in env.last_transition
    with pytest.raises(Exception): env.menu()


def test_native_failure_result_is_not_reported_as_a_purchase(monkeypatch):
    env=fixture(); mgr=env.unwrapped._mgr
    token=option(env,'buy_card',index=0).token
    monkeypatch.setattr(mgr,'take_action',lambda _:dict(success=False,description='native rejection'))
    with pytest.raises(RuntimeError,match='reported failure'): env.step_option(token)
    with pytest.raises(Exception): env.menu()


def test_ordinary_combat_and_historical_strategy_dispatch_are_unchanged():
    a=fixture(legacy=True); b=fixture()
    controller=NativeCollector(None)
    for env in (a,b): assert controller.choose(env,np.zeros(237))==(130,'native-shop-leave')
    for env in (a,b): env.unwrapped._mgr._enter_combat(RoomType.MONSTER)
    assert np.array_equal(a.action_masks(),b.action_masks())
    assert state_record(a)==state_record(b)
    action=int(np.flatnonzero(a.action_masks())[0])
    ra,rb=a.step(action),b.step(action)
    assert np.array_equal(ra[0],rb[0]) and ra[1:4]==rb[1:4]
    assert state_record(a)==state_record(b)
    e=event_fixture(BrainLeech())
    assert controller.choose(e,np.zeros(237))==(145,'native-event-first')


@pytest.mark.parametrize('seed',[400000,400099,770000,770039,800000,810000,820000,830000,840000])
def test_allocated_or_reserved_seed_rejected_before_native_reset(seed,monkeypatch):
    env=make_shop_event_env()
    monkeypatch.setattr(env.env,'reset',lambda **kw:pytest.fail('Forbidden native reset'))
    with pytest.raises(ValueError,match='Protected'): env.reset(seed=seed)
