"""Opened seed42 component fixtures; synthetic inventories, no performance runs."""
import copy
import importlib.util
import json
import numpy as np
import pytest

from sts2_env.cards.factory import create_card
from sts2_env.core.enums import CardId
from sts2_env.events.act1 import BrainLeech, RoomFullOfCheese, TeaMaster
from sts2_env.events.act2 import SlipperyBridge
from sts2_env.gym_env.boss_prefix import NativeCollector, rng_receipt
from sts2_env.gym_env.shop_event_actions import make_shop_event_env
from sts2_env.gym_env.state_aware_shop_event import (
    StateAwareShopEventController, UnsupportedStrategicState, CONFIG_PATH, score_shop,score_event)
from sts2_env.gym_env.strategic_replay import take_recorded,replay_records
from sts2_env.run.shop import SHOP_ENTRY_SOLD_OUT_PRICE

# Reuse the already-open S2A isolated fixture construction without changing it.
spec=importlib.util.spec_from_file_location('s2a_fixture','tests/test_shop_event_actions.py')
s2a=importlib.util.module_from_spec(spec); spec.loader.exec_module(s2a)
fixture=s2a.fixture; event_fixture=s2a.event_fixture
CONFIG=json.loads(CONFIG_PATH.read_text())


class Model:
    def predict(self, obs, *, action_masks, deterministic):
        assert len(obs)==217 and len(action_masks)==115 and deterministic
        return np.flatnonzero(action_masks)[0],None


def controller(): return StateAwareShopEventController(Model())
def observation(env): return env.unwrapped._encode_obs()
def command(decision): return json.loads(decision.action.command_json)


def shop_fixture():
    env=fixture(); inv=env.unwrapped._mgr._shop_inventory
    for entry in inv.cards+inv.colorless_cards+inv.relics+inv.potions:
        entry.price=SHOP_ENTRY_SOLD_OUT_PRICE
    inv.removal_used=True
    return env


def offered_card(env, identity='SHRUG_IT_OFF', price=50, index=0):
    e=env.unwrapped._mgr._shop_inventory.cards[index]
    e.card=create_card(CardId[identity]); e.price=price


def run_component(factory, cap=12):
    env=factory(); c=controller(); obs=observation(env); rows=[]
    try:
        for _ in range(cap):
            if env.unwrapped._mgr.phase==env.unwrapped._mgr.PHASE_MAP_CHOICE: break
            d=c.choose(env,obs); result,row=take_recorded(env,c,obs,d)
            rows.append(row); obs=result[0]
            if result[2] or result[3]: break
        else: raise AssertionError('component did not finish')
        return rows
    finally: env.close()


def replay_factory(factory):
    env=factory(); return env,observation(env)


def test_multiple_buys_actual_delivery_and_purchase_cap():
    env=shop_fixture(); inv=env.unwrapped._mgr._shop_inventory
    offered_card(env); inv.relics[0].relic_id='ANCHOR'; inv.relics[0].price=50
    inv.potions[0].potion_id='BlockPotion'; inv.potions[0].price=10
    offered_card(env,'INFLAME',20,1)
    c=controller(); p=env.unwrapped._mgr.run_state.player; before=(p.gold,len(p.deck))
    actions=[]
    for _ in range(4):
        d=c.choose(env,observation(env)); actions.append(command(d)); c.step(env,d)
    assert actions[-1]['action']=='leave_shop' and len(actions)==4
    assert p.gold==before[0]-sum(a.get('price',0) for a in actions)
    assert 'ANCHOR' in p.relics and len(p.deck)==before[1]+2
    assert c._purchases==3


@pytest.mark.parametrize('gold,price',[(0,50),(49,50),(100,100),(10000,900)])
def test_low_gold_reserve_or_expensive_low_value_leaves(gold,price):
    env=shop_fixture(); offered_card(env,'BASH',price)
    env.unwrapped._mgr.run_state.player.gold=gold
    assert command(controller().choose(env,observation(env)))['action']=='leave_shop'


@pytest.mark.parametrize('kind',['card','relic','potion'])
def test_known_item_value_and_actual_native_mutation(kind):
    env=shop_fixture(); mgr=env.unwrapped._mgr; p=mgr.run_state.player; inv=mgr._shop_inventory
    if kind=='card': offered_card(env)
    elif kind=='relic': inv.relics[0].relic_id='VAJRA'; inv.relics[0].price=30
    else: inv.potions[0].potion_id='BlockPotion'; inv.potions[0].price=10
    before=(len(p.deck),len(p.relics),len(p.held_potions()),p.gold)
    c=controller(); d=c.choose(env,observation(env)); a=command(d); c.step(env,d)
    assert a['action']=='buy_'+kind and p.gold==before[3]-a['price']
    assert (len(p.deck),len(p.relics),len(p.held_potions()))[('card','relic','potion').index(kind)]==before[('card','relic','potion').index(kind)]+1


def test_unknown_items_declined():
    env=shop_fixture(); offered_card(env,'DEFEND_IRONCLAD',1)
    assert command(controller().choose(env,observation(env)))['action']=='leave_shop'


def test_curse_removal_native_choice_completion():
    env=shop_fixture(); p=env.unwrapped._mgr.run_state.player
    p.deck.append(create_card(CardId.CLUMSY)); n=len(p.deck)
    env.unwrapped._mgr._shop_inventory.removal_used=False
    c=controller(); d=c.choose(env,observation(env)); assert command(d)['action']=='remove_card'
    c.step(env,d); d=c.choose(env,observation(env)); assert command(d)['index']==0  # Native sorted choice, not deck offset.
    c.step(env,d)
    if env.unwrapped._mgr.run_state.pending_choice is not None:
        d=c.choose(env,observation(env)); assert command(d)['action']=='confirm_choice'; c.step(env,d)
    assert len(p.deck)==n-1 and all(x.card_id!=CardId.CLUMSY for x in p.deck)
    assert command(c.choose(env,observation(env)))['action']=='leave_shop'


@pytest.mark.parametrize('change',['reorder','sold_out','refill'])
def test_stale_token_no_silent_redirection_and_fresh_revaluation(change):
    env=shop_fixture(); offered_card(env); c=controller(); d=c.choose(env,observation(env))
    inv=env.unwrapped._mgr._shop_inventory; gold=env.unwrapped._mgr.run_state.player.gold
    if change=='reorder': inv.cards.reverse()
    elif change=='sold_out': inv.cards[0].price=SHOP_ENTRY_SOLD_OUT_PRICE
    else: offered_card(env,'INFLAME',50)
    with pytest.raises(ValueError,match='Stale'): c.step(env,d)
    assert env.unwrapped._mgr.run_state.player.gold==gold and c._purchases==0
    fresh=c.choose(env,observation(env)); c.step(env,fresh)
    assert command(fresh)['action']==('leave_shop' if change=='sold_out' else 'buy_card')


@pytest.mark.parametrize('mode',['full','veto'])
def test_controller_never_buys_unsafe_potions(mode):
    env=shop_fixture(); inv=env.unwrapped._mgr._shop_inventory; p=env.unwrapped._mgr.run_state.player
    inv.potions[0].potion_id='BlockPotion'; inv.potions[0].price=1
    if mode=='full':
        from sts2_env.potions.base import create_potion
        for _ in range(p.max_potion_slots): p.add_potion(create_potion('FirePotion'))
    else: p.obtain_relic('SOZU')
    assert command(controller().choose(env,observation(env)))['action']=='leave_shop'


def test_shop_scores_public_state_effects():
    env=shop_fixture(); offered_card(env,'INFLAME',50)
    menu=env.menu(); public=menu.public
    a=next(o.native_action for o in menu.options if o.native_action['action']=='buy_card')
    score=score_shop(public,a,1,CONFIG)
    changed=copy.deepcopy(public); changed['shop']['cards'][0]['card']['upgraded']=True
    assert score_shop(changed,a,1,CONFIG)['utility']>score['utility']
    assert score_shop(public,a,15,CONFIG)['utility']<score['utility']
    changed=copy.deepcopy(public); changed['deck']+= [changed['shop']['cards'][0]['card']]*8
    assert score_shop(changed,a,1,CONFIG)['utility']<score['utility']


@pytest.mark.parametrize('hp',[1,5,14,16])
def test_public_lethal_cost_rejected(hp):
    env=event_fixture(RoomFullOfCheese()); env.unwrapped._mgr.run_state.player.current_hp=hp
    c=controller(); d=c.choose(env,observation(env))
    assert command(d)['option_id']=='gorge'
    row=next(r for r in d.explanation['scores'] if r['command']['option_id']=='search')
    assert row['reason']=='resource_or_hp_margin'


def test_hidden_victim_rng_and_decisions_invariant():
    env=event_fixture(SlipperyBridge()); mgr=env.unwrapped._mgr; c=controller()
    rng=rng_receipt(env); a=c.choose(env,observation(env))
    mgr._event_model._random_card_to_lose=mgr.run_state.player.deck[-1]
    b=c.choose(env,observation(env))
    assert a==b and command(a)['option_id']=='overcome' and rng_receipt(env)==rng
    c.step(env,b); assert len(mgr.run_state.player.deck)==9


@pytest.mark.parametrize('event',[BrainLeech,RoomFullOfCheese,TeaMaster])
def test_event_multistep_chains_and_two_replay_modes(event):
    factory=lambda:event_fixture(event())
    rows=run_component(factory)
    for mode in (False,True):
        receipt=replay_records(lambda:replay_factory(factory),controller,rows,decisions=mode)
        assert receipt['passed'] and receipt['steps']==len(rows)


def test_unknown_event_or_changed_public_description_fail_closed():
    env=event_fixture(BrainLeech()); mgr=env.unwrapped._mgr
    mgr._event_model.event_id='UnknownDiagnosticEvent'
    with pytest.raises(UnsupportedStrategicState): controller().choose(env,observation(env))
    mgr._event_model.event_id='BrainLeech'
    for o in mgr._event_options: o.description='unreviewed future effect'
    with pytest.raises(UnsupportedStrategicState): controller().choose(env,observation(env))


def test_progress_cap_prevents_loop_without_native_mutation():
    env=event_fixture(BrainLeech()); c=controller(); c.choose(env,observation(env))
    c._steps=CONFIG['limits']['transaction_steps']; n=env.unwrapped._step_count
    with pytest.raises(UnsupportedStrategicState,match='limit'): c.choose(env,observation(env))
    assert env.unwrapped._step_count==n


def test_timeout_and_closed_environment():
    env=shop_fixture(); env.unwrapped._max_steps=1; offered_card(env)
    # STS2RunEnv stores the public constructor limit as max_steps.
    env.unwrapped.max_steps=1
    c=controller(); result=c.step(env,c.choose(env,observation(env)))
    assert result[3]
    with pytest.raises(Exception): c.choose(env,result[0])


def test_requires_adapter():
    with pytest.raises(TypeError): controller().choose(fixture(legacy=True),np.zeros(237))


def test_non_shop_event_dispatch_exactly_delegates_short_open_fixture():
    env=make_shop_event_env(max_steps=16); obs,_=env.reset(seed=42)
    c=controller(); base=NativeCollector(Model())
    checked=[]
    for _ in range(12):
        mgr=env.unwrapped._mgr
        if mgr.phase in (mgr.PHASE_SHOP,mgr.PHASE_EVENT): break
        expected=base.choose(env,obs); d=c.choose(env,obs)
        assert (d.action,d.source)==expected
        checked.append(d.source); obs,_,done,truncated,_=c.step(env,d)
        if done or truncated: break
    assert checked and 'frozen-combat-v1' in checked


def test_replay_detects_tamper():
    factory=lambda:event_fixture(BrainLeech()); rows=run_component(factory)
    rows[0]['after']['native_seed']=-1
    with pytest.raises(AssertionError,match='mismatch'):
        replay_records(lambda:replay_factory(factory),controller,rows,decisions=False)


@pytest.mark.parametrize('phase',['map','rest','reward','treasure','choice'])
def test_other_phase_decisions_preserved(phase):
    env=fixture(shop=False); mgr=env.unwrapped._mgr
    if phase=='map': mgr._phase=mgr.PHASE_MAP_CHOICE
    elif phase=='rest': mgr._enter_rest_site()
    elif phase=='reward':
        e=event_fixture(BrainLeech()); e.step_option(s2a.option(e,'event_choice',option_id='share_knowledge').token)
        env=e; mgr=e.unwrapped._mgr  # Controller did not own this reward.
    elif phase=='treasure': mgr._phase=mgr.PHASE_TREASURE
    else:
        mgr._enter_shop(); env.step_option(s2a.option(env,'remove_card').token)
        mgr._phase=mgr.PHASE_REST_SITE  # Explicit independent pending-choice diagnostic.
    c=controller(); expected=c.baseline.choose(env,observation(env)); d=c.choose(env,observation(env))
    assert (d.action,d.source)==expected


def test_new_shop_visit_resets_purchase_budget():
    env=shop_fixture(); offered_card(env); c=controller()
    c.step(env,c.choose(env,observation(env)))
    c.step(env,c.choose(env,observation(env)))  # leave
    c.choose(env,observation(env))  # normal visible map decision clears scope
    env.unwrapped._mgr._enter_shop(); offered_card(env,'INFLAME',10)
    assert c.choose(env,observation(env)).explanation['purchases']==0


def test_configuration_is_copied_not_mutated_by_scoring():
    env=shop_fixture(); offered_card(env); public=env.menu().public
    before=copy.deepcopy((public,CONFIG))
    for a in public['actions']: score_shop(public,a,1,CONFIG)
    assert (public,CONFIG)==before
