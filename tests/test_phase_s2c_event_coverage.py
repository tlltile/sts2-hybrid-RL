"""S2C native seed42 components; synthetic public resources, no evaluations."""
from __future__ import annotations

import copy

import pytest

from tests import test_state_aware_shop_event as s2b
from sts2_env.cards.factory import create_card
from sts2_env.core.enums import CardId
from sts2_env.events import act1, act2, act3, shared
from sts2_env.gym_env.boss_prefix import rng_receipt
from sts2_env.gym_env.shop_event_actions import guard_seed
from sts2_env.gym_env.state_aware_shop_event import UnsupportedStrategicState, score_event
from sts2_env.map.acts import ACT_0
from sts2_env.potions.base import create_potion
from sts2_env.run.run_manager import RunManager


CLASSES = {name: getattr(module, name) for module in (act1, act2, act3, shared)
           for name in ACT_0.event_ids if hasattr(module, name)}
DEFAULTS = {
    'AromaOfChaos': 'maintain_control', 'ByrdonisNest': 'eat',
    'DenseVegetation': 'trudge_on', 'JungleMazeAdventure': 'join',
    'LuminousChoir': 'tribute', 'MorphicGrove': 'loner', 'SapphireSeed': 'eat',
    'SunkenStatue': 'grab_sword', 'TabletOfTruth': 'smash', 'UnrestSite': 'rest',
    'Wellspring': 'bottle', 'WhisperingHollow': 'gold', 'WoodCarvings': 'bird',
    'FakeMerchant': 'leave', 'PotionCourier': 'ransack',
    'SelfHelpBook': 'read_back', 'StoneOfAllTime': 'push', 'Symbiote': 'kill_fire',
    'TheLegendsWereTrue': 'nab_map', 'ThisOrThat': 'plain',
    'TheFutureOfPotions': 'trade_1',
}


@pytest.fixture(autouse=True)
def guard_component_origins(monkeypatch):
    original = RunManager.__init__

    def checked(self, *args, **kwargs):
        guard_seed(kwargs.get('seed', args[0] if args else None))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(RunManager, '__init__', checked)


def fixture(name, *, hp=60, gold=200, cards=None, potions=()):
    env = s2b.fixture(shop=False)
    mgr = env.unwrapped._mgr
    p = mgr.run_state.player
    p.current_hp = hp
    p.gold = gold
    if cards is not None:
        p.deck = cards
    for identity in potions:
        p.add_potion(create_potion(identity))
    event = CLASSES[name]()
    mgr._phase = mgr.PHASE_EVENT
    mgr._event_model = event
    event.reset_rng_for_run(mgr.run_state)
    event.before_event_started(mgr.run_state)
    mgr._event_started = True
    mgr._event_options = event.generate_initial_options(mgr.run_state)
    return env


def finish(env, controller, *, cap=16):
    commands = []
    for _ in range(cap):
        mgr = env.unwrapped._mgr
        if mgr.phase == mgr.PHASE_MAP_CHOICE:
            return commands
        assert mgr.get_combat_state() is None
        decision = controller.choose(env, s2b.observation(env))
        commands.append(s2b.command(decision))
        result = controller.step(env, decision)
        assert not result[2] and not result[3]
    pytest.fail('Event chain failed to complete within component bound')


def select_only(env, option_id):
    """Synthetic enabled menu restriction exercises an alternate reviewed rule."""
    mgr = env.unwrapped._mgr
    for option in mgr._event_options:
        option.enabled = option.enabled and option.option_id == option_id


def test_exact_31_id_inventory_and_explicit_unsupported_registry():
    event = s2b.CONFIG['event']
    assert len(ACT_0.event_ids) == 31 and len(CLASSES) == 31
    assert set(ACT_0.event_ids) == set(event['rules']) | set(event['unsupported_events'])
    assert not set(event['rules']) & set(event['unsupported_events'])
    assert len(event['rules']) == 25 and len(event['unsupported_events']) == 6


@pytest.mark.parametrize('name', [
    'CrystalSphere', 'DollRoom', 'FakeMerchant', 'PotionCourier',
    'RanwidTheElder', 'RelicTrader', 'StoneOfAllTime', 'Symbiote',
    'WarHistorianRepy', 'WelcomeToWongos',
])
def test_native_act1_ineligibility_is_not_confused_with_missing_pool_id(name):
    env = fixture(name, potions=('FirePotion', 'BlockPotion'))
    try:
        mgr = env.unwrapped._mgr
        assert mgr.run_state.current_act_index == 0
        assert not mgr._event_model.is_allowed(mgr.run_state)
    finally:
        env.close()


@pytest.mark.parametrize('name', list(DEFAULTS))
def test_new_default_chains_finish_with_public_only_deterministic_selection(name, monkeypatch):
    env = fixture(name, potions=('FirePotion', 'BlockPotion'))
    try:
        mgr = env.unwrapped._mgr
        c = s2b.controller()
        before = rng_receipt(env)
        # Menu generation has already occurred; strategy must never roll ahead.
        with monkeypatch.context() as scoring_patch:
            scoring_patch.setattr(mgr._event_model, 'get_rng', lambda *_: pytest.fail('Strategy requested event RNG'))
            a = c.choose(env, s2b.observation(env))
            b = c.choose(env, s2b.observation(env))
            assert a == b and rng_receipt(env) == before
            assert s2b.command(a)['option_id'] == DEFAULTS[name]
        commands = finish(env, c)
        assert commands[0]['option_id'] == DEFAULTS[name]
        assert not mgr.run_state.player.is_dead
    finally:
        env.close()


@pytest.mark.parametrize('name,option_id', [
    ('AromaOfChaos', 'let_go'), ('SapphireSeed', 'plant'),
    ('WoodCarvings', 'snake'), ('WoodCarvings', 'torus'),
    ('SelfHelpBook', 'read_passage'), ('SelfHelpBook', 'read_entire'),
    ('WhisperingHollow', 'hug'), ('ThisOrThat', 'ornate'),
])
def test_alternate_card_changes_and_delayed_costs(name, option_id):
    cards = [create_card(CardId.STRIKE_IRONCLAD), create_card(CardId.DEFEND_IRONCLAD),
             create_card(CardId.INFLAME)]
    env = fixture(name, cards=cards)
    try:
        original_ids = [card.card_id for card in cards]
        p = env.unwrapped._mgr.run_state.player
        before_hp = p.current_hp
        select_only(env, option_id)
        commands = finish(env, s2b.controller())
        assert commands[0]['option_id'] == option_id
        if option_id == 'hug':
            assert p.current_hp == before_hp - 9 and len(p.deck) == 3
        elif option_id == 'ornate':
            assert any(card.card_id == CardId.CLUMSY for card in p.deck)
            assert len(p.relics) >= 2
        elif option_id == 'torus':
            assert any(card.card_id == CardId.TORIC_TOUGHNESS for card in p.deck)
        elif option_id == 'let_go':
            assert len(p.deck) == 3 and [card.card_id for card in p.deck] != original_ids
        else:
            enchantment = {'plant':'Sown', 'snake':'Slither',
                           'read_passage':'Nimble', 'read_entire':'Swift'}[option_id]
            assert any(enchantment in card.enchantments for card in p.deck)
    finally:
        env.close()


@pytest.mark.parametrize('name,hp,gold,expected', [
    ('WhisperingHollow', 60, 49, 'hug'), ('WhisperingHollow', 10, 50, 'gold'),
    ('ThisOrThat', 6, 0, 'ornate'), ('ThisOrThat', 22, 0, 'plain'),
])
def test_cost_fallback_boundaries(name, hp, gold, expected):
    env = fixture(name, hp=hp, gold=gold)
    try:
        assert finish(env, s2b.controller())[0]['option_id'] == expected
    finally:
        env.close()


@pytest.mark.parametrize('name,hp,expected', [
    ('DenseVegetation', 27, 16), ('StoneOfAllTime', 22, 16),
])
def test_exact_hp_margin_is_accepted_and_charged(name, hp, expected):
    env = fixture(name, hp=hp)
    try:
        finish(env, s2b.controller())
        assert env.unwrapped._mgr.run_state.player.current_hp == expected
    finally:
        env.close()


def test_visible_variable_gold_cost_affordability_boundary():
    env = fixture('LuminousChoir')
    try:
        p = env.unwrapped._mgr.run_state.player
        menu = env.menu()
        action = next(a for a in menu.public['actions'] if a['option_id'] == 'tribute')
        cost = score_event(menu.public, action, 1, s2b.CONFIG)['gold_cost']
        p.gold = cost - 1
        with pytest.raises(UnsupportedStrategicState):
            s2b.controller().choose(env, s2b.observation(env))
        p.gold = cost
        finish(env, s2b.controller())
        assert p.gold == 0 and len(p.relics) == 2
    finally:
        env.close()


@pytest.mark.parametrize('name,hp,gold', [
    ('WhisperingHollow', 24, 49),
    ('LuminousChoir', 60, 0), ('StoneOfAllTime', 21, 200),
])
def test_no_safe_fallback_is_explicit_and_has_no_side_effect(name, hp, gold):
    env = fixture(name, hp=hp, gold=gold)
    try:
        before = copy.deepcopy(env.menu().public), rng_receipt(env)
        with pytest.raises(UnsupportedStrategicState):
            s2b.controller().choose(env, s2b.observation(env))
        assert (env.menu().public, rng_receipt(env)) == before
    finally:
        env.close()


@pytest.mark.parametrize('name,cost,option_id', [
    ('DenseVegetation', 11, 'trudge_on'), ('WhisperingHollow', 9, 'hug'),
])
def test_interrupted_selection_rechecks_deferred_hp_cost(name, cost, option_id):
    env = fixture(name)
    try:
        select_only(env, option_id)
        c = s2b.controller()
        c.step(env, c.choose(env, s2b.observation(env)))
        assert 'choice' in env.menu().public
        p = env.unwrapped._mgr.run_state.player
        p.current_hp = cost
        before = copy.deepcopy(env.menu().public), rng_receipt(env)
        with pytest.raises(UnsupportedStrategicState, match='Deferred'):
            c.choose(env, s2b.observation(env))
        assert (env.menu().public, rng_receipt(env)) == before
        p.current_hp = 60
        finish(env, c)
        assert p.current_hp == 60 - cost
    finally:
        env.close()


@pytest.mark.parametrize('name', list(s2b.CONFIG['event']['unsupported_events']))
def test_unreviewed_ineligible_or_hidden_identity_events_fail_closed_if_forced(name):
    env = fixture(name, potions=('FirePotion', 'BlockPotion'))
    try:
        with pytest.raises(UnsupportedStrategicState):
            s2b.controller().choose(env, s2b.observation(env))
    finally:
        env.close()


def test_native_default_changes_are_delivered():
    cases = [
        ('AromaOfChaos', lambda p: any(c.upgraded for c in p.deck)),
        ('ByrdonisNest', lambda p: p.max_hp == 87 and p.current_hp == 67),
        ('DenseVegetation', lambda p: len(p.deck) == 9 and p.current_hp == 49),
        ('MorphicGrove', lambda p: p.max_hp == 85 and p.current_hp == 65),
        ('SapphireSeed', lambda p: p.current_hp == 69 and any(c.upgraded for c in p.deck)),
        ('SunkenStatue', lambda p: 'SWORD_OF_STONE' in p.relics),
        ('TabletOfTruth', lambda p: p.current_hp == 80),
        ('UnrestSite', lambda p: p.current_hp == 80 and any(c.card_id == CardId.POOR_SLEEP for c in p.deck)),
        ('WoodCarvings', lambda p: any(c.card_id == CardId.PECK for c in p.deck)),
        ('LuminousChoir', lambda p: 51 <= p.gold <= 100 and len(p.relics) == 2),
        ('StoneOfAllTime', lambda p: p.current_hp == 54 and any('Vigorous' in c.enchantments for c in p.deck)),
        ('TheLegendsWereTrue', lambda p: any(c.card_id == CardId.SPOILS_MAP for c in p.deck)),
    ]
    for name, check in cases:
        env = fixture(name)
        try:
            finish(env, s2b.controller())
            assert check(env.unwrapped._mgr.run_state.player), name
        finally:
            env.close()


@pytest.mark.parametrize('mode', ['full', 'sozu'])
def test_potion_reward_chains_do_not_replace_owned_potions(mode):
    env = fixture('WhisperingHollow', potions=('FirePotion', 'BlockPotion', 'StrengthPotion'))
    try:
        p = env.unwrapped._mgr.run_state.player
        if mode == 'sozu':
            p.obtain_relic('SOZU')
        before = [potion.potion_id if potion else None for potion in p.potions]
        finish(env, s2b.controller())
        assert p.gold == 150 and [potion.potion_id if potion else None for potion in p.potions] == before
    finally:
        env.close()


def test_potion_chain_fills_one_remaining_slot_then_skips():
    env = fixture('WhisperingHollow', potions=('FirePotion', 'BlockPotion'))
    try:
        p = env.unwrapped._mgr.run_state.player
        before = [potion.potion_id for potion in p.held_potions()]
        commands = finish(env, s2b.controller())
        assert [a['action'] for a in commands] == ['event_choice', 'pick_potion', 'skip_potion']
        assert [potion.potion_id for potion in p.held_potions()][:2] == before
        assert len(p.held_potions()) == 3
    finally:
        env.close()


def test_event_removal_uses_native_eligibility_and_frozen_curse_priority():
    quest = create_card(CardId.SPOILS_MAP)
    curse = create_card(CardId.CLUMSY)
    strike = create_card(CardId.STRIKE_IRONCLAD)
    env = fixture('DenseVegetation', cards=[quest, strike, curse])
    try:
        finish(env, s2b.controller())
        p = env.unwrapped._mgr.run_state.player
        assert quest in p.deck and strike in p.deck and curse not in p.deck
        assert p.current_hp == 49
    finally:
        env.close()


def test_full_upgrade_deck_keeps_safe_upgrade_noop():
    cards = [create_card(CardId.STRIKE_IRONCLAD, upgraded=True)]
    env = fixture('AromaOfChaos', cards=cards)
    try:
        assert finish(env, s2b.controller())[0]['option_id'] == 'maintain_control'
        assert env.unwrapped._mgr.run_state.player.deck == cards
    finally:
        env.close()


def test_future_potion_trade_visible_identity_and_unknown_outcome_invariance():
    env = fixture('TheFutureOfPotions', potions=('FirePotion', 'BlockPotion'))
    try:
        c = s2b.controller()
        a = c.choose(env, s2b.observation(env))
        event = env.unwrapped._mgr._event_model
        # Changing hidden reward types cannot affect public selection.
        event._trade_choices.reverse()
        b = c.choose(env, s2b.observation(env))
        assert a == b
        event._trade_choices.reverse()
        p = env.unwrapped._mgr.run_state.player
        finish(env, c)
        assert [potion.potion_id for potion in p.held_potions()] == ['FirePotion']
        assert len(p.deck) == 11 and p.deck[-1].upgraded
    finally:
        env.close()


def test_future_unlisted_visible_potion_can_be_traded_without_using_it():
    env = fixture('TheFutureOfPotions', potions=('DexterityPotion', 'DexterityPotion'))
    try:
        commands = finish(env, s2b.controller())
        assert commands[0]['option_id'] == 'trade_0'
        p = env.unwrapped._mgr.run_state.player
        assert len(p.held_potions()) == 1 and len(p.deck) == 11
    finally:
        env.close()


@pytest.mark.parametrize('description,label', [
    ('Gain a relic', 'Offer Tribute (99g)'), ('Gain a relic', 'Offer Tribute (150g)'),
    ('Gain a relic', 'Offer Tribute (100g) plus hidden cost'),
    ('Gain a relic and curse', 'Offer Tribute (100g)'),
])
def test_dynamic_metadata_must_match_reviewed_bounds(description, label):
    env = fixture('LuminousChoir')
    try:
        public = env.menu().public
        metadata = next(o for o in public['event_options'] if o['option_id'] == 'tribute')
        metadata.update(description=description, label=label)
        assert not score_event(public, {'option_id':'tribute'}, 1, s2b.CONFIG)['eligible']
    finally:
        env.close()


def test_self_help_no_eligible_cards_and_upgrade_noop():
    for name in ('SelfHelpBook', 'AromaOfChaos', 'SapphireSeed'):
        env = fixture(name, cards=[])
        try:
            finish(env, s2b.controller())
            assert not env.unwrapped._mgr.run_state.player.deck
        finally:
            env.close()


def test_resumed_tablet_stops_escalating_max_hp_sacrifices():
    env = fixture('TabletOfTruth')
    try:
        env.step_option(s2b.s2a.option(env, 'event_choice', option_id='decipher').token)
        p = env.unwrapped._mgr.run_state.player
        hp = p.current_hp, p.max_hp
        assert finish(env, s2b.controller())[0]['option_id'] == 'give_up'
        assert (p.current_hp, p.max_hp) == hp
    finally:
        env.close()


@pytest.mark.parametrize('name', list(DEFAULTS))
def test_event_scoring_does_not_mutate_public_state_configuration_or_rng(name):
    env = fixture(name, potions=('FirePotion', 'BlockPotion'))
    try:
        public = env.menu().public
        before = copy.deepcopy((public, s2b.CONFIG)), rng_receipt(env)
        for action in public['actions']:
            score_event(public, action, 1, s2b.CONFIG)
        assert ((public, s2b.CONFIG), rng_receipt(env)) == before
    finally:
        env.close()
