"""F3 scope regression: seed-free native components, never run/episode fixtures."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_live_public_observation import native_case
from tests.test_native_structured_observation import Opaque, assert_equal
from sts2_env.cards import defect, ironclad, necrobinder, status
from sts2_env.cards.base import CARD_LIFECYCLE_VERSION, new_card_instance_id
from sts2_env.cards.factory import create_card
from sts2_env.core.enums import CardId, CombatSide, RoomType
from sts2_env.core.rng import Rng
from sts2_env.gym_env.action_space import get_action_mask
from sts2_env.gym_env.live_public_observation import PublicSnapshotLedger
from sts2_env.gym_env.native_public_state import (
    CardBaseline, CostDisplay, NativePublicStateProvider, PublicHistory,
)
from sts2_env.gym_env.structured_combat_observation import StructuredCombatEncoder
from sts2_env.relics.base import RelicId
from sts2_env.relics.common import Whetstone
from sts2_env.relics.shop_event import FishingRod
from sts2_env.relics.uncommon import Bellows
from sts2_env.run.reward_objects import CardReward
from sts2_env.monsters.act2 import _steal_card_with_swipe


@pytest.fixture(autouse=True)
def forbid_rng_construction(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("F3 component fixtures must not construct RNG")
    monkeypatch.setattr(Rng, "__init__", forbidden)


def scoped(cards=None, *, persistent=None):
    """Use the actual native scope constructor, not a hand-built scope copy."""
    f = native_case(cards=cards)
    if persistent is not None:
        f.persistent = persistent
    f.rs.player = f.persistent
    c = f.combat
    f.state = c._create_combat_player_state(f.persistent, f.player)
    c._primary_player_state = f.state
    c._combat_player_state_by_creature = {f.player: f.state}
    f.state.hand[:] = f.state.starting_deck
    f.state.energy = 3
    c._combat_started, c.in_play_phase = True, True
    c.round_number, c.current_side, c.ascension_level = 1, CombatSide.PLAYER, 0
    c._active_card_source = c._active_card_target = c._pending_auto_attack = None
    c._card_being_played_for_cost = None
    c._attack_context_stack = []
    c._damage_events_combat, c._draw_events_combat = [], []
    c._generated_cards_combat, c._played_cards_combat = [], []
    c._card_play_finished_entries_combat, c._card_play_round_counts = [], {}
    c._reset_side_turn_history()
    f.player.combat_state = f.enemy.combat_state = c
    return f


def test_scope_copies_preserve_faces_owner_and_exact_origin_without_rng():
    card = ironclad.make_strike_ironclad(True)
    card.add_enchantment("Sharp", 2)
    card.combat_vars["nested"] = {"values": [1]}
    f = scoped([card, ironclad.make_strike_ironclad(True)])
    copies = f.state.starting_deck
    assert CARD_LIFECYCLE_VERSION == "combat-deck-isolation-v1"
    assert len({c.instance_id for c in copies}) == 2
    for source, copy in zip(f.persistent.deck, copies):
        assert copy is not source and copy.deck_version is source
        assert copy.owner is f.player and copy.upgraded == source.upgraded
        assert not copy.combat_vars.get("_is_clone")
    copies[0].enchantments["Sharp"] = 9
    copies[0].effect_vars["extra"] = 8
    copies[0].combat_vars["nested"]["values"].append(2)
    assert card.enchantments == {"Sharp": 2}
    assert "extra" not in card.effect_vars
    assert card.combat_vars["nested"] == {"values": [1]}


@pytest.mark.parametrize("upgraded", [False, True])
def test_armaments_choice_and_upgrade_all_are_combat_only(upgraded):
    f = scoped([ironclad.make_armaments(upgraded), ironclad.make_strike_ironclad(), ironclad.make_defend_ironclad()])
    arm = f.state.hand.pop(0)
    ironclad.armaments(arm, f.combat, None)
    if not upgraded:
        choice = f.combat.pending_choice
        assert choice.options[0].card is f.state.hand[0]
        mask = get_action_mask(f.combat)
        assert mask[1] and mask[2] and not mask[0]
        assert f.combat.resolve_pending_choice(0)
        assert f.combat.pending_choice is None
    assert f.state.hand[0].upgraded
    assert not f.persistent.deck[1].upgraded and not f.persistent.deck[2].upgraded


def test_rampage_progress_does_not_cross_combats_or_mutate_persistent_face():
    f = scoped([ironclad.make_rampage()])
    card = f.state.hand[0]
    ironclad.rampage(card, f.combat, f.enemy)
    assert card.base_damage == 14 and f.persistent.deck[0].base_damage == 9
    f.manager._apply_deck_cards_after_combat_end()
    assert f.persistent.deck[0].base_damage == 9  # native teardown has no blanket writeback
    second = scoped(persistent=f.persistent)
    assert second.state.hand[0] is not card
    assert second.state.hand[0].deck_version is f.persistent.deck[0]
    assert second.state.hand[0].base_damage == 9


def test_permanent_upgrades_and_enchantments_persist_and_do_not_retroactively_sync():
    f = scoped([ironclad.make_strike_ironclad()])
    permanent = f.persistent.deck[0]
    f.persistent.upgrade_card_instance(permanent)
    permanent.add_enchantment("Sharp", 3)
    assert not f.state.hand[0].upgraded
    assert not f.state.hand[0].has_enchantment("Sharp")
    second = scoped(persistent=f.persistent)
    assert second.state.hand[0].upgraded and second.state.hand[0].enchantments == {"Sharp": 3}


def test_prices_afflictions_transient_enchantments_and_retain_do_not_persist():
    f = scoped([ironclad.make_strike_ironclad()])
    card = f.state.hand[0]
    card.set_free_this_combat()
    card.set_temporary_star_cost_for_turn(2)
    card.afflict("ringing")
    card.add_enchantment("Vigorous", 3)
    card.combat_vars["_enchant_used"] = True
    card.single_turn_retain = True
    second = scoped(persistent=f.persistent)
    fresh = second.state.hand[0]
    assert fresh.cost == 1 and fresh.star_cost == 0
    assert fresh.combat_vars == {} and fresh.enchantments == {}
    assert not fresh.single_turn_retain and not fresh.has_affliction("ringing")


def test_bellows_is_temporary_and_fishing_rod_upgrade_is_permanent():
    f = scoped([ironclad.make_strike_ironclad()])
    Bellows(RelicId.BELLOWS).after_player_turn_start(f.player, f.combat)
    assert f.state.hand[0].upgraded and not f.persistent.deck[0].upgraded
    rod = FishingRod(RelicId.FISHING_ROD)
    rod._combats_seen = 2
    f.combat.room = SimpleNamespace(room_type=RoomType.MONSTER)
    # A one-candidate deterministic component source; no seeded native run.
    calls = []
    chooser = SimpleNamespace(choice=lambda cards: calls.append(tuple(cards)) or cards[0])
    f.persistent.run_state = SimpleNamespace(rng=SimpleNamespace(niche=chooser))
    rod.after_combat_end(f.player, f.combat)
    assert f.persistent.deck[0].upgraded and calls == [(f.persistent.deck[0],)]
    assert scoped(persistent=f.persistent).state.hand[0].upgraded


def test_obtain_upgrade_hook_and_reward_addition_keep_permanent_scope():
    f = scoped([ironclad.make_strike_ironclad()])
    # Whetstone's reviewed native pickup path, with deterministic component order.
    f.persistent.run_state = SimpleNamespace(
        defer_followup_rewards=False, rng=SimpleNamespace(niche=SimpleNamespace(shuffle=lambda cards: None)))
    Whetstone(RelicId.WHETSTONE).after_obtained(f.persistent)
    assert f.persistent.deck[0].upgraded and not f.state.hand[0].upgraded
    f.persistent.run_state = None
    reward_card = ironclad.make_bash(True)
    reward = CardReward(f.persistent.player_id, cards=[reward_card])
    run = SimpleNamespace(get_player=lambda player_id: f.persistent, active_card_rewards=[])
    result = reward.select(SimpleNamespace(run_state=run), index=0)
    assert result["card_id"] == "BASH" and reward.cards == []
    next_fight = scoped(persistent=f.persistent)
    assert len(next_fight.state.hand) == 2
    assert next_fight.state.hand[1].deck_version is reward_card and next_fight.state.hand[1] is not reward_card


def test_generated_clones_and_combat_transforms_do_not_gain_persistent_origin():
    f = scoped([ironclad.make_strike_ironclad()])
    original = f.state.hand[0]
    clone = original.clone(new_card_instance_id())
    assert clone.deck_version is None
    f.combat.add_generated_card_to_creature_hand(f.player, clone)
    replacement = ironclad.make_bash()
    assert f.combat.transform_card(original, replacement) is replacement
    assert replacement.deck_version is None
    assert len(f.persistent.deck) == 1 and f.persistent.deck[0].card_id == CardId.STRIKE_IRONCLAD
    next_fight = scoped(persistent=f.persistent)
    assert len(next_fight.state.hand) == 1 and next_fight.state.hand[0].card_id == CardId.STRIKE_IRONCLAD


def test_persistent_transform_and_removal_apply_only_to_future_combat():
    f = scoped([ironclad.make_strike_ironclad(), ironclad.make_defend_ironclad()])
    old = f.state.hand[0]
    f.persistent._apply_card_replacement(f.persistent.deck[0], ironclad.make_bash(True))
    f.persistent.deck.pop(1)
    assert old.card_id == CardId.STRIKE_IRONCLAD and len(f.state.hand) == 2
    second = scoped(persistent=f.persistent)
    assert len(second.state.hand) == 1 and second.state.hand[0].card_id == CardId.BASH


@pytest.mark.parametrize("identity,stat", [(CardId.GENETIC_ALGORITHM, "base_block"), (CardId.THE_SCYTHE, "base_damage")])
def test_explicit_permanent_growth_writes_exact_origin_but_generated_clone_does_not(identity, stat):
    f = scoped([create_card(identity), create_card(identity)])
    copy = f.state.hand[0]
    before = getattr(f.persistent.deck[0], stat)
    effect = defect.genetic_algorithm if identity == CardId.GENETIC_ALGORITHM else necrobinder.the_scythe
    effect(copy, f.combat, f.enemy)
    increase = copy.effect_vars["increase"]
    assert getattr(f.persistent.deck[0], stat) == before + increase
    assert getattr(f.persistent.deck[1], stat) == before
    clone = copy.clone(new_card_instance_id())
    clone.owner = f.player
    effect(clone, f.combat, f.enemy)
    assert getattr(f.persistent.deck[0], stat) == before + increase


def test_deprecated_removal_uses_exact_origin_and_generated_copy_removes_nothing(monkeypatch):
    f = scoped([create_card(CardId.DEPRECATED_CARD), create_card(CardId.DEPRECATED_CARD)])
    monkeypatch.setattr(f.combat, "draw_cards", lambda *args: None)
    target = f.state.hand[1]
    retained = f.persistent.deck[0]
    status.deprecated_card_effect(target, f.combat, None)
    assert len(f.persistent.deck) == 1 and f.persistent.deck[0] is retained
    assert target.deck_version is None
    clone = f.state.hand[0].clone(new_card_instance_id())
    clone.owner = f.player
    status.deprecated_card_effect(clone, f.combat, None)
    assert len(f.persistent.deck) == 1


def test_public_scope_signatures_and_explicit_copy_baselines_ignore_private_origin():
    f = scoped([ironclad.make_rampage()])
    copy, permanent = f.state.hand[0], f.persistent.deck[0]
    copy.base_damage += 5
    frame = replace(f.display, costs=(CostDisplay(copy, f.player, 1, 0),))
    # Trusted public receipts explicitly bind both faces; no private DeckVersion lookup.
    history = PublicHistory(f.persistent, f.combat, f.combat.turn_count,
                            (),
                            baselines=(CardBaseline(copy, 9, 0, 1, 0, 0), CardBaseline(permanent, 9, 0, 1, 0, 0)))
    provider, encoder = NativePublicStateProvider(enabled=True), StructuredCombatEncoder()
    result = encoder.encode(provider.project(f.combat, f.legacy, f.mask, display=frame, run=f.run, history=history))
    assert result.status == "supported", result.issues
    assert result.observation["card_present"].sum() == 2
    copy.deck_version = Opaque()  # provider must never inspect origin as public proof
    other = encoder.encode(provider.project(f.combat, f.legacy, f.mask, display=frame, run=f.run, history=history))
    assert_equal(result, other)
    missing = replace(history, baselines=(history.baselines[1],))
    rejected = provider.project(f.combat, f.legacy, f.mask, display=frame, run=f.run, history=missing)
    assert rejected.status == "unavailable"


def test_live_snapshot_ledger_cannot_turn_private_clone_origin_into_public_evidence():
    f = scoped([ironclad.make_rampage()])
    ledger = PublicSnapshotLedger()
    ledger.capture_noncombat(f.rs, f.persistent)
    copy = f.state.hand[0]
    assert copy.deck_version is f.persistent.deck[0]
    copy.deck_version = Opaque()
    history = ledger.for_combat(f.rs, f.state, f.combat)
    assert history.baselines == () and history.complete_combat is False


def test_native_play_keeps_action_costs_zone_references_and_persistent_inventory():
    f = scoped([ironclad.make_strike_ironclad(), ironclad.make_defend_ironclad()])
    card = f.state.hand[0]
    mask = get_action_mask(f.combat)
    assert mask.shape == (115,) and mask[11]  # hand0, enemy0; unchanged action index
    assert f.combat.play_card(0, 0)
    assert f.state.energy == 2 and f.enemy.current_hp == 27
    assert f.state.discard[0] is card and card.deck_version is f.persistent.deck[0]
    assert len(f.persistent.deck) == 2 and f.persistent.deck[0].cost == 1


def test_theft_and_recovery_use_exact_deck_origin_not_modified_combat_copy():
    f = scoped([ironclad.make_strike_ironclad(), ironclad.make_strike_ironclad()])
    copy = f.state.hand.pop(1)
    f.state.discard.append(copy)
    permanent = copy.deck_version
    copy.set_free_this_combat()
    chooser_calls = []
    f.persistent.run_state = SimpleNamespace(rng=SimpleNamespace(
        combat_card_generation=SimpleNamespace(choice=lambda cards: chooser_calls.append(tuple(cards)) or cards[0])))
    _steal_card_with_swipe(f.combat, f.enemy, f.player)
    assert len(f.persistent.deck) == 1 and f.persistent.deck[0] is not permanent
    assert not f.state.discard and len(chooser_calls) == 1
    rewards = []
    f.combat.room = SimpleNamespace(add_extra_reward=lambda owner, reward: rewards.append(reward))
    f.persistent.run_state = None
    f.combat.return_stolen_card(copy, f.player)
    assert f.persistent.deck[-1] is permanent and permanent.cost == 1
    assert len(rewards) == 1
    assert len(f.state.hand) == 1  # recovery is persistent; no combat re-insertion


def test_scope_creation_preserves_relic_instance_and_potion_inventory_bindings():
    f = scoped()
    f.persistent.relics[:] = ["BELLOWS"]
    retained = f.persistent.get_relic_objects()[0]
    first = scoped(persistent=f.persistent)
    second = scoped(persistent=f.persistent)
    assert first.state.relics is second.state.relics is f.persistent.relic_objects
    assert first.state.relics[0] is retained
    assert first.state.potions == second.state.potions == f.persistent.potions
    assert first.state.starting_deck[0] is not second.state.starting_deck[0]
