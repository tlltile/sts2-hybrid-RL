"""Seed-free native components: no CombatState constructor, reset, step or PPO."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sts2_env.cards import ironclad
from sts2_env.core.combat import CombatState
from sts2_env.core.combat_player import CombatPlayerState
from sts2_env.core.creature import Creature
from sts2_env.core.enums import CombatSide, PowerId, PotionRarity, PotionTargetType, PotionUsageType
from sts2_env.core.selection import CardChoiceOption, PendingCardChoice
from sts2_env.gym_env.native_public_state import (
    CardBaseline, CostDisplay, EnemyDisplay, IntentDisplay, NativePublicDisplay,
    NativePublicStateProvider, PowerDisplay, PublicDrawSnapshot, PublicEvent,
    PublicHistory, PublicRunContext, RelicDisplay, reviewed_effective_costs,
)
from sts2_env.gym_env.structured_combat_observation import StructuredCombatEncoder
from sts2_env.gym_env.native_public_state import PublicStateError
from sts2_env.gym_env.structured_public_contract import PublicFact
from sts2_env.potions.base import PotionInstance, PotionModel
from sts2_env.powers.common import StrengthPower
from sts2_env.powers.monster import IllusionPower
from sts2_env.powers.remaining_b import JugglingPower
from sts2_env.powers.remaining_c import RingingPower, SlowPower
from sts2_env.relics.base import RelicId
from sts2_env.relics.common import HappyFlower, Vajra
from sts2_env.relics.starter import BurningBlood
from sts2_env.relics.uncommon import PenNib
from sts2_env.run.run_state import PlayerState


class Opaque:
    """Native secrets are inaccessible even by iteration, size or formatting."""

    def __getattr__(self, name: str) -> object:
        raise AssertionError("private attribute was read")

    def __iter__(self) -> object:
        raise AssertionError("concealed collection was iterated")

    def __len__(self) -> int:
        raise AssertionError("concealed collection was counted")

    def __repr__(self) -> str:
        raise AssertionError("private object was formatted")


def fixture(cards: list | None = None) -> SimpleNamespace:
    """Bind real native components without initializing native RNG or an episode."""
    hand = list(cards if cards is not None else [ironclad.make_strike_ironclad(), ironclad.make_defend_ironclad()])
    player = Creature(80, 61, is_player=True)
    enemy = Creature(40, 33, side=CombatSide.ENEMY, monster_id="SHRINKER_BEETLE")
    persistent = PlayerState(deck=list(hand))
    state = object.__new__(CombatPlayerState)
    state.player_state, state.creature = persistent, player
    state.starting_deck, state.hand = list(hand), hand
    state.draw = Opaque()
    state.discard, state.exhaust, state.play = [], [], []
    state.relics = [BurningBlood(RelicId.BURNING_BLOOD)]
    state.potions, state.max_potion_slots = [None, None, None], 3
    state.energy, state.stars, state.base_max_energy, state.orb_queue = 3, 0, 3, None
    combat = object.__new__(CombatState)
    combat._root_player, combat._primary_player_state = player, state
    combat._acting_player, combat._acting_player_state = None, None
    combat._ally_player_states = []
    combat.enemies, combat.allies = [enemy], []
    combat.pending_choice, combat.turn_count = None, 2
    # Observation must not inspect any of these, even to classify support.
    combat.rng = combat.enemy_ais = Opaque()
    combat._pending_play = combat._card_play_starts_this_turn = Opaque()
    for card in hand:
        card.owner = player
    legacy = np.linspace(-1, 10, 217, dtype=np.float32)
    legacy[3] = np.float32(-0.0)
    mask = np.zeros(115, dtype=np.int8)
    mask[0] = 1
    display = NativePublicDisplay(
        combat, player, 2, (EnemyDisplay(enemy, (IntentDisplay("ATTACK", 5, 1),), "active"),),
        (), (player, enemy), tuple(CostDisplay(card, player, None if card.has_energy_cost_x else max(card.cost, 0), 0) for card in hand),
        max_energy=3,
    )
    return SimpleNamespace(combat=combat, state=state, player=player, enemy=enemy, persistent=persistent,
                           legacy=legacy, mask=mask, display=display, run=PublicRunContext(1, 7, "hallway"))


def encode(f: SimpleNamespace, *, history: PublicHistory | None = None):
    projected = NativePublicStateProvider(enabled=True).project(f.combat, f.legacy, f.mask, display=f.display, run=f.run, history=history)
    return projected, StructuredCombatEncoder().encode(projected)


def assert_equal(left, right) -> None:
    assert left.status == right.status
    assert left.issues == right.issues
    if left.observation is not None:
        assert set(left.observation) == set(right.observation)
        for key in left.observation:
            assert left.observation[key].tobytes() == right.observation[key].tobytes(), key
    if left.action_mask is not None:
        assert left.action_mask.tobytes() == right.action_mask.tobytes()


def test_native_component_success_53_arrays_prefix_masks_and_purity() -> None:
    f = fixture()
    owners = tuple(card.owner for card in f.state.hand)
    costs = tuple((card.cost, dict(card.combat_vars)) for card in f.state.hand)
    projected, result = encode(f)
    assert result.status == "supported", result.issues
    assert len(result.observation) == 53
    assert result.observation["legacy"].tobytes() == f.legacy.tobytes()
    assert result.action_mask.tobytes() == f.mask.tobytes()
    assert result.action_mask.dtype == f.mask.dtype
    assert not np.shares_memory(result.observation["legacy"], f.legacy)
    assert not np.shares_memory(result.action_mask, f.mask)
    assert tuple(card.owner for card in f.state.hand) == owners
    assert tuple((card.cost, dict(card.combat_vars)) for card in f.state.hand) == costs
    assert f.state.draw.__class__ is Opaque
    assert projected.state.zones[2] is None
    assert result.observation["zone_known"].tolist() == [1, 1, 0, 1, 1, 1]
    assert_equal(result, encode(f)[1])


def test_hidden_rng_ai_draw_and_private_counter_noninterference() -> None:
    f = fixture()
    baseline = encode(f)[1]
    f.combat.rng, f.combat.enemy_ais = object(), {"future": Opaque()}
    f.state.draw = [Opaque()] * 300
    f.combat._pending_play, f.combat._card_play_starts_this_turn = {"secret": Opaque()}, Opaque()
    f.state.relics[0].private_counter = Opaque()
    f.player.powers[PowerId.NO_DRAW] = Opaque()  # not in the explicit public status surface
    assert_equal(baseline, encode(f)[1])
    assert encode(f)[1].observation["zone_counts"][2].sum() == 0


def test_max_energy_cost_hooks_and_owner_reassignment_are_never_called(monkeypatch) -> None:
    f = fixture()
    def forbidden(*args, **kwargs):
        raise AssertionError("native hook was executed")
    monkeypatch.setattr(CombatState, "max_energy", property(forbidden))
    monkeypatch.setattr(CombatState, "modified_card_cost", forbidden)
    monkeypatch.setattr(CombatState, "modified_star_cost", forbidden)
    assert encode(f)[1].status == "supported"
    f.display = replace(f.display, max_energy=None)
    assert encode(f)[1].status == "unavailable"


@pytest.mark.parametrize("turn_cost,combat_cost,expected", [(None, None, 0), (None, 2, 2), (1, 2, 1), (0, 2, 0)])
def test_pure_cost_precedence_matches_native_component_oracle(turn_cost, combat_cost, expected) -> None:
    f = fixture([ironclad.make_strike_ironclad()])
    card = f.state.hand[0]
    if turn_cost is not None:
        card.combat_vars["_turn_star_cost_override"] = turn_cost
    if combat_cost is not None:
        card.combat_vars["_combat_star_cost_override"] = combat_cost
    f.display = replace(f.display, costs=(CostDisplay(card, f.player, 1, expected),))
    assert reviewed_effective_costs(card, (), tuple(f.state.relics)) == (1, expected)
    before = dict(card.combat_vars)
    assert encode(f)[1].status == "supported"
    assert card.combat_vars == before
    # Oracle calls are outside observation, on already-owned seed-free components.
    f.combat._combat_player_state_by_creature = {f.player: f.state}
    assert f.combat.modified_card_cost(f.player, card) == 1
    assert f.combat.modified_star_cost(f.player, card) == expected


def test_cost_view_absence_mismatch_unowned_card_and_unreviewed_hook(monkeypatch) -> None:
    f = fixture()
    f.display = replace(f.display, costs=())
    assert encode(f)[1].status == "unavailable"
    f = fixture()
    f.display = replace(f.display, costs=(replace(f.display.costs[0], energy=0), f.display.costs[1]))
    assert encode(f)[1].status == "unsupported"
    f = fixture()
    card = f.state.hand[0]
    del card.owner
    assert encode(f)[1].status == "supported"
    assert not hasattr(card, "owner")
    def forbidden(*args):
        raise AssertionError("unreviewed hook invoked")
    monkeypatch.setattr(f.state.relics[0], "modify_card_cost", forbidden)
    assert encode(f)[1].status == "unsupported"


def test_x_cost_and_temporary_public_energy_cost() -> None:
    f = fixture([ironclad.make_whirlwind()])
    assert encode(f)[1].status == "supported"
    f = fixture()
    card = f.state.hand[0]
    card.set_temporary_free_this_turn()
    f.display = replace(f.display, costs=(CostDisplay(card, f.player, 0, 0), f.display.costs[1]))
    assert encode(f)[1].status == "supported"
    assert card.cost == 0


def test_modifier_signatures_and_persistent_zone_multiplicity() -> None:
    cards = [ironclad.make_strike_ironclad() for _ in range(3)]
    cards[1].enchantments["Sharp"] = 2
    cards[2].enchantments["Sharp"] = 3
    f = fixture(cards)
    f.persistent.deck.extend([ironclad.make_strike_ironclad(), ironclad.make_strike_ironclad()])
    projected, result = encode(f)
    assert result.status == "supported", result.issues
    refs = result.observation["hand_refs"][:3]
    assert len(set(refs.tolist())) == 3
    assert result.observation["zone_counts"][0].sum() == 5
    assert result.observation["zone_counts"][1].sum() == 3
    cards[1].enchantments["Momentum"] = 1
    assert encode(f)[1].status == "unsupported"


def test_public_draw_snapshot_is_not_native_draw_and_strike_multiplicity_requires_it() -> None:
    f = fixture()
    projected, _ = encode(f)
    snapshot = PublicDrawSnapshot(f.combat, f.player, 2, (projected.state.zones[0][0],))
    f.display = replace(f.display, draw=snapshot)
    result = encode(f)[1]
    assert result.status == "supported", result.issues
    assert result.observation["zone_counts"][2].sum() == 1
    assert result.observation["context_valid"][9] == 1
    f.display = replace(f.display, draw=replace(snapshot, owner=f.enemy))
    assert encode(f)[1].status == "unsupported"
    f = fixture([ironclad.make_perfected_strike()])
    assert encode(f)[1].status == "unavailable"


def test_pending_choices_preserve_option_indices_confirmation_and_native_mask() -> None:
    f = fixture()
    options = [CardChoiceOption(card, "hand") for card in reversed(f.state.hand)]
    choice = PendingCardChoice("choose", options, lambda cards: None, min_choices=1, max_choices=2, selected_indices={1}, purpose="exhaust")
    f.combat.pending_choice = choice
    f.display = replace(f.display, choice=choice, choice_order=tuple(options))
    f.mask[:] = 0
    f.mask[:3] = 1
    projected, result = encode(f)
    assert result.status == "supported", result.issues
    obs = result.observation
    assert obs["candidate_selected"][:2].tolist() == [0, 1]
    for i, option in enumerate(options):
        ref = obs["candidate_refs"][i] - 1
        assert obs["card_tokens"][ref, 0] == StructuredCombatEncoder().contract.token("card", option.card.card_id.name)
    assert tuple(choice.selected_indices) == (1,)
    f.display = replace(f.display, choice_order=tuple(reversed(options)))
    assert encode(f)[1].status == "unsupported"
    f.display = replace(f.display, choice_order=tuple(options))
    f.mask[0] = 0
    assert encode(f)[1].status == "unsupported"


def test_generated_unowned_candidates_do_not_gain_owners() -> None:
    f = fixture()
    generated = ironclad.make_bash(True)
    choice = PendingCardChoice("choose", [CardChoiceOption(generated, "generated")], lambda cards: None, allow_skip=True)
    f.combat.pending_choice = choice
    f.display = replace(f.display, choice=choice, choice_order=tuple(choice.options))
    f.mask[1] = 1
    assert encode(f)[1].status == "supported"
    assert not hasattr(generated, "owner")


def test_public_powers_and_revival_need_bound_current_display() -> None:
    f = fixture()
    power = IllusionPower(1)
    f.enemy.powers[PowerId.ILLUSION] = power
    f.display = replace(f.display, powers=(PowerDisplay(f.enemy, power),))
    assert encode(f)[1].status == "supported"
    f.display = replace(f.display, enemies=(replace(f.display.enemies[0], phase=None),))
    assert encode(f)[1].status == "unavailable"
    f.display = replace(f.display, powers=(PowerDisplay(f.player, power),))
    assert encode(f)[1].status == "unsupported"


def history(f, events, *, relics=(), baselines=()):
    return PublicHistory(f.persistent, f.combat, 2, tuple(events), True, tuple(relics), tuple(baselines))


def event(f, kind, subject=None, card_type=None):
    return PublicEvent(kind, f.persistent, f.combat, subject, card_type)


def test_relic_instance_bound_history_and_inflight_pen_nib_failure() -> None:
    f = fixture()
    relic = HappyFlower(RelicId.HAPPY_FLOWER)
    f.state.relics = [relic]
    assert encode(f)[1].status == "unavailable"
    events = [event(f, "relic_acquired", relic), event(f, "combat_start"), event(f, "turn_start")]
    ledger = history(f, events, relics=(relic,))
    assert encode(f, history=ledger)[1].status == "supported"
    relic._turns_seen = Opaque()
    assert encode(f, history=ledger)[1].status == "supported"
    f.state.relics = [PenNib(RelicId.PEN_NIB)]
    assert encode(f, history=ledger)[1].status == "unavailable"
    relic = f.state.relics[0]
    events = [event(f, "relic_acquired", relic), event(f, "combat_start"), event(f, "turn_start"), event(f, "card_start", f.state.hand[0], "ATTACK")]
    ledger = history(f, events, relics=(relic,))
    assert encode(f, history=ledger)[1].status == "unsupported"
    ledger = replace(ledger, events=ledger.events + (event(f, "card_end", f.state.hand[0], "ATTACK"),))
    assert encode(f, history=ledger)[1].status == "supported"


def test_juggling_ringing_and_slow_never_read_private_counters() -> None:
    for cls, pid in ((JugglingPower, PowerId.JUGGLING), (RingingPower, PowerId.RINGING)):
        f = fixture()
        power = cls(1)
        f.player.powers[pid] = power
        f.display = replace(f.display, powers=(PowerDisplay(f.player, power),))
        assert encode(f)[1].status == "unavailable"
        events = [event(f, "combat_start"), event(f, "power_present", power), event(f, "turn_start")]
        assert encode(f, history=history(f, events))[1].status == "supported"
    f = fixture()
    power = SlowPower(1)
    power._slow_amount = Opaque()
    f.enemy.powers[PowerId.SLOW] = power
    f.display = replace(f.display, powers=(PowerDisplay(f.enemy, power),), enemies=(replace(f.display.enemies[0], slow_percent=20),))
    assert encode(f)[1].status == "supported"


def test_rampage_progress_needs_exact_public_copy_baseline() -> None:
    f = fixture([ironclad.make_rampage()])
    card = f.state.hand[0]
    assert encode(f)[1].status == "unavailable"
    baseline = CardBaseline(card, 9, 0, 1, 0)
    ledger = history(f, [event(f, "combat_start"), event(f, "turn_start")], baselines=(baseline,))
    card.base_damage = 14
    result = encode(f, history=ledger)[1]
    assert result.status == "supported", result.issues
    ref = result.observation["hand_refs"][0] - 1
    assert result.observation["card_values"][ref, 14] > 0
    assert encode(f, history=replace(ledger, player_state=PlayerState()))[1].status == "unsupported"


def test_potion_holes_slot_ownership_and_relic_display_signatures() -> None:
    f = fixture()
    model = PotionModel("BlockPotion", PotionRarity.COMMON, PotionUsageType.COMBAT_ONLY, PotionTargetType.ANY_PLAYER)
    potion = PotionInstance(model, 1)
    potion.owner = f.player
    f.state.potions[1] = potion
    f.state.relics = [Vajra(RelicId.VAJRA), Vajra(RelicId.VAJRA)]
    f.display = replace(f.display, relics=(RelicDisplay(f.state.relics[0], f.player, 1, 0), RelicDisplay(f.state.relics[1], f.player, 0, 0)))
    result = encode(f)[1]
    assert result.status == "supported", result.issues
    assert result.observation["potion_slots"][:3].tolist() == [[1, 0], [1, 1], [1, 0]]
    assert result.observation["relic_present"].sum() == 2
    assert set(result.observation["relic_values"][:2, 0]) == {0, 1}
    potion.owner = f.enemy
    assert encode(f)[1].status == "unsupported"


@pytest.mark.parametrize("mutation", ["reference", "hand_count", "unknown_zone", "padding", "owner_padding", "sparse", "potion_hole", "validity"])
def test_whole_state_relational_failures(mutation) -> None:
    f = fixture()
    obs = encode(f)[1].observation
    if mutation == "reference": obs["hand_refs"][0] = 256
    elif mutation == "hand_count": obs["zone_counts"][1, 0] += 1
    elif mutation == "unknown_zone": obs["zone_counts"][2, 0] = 1
    elif mutation == "padding": obs["card_values"][-1, 0] = 1
    elif mutation == "owner_padding": obs["power_ids"][-1, 0] = 3
    elif mutation == "sparse": obs["card_modifier_ids"][0, 1] = 2
    elif mutation == "potion_hole": obs["potion_slots"][0, 1] = 1
    else: obs["context_values"][-1] = 2
    with pytest.raises(PublicStateError):
        StructuredCombatEncoder().validate(obs, f.mask, f.legacy)


def test_capacity_failures_do_not_truncate() -> None:
    f = fixture([ironclad.make_strike_ironclad() for _ in range(11)])
    result = encode(f)[1]
    assert result.status == "unsupported" and result.observation is None
    assert result.issues[0].code == "CAPACITY"
    f = fixture()
    f.display = replace(f.display, enemies=(replace(f.display.enemies[0], intents=(IntentDisplay("ATTACK", 1, 1),) * 4),))
    assert encode(f)[1].issues[0].code == "CAPACITY"


def test_opt_in_frame_freshness_and_missing_status_completeness() -> None:
    f = fixture()
    assert NativePublicStateProvider().project(f.combat, f.legacy, f.mask, display=f.display, run=f.run).status == "unavailable"
    f.display = replace(f.display, turn=1)
    assert encode(f)[1].status == "unsupported"
    f.display = replace(f.display, turn=2, complete_power_owners=())
    assert encode(f)[1].status == "unavailable"


@pytest.mark.parametrize("name", [
    "strike_ironclad", "defend_ironclad", "bash", "body_slam", "perfected_strike",
    "rampage", "armaments", "pommel_strike", "shrug_it_off", "true_grit",
    "twin_strike", "whirlwind", "sword_boomerang",
])
@pytest.mark.parametrize("upgraded", [False, True])
def test_all_reviewed_native_card_components(name, upgraded) -> None:
    card = getattr(ironclad, "make_" + name)(upgraded)
    f = fixture([card])
    baseline = CardBaseline(card, card.base_damage or 0, card.base_block or 0, card.cost, card.star_cost, int(upgraded))
    ledger = history(f, [event(f, "combat_start"), event(f, "turn_start")], baselines=(baseline,))
    # A public empty draw view is a source-boundary fixture, not a read of draw.
    f.display = replace(f.display, draw=PublicDrawSnapshot(f.combat, f.player, 2, ()))
    projection, result = encode(f, history=ledger)
    assert projection.status == result.status == "supported", result.issues
    ref = result.observation["hand_refs"][0] - 1
    assert result.observation["card_values"][ref, 0] == int(upgraded)


def test_persistent_container_is_not_an_immutable_precombat_baseline() -> None:
    f = fixture()
    card = f.state.hand[0]
    assert f.persistent.deck[0] is card
    card.base_damage = 17
    projection, result = encode(f)
    assert result.status == "supported"
    for zone in (0, 1):
        values = projection.state.zones[zone][0].values()
        assert values["card.permanent_damage_delta"] is None
        assert values["card.combat_damage_progress"] is None


def test_public_bindings_duplicate_instances_and_nonboolean_upgrades_fail() -> None:
    f = fixture()
    f.state.discard.append(f.state.hand[0])
    assert encode(f)[1].status == "unsupported"
    f = fixture()
    f.state.hand[0].upgraded = 1.5
    assert encode(f)[1].status == "unsupported"
    f = fixture()
    f.display = replace(f.display, relics=(RelicDisplay(Vajra(RelicId.VAJRA), f.player, 1, 0),))
    assert encode(f)[1].status == "unsupported"
    f = fixture()
    f.display = replace(f.display, costs=(*f.display.costs, CostDisplay(ironclad.make_bash(), f.player, 2, 0)))
    assert encode(f)[1].status == "unsupported"


def test_public_history_rejects_malformed_pairing_and_stale_baselines() -> None:
    f = fixture([ironclad.make_rampage()])
    card = f.state.hand[0]
    baseline = CardBaseline(card, 9, 0, 1, 0)
    events = [event(f, "combat_start"), event(f, "turn_start"), event(f, "card_end", card, "ATTACK")]
    assert encode(f, history=history(f, events, baselines=(baseline,)))[1].status == "unavailable"
    events = events[:-1]
    ledger = history(f, events, baselines=(baseline, baseline))
    assert encode(f, history=ledger)[1].status == "unsupported"
    assert encode(f, history=replace(ledger, baselines=(replace(baseline, upgrade_level=1),)))[1].status == "unavailable"


def test_inventory_pool_order_and_exact_card_capacity_boundary() -> None:
    f = fixture([])
    f.persistent.deck[:] = [ironclad.make_strike_ironclad() for _ in range(256)]
    for i, card in enumerate(f.persistent.deck):
        card.base_damage = i + 1
    baseline = encode(f)[1]
    assert baseline.status == "supported", baseline.issues
    assert baseline.observation["card_present"].sum() == 256
    f.persistent.deck.reverse()
    assert_equal(baseline, encode(f)[1])
    extra = ironclad.make_strike_ironclad()
    extra.base_damage = 900
    f.persistent.deck.append(extra)
    failure = encode(f)[1]
    assert failure.observation is None and failure.issues[0].code == "CAPACITY"
    assert (failure.issues[0].actual, failure.issues[0].limit) == (257, 256)


@pytest.mark.parametrize("mutation", ["power_padding", "unreviewed_card", "choice_mode", "false_confirm"])
def test_additional_relational_mutations_are_rejected(mutation) -> None:
    f = fixture()
    if mutation in ("choice_mode", "false_confirm"):
        choice = PendingCardChoice("choose", [CardChoiceOption(f.state.hand[0], "hand")], lambda cards: None, allow_skip=True)
        f.combat.pending_choice = choice
        f.display = replace(f.display, choice=choice, choice_order=tuple(choice.options))
        f.mask[1] = 1
    obs = encode(f)[1].observation
    encoder = StructuredCombatEncoder()
    if mutation == "power_padding":
        obs["power_valid"][0, 0] = 1
    elif mutation == "unreviewed_card":
        ref = obs["hand_refs"][0] - 1
        obs["card_tokens"][ref, 0] = encoder.contract.token("card", "ANGER")
    elif mutation == "choice_mode":
        obs["choice_tokens"][0] = encoder.contract.token("choice_mode", "multi")
    else:
        obs["choice_values"][4] = 0
    with pytest.raises(PublicStateError):
        encoder.validate(obs, f.mask, f.legacy)


def test_unreviewed_public_card_has_explicit_coverage_identity() -> None:
    f = fixture([ironclad.make_anger()])
    result = encode(f)[1]
    assert result.status == "unsupported" and result.observation is None
    assert result.issues[0].identity == "ANGER"


def test_nonpublic_draw_receipts_do_not_enter_signatures_counts_or_diagnostics() -> None:
    f = fixture()
    public_card = encode(f)[0].state.zones[0][0]
    snapshot = PublicDrawSnapshot(f.combat, f.player, 2, (public_card,))
    f.display = replace(f.display, draw=snapshot)
    baseline = encode(f)[1]
    secret = PublicFact(Opaque(), Opaque(), "private", public=False)
    with_secret = replace(public_card, facts=(*public_card.facts, secret))
    f.display = replace(f.display, draw=replace(snapshot, cards=(with_secret,)))
    assert_equal(baseline, encode(f)[1])


def test_actual_upstream_native_prefix_and_mask_are_preserved_without_requery(monkeypatch) -> None:
    from sts2_env.gym_env import observation, action_space
    from sts2_env.core.enums import IntentType
    from sts2_env.monsters.intents import Intent

    f = fixture()
    f.state.draw = []
    f.combat.enemy_ais = {f.enemy.combat_id: SimpleNamespace(current_move=SimpleNamespace(intents=[Intent(IntentType.ATTACK, 5, 1)]))}
    f.combat._combat_player_state_by_creature = {f.player: f.state}
    f.combat.is_over = False
    # These are upstream component oracles, outside the new observation path.
    f.legacy = np.clip(observation.encode_observation(f.combat), -1, 10).astype(np.float32)
    f.mask = action_space.get_action_mask(f.combat)
    expected_prefix, expected_mask = f.legacy.copy(), f.mask.copy()
    f.state.draw = f.combat.enemy_ais = Opaque()

    def forbidden(*args, **kwargs):
        raise AssertionError("upstream observation/legality was recomputed")

    monkeypatch.setattr(observation, "encode_observation", forbidden)
    monkeypatch.setattr(action_space, "get_action_mask", forbidden)
    result = encode(f)[1]
    assert result.status == "supported", result.issues
    assert result.observation["legacy"].tobytes() == expected_prefix.tobytes()
    assert result.action_mask.tobytes() == expected_mask.tobytes()


def test_invalid_projection_and_changed_contract_cannot_claim_supported_schema() -> None:
    f = fixture()
    projection = encode(f)[0]
    assert StructuredCombatEncoder().encode(replace(projection, state=None)).status == "unsupported"
    encoder = StructuredCombatEncoder()
    changed = replace(encoder.contract, manifest={**encoder.contract.manifest, "contract_revision": 99})
    with pytest.raises(ValueError, match="pinned 53-array"):
        StructuredCombatEncoder(contract=changed)


def test_observation_constructs_no_rng_or_native_card_instances(monkeypatch) -> None:
    from sts2_env.core.rng import Rng
    from sts2_env.cards import base

    f = fixture()
    def forbidden(*args, **kwargs):
        raise AssertionError("observation constructed RNG/card state")

    monkeypatch.setattr(Rng, "__init__", forbidden)
    monkeypatch.setattr(np.random, "default_rng", forbidden)
    monkeypatch.setattr(base, "_get_next_id", forbidden)
    monkeypatch.setattr(ironclad, "_get_next_id", forbidden)
    assert encode(f)[1].status == "supported"


def test_missing_attack_values_and_relic_enable_timing_are_explicitly_unavailable() -> None:
    f = fixture()
    f.display = replace(f.display, enemies=(replace(f.display.enemies[0], intents=(IntentDisplay("ATTACK"),)),))
    assert encode(f)[1].status == "unavailable"
    f = fixture()
    relic = HappyFlower(RelicId.HAPPY_FLOWER)
    f.state.relics = [relic]
    ledger = history(f, [event(f, "relic_acquired", relic), event(f, "combat_start"), event(f, "turn_start"), event(f, "relic_disabled", relic)], relics=(relic,))
    assert encode(f, history=ledger)[1].status == "unavailable"


def test_strategic_ownership_is_not_silently_treated_as_combat_ppo() -> None:
    f = fixture()
    f.run = replace(f.run, decision_owner="rule_strategy")
    assert encode(f)[1].status == "unsupported"
