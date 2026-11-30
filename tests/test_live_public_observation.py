"""Seed-free integration through real native manager/choice/public-prefix APIs."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from tests.test_native_structured_observation import fixture, Opaque, assert_equal
from sts2_env.cards import ironclad
from sts2_env.core.combat import CombatState
from sts2_env.core.enums import PowerId, RoomType
from sts2_env.core.rng import Rng
from sts2_env.core.selection import CardChoiceOption, PendingCardChoice
from sts2_env.gym_env.action_space import get_action_mask
from sts2_env.gym_env.live_public_observation import LivePublicCombatSource
from sts2_env.gym_env.observation import encode_observation
from sts2_env.powers.common import StrengthPower
from sts2_env.powers.base import PowerInstance
from sts2_env.powers.remaining_b import JugglingPower
from sts2_env.powers.remaining_c import RingingPower
from sts2_env.relics.base import RelicId
from sts2_env.relics.common import HappyFlower
from sts2_env.relics.uncommon import PenNib
from sts2_env.run.rooms import CombatRoom
from sts2_env.run.run_manager import RunManager
from sts2_env.run.run_state import RunState, PlayerState


def native_case(*, terminal: bool = False, cards: list | None = None):
    """Actual native components; no game constructors, resets or seed inputs."""
    f = fixture(cards)
    f.combat.is_over = terminal
    f.combat.player_won = terminal
    if terminal:
        f.enemy.current_hp = 0
    f.combat._combat_player_state_by_creature = {f.player: f.state}
    f.combat._pending_draw = f.combat._pending_play = f.combat._pending_turn_setup = None
    f.combat._end_turn_after_play = False
    f.state.draw = []
    f.combat.enemy_ais = {}
    rs = object.__new__(RunState)
    rs.player, rs.current_act_index, rs.total_floor = f.persistent, 0, 7
    manager = object.__new__(RunManager)
    manager._run_state, manager._combat = rs, f.combat
    manager._phase = RunManager.PHASE_COMBAT
    manager._current_room = CombatRoom(RoomType.MONSTER)
    f.manager, f.rs = manager, rs
    return f


def published(f):
    """Existing native upstream APIs, outside the new source observation call."""
    return np.clip(encode_observation(f.combat), -1, 10).astype(np.float32), get_action_mask(f.combat)


def observe(source, f):
    legacy, mask = published(f)
    return source.observe(legacy, mask)


def test_terminal_native_manager_connects_to_unchanged_53_array_encoder() -> None:
    f = native_case(terminal=True)
    source = LivePublicCombatSource(f.manager, enabled=True)
    legacy, mask = published(f)
    result = source.observe(legacy, mask)
    assert result.result.status == "supported", result.result.issues
    assert len(result.result.observation) == 53
    assert result.result.observation["legacy"].tobytes() == legacy.tobytes()
    assert result.result.action_mask.tobytes() == mask.tobytes()
    assert result.display.max_energy == 3
    assert result.history.complete_combat is False
    assert result.history.events == result.history.complete_relics == ()
    assert source.coverage()["attempts"] == source.coverage()["supported"] == 1


def test_live_resources_prices_and_maximum_refresh_within_one_turn() -> None:
    f = native_case(terminal=True)
    source = LivePublicCombatSource(f.manager, enabled=True)
    prefix, mask = published(f)
    first = source.observe(prefix, mask)
    f.state.energy = 2
    f.state.base_max_energy = 4
    f.state.hand[0].set_temporary_free_this_turn()
    second = observe(source, f)
    assert second.result.status == "supported", second.result.issues
    assert first.display is not second.display
    assert (first.sequence, second.sequence) == (1, 2)
    assert first.display.max_energy == 3 and second.display.max_energy == 4
    assert first.display.costs[0].energy == 1 and second.display.costs[0].energy == 0
    stale = source.observe(prefix, mask)
    assert stale.result.status == "unavailable"
    assert "stale" in stale.result.issues[0].reason
    assert source.coverage()["attempts"] == 3


def test_active_intents_are_not_fabricated_from_lossy_legacy_slots() -> None:
    f = native_case()
    source = LivePublicCombatSource(f.manager, enabled=True)
    prefix, mask = published(f)
    prefix[70] = 1  # published ATTACK slot; does not establish extra-slot absence
    prefix[76], prefix[77] = np.float32(5 / 30), np.float32(1 / 5)
    f.combat.enemy_ais = Opaque()
    result = source.observe(prefix, mask)
    assert result.result.status == "unavailable"
    assert result.result.issues[0].field == "intent.type"
    assert result.display.enemies[0].intents is None
    assert result.published_intents[0][0].kind == "ATTACK"
    assert result.published_intents[0][0].damage == 5
    assert result.published_intents[0][1] is None
    assert result.result.observation is None


def test_real_native_choice_toggle_and_confirmation_are_seen_without_event_invention() -> None:
    f = native_case()
    selected = []
    choice = PendingCardChoice("choose", [CardChoiceOption(card, "hand") for card in f.state.hand],
                               lambda cards: selected.extend(cards), min_choices=1, max_choices=2, purpose="exhaust")
    f.combat.pending_choice = choice
    source = LivePublicCombatSource(f.manager, enabled=True)
    first = observe(source, f)
    assert first.display.choice_order == tuple(choice.options)
    assert f.combat.resolve_pending_choice(1)  # actual native action, outside observation
    second = observe(source, f)
    assert source.ledger.records[-1].choice.selected == (1,)
    assert first.display is not second.display
    assert f.combat.resolve_pending_choice(None)
    third = observe(source, f)
    assert selected == [f.state.hand[1]]
    assert third.display.choice is None and third.display.choice_order is None
    assert third.history.events == () and third.history.complete_combat is False
    assert source.coverage()["attempts"] == source.coverage()["unavailable"] == 3


def test_baselines_bind_exact_owner_and_copy_across_combat_boundaries() -> None:
    card = ironclad.make_rampage()
    f = native_case(terminal=True, cards=[card])
    source = LivePublicCombatSource(f.manager, enabled=True)
    f.manager._phase = RunManager.PHASE_MAP_CHOICE
    warmup = source.observe()
    assert warmup.result.status == "unavailable"
    assert source.ledger.owners[0].baselines[0].damage == 9
    f.manager._phase = RunManager.PHASE_COMBAT
    card.base_damage = 14
    first = observe(source, f)
    assert first.result.status == "supported", first.result.issues
    ref = first.result.observation["hand_refs"][0] - 1
    assert first.result.observation["card_valid"][ref, 14] == 1
    f.manager._phase = RunManager.PHASE_MAP_CHOICE
    assert source.observe().result.status == "unavailable"  # new persistent face
    f.manager._phase = RunManager.PHASE_COMBAT
    # A second real native component combat sharing the persistent owner.
    other = native_case(terminal=True, cards=[card])
    other.state.player_state = f.persistent
    other.rs = f.rs
    f.manager._combat = other.combat
    other.manager = f.manager
    second = observe(source, other)
    assert second.result.status == "supported", second.result.issues
    assert second.history.player_state is f.persistent
    assert second.history.baselines[0].card is card
    # Another persistent owner with an equal-looking card does not inherit proof.
    third = native_case(terminal=True, cards=[ironclad.make_rampage()])
    f.manager._combat, f.manager._run_state = third.combat, third.rs
    third.manager = f.manager
    assert observe(source, third).result.status == "unavailable"
    assert len(source.ledger.owners) == 2
    assert source.coverage()["attempts"] == 5


def test_missed_boundary_and_transformed_copy_do_not_inherit_baseline() -> None:
    card = ironclad.make_rampage()
    f = native_case(terminal=True, cards=[card])
    source = LivePublicCombatSource(f.manager, enabled=True)
    f.manager._phase = RunManager.PHASE_MAP_CHOICE
    source.observe()
    f.manager._phase = RunManager.PHASE_COMBAT
    assert observe(source, f).result.status == "supported"
    other = native_case(terminal=True, cards=[card])
    other.state.player_state = f.persistent
    f.manager._combat = other.combat
    other.manager = f.manager
    missed = observe(source, other)
    assert missed.result.status == "unavailable" and missed.history.baselines == ()
    f.manager._phase = RunManager.PHASE_MAP_CHOICE
    source.observe()
    f.manager._phase = RunManager.PHASE_COMBAT
    card.card_id = ironclad.make_bash().card_id  # same native instance, new face
    changed = observe(source, other)
    assert changed.history.baselines == ()


@pytest.mark.parametrize("cls,pid", [(JugglingPower, PowerId.JUGGLING), (RingingPower, PowerId.RINGING)])
def test_live_status_is_not_private_counter_history(cls, pid) -> None:
    f = native_case(terminal=True)
    power = cls(1)
    f.player.powers[pid] = power
    prefix, mask = published(f)
    power._attacks_played_this_turn = Opaque()
    source = LivePublicCombatSource(f.manager, enabled=True)
    result = source.observe(prefix, mask)
    assert result.result.status == "unavailable"
    assert result.result.issues[0].field.startswith("counter.")
    assert result.history.complete_combat is False


def test_purity_hidden_noninterference_and_missing_history_persist() -> None:
    f = native_case(terminal=True)
    source = LivePublicCombatSource(f.manager, enabled=True)
    prefix, mask = published(f)
    before = (tuple(f.state.hand), tuple(f.state.relics), tuple(f.state.potions), tuple(card.owner for card in f.state.hand))
    first = source.observe(prefix, mask)
    f.state.draw, f.combat.enemy_ais, f.combat.rng = Opaque(), Opaque(), Opaque()
    f.combat._pending_play = f.combat._card_play_starts_this_turn = Opaque()
    f.player.powers[PowerId.NO_DRAW] = Opaque()
    second = source.observe(prefix, mask)
    assert_equal(first.result, second.result)
    after = (tuple(f.state.hand), tuple(f.state.relics), tuple(f.state.potions), tuple(card.owner for card in f.state.hand))
    assert before == after
    assert second.history.complete_relics == ()
    assert second.result.observation["zone_counts"][2].sum() == 0


def test_no_rng_hooks_or_legacy_recomputation_during_live_sampling(monkeypatch) -> None:
    f = native_case(terminal=True)
    prefix, mask = published(f)
    source = LivePublicCombatSource(f.manager, enabled=True)
    def forbidden(*args, **kwargs):
        raise AssertionError("source used a private/hook/RNG channel")
    monkeypatch.setattr(Rng, "__init__", forbidden)
    monkeypatch.setattr(CombatState, "max_energy", property(forbidden))
    monkeypatch.setattr(CombatState, "modified_card_cost", forbidden)
    monkeypatch.setattr(CombatState, "modified_star_cost", forbidden)
    f.state.draw = f.combat.enemy_ais = Opaque()
    assert source.observe(prefix, mask).result.status == "supported"


def test_unreviewed_public_status_and_capacity_failures_retain_denominators() -> None:
    f = native_case(terminal=True)
    source = LivePublicCombatSource(f.manager, enabled=True, history_capacity=1)
    assert observe(source, f).result.status == "supported"
    assert observe(source, f).result.status == "unavailable"
    counts = source.coverage()
    assert counts["attempts"] == 2 and counts["supported"] == counts["unavailable"] == 1
    assert counts["retained_snapshots"] == 1
    assert counts["reasons"][0]["field"] == "history"


def test_stale_status_prefix_clipped_maximum_and_disabled_source() -> None:
    f = native_case(terminal=True)
    prefix, mask = published(f)
    source = LivePublicCombatSource(f.manager, enabled=True)
    f.player.powers[PowerId.STRENGTH] = StrengthPower(2)
    assert source.observe(prefix, mask).result.status == "unavailable"
    prefix, mask = published(f)
    prefix[3] = 10  # could be any clipped native maximum >=100
    result = source.observe(prefix, mask)
    assert result.result.status == "unavailable" and result.result.issues[0].field == "build.max_energy"
    assert LivePublicCombatSource(Opaque()).observe().result.status == "unavailable"


def test_unexpected_source_failure_is_counted_and_propagated(monkeypatch) -> None:
    f = native_case()
    source = LivePublicCombatSource(f.manager, enabled=True)
    def broken():
        raise RuntimeError("do not include private exception payload")
    monkeypatch.setattr(f.manager, "get_combat_state", broken)
    with pytest.raises(RuntimeError):
        source.observe()
    report = source.coverage()
    assert report["attempts"] == report["unsupported"] == 1
    assert "private exception payload" not in repr(report)
    assert "RunState" not in repr(source.ledger.records[0])


def bounded_cases():
    """All bounded readiness cases; statuses are not gameplay success rates."""
    rows = []
    for name in ("resolved_basic", "active_hallway", "active_boss", "current_choice",
                 "missing_happy_flower_history", "missing_pen_nib_history", "missing_juggling_history",
                 "missing_ringing_history", "missing_rampage_baseline", "outside_combat",
                 "unreviewed_card", "unreviewed_power", "clipped_maximum", "stale_resources", "terminal_loss"):
        terminal = name not in ("active_hallway", "active_boss", "current_choice")
        cards = [ironclad.make_rampage()] if name == "missing_rampage_baseline" else [ironclad.make_anger()] if name == "unreviewed_card" else None
        f = native_case(terminal=terminal, cards=cards)
        if name == "terminal_loss":
            f.player.current_hp, f.enemy.current_hp = 0, 33
        if name == "active_boss":
            f.manager._current_room = CombatRoom(RoomType.BOSS)
        if name == "current_choice":
            f.combat.pending_choice = PendingCardChoice("choose", [CardChoiceOption(f.state.hand[0], "hand")], lambda cards: None, allow_skip=True)
        if name == "missing_happy_flower_history":
            f.state.relics = [HappyFlower(RelicId.HAPPY_FLOWER)]
        if name == "missing_pen_nib_history":
            f.state.relics = [PenNib(RelicId.PEN_NIB)]
        if name in ("missing_juggling_history", "missing_ringing_history"):
            cls, pid = (JugglingPower, PowerId.JUGGLING) if name == "missing_juggling_history" else (RingingPower, PowerId.RINGING)
            f.player.powers[pid] = cls(1)
        if name == "unreviewed_power":
            f.player.powers[PowerId.NO_DRAW] = PowerInstance(PowerId.NO_DRAW, 1)
        source = LivePublicCombatSource(f.manager, enabled=True)
        if name == "outside_combat":
            f.manager._phase = RunManager.PHASE_MAP_CHOICE
            sample = source.observe()
        else:
            prefix, mask = published(f)
            if name == "clipped_maximum": prefix[3] = 10
            if name == "stale_resources": f.state.energy = 1
            sample = source.observe(prefix, mask)
        rows.append({"case": name, "status": sample.result.status,
                     "field": sample.result.issues[0].field if sample.result.issues else None,
                     "reason": sample.result.issues[0].reason if sample.result.issues else None,
                     "attempts": source.coverage()["attempts"]})
    return rows


def test_bounded_readiness_cases_keep_every_assignment() -> None:
    rows = bounded_cases()
    assert len(rows) == sum(row["attempts"] for row in rows) == 15
    assert {row["case"] for row in rows if row["status"] == "supported"} == {"resolved_basic"}
    assert next(row for row in rows if row["case"] == "unreviewed_card")["status"] == "unsupported"
    assert next(row for row in rows if row["case"] == "unreviewed_power")["status"] == "unsupported"
    assert all(row["status"] == "unavailable" for row in rows if row["case"] not in ("resolved_basic", "unreviewed_card", "unreviewed_power"))
