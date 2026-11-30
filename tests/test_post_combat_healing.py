"""F2 native victory/manager regression, using seed-free F3 card scopes."""
from __future__ import annotations

import pytest

from tests.test_combat_card_lifecycle import scoped
from tests.test_native_structured_observation import Opaque
from sts2_env.cards import ironclad
from sts2_env.core.enums import PowerId, RoomType
from sts2_env.core.rng import Rng
from sts2_env.core.selection import CardChoiceOption, PendingCardChoice
from sts2_env.potions.base import create_potion
from sts2_env.powers.base import PowerInstance
from sts2_env.relics.starter import BurningBlood
from sts2_env.run.reward_objects import CardReward, GoldReward, RewardsSet
from sts2_env.run.rooms import CombatRoom
from sts2_env.run.run_manager import POST_COMBAT_HEALING_VERSION, RunManager


@pytest.fixture(autouse=True)
def no_rng_construction(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("F2 fixtures must not construct RNG or episodes")
    monkeypatch.setattr(Rng, "__init__", forbidden)


def ending(monkeypatch, *, relics=("BURNING_BLOOD",), hp=50, event=False, terminal=False, persistent=None):
    """Real combat hooks, manager action/transition and reward handling.

    Only normal random reward generation is replaced with fixed offered rewards.
    The event branch uses actual native empty rewards. No heal/sync/end method is
    replaced; the source RNG objects are unreadable sentinels.
    """
    f = scoped([ironclad.make_strike_ironclad(), ironclad.make_defend_ironclad()], persistent=persistent)
    c, p, rs, mgr = f.combat, f.persistent, f.rs, f.manager
    f.player.current_hp = p.current_hp = hp
    f.enemy.current_hp = 6
    p.relics[:] = relics
    f.state.relics = p.get_relic_objects()
    rs.players, rs.modifiers, rs.pending_rewards, rs.active_card_rewards = [p], [], [], []
    rs.pending_choice, rs.is_over, rs.player_won = None, False, False
    rs.rng, c.rng, c.enemy_ais = Opaque(), Opaque(), {}
    c.extra_card_rewards = 0
    mgr._selected_combat_player_id = p.player_id
    mgr._current_room_type = RoomType.MONSTER
    mgr._current_room = CombatRoom(
        RoomType.MONSTER, suppress_default_rewards=event,
        post_combat_phase=RunManager.PHASE_RUN_OVER if terminal else RunManager.PHASE_EVENT if event else None,
    )
    c.room = mgr._current_room
    mgr._resume_after_reward_chain = None
    mgr._event_model = None
    mgr._return_phase_after_rewards = RunManager.PHASE_EVENT if event else RunManager.PHASE_MAP_CHOICE
    mgr._pending_rewards = []
    # Test the normal manager branch with deterministic, already-populated offers.
    def fixed_rewards(rewards, room, run_state):
        rewards.room = room
        card_reward = CardReward(p.player_id, cards=[ironclad.make_bash()])
        card_reward.is_populated = True
        return rewards.with_custom_rewards([GoldReward.fixed(p.player_id, 10), card_reward])
    monkeypatch.setattr(RewardsSet, "with_rewards_from_room", fixed_rewards)
    return f


def win(f):
    return f.manager.take_action({"action": "play_card", "hand_index": 0, "target_index": 0})


@pytest.mark.parametrize("event", [False, True])
@pytest.mark.parametrize("relics,hp,expected", [
    (("BURNING_BLOOD",), 50, 56), (("BLACK_BLOOD",), 50, 62),
    ((), 50, 50), (("BURNING_BLOOD",), 79, 80),
    (("BLACK_BLOOD",), 79, 80), (("BURNING_BLOOD",), 80, 80),
])
def test_native_victory_and_manager_sync_heal_once(monkeypatch, event, relics, hp, expected):
    f = ending(monkeypatch, relics=relics, hp=hp, event=event)
    permanent = tuple(f.persistent.deck)
    assert f.state.hand[0] is not permanent[0]
    assert f.state.hand[0].deck_version is permanent[0]
    result = win(f)
    assert POST_COMBAT_HEALING_VERSION == "native-victory-healing-v1"
    assert result["success"] and result["player_won"]
    assert f.player.current_hp == f.persistent.current_hp == expected
    assert f.persistent.max_hp == 80
    assert result["healed"] == 0  # no additional manager heal; not total native healing
    assert f.manager.phase == (RunManager.PHASE_EVENT if event else RunManager.PHASE_CARD_REWARD)
    assert tuple(f.persistent.deck) == permanent
    assert all(card is origin for card, origin in zip(f.persistent.deck, permanent))


@pytest.mark.parametrize("replace", [False, True])
def test_native_relic_removal_or_black_blood_replacement_has_no_stale_healing(monkeypatch, replace):
    f = ending(monkeypatch)
    cache = f.state.relics
    old = cache[0]
    if replace:
        assert f.persistent.upgrade_starter_relic()
        expected = 62
    else:
        f.persistent.relics.clear()
        expected = 50
    assert f.persistent.get_relic_objects() is cache
    assert old not in cache
    assert win(f)["player_won"]
    assert f.player.current_hp == f.persistent.current_hp == expected


def test_hook_order_and_no_delayed_healing_after_reward_or_duplicate_end(monkeypatch):
    f = ending(monkeypatch)
    events = []
    native_heal = BurningBlood.after_combat_victory
    def end(relic, owner, combat):
        events.append(("end", owner.current_hp, f.persistent.current_hp, f.manager.phase))
    def victory(relic, owner, combat):
        events.append(("victory", owner.current_hp, f.persistent.current_hp, f.manager.phase))
        native_heal(relic, owner, combat)
    monkeypatch.setattr(BurningBlood, "after_combat_end", end)
    monkeypatch.setattr(BurningBlood, "after_combat_victory", victory)
    assert win(f)["player_won"]
    assert events == [("end", 50, 50, RunManager.PHASE_COMBAT), ("victory", 50, 50, RunManager.PHASE_COMBAT)]
    assert f.player.current_hp == f.persistent.current_hp == 56
    f.combat._end_combat(True)  # native already-ended guard
    f.manager.take_action({"action": "skip"})
    assert f.manager.phase == RunManager.PHASE_MAP_CHOICE
    f.manager.take_action({"action": "play_card", "hand_index": 0})  # late action rejected
    assert len(events) == 2 and f.player.current_hp == f.persistent.current_hp == 56


@pytest.mark.parametrize("multi", [False, True])
def test_pending_choice_completion_is_the_single_healing_boundary(monkeypatch, multi):
    f = ending(monkeypatch, event=True)
    c = f.combat
    c.pending_choice = PendingCardChoice(
        "finish", [CardChoiceOption(card, "hand") for card in f.state.hand],
        lambda selected: c.kill_creature(f.enemy), min_choices=1, max_choices=2 if multi else 1,
    )
    # Native chooser continuation kills the last enemy; observing/failed confirm
    # and intermediate selection must not run victory hooks.
    failed = f.manager.take_action({"action": "confirm_choice"})
    assert not failed["success"] and f.persistent.current_hp == 50
    chosen = f.manager.take_action({"action": "choose", "index": 0})
    if multi:
        assert not c.is_over and f.persistent.current_hp == 50
        chosen = f.manager.take_action({"action": "confirm_choice"})
    assert chosen["player_won"] and c.is_over
    assert f.player.current_hp == f.persistent.current_hp == 56
    assert f.manager.phase == RunManager.PHASE_EVENT
    assert f.manager.take_action({"action": "confirm_choice"})["phase"] == RunManager.PHASE_EVENT
    assert f.persistent.current_hp == 56


def test_death_never_dispatches_victory_heal_or_revives_player(monkeypatch):
    f = ending(monkeypatch, event=True)
    calls = []
    monkeypatch.setattr(BurningBlood, "after_combat_victory", lambda *args: calls.append("victory"))
    f.player.current_hp = 0
    f.combat._check_combat_end()
    result = f.manager._resolve_combat_end()
    assert not result["player_won"] and not calls
    assert f.player.current_hp == f.persistent.current_hp == 0
    assert f.rs.is_over and not f.rs.player_won
    assert f.manager.take_action({"action": "play_card", "hand_index": 0})["phase"] == RunManager.PHASE_RUN_OVER
    assert f.persistent.current_hp == 0


def test_terminal_event_victory_keeps_one_heal(monkeypatch):
    f = ending(monkeypatch, event=True, terminal=True)
    assert win(f)["player_won"]
    assert f.manager.phase == RunManager.PHASE_RUN_OVER and f.rs.player_won
    assert f.persistent.current_hp == 56
    assert f.manager.take_action({"action": "end_turn"})["phase"] == RunManager.PHASE_RUN_OVER
    assert f.persistent.current_hp == 56


def test_other_native_relic_healing_is_preserved(monkeypatch):
    f = ending(monkeypatch, hp=30, relics=("BURNING_BLOOD", "MEAT_ON_THE_BONE"))
    assert win(f)["player_won"]
    assert f.player.current_hp == f.persistent.current_hp == 48  # early12 + BurningBlood6


def test_potion_healing_and_lethal_potion_end_are_preserved(monkeypatch):
    f = ending(monkeypatch)
    f.state.potions = [create_potion("BloodPotion"), create_potion("FirePotion"), None]
    used = f.manager.take_action({"action": "use_potion", "slot_index": 0})
    assert used["success"] and not f.combat.is_over
    assert f.player.current_hp == 66
    result = f.manager.take_action({"action": "use_potion", "slot_index": 1, "target_index": 0})
    assert result["player_won"] and result["success"]
    assert f.player.current_hp == f.persistent.current_hp == 72
    assert f.persistent.potions == [None, None, None]


def test_power_healing_and_event_continuation_healing_are_not_suppressed(monkeypatch):
    f = ending(monkeypatch, event=True)
    class HealingPower(PowerInstance):
        def after_combat_victory(self, owner, combat):
            owner.heal(3)
    f.player.powers[PowerId.STRENGTH] = HealingPower(PowerId.STRENGTH, 0)
    callbacks = []
    def resume():
        callbacks.append(f.persistent.current_hp)
        f.persistent.heal(4)
        f.manager._phase = RunManager.PHASE_EVENT
    f.manager._resume_after_reward_chain = resume
    assert win(f)["player_won"]
    assert callbacks == [59]  # native power3 + relic6, synchronized before callback
    assert f.player.current_hp == 59 and f.persistent.current_hp == 63


def test_cross_combat_relic_identity_hp_and_f3_origins_persist(monkeypatch):
    first = ending(monkeypatch)
    blood = first.state.relics[0]
    deck_card = first.persistent.deck[1]
    first.combat.upgrade_card(first.state.hand[1])  # temporary F3 upgrade
    assert win(first)["player_won"] and first.persistent.current_hp == 56
    second = ending(monkeypatch, event=True, persistent=first.persistent, hp=first.persistent.current_hp)
    assert second.state.relics[0] is blood
    assert second.state.hand[1].deck_version is deck_card
    assert not second.state.hand[1].upgraded and not deck_card.upgraded
    assert win(second)["player_won"]
    assert second.player.current_hp == first.persistent.current_hp == 62
