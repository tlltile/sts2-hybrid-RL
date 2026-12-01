"""Seed42 native Event components; combat doubles test dispatch, not PPO quality."""
from __future__ import annotations

import copy

import gymnasium as gym
import numpy as np
import pytest

from tests import test_state_aware_shop_event as s2b
from tests.test_phase_s2c_event_coverage import fixture, guard_component_origins
from sts2_env.cards.factory import create_card
from sts2_env.core.enums import CardId
from sts2_env.core.selection import CardChoiceOption, PendingCardChoice
from sts2_env.events import shared
from sts2_env.gym_env.boss_prefix import rng_receipt
from sts2_env.gym_env.state_aware_shop_event import StateAwareShopEventController, UnsupportedStrategicState
from sts2_env.run.reward_objects import RemoveCardReward, UpgradeCardsReward


class CombatDouble:
    def __init__(self, *, end_turn=False):
        self.end_turn = end_turn
        self.calls = 0

    def predict(self, obs, *, action_masks, deterministic):
        assert len(obs) == 217 and len(action_masks) == 115 and deterministic
        self.calls += 1
        legal = np.flatnonzero(action_masks)
        attacks = [a for a in legal if 0 < a <= 60]  # Ten card slots × six targets.
        return (0 if self.end_turn else attacks[0] if attacks else legal[0]), None


def choose_step(env, c):
    d = c.choose(env, s2b.observation(env))
    return d, c.step(env, d)


def enter_fight(env, c, *, bound=12):
    mgr = env.unwrapped._mgr
    commands = []
    for _ in range(bound):
        if mgr.phase == mgr.PHASE_COMBAT:
            return commands
        d, result = choose_step(env, c)
        commands.append(s2b.command(d))
        assert not result[2] and not result[3]
    pytest.fail('Event did not reach combat within component bound')


@pytest.mark.parametrize('hp,expected', [(1, 'rest'), (26, 'rest'), (27, 'trudge_on'), (60, 'trudge_on')])
def test_dense_margin_preserved_and_low_hp_gets_deterministic_native_fallback(hp, expected):
    env = fixture('DenseVegetation', hp=hp)
    try:
        c = s2b.controller()
        before = copy.deepcopy(env.menu().public), rng_receipt(env)
        a = c.choose(env, s2b.observation(env))
        assert a == c.choose(env, s2b.observation(env))
        assert s2b.command(a)['option_id'] == expected
        assert (env.menu().public, rng_receipt(env)) == before
        trudge = next(row for row in a.explanation['scores'] if row['command']['option_id'] == 'trudge_on')
        assert trudge['eligible'] == (hp >= 27)
    finally:
        env.close()


def test_dense_resumed_fight_and_combat_choice_delegate_exactly():
    env = fixture('DenseVegetation', hp=1, potions=('FirePotion',))
    try:
        c = s2b.controller()
        d, _ = choose_step(env, c)
        assert s2b.command(d)['option_id'] == 'rest'
        p = env.unwrapped._mgr.run_state.player
        assert p.current_hp == 25
        c = s2b.controller()  # Resume at mandatory fight page, without policy history.
        d, _ = choose_step(env, c)
        assert s2b.command(d)['option_id'] == 'fight'
        mgr = env.unwrapped._mgr
        combat = mgr.get_combat_state()
        assert len(combat.enemies) == 4 and mgr._event_model is None
        assert len(p.deck) == 10 and p.gold == 200
        assert [x.potion_id for x in combat.potions if x] == ['FirePotion']
        c = s2b.controller()  # Resume in combat; no structured menu call is needed.
        obs = s2b.observation(env)
        expected = c.baseline.choose(env, obs)
        d = c.choose(env, obs)
        assert (d.action, d.source) == expected and d.source == 'frozen-combat-v1'
        selected = []
        combat.pending_choice = PendingCardChoice(
            prompt='Synthetic combat continuation',
            options=[CardChoiceOption(card=combat.hand[0], source_pile='hand')],
            resolver=lambda cards: selected.extend(cards), purpose='discard')
        obs = s2b.observation(env)
        expected = c.baseline.choose(env, obs)
        d = c.choose(env, obs)
        assert (d.action, d.source) == expected and d.source == 'choice-progress'
        c.step(env, d)
        assert selected and combat.pending_choice is None
    finally:
        env.close()


@pytest.mark.parametrize('purpose,recreate', [('upgrade', False), ('upgrade', True), ('remove', False)])
def test_dense_rest_hook_choices_resume_without_fictitious_trudge_cost(monkeypatch, purpose, recreate):
    original = shared.execute_rest_site_heal

    def with_reward(player, **kwargs):
        healed = original(player, **kwargs)
        cls = UpgradeCardsReward if purpose == 'upgrade' else RemoveCardReward
        player.run_state.pending_rewards.append(cls(player.player_id, count=1, cards=player.deck[:2]))
        return healed

    monkeypatch.setattr(shared, 'execute_rest_site_heal', with_reward)
    env = fixture('DenseVegetation', hp=1)
    try:
        c = s2b.controller()
        choose_step(env, c)
        assert env.menu().public['choice']['purpose'] == purpose
        if recreate:
            c = s2b.controller()
        enter_fight(env, c)
        p = env.unwrapped._mgr.run_state.player
        assert p.current_hp == 25 and p.gold == 200
        assert len(p.deck) == (9 if purpose == 'remove' else 10)
    finally:
        env.close()


def test_dense_recreated_ambiguous_low_hp_removal_fails_closed(monkeypatch):
    original = shared.execute_rest_site_heal

    def with_reward(player, **kwargs):
        healed = original(player, **kwargs)
        player.run_state.pending_rewards.append(RemoveCardReward(player.player_id, cards=player.deck[:2]))
        return healed

    monkeypatch.setattr(shared, 'execute_rest_site_heal', with_reward)
    env = fixture('DenseVegetation', hp=1)
    try:
        choose_step(env, s2b.controller())
        before = copy.deepcopy(env.menu().public), rng_receipt(env)
        # No public history survives this recreation; removal could be Trudge.
        with pytest.raises(UnsupportedStrategicState, match='Deferred'):
            s2b.controller().choose(env, s2b.observation(env))
        assert (env.menu().public, rng_receipt(env)) == before
    finally:
        env.close()


def test_dense_recreated_interrupted_trudge_keeps_current_hp_guard():
    env = fixture('DenseVegetation', hp=60)
    try:
        choose_step(env, s2b.controller())
        env.unwrapped._mgr.run_state.player.current_hp = 11
        before = copy.deepcopy(env.menu().public), rng_receipt(env)
        with pytest.raises(UnsupportedStrategicState, match='Deferred'):
            s2b.controller().choose(env, s2b.observation(env))
        assert (env.menu().public, rng_receipt(env)) == before
    finally:
        env.close()


@pytest.mark.parametrize('win', [True, False])
def test_dense_native_victory_death_and_resource_persistence(win):
    # Synthetic high-damage starter deck for a bounded native victory; the
    # losing double ends turns. Neither double estimates frozen PPO performance.
    cards = [create_card(CardId.STRIKE_IRONCLAD) for _ in range(10)]
    if win:
        for card in cards:
            card.base_damage = 1000
    env = fixture('DenseVegetation', hp=1, cards=cards, potions=('BlockPotion',))
    try:
        c = StateAwareShopEventController(CombatDouble(end_turn=not win))
        assert [a['option_id'] for a in enter_fight(env, c)] == ['rest', 'fight']
        mgr = env.unwrapped._mgr
        p = mgr.run_state.player
        for _ in range(80):
            if mgr.phase == mgr.PHASE_MAP_CHOICE:
                assert win and not mgr.is_over
                break
            d, result = choose_step(env, c)
            assert d.source == 'frozen-combat-v1'
            if result[2] or result[3]:
                assert not win and result[2] and not result[3]
                assert result[4]['termination_reason'] == 'death' and p.current_hp == 0
                with pytest.raises(gym.error.ClosedEnvironmentError):
                    c.choose(env, result[0])
                break
        else:
            pytest.fail('Bounded native combat did not terminate')
        assert p.gold == 200 and len(p.deck) == 10
        assert 'BURNING_BLOOD' in p.relics
        assert [x.potion_id for x in p.held_potions()] == ['BlockPotion']
        if win:
            assert p.current_hp > 0 and c._owner is None
            # Dense suppresses default combat gold/cards; no fabricated rewards.
            obs = s2b.observation(env)
            d = c.choose(env, obs)
            assert (d.action, d.source) == c.baseline.choose(env, obs)
    finally:
        env.close()


@pytest.mark.parametrize('recreate', [False, True])
def test_future_unlisted_identity_holes_duplicates_and_interrupted_reward(recreate, monkeypatch):
    env = fixture('TheFutureOfPotions', potions=('DexterityPotion', 'DexterityPotion', 'DexterityPotion'))
    try:
        mgr = env.unwrapped._mgr
        p = mgr.run_state.player
        # Regenerate native offers with an actual empty middle slot.
        p.remove_potion(1)
        mgr._event_options = mgr._event_model.generate_initial_options(mgr.run_state)
        before = list(p.potions), p.gold, p.current_hp, list(p.relics), len(p.deck)
        c = s2b.controller()
        with monkeypatch.context() as patch:
            patch.setattr(mgr._event_model, 'get_rng', lambda *_: pytest.fail('No future RNG access'))
            a = c.choose(env, s2b.observation(env))
            assert a == c.choose(env, s2b.observation(env))
        assert s2b.command(a)['option_id'] == 'trade_0'
        c.step(env, a)
        assert p.potions[0] is None and p.potions[2] is before[0][2]
        assert p.can_remove_potions  # Native finish hook restored the flag.
        if recreate:
            c = s2b.controller()
        s2b_commands = []
        for _ in range(4):
            if mgr.phase == mgr.PHASE_MAP_CHOICE:
                break
            d, result = choose_step(env, c)
            s2b_commands.append(d)
            assert not result[2] and not result[3]
        assert mgr.phase == mgr.PHASE_MAP_CHOICE and s2b_commands
        assert (p.gold, p.current_hp, p.relics) == before[1:4]
        assert len(p.deck) == before[4] + 1 and p.deck[-1].upgraded
        assert len(p.held_potions()) == 1  # Cost charged exactly once across resume.
    finally:
        env.close()


@pytest.mark.parametrize('mode', ['empty', 'label', 'description', 'disabled'])
def test_future_unresolved_native_menu_has_no_fabricated_skip(mode):
    env = fixture('TheFutureOfPotions', potions=() if mode == 'empty' else ('DexterityPotion', 'DexterityPotion'))
    try:
        mgr = env.unwrapped._mgr
        for option in mgr._event_options:
            if mode == 'label': option.label = 'Trade a hidden potion'
            elif mode == 'description': option.description += ' and lose HP'
            elif mode == 'disabled': option.enabled = False
        before = copy.deepcopy(env.menu().public), rng_receipt(env)
        with pytest.raises(UnsupportedStrategicState):
            s2b.controller().choose(env, s2b.observation(env))
        assert (env.menu().public, rng_receipt(env)) == before
    finally:
        env.close()


def test_future_stale_trade_rejected_before_charging():
    env = fixture('TheFutureOfPotions', potions=('DexterityPotion', 'DexterityPotion'))
    try:
        c = s2b.controller()
        d = c.choose(env, s2b.observation(env))
        p = env.unwrapped._mgr.run_state.player
        p.remove_potion(0)
        before = copy.deepcopy(env.menu().public), rng_receipt(env)
        with pytest.raises(ValueError, match='Stale'):
            c.step(env, d)
        assert (env.menu().public, rng_receipt(env)) == before and len(p.deck) == 10
    finally:
        env.close()
