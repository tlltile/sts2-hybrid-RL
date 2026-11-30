"""Bounded compact contract/native fixtures, not policy evaluation or seed search."""
from __future__ import annotations

from copy import deepcopy

import gymnasium as gym
import numpy as np
import pytest

from tests.test_combat_card_lifecycle import scoped
from tests.test_native_structured_observation import Opaque
from sts2_env.cards import ironclad
from sts2_env.core.enums import PowerId
from sts2_env.core.rng import Rng
from sts2_env.gym_env.action_space import get_action_mask
from sts2_env.gym_env.compact_mvp_env import (
    CompactBuildCombatEnv, ENCOUNTERS, HELDOUT_BUILDS, TRAIN_BUILDS, TASK_VERSION, prepare_build,
)
from sts2_env.gym_env.compact_mvp_observation import (
    B_SIZE, CARD_NAMES, MANIFEST, OBS_SIZE, T_SIZE, CompactUnsupported, encode_compact,
)
from sts2_env.powers.common import ShrinkPower, StrengthPower
from sts2_env.powers.base import PowerInstance
from sts2_env.potions.base import create_potion
from sts2_env.cards.status import make_slimed


def public_case():
    f = scoped([ironclad.make_strike_ironclad(), ironclad.make_defend_ironclad()])
    f.persistent.relics[:] = ["BURNING_BLOOD"]
    f.state.relics = f.persistent.get_relic_objects()
    return f


def test_manifest_arithmetic_shapes_and_m0_m1_contract():
    d = MANIFEST["dimensions"]
    assert TASK_VERSION == MANIFEST["task"]
    assert d["T"] == 217 + d["header"] + np.prod(d["hand"]) + np.prod(d["enemies"]) == T_SIZE
    assert B_SIZE == 3 * (3 + 2 * len(CARD_NAMES)) and T_SIZE + B_SIZE == OBS_SIZE == 482
    f = public_case()
    a, b = encode_compact(f.combat, arm="M0"), encode_compact(f.combat, arm="M1")
    assert a.shape == b.shape == (482,) and a.dtype == b.dtype == np.float32
    np.testing.assert_array_equal(a[:T_SIZE], b[:T_SIZE])
    assert not a[T_SIZE:].any() and b[T_SIZE] == 1
    assert b[T_SIZE+1] == np.float32(2/20)
    assert b[217] == np.float32(61/100) and b[218] == np.float32(80/100)
    assert b[221] == b[222] == 0 and b[223] == b[224] == 1
    assert b[61] == 0  # unknown draw size has an explicit separate known=0
    assert b[225] == 1 and b[226] == 1 and not b[225+2:225+9].any()


def test_no_ai_draw_rng_origin_or_private_counter_reads_and_observation_purity(monkeypatch):
    f = public_case()
    before = encode_compact(f.combat)
    faces = [(card.cost, card.base_damage, dict(card.effect_vars), card.owner) for card in f.state.hand]
    f.combat.enemy_ais = f.combat.rng = f.state.draw = Opaque()
    f.combat._card_play_starts_this_turn = Opaque()
    f.player.powers[PowerId.NO_DRAW] = Opaque()
    for card in f.state.hand:
        card.deck_version = Opaque()
        card.combat_vars["private_counter"] = Opaque()
    def forbidden(*args, **kwargs):
        raise AssertionError("projection used RNG or gameplay helper")
    monkeypatch.setattr(Rng, "__init__", forbidden)
    monkeypatch.setattr(type(f.combat), "max_energy", property(forbidden))
    monkeypatch.setattr(type(f.combat), "modified_card_cost", forbidden)
    for _ in range(3):
        np.testing.assert_array_equal(before, encode_compact(f.combat))
    assert faces == [(card.cost, card.base_damage, dict(card.effect_vars), card.owner) for card in f.state.hand]
    for i in range(5):
        base = 67 + i*30
        assert not before[base+3:base+11].any() and not before[base+14:base+30].any()


def test_public_histograms_preserve_multiplicity_and_order_independence():
    f = public_case()
    copy = f.state.hand.pop()
    f.state.discard.append(copy)
    slimed = make_slimed()
    slimed.owner = f.player
    second = make_slimed()
    second.owner = f.player
    f.state.discard.extend([slimed, second])
    a = encode_compact(f.combat)
    f.state.discard.reverse()
    b = encode_compact(f.combat)
    np.testing.assert_array_equal(a, b)
    start = T_SIZE + 19
    assert a[start+1] == np.float32(3/20)
    assert a[start+3+CARD_NAMES.index("SLIMED")*2] == np.float32(2/20)


@pytest.mark.parametrize("change,field", [
    (lambda f: f.state.hand[0].add_enchantment("Sharp", 1), "card.modifier"),
    (lambda f: f.state.hand.append(ironclad.make_rampage()), "card.identity"),
    (lambda f: setattr(f.combat, "pending_choice", object()), "choice"),
    (lambda f: setattr(f.enemy, "monster_id", "VANTOM"), "enemy"),
    (lambda f: f.state.relics.clear(), "relic"),
    (lambda f: setattr(f.state.hand[0], "cost", 0), "card.face"),
    (lambda f: f.state.hand.extend([ironclad.make_defend_ironclad() for _ in range(9)]), "capacity"),
    (lambda f: f.state.discard.append(f.state.hand[0]), "zones"),
    (lambda f: f.state.potions.append(create_potion("BloodPotion")), "potion"),
    (lambda f: f.persistent.relics.append("PEN_NIB"), "relic"),
    (lambda f: f.player.powers.update({PowerId.SLOW: PowerInstance(PowerId.SLOW, 1)}), "power"),
    (lambda f: f.persistent.deck.extend([ironclad.make_defend_ironclad() for _ in range(31)]), "capacity"),
    (lambda f: setattr(f.state.hand[0], "owner", None), "card.owner"),
])
def test_support_failures_identical_in_both_arms(change, field):
    f = public_case()
    change(f)
    for arm in ("M0", "M1"):
        with pytest.raises(CompactUnsupported) as caught:
            encode_compact(f.combat, arm=arm)
        assert caught.value.field == field


def test_signed_public_power_and_f3_alias_detection():
    f = public_case()
    f.player.powers[PowerId.STRENGTH] = StrengthPower(-2)
    shrink = ShrinkPower(-1)
    shrink.amount = Opaque()  # only presence is certified, not a duration sentinel
    f.player.powers[PowerId.SHRINK] = shrink
    assert encode_compact(f.combat)[5] == np.float32(-2/20)
    assert encode_compact(f.combat)[220] == 1
    f.state.hand[0] = f.persistent.deck[0]
    with pytest.raises(CompactUnsupported, match="F3 scope alias"):
        encode_compact(f.combat)


@pytest.mark.parametrize("recipe", TRAIN_BUILDS + HELDOUT_BUILDS, ids=lambda r: r.name)
def test_native_build_acquisition_and_f3_copies(recipe, monkeypatch):
    # 42 is an existing unit/development fixture, not a new experimental allocation.
    pool = "train" if recipe in TRAIN_BUILDS else "heldout"
    env = CompactBuildCombatEnv(enabled=True, build_pool=pool)
    acquisition = []
    from sts2_env.run.run_state import PlayerState
    native = PlayerState.add_card_instance_to_deck
    def traced(player, card, source=None):
        acquisition.append(card.card_id.name)
        return native(player, card, source)
    monkeypatch.setattr(PlayerState, "add_card_instance_to_deck", traced)
    obs, info = env.reset(seed=42, options={"build_id": recipe.name})
    p, c = env.manager.run_state.player, env.combat
    if recipe.additions:
        assert acquisition[-len(recipe.additions):] == list(recipe.additions)
    else:
        assert not acquisition
    assert len(p.deck) == 10 + len(recipe.additions)
    assert sum(int(card.upgraded) for card in p.deck) == len(recipe.upgrades)
    assert p.current_hp == p.max_hp == 80 and p.gold == 99
    assert p.relics == ["BURNING_BLOOD"]
    assert all(a is not b and a.deck_version is b for a, b in zip(c.current_player_state.starting_deck, p.deck))
    assert env.observation_space.contains(obs) and info["build_id"] == recipe.name
    assert env.action_masks().any()
    np.testing.assert_array_equal(env.action_masks(), get_action_mask(c))
    with pytest.raises(CompactUnsupported, match="precede combat"):
        prepare_build(env.manager, recipe)


@pytest.mark.parametrize("encounter", tuple(ENCOUNTERS))
def test_admitted_native_active_encounters_and_paired_reset(encounter):
    a, b = CompactBuildCombatEnv(enabled=True, arm="M0"), CompactBuildCombatEnv(enabled=True, arm="M1")
    options = {"encounter_id": encounter, "build_id": "block"}
    x, _ = a.reset(seed=42, options=options)
    y, _ = b.reset(seed=42, options=options)
    np.testing.assert_array_equal(x[:T_SIZE], y[:T_SIZE])
    np.testing.assert_array_equal(a.action_masks(), b.action_masks())
    assert [(e.monster_id, e.current_hp) for e in a.combat.enemies] == [(e.monster_id, e.current_hp) for e in b.combat.enemies]
    assert a.combat.shuffle_rng.counter == b.combat.shuffle_rng.counter
    for env in (a, b):
        snapshot = (env.combat.rng.counter, env.combat.shuffle_rng.counter, deepcopy(env.manager.run_state.player.deck))
        np.testing.assert_array_equal(encode_compact(env.combat, arm=env.arm), encode_compact(env.combat, arm=env.arm))
        assert snapshot[:2] == (env.combat.rng.counter, env.combat.shuffle_rng.counter)
        assert snapshot[2] == env.manager.run_state.player.deck
    for _ in range(2):
        x, ra, ta, _, _ = a.step(0)
        y, rb, tb, _, _ = b.step(0)
        np.testing.assert_array_equal(x[:T_SIZE], y[:T_SIZE])
        np.testing.assert_array_equal(a.action_masks(), b.action_masks())
        assert (ra, ta) == (rb, tb)
        assert a.combat.shuffle_rng.counter == b.combat.shuffle_rng.counter
        if ta:
            break


def test_seed_and_opt_in_guards_precede_native_construction(monkeypatch):
    import sts2_env.gym_env.compact_mvp_env as module
    monkeypatch.setattr(module, "RunManager", lambda **kwargs: pytest.fail("native construction before guard"))
    with pytest.raises(CompactUnsupported):
        CompactBuildCombatEnv()
    env = CompactBuildCombatEnv(enabled=True)
    for seed in (None, 400000, 400099, 770000, 770039):
        with pytest.raises(CompactUnsupported):
            env.reset(seed=seed)
    assert env.attempts == len(env.failures) == 5


def test_timeout_and_native_terminal_healing(monkeypatch):
    env = CompactBuildCombatEnv(enabled=True, max_decisions=1)
    env.reset(seed=42, options={"encounter_id": "setup_shrinker_beetle_weak"})
    _, reward, ended, truncated, info = env.step(0)
    assert (reward, ended, truncated) == (-1, True, False) and info["termination_reason"] == "decision_limit"
    with pytest.raises(gym.error.ClosedEnvironmentError):
        env.step(0)
    # Explicit isolated component ending; not a policy evaluation outcome.
    from tests.test_post_combat_healing import ending
    f = ending(monkeypatch)
    live = CompactBuildCombatEnv(enabled=True)
    live.manager, live.combat, live._ended = f.manager, f.combat, False
    live.episode_seed, live.recipe, live.encounter_id = 42, TRAIN_BUILDS[0], "setup_shrinker_beetle_weak"
    _, reward, ended, truncated, info = live.step(11)
    assert (reward, ended, truncated) == (1, True, False)
    assert info["combat_hp"] == info["run_hp"] == 56


def test_unsupported_step_is_not_game_loss_or_automatic_reset():
    env = CompactBuildCombatEnv(enabled=True)
    env.reset(seed=42)
    env.combat.hand[0].add_enchantment("Sharp", 1)
    with pytest.raises(CompactUnsupported):
        env.step(0)
    assert env.steps == 0 and not env.manager.is_over and len(env.failures) == 1
    with pytest.raises(RuntimeError, match="stop and review"):
        env.step(0)


def test_turn_timeout_and_explicit_reset_schedule():
    env = CompactBuildCombatEnv(enabled=True, max_combat_turns=1, seed_schedule=[42])
    env.reset(options={"encounter_id": "setup_shrinker_beetle_weak"})
    _, reward, ended, truncated, info = env.step(0)
    assert (reward, ended, truncated) == (-1, True, False)
    assert info["termination_reason"] == "combat_turn_limit" and env.manager.is_over
    with pytest.raises(CompactUnsupported, match="schedule exhausted"):
        env.reset()


def test_generated_card_and_status_closure_through_native_turns():
    env = CompactBuildCombatEnv(enabled=True)
    env.reset(seed=42, options={"encounter_id": "setup_slimes_weak"})
    for _ in range(3):
        _, _, done, _, _ = env.step(0)
        if done:
            break
    visible = [*env.combat.hand, *env.combat.discard_pile, *env.combat.exhaust_pile]
    assert any(card.card_id.name == "SLIMED" for card in visible)
    assert np.isfinite(encode_compact(env.combat)).all()


def test_native_death_is_terminal_failure():
    env = CompactBuildCombatEnv(enabled=True)
    env.reset(seed=42, options={"encounter_id": "setup_fuzzy_wurm_crawler_weak"})
    env.combat.player.current_hp = 1  # isolated component death fixture
    _, reward, ended, truncated, info = env.step(0)
    assert (reward, ended, truncated) == (-1, True, False)
    assert info["termination_reason"] == "death" and info["run_hp"] == 0


def test_heldout_build_not_sampled_or_overridden_in_training_pool(monkeypatch):
    import sts2_env.gym_env.compact_mvp_env as module
    monkeypatch.setattr(module, "RunManager", lambda **kwargs: pytest.fail("population checked too late"))
    env = CompactBuildCombatEnv(enabled=True)
    with pytest.raises(CompactUnsupported, match="configured population"):
        env.reset(seed=42, options={"build_id": HELDOUT_BUILDS[0].name})
    assert len(env.failures) == 1


def test_repeated_native_reset_and_public_mask_failure_are_explicit():
    env = CompactBuildCombatEnv(enabled=True)
    a, ia = env.reset(seed=42)
    b, ib = env.reset(seed=42)
    np.testing.assert_array_equal(a, b)
    assert (ia["build_id"], ia["encounter_id"]) == (ib["build_id"], ib["encounter_id"])
    env.combat.hand[0].add_enchantment("Sharp", 1)
    with pytest.raises(CompactUnsupported):
        env.action_masks()
    assert len(env.failures) == 1 and not env.manager.is_over
