"""Project adapter tests; simplified victory fixtures are not performance claims."""
import hashlib
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from sts2_env.core.constants import POTION_ACTION_START
from sts2_env.core.enums import RoomType, PowerId
from sts2_env.gym_env.combat_generalization import CombatDiagnosticEnv, SCENARIOS
from sts2_env.gym_env.native_room_combat import NativeRoomCombatEnv, ROOM_VERSION, scenarios_for
from sts2_env.gym_env.run_native_combat import CombatScenario, RunNativeCombatEnv
from sts2_env.potions.base import create_potion

SOURCE = Path("output/combat_hallway_100k_seed0_29259_11153/final_model.zip")


@pytest.mark.parametrize("pool", ["hallway", "elite", "boss"])
def test_native_fixture_equivalence_all_encounters(pool):
    env = NativeRoomCombatEnv(pool=pool, hp_levels=(60,))
    diagnostic = CombatDiagnosticEnv(starting_hp=60)
    try:
        for s in scenarios_for(pool):
            options = {"scenario_id": s.scenario_id}
            a, info = env.reset(seed=720001, options=options)
            b, other = diagnostic.reset(seed=720001, options=options)
            np.testing.assert_array_equal(a, b)
            assert info["run_seed"] == other["run_seed"]
            assert info["room_initialization_version"] == ROOM_VERSION
            assert env.observation_space.contains(a)
            assert a.shape == (217,) and env.action_space.n == 115
            room = RoomType.ELITE if pool == "elite" else RoomType.BOSS if pool == "boss" else RoomType.MONSTER
            assert env.run_env._mgr._current_room_type == room
            for _ in range(3):
                np.testing.assert_array_equal(env.action_masks(), diagnostic.action_masks())
                np.testing.assert_array_equal(env.action_masks(), env.run_env.action_masks()[:115])
                action = int(np.flatnonzero(env.action_masks())[-1])
                a, ar, at, atr, _ = env.step(action)
                b, br, bt, btr, _ = diagnostic.step(action)
                np.testing.assert_array_equal(a, b)
                assert (ar, at, atr) == (br, bt, btr)
                if at:
                    break
    finally:
        env.close(); diagnostic.close()


def test_hallway_v1_default_unchanged():
    old, new = RunNativeCombatEnv(), NativeRoomCombatEnv(pool="hallway")
    options = {"scenario_id": scenarios_for("hallway")[0].scenario_id}
    try:
        a, _ = old.reset(seed=720002, options=options)
        b, _ = new.reset(seed=720002, options=options)
        np.testing.assert_array_equal(a, b)
        assert old.curriculum_version != new.curriculum_version
    finally:
        old.close(); new.close()


def test_deterministic_auto_reset_hp_and_room_streams():
    a = NativeRoomCombatEnv(pool="mixed", hp_levels=(80, 60, 40))
    b = NativeRoomCombatEnv(pool="mixed", hp_levels=(80, 60, 40))
    try:
        seen = set()
        for index in range(30):
            kwargs = {"seed": 720010} if index == 0 else {}
            ao, ai = a.reset(**kwargs)
            bo, bi = b.reset(**kwargs)
            np.testing.assert_array_equal(ao, bo)
            assert (ai["scenario_id"], ai["starting_hp"], ai["episode_seed"]) == (bi["scenario_id"], bi["starting_hp"], bi["episode_seed"])
            seen.add(ai["starting_hp"])
        assert seen == {40, 60, 80}
    finally:
        a.close(); b.close()


@pytest.mark.parametrize("group", ["elite", "boss"])
def test_verified_victory_potion_bookkeeping_and_timeout(group):
    def prepare(mgr):
        from sts2_env.cards.factory import create_card
        from sts2_env.core.enums import CardId
        mgr.run_state.player.add_potion(create_potion("ExplosiveAmpoule"))
        mgr.run_state.player.obtain_relic("Vajra")
        mgr.run_state.player.deck.append(create_card(CardId.INFLAME, upgraded=True))
    scenario = scenarios_for(group)[0]
    fixture = CombatScenario("explicit_test_fixture", group, scenario.setup, prepare)
    for limit, expected in [(2000, "combat_victory"), (1, "decision_limit")]:
        env = NativeRoomCombatEnv(scenarios=(fixture,), hp_levels=(40,), max_decisions=limit)
        try:
            env.reset(seed=720003)
            assert env.combat.player.get_power_amount(PowerId.STRENGTH) >= 1
            assert env.run_env._mgr.run_state.player.deck[-1].upgraded
            for enemy in env.combat.enemies:
                enemy.current_hp = 1
            obs, reward, done, truncated, info = env.step(POTION_ACTION_START)
            assert done and not truncated and info["termination_reason"] == expected
            assert info["is_success"] == (limit > 1)
            assert reward == (1.0 if limit > 1 else -1.0)
            assert env.combat.is_over and env.combat.player_won
            assert env.run_env._mgr.phase != env.run_env._mgr.PHASE_COMBAT
            assert env.run_env._mgr.run_state.current_act_index == 0
            assert env.combat.potions[0] is None
            assert info["combat_hp"] == 40 + info["combat_healing"] - info["hp_lost"]
            assert env.observation_space.contains(obs)
            with pytest.raises(gym.error.ClosedEnvironmentError):
                env.step(0)
        finally:
            env.close()


@pytest.mark.parametrize("s", [s for s in SCENARIOS if s.group in ("elite", "boss")])
def test_masked_full_episode_termination_and_gross_hp(s):
    env = NativeRoomCombatEnv(pool=s.group, hp_levels=(40,))
    try:
        env.reset(seed=720004, options={"scenario_id": s.scenario_id})
        rng = np.random.default_rng(17)
        for _ in range(2000):
            mask = env.action_masks()
            assert mask.any()
            obs, reward, done, truncated, info = env.step(int(rng.choice(np.flatnonzero(mask))))
            assert env.observation_space.contains(obs)
            assert not truncated
            if done:
                assert reward in (-1.0, 1.0)
                assert info["termination_reason"] in ("death", "combat_victory", "decision_limit", "combat_turn_limit")
                assert info["combat_hp"] == 40 - info["hp_lost"] + info["combat_healing"]
                break
            assert reward == 0.0
        else:
            pytest.fail("No task termination")
    finally:
        env.close()


def test_illegal_actions_capacity_and_reserved_seeds():
    env = NativeRoomCombatEnv()
    try:
        with pytest.raises(ValueError, match="reserved"):
            env.reset(seed=400000)
        assert env.run_env._mgr is None  # reserved run was never constructed
        env.reset(seed=720005)
        for action in (-1, 115, int(np.flatnonzero(env.action_masks() == 0)[0])):
            with pytest.raises(ValueError):
                env.step(action)
        assert env.steps == 0
        env.combat.enemies += [env.combat.enemies[0]] * 6
        with pytest.raises(RuntimeError, match="capacity"):
            env._check_capacity()
    finally:
        env.close()


@pytest.mark.parametrize("hp", [(), (0,), (81,), (80, 80), (True,)])
def test_invalid_hp(hp):
    with pytest.raises(ValueError):
        NativeRoomCombatEnv(hp_levels=hp)


def test_explicit_hp_option_requires_an_integer():
    env = NativeRoomCombatEnv()
    try:
        with pytest.raises(ValueError, match="Explicit HP"):
            env.reset(seed=720011, options={"starting_hp": 80.0})
    finally:
        env.close()


def test_turn_limit_is_absorbing_failure():
    env = NativeRoomCombatEnv(pool="boss", max_combat_turns=1)
    try:
        env.reset(seed=720007)
        _, reward, done, truncated, info = env.step(0)
        assert (reward, done, truncated) == (-1.0, True, False)
        assert info["termination_reason"] == "combat_turn_limit" and not info["is_success"]
    finally:
        env.close()


def test_selection_deselection_and_confirmation_semantics_preserved():
    from sts2_env.core.selection import PendingCardChoice, CardChoiceOption
    env = NativeRoomCombatEnv()
    try:
        env.reset(seed=720008)
        selected = []
        choice = PendingCardChoice("Test two-card choice", [CardChoiceOption(c, "hand") for c in env.combat.hand],
                                   lambda cards: selected.extend(cards), min_choices=2, max_choices=2)
        env.combat.pending_choice = choice
        before = env._observation()
        assert not env.action_masks()[0]
        env.step(1)
        assert choice.selected_indices == {0} and env.action_masks()[1]
        # Evidence of V1 perceptual aliasing, not an observation change.
        np.testing.assert_array_equal(before, env._observation())
        env.step(1)
        assert not choice.selected_indices
        env.step(1); env.step(2)
        assert env.action_masks()[0]
        env.step(0)
        assert len(selected) == 2 and env.combat.pending_choice is None
    finally:
        env.close()


def test_enemy_absolute_hp_alias_is_documented():
    env = NativeRoomCombatEnv(pool="boss")
    try:
        env.reset(seed=720009)
        enemy = env.combat.enemies[0]
        before = env._observation()
        enemy.max_hp *= 2; enemy.current_hp *= 2
        np.testing.assert_array_equal(before, env._observation())
    finally:
        env.close()


@pytest.mark.skipif(not SOURCE.exists(), reason="Local checkpoint not distributed")
def test_source_checkpoint_load_optimizer_masks_and_evaluation_isolation(tmp_path):
    import random
    import torch
    from scripts.train_native_rooms import evaluate
    from sts2_env.gym_env.hp_curriculum import load_continuation, policy_digest
    torch.set_num_threads(1)
    before = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    model = load_continuation(SOURCE, None, 11)
    digest = policy_digest(model)
    states = [state["step"].item() for state in model.policy.optimizer.state.values()]
    assert states and min(states) > 0
    py_state, np_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    report = evaluate(model, tmp_path, "short", "boss", (80,), (720006,),
                      dict(max_decisions=2, max_combat_turns=200))
    assert len(report["episodes"]) == 3
    assert all(r["timeout"] and not r["win"] for r in report["episodes"])
    assert policy_digest(model) == digest
    assert random.getstate() == py_state
    np.testing.assert_equal(np.random.get_state(), np_state)
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == before
