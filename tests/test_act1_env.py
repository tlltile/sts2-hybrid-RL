"""Project regressions for the Act 1 task, leaving gameplay fixtures isolated."""
import gymnasium
import numpy as np
import pytest

from sts2_env.core.enums import RoomType
from sts2_env.gym_env.act1_env import Act1Env
from sts2_env.gym_env.run_env import STS2RunEnv
from scripts.train_full_run import make_env, make_masked_env, random_baseline, evaluate


def boss_env(max_steps=2000):
    env = Act1Env(STS2RunEnv(max_steps=max_steps))
    env.reset(seed=7)
    env.unwrapped._mgr._enter_room(RoomType.BOSS)
    return env


def finish_combat(env, monkeypatch, *, won=True, lose_run=False):
    """Drive a real combat-end transition without relying on a random boss win."""
    mgr = env.unwrapped._mgr
    combat = mgr.get_combat_state()

    def finish(action):
        combat.is_over = True
        combat.player_won = won
        mgr._resolve_combat_end()
        if lose_run:
            mgr.run_state.lose_run()
    monkeypatch.setattr(env.unwrapped, "_step_combat", finish)


def test_boss_victory_and_reset(monkeypatch):
    env = boss_env()
    finish_combat(env, monkeypatch)
    _, reward, terminated, truncated, info = env.step(0)
    assert (reward, terminated, truncated, info["is_success"]) == (1, True, False, True)
    assert info["act"] == 0
    assert info["boss_reached"] and info["boss_defeated"]
    assert not env.unwrapped._mgr.player_won  # full run was not won
    with pytest.raises(gymnasium.error.ClosedEnvironmentError):
        env.step(0)
    _, info = env.reset(seed=8)
    assert not info["is_success"]
    env.step(int(np.flatnonzero(env.action_masks())[0]))


@pytest.mark.parametrize("won,limit,lose_run", [(False, 2000, False), (True, 1, False), (True, 2000, True)])
def test_death_timeout_and_run_failure_are_not_success(monkeypatch, won, limit, lose_run):
    env = boss_env(limit)
    finish_combat(env, monkeypatch, won=won, lose_run=lose_run)
    _, reward, terminated, truncated, info = env.step(0)
    assert reward == -1 and not info["is_success"]
    if won:
        assert info["boss_reached"] and info["boss_defeated"]
    assert terminated or truncated


def test_reaching_boss_is_not_success():
    env = boss_env()
    _, reward, terminated, truncated, info = env.step(0)
    assert not info["is_success"]
    assert not terminated and not truncated and reward == 0


def test_real_boss_killing_action():
    # Only the fixture is simplified; dispatch, combat end, rewards, and wrapper
    # all execute their normal implementations.
    from sts2_env.cards.ironclad_basic import make_strike_ironclad
    from sts2_env.core.constants import MAX_HAND_SIZE
    env = boss_env()
    combat = env.unwrapped._mgr.get_combat_state()
    combat.hand[:] = [make_strike_ironclad()]
    for enemy in combat.enemies:
        enemy.current_hp = 1
        enemy.block = 0
    for target in range(len(combat.enemies)):
        action = 1 + MAX_HAND_SIZE + target
        assert env.action_masks()[action]
        _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
        combat.energy = 3
        combat.hand[:] = [make_strike_ironclad()]
    assert terminated and not truncated and info["is_success"]


@pytest.mark.parametrize("room,act", [(RoomType.MONSTER, 0), (RoomType.ELITE, 0), (RoomType.BOSS, 1)])
def test_other_victories_do_not_clear_act1(monkeypatch, room, act):
    env = boss_env()
    mgr = env.unwrapped._mgr
    mgr._current_room_type = room
    mgr.run_state.current_act_index = act
    finish_combat(env, monkeypatch)
    _, _, terminated, truncated, info = env.step(0)
    assert not info["is_success"] and not terminated and not truncated


def test_act_transition_is_not_success():
    env = make_env()()
    mgr = env.unwrapped._mgr
    mgr.run_state.enter_act(1)
    mgr._enter_map_choice()
    _, _, _, _, info = env.step(int(np.flatnonzero(env.action_masks())[0]))
    assert not info["is_success"]


def test_combat_turn_timeout_is_failure():
    env = boss_env()
    env.unwrapped.max_combat_turns = 0
    _, reward, terminated, truncated, info = env.step(0)
    assert terminated and not truncated
    assert reward == -1 and not info["is_success"]


def test_factories_and_unsupported_shaping():
    assert isinstance(make_env()(), Act1Env)
    assert isinstance(make_env(act_count=3)(), STS2RunEnv)
    with pytest.raises(ValueError):
        make_env(reward_shaping=True)
    with pytest.raises(ValueError):
        make_env(act_count=2)


def test_baseline_reproducible_and_records_lengths():
    first = random_baseline(n_episodes=3)
    assert first == random_baseline(n_episodes=3)
    assert len(first["episode_lengths"]) == 3
    assert first["maximum_floor"] == max(e["floor"] for e in first["episode_results"])


def test_model_receives_mask_and_illegal_action_rejected():
    class IllegalPolicy:
        def predict(self, obs, action_masks, deterministic):
            return np.flatnonzero(action_masks == 0)[0], None
    with pytest.raises(ValueError, match="masked action"):
        evaluate(IllegalPolicy(), n_episodes=1)


def test_maskable_training_and_evaluation_smoke(tmp_path):
    pytest.importorskip("sb3_contrib")
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
    from stable_baselines3.common.vec_env import DummyVecEnv
    def short_env():
        env = make_masked_env(0)()
        env.unwrapped.max_steps = 3
        return env
    env = DummyVecEnv([short_env])
    eval_env = DummyVecEnv([short_env])
    try:
        model = MaskablePPO("MlpPolicy", env, n_steps=8, batch_size=4, n_epochs=1, seed=0)
        callback = MaskableEvalCallback(eval_env, eval_freq=8, n_eval_episodes=1, warn=False)
        model.learn(8, callback=callback)
    finally:
        env.close()
        eval_env.close()
