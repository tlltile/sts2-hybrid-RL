"""Focused evaluation, seed scheduling, warning, and selection-loop regressions."""
import json
import warnings

import numpy as np
import pytest

from scripts.train_full_run import evaluate, make_env, make_masked_env, prepare_output_directory
from sts2_env.core.selection import CardChoiceOption, PendingCardChoice
from sts2_env.gym_env.evaluation import EvaluationSeeds, EpisodeDiagnostics, diagnostic_state
from sts2_env.run.run_manager import RunManager


def test_seed_schedule_rewinds_and_cycles():
    env = EvaluationSeeds(make_env()(), [31, 17])
    assert [env.reset()[1]["seed"] for _ in range(3)] == [31, 17, 31]
    env.rewind_evaluation_seeds()
    obs, info = env.reset()
    reference, _ = make_env()().reset(seed=31)
    np.testing.assert_array_equal(obs, reference)
    _, _, _, _, info = env.step(int(np.flatnonzero(env.get_wrapper_attr("action_masks")())[0]))
    assert info["seed"] == 31


@pytest.mark.parametrize("filename", ["final_model.zip", "tb_logs/events.out.tfevents.saved"])
def test_training_output_guard_preserves_artifacts(tmp_path, filename):
    artifact = tmp_path / filename
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_bytes(b"preserve this artifact")
    with pytest.raises(FileExistsError, match="choose a new"):
        prepare_output_directory(tmp_path)
    assert artifact.read_bytes() == b"preserve this artifact"


def test_shared_explicit_seeds_and_episode_schema():
    seeds = [10005, 10034]
    random = evaluate(None, seeds=seeds)

    class FirstLegal:
        def predict(self, obs, action_masks, deterministic):
            assert deterministic
            return np.flatnonzero(action_masks)[0], None
    other = evaluate(FirstLegal(), seeds=seeds, policy_name="test heuristic adapter")
    assert random["seeds"] == other["seeds"] == seeds
    for report in (random, other):
        for ep in report["episode_results"]:
            assert ep["steps"] == ep["length"]
            assert {"seed", "floor", "outcome", "reason", "boss_reached", "boss_defeated"} <= ep.keys()
            if ep["truncated"]:
                assert not ep["success"] and ep["outcome"] == "failure"


def selection_env(max_steps=8):
    env = make_env()()
    env.unwrapped.max_steps = max_steps
    mgr = env.unwrapped._mgr
    mgr._phase = RunManager.PHASE_CARD_REWARD
    choice = PendingCardChoice(
        prompt="Choose 2 cards to upgrade",
        options=[CardChoiceOption(card, "deck") for card in mgr.run_state.player.deck[:3]],
        resolver=lambda cards: None, min_choices=2, max_choices=2,
    )
    mgr.run_state.pending_choice = choice
    return env, choice


def test_repeated_legal_toggle_times_out_without_success():
    env, choice = selection_env()
    trace = EpisodeDiagnostics()
    for _ in range(8):
        before = diagnostic_state(env)
        obs = env.unwrapped._encode_obs()
        mask = env.action_masks()
        assert mask[3]
        next_obs, reward, terminated, truncated, info = env.step(3)
        trace.record(env, before, 3, obs, next_obs, mask, env.action_masks())
    assert truncated and not terminated and reward == -1
    assert not info["is_success"] and info["termination_reason"] == "timeout"
    assert trace.summary(True)["longest_unchanged_observation_streak"] == 7
    assert len(trace.summary(True)["tail"]) == 8


def test_distinct_legal_selections_and_confirm_clear_prompt():
    env, choice = selection_env()
    assert not env.action_masks()[0]
    for action in [1, 2]:
        assert env.action_masks()[action]
        env.step(action)
    assert choice.can_confirm() and env.action_masks()[0]
    env.step(0)
    assert env.unwrapped._mgr.run_state.pending_choice is None


@pytest.mark.parametrize("subprocess", [False, True])
def test_seeded_masked_callback_has_monitor_and_no_type_warning(tmp_path, subprocess, monkeypatch):
    pytest.importorskip("sb3_contrib")
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    from sts2_env.gym_env.evaluation_callback import SeededMaskableEvalCallback

    def factory():
        env = make_masked_env(0, evaluation_seeds=[21, 22])()
        env.unwrapped.max_steps = 3
        return env
    vec_class = SubprocVecEnv if subprocess else DummyVecEnv
    env, eval_env = vec_class([factory]), vec_class([factory])
    path = tmp_path / "episodes.jsonl"
    try:
        assert all(env.env_is_wrapped(Monitor))
        model = MaskablePPO("MlpPolicy", env, n_steps=8, batch_size=4, n_epochs=1, seed=0)
        predict = model.predict
        mask_calls = []
        def checked_predict(*args, **kwargs):
            masks = kwargs.get("action_masks")
            assert masks is not None
            actions, state = predict(*args, **kwargs)
            for action, mask in zip(np.asarray(actions).reshape(-1), np.atleast_2d(masks)):
                assert mask[int(action)]
            mask_calls.append(True)
            return actions, state
        monkeypatch.setattr(model, "predict", checked_predict)
        callback = SeededMaskableEvalCallback(eval_env, eval_freq=4, n_eval_episodes=2,
                                             episode_log_path=path, verbose=0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.learn(8, callback=callback)
        assert not any("not of the same type" in str(w.message) or "Monitor" in str(w.message)
                       for w in caught)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert [row["seed"] for row in rows] == [21, 22, 21, 22]
        assert all(row["steps"] == 3 and row["truncated"] and row["outcome"] == "failure" for row in rows)
        assert callback.use_masking
        assert mask_calls
    finally:
        env.close()
        eval_env.close()
