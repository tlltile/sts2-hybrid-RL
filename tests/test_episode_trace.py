"""Diagnostic instrumentation must not affect V1 environment transitions."""
import io
import hashlib
import json

import numpy as np
import pytest

from scripts.train_full_run import make_env
from sts2_env.core.creature import Creature
from sts2_env.gym_env.episode_trace import MethodEvents, snapshot, trace_episode


class FirstLegal:
    def predict(self, obs, action_masks, deterministic):
        return int(np.flatnonzero(action_masks)[0]), None


def test_trace_matches_uninstrumented_rollout():
    env = make_env()()
    env.unwrapped.max_steps = 8
    model = FirstLegal()
    stream = io.StringIO()
    report = trace_episode(env, model, 10000, stream)
    reference = make_env()()
    reference.unwrapped.max_steps = 8
    obs, _ = reference.reset(seed=10000)
    for row in map(json.loads, stream.getvalue().splitlines()):
        assert row["action"] in row["legal_actions"]
        old_combat = reference.unwrapped._mgr.get_combat_state()
        obs, reward, terminated, truncated, info = reference.step(row["action"])
        assert obs.shape == (237,) and reference.action_space.n == 157
        assert (reward, terminated, truncated) == (row["reward"],row["terminated"],row["truncated"])
        assert hashlib.sha256(obs.tobytes()).hexdigest() == row["observation_sha256"]
        expected = snapshot(reference, terminal_combat=old_combat if terminated or truncated else None)
        assert json.loads(json.dumps(expected)) == row["after"]
        np.testing.assert_array_equal(env.observation_space.low, reference.observation_space.low)
    assert json.loads(json.dumps(report["final"])) == json.loads(json.dumps(expected))
    assert report["reason"] == "timeout" and not report["success"]
    assert report["steps"] == 8


def test_method_observers_restore_and_record_actual_hp():
    original = Creature.heal
    creature = Creature(max_hp=80, current_hp=70, is_player=True)
    with pytest.raises(RuntimeError):
        with MethodEvents() as observer:
            assert creature.lose_hp(5) == 5
            assert creature.heal(100) == 15
            assert [e["actual"] for e in observer.events] == [5,15]
            raise RuntimeError("probe")
    assert Creature.heal is original


def test_potion_observer_preserves_keyword_signature():
    env = make_env()()
    from sts2_env.core.enums import RoomType
    env.unwrapped._mgr._enter_room(RoomType.MONSTER)
    combat = env.unwrapped._mgr.get_combat_state()
    with MethodEvents() as observer:
        assert combat.use_potion(slot=0) is False  # empty starter inventory
        assert observer.events[-1]["type"] == "potion_attempt"
        assert not observer.events[-1]["result"]


def test_frozen_checkpoint_trace_matches_saved_results(tmp_path):
    """One real episode; evaluation only, no optimizer or checkpoint writes."""
    from pathlib import Path
    pytest.importorskip("sb3_contrib")
    checkpoint = Path("output/ironclad_a0_sparse_100k/final_model.zip")
    if not checkpoint.exists():
        pytest.skip("Local trained checkpoint is not part of the repository")
    import torch
    from sb3_contrib import MaskablePPO
    torch.set_num_threads(1)
    model = MaskablePPO.load(checkpoint, device="cpu")
    expected = json.loads(checkpoint.with_name("final_evaluation.json").read_text())["episode_results"][0]
    env = make_env()()
    with (tmp_path / "episode.jsonl").open("w") as stream:
        actual = trace_episode(env, model, 10000, stream)
    for key in ("steps", "floor", "success", "reason", "truncated", "boss_reached", "boss_defeated"):
        assert actual[key] == expected[key]


def test_dict_observation_trace_is_diagnostic_only():
    env=make_env(observation_version="v2")()
    env.unwrapped.max_steps=5
    stream=io.StringIO()
    summary=trace_episode(env,FirstLegal(),10000,stream,include_combat_diagnostics=True)
    rows=[json.loads(line) for line in stream.getvalue().splitlines()]
    assert len(rows)==5 and summary["truncated"] and not summary["success"]
    assert all(len(row["observation_sha256"])==64 for row in rows)
    assert all(row["action"] in row["legal_actions"] for row in rows)
