import io
import json

import numpy as np
import pytest

from sts2_env.core.enums import PowerId
from sts2_env.gym_env.decision_diagnostics import (
    check_seed, combat_snapshot, coverage, replay_prefix, stable_public, trace_combat,
)
from sts2_env.gym_env.native_room_combat import NativeRoomCombatEnv


class LastLegal:
    def predict(self, obs, *, action_masks, deterministic):
        assert deterministic
        return np.flatnonzero(action_masks)[-1], None


@pytest.mark.parametrize("seed", [400000, 400050, 400099])
def test_reserved_rejected_before_factory(seed):
    def forbidden():
        raise AssertionError("Factory must not be called")
    with pytest.raises(ValueError, match="Reserved"):
        replay_prefix(forbidden, seed, [])


def test_derived_seed_rejection(monkeypatch):
    class Rng:
        def integers(self, *args):
            return 400001
    monkeypatch.setattr(np.random, "default_rng", lambda seed: Rng())
    with pytest.raises(ValueError, match="Reserved"):
        check_seed(730000)


def test_trace_is_passive_and_terminal_state_retained():
    a = NativeRoomCombatEnv(pool="elite", max_decisions=15)
    b = NativeRoomCombatEnv(pool="elite", max_decisions=15)
    stream = io.StringIO()
    try:
        result = trace_combat(a, LastLegal(), 730000, "setup_phrog_parasite_elite", stream)
        rows = [json.loads(line) for line in stream.getvalue().splitlines()]
        obs, _ = b.reset(seed=730000, options={"scenario_id": "setup_phrog_parasite_elite"})
        for row in rows:
            assert stable_public(combat_snapshot(b.combat)) == stable_public(row["before"])
            np.testing.assert_array_equal(obs, row["observation"])
            obs, reward, done, truncated, info = b.step(row["action"])
            assert stable_public(combat_snapshot(b.combat)) == stable_public(row["after"])
            assert (reward, done, truncated) == (row["reward"], row["terminated"], row["truncated"])
        assert result["reason"] == info["termination_reason"]
        assert "INFESTED" in result["missing"]["enemy_powers"]
        assert result["final_enemies"] == rows[-1]["after"]["enemies"]
        forced_stream = io.StringIO()
        forced = trace_combat(b, LastLegal(), 730000, "setup_phrog_parasite_elite", forced_stream,
                              forced_prefix=[r["action"] for r in rows[:3]])
        forced_rows = [json.loads(line) for line in forced_stream.getvalue().splitlines()]
        assert stable_public(forced_rows) == stable_public(rows)
        assert forced["reason"] == result["reason"]
    finally:
        a.close()
        b.close()


def test_slow_counter_alias_and_audit_do_not_mutate():
    from sts2_env.gym_env.observation import encode_observation
    env = NativeRoomCombatEnv(pool="elite")
    try:
        env.reset(seed=730000, options={"scenario_id": "setup_bygone_effigy_elite"})
        c = env.combat
        enemy = c.enemies[0]
        before = encode_observation(c)
        slow = enemy.powers[PowerId.SLOW]
        slow._slow_amount += 3  # Synthetic alias witness, never a natural-build claim.
        np.testing.assert_array_equal(before, encode_observation(c))
        assert combat_snapshot(c)["enemies"][0]["powers"]["SLOW"]["slow_cards_this_turn"] == 3
        assert "SLOW" in coverage(c)["enemy_powers"]
        np.testing.assert_array_equal(before, encode_observation(c))
    finally:
        env.close()


def test_prefix_repeat_and_illegal_action():
    from scripts.train_full_run import make_env
    factory = make_env()
    env = factory()
    try:
        env.reset(seed=10000)
        action = int(np.flatnonzero(env.action_masks())[0])
    finally:
        env.close()
    assert replay_prefix(factory, 10000, [action]) == replay_prefix(factory, 10000, [action])
    with pytest.raises(ValueError, match="Illegal prefix"):
        replay_prefix(factory, 10000, [0])


def test_existing_output_refused(tmp_path):
    from scripts.decision_diagnostics import run
    with pytest.raises(ValueError, match="fresh immediate child"):
        run(tmp_path)


def test_historical_schema_comparison_rejects_drift():
    from sts2_env.gym_env.decision_diagnostics import historical_matches
    assert historical_matches({"card": {"id": "BASH", "damage": 8}}, {"card": {"id": "BASH"}})
    assert not historical_matches({"card": {"id": "BASH"}}, {"card": {"id": "STRIKE"}})
    assert not historical_matches({"cards": []}, {"cards": ["BASH"]})
