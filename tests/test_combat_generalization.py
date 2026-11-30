import numpy as np
import pytest

from sts2_env.core.enums import RoomType
from sts2_env.gym_env.combat_generalization import (
    CombatDiagnosticEnv, SCENARIOS, evaluate_episode, summarize,
)
from sts2_env.gym_env.run_native_combat import RunNativeCombatEnv


def test_hallway_fixture_matches_original_v1():
    base, fixture = RunNativeCombatEnv(), CombatDiagnosticEnv()
    options = {"scenario_id": SCENARIOS[0].scenario_id}
    a, ai = base.reset(seed=200000, options=options)
    b, bi = fixture.reset(seed=200000, options=options)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ai["action_mask"], bi["action_mask"])
    assert ai["run_seed"] == bi["run_seed"]
    for _ in range(5):
        action = int(np.flatnonzero(base.action_masks())[-1])
        a = base.step(action)
        b = fixture.step(action)
        np.testing.assert_array_equal(a[0], b[0])
        assert a[1:4] == b[1:4]
    base.close()
    fixture.close()


@pytest.mark.parametrize("group,room,floor", [("elite", RoomType.ELITE, 8), ("boss", RoomType.BOSS, 16)])
def test_native_room_context_and_seed_reproducibility(group, room, floor):
    env = CombatDiagnosticEnv(starting_hp=40)
    scenario = next(s for s in SCENARIOS if s.group == group)
    options = {"scenario_id": scenario.scenario_id}
    a, _ = env.reset(seed=200003, options=options)
    mask = env.action_masks()
    assert env.run_env._mgr._current_room_type == room
    assert env.run_env._mgr.run_state.total_floor == floor
    assert env.combat.player.current_hp == 40
    assert env.combat.player.max_hp == 80
    assert len(env.run_env._mgr.run_state.player.deck) == 10
    assert env.combat.relics
    b, _ = env.reset(seed=200003, options=options)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(mask, env.action_masks())
    env.close()


def test_random_masked_replay_and_deadline_failure():
    env = CombatDiagnosticEnv(max_decisions=1)
    a = evaluate_episode(env, None, SCENARIOS[0], 200000, 80, "random")
    b = evaluate_episode(env, None, SCENARIOS[0], 200000, 80, "random")
    assert a == b
    assert a["decisions"] == 1 and a["timeout"] and not a["win"]
    assert a["reason"] == "decision_limit"
    assert summarize([a, b], ("policy",))[0]["timeout_rate"] == 1
    env.close()


def test_hp_loss_accounting_matches_native_health_events():
    env = CombatDiagnosticEnv(starting_hp=20)
    row = evaluate_episode(env, None, SCENARIOS[0], 200000, 20, "random")
    assert row["final_hp"] == 20 - row["hp_lost"] + row["combat_healing"]
    assert row["decisions"] == sum(row["action_counts"].values())
    env.close()


@pytest.mark.parametrize("hp", [0, 81])
def test_invalid_hp_rejected(hp):
    with pytest.raises(ValueError):
        CombatDiagnosticEnv(starting_hp=hp)
