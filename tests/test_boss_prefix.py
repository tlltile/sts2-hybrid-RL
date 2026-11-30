import copy

import numpy as np
import pytest

from sts2_env.gym_env.boss_prefix import (
    NativeCollector, collect, make_env, replay, rng_receipt, route_costs, native_step,
)


class EndTurn:
    def predict(self, obs, **kwargs):
        return 0, None


def test_failed_run_is_recorded_and_replays_without_policy():
    record = collect(760000, NativeCollector(EndTurn()))
    assert record["entry"] is None and record["actions"]
    assert record["reason"] == "death"
    assert replay(record) and replay(record)
    tampered = copy.deepcopy(record)
    tampered["transitions"][0] = "bad"
    with pytest.raises(ValueError, match="integrity drift"):
        replay(tampered)


def test_reserved_seed_rejected_before_native_construction(monkeypatch):
    import sts2_env.gym_env.boss_prefix as module
    monkeypatch.setattr(module, "make_env", lambda: pytest.fail("Must not construct a reserved run"))
    with pytest.raises(ValueError, match="Reserved"):
        collect(400010, NativeCollector(None))


def test_visible_route_avoids_elite_and_stays_on_edges():
    from sts2_env.map.map_point import MapPoint, MapCoord
    from sts2_env.core.enums import MapPointType
    elite = MapPoint(MapCoord(0, 1), MapPointType.ELITE)
    rest = MapPoint(MapCoord(1, 1), MapPointType.REST_SITE)
    class Map:
        def get_point(self, coord):
            return elite if coord.col == 0 else rest
    costs = route_costs([{"coord": (0, 1)}, {"coord": (1, 1)}], Map())
    assert costs[1] < costs[0]
    env = make_env()
    try:
        obs, _ = env.reset(seed=760000)
        action, _ = NativeCollector(None).choose(env, obs)
        assert env.action_masks()[action]
        moves = env.unwrapped._mgr.get_available_actions()
        assert action-115 in range(len(moves))
        before = rng_receipt(env)
        NativeCollector(None).choose(env, obs)
        assert before == rng_receipt(env)
    finally:
        env.close()


def test_choice_controller_confirms_without_deselecting():
    from sts2_env.core.selection import PendingCardChoice, CardChoiceOption
    env = make_env()
    try:
        obs, _ = env.reset(seed=760000)
        mgr = env.unwrapped._mgr
        mgr.run_state.pending_choice = PendingCardChoice("test", [
            CardChoiceOption(card, "deck") for card in mgr.run_state.player.deck[:2]],
            lambda cards: None, min_choices=1, max_choices=2, selected_indices={0})
        assert NativeCollector(None).choose(env, obs) == (0, "choice-confirm")
    finally:
        env.close()


def test_engine_errors_cannot_masquerade_as_deaths():
    import logging
    class Broken:
        def step(self, action):
            logging.getLogger("sts2_env.gym_env.run_env").error("test engine fault")
            return None, -1, True, False, {}
    with pytest.raises(RuntimeError, match="engine error"):
        native_step(Broken(), 0)


def test_actual_collected_boss_entry_and_tampering():
    import json
    from pathlib import Path
    path = Path("output/diagnostics/boss_prefix_collection_02/run_760000.json")
    if not path.exists():
        pytest.skip("Run bounded collector first to test real acquired Boss entry")
    record = json.loads(path.read_text())
    assert record["entry"] is not None
    assert record["entry"]["state"]["public"]["floor"] == 16
    assert replay(record)
    from sts2_env.gym_env.boss_prefix import open_boss_prefix, boss_entry
    env, obs, _ = open_boss_prefix(record)
    try:
        assert boss_entry(env)
        assert env.unwrapped._step_count == len(record["actions"])
        assert obs.tolist() == record["entry"]["observation"]
        manager = env.unwrapped._mgr
        env.step(record["probe_actions"][0])
        assert env.unwrapped._mgr is manager
    finally:
        env.close()
    record["entry"]["state"]["public"]["gold"] += 1
    with pytest.raises(ValueError, match="entry integrity"):
        replay(record)
