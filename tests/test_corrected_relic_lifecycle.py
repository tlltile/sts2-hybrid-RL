"""Targeted native-boundary and cache component tests; never repair test inventories."""
from collections import Counter
import json

import pytest

from scripts.investigate_relic_persistence import COLLECTION
from sts2_env.gym_env.boss_prefix import make_env, native_step
from sts2_env.relics.registry import create_relic_by_name
from sts2_env.run.run_manager import RunManager


def native_anchor_prefix(count=100):
    record = json.loads((COLLECTION / "run_760010.json").read_text())
    env = make_env()
    env.reset(seed=760010)
    for action in record["actions"][:count]:
        assert env.action_masks()[action]
        native_step(env, action)
    return env


def test_event_combat_entry_retains_genuinely_acquired_anchor():
    env = native_anchor_prefix(98)  # Actual native Event room, relic already acquired.
    try:
        mgr = env.unwrapped._mgr
        assert mgr.phase == mgr.PHASE_EVENT
        p = mgr.run_state.player
        anchor = next(r for r in p.relic_objects if r.relic_id.name == "ANCHOR")
        before = (p.gold, list(p.deck), list(p.potions), mgr.run_state.total_floor,
                  list(mgr.run_state.visited_map_coords), p.current_hp)
        # Isolated branch of the real native event-combat constructor; not a run outcome.
        mgr._enter_event_combat("battleworn_dummy_v1")
        c = mgr.get_combat_state()
        assert anchor in c.relics and c.player.block == 10
        assert c.current_player_state.player_state is p
        assert before == (p.gold, list(p.deck), list(p.potions), mgr.run_state.total_floor,
                          list(mgr.run_state.visited_map_coords), p.current_hp)
        assert mgr.run_state.relics is p.relics
    finally:
        env.close()


def test_multiple_relics_retained_from_real_elite_and_treasure_rewards():
    record = json.loads((COLLECTION / "run_760014.json").read_text())
    env = make_env()
    try:
        env.reset(seed=760014)
        acquired = None
        for index, action in enumerate(record["actions"][:108]):
            assert env.action_masks()[action]
            native_step(env, action)
            if index == 104:
                acquired = list(env.unwrapped._mgr.run_state.player.relic_objects)
        mgr = env.unwrapped._mgr
        c = mgr.get_combat_state()
        assert {r.relic_id.name for r in c.relics} == {"BURNING_BLOOD", "BELLOWS", "SHOVEL"}
        assert all(any(item is r for item in c.relics) for r in acquired)
        assert all(card.upgraded for card in c.hand)
        assert len({id(r) for r in c.relics}) == len(c.relics)
    finally:
        env.close()


def test_cache_reconciles_same_length_replacement_and_removal_without_resetting_others():
    mgr = RunManager(seed=820101, character_id="Ironclad")
    p = mgr.run_state.player
    p.obtain_relic("PEN_NIB")
    p.obtain_relic("ANCHOR")
    pen = next(r for r in p.relic_objects if r.relic_id.name == "PEN_NIB")
    bb = p.relic_objects[0]
    pen._attacks_played = 7
    cache = p.relic_objects
    # Explicit inventory mutation component case; native events use these list APIs.
    p.relics[-1] = "VAJRA"
    objects = p.get_relic_objects()
    assert objects is cache and objects[0] is bb and objects[1] is pen
    assert pen._attacks_played == 7
    assert [r.relic_id.name for r in objects] == p.relics
    p.relics.pop()
    assert p.get_relic_objects() == [bb, pen]
    assert p.relic_objects is cache and pen._attacks_played == 7
    assert mgr.run_state.relics is p.relics


def test_native_transform_has_no_stale_listener():
    env = native_anchor_prefix()
    try:
        mgr = env.unwrapped._mgr
        p = mgr.run_state.player
        c = mgr.get_combat_state()
        anchor = next(r for r in c.relics if r.relic_id.name == "ANCHOR")
        assert p.transform_relic(anchor, "VAJRA")
        assert anchor not in c.relics
        assert [r.relic_id.name for r in c.relics] == ["BURNING_BLOOD", "VAJRA"]
        assert c.relics is p.relic_objects
        assert p.get_relic_objects() is c.relics
    finally:
        env.close()


def test_active_cache_removal_updates_shared_listener_container():
    env = native_anchor_prefix()
    try:
        mgr = env.unwrapped._mgr
        p, c = mgr.run_state.player, mgr.get_combat_state()
        removed = next(r for r in c.relics if r.relic_id.name == "ANCHOR")
        p.relics.remove("ANCHOR")
        p.get_relic_objects()  # Operation under test, not fixture reconstruction.
        assert removed not in c.relics and c.relics is p.relic_objects
        assert [r.relic_id.name for r in c.relics] == ["BURNING_BLOOD"]
    finally:
        env.close()


def test_stateful_object_survives_multiple_normal_and_event_constructions():
    from sts2_env.core.enums import RoomType
    from sts2_env.run.reward_objects import RelicReward
    mgr = RunManager(seed=820102, character_id="Ironclad")
    # Native reward.select path in an isolated constructor-boundary fixture.
    RelicReward(mgr.run_state.player.player_id, "PEN_NIB").select(mgr)
    p = mgr.run_state.player
    pen = next(r for r in p.relic_objects if r.relic_id.name == "PEN_NIB")
    pen._attacks_played = 7  # Public saved counter witness, not an evaluation build.
    for entry in (lambda: mgr._enter_combat(RoomType.MONSTER),
                  lambda: mgr._enter_event_combat("battleworn_dummy_v1"),
                  lambda: mgr._enter_combat(RoomType.MONSTER)):
        entry()
        c = mgr.get_combat_state()
        assert next(r for r in c.relics if r.relic_id.name == "PEN_NIB") is pen
        assert pen._attacks_played == 7
        assert len({id(r) for r in c.relics}) == len(c.relics)


def test_reorder_cache_does_not_reset_counter_and_duplicate_reference_not_reused():
    mgr = RunManager(seed=820103, character_id="Ironclad")
    p = mgr.run_state.player
    p.obtain_relic("PEN_NIB")
    bb, pen = p.relic_objects
    pen._attacks_played = 9
    p.relics.reverse()
    assert p.get_relic_objects() == [pen, bb] and pen._attacks_played == 9
    p.relic_objects.append(pen)  # Corrupt-cache component witness; never run data.
    assert p.get_relic_objects() == [pen, bb]
