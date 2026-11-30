"""Regression checks on genuine replay recipes; no synthetic state mutation."""
import json
from pathlib import Path

import pytest

from scripts.audit_acquired_builds import (
    inspect_combat, open_historical_entry, inspect_path, potion_branches, run,
)
from sts2_env.gym_env.boss_prefix import native_step, state_record, open_boss_prefix

ROOT = Path("output/diagnostics/boss_prefix_collection_03")


def record(seed):
    path = ROOT / f"run_{seed}.json"
    if not path.exists():
        pytest.skip("Requires the genuine prefix collection")
    return json.loads(path.read_text())


def test_genuine_boss_encoding_is_passive_and_targets_remain_legal():
    data = record(760000)
    env, _, _ = open_boss_prefix(data)
    try:
        before = state_record(env)
        row = inspect_combat(env, source="test", seed=760000, step=len(data["actions"]), entry=True)
        assert before == state_record(env)
        assert row["potions"][0]["id"] == "BlockPotion"
        assert row["potions"][0]["legal_actions"] == [61]
        assert not row["semantic_missing_actions"] and not row["semantic_extra_actions"]
    finally:
        env.close()


def test_real_generated_choice_alias_survives_v2_and_mask():
    data = record(760005)
    env, _, _ = open_historical_entry(760005, data["actions"][:42])
    try:
        before = inspect_combat(env, source="test", seed=760005, step=42)
        native_step(env, data["actions"][42])
        after = inspect_combat(env, source="test", seed=760005, step=43)
        assert before["choice"]["prompt"] == "Choose a Skill card"
        assert after["choice"] is None
        assert before["v2_sha256"] == after["v2_sha256"] and before["mask"] == after["mask"]
    finally:
        env.close()


def test_real_random_target_indices_are_aliases_not_missing_gameplay():
    data = record(760015)
    actions = data["actions"]+data["probe_actions"]
    env, _, _ = open_historical_entry(760015, actions[:103])
    try:
        row = inspect_combat(env, source="test", seed=760015, step=103)
        assert row["room"] == "BOSS" and row["missing_native_actions"]
        assert row["random_target_aliases"][0]["card"] == "SWORD_BOOMERANG"
        assert not row["semantic_missing_actions"] and not row["semantic_extra_actions"]
    finally:
        env.close()


def test_genuine_skill_potion_consumption_and_choices_reproduce():
    data = record(760019)
    env, _, _ = open_boss_prefix(data)
    try:
        entry = inspect_combat(env, source="test", seed=760019, step=len(data["actions"]), entry=True)
    finally:
        env.close()
    a = potion_branches(data, entry, data["actions"], source="test", seed=760019)
    b = potion_branches(data, entry, data["actions"], source="test", seed=760019)
    assert a == b and len(a) == 1
    assert a[0]["rows"][0]["choice"]["prompt"] == "Choose a Skill card"
    assert not a[0]["choice_unresolved"]
    assert not any(a[0]["after"]["public"]["potions"])


def test_reserved_rejected_and_output_isolation(monkeypatch, tmp_path):
    import scripts.audit_acquired_builds as module
    monkeypatch.setattr(module, "make_env", lambda: pytest.fail("No reserved run construction"))
    with pytest.raises(ValueError, match="Reserved"):
        inspect_path(400000, [], "test")
    with pytest.raises(ValueError, match="fresh immediate child"):
        run(tmp_path)


def test_genuine_act1_clear_replays_through_native_victory_contract():
    path = Path("output/diagnostics/acquired_build_audit_04/terminal_760016.json")
    if not path.exists():
        pytest.skip("Requires completed frozen terminal audit")
    terminal = json.loads(path.read_text())
    env, _, _ = open_boss_prefix(record(760016))
    try:
        mgr = env.unwrapped._mgr
        for index, action in enumerate(terminal["actions"]):
            combat = mgr.get_combat_state()
            assert env.action_masks()[action]
            _, reward, done, truncated, info = native_step(env, action)
            assert env.unwrapped._mgr is mgr
            assert done == (index == len(terminal["actions"])-1)
        assert reward == 1 and not truncated
        assert info["is_success"] and info["boss_defeated"]
        assert info["termination_reason"] == "act1_boss_defeated"
        assert combat.is_over and combat.player_won and combat.player.current_hp == 30
        assert mgr.run_state.current_act_index == 0  # Not an Act 2 arrival proxy.
        assert mgr.run_state.player.current_hp == 36
    finally:
        env.close()
