"""Corrected lifecycle on a legitimate native treasure-acquisition prefix."""
import json
from pathlib import Path

import pytest

from scripts.investigate_relic_persistence import COLLECTION
from sts2_env.gym_env.boss_prefix import make_env, native_step
from sts2_env.gym_env.episode_trace import MethodEvents


@pytest.fixture(scope="module")
def anchor_route():
    record = json.loads((COLLECTION / "run_760010.json").read_text())
    env = make_env()
    snapshots = []
    def capture(n):
        mgr = env.unwrapped._mgr
        p = mgr.run_state.player
        c = mgr.get_combat_state()
        snapshots.append(dict(completed=n, player=p, alias=mgr.run_state.relics is p.relics,
            ids=list(p.relics), cached=list(p.relic_objects), combat=c,
            listeners=list(c.relics) if c else [], block=c.player.block if c else None))
    try:
        env.reset(seed=760010)
        capture(0)
        with MethodEvents() as events:
            for n, action in enumerate(record["actions"][:100]):
                assert env.action_masks()[action]
                native_step(env, action)
                capture(n+1)
        return dict(snapshots=snapshots, events=events.events, record=record)
    finally:
        env.close()


def test_legitimate_treasure_acquisition_and_next_noncombat_room(anchor_route):
    action = anchor_route["record"]["decisions"][96]
    assert action["action"] == 149 and action["source"] == "native-treasure"
    states = anchor_route["snapshots"]
    assert states[97]["ids"] == ["BURNING_BLOOD", "ANCHOR"]
    assert "ANCHOR" in states[98]["ids"] and states[98]["combat"] is None
    assert states[97]["player"] is states[100]["player"]


def test_acquired_effect_object_is_retained_as_live_listener(anchor_route):
    states = anchor_route["snapshots"]
    acquired = next(r for r in states[97]["cached"] if r.relic_id.name == "ANCHOR")
    assert acquired in states[100]["listeners"]
    assert next(r for r in states[100]["listeners"] if r.relic_id.name == "ANCHOR") is acquired
    assert states[100]["block"] == 10


def test_alias_remains_shared_across_native_combats(anchor_route):
    assert all(s["alias"] for s in anchor_route["snapshots"])


def test_starting_burning_blood_inventory_listeners_and_real_healing_survive(anchor_route):
    assert all("BURNING_BLOOD" in s["ids"] for s in anchor_route["snapshots"])
    assert all(any(r.relic_id.name == "BURNING_BLOOD" for r in s["listeners"])
               for s in anchor_route["snapshots"] if s["combat"] is not None)
    assert any(e["type"] == "heal" and e["scope"] == "Creature" and
               0 < e["hp_after"]-e["hp_before"] <= 6 for e in anchor_route["events"])


def test_intended_acquired_inventory_persists_into_next_combat(anchor_route):
    assert "ANCHOR" in anchor_route["snapshots"][100]["ids"]


def test_intended_anchor_opening_block_after_native_reward(anchor_route):
    assert anchor_route["snapshots"][100]["block"] >= 10


def test_anchor_component_hook_works_when_relic_is_actually_owned():
    # Explicit standalone component fixture, NOT an acquired-build sample or fix.
    from sts2_env.cards.ironclad import create_ironclad_starter_deck
    from sts2_env.core.combat import CombatState
    from sts2_env.core.rng import Rng
    from sts2_env.monsters.act1_weak import create_shrinker_beetle
    c = CombatState(player_hp=50, player_max_hp=80, deck=create_ironclad_starter_deck(), rng_seed=820001,
                    character_id="Ironclad", relics=["BURNING_BLOOD", "ANCHOR"])
    enemy, ai = create_shrinker_beetle(Rng(820001))
    c.add_enemy(enemy, ai)
    c.start_combat()
    assert c.player.block == 10
    assert {r.relic_id.name for r in c.relics} == {"BURNING_BLOOD", "ANCHOR"}


def test_only_reviewed_gameplay_files_differ_from_historical_manifest():
    from scripts.decision_diagnostics import sha
    manifest = json.loads((COLLECTION / "manifest.json").read_text())
    changed = {p.replace("\\", "/") for p,value in manifest["source"].items()
               if p.startswith("sts2_env") and sha(Path(p)) != value}
    assert changed == {"sts2_env/core/combat.py", "sts2_env/run/run_state.py"}
