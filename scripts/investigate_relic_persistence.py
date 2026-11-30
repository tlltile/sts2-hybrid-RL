"""Observe genuine historical native actions. No controller, model or rule edits."""
from contextlib import ExitStack
from functools import wraps
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.decision_diagnostics import sha, write
from sts2_env.core.combat import CombatState
from sts2_env.core.hooks import _iter_relic_listeners
from sts2_env.gym_env.boss_prefix import make_env, native_step, state_record
from sts2_env.gym_env.decision_diagnostics import check_seed, digest
from sts2_env.relics.base import RelicId
from sts2_env.relics.registry import RELIC_REGISTRY, load_all_relics
from sts2_env.run.run_state import PlayerState

COLLECTION = Path("output/diagnostics/boss_prefix_collection_03")
ANALYSIS = Path("output/diagnostics/phase5_boss_entry_build_analysis_01/analysis.json")


def replay_observed(record):
    check_seed(record["seed"])
    load_all_relics()
    env = make_env()
    refs, labels = {}, {}
    def token(obj):
        key = id(obj)
        if key not in labels:
            refs[key] = obj  # Prevent allocator-ID reuse during this replay.
            labels[key] = f"object_{len(labels)}"
        return labels[key]
    def inventory(player):
        return dict(ids=list(player.relics), list_token=token(player.relics),
            cached_list_token=token(player.relic_objects),
            cached_objects=[dict(id=r.relic_id.name, token=token(r), enabled=r.enabled)
                            for r in player.relic_objects])
    snapshots, builds, rebuilds, effects = [], [], [], []
    index = [-1]
    original_build = CombatState._build_player_state
    @wraps(original_build)
    def build(combat, **kwargs):
        player = kwargs.get("player_state")
        before = inventory(player) if player else None
        result = original_build(combat, **kwargs)
        if player is not None:
            builds.append(dict(action_index=index[0], before=before, relics_argument=list(kwargs["relics"]),
                after=inventory(player), persistent_player_same_object=result is player,
                run_list_token=token(player.run_state.relics), run_ids=list(player.run_state.relics)))
        return result
    original_ensure = PlayerState._ensure_relic_objects
    @wraps(original_ensure)
    def ensure(player):
        before = inventory(player)
        result = original_ensure(player)
        after = inventory(player)
        if before != after:
            rebuilds.append(dict(action_index=index[0], before=before, after=after))
        return result
    def effect_wrapper(original, method):
        @wraps(original)
        def observed(relic, *args, **kwargs):
            owner = args[0] if args else kwargs.get("owner")
            hp = getattr(owner, "current_hp", None)
            result = original(relic, *args, **kwargs)
            effects.append(dict(action_index=index[0], id=relic.relic_id.name, token=token(relic),
                method=method, hp_before=hp, hp_after=getattr(owner, "current_hp", None)))
            return result
        return observed
    ids = {"BURNING_BLOOD"}
    for d in record["decisions"]:
        ids.update(d["before"]["public"]["relics"])
    def capture(completed):
        mgr = env.unwrapped._mgr
        player = mgr.run_state.player
        c = mgr.get_combat_state()
        public = state_record(env)["public"]
        snapshots.append(dict(completed=completed, phase=mgr.phase, floor=public["floor"], room=public["room"],
            route=public["route"], player_token=token(player), inventory=inventory(player),
            run_inventory=list(mgr.run_state.relics), run_list_token=token(mgr.run_state.relics),
            alias=mgr.run_state.relics is player.relics,
            active_combat=c is not None,
            combat_relics=[dict(id=r.relic_id.name, token=token(r)) for r in c.relics] if c else [],
            active_hook_listeners=[dict(id=r.relic_id.name, token=token(r)) for _,r in _iter_relic_listeners(c)] if c else [],
            combat_block=c.player.block if c else None,
            combat_powers={p.name:v.amount for p,v in c.player.powers.items()} if c else {},
            rest_options=[a.get("option_id") for a in public["available_actions"] if a["action"] == "rest_option"]))
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(CombatState, "_build_player_state", build))
            stack.enter_context(patch.object(PlayerState, "_ensure_relic_objects", ensure))
            for relic_id in ids:
                cls = RELIC_REGISTRY[RelicId[relic_id]]
                for method, value in list(vars(cls).items()):
                    if callable(value) and method.startswith(("before_", "after_", "modify_", "should_")):
                        stack.enter_context(patch.object(cls, method, effect_wrapper(value, method)))
            obs, _ = env.reset(seed=record["seed"])
            capture(0)
            for n, action in enumerate(record["actions"]):
                index[0] = n
                if not env.action_masks()[action]:
                    raise ValueError("Historical action became illegal")
                obs, reward, done, truncated, _ = native_step(env, action)
                signature = digest(dict(state=state_record(env), observation=obs.tolist(),
                    legal=np.flatnonzero(env.action_masks()).tolist(), reward=reward, done=done, truncated=truncated))
                if signature != record["transitions"][n]:
                    raise ValueError(f"Instrumented replay drift: {record['seed']}/{n}")
                capture(n+1)
        histories = []
        for before, after in zip(snapshots, snapshots[1:]):
            for acquired in after["inventory"]["ids"]:
                if acquired in before["inventory"]["ids"]:
                    continue
                ordinal = after["completed"]
                acquisition = record["decisions"][ordinal-1]
                next_room = next(s for s in snapshots[ordinal+1:] if len(s["route"]) > len(after["route"]))
                next_combat = next(s for s in snapshots[ordinal+1:] if s["active_combat"])
                lost = next((s for s in snapshots[ordinal+1:] if acquired not in s["inventory"]["ids"]), None)
                acquired_token = next(r["token"] for r in after["inventory"]["cached_objects"] if r["id"] == acquired)
                owned_effects = [e for e in effects if e["token"] == acquired_token]
                histories.append(dict(seed=record["seed"], relic=acquired, action_ordinal=ordinal,
                    action_index=ordinal-1, gym_action=acquisition["action"], source=acquisition["source"],
                    acquisition_phase=before["phase"], acquisition_room=before["room"], before=before,
                    after=after, next_room=next_room, next_combat=next_combat, first_missing=lost,
                    acquired_object_token=acquired_token, actual_effect_calls=owned_effects,
                    failing_build=[b for b in builds if lost and b["action_index"] == lost["completed"]-1],
                    failing_cache_rebuilds=[b for b in rebuilds if lost and b["action_index"] == lost["completed"]-1]))
        return dict(seed=record["seed"], histories=histories, snapshots=snapshots, builds=builds,
                    cache_rebuilds=rebuilds, effects=effects, historical_signatures_match=True)
    finally:
        env.close()


def run(output):
    output = Path(output).resolve()
    if output.exists() or output.parent != Path("output/diagnostics").resolve():
        raise ValueError("Use a fresh immediate child of output/diagnostics")
    protected = {str(p):sha(p) for root in (Path("output"), Path("docs/baselines")) for p in root.rglob("*") if p.is_file()}
    gameplay = {str(p):sha(p) for p in Path("sts2_env").rglob("*.py")}
    output.mkdir()
    write(output / "manifest.json", dict(protected=protected, gameplay_sources=gameplay, simulated_panel=False,
          method="original historical fixed actions + return-preserving scoped observers; no optimizer/model"))
    all_histories = []
    try:
        for path in sorted(COLLECTION.glob("run_*.json")):
            record = json.loads(path.read_text())
            if record["entry"] is None:
                continue
            result = replay_observed(record)
            write(output / path.name, result)
            all_histories.extend(result["histories"])
        assert len(all_histories) == 15
        assert all(h["first_missing"]["completed"] == h["next_combat"]["completed"] for h in all_histories)
        assert all(h["relic"] not in [r["id"] for r in h["next_combat"]["active_hook_listeners"]] for h in all_histories)
        write(output / "histories.json", all_histories)
    finally:
        assert all(sha(Path(p)) == h for p,h in protected.items())
        assert all(sha(Path(p)) == h for p,h in gameplay.items())
        write(output / "preservation.json", dict(files=len(protected), unchanged=True, gameplay_unchanged=True,
              panel_executed=False, trained=False))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    run(parser.parse_args().output_dir)
