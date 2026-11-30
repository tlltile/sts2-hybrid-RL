"""Read-only acquired-build audit. Replays genuine logs; no model or training."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.decision_diagnostics import sha, write
from sts2_env.gym_env.action_space import get_action_mask, action_to_potion_and_target, action_to_card_and_target
from sts2_env.gym_env.boss_prefix import make_env, native_step, state_record, open_boss_prefix, NativeCollector
from sts2_env.gym_env.combat_observation_v2 import CombatObservationV2, SCHEMA_ID, SCHEMA_HASH, MONSTERS
from sts2_env.gym_env.decision_diagnostics import check_seed, digest, stable_public, historical_matches
from sts2_env.gym_env.episode_trace import card_record, pending_choice, snapshot
from sts2_env.gym_env.observation import encode_observation, PLAYER_POWERS

BOSSES = Path("output/diagnostics/boss_prefix_collection_03")
HISTORICAL = Path("output/diagnostics/ironclad_a0_100k_stage_a_10_seeds_verified")


def card_details(card):
    return stable_public(dict(card_record(card), star_cost=card.star_cost,
        target=card.target_type.name, effect_vars=dict(card.effect_vars),
        energy_cost_x=card.has_energy_cost_x, star_cost_x=card.has_star_cost_x,
        keywords=sorted(card.keywords), combat_vars=dict(card.combat_vars)))


def power_runtime(owner):
    # Diagnostic scalar inventory, not a claim every private flag is observable.
    return {pid.name: {k: v for k,v in vars(p).items() if isinstance(v, (bool, int, float, str))}
            for pid,p in owner.powers.items()}


def native_projection(combat, actions):
    """Project actual native actions, reporting overflow instead of truncating."""
    expected, unsupported = set(), []
    choice = combat.pending_choice
    for action in actions:
        kind = action["action"]
        index = None
        if kind in ("end_turn", "confirm_choice"):
            index = 0
        elif kind == "choose":
            i = action["index"]
            if choice is not None and choice.is_multi and not choice.can_toggle(i):
                continue  # Listed candidate is not a legal toggle at current capacity.
            index = 1+i
        elif kind == "play_card":
            hand, target = action["hand_index"], action.get("target_index")
            if hand >= 10 or target is not None and target >= 5:
                unsupported.append(action)
                continue
            index = 1+hand if target is None else 11+hand*5+target
        elif kind == "use_potion":
            slot, target = action["slot_index"], action.get("target_index")
            if slot >= 9 or target is not None and target >= 5:
                unsupported.append(action)
                continue
            index = 61+slot*6+(0 if target is None else 1+target)
        if index is None or not 0 <= index < 115:
            unsupported.append(action)
        else:
            expected.add(index)
    return expected, unsupported


def inspect_combat(env, *, source, seed, step, entry=False):
    """Use the real V2 encode method on a read-only accessor to this live combat.

    The accessor supplies no invented state and cannot step/reset. This is not
    an acquired-build training adapter (the genuine run remains 237/157).
    """
    mgr = env.unwrapped._mgr
    c = mgr.get_combat_state()
    before = state_record(env)
    legacy = np.clip(encode_observation(c), -1, 10).astype(np.float32)
    receiver = SimpleNamespace(unwrapped=SimpleNamespace(combat=c))
    encoded = CombatObservationV2.encode(receiver, legacy)
    again = CombatObservationV2.encode(receiver, legacy)
    mask = get_action_mask(c)
    run_mask = env.action_masks()[:115]
    expected, unsupported = native_projection(c, mgr.get_available_actions())
    actual = set(np.flatnonzero(mask).tolist())
    semantic_missing, semantic_extra = expected-actual, actual-expected
    random_aliases, unhittable_targets = [], []
    if c.pending_choice is None:
        for hand, card in enumerate(c.hand):
            if card.target_type_for(c.player).name == "RANDOM_ENEMY":
                aliases = sorted(a for a in actual if 11+hand*5 <= a < 16+hand*5)
                if 1+hand in expected and aliases:
                    semantic_missing.discard(1+hand)
                    semantic_extra.difference_update(aliases)
                    random_aliases.append(dict(hand=hand, card=card.card_id.name, canonical=1+hand, aliases=aliases))
        for action in actual:
            if 11 <= action <= 60:
                hand, target = action_to_card_and_target(action)
                if c.hand[hand].target_type_for(c.player).name == "ANY_ENEMY" and not c.can_hit_creature(c.enemies[target]):
                    unhittable_targets.append(action)
    if encoded.shape != (285,) or not np.isfinite(encoded).all():
        raise ValueError("Invalid V2 encoding")
    if not np.array_equal(encoded, again) or not np.array_equal(encoded[:217], legacy):
        raise ValueError("Encoding repeat/prefix drift")
    if not np.array_equal(mask, run_mask) or before != state_record(env):
        raise ValueError("Audit mutated state/RNG or mask projection drifted")
    choice = c.pending_choice
    return dict(source=source, seed=seed, step=step, room=mgr._current_room_type.name,
        entry=entry, floor=mgr.run_state.total_floor, turn=c.turn_count,
        v1_sha256=hashlib.sha256(legacy.tobytes()).hexdigest(),
        v2_sha256=hashlib.sha256(encoded.tobytes()).hexdigest(), mask=sorted(actual),
        missing_native_actions=sorted(expected-actual), extra_mask_actions=sorted(actual-expected),
        semantic_missing_actions=sorted(semantic_missing), semantic_extra_actions=sorted(semantic_extra),
        random_target_aliases=random_aliases, unhittable_mask_targets=unhittable_targets,
        unsupported_native_actions=unsupported,
        deck=[card_details(card) for card in mgr.run_state.player.deck],
        hand=[card_details(card) for card in c.hand],
        discard=[card_details(card) for card in c.discard_pile],
        exhaust=[card_details(card) for card in c.exhaust_pile],
        relics=list(mgr.run_state.player.relics), relic_runtime=before["relic_runtime"],
        player=dict(hp=c.player.current_hp, max_hp=c.player.max_hp, block=c.player.block,
                    energy=c.energy, max_energy=c.max_energy, stars=c.stars,
                    powers=before["combat"]["player_powers"]),
        unencoded_player_powers=sorted(p.name for p in c.player.powers
            if p not in PLAYER_POWERS and p.name != "RINGING"),
        unencoded_enemy_powers=sorted({p.name for e in c.enemies for p in e.powers if p.name not in
            ("STRENGTH", "WEAK", "VULNERABLE", "SLOW", "TERRITORIAL", "INFESTED", "PLOW", "SLIPPERY", "MINION")}),
        enemies=before["combat"]["enemies"], unknown_monsters=sorted({e.monster_id for e in c.enemies if e.monster_id not in MONSTERS}),
        power_runtime=dict(player=power_runtime(c.player), enemies=[power_runtime(e) for e in c.enemies]),
        potions=[dict(slot=i, id=p.potion_id, usage=p.usage_type.name, target=p.target_type.name,
                      charges="single-use inventory slot; no charges field", legal_actions=[a for a in actual if a >= 61 and
                        choice is None and action_to_potion_and_target(a)[0] == i])
                 for i,p in enumerate(c.potions) if p is not None],
        choice=None if choice is None else dict(prompt=choice.prompt, purpose=choice.purpose,
            selected=sorted(choice.selected_indices), minimum=choice.min_choices, maximum=choice.max_choices,
            can_confirm=choice.can_confirm(), options=[card_details(o.card) for o in choice.options],
            source_piles=[o.source_pile for o in choice.options]),
        capacity=dict(hand=len(c.hand), enemies=len(c.enemies), live_enemies=sum(e.is_alive for e in c.enemies),
                      potion_slots=len(c.potions), candidates=choice.num_options if choice else 0))


def inspect_path(seed, actions, source, *, expected=None, historical=None):
    check_seed(seed)
    env = make_env()
    rows, signatures = [], []
    previous = None
    try:
        obs, _ = env.reset(seed=seed)
        for step in range(len(actions)+1):
            if historical is not None and step < len(actions) and not historical_matches(
                    json.loads(json.dumps(stable_public(snapshot(env)))), stable_public(historical[step]["before"])):
                raise ValueError(f"Historical public-state drift: {seed}/{step}")
            c = env.unwrapped._mgr.get_combat_state()
            if c is not None and not c.is_over:
                rows.append(inspect_combat(env, source=source, seed=seed, step=step, entry=c is not previous))
            previous = c
            if step == len(actions):
                break
            action = actions[step]
            if not 0 <= action < env.action_space.n or not env.action_masks()[action]:
                raise ValueError(f"Illegal replay action: {seed}/{step}/{action}")
            obs, reward, done, truncated, _ = native_step(env, action)
            if expected is not None:
                signature = digest(dict(state=state_record(env), observation=obs.tolist(),
                    legal=np.flatnonzero(env.action_masks()).tolist(), reward=reward, done=done, truncated=truncated))
                if signature != expected[step]:
                    raise ValueError("Collected transition drift")
            else:
                signature = hashlib.sha256(obs.tobytes()).hexdigest()
                if signature != historical[step]["observation_sha256"]:
                    raise ValueError("Historical observation drift")
            signatures.append(signature)
            if done or truncated:
                if step != len(actions)-1:
                    raise ValueError("Premature replay termination")
                break
        return rows, signatures
    finally:
        env.close()


def open_historical_entry(seed, actions):
    check_seed(seed)
    env = make_env()
    try:
        obs, info = env.reset(seed=seed)
        for action in actions:
            if not env.action_masks()[action]:
                raise ValueError("Illegal historical entry prefix")
            obs, _, done, truncated, info = native_step(env, action)
            if done or truncated:
                raise ValueError("Entry prefix terminated")
        return env, obs, info
    except BaseException:
        env.close()
        raise


def potion_branches(record, entry, actions, *, source, seed):
    """All legal entry potion actions, independently replayed, no inventory edits."""
    results = []
    for action in sorted(a for p in entry["potions"] for a in p["legal_actions"]):
        env, _, _ = open_boss_prefix(record) if record is not None else open_historical_entry(seed, actions)
        try:
            before = inspect_combat(env, source=source, seed=seed, step=len(actions), entry=True)
            native_step(env, action)
            branch = dict(source=source, seed=seed, action=action, before_potions=before["potions"], rows=[])
            # Complete only actual generated choices, using native confirmation/toggle semantics.
            for n in range(8):
                c = env.unwrapped._mgr.get_combat_state()
                if c is None or c.is_over:
                    break
                branch["rows"].append(inspect_combat(env, source=source+"/potion", seed=seed, step=n))
                choice = c.pending_choice
                if choice is None:
                    break
                legal = get_action_mask(c)
                chosen = 0 if legal[0] else next((i+1 for i in range(choice.num_options)
                    if legal[i+1] and i not in choice.selected_indices), None)
                if chosen is None:
                    raise ValueError("Native potion selection has no progress action")
                native_step(env, chosen)
            branch["choice_unresolved"] = pending_choice(env.unwrapped._mgr) is not None
            branch["after"] = state_record(env)
            results.append(branch)
        finally:
            env.close()
    return results


def terminal_continuation(record, model):
    """Bounded frozen continuation, then independent fixed-action replay."""
    env, obs, _ = open_boss_prefix(record)
    controller = NativeCollector(model)
    rows, actions, signatures = [], [], []
    prefix = len(record["actions"])
    try:
        while True:
            c = env.unwrapped._mgr.get_combat_state()
            if c is None or c.is_over:
                raise ValueError("Continuation must begin at a live Boss combat")
            rows.append(inspect_combat(env, source="boss-terminal", seed=record["seed"], step=prefix+len(actions)))
            action, _ = controller.choose(env, obs)
            if not env.action_masks()[action]:
                raise ValueError("Illegal frozen terminal action")
            actions.append(action)
            obs, reward, done, truncated, info = native_step(env, action)
            signatures.append(digest(dict(state=state_record(env), observation=obs.tolist(),
                legal=np.flatnonzero(env.action_masks()).tolist(), reward=reward, done=done, truncated=truncated)))
            if done or truncated:
                break
        result = dict(seed=record["seed"], actions=actions, reason=info["termination_reason"],
            boss_defeated=info["boss_defeated"], success=info["is_success"], rows=rows,
            final=state_record(env), final_combat_hp=c.player.current_hp,
            final_enemies=[dict(id=e.monster_id, hp=e.current_hp) for e in c.enemies])
    finally:
        env.close()
    replayed, _ = inspect_path(record["seed"], record["actions"]+actions, "boss-terminal",
        expected=record["transitions"][:prefix]+signatures)
    replayed = [dict(r, entry=False) for r in replayed if r["step"] >= prefix]
    if replayed != rows:
        raise ValueError("Terminal continuation audit drift")
    result["fixed_action_replay_verified"] = True
    return result


def summarize(rows, branches):
    entries = [r for r in rows if r["entry"] and r["room"] in ("ELITE", "BOSS")]
    aliases = []
    groups = defaultdict(list)
    for row in rows:
        groups[(row["v2_sha256"], tuple(row["mask"]))].append(row)
    for items in groups.values():
        for key in ("deck", "hand", "potions", "choice", "relic_runtime", "discard", "exhaust"):
            variants = {}
            for row in items:
                variants.setdefault(digest(row[key]), row)
            if len(variants) > 1:
                evidence = list(variants.values())[:2]
                aliases.append(dict(category=key, states=[dict(source=r["source"], seed=r["seed"],
                    step=r["step"], room=r["room"], value=r[key]) for r in evidence]))
    return dict(combat_states=len(rows), entries=entries, observed_v2_mask_aliases=aliases,
        entry_counts=dict(Counter(r["room"] for r in entries)),
        player_power_omissions=sorted({p for r in rows for p in r["unencoded_player_powers"]}),
        enemy_power_omissions=sorted({p for r in rows for p in r["unencoded_enemy_powers"]}),
        choice_prompts=dict(Counter(r["choice"]["prompt"] for r in rows if r["choice"])),
        action_discrepancies=[r for r in rows if r["missing_native_actions"] or r["extra_mask_actions"] or r["unsupported_native_actions"]],
        semantic_action_failures=[r for r in rows if r["semantic_missing_actions"] or r["semantic_extra_actions"] or
                                  r["unsupported_native_actions"] or r["unhittable_mask_targets"]],
        unknown_monsters=sorted({m for r in rows for m in r["unknown_monsters"]}),
        potion_branches=len(branches), unresolved_potion_choices=sum(b["choice_unresolved"] for b in branches),
        inventory=dict(cards=sorted({c["id"] for r in entries for c in r["deck"]}),
                       relics=sorted({p for r in entries for p in r["relics"]}),
                       potions=sorted({p["id"] for r in entries for p in r["potions"]})))


def run(output):
    output = Path(output).resolve()
    if output.parent != Path("output/diagnostics").resolve() or output.exists():
        raise ValueError("Use a fresh immediate child of output/diagnostics")
    protected = {str(p): sha(p) for root in (Path("output"), Path("docs/baselines"))
                 for p in root.rglob("*") if p.is_file()}
    sources = {str(p): sha(p) for root in (Path("sts2_env"), Path("scripts")) for p in root.rglob("*")
               if p.is_file() and p.suffix in (".py", ".json")}
    output.mkdir()
    write(output / "manifest.json", dict(schema="acquired-build-audit-1", observation_schema=SCHEMA_ID,
          observation_schema_sha256=SCHEMA_HASH, protected=protected, sources=sources,
          boss_inputs=str(BOSSES), historical_inputs=str(HISTORICAL), assessment_used=False, trained=False))
    all_rows, branches = [], []
    try:
        import torch
        from sb3_contrib import MaskablePPO
        from sts2_env.gym_env.hp_curriculum import policy_digest
        provenance = json.loads((BOSSES / "manifest.json").read_text())
        if sha(provenance["checkpoint"]) != provenance["checkpoint_sha256"]:
            raise ValueError("Frozen collector checkpoint drift")
        torch.set_num_threads(1)
        model = MaskablePPO.load(provenance["checkpoint"], device="cpu")
        initial_policy = policy_digest(model)
        terminal_results = []
        for path in sorted(BOSSES.glob("run_*.json")):
            record = json.loads(path.read_text())
            actions = record["actions"]+record["probe_actions"]
            rows, sig = inspect_path(record["seed"], actions, "boss-collection", expected=record["transitions"])
            second, other = inspect_path(record["seed"], actions, "boss-collection", expected=record["transitions"])
            if rows != second or sig != other:
                raise ValueError("Repeated acquired audit drift")
            if record["entry"] is not None:
                entry = next(r for r in rows if r["step"] == len(record["actions"]))
                branches.extend(potion_branches(record, entry, record["actions"], source="boss-collection", seed=record["seed"]))
                terminal = terminal_continuation(record, model)
                terminal_results.append(terminal)
                all_rows.extend(terminal["rows"])
                write(output / f"terminal_{record['seed']}.json", terminal)
            for entry in (r for r in rows if r["entry"] and r["room"] == "ELITE"):
                branches.extend(potion_branches(None, entry, actions[:entry["step"]], source="boss-collection", seed=record["seed"]))
            all_rows.extend(rows)
            write(output / path.name, dict(rows=rows, repeat_verified=True))
        for path in sorted(HISTORICAL.glob("seed_*.jsonl")):
            records = [json.loads(line) for line in path.read_text().splitlines()]
            seed = records[0]["seed"]
            actions = [r["action"] for r in records]
            rows, sig = inspect_path(seed, actions, "historical-v1", historical=records)
            second, other = inspect_path(seed, actions, "historical-v1", historical=records)
            if rows != second or sig != other:
                raise ValueError("Repeated historical audit drift")
            for entry in (r for r in rows if r["entry"] and r["room"] == "ELITE"):
                branches.extend(potion_branches(None, entry, actions[:entry["step"]], source="historical-v1", seed=seed))
            all_rows.extend(rows)
            write(output / f"historical_{seed}.json", dict(rows=rows, repeat_verified=True))
        branch_rows = [row for branch in branches for row in branch["rows"]]
        write(output / "potion_branches.json", branches)
        if policy_digest(model) != initial_policy:
            raise ValueError("Frozen policy changed")
        report = summarize(all_rows+branch_rows, branches)
        report["terminal_boss_results"] = [{k:v for k,v in r.items() if k not in ("rows", "final")}
                                            for r in terminal_results]
        report["frozen_checkpoint_sha256"] = provenance["checkpoint_sha256"]
        report["policy_unchanged"] = True
        write(output / "summary.json", report)
    finally:
        unchanged = all(Path(p).is_file() and sha(p) == h for p,h in protected.items())
        source_unchanged = all(sha(p) == h for p,h in sources.items())
        write(output / "preservation.json", dict(files=len(protected), unchanged=unchanged, source_unchanged=source_unchanged))
        if not unchanged or not source_unchanged:
            raise ValueError("Protected artifacts or audit source changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    run(parser.parse_args().output_dir)
