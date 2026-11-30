"""Frozen pilot traces and replay feasibility. No training or interface changes.

python -m scripts.decision_diagnostics --output-dir output/diagnostics/decision_audit_01
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from sts2_env.gym_env.decision_diagnostics import replay_prefix, trace_combat

PILOT = Path("output/elite_pilot_v1_seed11_25k")
PREFIXES = Path("output/diagnostics/ironclad_a0_100k_stage_a_10_seeds_verified")
CASES = (("bygone_effigy_elite", 730008), ("byrdonis_elite", 730003),
         ("byrdonis_elite", 730007), ("byrdonis_elite", 730017),
         ("overgrowth_crawlers", 730000), ("ruby_raiders_normal", 730012),
         ("bygone_effigy_elite", 730000), ("phrog_parasite_elite", 730000))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)


def run(output):
    import torch
    from sb3_contrib import MaskablePPO
    from scripts.train_full_run import make_env
    from sts2_env.gym_env.native_room_combat import NativeRoomCombatEnv, ROOM_SCENARIOS
    from sts2_env.gym_env.hp_curriculum import policy_digest

    output = Path(output).resolve()
    # Never allow a destination under an existing experiment, even a new child.
    root = Path("output").resolve()
    diagnostic_root = root / "diagnostics"
    if output.parent != diagnostic_root:
        raise ValueError("Use a fresh immediate child of output/diagnostics")
    if output.exists():
        raise FileExistsError(output)
    if any("setup_" + scenario not in {s.scenario_id for s in ROOM_SCENARIOS} for scenario, _ in CASES):
        raise ValueError("Unknown diagnostic scenario")
    protected = {str(p): sha(p) for base in (root, Path("docs/baselines"))
                 for p in base.rglob("*") if p.is_file()}
    source = {str(p): sha(p) for base in (Path("sts2_env"), Path("scripts"))
              for p in base.rglob("*.py")}
    output.mkdir()
    write(output / "inputs.json", dict(protected=protected, source=source))
    torch.set_num_threads(1)
    provenance = json.loads((PILOT / "frozen_comparison/provenance.json").read_text())
    checkpoints = dict(source=Path(provenance["source_selection"]["checkpoint"]),
                       control=PILOT / "arms/control/final_model.zip",
                       elite=PILOT / "arms/elite/final_model.zip")
    traces, replay, interventions = [], [], []
    try:
        for label, checkpoint in checkpoints.items():
            if sha(checkpoint) != provenance["checkpoints"][label]:
                raise ValueError("Frozen checkpoint provenance mismatch")
            model = MaskablePPO.load(checkpoint, device="cpu")
            policy_before = policy_digest(model)
            env = NativeRoomCombatEnv(pool="mixed", hp_levels=(80,), max_decisions=2000,
                                      max_combat_turns=200)
            try:
                if model.observation_space != env.observation_space or model.action_space != env.action_space:
                    raise ValueError("Frozen checkpoint interface mismatch")
                for scenario, seed in CASES:
                    scenario = "setup_" + scenario
                    with (output / f"{label}_{scenario}_{seed}.jsonl").open("x", encoding="utf-8") as stream:
                        result = trace_combat(env, model, seed, scenario, stream)
                    pool = "elite" if scenario.endswith("elite") else "hallway"
                    frozen = json.loads((PILOT / f"frozen_comparison/{label}_{pool}.json").read_text())
                    expected = next(r for r in frozen["episodes"] if r["scenario"] == scenario and r["seed"] == seed)
                    if any(result[k] != expected[k] for k in ("run_seed", "reason", "win", "decisions")):
                        raise ValueError(f"Frozen episode drift: {label} {scenario} {seed}")
                    traces.append(dict(model=label, **result))
                    trace_path = output / f"{label}_{scenario}_{seed}.jsonl"
                    records = [json.loads(line) for line in trace_path.read_text().splitlines()]
                    for index, row in enumerate(records):
                        if row["decision"]["type"] != "end_turn":
                            continue
                        for alternative in row["legal"]:
                            if alternative["type"] != "card":
                                continue
                            forced = [r["action"] for r in records[:index]] + [alternative["action"]]
                            name = f"cf_{label}_{scenario}_{seed}_{index+1}_{alternative['action']}.jsonl"
                            with (output / name).open("x", encoding="utf-8") as stream:
                                counterfactual = trace_combat(env, model, seed, scenario, stream, forced_prefix=forced)
                            interventions.append(dict(model=label, scenario=scenario, seed=seed,
                                step=index+1, alternative=alternative, original_win=result["win"],
                                continuation=counterfactual, trace=name))
                if policy_digest(model) != policy_before:
                    raise ValueError("Frozen policy changed")
            finally:
                env.close()
        # All ten pre-existing full-run traces, including deaths; no success filtering.
        for path in sorted(PREFIXES.glob("seed_*.jsonl")):
            records = [json.loads(line) for line in path.read_text().splitlines()]
            seed = records[0]["seed"]
            actions = [r["action"] for r in records]
            a = replay_prefix(make_env(), seed, actions)
            b = replay_prefix(make_env(), seed, actions)
            if a != b:
                raise ValueError(f"Repeated native replay drift: {path}")
            # Public endpoint parity with historical trace; snapshots are not save files.
            from sts2_env.gym_env.decision_diagnostics import stable_public, historical_matches
            historical = historical_matches(a["final"], stable_public(records[-1]["after"]))
            historical_observations = a["observation_hashes"] == [r["observation_sha256"] for r in records]
            historical_entries = all(historical_matches(entry["state"],
                stable_public(records[entry["prefix_length"]]["before"])) and
                entry["legal"] == records[entry["prefix_length"]]["legal_actions"] for entry in a["entries"])
            write(output / f"prefix_{seed}.json", dict(source=str(path), source_sha256=sha(path),
                  actions=actions, **a, repeat_parity=True, historical_endpoint_parity=historical,
                  historical_observation_parity=historical_observations, historical_entry_parity=historical_entries))
            replay.append(dict(seed=seed, entries=len(a["entries"]), rooms=[e["room"] for e in a["entries"]],
                               historical_endpoint_parity=historical,
                               historical_observation_parity=historical_observations,
                               historical_entry_parity=historical_entries, repeat_parity=True))
        write(output / "summary.json", dict(schema="decision-audit-v1", traces=traces, replay=replay,
              interventions=interventions,
              assessment_used=False, trained=False, synthetic_combat_traces=True,
              limitations=["Legal unplayed cards do not establish an action mistake",
                           "Unblocked damage is not actual HP loss on overkill",
                           "Repeat replay checks fixed-action transitions, not every possible RNG branch",
                           "Prefixes are replay recipes, not resumable snapshots; no acquired-build trainer added"]))
    finally:
        unchanged = all(Path(p).is_file() and sha(p) == h for p, h in protected.items())
        write(output / "preservation.json", dict(checked_files=len(protected), unchanged=unchanged))
        if not unchanged:
            raise RuntimeError("Protected artifacts changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    run(parser.parse_args().output_dir)
