"""Describe readiness or, only with explicit authorization, time a tiny seed42 pilot.

No PPO learning, community data, novel seed allocation or formal evaluation.
Repeated opened development seed42 is timing evidence only; no clear-rate estimate.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import time

from sts2_env.gym_env.card_decision_env import CardDecisionFailure, TASK_VERSION
from sts2_env.gym_env.card_policy_records import CardPolicyJournal, PolicyMetadata, training_records
from sts2_env.gym_env.card_selection_controller import (
    CHECKPOINT, CHECKPOINT_SHA256, controller_provenance, file_hash, load_frozen_combat, make_card_decision_env,
    verify_frozen_combat,
)
from sts2_env.gym_env.card_selection_observation import MANIFEST, SCHEMA_HASH, SKIP
from sts2_env.gym_env.boss_prefix import card_priority


def write(path: Path, value: dict | list) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--execute-pilot", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--max-native-decisions", type=int, default=2000)
    args = parser.parse_args()
    if args.describe:
        if args.execute_pilot:
            parser.error("Choose describe OR explicit pilot execution")
        description = dict(task=TASK_VERSION, schema_hash=SCHEMA_HASH, manifest=MANIFEST,
                           controllers=controller_provenance(), episodes_executed=0)
        if args.output is not None:
            write(args.output, description)
            print(json.dumps(dict(description=str(args.output), schema_hash=SCHEMA_HASH, episodes_executed=0)))
        else:
            print(json.dumps(description, indent=2))
        return
    if not args.execute_pilot:
        parser.error("No gameplay authorized: --execute-pilot requires separately approved pilot work")
    if args.output is None or args.seed != 42 or not 1 <= args.episodes <= 8 or not 1 <= args.max_native_decisions <= 2000:
        parser.error("Fresh --output, already-open --seed 42, 1..8 episodes and native bound 1..2000 required")
    args.output.mkdir(parents=True, exist_ok=False)
    configuration = dict(task=TASK_VERSION, scope="repeated opened seed42 development throughput ONLY; no learning or independent outcomes",
        seed=args.seed, episodes=args.episodes, max_native_decisions=args.max_native_decisions,
        schema_hash=SCHEMA_HASH, manifest=MANIFEST, controllers=controller_provenance(),
        source_hashes={str(p):file_hash(p) for p in sorted(Path("sts2_env").rglob("*.py"))},
        package_versions={p:importlib.metadata.version(p) for p in ("torch", "numpy", "gymnasium", "stable-baselines3", "sb3-contrib")})
    write(args.output / "configuration.json", configuration)
    assignments = [dict(index=i, seed=42, status="not_run") for i in range(args.episodes)]
    write(args.output / "assignments.json", assignments)
    journal = CardPolicyJournal(args.output / "card_policy.jsonl")
    env = None
    started = time.perf_counter()
    load_seconds = None
    status, error = "complete", None
    try:
        load_start = time.perf_counter()
        model = load_frozen_combat()
        load_seconds = time.perf_counter()-load_start
        env = make_card_decision_env(journal=journal, model=model,
            run_id_prefix=args.output.name+":worker0", max_native_decisions=args.max_native_decisions)
        for row in assignments:
            episode_start = time.perf_counter()
            row["status"] = "started"
            _, info = env.reset(seed=42)
            while not info.get("needs_reset", False) and not env._ended:
                public = info["public"]
                mask = env.action_masks()
                picks = [i for i in range(SKIP) if mask[i]]
                if public["deck_size"] >= 18 and mask[SKIP]:
                    action = SKIP
                elif picks:
                    action = min(picks, key=lambda i: (card_priority(public["candidates"][i]["id"]), i))
                else:
                    action = SKIP
                _, _, _, _, info = env.step_with_policy(action,
                    PolicyMetadata("fixed-native-priority-deck18-1", 0.0, None, "fixed"))
            row.update(status="completed", run_id=env.run_id, outcome=info["outcome"],
                       native_decisions=info["native_decisions"], card_decisions=info["card_decisions"],
                       seconds=time.perf_counter()-episode_start)
        verify_frozen_combat(model)
    except Exception as caught:
        status, error = "STOP_FOR_REVIEW", f"{type(caught).__name__}: {caught}"
        active = next((r for r in assignments if r["status"] == "started"), None)
        if active is not None:
            active.update(status=caught.outcome if isinstance(caught, CardDecisionFailure) else "infrastructure_error", error=error)
            if env is not None:
                active.update(run_id=env.run_id, native_decisions=env._native_steps,
                              card_decisions=env._card_steps, terminal_outcome=env.last_info.get("outcome"))
    finally:
        if env is not None:
            env.close()
        else:
            journal.close()
        write(args.output / "results.json", assignments)
        write(args.output / "card_records.json", training_records(journal.events))
        write(args.output / "receipt.json", dict(status=status, error=error, finished_utc=datetime.now(timezone.utc).isoformat(),
            seconds=time.perf_counter()-started, load_seconds=load_seconds,
            completed=sum(r["status"] == "completed" for r in assignments), assigned=args.episodes,
            native_decisions=sum(r.get("native_decisions", 0) for r in assignments),
            card_decisions=sum(r.get("card_decisions", 0) for r in assignments),
            checkpoint_preserved=file_hash(CHECKPOINT) == CHECKPOINT_SHA256,
            attempts=1, formal_training=False, formal_evaluation=False))
    if status != "complete":
        raise SystemExit("Pilot stopped: preserve evidence; no automatic retry")


if __name__ == "__main__":
    main()
