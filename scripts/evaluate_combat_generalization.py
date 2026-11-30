"""Reproducible frozen checkpoint/random comparison; never calls learn()."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from sts2_env.gym_env.combat_generalization import (
    SCENARIOS, CombatDiagnosticEnv, evaluate_episode, summarize,
)
from sts2_env.gym_env.run_native_combat import TASK_VERSION


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_metric_tables(report, directory):
    for key in ("by_type_hp", "by_encounter_hp"):
        rows = report[key]
        with (directory / (key + ".csv")).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows({**row, "reasons": json.dumps(row["reasons"], sort_keys=True)} for row in rows)


_MODELS = {}


def initialize_worker(paths):
    torch.set_num_threads(1)
    for name, path in paths.items():
        _MODELS[name] = MaskablePPO.load(path, device="cpu")
        _MODELS[name].policy.set_training_mode(False)


def evaluate_batch(task):
    name, hp, scenario_index, seeds = task
    env = CombatDiagnosticEnv(starting_hp=hp)
    try:
        return [evaluate_episode(env, _MODELS.get(name), SCENARIOS[scenario_index],
                                 seed, hp, name) for seed in seeds]
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed-start", type=int, default=200000)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--hp", type=int, nargs="+", default=[80, 60, 40, 20])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.seeds < 1 or args.workers < 1 or len(set(args.hp)) != len(args.hp):
        parser.error("Need positive seed count and unique HP levels")
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    seen = set(range(10000, 10100))  # Earlier full-run and combat evaluation panel.
    for path in args.source.rglob("*.monitor.csv"):
        with path.open(encoding="utf-8") as stream:
            rows = csv.DictReader(line for line in stream if not line.startswith("#"))
            for row in rows:
                for field in ("episode_seed", "run_seed"):
                    if row.get(field): seen.add(int(row[field]))
    if seen.intersection(seeds):
        raise ValueError("Held-out episode seeds overlap recorded training/evaluation seeds")
    paths = dict(final=args.source / "final_model.zip",
                 best=args.source / "best_model" / "best_model.zip")
    # Protect every source artifact, including logs and evaluation results.
    hashes = {str(p): digest(p) for p in args.source.rglob("*") if p.is_file()}
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    models = {name: MaskablePPO.load(path, device="cpu") for name, path in paths.items()}
    metadata = {}
    env = CombatDiagnosticEnv()
    for name, model in models.items():
        if model.observation_space != env.observation_space or model.action_space != env.action_space:
            raise ValueError("Checkpoint interface mismatch")
        if getattr(model, "combat_task_version", None) != TASK_VERSION:
            raise ValueError("Checkpoint task mismatch")
        model.policy.set_training_mode(False)
        metadata[name] = dict(path=str(paths[name]), sha256=hashes[str(paths[name])],
            timesteps=model.num_timesteps, observation=str(model.observation_space),
            actions=str(model.action_space), task=model.combat_task_version)
    weights = [model.policy.state_dict() for model in models.values()]
    metadata["weights_exactly_equal"] = all(torch.equal(weights[0][k], weights[1][k]) for k in weights[0])
    metadata["maximum_weight_difference"] = max(float((weights[0][k]-weights[1][k]).abs().max()) for k in weights[0])
    # Also reject collisions between held-out internal run seeds and old seeds.
    for seed in seeds:
        env.reset(seed=seed, options={"scenario_id": SCENARIOS[0].scenario_id})
        if env.run_env._mgr.run_state.seed in seen:
            raise ValueError("Held-out internal run seed overlaps old recorded seeds")
    env.close()
    rows = []
    tasks = [(name, hp, index, seeds) for name in list(models) + ["random"]
             for hp in args.hp for index in range(len(SCENARIOS))]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker,
                             initargs=(paths,)) as pool:
        with (args.output / "episodes.jsonl").open("x", encoding="utf-8") as stream:
            for index, batch in enumerate(pool.map(evaluate_batch, tasks)):
                for row in batch:
                    stream.write(json.dumps(row) + "\n")
                rows.extend(batch)
                stream.flush()
                if (index + 1) % len(SCENARIOS) == 0:
                    print(f"Completed {tasks[index][0]}, HP={tasks[index][1]}: {len(rows)} cumulative episodes", flush=True)
    after = {str(p): digest(p) for p in args.source.rglob("*") if p.is_file()}
    if hashes != after:
        raise AssertionError("Source artifacts changed during evaluation")
    evaluations = np.load(args.source / "eval_logs" / "evaluations.npz")
    rewards = evaluations["results"].mean(axis=1)
    best_index = int(np.argmax(rewards))
    report = dict(seeds=seeds, hp=args.hp, checkpoints=metadata,
        preserved_source_sha256=hashes, source_unchanged=True,
        previous_best=dict(first_highest_mean_reward=float(rewards[best_index]),
            timestep=int(evaluations["timesteps"][best_index]),
            timesteps=evaluations["timesteps"].tolist(), mean_rewards=rewards.tolist()),
        by_type_hp=summarize(rows, ("policy", "encounter_type", "starting_hp")),
        by_encounter_hp=summarize(rows, ("policy", "encounter_type", "scenario", "starting_hp")),
        coverage=dict(max_enemies=max(r["max_enemies"] for r in rows),
            max_hand=max(r["max_hand"] for r in rows),
            selection_decisions=sum(r["selection_steps"] for r in rows),
            max_candidates=max(r["max_candidates"] for r in rows),
            hidden_alive_enemy_states=sum(r["hidden_alive_enemy_states"] for r in rows),
            clipped_states=sum(r["clipped_states"] for r in rows),
            unencoded_player_powers=sorted({p for r in rows for p in r["unencoded_player_powers"]}),
            unencoded_enemy_powers=sorted({p for r in rows for p in r["unencoded_enemy_powers"]}),
            unencoded_intents=sorted({p for r in rows for p in r["unencoded_intents"]})))
    with (args.output / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    write_metric_tables(report, args.output)
    print(json.dumps(dict(checkpoints=metadata, best=report["previous_best"], coverage=report["coverage"]), indent=2))


if __name__ == "__main__":
    main()
