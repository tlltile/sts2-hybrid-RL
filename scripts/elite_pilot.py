"""Matched exploratory Elite pilot. Default prepares a plan; never auto-trains.

Training requires an explicit train-control/train-elite stage. No game changes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from scripts.compare_hp_runs import paired_statistics, verify_evaluation
from scripts.train_native_rooms import evaluate, write_json
from sts2_env.core.rng import INT_MAX_EXCLUSIVE
from sts2_env.gym_env.hp_curriculum import load_continuation, policy_digest, source_hashes, worker_seed
from sts2_env.gym_env.native_room_combat import scenarios_for

REPO = Path(__file__).resolve().parents[1]
DEFAULT_INDEX = "output/overnight_hp_pipeline/sessions/20261031T045557Z_46e25389/hp_evaluation_index.json"
DIAGNOSTIC_SEEDS = tuple(range(730000, 730020))
SMOKE_SEEDS = (750000,)
BUDGET = 26624  # 13 complete rollouts: 4 workers * 512 decisions.
SEED = 11


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_source(index_path):
    index = read(index_path)
    entries = [e for e in index["runs"] if e["arm"] == "curriculum"]
    if len(entries) != 3 or {e["seed"] for e in entries} != {1, 2, 3}:
        raise ValueError("Require exactly three completed Curriculum final candidates")
    candidates = []
    for entry in entries:
        run = Path(index["experiment"]) / f"curriculum_seed{entry['seed']}"
        checkpoint = run / "final_model.zip"
        selection = read(Path(entry["evaluation"]) / "selection.json")
        report = read(Path(entry["evaluation"]) / "final.json")
        verify_evaluation(report)
        if (selection["candidate_protocol"] != "final" or selection["assessment_used"]
                or not selection["source_unchanged"] or source_hashes(run) != selection["source_sha256"]):
            raise ValueError("HP final validation provenance mismatch")
        if len(selection["candidates"]) != 1:
            raise ValueError("Source selection must compare finals only")
        candidate = selection["candidates"][0]
        if (candidate["candidate"] != "final" or sha(checkpoint) != entry["checkpoint_sha256"]
                or candidate["checkpoint_sha256"] != entry["checkpoint_sha256"]
                or not np.isclose(candidate["macro_win_rate"], report["macro_win_rate"])):
            raise ValueError("Validation does not describe the frozen final checkpoint")
        candidates.append(dict(seed=entry["seed"], checkpoint=str(checkpoint.resolve()),
                               checkpoint_sha256=sha(checkpoint), macro_win_rate=report["macro_win_rate"]))
    chosen = sorted(candidates, key=lambda c: (-c["macro_win_rate"], c["seed"]))[0]
    return chosen, sorted(candidates, key=lambda c: c["seed"]), Path(index["experiment"])


def fingerprint():
    files = list((REPO / "sts2_env").rglob("*.py")) + [Path(__file__), REPO / "scripts/train_native_rooms.py"]
    return {str(p.relative_to(REPO)): sha(p) for p in files}


def command(checkpoint, output, arm, smoke=False):
    if arm not in ("control", "elite"):
        raise ValueError("Unknown arm")
    return [sys.executable, "-B", "-m", "scripts.train_native_rooms", "--checkpoint", str(checkpoint),
            "--output-dir", str(output), "--mode", "train", "--pool", "hallway" if arm == "control" else "elite",
            "--hp", "80", "--seed", str(SEED), "--total-timesteps", "256" if smoke else str(BUDGET),
            "--n-envs", "4", "--n-steps", "64" if smoke else "512", "--batch-size", "256", "--n-epochs", "10",
            "--max-decisions", "32" if smoke else "2000", "--max-combat-turns", "200",
            "--validation-seeds", "1" if smoke else "10"]


def prepare(root, index_path):
    chosen, candidates, experiment = select_source(index_path)
    # Require a fresh output tree outside every source artifact directory.
    root = root.resolve()
    if REPO / "output" not in root.parents:
        raise ValueError("Pilot root must be a new child of repository/output")
    protected_roots = [experiment.resolve(), REPO / "output/combat_hallway_100k_seed0_29259_11153"]
    if any(p == root or p in root.parents or root in p.parents for p in protected_roots):
        raise ValueError("Pilot root overlaps protected training artifacts")
    model = load_continuation(chosen["checkpoint"], None, SEED)
    if model.num_timesteps != 200704 or not model.policy.optimizer.state:
        raise ValueError("Unexpected source lifetime or missing optimizer state")
    protected = {str(p): sha(p) for directory in protected_roots for p in directory.rglob("*") if p.is_file()}
    protected.update({str(REPO / p): sha(REPO / p) for p in
                      ("docs/hp_multiseed_comparison.md", "docs/elite_boss_readiness.md")})
    root.mkdir(parents=True, exist_ok=False)
    manifest = dict(protocol="elite-pilot-matched-v1", chosen=chosen, candidates=candidates,
        source_selection="highest existing HP-validation macro among Curriculum finals; lowest seed on exact tie",
        initial_policy_sha256=policy_digest(model), source_timesteps=model.num_timesteps,
        source_n_updates=model._n_updates,
        source_optimizer_steps=sorted({int(s["step"].item()) for s in model.policy.optimizer.state.values() if "step" in s}),
        training_seed=SEED, worker_seeds=[worker_seed(SEED, i) for i in range(4)],
        additional_steps=BUDGET, expected_lifetime=model.num_timesteps + BUDGET,
        diagnostic_seeds=DIAGNOSTIC_SEEDS, smoke_seeds=SMOKE_SEEDS,
        hp=80, observation_size=217, action_size=115, assessment_used=False,
        protected=protected, protected_roots=[str(p) for p in protected_roots], code_sha256=fingerprint())
    write_json(root / "plan.json", manifest)
    return manifest


def check_plan(root):
    plan = read(root / "plan.json")
    if plan["protocol"] != "elite-pilot-matched-v1" or plan["code_sha256"] != fingerprint():
        raise ValueError("Pilot implementation changed; review and prepare a new root")
    if (plan["additional_steps"] != BUDGET or plan["diagnostic_seeds"] != list(DIAGNOSTIC_SEEDS)
            or plan["smoke_seeds"] != list(SMOKE_SEEDS) or plan["training_seed"] != SEED):
        raise ValueError("Pilot protocol mismatch")
    if any(not Path(p).is_file() or sha(p) != digest for p, digest in plan["protected"].items()):
        raise ValueError("Protected artifact changed")
    current = {str(p) for directory in plan["protected_roots"] for p in Path(directory).rglob("*") if p.is_file()}
    if current - set(plan["protected"]):
        raise ValueError("Protected artifact tree gained files")
    if sha(plan["chosen"]["checkpoint"]) != plan["chosen"]["checkpoint_sha256"]:
        raise ValueError("Source checkpoint changed")
    return plan


def train_arm(root, plan, arm, smoke=False):
    output = root / ("smoke" if smoke else "arms") / arm
    if output.exists():
        raise FileExistsError(f"Refusing to resume/replace {output}")
    output.parent.mkdir(exist_ok=True)
    argv = command(plan["chosen"]["checkpoint"], output, arm, smoke)
    log = root / f"{'smoke_' if smoke else ''}{arm}_console.log"
    start = perf_counter()
    with log.open("x", encoding="utf-8") as stream:
        subprocess.run(argv, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT, check=True)
    elapsed = perf_counter() - start
    verify_arm(output, plan, arm, smoke)
    write_json(root / f"{'smoke_' if smoke else ''}{arm}_timing.json",
               dict(seconds=elapsed, argv=argv, additional_steps=256 if smoke else BUDGET))
    check_plan(root)


def verify_arm(output, plan, arm, smoke=False):
    config, completion = read(output / "config.json"), read(output / "completion.json")
    budget, n_steps = (256, 64) if smoke else (BUDGET, 512)
    expected = dict(mode="train", pool="hallway" if arm == "control" else "elite", hp=[80], seed=SEED,
        total_timesteps=budget, n_envs=4, n_steps=n_steps, batch_size=256, n_epochs=10,
        max_decisions=32 if smoke else 2000, max_combat_turns=200,
        checkpoint_sha256=plan["chosen"]["checkpoint_sha256"], initial_policy_sha256=plan["initial_policy_sha256"],
        source_timesteps=plan["source_timesteps"], source_n_updates=plan["source_n_updates"],
        source_optimizer_steps=plan["source_optimizer_steps"], worker_seeds=plan["worker_seeds"],
        expected_additional_timesteps=budget, assessment_used=False,
        observation_schema="combat-prefix-217-v1", action_schema="run-prefix-115-v1",
        validation_seeds=list(range(710000, 710001 if smoke else 710010)))
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("Arm config is incompatible with the matched protocol")
    if (not completion["trained"] or completion["additional_timesteps"] != budget
            or completion["lifetime_timesteps"] != plan["source_timesteps"] + budget
            or not read(output / "source_preservation.json")["unchanged"]):
        raise ValueError("Incomplete or incompatible continuation")
    for path, digest in config["source_code_sha256"].items():
        if sha(path) != digest:
            raise ValueError("Training source code drift")
    model = load_continuation(output / "final_model.zip", None, SEED)
    rollouts = budget // (4 * n_steps)
    if (model.num_timesteps != plan["source_timesteps"] + budget
            or model._n_updates != plan["source_n_updates"] + rollouts * 10):
        raise ValueError("Checkpoint update/budget mismatch")
    optimizer_steps = {int(s["step"].item()) for s in model.policy.optimizer.state.values() if "step" in s}
    expected_steps = {n + rollouts * 10 * (4 * n_steps // 256) for n in plan["source_optimizer_steps"]}
    if optimizer_steps != expected_steps:
        raise ValueError("Optimizer state was reset or update count differs")
    if not smoke and not (output / "checkpoints/additional_25000.zip").is_file():
        raise ValueError("Missing independent 25K checkpoint")
    # Reject collisions before opening diagnostics; never silently choose new seeds.
    forbidden = set(DIAGNOSTIC_SEEDS) | set(range(300000, 300020)) | set(range(400000, 400100))
    forbidden |= {int(np.random.default_rng(s).integers(0, INT_MAX_EXCLUSIVE)) for s in tuple(forbidden)}
    monitors = list((output / "train_logs").glob("*.monitor.csv"))
    if len(monitors) != 4:
        raise ValueError("Missing training worker Monitor logs")
    for path in monitors:
        with path.open(encoding="utf-8") as stream:
            for row in csv.DictReader(line for line in stream if not line.startswith("#")):
                if any(int(row[key]) in forbidden for key in ("episode_seed", "run_seed")):
                    raise ValueError("Training/diagnostic seed collision; stop and review")
    return config


def compare(reports):
    rows, paired = [], []
    for pool in ("hallway", "elite"):
        for arm in ("source", "control", "elite"):
            report = reports[arm, pool]
            rows.extend(dict(arm=arm, **r) for r in report["by_type_hp"])
        for label, a, b in (("elite_minus_control", "control", "elite"),
                            ("control_minus_source", "source", "control"),
                            ("elite_minus_source", "source", "elite")):
            paired.extend(dict(comparison=label, pool=pool, **r) for r in
                          paired_statistics(reports[a, pool], reports[b, pool], ("scenario",)))
    lines = ["# Matched Elite pilot frozen final comparison", "",
        "HP80; deterministic masked scalar actions; identical scenarios and seeds. Finals only.", "",
        "| Arm | Pool | n | Win % | Gross HP loss | Final HP | Turns | Decisions | Timeout % |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['arm']} | {r['encounter_type']} | {r['n']} | {100*r['win_rate']:.2f} | {r['mean_hp_lost']:.2f} | {r['mean_final_hp']:.2f} | {r['mean_turns']:.2f} | {r['mean_decisions']:.2f} | {100*r['timeout_rate']:.2f} |")
    lines += ["", "## Paired encounter differences", "",
        "Positive win differences favor the first named arm; negative HP-loss differences favor it.", "",
        "| Comparison | Pool | Encounter | n | Win delta pp | Gross HP-loss delta | Turns delta | Decisions delta | Timeout delta pp |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in paired:
        lines.append(f"| {r['comparison']} | {r['pool']} | {r['scenario']} | {r['n']} | {r['win_rate_difference_pp']:+.2f} | {r['difference_hp_lost']:+.2f} | {r['difference_turns']:+.2f} | {r['difference_decisions']:+.2f} | {100*r['difference_timeout']:+.2f} |")
    deltas = {}
    for pool in ("hallway", "elite"):
        stats = {r["arm"]: r for r in rows if r["encounter_type"] == pool}
        deltas[pool] = {f"{a}_minus_{b}_pp": 100*(stats[a]["win_rate"]-stats[b]["win_rate"])
                       for a,b in (("elite","control"),("elite","source"),("control","source"))}
    lines += ["", "## Interpretation", "",
        f"Elite minus control: {deltas['elite']['elite_minus_control_pp']:+.2f} pp Elite wins; {deltas['hallway']['elite_minus_control_pp']:+.2f} pp hallway wins.",
        f"Elite arm minus frozen source hallway wins: {deltas['hallway']['elite_minus_source_pp']:+.2f} pp.",
        "Inspect encounter regressions and HP loss alongside win rates. This single continuation seed cannot establish statistical significance or noninferiority.",
        "The common source was selected on reused HP validation; the new panel is exploratory and must not become an iterative tuning target.",
        "Synthetic starter-build, fixed-80-HP generalization only; no evidence of acquired-build, Boss or end-to-end Act 1 success. Assessment remains closed.",
        "Review these results before replication, budget increases or curriculum expansion."]
    return dict(overall=rows, paired_encounters=paired, deltas=deltas), "\n".join(lines) + "\n"


def evaluate_finals(root, plan):
    configs = [verify_arm(root / "arms" / arm, plan, arm) for arm in ("control", "elite")]
    if configs[0]["inherited_ppo"] != configs[1]["inherited_ppo"]:
        raise ValueError("Unmatched PPO hyperparameters")
    output = root / "frozen_comparison"
    output.mkdir(exist_ok=False)
    reports = {}
    for arm in ("source", "control", "elite"):
        checkpoint = Path(plan["chosen"]["checkpoint"]) if arm == "source" else root / "arms" / arm / "final_model.zip"
        model = load_continuation(checkpoint, None, SEED)
        for pool in ("hallway", "elite"):
            reports[arm, pool] = evaluate(model, output, f"{arm}_{pool}", pool, (80,), DIAGNOSTIC_SEEDS,
                                         dict(max_decisions=2000, max_combat_turns=200))
    result, markdown = compare(reports)
    write_json(output / "provenance.json", dict(source_selection=plan["chosen"],
        checkpoints={arm: sha(Path(plan["chosen"]["checkpoint"]) if arm == "source" else
                     root / "arms" / arm / "final_model.zip") for arm in ("source", "control", "elite")},
        diagnostic_seeds=DIAGNOSTIC_SEEDS, deterministic=True, masking=True,
        hp=80, assessment_used=False, source_protection_verified=True))
    write_json(output / "comparison.json", result)
    with (output / "comparison.md").open("x", encoding="utf-8") as stream:
        stream.write(markdown)
    check_plan(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--stage", choices=("prepare", "train-control", "train-elite", "evaluate", "smoke"), default="prepare")
    parser.add_argument("--hp-evaluation-index", type=Path, default=Path(DEFAULT_INDEX))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if Path.cwd().resolve() != REPO:
        raise ValueError("Run from the repository root")
    if args.stage == "prepare":
        print(json.dumps(prepare(args.root, args.hp_evaluation_index)["chosen"], indent=2))
        return
    from scripts.overnight_hp_training import PipelineLock
    with PipelineLock(REPO / "output/.overnight_hp_training.lock"):
        plan = check_plan(args.root)
        if args.stage.startswith("train-"):
            if args.stage == "train-elite":
                verify_arm(args.root / "arms/control", plan, "control")
            train_arm(args.root, plan, args.stage[6:])
        elif args.stage == "evaluate":
            evaluate_finals(args.root, plan)
        else:
            for arm in ("control", "elite"):
                train_arm(args.root, plan, arm, smoke=True)
            output = args.root / "smoke/frozen"
            output.mkdir(exist_ok=False)
            model = load_continuation(plan["chosen"]["checkpoint"], None, SEED)
            start = perf_counter()
            for pool in ("hallway", "elite"):
                evaluate(model, output, pool, pool, (80,), SMOKE_SEEDS,
                         dict(max_decisions=2000, max_combat_turns=200))
            write_json(args.root / "smoke_evaluation_timing.json", dict(seconds=perf_counter()-start, episodes=19))
            check_plan(args.root)


if __name__ == "__main__":
    main()
