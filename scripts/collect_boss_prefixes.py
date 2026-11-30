"""Bounded native Boss-entry collection; frozen inference only, no PPO updates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.decision_diagnostics import sha, write
from sts2_env.gym_env.boss_prefix import (
    COLLECTOR_VERSION, STRATEGY_VERSION, LIMITS, NativeCollector, collect, replay,
)
from sts2_env.gym_env.decision_diagnostics import check_seed

DEFAULT_CHECKPOINT = "output/hp_matched_v1_20261030/curriculum_seed1/final_model.zip"


def run(output, *, checkpoint=DEFAULT_CHECKPOINT, seed_start=760000, episodes=20, strategy="survival"):
    import torch
    from sb3_contrib import MaskablePPO
    from sts2_env.gym_env.hp_curriculum import policy_digest

    if not 1 <= episodes <= 20:
        raise ValueError("Collection is bounded to 1..20 runs per invocation")
    seeds = list(range(seed_start, seed_start+episodes))
    for seed in seeds:
        check_seed(seed)
    output = Path(output).resolve()
    if output.parent != Path("output/diagnostics").resolve():
        raise ValueError("Use a fresh immediate child of output/diagnostics")
    if output.exists():
        raise FileExistsError(output)
    model = MaskablePPO.load(checkpoint, device="cpu")
    if model.observation_space.shape != (217,) or model.action_space.n != 115:
        raise ValueError("Collector requires a frozen 217/115 combat V1 checkpoint")
    torch.set_num_threads(1)
    policy_hash = policy_digest(model)
    protected = {str(p): sha(p) for root in (Path("output"), Path("docs/baselines"))
                 for p in root.rglob("*") if p.is_file()}
    protected[str(Path(checkpoint))] = sha(checkpoint)
    source = {str(p): sha(p) for root in (Path("sts2_env"), Path("scripts")) for p in root.rglob("*")
              if p.is_file() and p.suffix in (".py", ".json")}
    output.mkdir()
    write(output / "manifest.json", dict(schema=COLLECTOR_VERSION, strategy=STRATEGY_VERSION if strategy == "survival" else "visible-first-1",
          checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint), policy_sha256=policy_hash,
          source=source, protected=protected, seeds=seeds, limits=LIMITS, probe_steps=12,
          trained=False, assessment_used=False, split_unit="originating external run seed"))
    rows = []
    try:
        controller = NativeCollector(model, strategy)
        for seed in seeds:
            record = collect(seed, controller)
            # Two independent fresh replays, including fixed subsequent Boss actions.
            if not replay(record) or not replay(record):
                raise ValueError("Replay failed")
            record["verified_replays"] = 2
            write(output / f"run_{seed}.json", record)
            entry = record["entry"]
            rows.append(dict(seed=seed, native_seed=record["native_seed"], boss_entry=entry is not None,
                reason=record["reason"], floor=record["final"]["public"]["floor"],
                prefix_decisions=len(record["actions"]),
                entry_hp=entry["state"]["public"]["hp"] if entry else None,
                boss=[e["id"] for e in entry["state"]["combat"]["enemies"]] if entry else [],
                verified_replays=2))
            print(json.dumps(rows[-1]), flush=True)
        if policy_digest(model) != policy_hash:
            raise ValueError("Frozen policy changed")
        write(output / "summary.json", dict(schema=COLLECTOR_VERSION, runs=rows,
              boss_entries=sum(r["boss_entry"] for r in rows), attempted=len(rows),
              trained=False, assessment_used=False))
    finally:
        unchanged = all(Path(p).is_file() and sha(p) == h for p,h in protected.items())
        code_unchanged = all(sha(p) == h for p,h in source.items())
        write(output / "preservation.json", dict(checked_files=len(protected), unchanged=unchanged,
              source_unchanged=code_unchanged))
        if not unchanged or not code_unchanged:
            raise RuntimeError("Protected artifacts or collection source changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--seed-start", type=int, default=760000)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--strategy", choices=("survival", "first"), default="survival")
    args = parser.parse_args()
    run(args.output_dir, checkpoint=args.checkpoint, seed_start=args.seed_start,
        episodes=args.episodes, strategy=args.strategy)
