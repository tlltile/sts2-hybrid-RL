"""Frozen validation-only checkpoint comparison on a common candidate grid.

Never evaluates reserved assessment seeds and never updates a source artifact.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from sts2_env.gym_env.hp_curriculum import (
    VALIDATION_SEEDS, load_continuation, prepare_output, source_hashes,
)
from sts2_env.gym_env.hp_parallel_evaluation import EVALUATION_VERSION, ParallelHPEvaluator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates", choices=("common-grid", "final", "best"), default="common-grid")
    parser.add_argument("--eval-workers", type=int, default=4)
    parser.add_argument("--validation-seeds", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.validation_seeds <= 20 or args.eval_workers < 1: parser.error("Invalid panel/worker count")
    torch.set_num_threads(1)
    before = source_hashes(args.run_dir)
    output = prepare_output(args.output, args.run_dir)
    config = json.loads((args.run_dir / "config.json").read_text())
    completion = json.loads((args.run_dir / "completion.json").read_text())
    if args.candidates == "common-grid":
        candidates = [(str(n), args.run_dir / "checkpoints" / f"continuation_{n}.zip")
                      for n in (25000, 50000, 75000, 100000)]
        candidates.append(("final", args.run_dir / "final_model.zip"))
    else:
        candidates = [(args.candidates, args.run_dir / f"{args.candidates}_model.zip")]
    if any(not path.is_file() for _, path in candidates): raise FileNotFoundError("Missing candidate checkpoint")
    evaluator = ParallelHPEvaluator(args.eval_workers, "scalar", max_decisions=config["max_decisions"],
                                    max_combat_turns=config["max_combat_turns"])
    scores, best = [], None
    try:
        for label, checkpoint in candidates:
            model = load_continuation(checkpoint, None, config["seed"])
            expected = config["source_timesteps"] + (completion["actual_additional_timesteps"] if label == "final"
                                                      else int(label) if label.isdigit() else completion["best_steps"])
            if model.num_timesteps != expected: raise ValueError("Checkpoint timestep mismatch")
            report = evaluator.evaluate(model, VALIDATION_SEEDS[:args.validation_seeds], directory=output, tag=label)
            row = dict(candidate=label, checkpoint=str(checkpoint),
                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                macro_win_rate=report["macro_win_rate"], seconds=report["seconds"])
            scores.append(row)
            if best is None or row["macro_win_rate"] > best["macro_win_rate"]: best = row
            print(json.dumps(row), flush=True)
    finally:
        evaluator.close()
        if before != source_hashes(args.run_dir): raise AssertionError("Source artifacts changed")
    with (output / "selection.json").open("x") as stream:
        json.dump(dict(evaluation_version=EVALUATION_VERSION, inference="scalar", candidates=scores,
            chosen=best, candidate_protocol=args.candidates, seeds=VALIDATION_SEEDS[:args.validation_seeds],
            selection="strict macro validation win rate; earliest candidate on tie",
            source_unchanged=True, source_sha256=before, trained=False, assessment_used=False), stream, indent=2)


if __name__ == "__main__": main()
