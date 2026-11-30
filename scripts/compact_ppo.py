"""Explicit compact PPO entry point. No automatic experimental seed allocation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

from sts2_env.gym_env.compact_ppo_protocol import file_hash, template, validate, write_new
from sts2_env.gym_env.compact_ppo_runner import (
    MeasuredPPO, engineering_config, evaluate, evaluate_final, run_arm, run_experiment, seal_final,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("template", "validate", "train", "evaluate-validation", "seal-final", "evaluate-final", "engineering", "benchmark"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--seal", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--root-label")
    parser.add_argument("--arm", choices=("M0", "M1"), default="M1")
    parser.add_argument("--execute-main", action="store_true")
    parser.add_argument("--open-final", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.command == "template":
        if args.output is None:
            parser.error("--output is required")
        write_new(args.output, template())
    elif args.command in ("validate", "train", "evaluate-validation"):
        if args.protocol is None or args.inventory is None:
            parser.error("--protocol and --inventory are required")
        config, ledger = json.loads(args.protocol.read_text()), json.loads(args.inventory.read_text())
        receipt = validate(config, ledger)
        if args.command == "validate":
            print(json.dumps(receipt))
        elif args.command == "evaluate-validation":
            if args.output is None or args.random == (args.checkpoint is not None):
                parser.error("Fresh --output and exactly one of --random/--checkpoint required")
            matches = [r for r in config["roots"] if r["label"] == args.root_label]
            if len(matches) != 1:
                parser.error("--root-label must name one sealed learner root")
            model = None
            if args.checkpoint is not None:
                saved = json.loads(args.checkpoint.with_suffix(".json").read_text())
                if file_hash(args.checkpoint) != saved["sha256"]:
                    raise ValueError("Checkpoint artifact changed")
                model = MeasuredPPO.load(args.checkpoint, device=config["device"])
            evaluate(model, config, matches[0], "validation", args.arm, args.output, ledger)
        else:
            if not args.execute_main or args.output is None:
                parser.error("Explicit --execute-main and a fresh --output are required")
            run_experiment(config, ledger, args.output)
    elif args.command == "seal-final":
        if args.experiment is None:
            parser.error("--experiment is required")
        print(seal_final(args.experiment))
    elif args.command == "evaluate-final":
        if not args.open_final or args.seal is None or args.output is None:
            parser.error("--open-final, --seal and fresh --output are required")
        evaluate_final(args.seal, args.output)
    else:
        if args.output is None:
            parser.error("Fresh --output required for engineering artifacts")
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA unavailable; no silent fallback")
        args.output.mkdir(parents=True, exist_ok=False)
        config = engineering_config(device=args.device, benchmark=args.command == "benchmark")
        ledger = dict(complete=False, origin_seeds=[42], rng_seeds=[], learner_seeds=[])
        root = dict(config["roots"][0], _registry_path=str((args.output / "rng_registry.sqlite").resolve()))
        arms = ("M1",) if args.command == "benchmark" else ("M0", "M1")
        reports = {arm: run_arm(config, ledger, root, arm, args.output / arm, engineering=True) for arm in arms}
        if len(arms) == 2 and reports["M0"]["checkpoints"][0]["parameters"] != reports["M1"]["checkpoints"][0]["parameters"]:
            raise RuntimeError("Engineering paired initialization mismatch")
        write_new(args.output / "engineering_summary.json", dict(kind=args.command, device=args.device,
                  scope="existing seed42 starter/Shrinker development fixture; NOT research performance", reports=reports))
        print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
