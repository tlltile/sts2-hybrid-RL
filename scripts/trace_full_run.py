"""Diagnostic-only frozen V1 evaluation. Creates a new directory; never overwrites."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(model_path, output_dir, seeds, *, combat_diagnostics=False, observation_version="v1"):
    import torch
    from sb3_contrib import MaskablePPO
    from scripts.train_full_run import make_env
    from sts2_env.gym_env.episode_trace import trace_episode

    output_dir = Path(output_dir)
    # Include prior baselines and both trained runs in the preservation check.
    roots = [Path("output/ironclad_a0_smoke"), Path("output/ironclad_a0_sparse_100k"),
             Path("output/ironclad_a0_selection_v2_100k"),
             Path("docs/baselines")]
    protected = {str(p): file_hash(p) for root in roots for p in root.rglob("*") if p.is_file()}
    protected[str(Path(model_path))] = file_hash(Path(model_path))
    output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    model = MaskablePPO.load(model_path, device="cpu")
    episodes = []
    env = make_env(observation_version=observation_version)()
    if model.observation_space != env.observation_space:
        raise ValueError("Checkpoint/environment observation space mismatch")
    if observation_version != "v1":
        from sts2_env.gym_env.observation_v2 import SCHEMA_HASH
        if getattr(model,"observation_schema_sha256",None) != SCHEMA_HASH:
            raise ValueError("Checkpoint/environment V2 schema hash mismatch")
    try:
        for seed in seeds:
            with (output_dir / f"seed_{seed}.jsonl").open("x", encoding="utf-8") as stream:
                episode = trace_episode(env, model, seed, stream,
                                        include_combat_diagnostics=combat_diagnostics)
            episodes.append(episode)
            print({k:episode[k] for k in ("seed", "floor", "steps", "reason",
                                          "hp_lost_method_total", "healed_method_total", "potion_uses")}, flush=True)
    finally:
        env.close()
        assert all(file_hash(Path(p)) == digest for p,digest in protected.items()), "Protected artifact changed"
    report = dict(trace_schema="act1-diagnostic-v2" if observation_version != "v1" else "act1-diagnostic-v1",
                  observation_version=1 if observation_version=="v1" else 2,
                  observation_schema="v1" if observation_version=="v1" else "v2-selection-1",
                  observation_size=1179 if observation_version != "v1" else 237, action_size=157, deterministic=True,
                  checkpoint=str(model_path), checkpoint_sha256=file_hash(Path(model_path)),
                  checkpoint_timesteps=model.num_timesteps, seeds=list(seeds),
                  preservation_hashes=protected, protected_artifacts_unchanged=True,
                  limitations=["HP method totals omit direct assignments and max-HP changes",
                               "Unblocked damage events may exceed actual HP lost on overkill",
                               "Action context and observed deltas do not prove counterfactual causality"],
                  episodes=episodes)
    with (output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="output/ironclad_a0_sparse_100k/final_model.zip")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed-start", type=int, default=10000)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--observation-version", choices=("v1","v2","v2-selection-1"), default="v1")
    parser.add_argument("--combat-diagnostics", action="store_true",
                        help="Describe intents, HP/block deltas, energy, and legal card alternatives")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")
    run(args.model, args.output_dir, list(range(args.seed_start, args.seed_start+args.episodes)),
        combat_diagnostics=args.combat_diagnostics,observation_version=args.observation_version)


if __name__ == "__main__":
    main()
