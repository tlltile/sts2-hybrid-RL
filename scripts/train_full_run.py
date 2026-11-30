"""Train MaskablePPO on Act 1 boss defeat or the original full-run task.

Project contribution and API audit: docs/act1_rl.md.

Usage:
    pip install "sts2-rl-agent[train]"
    python scripts/train_full_run.py

Requires: stable-baselines3, sb3-contrib, torch
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def make_env(seed: int = 0, act_count: int = 1, reward_shaping: bool = False,
             observation_version: str = "v1"):
    """Create an Ironclad A0 environment with an explicit task boundary."""
    from sts2_env.gym_env.run_env import STS2RunEnv
    from sts2_env.gym_env.act1_env import Act1Env

    if reward_shaping:
        raise ValueError("Current STS2RunEnv supports sparse rewards only")
    if act_count not in (1, 3):
        raise ValueError("act_count must be 1 (Act 1 boss) or 3 (full run)")
    if observation_version not in ("v1", "v2", "v2-selection-1"):
        raise ValueError("Unknown observation schema")
    if observation_version != "v1" and act_count != 1:
        raise ValueError("Selection-first V2 currently supports the Act 1 task only")

    def _init():
        env = STS2RunEnv(
            character_id="Ironclad",
            ascension_level=0,
            max_steps=2000,
        )
        if act_count == 1:
            env = Act1Env(env)
        if observation_version != "v1":
            from sts2_env.gym_env.observation_v2 import SelectionObservationV2
            env = SelectionObservationV2(env)
        env.reset(seed=seed)
        return env

    return _init


def make_masked_env(seed: int, act_count: int = 1, reward_shaping: bool = False,
                    evaluation_seeds=None, observation_version: str = "v1"):
    """Create a masked env factory for vectorised envs."""
    try:
        from sb3_contrib.common.wrappers import ActionMasker
        from stable_baselines3.common.monitor import Monitor
    except ImportError:
        print("Training requires sb3-contrib and stable-baselines3.")
        print("Install with: pip install 'sts2-rl-agent[train]'")
        sys.exit(1)

    def mask_fn(env):
        return env.get_wrapper_attr("action_masks")()

    def _init():
        env = make_env(seed, act_count, reward_shaping, observation_version)()
        if evaluation_seeds is not None:
            from sts2_env.gym_env.evaluation import EvaluationSeeds
            env = EvaluationSeeds(env, evaluation_seeds)
        env = ActionMasker(env, mask_fn)
        return Monitor(env)

    return _init


def prepare_output_directory(output_dir):
    """Refuse to overwrite saved models or TensorBoard runs."""
    output_dir = Path(output_dir)
    if any(output_dir.glob("**/*.zip")) or any(output_dir.glob("**/events.out.tfevents.*")):
        raise FileExistsError(f"Existing models/logs in {output_dir}; choose a new --output-dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def train(args):
    try:
        from sb3_contrib import MaskablePPO
        from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
        from sts2_env.gym_env.evaluation_callback import SeededMaskableEvalCallback
    except ImportError:
        print("Training requires sb3-contrib and stable-baselines3.")
        print("Install with: pip install 'sts2-rl-agent[train]'")
        sys.exit(1)

    print("Training MaskablePPO on " + ("Act 1 boss defeat" if args.act_count == 1 else "full run"))
    print(f"  act_count:       {args.act_count}")
    print(f"  n_envs:          {args.n_envs}")
    print(f"  total_timesteps: {args.total_timesteps}")
    print(f"  learning_rate:   {args.lr}")
    print(f"  batch_size:      {args.batch_size}")
    print(f"  reward_shaping:  {args.reward_shaping}")
    print(f"  output_dir:      {args.output_dir}")
    print()

    output_dir = prepare_output_directory(args.output_dir)

    # Create vectorised environments
    if args.n_envs > 1:
        train_env = SubprocVecEnv([
            make_masked_env(i, args.act_count, args.reward_shaping,
                            observation_version=args.observation_version)
            for i in range(args.n_envs)
        ])
    else:
        train_env = DummyVecEnv([
            make_masked_env(0, args.act_count, args.reward_shaping,
                            observation_version=args.observation_version)
        ])

    # Eval env (always single)
    eval_seeds = args.evaluation_seeds[:args.eval_episodes]
    eval_vec_class = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv
    eval_env = eval_vec_class([
        make_masked_env(eval_seeds[0], args.act_count, args.reward_shaping,
                        evaluation_seeds=eval_seeds, observation_version=args.observation_version)
    ])
    train_env.seed(0)
    eval_env.seed(9999)

    # Create model
    policy_kwargs = dict(net_arch=dict(pi=[256,256],vf=[256,256]))
    if args.observation_version != "v1":
        from sts2_env.gym_env.selection_features import SelectionFeatures
        policy_kwargs["features_extractor_class"] = SelectionFeatures
    model = MaskablePPO(
        "MlpPolicy" if args.observation_version == "v1" else "MultiInputPolicy",
        train_env,
        seed=0,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=args.ent_coef,
        verbose=1,
        tensorboard_log=str(output_dir / "tb_logs"),
        policy_kwargs=policy_kwargs,
    )
    model.observation_schema = "v1" if args.observation_version == "v1" else "v2-selection-1"
    if args.observation_version != "v1":
        from sts2_env.gym_env.observation_v2 import SCHEMA_HASH
        model.observation_schema_sha256 = SCHEMA_HASH

    # Eval callback
    eval_callback = SeededMaskableEvalCallback(
        eval_env,
        best_model_save_path=str(output_dir / "best_model"),
        log_path=str(output_dir / "eval_logs"),
        eval_freq=max(args.eval_freq // args.n_envs, 1),
        n_eval_episodes=len(eval_seeds),
        episode_log_path=output_dir / "eval_logs" / "episodes.jsonl",
        deterministic=True,
    )

    # Train
    start = time.perf_counter()
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=eval_callback,
        progress_bar=True,
    )
    elapsed = time.perf_counter() - start

    # Save final model
    final_path = str(output_dir / "final_model")
    model.save(final_path)
    print(f"\nTraining complete in {elapsed:.1f}s")
    print(f"Final model saved to: {final_path}")
    print(f"Best model saved to: {output_dir / 'best_model'}")

    # Quick evaluation
    print("\n--- Final Evaluation ---")
    evaluate(model, act_count=args.act_count, seeds=args.evaluation_seeds,
             report_path=output_dir / "final_evaluation.json",
             observation_version=args.observation_version)

    train_env.close()
    eval_env.close()


def evaluate(model, act_count: int = 1, n_episodes: int = 100, *,
             seed: int = 10000, policy_seed: int = 42, report_path=None,
             seeds=None, policy_name=None, diagnostics: bool = False,
             observation_version: str = "v1"):
    """Evaluate explicit task success, sampling only legal actions for the baseline."""
    if n_episodes < 1:
        raise ValueError("n_episodes must be positive")
    from sts2_env.gym_env.evaluation import EpisodeDiagnostics, diagnostic_state
    seeds = list(range(seed, seed + n_episodes)) if seeds is None else [int(s) for s in seeds]
    if not seeds:
        raise ValueError("Evaluation seeds cannot be empty")
    n_episodes = len(seeds)
    env = make_env(seeds[0], act_count, observation_version=observation_version)()
    if model is not None and hasattr(model,"observation_space"):
        if model.observation_space != env.observation_space:
            env.close()
            raise ValueError("Checkpoint observation schema does not match requested environment")
        if observation_version != "v1":
            from sts2_env.gym_env.observation_v2 import SCHEMA_HASH
            if getattr(model,"observation_schema_sha256",None) != SCHEMA_HASH:
                env.close()
                raise ValueError("Checkpoint V2 vocabulary/schema hash missing or mismatched")
    rng = np.random.RandomState(policy_seed)
    episodes = []
    try:
        for episode_seed in seeds:
            obs, info = env.reset(seed=episode_seed)
            trace = EpisodeDiagnostics() if diagnostics else None
            total_reward = 0.0
            length = 0
            while True:
                mask = env.action_masks()
                legal = np.flatnonzero(mask)
                if not len(legal):
                    raise RuntimeError("No legal actions in active episode")
                if model is None:
                    action = int(rng.choice(legal))
                else:
                    action, _ = model.predict(obs, action_masks=mask, deterministic=True)
                    action = int(action)
                if action not in legal:
                    raise ValueError(f"Policy selected masked action {action}")
                before = diagnostic_state(env) if trace else None
                previous_obs = (obs["legacy"].copy() if isinstance(obs,dict) else obs.copy()) if trace else None
                obs, reward, terminated, truncated, info = env.step(action)
                if trace:
                    trace.record(env, before, action, previous_obs,
                                 obs["legacy"] if isinstance(obs,dict) else obs, mask, env.action_masks())
                total_reward += reward
                length += 1
                if terminated or truncated:
                    break
            success = (info["is_success"] if act_count == 1 else
                       bool(terminated and not truncated and env.unwrapped._mgr.player_won))
            episode = dict(seed=episode_seed, success=bool(success and not truncated),
                           floor=int(info["floor"]), length=length, steps=length,
                           outcome="success" if success and not truncated else "failure",
                           reward=total_reward, terminated=terminated, truncated=truncated,
                           reason=info.get("termination_reason", "timeout" if truncated else "full_run_end"),
                           boss_reached=info.get("boss_reached", False),
                           boss_defeated=info.get("boss_defeated", False))
            if trace:
                episode["diagnostics"] = trace.summary(truncated)
            episodes.append(episode)
    finally:
        env.close()
    report = dict(
        policy=policy_name or ("Random Legal-Action" if model is None else "MaskablePPO"),
        observation_schema="v1" if observation_version == "v1" else "v2-selection-1",
        task="Act 1 boss defeat" if act_count == 1 else "Full run victory",
        character="Ironclad", ascension=0, max_steps=env.unwrapped.max_steps,
        max_combat_turns=env.unwrapped.max_combat_turns,
        policy_seed=policy_seed if model is None else None, episodes=n_episodes,
        seed_start=seeds[0], seeds=seeds,
        clear_rate=sum(ep["success"] for ep in episodes) / n_episodes,
        average_floor=float(np.mean([ep["floor"] for ep in episodes])),
        maximum_floor=max(ep["floor"] for ep in episodes),
        average_episode_length=float(np.mean([ep["length"] for ep in episodes])),
        episode_lengths=[ep["length"] for ep in episodes], episode_results=episodes,
    )
    print(f"=== {report['policy']}: {report['task']} ===")
    print(f"Ironclad A0; episodes={n_episodes}; reset seeds={seeds}")
    print(f"{'Boss clear rate' if act_count == 1 else 'Full-run win rate'}: {report['clear_rate']:.1%}")
    print(f"Average floor reached: {report['average_floor']:.2f}")
    print(f"Maximum floor reached: {report['maximum_floor']}")
    print(f"Average episode length: {report['average_episode_length']:.2f} decisions")
    print(f"Episode lengths: {report['episode_lengths']}")
    for ep in episodes:
        print(f"seed={ep['seed']} floor={ep['floor']} outcome={ep['outcome']} "
              f"steps={ep['steps']} reason={ep['reason']} "
              f"boss_reached={ep['boss_reached']} boss_defeated={ep['boss_defeated']}")
    if report_path:
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def random_baseline(act_count: int = 1, n_episodes: int = 100, **kwargs):
    """Uniform legal-action baseline; environment seeds 0..99 and policy seed 42."""
    kwargs.setdefault("seed", 0)
    return evaluate(None, act_count, n_episodes, **kwargs)


def main():
    parser = argparse.ArgumentParser(
        description="Train MaskablePPO on STS2 full run"
    )
    parser.add_argument(
        "--total-timesteps", type=int, default=1_000_000,
        help="Total training timesteps (default: 1000000)",
    )
    parser.add_argument(
        "--n-envs", type=int, default=4,
        help="Number of parallel environments (default: 4)",
    )
    parser.add_argument(
        "--act-count", type=int, choices=(1, 3), default=1,
        help="1=Act 1 boss defeat; 3=full-run victory (default: 1)",
    )
    parser.add_argument(
        "--lr", type=float, default=3e-4,
        help="Learning rate (default: 3e-4)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=256,
        help="Minibatch size (default: 256)",
    )
    parser.add_argument(
        "--n-steps", type=int, default=2048,
        help="Steps per rollout per env (default: 2048)",
    )
    parser.add_argument(
        "--n-epochs", type=int, default=10,
        help="PPO epochs per update (default: 10)",
    )
    parser.add_argument(
        "--gamma", type=float, default=0.995,
        help="Discount factor (default: 0.995, higher for long episodes)",
    )
    parser.add_argument(
        "--ent-coef", type=float, default=0.02,
        help="Entropy coefficient (default: 0.02)",
    )
    parser.add_argument(
        "--reward-shaping", action="store_true", default=False,
        help="Unsupported by current environment; fails explicitly",
    )
    parser.add_argument(
        "--no-reward-shaping", action="store_false", dest="reward_shaping",
        help="Compatibility flag: rewards are always sparse",
    )
    parser.add_argument(
        "--eval-freq", type=int, default=20_000,
        help="Evaluate every N steps (default: 20000)",
    )
    parser.add_argument(
        "--eval-episodes", type=int, default=10,
        help="Episodes per evaluation (default: 10)",
    )
    parser.add_argument(
        "--output-dir", type=str, default="output/run_ppo",
        help="Output directory (default: output/run_ppo)",
    )
    parser.add_argument(
        "--baseline-only", action="store_true",
        help="Only run random baseline evaluation (no training)",
    )
    parser.add_argument("--report-path", default=None, help="Write baseline episode data as JSON")
    parser.add_argument("--evaluate-model", help="Evaluate a saved PPO zip without training")
    parser.add_argument("--evaluation-seed-start", type=int, default=10000)
    parser.add_argument("--evaluation-episodes", type=int, default=100)
    parser.add_argument("--evaluation-seeds-file", help="JSON list of explicit reset seeds for all policies")
    parser.add_argument("--diagnostics", action="store_true", help="Record action counts and timeout trace tails")
    parser.add_argument("--observation-version", choices=("v1","v2","v2-selection-1"), default="v1")
    args = parser.parse_args()
    if args.reward_shaping:
        parser.error("reward shaping is unsupported by current STS2RunEnv")
    if args.observation_version != "v1" and args.act_count != 1:
        parser.error("Selection-first V2 is currently Act 1 only")
    args.evaluation_seeds = (
        json.loads(Path(args.evaluation_seeds_file).read_text(encoding="utf-8"))
        if args.evaluation_seeds_file else
        list(range(args.evaluation_seed_start, args.evaluation_seed_start + args.evaluation_episodes))
    )
    if not args.evaluation_seeds or args.eval_episodes < 1:
        parser.error("Evaluation seed schedule and episode count must be nonempty")
    if args.evaluate_model:
        from sb3_contrib import MaskablePPO
        model = MaskablePPO.load(args.evaluate_model, device="cpu")
        evaluate(model, act_count=args.act_count, seeds=args.evaluation_seeds,
                 report_path=args.report_path, diagnostics=args.diagnostics,
                 observation_version=args.observation_version)
        return

    if args.baseline_only:
        random_baseline(act_count=args.act_count, seeds=args.evaluation_seeds,
                        report_path=args.report_path, diagnostics=args.diagnostics,
                        observation_version=args.observation_version)
    else:
        # Print random baseline first for reference
        print("Running random baseline for reference...")
        random_baseline(act_count=args.act_count, seeds=args.evaluation_seeds,
                        observation_version=args.observation_version)
        print()
        train(args)


if __name__ == "__main__":
    main()
