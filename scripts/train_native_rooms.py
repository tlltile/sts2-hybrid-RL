"""Opt-in starter-build Elite/Boss pilot. Default is frozen smoke, NOT training.

Use python -m scripts.train_native_rooms. Never resumes or replaces artifacts.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from sts2_env.gym_env.combat_generalization import summarize
from sts2_env.gym_env.hp_curriculum import (
    load_continuation, policy_digest, prepare_output, rounded_budget, source_hashes, worker_seed,
)
from sts2_env.gym_env.native_room_combat import (
    NativeRoomCombatEnv, ROOM_VERSION, VALIDATION_SEEDS, scenarios_for,
)


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)


@contextmanager
def preserve_rng():
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        yield
    finally:
        random.setstate(states[0]); np.random.set_state(states[1]); torch.set_rng_state(states[2])


def evaluate(model, output, tag, pool, hp_levels, seeds, limits):
    """Fixed encounter x HP x seed panel; scalar masked CPU inference.

    Serial evaluation intentionally prioritizes auditable scalar equivalence.
    Training envs run in separate processes; evaluation cannot reset their
    global card instance counters. No reserved assessment panel option exists.
    """
    from stable_baselines3.common.monitor import Monitor
    if any((output / f"{tag}{suffix}").exists() for suffix in (".json", ".monitor.csv")):
        raise FileExistsError(f"Evaluation already exists: {tag}")
    rows = []
    with preserve_rng():
        env = Monitor(NativeRoomCombatEnv(pool=pool, hp_levels=hp_levels, **limits),
                      filename=str(output / f"{tag}.monitor.csv"))
        try:
            for hp in hp_levels:
                for scenario in scenarios_for(pool):
                    for seed in seeds:
                        obs, _ = env.reset(seed=seed, options={"scenario_id": scenario.scenario_id, "starting_hp": hp})
                        while True:
                            mask = env.unwrapped.action_masks()
                            action, _ = model.predict(obs, action_masks=mask, deterministic=True)
                            if not mask[int(action)]:
                                raise AssertionError("Masked inference emitted illegal action")
                            obs, reward, done, truncated, info = env.step(int(action))
                            if done or truncated:
                                rows.append(dict(scenario=scenario.scenario_id,
                                    encounter_type="hallway" if scenario.group in ("weak", "normal") else scenario.group,
                                    starting_hp=hp, seed=seed, run_seed=info["run_seed"],
                                    win=info["is_success"], timeout=info["timeout"], reason=info["termination_reason"],
                                    hp_lost=info["hp_lost"], combat_healing=info["combat_healing"],
                                    final_hp=info["combat_hp"], final_run_hp=info["run_hp"],
                                    turns=info["turns"], decisions=info["step"], terminal_reward=reward))
                                break
        finally:
            env.close()
    cells = summarize(rows, ("encounter_type", "scenario", "starting_hp"))
    report = dict(room_version=ROOM_VERSION, synthetic=True, assessment_used=False,
                  limits=dict(limits), deterministic=True, inference="scalar masked CPU",
                  seeds=list(seeds), hp_levels=list(hp_levels), episodes=rows,
                  by_encounter_hp=cells, by_type_hp=summarize(rows, ("encounter_type", "starting_hp")),
                  macro_win_rate=float(np.mean([r["win_rate"] for r in cells])))
    write_json(output / f"{tag}.json", report)
    print(f"{tag}: {len(rows)} cases, macro win rate {report['macro_win_rate']:.4f}", flush=True)
    return report


def make_env(pool, hp_levels, seed, monitor, limits):
    def factory():
        from stable_baselines3.common.monitor import Monitor
        from sts2_env.gym_env.hp_curriculum import ContinuationWorker
        return Monitor(ContinuationWorker(NativeRoomCombatEnv(pool=pool, hp_levels=hp_levels,
            forbidden_seeds=VALIDATION_SEEDS, **limits), seed), filename=str(monitor),
            info_keywords=("episode_seed", "run_seed", "scenario_id", "room_type", "starting_hp",
                           "is_success", "termination_reason", "timeout", "hp_lost", "combat_hp", "turns"))
    return factory


def run(args):
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from stable_baselines3.common.callbacks import BaseCallback
    torch.set_num_threads(1)
    checkpoint = Path(args.checkpoint).resolve()
    before = source_hashes(checkpoint.parent)
    # Validate metadata and optimizer restore before creating any output.
    model = load_continuation(checkpoint, None, args.seed)
    initial_digest = policy_digest(model)
    output = prepare_output(args.output_dir, checkpoint.parent)
    env = None
    try:
        limits = dict(max_decisions=args.max_decisions, max_combat_turns=args.max_combat_turns)
        seeds = VALIDATION_SEEDS[:args.validation_seeds]
        config = dict(vars(args), checkpoint=str(checkpoint),
            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            initial_policy_sha256=initial_digest, source_timesteps=model.num_timesteps,
            room_version=ROOM_VERSION, observation_schema="combat-prefix-217-v1",
            action_schema="run-prefix-115-v1", synthetic=True, assessment_used=False,
            validation_seeds=seeds, source_optimizer_steps=sorted({int(s["step"].item())
                for s in model.policy.optimizer.state.values() if "step" in s}),
            source_n_updates=model._n_updates,
            inherited_ppo=dict(learning_rate=model.learning_rate, gamma=model.gamma,
                gae_lambda=model.gae_lambda, ent_coef=model.ent_coef, vf_coef=model.vf_coef,
                max_grad_norm=model.max_grad_norm, normalize_advantage=model.normalize_advantage,
                clip_range=model.clip_range(1.0), target_kl=model.target_kl,
                policy_kwargs=repr(model.policy_kwargs)),
            validation_protocol="fixed scalar deterministic masked; macro encounter x HP, earliest strict tie",
            checkpoint_protocol="every 25K additional decisions at vector-step boundaries, pre-update; final post-update",
            effective_max_decisions=min(32, args.max_decisions) if args.mode == "smoke" else args.max_decisions,
            expected_additional_timesteps=rounded_budget(args.total_timesteps, args.n_steps, args.n_envs)
                if args.mode == "train" else 0,
            worker_seeds=[worker_seed(args.seed, i) for i in range(args.n_envs)] if args.mode == "train" else [],
            source_code_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (Path(__file__), Path("sts2_env/gym_env/native_room_combat.py"),
                          Path("sts2_env/gym_env/run_native_combat.py"), Path("sts2_env/gym_env/run_env.py"),
                          Path("sts2_env/gym_env/observation.py"), Path("sts2_env/gym_env/action_space.py"),
                          Path("sts2_env/core/constants.py"), Path("sts2_env/core/enums.py"))})
        write_json(output / "config.json", config)
        if args.mode != "train":
            if args.mode == "smoke":
                limits["max_decisions"] = min(32, args.max_decisions)
                seeds = seeds[:1]
            evaluate(model, output, args.mode, args.pool, tuple(args.hp), seeds, limits)
            write_json(output / "completion.json", dict(trained=False, policy_unchanged=policy_digest(model) == initial_digest))
            return
        (output / "checkpoints").mkdir()
        (output / "validation").mkdir()
        (output / "train_logs").mkdir()
        env = SubprocVecEnv([make_env(args.pool, tuple(args.hp), worker_seed(args.seed, i),
            output / "train_logs" / f"worker_{i}", limits) for i in range(args.n_envs)])
        model = load_continuation(checkpoint, env, args.seed, n_steps=args.n_steps,
            batch_size=args.batch_size, n_epochs=args.n_epochs,
            tensorboard_log=str(output / "tb_logs"), verbose=1)
        if policy_digest(model) != initial_digest:
            raise AssertionError("Continuation changed initial weights")
        model.ep_info_buffer = model.ep_success_buffer = None
        model.combat_room_initialization_version = ROOM_VERSION
        model.combat_curriculum_version = f"{ROOM_VERSION}:{args.pool}:hp{args.hp}"
        start = model.num_timesteps

        class Callback(BaseCallback):
            def __init__(self):
                super().__init__()
                self.next_save = self.next_eval = 25000
                self.best_score = -1.0
                self.selected = None

            def validation(self, tag):
                report = evaluate(self.model, output / "validation", tag, args.pool, tuple(args.hp), seeds, limits)
                if report["macro_win_rate"] > self.best_score:
                    self.best_score = report["macro_win_rate"]
                    self.selected = tag
                    self.model.save(output / "best_model.zip")
                return report

            def _on_step(self):
                added = self.num_timesteps - start
                if added >= self.next_save:
                    self.model.save(output / "checkpoints" / f"additional_{added}.zip")
                    while self.next_save <= added:
                        self.next_save += 25000
                if added >= self.next_eval:
                    self.validation(f"additional_{added}_pre_update")
                    while self.next_eval <= added:
                        self.next_eval += 25000
                return True

        callback = Callback()
        model.learn(total_timesteps=args.total_timesteps, reset_num_timesteps=False, callback=callback)
        actual = model.num_timesteps - start
        if actual != rounded_budget(args.total_timesteps, args.n_steps, args.n_envs):
            raise AssertionError("Unexpected continuation budget")
        model.save(output / "final_model.zip")
        final = callback.validation("final_post_update")
        write_json(output / "completion.json", dict(trained=True, additional_timesteps=actual,
            lifetime_timesteps=model.num_timesteps, final_macro_win_rate=final["macro_win_rate"],
            best_macro_win_rate=callback.best_score, selected=callback.selected,
            selection_metric="balanced encounter x HP win rate, earliest strict tie; all-zero is uninformative"))
    finally:
        if env is not None:
            env.close()
        unchanged = before == source_hashes(checkpoint.parent)
        write_json(output / "source_preservation.json", dict(unchanged=unchanged, source_sha256=before))
        if not unchanged:
            raise AssertionError("Source artifacts changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", choices=("smoke", "evaluate", "train"), default="smoke")
    parser.add_argument("--pool", choices=("hallway", "elite", "boss", "mixed"), default="elite")
    parser.add_argument("--hp", type=int, nargs="+", default=[80])
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--total-timesteps", type=int, default=100000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--n-steps", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--max-decisions", type=int, default=2000)
    parser.add_argument("--max-combat-turns", type=int, default=200)
    parser.add_argument("--validation-seeds", type=int, default=10)
    args = parser.parse_args()
    if any(getattr(args, name) < 1 for name in ("total_timesteps", "n_envs", "n_steps", "batch_size",
            "n_epochs", "max_decisions", "max_combat_turns", "validation_seeds")):
        parser.error("Budgets, worker counts and limits must be positive")
    if args.seed < 0 or args.validation_seeds > len(VALIDATION_SEEDS):
        parser.error("Nonnegative training seed and at most ten validation seeds required")
    if args.batch_size > args.n_steps * args.n_envs:
        parser.error("Batch size cannot exceed rollout size")
    run(args)


if __name__ == "__main__":
    main()
