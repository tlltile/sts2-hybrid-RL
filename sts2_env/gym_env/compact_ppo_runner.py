"""Process-isolated matched MaskablePPO, post-update checkpoints and evaluation."""
from __future__ import annotations

from dataclasses import asdict
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import time
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from sts2_env.gym_env.compact_mvp_env import CompactBuildCombatEnv, HELDOUT_BUILDS, TASK_VERSION
from sts2_env.gym_env.compact_mvp_observation import OBS_SIZE, SCHEMA_HASH, T_SIZE
from sts2_env.gym_env.compact_ppo_protocol import (
    RUNNER_VERSION, Case, append_event, cases, digest, file_hash, ordered_cases,
    historical_rng_seeds, reserve_static_streams, rng_guard, runtime_manifest, source_manifest, validate, write_new,
)


class WorkerFailure(RuntimeError):
    pass


class ScheduledWorker(gym.Env):
    """One manager/process, complete attempts; fatal transport never reaches PPO."""

    def __init__(self, config: dict, split: str, arm: str, rank: int, schedule_seed: int,
                 directory: str, ledger: dict, repeat: bool, registry: str):
        self.config, self.split, self.arm, self.rank = config, split, arm, rank
        torch.set_num_threads(1)
        self.directory, self.ledger, self.repeat = Path(directory), ledger, repeat
        self.historical_rng = historical_rng_seeds(ledger)
        self.registry = Path(registry)
        self.items = ordered_cases(cases(config, split), schedule_seed)
        self.cursor = 0
        self.native = None
        self.fatal = None
        self.drained = False
        self.events = self.directory / f"worker_{rank}.jsonl"
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_SIZE,), np.float32)
        self.action_space = gym.spaces.Discrete(115)
        append_event(self.events, dict(kind="worker", pid=os.getpid(), rank=rank, split=split))

    def _failed(self, error: Exception) -> dict:
        self.fatal = dict(kind="fatal", pid=os.getpid(), rank=self.rank, split=self.split,
                          cursor=self.cursor, exception=type(error).__name__,
                          field=getattr(error, "field", "native"),
                          message=str(error),
                          reason=getattr(error, "reason", "worker exception; see attempt log"))
        append_event(self.events, self.fatal)
        return self.fatal

    def _guard(self):
        return rng_guard(self.registry, self.split, self.ledger, self.events, historical_seeds=self.historical_rng)

    def reset(self, *, seed=None, options=None):
        # SB3's learner_seed+rank is intentionally NOT an environment origin.
        if self.fatal:
            return np.zeros(OBS_SIZE, np.float32), {"fatal_error": self.fatal}
        index = self.cursor * (self.config["ppo"]["n_envs"] if self.repeat else 1) + self.rank
        if not self.repeat and index >= len(self.items):
            self.drained = True  # VecEnv's last auto-reset creates no extra native case
            return np.zeros(OBS_SIZE, np.float32), {"schedule_drained": True}
        self.case = self.items[index % len(self.items)]
        self.cursor += 1
        self.episode_return, self.episode_steps = 0.0, 0
        append_event(self.events, dict(kind="attempt", status="started", cursor=self.cursor,
                                      case=asdict(self.case), case_id=self.case.case_id))
        try:
            if self.native is not None:
                self.native.close()
            pool = "heldout" if self.case.build in {r.name for r in HELDOUT_BUILDS} else "train"
            self.native = CompactBuildCombatEnv(enabled=True, arm=self.arm, build_pool=pool,
                                               encounter_ids=tuple(self.config["splits"][self.split]["encounters"]),
                                               max_decisions=self.config["max_decisions"],
                                               max_combat_turns=self.config["max_combat_turns"])
            with self._guard():
                obs, info = self.native.reset(seed=self.case.origin, options=dict(
                    build_id=self.case.build, encounter_id=self.case.encounter))
            return obs, dict(info, case_id=self.case.case_id)
        except Exception as error:
            return np.zeros(OBS_SIZE, np.float32), {"fatal_error": self._failed(error)}

    def step(self, action):
        try:
            if self.fatal or self.drained:
                raise WorkerFailure("Attempt to step failed/exhausted worker")
            append_event(self.events, dict(kind="action", cursor=self.cursor, action=int(action), step=self.episode_steps))
            with self._guard():
                obs, reward, terminated, truncated, info = self.native.step(action)
            self.episode_steps += 1
            self.episode_return += reward
            append_event(self.events, dict(kind="decision_complete", cursor=self.cursor,
                                          step=self.episode_steps))
            row = dict(case=asdict(self.case), case_id=self.case.case_id, pid=os.getpid(),
                       steps=self.episode_steps, return_=self.episode_return,
                       success=info["is_success"], reason=info["termination_reason"],
                       combat_hp=info["combat_hp"], run_hp=info["run_hp"])
            if terminated or truncated:
                append_event(self.events, dict(kind="episode", **row))
                info = dict(info, episode_record=row)
            return obs, reward, terminated, truncated, dict(info, case_id=self.case.case_id)
        except Exception as error:
            # This is IPC transport only, NOT a valid transition. SafeVector raises
            # before SB3 can store it, bootstrap it, choose an action or update.
            return np.zeros(OBS_SIZE, np.float32), 0.0, False, False, {"fatal_error": self._failed(error)}

    def action_masks(self):
        try:
            if self.fatal or self.drained:
                raise WorkerFailure("No actions for failed/drained schedule")
            return self.native.action_masks()
        except Exception as error:
            self._failed(error)
            # NaN fails the parent's transport validation, never an all-legal mask.
            return np.full(115, np.nan)

    def close(self):
        if self.native is not None:
            if not self.drained and not self.fatal and not self.native._ended:
                append_event(self.events, dict(kind="unfinished", case_id=self.case.case_id,
                                              steps=self.episode_steps, return_=self.episode_return,
                                              reason="worker_closed_at_budget_or_failure"))
            self.native.close()


class SafeVector(SubprocVecEnv):
    """Standard spawn workers plus fail-before-buffer error propagation."""

    def step_async(self, actions):
        self.submitted_decisions = getattr(self, "submitted_decisions", 0) + self.num_envs
        return super().step_async(actions)

    def reset(self):
        obs = super().reset()
        self._check(self.reset_infos)
        return obs

    @staticmethod
    def _check(infos):
        for info in infos:
            if "fatal_error" in info:
                raise WorkerFailure(json.dumps(info["fatal_error"], sort_keys=True))

    def step_wait(self):
        try:
            result = super().step_wait()
        except (EOFError, BrokenPipeError, ConnectionError) as error:
            raise WorkerFailure("Worker process crashed; started attempts remain in logs") from error
        self._check(result[3])
        self._check(self.reset_infos)
        self.completed_decisions = getattr(self, "completed_decisions", 0) + self.num_envs
        return result

    def env_method(self, method_name, *args, **kwargs):
        results = super().env_method(method_name, *args, **kwargs)
        if method_name == "action_masks" and any(not np.isfinite(mask).all() or not np.asarray(mask).any() for mask in results):
            raise WorkerFailure("Worker mask failure; stop before policy sampling")
        return results

    def close(self):
        if getattr(self, "closed", False):
            return
        # Never block forever receiving a failed in-flight process response.
        for remote in self.remotes:
            try:
                remote.send(("close", None))
            except (BrokenPipeError, EOFError, OSError):
                pass
        for process in self.processes:
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
        self.closed = True


def make_vector(config: dict, split: str, arm: str, root: dict, directory: Path,
                ledger: dict, *, repeat: bool) -> SafeVector:
    directory.mkdir(parents=True, exist_ok=False)
    registry = root.get("_registry_path", str(directory.parent / "rng_registry.sqlite"))
    reserve_static_streams(Path(registry), config)
    count = config["ppo"]["n_envs"] if repeat else 1
    def factory(rank):
        return lambda: ScheduledWorker(config, split, arm, rank, root["schedule_seed"], str(directory), ledger, repeat,
                                       registry)
    return SafeVector([factory(rank) for rank in range(count)], start_method="spawn")


def parameter_hash(model) -> str:
    import hashlib
    h = hashlib.sha256()
    for name, value in model.policy.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def optimizer_hash(model) -> str:
    def encode(value):
        if isinstance(value, torch.Tensor):
            import hashlib
            return dict(shape=list(value.shape), dtype=str(value.dtype),
                        sha256=hashlib.sha256(value.detach().cpu().numpy().tobytes()).hexdigest())
        if isinstance(value, dict):
            return {str(k): encode(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [encode(v) for v in value]
        return value
    return digest(encode(model.policy.optimizer.state_dict()))


def build_weights(model):
    return (model.policy.mlp_extractor.policy_net[0].weight,
            model.policy.mlp_extractor.value_net[0].weight)


@contextmanager
def preserve_learner_rng():
    """SB3.load initializes a model; verification must not perturb training RNG."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


class MeasuredPPO(MaskablePPO):
    """Unmodified PPO update with read-only gradient/step diagnostics afterward."""

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["update_observer"]

    def train(self):
        before = parameter_hash(self)
        started = time.perf_counter()
        gradients = [0.0, 0.0]
        handles = []
        for index, weight in enumerate(build_weights(self)):
            def capture(gradient, index=index):
                gradients[index] = max(gradients[index], float(gradient[:, T_SIZE:].abs().max().detach().cpu()))
            handles.append(weight.register_hook(capture))
        steps = [0]
        handle = self.policy.optimizer.register_step_post_hook(lambda *args: steps.__setitem__(0, steps[0] + 1))
        try:
            super().train()
        finally:
            for h in handles:
                h.remove()
            handle.remove()
        self.optimizer_steps = getattr(self, "optimizer_steps", 0) + steps[0]
        self.rollout_updates = getattr(self, "rollout_updates", 0) + 1
        diagnostic = dict(decisions=self.num_timesteps, ppo_epochs=self._n_updates,
                          optimizer_steps=self.optimizer_steps, rollout_updates=self.rollout_updates,
                          B_gradient_max=gradients, changed=before != parameter_hash(self),
                          B_weight_norm=[float(w[:, T_SIZE:].detach().norm().cpu()) for w in build_weights(self)])
        diagnostic["update_seconds"] = time.perf_counter()-started
        if not all(torch.isfinite(p).all() for p in self.policy.parameters()):
            raise RuntimeError("Nonfinite policy parameters")
        if self.rollout_updates == 1 and (not diagnostic["changed"] or (self.compact_arm == "M1" and not all(g > 0 for g in gradients))):
            raise RuntimeError("No genuine parameter update or missing M1 B gradient flow")
        observer = getattr(self, "update_observer", None)
        if observer:
            observer(self, diagnostic)


def make_model(env, config: dict, root: dict, arm: str):
    hp = dict(config["ppo"])
    hp.pop("n_envs")
    model = MeasuredPPO("MlpPolicy", env, seed=root["learner_seed"], device=config["device"],
                        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=torch.nn.Tanh),
                        verbose=0, **hp)
    with torch.no_grad():
        for weight in build_weights(model):
            weight[:, T_SIZE:] = 0
    model.compact_schema_hash, model.compact_task_version = SCHEMA_HASH, TASK_VERSION
    model.compact_runner_version, model.compact_arm = RUNNER_VERSION, arm
    model.compact_protocol_hash = digest(config)
    model.optimizer_steps, model.rollout_updates = 0, 0
    if model.policy.optimizer.state:
        raise RuntimeError("Fresh Adam required")
    return model


def verify_model(model, config):
    if (model.observation_space.shape != (482,) or model.action_space.n != 115
            or getattr(model, "compact_schema_hash", None) != SCHEMA_HASH
            or getattr(model, "compact_task_version", None) != TASK_VERSION
            or getattr(model, "compact_runner_version", None) != RUNNER_VERSION
            or getattr(model, "compact_protocol_hash", None) != digest(config)):
        raise ValueError("Incompatible model/protocol; no automatic V1 retagging or reshaping")


def parity(model, obs, masks) -> dict:
    training = model.policy.training
    model.policy.set_training_mode(False)
    try:
        a = np.array(obs, copy=True)
        b = np.array(obs, copy=True)
        a[:, T_SIZE:] = 0
        b[:, T_SIZE:] = 0.25  # tests the nonzero branch even for M0's input
        with torch.no_grad():
            ta, _ = model.policy.obs_to_tensor(a)
            tb, _ = model.policy.obs_to_tensor(b)
            la = model.policy.get_distribution(ta, action_masks=masks).distribution.logits
            lb = model.policy.get_distribution(tb, action_masks=masks).distribution.logits
            va, vb = model.policy.predict_values(ta), model.policy.predict_values(tb)
            if not (torch.allclose(la, lb, atol=1e-6, rtol=1e-5) and torch.allclose(va, vb, atol=1e-6, rtol=1e-5)
                    and torch.equal(la.argmax(1), lb.argmax(1))):
                raise RuntimeError("Initial B zero-column function preservation failed")
        return dict(logit_max_abs=float((la-lb).abs().max().cpu()), value_max_abs=float((va-vb).abs().max().cpu()),
                    parameter_hash=parameter_hash(model), optimizer_state_entries=len(model.policy.optimizer.state))
    finally:
        model.policy.set_training_mode(training)


class InitialParity(BaseCallback):
    def __init__(self, path: Path):
        super().__init__()
        self.path = path

    def _on_rollout_start(self):
        if self.model.num_timesteps == 0:
            write_new(self.path, parity(self.model, self.model._last_obs, get_action_masks(self.training_env)))

    def _on_step(self):
        return True


def summarize(rows: list[dict]) -> dict:
    def stats(items):
        n = len(items)
        return dict(attempts=n, completed=sum(r["status"] == "completed" for r in items),
                    verified_wins=sum(r.get("success", False) for r in items),
                    win_rate=sum(r.get("success", False) for r in items)/n if n and all(r["status"] == "completed" for r in items) else None,
                    verified_win_lower_bound=sum(r.get("success", False) for r in items)/n if n else None,
                    deaths=sum(r.get("reason") == "death" for r in items),
                    timeouts=sum(r.get("reason") in ("decision_limit", "combat_turn_limit") for r in items),
                    errors=sum(r["status"] == "error" for r in items), not_run=sum(r["status"] == "not_run" for r in items))
    result = stats(rows)
    for field in ("encounter", "build"):
        result[field] = {name: stats([r for r in rows if r["case"][field] == name])
                         for name in sorted({r["case"][field] for r in rows})}
    return result


def evaluate(model, config: dict, root: dict, split: str, arm: str, directory: Path, ledger: dict,
             *, _final_seal_hash: str | None = None) -> dict:
    """Separate worker; deterministic PPO or separately seeded uniform legal actions."""
    if split not in ("development", "validation", "final"):
        raise ValueError("Evaluation split must be explicit")
    if split == "final" and not _final_seal_hash:
        raise ValueError("Locked final requires the all-model seal operation")
    if model is not None:
        verify_model(model, config)
        if model.compact_arm != arm:
            raise ValueError("Model arm and evaluation observation arm differ")
    ordered = ordered_cases(cases(config, split), root["schedule_seed"])
    rows = [dict(case=asdict(c), case_id=c.case_id, status="not_run",
                 build_stratum="trained_type" if c.build in config["splits"]["train"]["builds"] else "heldout_recipe",
                 encounter_stratum="trained_type" if c.encounter in config["splits"]["train"]["encounters"] else "heldout_type") for c in ordered]
    before = parameter_hash(model) if model is not None else None
    updates = getattr(model, "_n_updates", None)
    optimizer = optimizer_hash(model) if model is not None else None
    previous_mode = model.policy.training if model is not None else None
    env = None
    error = None
    rng = np.random.default_rng(config["random_seed"])
    started = time.perf_counter()
    try:
        if model is not None:
            model.policy.set_training_mode(False)
        env = make_vector(config, split, arm, root, directory, ledger, repeat=False)
        obs = env.reset()
        for index in range(len(rows)):
            while True:
                mask = get_action_masks(env)
                if model is None:
                    action = np.array([rng.choice(np.flatnonzero(mask[0]))])
                else:
                    with torch.no_grad():
                        action, _ = model.predict(obs, action_masks=mask, deterministic=True)
                obs, _, done, infos = env.step(action)
                if done[0]:
                    record = infos[0]["episode_record"]
                    if record["case_id"] != rows[index]["case_id"]:
                        raise WorkerFailure("Evaluation case order mismatch")
                    rows[index].update(record, status="completed")
                    break
    except BaseException as caught:
        error = type(caught).__name__
        next_row = next((r for r in rows if r["status"] == "not_run"), None)
        if next_row is not None:
            next_row.update(status="error", error=error)
    finally:
        if env is not None:
            env.close()
        if model is not None:
            model.policy.set_training_mode(previous_mode)
            if (before != parameter_hash(model) or updates != model._n_updates
                    or optimizer != optimizer_hash(model)):
                raise RuntimeError("Evaluation changed model/optimizer state")
    report = dict(split=split, policy="uniform-legal" if model is None else "deterministic-PPO",
                  seconds=time.perf_counter()-started, rows=rows, summary=summarize(rows), error=error,
                  final_seal_hash=_final_seal_hash)
    directory.mkdir(parents=True, exist_ok=True)
    write_new(directory / "report.json", report)
    if error:
        raise WorkerFailure("Evaluation aborted; all assigned rows retained in report")
    return report


class PostUpdateCheckpoint:
    """Called only after train() returns, never from pre-update rollout_end."""

    def __init__(self, directory: Path, config: dict, root: dict, arm: str, ledger: dict, split: str):
        self.directory, self.config, self.root, self.arm, self.ledger, self.split = directory, config, root, arm, ledger, split
        self.saved = []
        self.started = time.perf_counter()
        self.validation_seconds = 0.0
        self.callback_seconds = 0.0
        self.update_seconds = 0.0

    def __call__(self, model, diagnostic):
        self.update_seconds += diagnostic["update_seconds"]
        append_event(self.directory / "updates.jsonl", diagnostic)
        if model.num_timesteps in self.config["checkpoints"]:
            self.save(model)

    def save(self, model):
        started = time.perf_counter()
        step = int(model.num_timesteps)
        path = self.directory / f"checkpoint_{step}.zip"
        if path.exists():
            raise FileExistsError(path)
        model.save(path)
        # Immediate load test checks the serialized, post-update policy itself.
        with preserve_learner_rng():
            loaded = MeasuredPPO.load(path, device=self.config["device"])
        verify_model(loaded, self.config)
        if parameter_hash(loaded) != parameter_hash(model) or loaded.num_timesteps != step:
            raise RuntimeError("Checkpoint load mismatch")
        if optimizer_hash(loaded) != optimizer_hash(model):
            raise RuntimeError("Checkpoint optimizer load mismatch")
        receipt = dict(decisions=step, ppo_epochs=model._n_updates, optimizer_steps=model.optimizer_steps,
                       rollout_updates=model.rollout_updates, sha256=file_hash(path), parameters=parameter_hash(model))
        write_new(self.directory / f"checkpoint_{step}.json", receipt)
        self.saved.append(receipt)
        report = evaluate(model, self.config, self.root, self.split, self.arm,
                          self.directory / f"validation_{step}", self.ledger)
        self.validation_seconds += report["seconds"]
        self.callback_seconds += time.perf_counter()-started


def run_arm(config: dict, ledger: dict, root: dict, arm: str, output: Path, *, engineering=False) -> dict:
    validate(config, ledger, engineering=engineering)
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "configuration.json", dict(protocol=config, protocol_hash=digest(config), root=root, arm=arm,
                                                 engineering=engineering, ledger_hash=digest(ledger)))
    split = "development" if engineering else "train"
    evaluation_split = "development" if engineering else "validation"
    env = None
    started = time.perf_counter()
    observer = None
    model = None
    try:
        env = make_vector(config, split, arm, root, output / "training", ledger, repeat=True)
        model = make_model(env, config, root, arm)
        if root.get("_initial_parameters") is not None and parameter_hash(model) != root["_initial_parameters"]:
            raise RuntimeError("Paired initialization mismatch before training")
        observer = PostUpdateCheckpoint(output, config, root, arm, ledger, evaluation_split)
        observer.save(model)  # untrained checkpoint zero
        initial_callback_seconds = observer.callback_seconds
        model.update_observer = observer
        learn_started = time.perf_counter()
        model.learn(total_timesteps=config["budget"], callback=InitialParity(output / "initial_parity.json"), progress_bar=False)
        resident_seconds = time.perf_counter()-learn_started - (observer.callback_seconds-initial_callback_seconds)
        if (model.num_timesteps != config["budget"] or env.submitted_decisions != config["budget"]
                or env.completed_decisions != config["budget"]
                or [r["decisions"] for r in observer.saved] != config["checkpoints"]):
            raise RuntimeError("Budget/checkpoint positions differ from sealed protocol")
        seconds = time.perf_counter()-started
        report = dict(status="complete", decisions=model.num_timesteps, optimizer_steps=model.optimizer_steps,
                      submitted_decisions=env.submitted_decisions, completed_decisions=env.completed_decisions,
                      rollout_updates=model.rollout_updates, elapsed_seconds=seconds,
                      validation_seconds=observer.validation_seconds,
                      resident_training_seconds=resident_seconds, update_seconds=observer.update_seconds,
                      resident_decisions_per_second=model.num_timesteps/resident_seconds,
                      nonvalidation_seconds=seconds-observer.validation_seconds,
                      decisions_per_nonvalidation_second=model.num_timesteps/(seconds-observer.validation_seconds),
                      checkpoints=observer.saved)
        write_new(output / "complete.json", report)
        return report
    except BaseException as error:
        write_new(output / "failed.json", dict(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                   exception=type(error).__name__, decisions=getattr(model, "num_timesteps", 0),
                   message=str(error), submitted_decisions=getattr(env, "submitted_decisions", 0),
                   completed_decisions=getattr(env, "completed_decisions", 0),
                   completed_checkpoints=[] if observer is None else observer.saved,
                   accounting="worker logs retain started/completed/fatal attempts; unfinished rollouts are not checkpointed"))
        raise
    finally:
        if env is not None:
            env.close()


def run_experiment(config: dict, ledger: dict, output: Path) -> None:
    validate(config, ledger)
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "protocol.json", config)
    write_new(output / "seed_inventory.json", ledger)
    baseline_root = dict(config["roots"][0], _registry_path=str((output / "rng_registry.sqlite").resolve()))
    evaluate(None, config, baseline_root, "validation", "M1", output / "random_validation", ledger)
    for declared in config["roots"]:
        root = dict(declared, _registry_path=str((output / "rng_registry.sqlite").resolve()))
        root_path = output / root["label"]
        root_path.mkdir()
        receipts = []
        for arm in ("M0", "M1"):
            if receipts:
                root["_initial_parameters"] = receipts[0]
            result = run_arm(config, ledger, root, arm, root_path / arm)
            receipts.append(result["checkpoints"][0]["parameters"])
        if receipts[0] != receipts[1]:
            raise RuntimeError("Paired roots did not start from identical policy parameters")
        write_new(root_path / "pair.json", dict(initial_parameter_hash=receipts[0], root=declared))


def seal_final(experiment: Path) -> Path:
    config = json.loads((experiment / "protocol.json").read_text())
    ledger = json.loads((experiment / "seed_inventory.json").read_text())
    validate(config, ledger)
    models = []
    for root in config["roots"]:
        pair = json.loads((experiment / root["label"] / "pair.json").read_text())
        for arm in ("M0", "M1"):
            run = experiment / root["label"] / arm
            complete = json.loads((run / "complete.json").read_text())
            if complete["status"] != "complete" or complete["decisions"] != config["budget"]:
                raise ValueError("Incomplete matched experiment")
            zero = json.loads((run / "checkpoint_0.json").read_text())
            if zero["parameters"] != pair["initial_parameter_hash"]:
                raise ValueError("Invalid paired initialization")
            for step in (0, config["budget"]):
                path = run / f"checkpoint_{step}.zip"
                receipt = json.loads((run / f"checkpoint_{step}.json").read_text())
                if file_hash(path) != receipt["sha256"]:
                    raise ValueError("Checkpoint artifact changed")
                models.append(dict(root=root, arm=arm, step=step, path=str(path.resolve()), sha256=file_hash(path)))
    path = experiment / "final_seal.json"
    write_new(path, dict(protocol_hash=digest(config), protocol_path=str((experiment / "protocol.json").resolve()),
                         ledger_path=str((experiment / "seed_inventory.json").resolve()), ledger_hash=digest(ledger),
                         models=models, registry=str((experiment / "rng_registry.sqlite").resolve()),
                         registry_hash=file_hash(experiment / "rng_registry.sqlite")))
    return path


def evaluate_final(seal_path: Path, output: Path) -> None:
    import shutil
    seal = json.loads(seal_path.read_text())
    config = json.loads(Path(seal["protocol_path"]).read_text())
    ledger = json.loads(Path(seal["ledger_path"]).read_text())
    validate(config, ledger)
    if digest(config) != seal["protocol_hash"] or digest(ledger) != seal["ledger_hash"]:
        raise ValueError("Sealed protocol/inventory changed")
    expected = {(r["label"], arm, step) for r in config["roots"] for arm in ("M0", "M1") for step in (0, config["budget"])}
    if {(m["root"]["label"], m["arm"], m["step"]) for m in seal["models"]} != expected or len(seal["models"]) != len(expected):
        raise ValueError("Final gate must include all roots/arms and their untrained controls")
    if file_hash(seal["registry"]) != seal["registry_hash"] or any(file_hash(m["path"]) != m["sha256"] for m in seal["models"]):
        raise ValueError("Sealed model/RNG registry changed")
    # One gate per canonical experiment, including copied seals and interrupted gates.
    if output.exists():
        raise FileExistsError(output)
    marker = Path(seal["protocol_path"]).parent / "final_opened.json"
    write_new(marker, dict(output=str(output.resolve()), seal_hash=file_hash(seal_path)))
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(seal["registry"], output / "rng_registry.sqlite")
    root = dict(config["roots"][0], _registry_path=str((output / "rng_registry.sqlite").resolve()))
    evaluate(None, config, root, "final", "M1", output / "random", ledger, _final_seal_hash=file_hash(seal_path))
    for item in seal["models"]:
        root = dict(item["root"], _registry_path=str((output / "rng_registry.sqlite").resolve()))
        model = MeasuredPPO.load(item["path"], device=config["device"])
        evaluate(model, config, root, "final", item["arm"],
                 output / f"{root['label']}_{item['arm']}_{item['step']}", ledger, _final_seal_hash=file_hash(seal_path))


def engineering_config(*, device="cpu", benchmark=False) -> dict:
    from sts2_env.gym_env.compact_ppo_protocol import checkpoint_steps, template
    config = template()
    config.update(device=device, budget=2048 if benchmark else 64,
                  roots=[dict(label="engineering", learner_seed=0, schedule_seed=6885)], random_seed=42)
    config["ppo"].update(n_envs=4 if benchmark else 2, n_steps=512 if benchmark else 16,
                         batch_size=256 if benchmark else 32, n_epochs=10 if benchmark else 1)
    config["max_decisions"] = 2000 if benchmark else 8
    for spec in config["splits"].values():
        spec["origins"] = []
    config["splits"]["development"] = dict(origins=[42], builds=["starter"], encounters=["setup_shrinker_beetle_weak"])
    config["checkpoints"] = checkpoint_steps(config["budget"], config["ppo"]["n_envs"] * config["ppo"]["n_steps"])
    return config

