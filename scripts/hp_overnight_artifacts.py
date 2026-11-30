"""Read-only, fail-closed completion verification for the matched HP study."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile


class ArtifactError(RuntimeError):
    pass


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ArtifactError(f"Missing or invalid JSON: {path}: {exc}") from exc


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ArtifactVerifier:
    def __init__(self, root):
        import torch
        from stable_baselines3.common.save_util import load_from_zip_file
        from sts2_env.gym_env.hp_curriculum import load_continuation, policy_digest, source_hashes
        self.root = Path(root).resolve()
        self.source = self.root / "output/combat_hallway_100k_seed0_29259_11153"
        self.source_hashes = source_hashes
        torch.set_num_threads(1)
        self.original_hashes = source_hashes(self.source)
        checkpoint = self.source / "final_model.zip"
        if not checkpoint.is_file(): raise ArtifactError(f"Original checkpoint missing: {checkpoint}")
        self.source_sha = sha256(checkpoint)
        self.original = load_continuation(checkpoint, None, 1)
        self.initial_policy_sha = policy_digest(self.original)
        self.original_data, self.original_params, _ = load_from_zip_file(checkpoint, device="cpu")
        if self.original.num_timesteps != 100352:
            raise ArtifactError("Original checkpoint is not the expected 100352-step baseline")

    def assert_source_unchanged(self):
        if self.original_hashes != self.source_hashes(self.source):
            raise ArtifactError("Original checkpoint/log artifacts changed")

    def verify_run(self, arm, seed):
        import numpy as np
        import torch
        from stable_baselines3.common.save_util import load_from_zip_file
        from sts2_env.gym_env.hp_curriculum import (
            HP_VERSION, VALIDATION_SEEDS, load_continuation, worker_seed,
        )
        from sts2_env.gym_env.run_native_combat import HALLWAY_SCENARIOS
        run = self.root / "output/hp_matched_v1_20261030" / f"{arm}_seed{seed}"
        if not run.exists(): return None
        if not run.is_dir(): raise ArtifactError(f"Run path is not a directory: {run}")
        cfg, done = read_json(run/"config.json"), read_json(run/"completion.json")
        required = dict(arm=arm, seed=seed, total_timesteps=100000, n_envs=4,
            n_steps=512, batch_size=256, n_epochs=10, checkpoint_freq=25000,
            max_decisions=2000, max_combat_turns=200, hp_version=HP_VERSION,
            source_timesteps=100352, expected_additional_timesteps=100352,
            expected_final_timesteps=200704, observation_size=217, action_size=115,
            source_checkpoint_sha256=self.source_sha, initial_policy_sha256=self.initial_policy_sha,
            worker_seeds=[worker_seed(seed,i) for i in range(4)],
            validation_seeds=list(VALIDATION_SEEDS),
            training_hp=[80] if arm == "control" else [80,60,40], reset_num_timesteps=False,
            assessment_used=False)
        for key,value in required.items():
            if cfg.get(key) != value: raise ArtifactError(f"{run.name}: incompatible {key}: {cfg.get(key)!r}")
        if Path(cfg["source_checkpoint"]).resolve() != (self.source/"final_model.zip").resolve():
            raise ArtifactError(f"{run.name}: run did not use the original source checkpoint")
        if (self.root/Path(cfg["source"])).resolve()!=self.source:
            raise ArtifactError(f"{run.name}: source-directory argument is inconsistent")
        inherited=dict(learning_rate=0.0003,**{key:self.original_data[key] for key in ("gamma","ent_coef","gae_lambda","max_grad_norm")})
        if cfg.get("inherited_hyperparameters")!=inherited:
            raise ArtifactError(f"{run.name}: recorded PPO configuration differs from source")
        legacy = arm == "control" and seed == 1 and cfg.get("eval_freq") == 10000
        if not legacy and (cfg.get("eval_freq"),cfg.get("eval_workers"),cfg.get("eval_inference")) != (25000,4,"scalar"):
            raise ArtifactError(f"{run.name}: incompatible validation configuration")
        for file in ("run_env.py", "run_native_combat.py"):
            hashes = [v for k,v in cfg["source_code_sha256"].items() if k.replace("\\","/").endswith("/"+file)]
            if hashes != [sha256(self.root/"sts2_env/gym_env"/file)]:
                raise ArtifactError(f"{run.name}: environment code differs: {file}")
        if done.get("actual_additional_timesteps") != 100352 or done.get("final_timesteps") != 200704 or done.get("assessment_used") is not False:
            raise ArtifactError(f"{run.name}: incomplete/wrong training budget or assessment flag")
        preservation = read_json(run/"source_preservation.json")
        if not preservation.get("unchanged") or preservation.get("source_sha256") != self.original_hashes:
            raise ArtifactError(f"{run.name}: source preservation verification failed")
        base_opt = self.original_params["policy.optimizer"]
        archive_info = []
        expected = [("final_model.zip",100352),("best_model.zip",int(done["best_steps"]))]
        expected += [(f"checkpoints/continuation_{n}.zip",n) for n in (25000,50000,75000,100000)]
        selected = Path(done["selected_checkpoint"]).resolve()
        if run.resolve() not in selected.parents or not selected.is_file():
            raise ArtifactError(f"{run.name}: missing/unsafe selected checkpoint")
        if sha256(selected) != sha256(run/"best_model.zip"):
            raise ArtifactError(f"{run.name}: selected/best checkpoint bytes differ")
        expected_paths = {str((run/name).resolve()):steps for name,steps in expected}
        expected_paths[str(selected)] = int(done["best_steps"])
        for path in sorted(run.rglob("*.zip")):
            try:
                with zipfile.ZipFile(path) as stream:
                    if stream.testzip() is not None: raise ArtifactError(f"Corrupt ZIP: {path}")
                data,params,_ = load_from_zip_file(path,device="cpu")
                if data["observation_space"].shape != (217,) or data["action_space"].n != 115:
                    raise ArtifactError(f"Interface mismatch: {path}")
                if data["observation_space"]!=self.original_data["observation_space"] or data["action_space"]!=self.original_data["action_space"]:
                    raise ArtifactError(f"Space bounds changed: {path}")
                if (data.get("combat_observation_schema"),data.get("combat_action_schema"))!=("combat-prefix-217-v1","run-prefix-115-v1"):
                    raise ArtifactError(f"Schema mismatch: {path}")
                if data.get("seed") != seed or data.get("combat_task_version") != "run-native-combat-v1":
                    raise ArtifactError(f"Seed/task mismatch: {path}")
                if data.get("combat_curriculum_version")!=f"{HP_VERSION}:{arm}":
                    raise ArtifactError(f"HP curriculum version mismatch: {path}")
                for key in ("n_envs","n_steps","batch_size","n_epochs","gamma","gae_lambda","ent_coef","vf_coef","max_grad_norm","normalize_advantage","target_kl","policy_kwargs"):
                    if data[key] != self.original_data[key]: raise ArtifactError(f"PPO setting changed: {path}: {key}")
                if data["lr_schedule"](1.0) != 0.0003 or data["clip_range"](1.0) != 0.2:
                    raise ArtifactError(f"Learning-rate/clip schedule changed: {path}")
                for key,tensor in self.original_params["policy"].items():
                    value=params["policy"][key]
                    if value.shape != tensor.shape or not torch.isfinite(value).all(): raise ArtifactError(f"Invalid policy tensor: {path}")
                opt=params["policy.optimizer"]
                if opt["param_groups"] != base_opt["param_groups"] or opt["state"].keys() != base_opt["state"].keys():
                    raise ArtifactError(f"Optimizer configuration changed: {path}")
                additional = int(data["num_timesteps"])-100352
                if not 0 < additional <= 100352: raise ArtifactError(f"Invalid timestep: {path}")
                if str(path.resolve()) in expected_paths and additional != expected_paths[str(path.resolve())]:
                    raise ArtifactError(f"Incorrect checkpoint timestep: {path}")
                updates = additional//2048
                if data["_n_updates"] != self.original_data["_n_updates"] + updates*10:
                    raise ArtifactError(f"Optimizer update counter mismatch: {path}")
                for key,state in opt["state"].items():
                    reference=base_opt["state"][key]
                    if float(state["step"]) != float(reference["step"])+updates*80:
                        raise ArtifactError(f"Adam step mismatch: {path}")
                    for moment in ("exp_avg","exp_avg_sq"):
                        if state[moment].shape != reference[moment].shape or not torch.isfinite(state[moment]).all():
                            raise ArtifactError(f"Invalid optimizer tensor: {path}")
                archive_info.append(dict(path=str(path.relative_to(run)),timesteps=data["num_timesteps"],sha256=sha256(path)))
            except ArtifactError: raise
            except Exception as exc: raise ArtifactError(f"Cannot load {path}: {exc}") from exc
        if any(not (run/name).is_file() for name,_ in expected): raise ArtifactError(f"Missing required checkpoint: {run}")
        # Construct the actual final policy as well as checking its serialized tensors.
        model=load_continuation(run/"final_model.zip",None,seed)
        if model.num_timesteps != 200704: raise ArtifactError(f"Cannot load final model: {run}")
        case_set={(hp,s.scenario_id,sid) for hp in (80,60,40) for s in HALLWAY_SCENARIOS for sid in VALIDATION_SEEDS}
        interval=cfg["eval_freq"]
        tags=[str(n) for n in range(interval,100353,interval)]+["100352_final"]
        for tag in tags:
            report=read_json(run/"validation"/f"validation_{tag}.json")
            rows=report["episodes"]
            if report["seeds"] != list(VALIDATION_SEEDS) or len(rows) != 960 or {(r["starting_hp"],r["scenario"],r["seed"]) for r in rows} != case_set:
                raise ArtifactError(f"Incomplete validation: {run.name}/{tag}")
            if not np.isclose(report["macro_win_rate"],np.mean([r["win"] for r in rows])):
                raise ArtifactError(f"Inconsistent validation metrics: {run.name}/{tag}")
            if not (run/"validation"/f"validation_{tag}.monitor.csv").is_file():
                raise ArtifactError(f"Missing validation Monitor: {run.name}/{tag}")
        best_tag="100352_final" if done["best_steps"]==100352 else str(done["best_steps"])
        best_report=read_json(run/"validation"/f"validation_{best_tag}.json")
        if not np.isclose(done["best_validation_macro_win_rate"],best_report["macro_win_rate"]):
            raise ArtifactError(f"Best checkpoint metadata mismatch: {run}")
        if any(not (run/"train_logs"/f"worker_{i}.monitor.csv").is_file() for i in range(4)) or not list((run/"tb_logs").rglob("events.out.tfevents.*")):
            raise ArtifactError(f"Missing training Monitor/TensorBoard logs: {run}")
        self.assert_source_unchanged()
        final_report=read_json(run/"validation/validation_100352_final.json")
        return dict(arm=arm,seed=seed,directory=str(run),final_sha256=sha256(run/"final_model.zip"),
            final_timesteps=200704,additional_timesteps=100352,archives=archive_info,
            final_validation_macro=final_report["macro_win_rate"],source_unchanged=True,
            run_sha256=self.source_hashes(run))
