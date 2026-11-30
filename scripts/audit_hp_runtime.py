"""Read-only completed-run integrity and retrospective validation timing audit."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import torch
from stable_baselines3.common.save_util import load_from_zip_file

from sts2_env.gym_env.hp_curriculum import source_hashes


def audit(source):
    torch.set_num_threads(1)
    config = json.loads((source / "config.json").read_text())
    completion = json.loads((source / "completion.json").read_text())
    archives = []
    for path in sorted(source.rglob("*.zip")):
        with zipfile.ZipFile(path) as archive:
            assert archive.testzip() is None
        data, params, _ = load_from_zip_file(path, device="cpu")
        assert data["combat_observation_schema"] == "combat-prefix-217-v1"
        assert data["combat_action_schema"] == "run-prefix-115-v1"
        assert data["observation_space"].shape == (217,) and data["action_space"].n == 115
        for name in ("n_steps", "n_epochs", "batch_size", "gamma", "ent_coef"):
            assert data[name] == config.get(name, config["inherited_hyperparameters"].get(name))
        assert all(torch.isfinite(value).all() for value in params["policy"].values())
        optimizer = params["policy.optimizer"]
        assert optimizer["state"] and optimizer["param_groups"]
        steps = []
        for state in optimizer["state"].values():
            assert "exp_avg" in state and "exp_avg_sq" in state
            assert all(not torch.is_tensor(value) or torch.isfinite(value).all() for value in state.values())
            steps.append(float(state["step"]))
        assert min(steps) > 0
        archives.append(dict(path=str(path.relative_to(source)), timesteps=data["num_timesteps"],
            optimizer_steps_min=min(steps), optimizer_steps_max=max(steps),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    expected = ["final_model.zip", "best_model.zip"] + [f"checkpoints/continuation_{n}.zip" for n in (25000,50000,75000,100000)]
    assert all((source / p).is_file() for p in expected)
    assert completion["actual_additional_timesteps"] == config["expected_additional_timesteps"]
    assert completion["final_timesteps"] == config["expected_final_timesteps"]
    timings = []
    for path in sorted((source / "validation").glob("*.monitor.csv")):
        with path.open() as stream:
            start = json.loads(next(stream)[1:])["t_start"]
            rows = list(csv.DictReader(stream))
        report = json.loads(path.with_name(path.name.replace(".monitor.csv", ".json")).read_text())
        assert len(rows) == len(report["episodes"]) == 960
        assert report["seeds"] == list(range(300000, 300020))
        assert all(300000 <= r["seed"] < 300020 for r in report["episodes"])
        timings.append(dict(panel=path.stem, start=start, seconds=float(rows[-1]["t"]),
                            episodes=len(rows), macro_win_rate=report["macro_win_rate"]))
    starts = []
    for path in (source / "train_logs").glob("*.monitor.csv"):
        with path.open() as stream: starts.append(json.loads(next(stream)[1:])["t_start"])
    end = max(r["start"] + r["seconds"] for r in timings)
    wall = end - min(starts)
    validation = sum(r["seconds"] for r in timings)
    selected = Path(completion["selected_checkpoint"])
    assert hashlib.sha256(selected.read_bytes()).hexdigest() == hashlib.sha256((source / "best_model.zip").read_bytes()).hexdigest()
    final = json.loads((source / "validation/validation_100352_final.json").read_text())
    return dict(config=config, completion=completion, checkpoints=archives, validation_panels=timings,
        observed_wall_seconds=wall, validation_seconds=validation, validation_fraction=validation/wall,
        training_initialization_logging_checkpoint_seconds=wall-validation,
        mean_panel_seconds=float(np.mean([r["seconds"] for r in timings])),
        final_metrics=final["by_type_hp"], preserved_source_sha256=source_hashes(source), assessment_used=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    before = source_hashes(args.source)
    report = audit(args.source)
    assert before == source_hashes(args.source)
    with (args.output / "audit.json").open("x") as stream: json.dump(report, stream, indent=2)
    print(json.dumps({k:v for k,v in report.items() if k not in ("config", "preserved_source_sha256", "checkpoints", "validation_panels")}, indent=2))
