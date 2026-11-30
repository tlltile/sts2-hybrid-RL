"""Frozen policy parity, RNG isolation and independent validation/checkpoint clocks."""
import hashlib
import random
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
import torch

from sts2_env.gym_env.hp_curriculum import load_continuation, evaluate_hp_panel, policy_digest
from sts2_env.gym_env.hp_parallel_evaluation import ParallelHPEvaluator
from sts2_env.gym_env.run_native_combat import HALLWAY_SCENARIOS


@pytest.fixture(scope="module")
def model():
    checkpoint = Path("output/hp_matched_v1_20261030/control_seed1/final_model.zip")
    if not checkpoint.exists(): pytest.skip("Local completed checkpoint unavailable")
    torch.set_num_threads(1)
    return load_continuation(checkpoint, None, 1)


def test_parallel_scalar_batch_and_persistent_workers_match_serial(model, tmp_path):
    from scripts.benchmark_hp_validation import RecordingPolicy
    recorder = RecordingPolicy(model)
    scenarios = (HALLWAY_SCENARIOS[0], HALLWAY_SCENARIOS[-1])
    reference = evaluate_hp_panel(recorder, [300000], directory=tmp_path, tag="legacy",
                                  scenarios=scenarios, hp_levels=(80,40))["episodes"]
    offset = 0
    for row in reference:
        digest = hashlib.sha256()
        for action in recorder.actions[offset:offset + row["decisions"]]: digest.update(action.to_bytes(2, "little"))
        row["action_sha256"] = digest.hexdigest()
        offset += row["decisions"]
    for inference in ("scalar", "batch"):
        evaluator = ParallelHPEvaluator(2, inference, scenarios=scenarios)
        try:
            pids = [p.pid for p in evaluator.processes]
            for repeat in range(2):
                result = evaluator.evaluate(model, [300000], directory=tmp_path,
                    tag=f"{inference}_{repeat}", hp_levels=(80,40))
                assert result["episodes"] == reference
                assert [p.pid for p in evaluator.processes] == pids
                assert result["startup_included"] == (repeat == 0)
        finally: evaluator.close()


def test_validation_preserves_training_rng_weights_and_existing_reports(model, tmp_path):
    evaluator = ParallelHPEvaluator(1, scenarios=HALLWAY_SCENARIOS[:1])
    try:
        torch_before, np_before, py_before = torch.get_rng_state(), np.random.get_state(), random.getstate()
        digest = policy_digest(model)
        evaluator.evaluate(model, [300000], directory=tmp_path, tag="one", hp_levels=(40,))
        assert torch.equal(torch_before, torch.get_rng_state())
        after = np.random.get_state()
        assert np_before[0] == after[0] and np.array_equal(np_before[1], after[1]) and np_before[2:] == after[2:]
        assert py_before == random.getstate() and policy_digest(model) == digest
        old = (tmp_path / "one.monitor.csv").read_bytes()
        with pytest.raises(FileExistsError):
            evaluator.evaluate(model, [300000], directory=tmp_path, tag="one")
        assert (tmp_path / "one.monitor.csv").read_bytes() == old
    finally: evaluator.close()


def test_validation_clock_is_independent_of_checkpoint_clock(tmp_path):
    from scripts.train_combat_hp import make_callback
    callback = make_callback(tmp_path, 100352, 10000, 25000, [300000], {}, eval_workers=0)
    saved, evaluated = [], []
    callback.model = SimpleNamespace(save=lambda p: saved.append(p.name))
    callback.evaluate = lambda steps: evaluated.append(steps)
    for steps in (10000, 20000, 24996, 25000, 30000, 40000, 50000):
        callback.num_timesteps = 100352 + steps
        assert callback._on_step()
    assert saved == ["continuation_25000.zip", "continuation_50000.zip"]
    assert evaluated == [10000, 20000, 30000, 40000, 50000]


def test_callback_reuses_workers_and_writes_best_without_training(model, tmp_path):
    from stable_baselines3.common.logger import configure
    from scripts.train_combat_hp import make_callback
    model.set_logger(configure(str(tmp_path / "logger"), []))
    (tmp_path / "selected").mkdir()
    callback = make_callback(tmp_path, model.num_timesteps, 25000, 25000, [300000],
        {"scenarios": HALLWAY_SCENARIOS[:1]}, eval_workers=2)
    callback.model = model
    try:
        callback.evaluate(25000)
        pids = [p.pid for p in callback.evaluator.processes]
        callback.evaluate(50000)
        assert [p.pid for p in callback.evaluator.processes] == pids
        assert callback.best_path.is_file()
        assert callback.best_steps == 25000  # Strict tie keeps earliest candidate.
        assert callback.validation_seconds > 0
    finally: callback.close()


def test_schedule_migration_requires_explicit_protocol_and_identical_engine(tmp_path):
    import json
    from sts2_env.gym_env.hp_curriculum import verify_pair
    source = Path("output/hp_matched_v1_20261030/control_seed1/config.json")
    if not source.exists(): pytest.skip("Local completed run unavailable")
    control = json.loads(source.read_text())
    curriculum = dict(control, arm="curriculum", training_hp=[80,60,40], eval_freq=25000)
    curriculum["source_code_sha256"] = dict(control["source_code_sha256"])
    training_key = next(k for k in curriculum["source_code_sha256"] if k.endswith("train_combat_hp.py"))
    curriculum["source_code_sha256"][training_key] = "reviewed evaluation-only change"
    dirs = [tmp_path / name for name in ("control", "curriculum")]
    for directory, config in zip(dirs, (control, curriculum)):
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Unmatched"): verify_pair(*dirs)
    assert verify_pair(*dirs, protocol="final")["matched"]
    assert verify_pair(*dirs, protocol="common-grid")["matched"]
    engine_key = next(k for k in curriculum["source_code_sha256"] if k.endswith("run_env.py"))
    curriculum["source_code_sha256"][engine_key] = "changed gameplay"
    (dirs[1] / "config.json").write_text(json.dumps(curriculum))
    with pytest.raises(ValueError, match="Environment"): verify_pair(*dirs, protocol="final")
