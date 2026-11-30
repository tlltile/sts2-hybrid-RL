"""Focused runner checks. Native execution uses only the opened seed42 fixture."""
from __future__ import annotations

import copy
import json
import os
import random
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import torch

from sts2_env.core.rng import Rng
from sts2_env.gym_env import compact_ppo_protocol as protocol
from sts2_env.gym_env import compact_ppo_runner as runner
from sts2_env.gym_env.compact_mvp_observation import T_SIZE


@pytest.fixture(autouse=True)
def deterministic_runtime():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def ledger():
    return dict(complete=False, origin_seeds=[42], rng_seeds=[], learner_seeds=[])


def events(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_protocol_schedule_and_explicit_defaults():
    template = protocol.template()
    assert not template["roots"] and template["random_seed"] is None
    assert all(not s["origins"] for s in template["splits"].values())
    config = runner.engineering_config()
    result = protocol.validate(config, ledger(), engineering=True)
    assert result["origin_splits"] == {42: "development"}
    items = protocol.cases(config, "development")
    assert protocol.ordered_cases(items, 6885) == protocol.ordered_cases(tuple(reversed(items)), 6885)
    assert protocol.checkpoint_steps(200704, 2048) == [0, 40960, 81920, 122880, 163840, 200704]
    assert protocol.checkpoint_steps(100352, 2048)[-1] == 100352
    # Additional IDs here are metadata only; no native environment is opened.
    varied = tuple(protocol.Case(42, b, e) for b in ("starter", "draw") for e in ("a", "b"))
    order = protocol.ordered_cases(varied, 6885)
    assert len(set(order)) == 4 and order == protocol.ordered_cases(varied[::-1], 6885)


@pytest.mark.parametrize("mutation", [
    lambda c: c.update(budget=65),
    lambda c: c["ppo"].update(batch_size=1),
    lambda c: c["ppo"].update(target_kl=0.1),
    lambda c: c["ppo"].update(learning_rate=float("nan")),
    lambda c: c["splits"]["development"].update(origins=[400000]),
    lambda c: c["splits"]["development"].update(origins=[770000]),
    lambda c: c["splits"]["development"].update(builds=["starter", "starter"]),
    lambda c: c["splits"]["train"].update(origins=[42]),
    lambda c: c["roots"][0].update(schedule_seed=0),
    lambda c: c.update(source={}),
    lambda c: c.update(runtime={}),
    lambda c: c["task"].update(tactical=217),
    lambda c: c.update(random_seed=-1),
])
def test_invalid_protocol_rejected_without_native_execution(mutation):
    config = runner.engineering_config()
    mutation(config)
    with pytest.raises((ValueError, RuntimeError)):
        protocol.validate(config, ledger(), engineering=True)


def test_main_requires_reviewed_seed_inventory():
    with pytest.raises(ValueError, match="common approved budget|inventory"):
        protocol.validate(protocol.template(), ledger())


def test_no_overwrite(tmp_path):
    path = tmp_path / "artifact.json"
    protocol.write_new(path, {"value": 1})
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        protocol.write_new(path, {"value": 2})
    assert path.read_bytes() == original


def test_reserved_streams_and_observational_guard(tmp_path):
    config = runner.engineering_config()
    db, log = tmp_path / "rng.sqlite", tmp_path / "rng.jsonl"
    protocol.reserve_static_streams(db, config)
    with sqlite3.connect(db) as connection:
        stored = dict(connection.execute("SELECT seed, split FROM rng"))
    assert all(stored[s] == "development" for s in protocol.static_streams(42))
    original = Rng.__init__
    expected = Rng(42)
    with protocol.rng_guard(db, "development", ledger(), log):
        actual = Rng(42)
    assert Rng.__init__ is original
    assert actual.counter == expected.counter == 0
    assert actual.next_int(0, 100) == expected.next_int(0, 100)
    with protocol.rng_guard(db, "validation", {}, log), pytest.raises(ValueError, match="collision"):
        Rng(42)  # checks reservation BEFORE forwarding to the native constructor
    assert Rng.__init__ is original


def test_reload_verification_preserves_all_learner_rngs():
    before_python, before_numpy, before_torch = random.getstate(), np.random.get_state(), torch.get_rng_state()
    with runner.preserve_learner_rng():
        random.random()
        np.random.random()
        torch.rand(5)
    assert random.getstate() == before_python
    assert np.array_equal(np.random.get_state()[1], before_numpy[1])
    assert torch.equal(torch.get_rng_state(), before_torch)


@pytest.fixture(scope="module")
def paired_smoke(tmp_path_factory):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output = tmp_path_factory.mktemp("compact_matched_seed42")
    config = runner.engineering_config()
    config.update(budget=32, checkpoints=[0, 32])
    root = dict(config["roots"][0], _registry_path=str(output / "rng.sqlite"))
    reports = {}
    for arm in ("M0", "M1"):
        if reports:
            root["_initial_parameters"] = reports["M0"]["checkpoints"][0]["parameters"]
        reports[arm] = runner.run_arm(config, ledger(), root, arm, output / arm, engineering=True)
    return output, config, root, reports


def test_native_paired_initialization_updates_gradients_and_exact_budget(paired_smoke):
    output, config, _, reports = paired_smoke
    assert reports["M0"]["checkpoints"][0]["parameters"] == reports["M1"]["checkpoints"][0]["parameters"]
    for arm in ("M0", "M1"):
        report = reports[arm]
        assert report["decisions"] == report["submitted_decisions"] == report["completed_decisions"] == 32
        assert report["optimizer_steps"] == report["rollout_updates"] == 1
        assert report["checkpoints"][0]["parameters"] != report["checkpoints"][1]["parameters"]
        parity = json.loads((output / arm / "initial_parity.json").read_text())
        assert parity["logit_max_abs"] == parity["value_max_abs"] == parity["optimizer_state_entries"] == 0
        update = events(output / arm / "updates.jsonl")[0]
        assert update["changed"]
        if arm == "M1":
            assert all(g > 0 for g in update["B_gradient_max"])
            assert all(w > 0 for w in update["B_weight_norm"])
        else:
            assert update["B_gradient_max"] == update["B_weight_norm"] == [0.0, 0.0]
        with runner.preserve_learner_rng():
            model = runner.MeasuredPPO.load(output / arm / "checkpoint_32.zip", device="cpu")
        runner.verify_model(model, config)
        assert model.num_timesteps == 32
        assert runner.parameter_hash(model) == report["checkpoints"][-1]["parameters"]
        assert model.optimizer_steps == 1 and model.policy.optimizer.state


def test_spawn_workers_masks_outcomes_and_validation_purity(paired_smoke):
    output, _, _, reports = paired_smoke
    pids = set()
    for arm in ("M0", "M1"):
        for rank in (0, 1):
            log = events(output / arm / "training" / f"worker_{rank}.jsonl")
            pid = next(r["pid"] for r in log if r["kind"] == "worker")
            assert pid != os.getpid() and pid not in pids
            pids.add(pid)
            assert sum(r["kind"] == "decision_complete" for r in log) == 16
            assert not any(r["kind"] == "fatal" for r in log)
            assert all(0 <= r["action"] < 115 for r in log if r["kind"] == "action")
            assert any(r["kind"] == "episode" for r in log)
        for step in (0, 32):
            report = json.loads((output / arm / f"validation_{step}" / "report.json").read_text())
            assert report["error"] is None and report["summary"]["completed"] == 1
            assert report["summary"]["attempts"] == 1
        assert reports[arm]["checkpoints"][-1]["optimizer_steps"] == 1


def test_native_failure_is_not_a_terminal_transition(tmp_path):
    config = runner.engineering_config()
    config["max_decisions"] = 0  # intentionally invalid constructor, no native reset
    env = runner.make_vector(config, "development", "M1", config["roots"][0], tmp_path / "failure", ledger(), repeat=True)
    try:
        with pytest.raises(runner.WorkerFailure):
            env.reset()
    finally:
        env.close()
    for rank in (0, 1):
        log = events(tmp_path / "failure" / f"worker_{rank}.jsonl")
        assert any(r["kind"] == "fatal" for r in log)
        assert not any(r["kind"] in ("episode", "decision_complete") for r in log)


def test_final_locked_before_worker_creation(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "make_vector", lambda *a, **k: pytest.fail("Final worker opened"))
    with pytest.raises(ValueError, match="Locked final"):
        runner.evaluate(None, runner.engineering_config(), {}, "final", "M1", tmp_path / "final", {})
    assert not (tmp_path / "final").exists()


def test_evaluation_failure_retains_denominator(tmp_path, monkeypatch):
    config = runner.engineering_config()
    config["splits"]["development"]["builds"] = ["starter", "draw"]
    def fail(*args, **kwargs):
        raise runner.WorkerFailure("injected transport failure")
    monkeypatch.setattr(runner, "make_vector", fail)
    with pytest.raises(runner.WorkerFailure):
        runner.evaluate(None, config, config["roots"][0], "development", "M1", tmp_path / "failed_eval", ledger())
    report = json.loads((tmp_path / "failed_eval" / "report.json").read_text())
    assert report["summary"]["attempts"] == 2
    assert report["summary"]["errors"] == report["summary"]["not_run"] == 1
    assert report["summary"]["win_rate"] is None
    assert report["summary"]["verified_win_lower_bound"] == 0


def test_v1_shape_and_protocol_tampering_rejected(paired_smoke):
    output, config, _, _ = paired_smoke
    with runner.preserve_learner_rng():
        model = runner.MeasuredPPO.load(output / "M1" / "checkpoint_32.zip", device="cpu")
    altered = copy.deepcopy(config)
    altered["budget"] += 32
    with pytest.raises(ValueError, match="Incompatible"):
        runner.verify_model(model, altered)
    model.compact_runner_version = "old"
    with pytest.raises(ValueError, match="Incompatible"):
        runner.verify_model(model, config)


def test_multi_case_worker_schedule_matches_between_arms(tmp_path, monkeypatch):
    """Synthetic transport only: verify rank partition without opening more cases."""
    seen = []
    class FakeNative:
        _ended = True

        def __init__(self, **kwargs):
            self.arm = kwargs["arm"]

        def reset(self, *, seed, options):
            seen.append((self.arm, seed, options["build_id"], options["encounter_id"]))
            return np.zeros(482, np.float32), {}

        def close(self):
            pass
    monkeypatch.setattr(runner, "CompactBuildCombatEnv", FakeNative)
    config = runner.engineering_config()
    config["splits"]["development"]["builds"] = ["starter", "draw"]
    config["splits"]["development"]["encounters"] = list(protocol.ENCOUNTERS)[:2]
    sequences = {}
    for arm in ("M0", "M1"):
        for rank in (0, 1):
            path = tmp_path / f"{arm}_{rank}"
            path.mkdir()
            worker = runner.ScheduledWorker(config, "development", arm, rank, 6885, str(path), {}, True, str(tmp_path / "db"))
            for _ in range(4):
                worker.reset()
            worker.close()
            sequences[arm, rank] = [row[1:] for row in seen[-4:]]
    assert sequences["M0", 0] == sequences["M1", 0]
    assert sequences["M0", 1] == sequences["M1", 1]
    assert set(sequences["M0", 0]) | set(sequences["M0", 1]) == {
        (c.origin, c.build, c.encounter) for c in protocol.cases(config, "development")}


def test_final_seal_requires_all_completed_roots(tmp_path, monkeypatch):
    # Pure file fixture: no origins allocated, no final policy/native call.
    monkeypatch.setattr(runner, "validate", lambda *a, **k: {})
    config = runner.engineering_config()
    protocol.write_new(tmp_path / "protocol.json", config)
    protocol.write_new(tmp_path / "seed_inventory.json", {})
    root_path = tmp_path / "engineering"
    root_path.mkdir()
    protocol.write_new(root_path / "pair.json", {"initial_parameter_hash": "fake"})
    run = root_path / "M0"
    run.mkdir()
    protocol.write_new(run / "complete.json", {"status": "failed", "decisions": 0})
    with pytest.raises(ValueError, match="Incomplete"):
        runner.seal_final(tmp_path)
    assert not (tmp_path / "final_seal.json").exists()


def test_final_gate_rejects_incomplete_model_set_without_opening(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "validate", lambda *a, **k: {})
    config, inventory = runner.engineering_config(), {}
    config_path, ledger_path = tmp_path / "protocol.json", tmp_path / "inventory.json"
    protocol.write_new(config_path, config)
    protocol.write_new(ledger_path, inventory)
    seal = dict(protocol_path=str(config_path), ledger_path=str(ledger_path),
                protocol_hash=protocol.digest(config), ledger_hash=protocol.digest(inventory), models=[])
    protocol.write_new(tmp_path / "seal.json", seal)
    with pytest.raises(ValueError, match="all roots/arms"):
        runner.evaluate_final(tmp_path / "seal.json", tmp_path / "assessment")
    assert not (tmp_path / "final_opened.json").exists()
    assert not (tmp_path / "assessment").exists()
