"""HP initial-condition and continuation contracts; no optimizer steps here."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from sts2_env.gym_env.hp_curriculum import (
    ASSESSMENT_SEEDS, VALIDATION_SEEDS, HP_LEVELS, HPHallwayEnv, evaluate_hp_panel,
    load_continuation, policy_digest, prepare_output, rounded_budget, sampled_hp,
    worker_seed, ContinuationWorker, verify_pair,
)
from sts2_env.gym_env.run_native_combat import HALLWAY_SCENARIOS, RunNativeCombatEnv

SOURCE = Path("output/combat_hallway_100k_seed0_29259_11153/final_model.zip")


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_balanced_deterministic_blocks(seed):
    samples = [sampled_hp("curriculum", seed, index) for index in range(30)]
    assert samples == [sampled_hp("curriculum", seed, index) for index in range(30)]
    assert all(set(samples[i:i+3]) == set(HP_LEVELS) for i in range(0, 30, 3))
    assert [sampled_hp("control", seed, i) for i in range(30)] == [80] * 30
    assert samples != [sampled_hp("curriculum", seed + 10, i) for i in range(30)]


def test_hp_rng_does_not_change_encounter_rng_or_interface():
    control, curriculum = HPHallwayEnv(), HPHallwayEnv(arm="curriculum")
    for index in range(6):
        kwargs = {"seed": 1} if index == 0 else {}
        a, ai = control.reset(**kwargs)
        b, bi = curriculum.reset(**kwargs)
        assert (ai["episode_seed"], ai["run_seed"], ai["scenario_id"]) == (
            bi["episode_seed"], bi["run_seed"], bi["scenario_id"])
        np.testing.assert_array_equal(a[1:], b[1:])
        np.testing.assert_array_equal(control.action_masks(), curriculum.action_masks())
        assert b[0] == bi["starting_hp"] / 80
    control.close()
    curriculum.close()


def test_fixed80_is_original_task_and_reseed_restarts_blocks():
    base, hp = RunNativeCombatEnv(), HPHallwayEnv()
    a, ai = base.reset(seed=3)
    b, bi = hp.reset(seed=3)
    np.testing.assert_array_equal(a, b)
    for _ in range(4):
        action = int(np.flatnonzero(base.action_masks())[-1])
        a, b = base.step(action), hp.step(action)
        np.testing.assert_array_equal(a[0], b[0])
        assert a[1:4] == b[1:4]
        if a[2]: break
    x = HPHallwayEnv(arm="curriculum")
    first = x.reset(seed=2)[1]["starting_hp"]
    x.reset()
    assert x.reset(seed=2)[1]["starting_hp"] == first
    for env in (base, hp, x): env.close()


def test_native_double_healing_and_initial_hp_semantics():
    env = HPHallwayEnv()
    _, initial = env.reset(seed=200000, options={"starting_hp": 40,
        "scenario_id": HALLWAY_SCENARIOS[0].scenario_id})
    assert initial["starting_hp"] == initial["combat_hp"] == initial["run_hp"] == 40
    assert initial["run_max_hp"] == 80
    combat = env.combat
    assert len(combat.enemies) == 1
    combat.enemies[0].current_hp = 1  # Outcome fixture only; never training setup.
    index = next(i for i, card in enumerate(combat.hand) if card.is_attack and combat.can_play_card(card))
    action = 11 + index * 5
    assert env.action_masks()[action]
    _, reward, terminated, truncated, info = env.step(action)
    assert reward == 1 and terminated and not truncated and info["is_success"]
    assert info["hp_lost"] == 0
    assert info["combat_healing"] == info["run_healing"] == 6
    assert info["combat_hp"] == 46 and info["run_hp"] == 52
    env.close()


def test_reserved_seeds_cannot_enter_training():
    # Test rejection with a synthetic reserved seed; never open the real panel.
    env = HPHallwayEnv(forbidden_seeds=(987654321,))
    with pytest.raises(RuntimeError, match="reserved"):
        env.reset(seed=987654321)
    env.close()


def test_artifact_protection_and_evaluation_no_overwrite(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    original = source / "final_model.zip"
    original.write_bytes(b"preserve")
    for path in (source, source / "child", tmp_path):
        with pytest.raises(ValueError): prepare_output(path, source)
    output = prepare_output(tmp_path / "new", source)
    with pytest.raises(FileExistsError): prepare_output(output, source)
    marker = output / "repeat.monitor.csv"
    marker.write_text("preserve monitor")
    with pytest.raises(FileExistsError):
        evaluate_hp_panel(None, VALIDATION_SEEDS[:1], directory=output, tag="repeat")
    assert marker.read_text() == "preserve monitor" and original.read_bytes() == b"preserve"


def test_equal_budgets_and_disjoint_panels():
    assert rounded_budget(100000, 512, 4) == 100352
    budgets = {arm: rounded_budget(100000, 512, 4) for arm in ("control", "curriculum")}
    assert budgets["control"] == budgets["curriculum"]
    assert 100352 + budgets["control"] == 200704
    assert not set(VALIDATION_SEEDS) & set(ASSESSMENT_SEEDS)
    assert not set(VALIDATION_SEEDS + ASSESSMENT_SEEDS) & set(range(10000, 10100))


def test_worker_streams_are_matched_without_seed_plus_worker_overlap():
    roots = [worker_seed(seed, i) for seed in (1, 2, 3) for i in range(4)]
    assert len(set(roots)) == 12
    for arm in ("control", "curriculum"):
        env = ContinuationWorker(HPHallwayEnv(arm=arm), worker_seed(1, 0))
        _, info = env.reset(seed=1)
        assert info["episode_seed"] == worker_seed(1, 0)
        env.close()


def test_pair_checker_rejects_mismatched_budgets_or_initial_weights(tmp_path):
    # Use real checkpoint manifests when available; no training is performed.
    manifest = Path("output/diagnostics/hp_curriculum_smoke_20261030_control/config.json")
    if not manifest.exists(): pytest.skip("Local smoke manifest unavailable")
    config = json.loads(manifest.read_text())
    config.setdefault("worker_seeds", [worker_seed(config["seed"], i) for i in range(config["n_envs"])])
    control, curriculum = tmp_path / "control", tmp_path / "curriculum"
    control.mkdir(); curriculum.mkdir()
    (control / "config.json").write_text(json.dumps(dict(config, arm="control")))
    changed = dict(config, arm="curriculum", training_hp=list(HP_LEVELS))
    path = curriculum / "config.json"
    path.write_text(json.dumps(changed))
    assert verify_pair(control, curriculum)["matched"]
    for key in ("seed", "expected_additional_timesteps", "initial_policy_sha256"):
        path.write_text(json.dumps(dict(changed, **{key: "wrong"})))
        with pytest.raises(ValueError, match="Unmatched"):
            verify_pair(control, curriculum)


def test_single_worker_reset_isolated_from_parent_card_counters(tmp_path):
    import sts2_env.cards.base as cards
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from scripts.train_combat_hp import make_hp_env
    previous = cards._next_instance_id
    cards._next_instance_id = 5000
    vec = None
    try:
        vec = SubprocVecEnv([make_hp_env("curriculum", tmp_path / "monitor", 2000, 200, worker_seed(1, 0))])
        vec.seed(1)
        assert vec.reset().shape == (1, 217)
        assert vec.env_method("action_masks")[0].shape == (115,)
        assert cards._next_instance_id == 5000
    finally:
        if vec is not None: vec.close()
        cards._next_instance_id = previous


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_continuation_weights_optimizer_and_timestep_preserved(seed):
    if not SOURCE.exists(): pytest.skip("Local source checkpoint unavailable")
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    torch.set_num_threads(1)
    before = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    reference = MaskablePPO.load(SOURCE, device="cpu")
    models = []
    for arm in ("control", "curriculum"):
        env = DummyVecEnv([lambda: HPHallwayEnv(arm=arm)])
        model = load_continuation(SOURCE, env, seed)
        assert policy_digest(model) == policy_digest(reference)
        assert model.num_timesteps == reference.num_timesteps == 100352
        assert model._n_updates == reference._n_updates
        actual, expected = model.policy.optimizer.state_dict(), reference.policy.optimizer.state_dict()
        assert actual["param_groups"] == expected["param_groups"]
        for parameter, state in expected["state"].items():
            for key, value in state.items():
                if torch.is_tensor(value): assert torch.equal(actual["state"][parameter][key], value)
                else: assert actual["state"][parameter][key] == value
        models.append(policy_digest(model))
        env.close()
    assert models[0] == models[1]
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == before
