"""Matched pilot orchestration: no full training in tests."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import elite_pilot as pilot
from sts2_env.gym_env.hp_curriculum import rounded_budget, source_hashes
from sts2_env.gym_env.native_room_combat import scenarios_for


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def make_selection(tmp_path, wins=(865, 863, 850)):
    experiment = tmp_path / "hp"
    entries = []
    for seed, win_count in enumerate(wins, 1):
        run = experiment / f"curriculum_seed{seed}"
        run.mkdir(parents=True)
        checkpoint = run / "final_model.zip"
        checkpoint.write_bytes(f"checkpoint_{seed}".encode())
        rows = [dict(seed=s, starting_hp=hp, scenario=sc.scenario_id, hp_lost=0,
                     combat_healing=0, final_hp=hp, win=False)
                for s in range(300000, 300020) for hp in (80, 60, 40) for sc in scenarios_for("hallway")]
        for row in rows[:win_count]:
            row["win"] = True
        score = win_count / len(rows)
        evaluation = tmp_path / f"evaluation{seed}"
        put(evaluation / "final.json", dict(seeds=list(range(300000, 300020)), episodes=rows,
            workers=4, inference="scalar", macro_win_rate=score))
        put(evaluation / "selection.json", dict(candidate_protocol="final", assessment_used=False,
            source_unchanged=True, source_sha256=source_hashes(run), candidates=[dict(candidate="final",
            checkpoint_sha256=pilot.sha(checkpoint), macro_win_rate=score)]))
        entries.append(dict(arm="curriculum", seed=seed, checkpoint_sha256=pilot.sha(checkpoint), evaluation=str(evaluation)))
    index = tmp_path / "index.json"
    put(index, dict(experiment=str(experiment), runs=entries))
    return index


def test_validation_only_selection_and_tie_break(tmp_path):
    index = make_selection(tmp_path)
    chosen, candidates, _ = pilot.select_source(index)
    assert chosen["seed"] == 1 and chosen["macro_win_rate"] == 865/960
    assert len(candidates) == 3
    tie = tmp_path / "ties"
    chosen, _, _ = pilot.select_source(make_selection(tie, (860, 860, 850)))
    assert chosen["seed"] == 1


def test_reject_validation_drift_corruption_and_assessment(tmp_path):
    index = make_selection(tmp_path)
    selection = tmp_path / "evaluation1/selection.json"
    data = pilot.read(selection)
    data["assessment_used"] = True
    put(selection, data)
    with pytest.raises(ValueError, match="provenance"):
        pilot.select_source(index)
    data["assessment_used"] = False
    put(selection, data)
    (tmp_path / "hp/curriculum_seed1/final_model.zip").write_bytes(b"changed")
    with pytest.raises(ValueError, match="provenance"):
        pilot.select_source(index)


def test_exact_matched_cli_and_rollout_budget():
    a = pilot.command("source.zip", "control", "control")
    b = pilot.command("source.zip", "elite", "elite")
    def options(argv):
        result = {}
        for i, word in enumerate(argv):
            if word.startswith("--"):
                result[word] = argv[i+1]
        return result
    x, y = options(a), options(b)
    assert x.pop("--pool") == "hallway" and y.pop("--pool") == "elite"
    x.pop("--output-dir"); y.pop("--output-dir")
    assert x == y
    assert x["--total-timesteps"] == "26624"
    assert rounded_budget(25000, 512, 4) == pilot.BUDGET == 13*2048
    assert x["--mode"] == "train" and x["--hp"] == "80"
    assert set(pilot.DIAGNOSTIC_SEEDS).isdisjoint(range(300000, 300020))
    assert set(pilot.DIAGNOSTIC_SEEDS).isdisjoint(range(400000, 400100))
    assert set(pilot.DIAGNOSTIC_SEEDS).isdisjoint(range(710000, 710010))
    assert set(pilot.SMOKE_SEEDS).isdisjoint(pilot.DIAGNOSTIC_SEEDS)


def test_existing_arm_refused_without_launch(tmp_path, monkeypatch):
    (tmp_path / "arms/control").mkdir(parents=True)
    def forbidden(*args, **kwargs):
        pytest.fail("Must not launch a child")
    monkeypatch.setattr(pilot.subprocess, "run", forbidden)
    with pytest.raises(FileExistsError):
        pilot.train_arm(tmp_path, {"chosen": {"checkpoint": "unused"}}, "control")


def test_paired_reporting_and_mismatch_rejection():
    reports = {}
    for pool in ("hallway", "elite"):
        for arm in ("source", "control", "elite"):
            rows = [dict(seed=730000, starting_hp=80, scenario=pool, run_seed=19,
                         win=arm == "elite", hp_lost=10 if arm == "elite" else 20,
                         final_hp=70, final_run_hp=76, combat_healing=0,
                         turns=3, decisions=8, timeout=False, reason="combat_victory", encounter_type=pool)]
            from sts2_env.gym_env.combat_generalization import summarize
            reports[arm, pool] = dict(episodes=rows, by_type_hp=summarize(rows, ("encounter_type", "starting_hp")))
    result, markdown = pilot.compare(reports)
    assert result["deltas"]["elite"]["elite_minus_control_pp"] == 100
    assert "statistical significance" in markdown and "Paired encounter" in markdown
    assert result["paired_encounters"][0]["difference_hp_lost"] == -10
    reports["elite", "elite"]["episodes"][0]["run_seed"] = 20
    with pytest.raises(ValueError, match="Internal run seeds"):
        pilot.compare(reports)
