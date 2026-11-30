"""Descriptive paired frozen HP validation comparison; no model updates."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from sts2_env.gym_env.hp_curriculum import source_hashes, verify_pair
from sts2_env.gym_env.run_native_combat import HALLWAY_SCENARIOS

CANDIDATES = ("25000", "50000", "75000", "100000", "final")
CASE_KEYS = ("seed", "starting_hp", "scenario")


def indexed_rows(report):
    rows = report["episodes"]
    lookup = {tuple(row[key] for key in CASE_KEYS): row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicated evaluation cases")
    return lookup


def paired_statistics(control, curriculum, group_keys=("starting_hp",)):
    a, b = indexed_rows(control), indexed_rows(curriculum)
    if a.keys() != b.keys():
        raise ValueError("Unmatched evaluation cases")
    groups = defaultdict(list)
    for key, row in a.items():
        if row["run_seed"] != b[key]["run_seed"]:
            raise ValueError("Internal run seeds differ")
        groups[tuple(row[k] for k in group_keys)].append((row, b[key]))
    result = []
    for group, pairs in sorted(groups.items()):
        record = dict(zip(group_keys, group))
        record.update(n=len(pairs), control_wins=sum(a["win"] for a,b in pairs),
            curriculum_wins=sum(b["win"] for a,b in pairs),
            control_only_wins=sum(a["win"] and not b["win"] for a,b in pairs),
            curriculum_only_wins=sum(b["win"] and not a["win"] for a,b in pairs),
            both_win=sum(a["win"] and b["win"] for a,b in pairs),
            neither_win=sum(not a["win"] and not b["win"] for a,b in pairs))
        record["win_rate_difference_pp"] = 100 * (record["curriculum_wins"]-record["control_wins"]) / len(pairs)
        for metric in ("hp_lost", "final_hp", "turns", "decisions", "timeout"):
            record[f"control_mean_{metric}"] = float(np.mean([a[metric] for a,b in pairs]))
            record[f"curriculum_mean_{metric}"] = float(np.mean([b[metric] for a,b in pairs]))
            record[f"difference_{metric}"] = float(np.mean([b[metric]-a[metric] for a,b in pairs]))
        result.append(record)
    return result


def verify_evaluation(report):
    expected = {(seed, hp, s.scenario_id) for seed in range(300000,300020)
                for hp in (80,60,40) for s in HALLWAY_SCENARIOS}
    if report["seeds"] != list(range(300000,300020)) or set(indexed_rows(report)) != expected:
        raise ValueError("Comparison requires the complete fixed 960-case validation panel")
    if report["workers"] != 4 or report["inference"] != "scalar":
        raise ValueError("Comparison requires four workers and deterministic singleton inference")
    for row in report["episodes"]:
        if row["starting_hp"] - row["hp_lost"] + row["combat_healing"] != row["final_hp"]:
            raise ValueError("HP accounting mismatch")
    expected_macro = float(np.mean([r["win"] for r in report["episodes"]]))
    if not np.isclose(report["macro_win_rate"], expected_macro):
        raise ValueError("Macro win rate inconsistent with balanced panel")


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--evaluations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    pair = verify_pair(args.experiment/"control_seed1", args.experiment/"curriculum_seed1", "common-grid")
    reports, selections, configs, artifacts, historical, checkpoint_metrics = {}, {}, {}, {}, [], []
    for arm in ("control", "curriculum"):
        run = args.experiment / f"{arm}_seed1"
        config = json.loads((run/"config.json").read_text())
        configs[arm] = config
        selection = json.loads((args.evaluations/arm/"selection.json").read_text())
        if not selection["source_unchanged"] or selection["assessment_used"]:
            raise ValueError("Artifact/holdout protection failure")
        if source_hashes(run) != selection["source_sha256"]:
            raise ValueError("Training artifacts changed after evaluation")
        selections[arm] = selection
        reports[arm] = {}
        for label in CANDIDATES:
            report = json.loads((args.evaluations/arm/f"{label}.json").read_text())
            verify_evaluation(report)
            reports[arm][label] = report
            for stats in report["by_type_hp"]:
                checkpoint_metrics.append(dict(arm=arm,candidate=label,
                    **{key:stats[key] for key in ("starting_hp","n","wins","win_rate","mean_hp_lost",
                        "mean_final_hp","mean_turns","mean_decisions","timeouts","timeout_rate")},
                    macro_win_rate=report["macro_win_rate"]))
            tag = "100352_final" if label == "final" else label
            previous = run / "validation" / f"validation_{tag}.json"
            if previous.exists():
                prior = indexed_rows(json.loads(previous.read_text()))
                current = indexed_rows(report)
                if prior.keys() != current.keys() or any(
                    {k:v for k,v in prior[key].items() if k != "action_sha256"} !=
                    {k:v for k,v in current[key].items() if k != "action_sha256"} for key in current):
                    raise ValueError(f"Historical episode metrics changed: {arm}/{label}")
                action_hashes_available = all("action_sha256" in row for row in prior.values())
                if action_hashes_available and any(prior[key]["action_sha256"] != current[key]["action_sha256"] for key in current):
                    raise ValueError(f"Historical action sequence changed: {arm}/{label}")
                historical.append(dict(arm=arm,candidate=label,episodes=len(current),
                    metrics_identical=True,action_hashes_available=action_hashes_available,
                    action_hashes_identical=True if action_hashes_available else None))
        source = Path(config["source_checkpoint"])
        if hashlib.sha256(source.read_bytes()).hexdigest() != config["source_checkpoint_sha256"]:
            raise ValueError("Original checkpoint hash mismatch")
        preservation = json.loads((run/"source_preservation.json").read_text())
        if not preservation["unchanged"] or source_hashes(source.parent) != preservation["source_sha256"]:
            raise ValueError("Original source artifact hash mismatch")
        artifacts[arm] = dict(run_sha256=source_hashes(run), original_source_unchanged=True)
    progress = []
    for label in CANDIDATES:
        a, b = reports["control"][label], reports["curriculum"][label]
        row = dict(candidate=label, control_macro=a["macro_win_rate"], curriculum_macro=b["macro_win_rate"],
                   difference_pp=100*(b["macro_win_rate"]-a["macro_win_rate"]))
        for arm in reports:
            for hp in (80,60,40):
                row[f"{arm}_hp{hp}_win_rate"] = next(r["win_rate"] for r in reports[arm][label]["by_type_hp"] if r["starting_hp"] == hp)
        progress.append(row)
    final = paired_statistics(reports["control"]["final"], reports["curriculum"]["final"])
    per_encounter = paired_statistics(reports["control"]["final"], reports["curriculum"]["final"], ("scenario", "starting_hp"))
    per_seed = paired_statistics(reports["control"]["final"], reports["curriculum"]["final"], ("seed", "starting_hp"))
    chosen = {arm: selections[arm]["chosen"]["candidate"] for arm in selections}
    selected = paired_statistics(reports["control"][chosen["control"]], reports["curriculum"][chosen["curriculum"]])
    summary = dict(pair_verification=pair, configs=configs, artifacts=artifacts,
        historical_reproduction=historical,
        final_by_hp=final, final_macro=dict(control=reports["control"]["final"]["macro_win_rate"],
            curriculum=reports["curriculum"]["final"]["macro_win_rate"],
            difference_pp=100*(reports["curriculum"]["final"]["macro_win_rate"]-reports["control"]["final"]["macro_win_rate"])),
        selected_candidates=chosen, selected_by_hp=selected, progress=progress,
        final_per_encounter_hp=per_encounter, final_per_seed_hp=per_seed,
        independent_training_seed_pairs=1, assessment_used=False)
    with (args.output/"comparison.json").open("x", encoding="utf-8") as stream: json.dump(summary, stream, indent=2)
    for name, rows in (("final_by_hp",final),("final_per_encounter_hp",per_encounter),
                       ("final_per_seed_hp",per_seed),("selected_by_hp",selected),("progress",progress),
                       ("checkpoint_metrics",checkpoint_metrics)):
        write_csv(args.output/f"{name}.csv", rows)
    print(json.dumps(dict(final_macro=summary["final_macro"],final_by_hp=final,
                         selected_candidates=chosen, progress=progress), indent=2))


if __name__ == "__main__": main()
