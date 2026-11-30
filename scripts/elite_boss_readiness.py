"""Read-only diagnostics using the existing native Elite/Boss fixture API."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from scripts.hp_overnight_artifacts import ArtifactError, read_json, sha256
from scripts.hp_multiseed_report import write_report
from sts2_env.core.rng import INT_MAX_EXCLUSIVE
from sts2_env.gym_env.combat_generalization import CombatDiagnosticEnv, SCENARIOS, evaluate_episode, summarize
from sts2_env.gym_env.hp_curriculum import load_continuation, prepare_output, source_hashes

DIAGNOSTIC_SEEDS=tuple(range(600000,600010))
DIAGNOSTIC_HP=(80,60,40)


def verify_diagnostic_report(report,checkpoint):
    scenarios=tuple(s for s in SCENARIOS if s.group in ("elite","boss"))
    expected={(seed,hp,s.scenario_id) for seed in DIAGNOSTIC_SEEDS for hp in DIAGNOSTIC_HP for s in scenarios}
    actual={(r["seed"],r["starting_hp"],r["scenario"]) for r in report.get("episodes",[])}
    if (report.get("seeds")!=list(DIAGNOSTIC_SEEDS) or report.get("hp_levels")!=list(DIAGNOSTIC_HP)
            or len(report.get("episodes",[]))!=180 or actual!=expected
            or report.get("checkpoint_sha256")!=sha256(checkpoint)
            or report.get("action_mask_failures")!=0 or not report.get("source_unchanged")
            or report.get("assessment_used") is not False):
        raise ArtifactError("Incomplete/incompatible readiness diagnostic; do not resume or improvise")
    if (report.get("by_type_hp")!=summarize(report["episodes"],("encounter_type","starting_hp"))
            or report.get("by_encounter_hp")!=summarize(report["episodes"],("encounter_type","scenario","starting_hp"))
            or not isinstance(report.get("coverage"),dict)):
        raise ArtifactError("Readiness metric/coverage verification failed")


def evaluate(checkpoint,output,training_root,seeds=DIAGNOSTIC_SEEDS,hp_levels=DIAGNOSTIC_HP):
    checkpoint=Path(checkpoint).resolve()
    before=source_hashes(checkpoint.parent)
    output=prepare_output(output,checkpoint.parent)
    seen=set(range(300000,300020))|set(range(400000,400100))
    for path in Path(training_root).rglob("*.monitor.csv"):
        with path.open(encoding="utf-8") as stream:
            for row in csv.DictReader(line for line in stream if not line.startswith("#")):
                for field in ("episode_seed","run_seed"):
                    if row.get(field): seen.add(int(row[field]))
    internal={int(np.random.default_rng(seed).integers(0,INT_MAX_EXCLUSIVE)) for seed in seeds}
    if (set(seeds)|internal)&seen:
        raise ArtifactError("Diagnostic seed collision; do not substitute seeds silently")
    torch.set_num_threads(1)
    model=load_continuation(checkpoint,None,1)
    scenarios=tuple(s for s in SCENARIOS if s.group in ("elite","boss"))
    rows=[]
    try:
        with (output/"episodes.jsonl").open("x",encoding="utf-8") as stream:
            for hp in hp_levels:
                env=CombatDiagnosticEnv(starting_hp=hp)
                try:
                    for scenario in scenarios:
                        for seed in seeds:
                            row=evaluate_episode(env,model,scenario,seed,hp,"MaskablePPO")
                            rows.append(row);stream.write(json.dumps(row)+"\n");stream.flush()
                finally: env.close()
    except Exception as exc:
        with (output/"failure.json").open("x",encoding="utf-8") as stream:
            json.dump(dict(checkpoint=str(checkpoint),error=str(exc),error_type=type(exc).__name__,
                action_mask_failure="mask" in str(exc).lower() or "illegal combat action" in str(exc).lower()),stream,indent=2)
        raise
    finally:
        if source_hashes(checkpoint.parent)!=before: raise ArtifactError("Diagnostic source artifacts changed")
    report=dict(checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),seeds=list(seeds),hp_levels=list(hp_levels),
        episodes=rows,by_type_hp=summarize(rows,("encounter_type","starting_hp")),
        by_encounter_hp=summarize(rows,("encounter_type","scenario","starting_hp")),
        action_mask_failures=0,source_unchanged=True,assessment_used=False,
        coverage=dict(selection_decisions=sum(r["selection_steps"] for r in rows),
            max_enemies=max(r["max_enemies"] for r in rows),max_hand=max(r["max_hand"] for r in rows),
            hidden_alive_enemy_states=sum(r["hidden_alive_enemy_states"] for r in rows),
            unencoded_player_powers=sorted({p for r in rows for p in r["unencoded_player_powers"]}),
            unencoded_enemy_powers=sorted({p for r in rows for p in r["unencoded_enemy_powers"]}),
            unencoded_intents=sorted({p for r in rows for p in r["unencoded_intents"]})))
    with (output/"report.json").open("x",encoding="utf-8") as stream:json.dump(report,stream,indent=2)
    print(json.dumps(dict(checkpoint=str(checkpoint),episodes=len(rows),action_mask_failures=0,metrics=report["by_type_hp"])),flush=True)


def generate(index_path,output,report_path):
    index=read_json(index_path); summaries=[];details=[]
    for entry in index["models"]:
        report=read_json(Path(entry["evaluation"])/"report.json")
        verify_diagnostic_report(report,entry["checkpoint"])
        for row in report["by_type_hp"]: summaries.append(dict(model=entry["name"],**row))
        details.append(dict(model=entry["name"],coverage=report["coverage"],action_mask_failures=report["action_mask_failures"],
                            per_encounter=report["by_encounter_hp"]))
    lines=["# Elite/Boss readiness diagnostics", "",
        "Frozen models, deterministic masked actions, existing CombatDiagnosticEnv fixtures. No Elite/Boss training was run.",
        "Diagnostic seeds 600000–600009 are separate from HP validation and reserved assessment. Starting HP 80/60/40; max HP 80; six Act 1 elite/boss encounters.",
        "These are synthetic starter-deck/Burning Blood/no-potion initial states at native elite/boss room contexts (synthetic floors 8/16), not run-acquired builds or end-to-end Act 1 trials.","",
        "| Model | Encounter type | HP | n | Win % | Gross HP lost | Final HP | Turns | Decisions | Timeout % |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summaries:
        lines.append(f"| {r['model']} | {r['encounter_type']} | {r['starting_hp']} | {r['n']} | {100*r['win_rate']:.2f} | {r['mean_hp_lost']:.2f} | {r['mean_final_hp']:.2f} | {r['mean_turns']:.2f} | {r['mean_decisions']:.2f} | {100*r['timeout_rate']:.2f} |")
    lines += ["", "## Encounter-specific weaknesses", "", "| Model | Encounter at 80 HP | Wins/n | Mean gross HP lost |", "|---|---|---:|---:|"]
    for detail in details:
        for r in detail["per_encounter"]:
            if r["starting_hp"]==80 and r["win_rate"]<1:
                lines.append(f"| {detail['model']} | {r['scenario']} | {r['wins']}/{r['n']} | {r['mean_hp_lost']:.2f} |")
    failures=sum(d["action_mask_failures"] for d in details)
    lines += ["", "## Readiness and limits", "",f"Recorded action-mask failures: {failures}. Any illegal action or engine exception aborts its diagnostic subprocess and the pipeline; failures are never silently converted into wins.",
        "The existing diagnostic fixture correctly enters native Elite/Boss room types and uses native combat execution/bookkeeping. Production RunNativeCombatEnv remains hallway-only; future Elite/Boss curriculum requires an explicit validated room-type training adapter, not silently substituting setups into hallway rooms.",
        "Current 217/115 inputs omit relic/potion identity, selection status, many public powers/intent categories and absolute enemy HP. Coverage details and per-encounter results are preserved in JSON. Successful execution is not proof of sufficient strategic information.",
        "No acquired deck, upgraded cards, potion inventory, persistent relic counters, real preceding route or selection-completion generalization is established here. Use validated native run snapshots/prefix replay before claiming such coverage.",
        "Starter-build boss failures do not prove those fights are impossible or that a run-acquired build cannot win. No reward, gameplay, mask, observation or PPO change is recommended solely from these aggregate diagnostics.",
        "Assessment seeds 400000–400099 were not evaluated. No long Elite/Boss training was started.","",f"Full metrics and coverage: `{output}`. Input index: `{index_path}`.",""]
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    write_report(report_path,"\n".join(lines))
    with (output/"report.json").open("x",encoding="utf-8") as stream:
        json.dump(dict(summaries=summaries,details=details,inputs=index["models"],assessment_used=False,
                       report_path=str(report_path),report_sha256=sha256(report_path)),stream,indent=2)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint",type=Path)
    group.add_argument("--index",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--report",type=Path)
    parser.add_argument("--training-root",type=Path,default=Path("output"))
    parser.add_argument("--diagnostic-seeds",type=int,default=10)
    parser.add_argument("--hp",type=int,nargs="+",default=list(DIAGNOSTIC_HP),choices=DIAGNOSTIC_HP)
    args=parser.parse_args()
    if not 1<=args.diagnostic_seeds<=10:parser.error("Diagnostic seed count must be 1..10")
    if args.checkpoint:evaluate(args.checkpoint,args.output,args.training_root,DIAGNOSTIC_SEEDS[:args.diagnostic_seeds],tuple(args.hp))
    else:
        if args.report is None:parser.error("--report is required for summary generation")
        generate(args.index,args.output,args.report)
