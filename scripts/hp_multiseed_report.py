"""Final-only matched three-seed summary from frozen validation outputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.compare_hp_runs import paired_statistics, verify_evaluation
from scripts.hp_overnight_artifacts import ArtifactError, read_json, sha256
from sts2_env.gym_env.hp_curriculum import source_hashes, verify_pair


def write_report(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ArtifactError(f"Refusing to overwrite a different report: {path}")
        return
    with path.open("x", encoding="utf-8", newline="\n") as stream: stream.write(text)


def stats(values):
    values = np.asarray(values, dtype=float)
    if len(values) != 3: raise ArtifactError("Across-seed summaries require exactly three training seeds")
    return dict(mean=float(values.mean()),sample_sd=float(values.std(ddof=1)))


def generate(index_path, output, report_path):
    index = read_json(index_path)
    entries = index["runs"]
    if {(e["arm"],e["seed"]) for e in entries} != {(a,s) for a in ("control","curriculum") for s in (1,2,3)} or len(entries)!=6:
        raise ArtifactError("Exactly six verified final evaluations are required")
    root=Path(index["experiment"])
    reports, per_seed, paired, encounter = {}, [], [], []
    for seed in (1,2,3): verify_pair(root/f"control_seed{seed}",root/f"curriculum_seed{seed}","final")
    for entry in entries:
        arm,seed=entry["arm"],entry["seed"]
        run=root/f"{arm}_seed{seed}"
        selection=read_json(Path(entry["evaluation"])/"selection.json")
        if selection["candidate_protocol"]!="final" or selection["assessment_used"] or not selection["source_unchanged"]:
            raise ArtifactError("Expected protected validation-only final evaluation")
        if source_hashes(run)!=selection["source_sha256"] or sha256(run/"final_model.zip")!=entry["checkpoint_sha256"]:
            raise ArtifactError(f"Source run changed: {run}")
        if selection["candidates"][0]["checkpoint_sha256"]!=entry["checkpoint_sha256"]:
            raise ArtifactError("Evaluation refers to different checkpoint weights")
        report=read_json(Path(entry["evaluation"])/"final.json")
        verify_evaluation(report)
        reports[arm,seed]=report
        for row in report["by_type_hp"]:
            per_seed.append(dict(arm=arm,seed=seed,**{k:row[k] for k in ("starting_hp","n","wins","win_rate","mean_hp_lost","mean_final_hp","mean_turns","mean_decisions","timeout_rate")},macro_win_rate=report["macro_win_rate"]))
    for seed in (1,2,3):
        a,b=reports["control",seed],reports["curriculum",seed]
        paired.extend(dict(seed=seed,**row) for row in paired_statistics(a,b))
        encounter.extend(dict(seed=seed,**row) for row in paired_statistics(a,b,("scenario","starting_hp")))
    across=[]
    for arm in ("control","curriculum"):
        for hp in (80,60,40):
            items=[r for r in per_seed if r["arm"]==arm and r["starting_hp"]==hp]
            across.append(dict(arm=arm,starting_hp=hp,**{metric:stats([r[metric] for r in items]) for metric in ("win_rate","mean_hp_lost","mean_final_hp","mean_turns","mean_decisions","timeout_rate")}))
    delta=[]
    for hp in (80,60,40):
        items=[r for r in paired if r["starting_hp"]==hp]
        delta.append(dict(starting_hp=hp,win_rate_difference_pp=stats([r["win_rate_difference_pp"] for r in items]),
                          gross_hp_loss_difference=stats([r["difference_hp_lost"] for r in items])))
    macros={arm:stats([reports[arm,s]["macro_win_rate"] for s in (1,2,3)]) for arm in ("control","curriculum")}
    macro_delta=stats([100*(reports["curriculum",s]["macro_win_rate"]-reports["control",s]["macro_win_rate"]) for s in (1,2,3)])
    regressions=[]
    for key in sorted({(r["scenario"],r["starting_hp"]) for r in encounter}):
        items=[r for r in encounter if (r["scenario"],r["starting_hp"])==key]
        mean=float(np.mean([r["win_rate_difference_pp"] for r in items]))
        if mean < 0:
            regressions.append(dict(scenario=key[0],starting_hp=key[1],mean_win_delta_pp=mean,
                per_training_seed_delta_pp=[r["win_rate_difference_pp"] for r in items],
                mean_hp_loss_delta=float(np.mean([r["difference_hp_lost"] for r in items]))))
    lines=["# HP curriculum: matched three-seed final comparison", "",
        "Frozen final models only; original best-model schedules are not compared.",
        "All six models began at the original 100352-step checkpoint and received 100352 additional decisions (final lifetime 200704).",
        "Control: 80 starting HP. Curriculum: deterministic balanced 80/60/40 episode blocks. PPO, 217/115 interface, sparse rewards and gameplay are unchanged.",
        "Validation: seeds 300000–300019, all 16 hallway encounters, HP 80/60/40, deterministic scalar masked inference, four evaluation workers; 960 cases/model.",
        "Assessment seeds 400000–400099 were not evaluated.","", "## Per training seed", "",
        "| Seed | Arm | Win % at HP80 | HP60 | HP40 | Macro % |", "|---|---|---:|---:|---:|---:|"]
    for seed in (1,2,3):
        for arm in ("control","curriculum"):
            rows={r["starting_hp"]:r for r in per_seed if r["arm"]==arm and r["seed"]==seed}
            lines.append(f"| {seed} | {arm} | {100*rows[80]['win_rate']:.2f} | {100*rows[60]['win_rate']:.2f} | {100*rows[40]['win_rate']:.2f} | {100*reports[arm,seed]['macro_win_rate']:.2f} |")
    lines += ["", "## Across-training-seed mean ± sample SD", "",
        "SD is across three trained policies, not across individual episodes. All means include deaths/timeouts.","",
        "| Arm | HP | Win % | Gross HP lost | Final combat HP | Turns | Decisions | Timeout % |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in across:
        values=[]
        for metric,scale in (("win_rate",100),("mean_hp_lost",1),("mean_final_hp",1),("mean_turns",1),("mean_decisions",1),("timeout_rate",100)):
            m=row[metric]; values.append(f"{m['mean']*scale:.2f} ± {m['sample_sd']*scale:.2f}")
        lines.append(f"| {row['arm']} | {row['starting_hp']} | "+" | ".join(values)+" |")
    for arm,m in macros.items(): lines.append(f"\nMacro {arm}: **{100*m['mean']:.2f}% ± {100*m['sample_sd']:.2f} pp**.")
    lines += ["", "## Paired Curriculum − Control", "", "| HP | Mean win delta ± SD, pp | Mean gross HP-loss delta ± SD |", "|---|---:|---:|"]
    for row in delta:
        w,h=row["win_rate_difference_pp"],row["gross_hp_loss_difference"]
        lines.append(f"| {row['starting_hp']} | {w['mean']:+.2f} ± {w['sample_sd']:.2f} | {h['mean']:+.2f} ± {h['sample_sd']:.2f} |")
    lines += [f"\nPaired macro delta: **{macro_delta['mean']:+.2f} ± {macro_delta['sample_sd']:.2f} pp**.", "",
        "## Encounter-level regressions", "", "Negative win deltas below are averages across the three matched training-seed pairs; n=20 evaluation cases per encounter/HP/policy/seed.","",
        "| Encounter | HP | Mean win delta, pp | Seed 1/2/3 deltas, pp | HP-loss delta |", "|---|---:|---:|---|---:|"]
    for r in regressions:
        ds=" / ".join(f"{v:+.1f}" for v in r["per_training_seed_delta_pp"])
        lines.append(f"| {r['scenario']} | {r['starting_hp']} | {r['mean_win_delta_pp']:+.2f} | {ds} | {r['mean_hp_loss_delta']:+.2f} |")
    if not regressions: lines.append("| No aggregate win-rate regression cells | — | — | — | — |")
    low=next(r for r in delta if r["starting_hp"]==40)["win_rate_difference_pp"]["mean"]
    high=next(r for r in delta if r["starting_hp"]==80)["win_rate_difference_pp"]["mean"]
    lines += ["", "## Interpretation and limitations", "",
        f"Observed paired mean changes: HP40 {low:+.2f} pp, HP80 {high:+.2f} pp. Inspect the seed-level and encounter-level results before declaring uniform improvement.",
        "Three training-seed pairs do not guarantee broad statistical significance or noninferiority. The 20 reused evaluation seeds and correlated encounter/HP cells are not additional independent training seeds.",
        "All continuation policies share one pretrained source checkpoint; these are not independent from-scratch pretraining replications.",
        "This is reused validation, not final unbiased assessment. Hallway starter-build success does not establish acquired-build, Elite/Boss or Act 1 run success.",
        "Gross HP loss is before subtracting healing; final combat HP includes native combat-end healing and differs from persistent run HP after manager bookkeeping. Survival changes affect aggregate HP/length metrics.",
        "Next: retain this protocol and investigate encounter regressions; use only read-only Elite/Boss readiness diagnostics tonight. Do not infer a need for reward/observation changes from these aggregates alone.",
        "", "## Provenance", "", f"Evaluation index: `{index_path}`.", f"Full per-seed metrics and paired encounter deltas: `{output}`.",
        "The original training outputs and checkpoints were read-only. No retraining was performed for this comparison.", ""]
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    payload=dict(per_seed=per_seed,across_seed=across,paired_by_hp=paired,paired_across_seed=delta,
        macro=macros,paired_macro=macro_delta,paired_encounter=encounter,regressions=regressions,
        assessment_used=False,inputs=entries)
    for name,rows in (("per_seed",per_seed),("paired_by_hp",paired),("paired_encounter",encounter)):
        with (output/f"{name}.csv").open("x",newline="",encoding="utf-8") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    text="\n".join(lines)
    write_report(report_path,text)
    with (output/"report.json").open("x",encoding="utf-8") as stream:
        json.dump(dict(payload,report_path=str(report_path),report_sha256=sha256(report_path)),stream,indent=2)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--report",type=Path,required=True)
    args=parser.parse_args()
    generate(args.index,args.output,args.report)
