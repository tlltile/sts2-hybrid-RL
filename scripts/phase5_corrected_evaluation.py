"""Versioned corrected-simulator frozen evaluation; never trains or tunes an agent."""
import argparse
from collections import Counter
import importlib.metadata
from pathlib import Path
import platform
import re
import subprocess
import traceback

from scripts.phase5_evaluation import (
    SEEDS, HISTORICAL, LIMITS, STRATEGY_VERSION, check_seed, digest, execute,
    load, model_load, novelty_search, now, replay, sha, sources, summary,
    verify_hashes, write,
)
from scripts.phase5b_corrected_diagnostics import build
from sts2_env.gym_env.hp_curriculum import policy_digest

ROOT = Path("output/diagnostics/phase5_corrected_generalization_01")
PHASE5B = Path("output/diagnostics/phase5b_relic_fix_01")


def environment_gate():
    baseline = load(PHASE5B / "pre_fix_manifest.json")
    approved = load(PHASE5B / "corrected_manifest.json")
    # Only the separately audited novelty-scanner region may differ. Rebuilding
    # its exact historical bytes proves every other evaluator function unchanged.
    from scripts.phase5_scanner_original import reconstruct
    import hashlib
    scanner = "scripts\\phase5_evaluation.py"
    if hashlib.sha256(reconstruct()).hexdigest() != approved["sources"][scanner]:
        raise ValueError("Historical scanner reconstruction mismatch")
    repair = load(ROOT / "scanner_repair_final.json")
    if sha(Path(scanner)) != repair["after_sha256"]:
        raise ValueError("Scanner repair drift")
    verify_hashes({p: h for p, h in approved["sources"].items() if p != scanner})
    current = {str(p) for p in Path("sts2_env").rglob("*")
               if p.is_file() and p.suffix in (".py", ".json")}
    if current != set(baseline["sources"]):
        raise ValueError("Unreviewed simulator source addition/removal")
    changed = {p.replace("\\", "/") for p, h in baseline["sources"].items()
               if sha(Path(p)) != h}
    if changed != set(baseline["allowed_gameplay_changes"]):
        raise ValueError("Unreviewed gameplay changes")
    verify_hashes(load(ROOT / "environment_gate.json")["simulator_sources"])
    return approved


def prepare():
    approved = environment_gate()
    protected = load(ROOT / "protection_baseline.json")["files"]
    verify_hashes(protected)
    tests = (ROOT / "regression_tests.log").read_text(encoding="utf-8-sig")
    match = re.search(r"306 passed in ([\d.]+)s", tests)
    if not match or re.search(r"\d+ (failed|error|xfailed|xpassed)", tests):
        raise ValueError("Required regression gate failed")
    verify_hashes(load(PHASE5B / "regression_tests.json")["sources"])
    novelty = load(ROOT / "seed_novelty.json")
    if not novelty["novelty_established"] or novelty["artifact_blockers"] or novelty["verification_issues"]:
        raise ValueError("Fresh seed novelty gate failed")
    native = [check_seed(seed) for seed in SEEDS]
    if novelty["targets_external"] != list(SEEDS) or novelty["targets_native"] != native:
        raise ValueError("Seed scan target mismatch")
    agent = load(HISTORICAL / "manifest.json")
    if agent["strategy"] != STRATEGY_VERSION or agent["limits"] != LIMITS:
        raise ValueError("Controller configuration drift")
    model_load(agent)  # Exact archive, tensor digest, dimensions and CPU inference.
    frozen = sources()
    config = approved["configuration"]
    plan = dict(schema="phase5-corrected-frozen-v1-1", at=now(), gates_passed=True,
        seeds=list(SEEDS), native_seeds=native, primary_denominator=40,
        output=str(ROOT.resolve()), corrected_semantics=approved["schema"],
        phase5b_source_configuration_fingerprint=approved["fingerprint"],
        corrected_simulator_sources=load(ROOT / "environment_gate.json")["simulator_sources"],
        frozen_sources=frozen, evaluation_source_config_fingerprint=digest(dict(sources=frozen, config=config)),
        controller=dict(source="sts2_env/gym_env/boss_prefix.py", source_sha256=sha(Path("sts2_env/gym_env/boss_prefix.py")),
                        strategy=STRATEGY_VERSION, strategy_mode="survival"),
        reviewed_patch_sha256=sha(ROOT / "reviewed_relic_patch.diff"),
        agent=agent, configuration=config, protected=protected,
        repository=dict(revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            dirty_status=subprocess.check_output(["git", "status", "--porcelain=v1"], text=True),
            tracked_worktree_patch_sha256=sha(ROOT / "working_tree.patch")),
        versions=dict(python=platform.python_version(), platform=platform.platform(),
            **{p: importlib.metadata.version(p) for p in ("numpy", "gymnasium", "torch", "stable-baselines3", "sb3-contrib")}),
        initial_state=dict(character="Ironclad", ascension=0, act_index=0,
            hp=80, max_hp=80, gold=99, max_energy=3, potion_capacity=3, potions=[],
            relics=["BURNING_BLOOD"], deck=[dict(id=k, count=n, upgraded=False)
                for k, n in (("STRIKE_IRONCLAD", 5), ("DEFEND_IRONCLAD", 4), ("BASH", 1))],
            construction="Fresh native initialization; no restored or fabricated builds"),
        rng="Unchanged env.reset(external_seed); native seed is first default_rng(external_seed).integers(0, INT_MAX_EXCLUSIVE); native independent RNG streams retained; deterministic scalar masked policy.predict",
        limits=dict(**LIMITS, wallclock_timeout_seconds=None,
            wallclock_policy="No additional wall-clock cutoff; runtime recorded; interrupted attempts explicitly missing/error, never replaced"),
        success="Strict native Act1 Boss victory: is_success=True AND boss_defeated=True AND termination_reason=act1_boss_defeated AND living native player/combat victory AND terminated reward1 without truncation; no Act2 proxy",
        timeout="Native truncation or combat_timeout; all failures/errors/timeouts/replay discrepancies score zero in fixed denominator40",
        replay="Both fresh full fixed-action and frozen-inference repeats for every available trajectory, including deaths; per-step state/RNG/mask/observation/reward/end signatures and inference action/source",
        reliability_checkpoint="After exactly10 seeds, report-only receipt; no tuning, replacements, inference changes, controller changes or adaptive stopping",
        interruption="Exclusive execution marker; completed results never overwritten; any interrupted evaluation must report missing seeds and undergo validated same-manifest resume separately",
        analysis="Entry/40; verified clear/40; verified clear/entries (undefined if zero); Wilson95 for clear/40; boss strata; descriptive HP/build/relic/potion/failure associations, no causal or policy-improvement claim",
        metrics=["boss_entry_rate", "conditional_boss_clear_rate", "full_act1_clear_rate",
            "wilson_95_percent", "pre_boss_and_boss_deaths", "boss_strata",
            "entry_hp", "deck_and_upgrades", "relic_acquisition_and_persistence",
            "potion_inventory_and_use", "gold", "floor", "decisions", "runtime",
            "both_replay_agreement_rates", "infrastructure_failure_rate"],
        artifacts=dict(trace="seed_{external_seed}.jsonl", result="result_{external_seed}.json",
            summary="summary.json", replay_receipts="Per-result replays, plus aggregate receipts after completion",
            creation="Exclusive file creation; no overwrite or seed substitution"),
        novelty_sha256=sha(ROOT / "seed_novelty.json"), regression_sha256=sha(ROOT / "regression_tests.log"),
        regression=dict(passed=306, seconds=float(match[1]), former_xfails="ordinary passes"),
        limitations=["Known V2 selection aliasing", "Acquired inventory observation omissions", "Shop-action overflow; unchanged controller leaves shops", "Targeted relic fix is not exhaustive native-game parity certification"],
        no_training=True, assessment_used=False)
    write(ROOT / "preregistration.json", plan)
    write(ROOT / "preregistration_receipt.json", dict(sha256=sha(ROOT / "preregistration.json"), all_gates_passed=True, executed_seeds=[]))
    print("All gates passed; entire40 panel sealed; no panel execution in prepare.", flush=True)


def run():
    plan = load(ROOT / "preregistration.json")
    sealed = load(ROOT / "preregistration_receipt.json")["sha256"]
    if sha(ROOT / "preregistration.json") != sealed or not plan["gates_passed"] or plan["seeds"] != list(SEEDS):
        raise ValueError("Unsealed or invalid panel")
    if (ROOT / "execution_started.json").exists():
        raise ValueError("Execution already started; never overwrite completed runs; validated resume required")
    environment_gate()
    verify_hashes(plan["frozen_sources"])
    verify_hashes(plan["protected"])
    verify_hashes({str(ROOT / "regression_tests.log"): plan["regression_sha256"],
                   str(ROOT / "seed_novelty.json"): plan["novelty_sha256"]})
    novelty = novelty_search()
    write(ROOT / "seed_novelty_immediately_before_execution.json", novelty)
    if not novelty["novelty_established"]:
        raise ValueError("Repeated fresh novelty gate failed; stop before panel")
    model = model_load(plan["agent"])
    write(ROOT / "execution_started.json", dict(at=now(), manifest_sha256=sealed))
    rows = []
    fatal = None
    for seed in SEEDS:
        try:
            if fatal:
                raise RuntimeError("Unexecuted after integrity failure: "+fatal)
            try:
                verify_hashes(plan["frozen_sources"])
                if sha(ROOT / "preregistration.json") != sealed or policy_digest(model) != plan["agent"]["policy_sha256"]:
                    raise ValueError("Manifest/policy integrity drift")
            except Exception as exc:
                fatal = repr(exc)
                raise
            row, receipts = execute(seed, model, ROOT / f"seed_{seed}.jsonl")
            row["replays"] = []
            for replay_model in (None, model):
                try:
                    row["replays"].append(replay(seed, receipts, model=replay_model))
                except Exception as exc:
                    row["replays"].append(dict(verified=False, error=repr(exc), traceback=traceback.format_exc()))
            row["replay_integrity"] = (all(r["verified"] for r in row["replays"])
                                       and row["terminal_status"] != "infrastructure_error")
            if not all(r["verified"] for r in row["replays"]) and row["terminal_status"] != "infrastructure_error":
                row.update(terminal_status="replay_discrepancy", act1_clear=False)
            first = receipts[0]["before"] if receipts else None
            entry = next((r["before"] for r in receipts
                          if r["before"]["public"]["room"] == "BOSS"
                          and r["before"]["public"]["combat_active"]), None)
            row["initial_build"] = build(first) if first else None
            row["boss_entry_build"] = build(entry) if entry else None
            row["terminal_build"] = build(receipts[-1]["after"]) if receipts else None
            row["relic_acquisitions"] = [dict(step=r["step"], action=r["action"], source=r["source"],
                added=list((Counter(r["after"]["public"]["relics"])-Counter(r["before"]["public"]["relics"])).elements()))
                for r in receipts if Counter(r["after"]["public"]["relics"])-Counter(r["before"]["public"]["relics"])]
            row["death_stage"] = ("boss" if row["boss_entry"] else "pre_boss") if row.get("termination_reason") == "death" else None
        except Exception as exc:
            row = dict(seed=seed, native_seed=check_seed(seed), terminal_status="infrastructure_error",
                boss_type=None, boss_entry=False, boss_defeat=False, act1_clear=False,
                floor=None, remaining_hp=None, run_decisions=0, runtime_seconds=0,
                replay_integrity=False, error=repr(exc), unexecuted=bool(fatal))
        row["provenance"] = dict(manifest_sha256=sealed,
            evaluation_fingerprint=plan["evaluation_source_config_fingerprint"],
            result=str(ROOT / f"result_{seed}.json"), trace=str(ROOT / f"seed_{seed}.jsonl"))
        rows.append(row)
        write(ROOT / f"result_{seed}.json", row)
        print(seed, row["terminal_status"], row["run_decisions"], row["replay_integrity"], flush=True)
        if len(rows) == 10:
            write(ROOT / "first10_reliability.json", dict(at=now(), no_adaptation=True,
                statuses=dict(Counter(r["terminal_status"] for r in rows)),
                replay_verified=sum(r["replay_integrity"] for r in rows), continue_frozen=True))
    write(ROOT / "summary.json", summary(rows))
    verify_hashes(plan["protected"])
    verify_hashes(plan["frozen_sources"])
    if policy_digest(model) != plan["agent"]["policy_sha256"] or sha(ROOT / "preregistration.json") != sealed:
        raise ValueError("Final policy/manifest integrity failed")
    write(ROOT / "preservation.json", dict(at=now(), protected_files=len(plan["protected"]), unchanged=True,
        frozen_sources_unchanged=True, policy_unchanged=True, manifest_unchanged=True,
        no_training=True, assessment_executed=False, executed_seeds=[r["seed"] for r in rows if not r.get("unexecuted")]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "run"), required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    ROOT = args.output_dir
    try:
        (prepare if args.stage == "prepare" else run)()
    except Exception as exc:
        write(ROOT / f"{args.stage}_gate_failure.json", dict(error=repr(exc), traceback=traceback.format_exc(),
            panel_started=(ROOT / "execution_started.json").exists()))
        raise
