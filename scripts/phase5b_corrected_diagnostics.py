"""Bounded opened-seed diagnostic under versioned relic semantics; no training."""
from collections import Counter
import difflib
from pathlib import Path
import zipfile

from scripts.phase5_evaluation import (
    HISTORICAL, LIMITS, STRATEGY_VERSION, check_seed, digest, execute, load,
    model_load, now, replay, sha, sources, verify_hashes, wilson, write,
)
from sts2_env.gym_env.hp_curriculum import policy_digest

ROOT = Path("output/diagnostics/phase5b_relic_fix_01")
OPENED = tuple(range(760000, 760020))


def build(state):
    p = state["public"]
    return dict(hp=p["hp"], max_hp=p["max_hp"], gold=p["gold"],
                relics=p["relics"], potions=p["potions"], deck=p["deck"],
                deck_size=len(p["deck"]),
                upgrades=[c["id"] for c in p["deck"] if c["upgraded"]],
                relic_runtime=state.get("relic_runtime"))


def main():
    before = load(ROOT / "pre_fix_manifest.json")
    verify_hashes(before["protected"])
    changed = {p.replace("\\", "/") for p, h in before["sources"].items() if sha(Path(p)) != h}
    if changed != set(before["allowed_gameplay_changes"]):
        raise ValueError(f"Unreviewed simulator changes: {changed}")
    provenance = load(HISTORICAL / "manifest.json")
    unchanged = {p: h for p, h in provenance["source"].items()
                 if p.replace("\\", "/") not in changed}
    verify_hashes(unchanged)
    if provenance["strategy"] != STRATEGY_VERSION or provenance["limits"] != LIMITS:
        raise ValueError("Historical controller/configuration drift")
    tests = load(ROOT / "regression_tests.json")
    if not tests["passed"] or tests["failures"] != 0:
        raise ValueError("Regression gate failed")
    verify_hashes(tests["receipts"])
    verify_hashes(tests["sources"])
    for seed in OPENED:
        native = check_seed(seed)
        if any(a <= s <= b for s in (seed, native)
               for a, b in ((400000, 400099), (770000, 770039))):
            raise ValueError("Forbidden external/native seed")
    model = model_load(provenance)
    frozen = sources()
    config = dict(strategy=STRATEGY_VERSION, limits=LIMITS,
                  deterministic=True, scalar=True, device="cpu", torch_threads=1,
                  combat_interface=[217, 115], run_interface=[237, 157],
                  tactical_v2_interface=[285, 115], learning=False)
    fingerprint = digest(dict(sources=frozen, config=config))
    plan = dict(schema="native-relic-persistence-v2", at=now(),
                seeds=list(OPENED), denominator=20, independent_generalization=False,
                sources=frozen, configuration=config, fingerprint=fingerprint,
                agent=provenance, pre_fix_archive_sha256=sha(ROOT / "pre_fix_simulator_sources.zip"),
                tests_sha256=sha(ROOT / "regression_tests.json"),
                protected_files=len(before["protected"]), gates_passed=True,
                strict_success="is_success=True; boss_defeated=True; termination_reason=act1_boss_defeated; living native Act1 Boss victory; reward1; no truncation",
                replay="Full fixed-action replay and frozen deterministic inference repeat, state/RNG/mask/observation/reward/end signatures")
    write(ROOT / "corrected_manifest.json", plan)
    with zipfile.ZipFile(ROOT / "pre_fix_simulator_sources.zip") as archive:
        diff = "".join(line for p in sorted(changed) for line in difflib.unified_diff(
            archive.read(p).decode("utf-8").splitlines(True),
            Path(p).read_text(encoding="utf-8").splitlines(True),
            fromfile="pre-fix/"+p, tofile="corrected/"+p))
    with (ROOT / "gameplay_correction.diff").open("x", encoding="utf-8") as stream:
        stream.write(diff)
    rows = []
    for seed in OPENED:
        verify_hashes(frozen)
        if policy_digest(model) != provenance["policy_sha256"]:
            raise ValueError("Policy drift; stop")
        row, receipts = execute(seed, model, ROOT / f"seed_{seed}.jsonl")
        row["simulator_fingerprint"] = fingerprint
        row["manifest_sha256"] = sha(ROOT / "corrected_manifest.json")
        row["replays"] = []
        for replay_model in (None, model):
            try:
                row["replays"].append(replay(seed, receipts, model=replay_model))
            except Exception as exc:
                row["replays"].append(dict(verified=False, error=repr(exc)))
        row["replay_integrity"] = (all(r["verified"] for r in row["replays"])
                                   and row["terminal_status"] != "infrastructure_error")
        if not row["replay_integrity"]:
            row["act1_clear"] = False
        entry = next((r["before"] for r in receipts
                      if r["before"]["public"]["room"] == "BOSS"
                      and r["before"]["public"]["combat_active"]), None)
        row["boss_entry_build"] = build(entry) if entry else None
        row["terminal_build"] = build(receipts[-1]["after"]) if receipts else None
        row["relic_acquisitions"] = [dict(step=r["step"], action=r["action"],
            source=r["source"], added=list((Counter(r["after"]["public"]["relics"])
                - Counter(r["before"]["public"]["relics"])).elements()))
            for r in receipts if Counter(r["after"]["public"]["relics"])
                - Counter(r["before"]["public"]["relics"])]
        rows.append(row)
        write(ROOT / f"result_{seed}.json", row)
        print(seed, row["terminal_status"], row["run_decisions"], row["replay_integrity"], flush=True)
    assert [r["seed"] for r in rows] == list(OPENED)
    wins = sum(r["act1_clear"] for r in rows)
    entries = sum(r["boss_entry"] for r in rows)
    write(ROOT / "summary.json", dict(denominator=20, clears=wins, boss_entries=entries,
        clear_wilson95=wilson(wins, 20), conditional_clear_wilson95=wilson(wins, entries),
        statuses=dict(Counter(r["terminal_status"] for r in rows)),
        replay_verified=sum(r["replay_integrity"] for r in rows), runs=rows))
    verify_hashes(before["protected"])
    verify_hashes(frozen)
    if policy_digest(model) != provenance["policy_sha256"]:
        raise ValueError("Policy drift")
    write(ROOT / "preservation.json", dict(unchanged=True, files=len(before["protected"]),
        policy_unchanged=True, corrected_sources_unchanged=True, no_training=True,
        executed_external_seeds=list(OPENED), assessment_executed=False,
        generalization_panel_executed=False, simulator_fingerprint=fingerprint))


if __name__ == "__main__":
    main()
