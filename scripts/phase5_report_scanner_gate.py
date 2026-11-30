"""Report a failed novelty prerequisite without executing any native run."""
from pathlib import Path

from scripts.phase5_evaluation import load, now, sha, verify_hashes, write

ROOT = Path('output/diagnostics/phase5_corrected_generalization_03')
REPORT = Path('docs/phase5_corrected_generalization_results.md')


def main():
    novelty = load(ROOT / 'seed_novelty.json')
    assert not novelty['novelty_established']
    assert not (ROOT / 'execution_started.json').exists()
    assert not (ROOT / 'preregistration.json').exists()
    protected = load(ROOT / 'protection_baseline.json')['files']
    verify_hashes(protected)
    environment = load(ROOT / 'frozen_environment_revalidation.json')
    verify_hashes(load(ROOT / 'environment_gate.json')['simulator_sources'])
    assert environment['passed']
    repair = load(ROOT / 'scanner_repair_final.json')
    assert sha(Path('scripts/phase5_evaluation.py')) == repair['after_sha256']
    old = (ROOT / 'previous_generalization_report.md').read_text(encoding='utf-8')
    assert sha(ROOT / 'previous_generalization_report.md') == protected[str(REPORT)]
    rows = old[old.index('| 770000 |'):old.index('\n## ', old.index('| 770000 |'))]
    original_hits = [h for h in novelty['hits'] if h['path'].endswith('phase5b_relic_fix_01\\render_reports.py')]
    write(ROOT / 'verification_gates.json', dict(
        at=now(), all_gates_passed=False, novelty_passed=False,
        novelty_receipt_sha256=sha(ROOT / 'seed_novelty.json'),
        blockers=novelty['artifact_blockers'], verification_issues=novelty['verification_issues'],
        original_report_reference_classifications=original_hits,
        scanner_tests=dict(passed=25, log_sha256=sha(ROOT / 'scanner_tests.log')),
        required_regressions=dict(passed=306, log_sha256=sha(ROOT / 'regression_tests.log')),
        frozen_environment=environment, preregistered=False, panel_executed=False,
        executed_attempts=0, replay_performed=False, no_training=True, assessment_executed=False))
    write(ROOT / 'unexecuted_candidates.json', load(Path(
        'output/diagnostics/phase5_corrected_generalization_01/unexecuted_candidates.json')))
    text = '''# Phase 5C/5D: scanner repair and frozen generalization gate

**NO-GO: the final fresh novelty gate has five blockers. The 40-seed panel was not preregistered or executed.** No panel reset, replay, training or optimizer update occurred. No seed was substituted. Outcome rates and confidence intervals are unavailable; zero executed attempts is not a 0/40 experimental clear rate.

The original Phase 5C report is preserved byte-for-byte as `output/diagnostics/phase5_corrected_generalization_03/previous_generalization_report.md`. All earlier failed gate receipts, report scripts, diagnostic results and checkpoints remain unchanged. This report supersedes the status document only.

## Scanner repair and evidence

The scanner now retains each reference's source path, member or structured field, matched tokens, line where applicable, full context, classification and reason. Explicit declarations are distinguished from execution evidence and ambiguous references. Classification is scoped to a line or structured field; a declaration cannot exempt an entire mixed file. Failed search receipts retain their quoted references as declarations; added actual-run fields still block. Candidate records with execution fields are not exempt. Artifact directories are scanned, including all previous failed receipts; the final census excludes no output directory and introduces no dependency exclusion.

The original `render_reports.py` references at lines 123 and 191 are both classified as documented declarations in the final receipt. Neither historical line was edited or whitelisted. Focused tests cover these declaration forms, mixed files, ambiguous notes, archive/native seed records, unexecuted candidates with actual execution fields, and records outside output directories. All 25 scanner/evaluation tests pass. The unchanged 306-test Phase 5B regression suite also passes (55.49 seconds).

The pre-repair evaluator was reconstructed and its exact SHA256 matched the reviewed Phase 5B source (`a9115077011f575546008dae56a5074aa0e82a80f62209a9b78a48d88ef435ba`). Replacing only the scanner region recreates those historical bytes, proving the execution, replay, model-loading, success and summary functions are unchanged. The source snapshot, intermediate receipt, final diff and hashes are retained. The corrected wrapper accepts only this explicit scanner tooling change while continuing to verify every other reviewed source; its execution, controller and simulator behavior are unchanged. It can select a new output path and scan that directory too. Its registration metadata now enumerates initial state, metrics and artifact templates, but no registration stage was invoked.

## Final prerequisite results

| Gate | Result |
|---|---|
| Corrected simulator and controller | PASS: exact reviewed simulator hashes and file set |
| Phase 5B source/config fingerprint | PASS: recomputed against reviewed mapping |
| Frozen checkpoint archive and policy tensors | PASS: fresh CPU model load and digest match |
| Inference, RNG, limits and native success criterion | PASS: reviewed sources and configuration unchanged |
| Required regressions | PASS: 306 ordinary passes |
| Focused scanner/evaluation tests | PASS: 25 passes |
| All 40 external plus 40 derived native seeds | Scanned; no reserved-range collision |
| Final fresh artifact novelty | FAIL: five blockers, zero format/readability issues |
| Hash-sealed preregistration | NOT CREATED after prerequisite failure |
| Panel and both replay modes | NOT EXECUTED |

The final receipt's full census contains FILE_COUNT files. It records the following unresolved classifier blockers:

| Source | Member / line | Token | Classification |
|---|---|---|---|
BLOCKER_ROWS

The four pytest entries are cached parameterized test identifiers containing synthetic fixture text. The historical documentation line discusses a fractional Monitor runtime and a token embedded in a hash. These contexts are not affirmative evidence of native panel execution. However, the current classifier treats two as execution evidence and three as ambiguous, so it did not produce the required clean receipt. The requested stop rule was enforced: no final-gate exception or manual override was used to run seeds. Further handling of quoted test metadata and incidental documentation references is required before another fresh gate. The intermediate scanner receipt in `_02` is also retained; it exposed the missing “preregistration” declaration wording during development.

## Frozen provenance

Corrected semantics: `native-relic-persistence-v2`; Phase 5B fingerprint `19feb58591dc45a03248ddfb1716fa0eacab99e375700ac592f4098c6d35f392`.

Frozen checkpoint: `output/hp_matched_v1_20261030/curriculum_seed1/final_model.zip`; archive SHA256 `3313fae60269dc4c05759eaa0469308a490c036f7826e8c683a1313485aa7081`; freshly verified tensor digest `92f5a21bbfc2ee3e0ebe9cd29107136a2e3380bb6aba30afcbd0d9ff6a567506`.

Controller remains `visible-survival-1` in survival mode; deterministic scalar masked CPU inference with one Torch thread. Limits remain 2,000 native run decisions and 200 combat turns. Success remains living native Act 1 Boss defeat with both success flags, `act1_boss_defeated`, reward 1, termination and no truncation. No gameplay, observation/action, reward or controller source was changed. Reserved assessment seeds were not executed.

## All 40 unexecuted candidates

This table records the requested seed mapping, not run outcomes. Actual attempts: zero. Boss entry, clear, terminal HP/builds, replay agreement, failure rates and Wilson intervals are unavailable.

| External seed | Derived native seed | Status |
|---|---:|---|
SEED_ROWS

## Analysis limits and next research step

There are no new generalization outcomes from which to infer failure patterns, Boss-specific rates, deck development, relic persistence or potion utilization. The previously opened corrected diagnostic remains 18/20 Boss entries and 2/20 clears, with 20/20 agreements in each replay mode; it is not an independent baseline or part of the unopened panel denominator. Its existing receipts contain acquired relics retained at Boss entry and terminal states, developed decks and persistent relic counters. No new evidence changes those historical findings.

First complete the scanner's handling of quoted metadata and incidental references, then obtain a zero-blocker full census, revalidate, seal and execute the unchanged 40-seed panel. Following a valid evaluation, a separate RL research study can test whether deck/relic/potion information and build synergy in the observation improve Boss decisions, using a new development split. Current evidence does not causally isolate policy decisions, card rewards, route, HP management or inventory utilization. Do not train or adapt using the unopened evaluation seeds.

For future multi-act work, retain full deck IDs/upgrades, relic objects/counters, potion use, gold and acquisition traces. Scaling, synergy and immediate versus future card value remain descriptive research questions. No Act 2/3 work or HP preference changes were implemented.

## Artifacts and preservation

New final receipts are in `output/diagnostics/phase5_corrected_generalization_03/`: `seed_novelty.json`, `verification_gates.json`, `frozen_environment_revalidation.json`, both test logs, scanner repair diffs/hashes, `unexecuted_candidates.json`, protection baseline and preservation receipt. Scanner-development artifacts are separately retained under `_02`. There is no sealed preregistration, run-outcome file or replay receipt purporting to represent executed panel runs.

All PROTECTED_COUNT pre-existing output/document files were verified before updating this requested status report. Every protected file except that report remains byte-identical at completion; the report's original bytes and hash are preserved in the new output directory. This includes all historical and corrected experiments, failed gates, original report scripts, PPO checkpoints and optimizer archives. Simulator sources and frozen policy digests were reverified. See `preservation.json` for exact counts and the explicit report-update exception.
'''
    blocker_rows = '\n'.join('| '+h['path'].replace('\\','/')+' | '+str(h.get('line',h['member']))+' | '+', '.join(h['tokens'])+' | '+h['classification']+' |' for h in novelty['artifact_blockers'])
    text = text.replace('FILE_COUNT', str(novelty['files'])).replace('BLOCKER_ROWS', blocker_rows).replace('SEED_ROWS', rows.strip()).replace('PROTECTED_COUNT', str(len(protected)))
    REPORT.write_text(text, encoding='utf-8')
    unchanged = {p:h for p,h in protected.items() if p != str(REPORT)}
    verify_hashes(unchanged)
    verify_hashes(load(ROOT / 'environment_gate.json')['simulator_sources'])
    write(ROOT / 'preservation.json', dict(at=now(), protected_files=len(protected),
        unchanged_files=len(unchanged), unchanged=True, simulator_unchanged=True,
        report_update=dict(path=str(REPORT), before_sha256=protected[str(REPORT)],
            preserved_copy=str(ROOT / 'previous_generalization_report.md'), after_sha256=sha(REPORT)),
        no_training=True, assessment_executed=False, executed_seeds=[],
        historical_and_failed_receipts_unchanged=True))
    print('Stopped at failed novelty gate; preserved', len(unchanged), 'files and archived prior report.')


if __name__ == '__main__':
    main()
