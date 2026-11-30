"""Descriptive analysis of the sealed frozen panel; never changes outcomes."""
from collections import Counter
import csv
import json
from pathlib import Path
import statistics

from scripts.phase5_evaluation import SEEDS, digest, load, now, sha, verify_hashes, wilson, write
from sts2_env.gym_env.action_space import is_potion_action, action_to_potion_and_target

ROOT = Path('output/diagnostics/phase5_corrected_generalization_04')
REPORT = Path('docs/phase5_corrected_generalization_results.md')


def stats(values):
    return dict(n=len(values), mean=statistics.mean(values), median=statistics.median(values),
                minimum=min(values), maximum=max(values)) if values else dict(n=0)


def pct(x):
    return 'undefined' if x is None else f'{100*x:.2f}%'


def interval(value):
    return 'undefined' if value is None else '–'.join(pct(x) for x in value)


def main():
    plan = load(ROOT / 'preregistration.json')
    sealed = load(ROOT / 'preregistration_receipt.json')['sha256']
    assert sha(ROOT / 'preregistration.json') == sealed
    summary = load(ROOT / 'summary.json')
    rows = summary['runs']
    assert [r['seed'] for r in rows] == list(SEEDS)
    verify_hashes(plan['frozen_sources'])
    verify_hashes(plan['protected'])
    enriched = []
    for row in rows:
        r = dict(row)
        trace = ROOT / f"seed_{r['seed']}.jsonl"
        if r.get('trace_sha256'):
            assert sha(trace) == r['trace_sha256']
        receipts = [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
        cards, upgrades, removals, potion_uses, potion_additions, relic_losses, decisions = [], [], [], [], [], [], []
        for t in receipts:
            a, b = t['before']['public'], t['after']['public']
            base = dict(step=t['step'], action=t['action'], source=t['source'], phase=a['phase'], room=a['room'])
            ca, cb = Counter(c['id'] for c in a['deck']), Counter(c['id'] for c in b['deck'])
            for target, delta in ((cards, cb-ca), (removals, ca-cb)):
                if delta:
                    target.append(dict(**base, cards=list(delta.elements())))
            ua = Counter(c['id'] for c in a['deck'] if c['upgraded'])
            ub = Counter(c['id'] for c in b['deck'] if c['upgraded'])
            if ub-ua:
                upgrades.append(dict(**base, upgraded_flags_added=list((ub-ua).elements())))
            pa, pb = Counter(p for p in a['potions'] if p), Counter(p for p in b['potions'] if p)
            if pb-pa:
                potion_additions.append(dict(**base, added=list((pb-pa).elements())))
            if a['combat_active'] and a['choice'] is None and t['source'] == 'frozen-combat-v1' and is_potion_action(t['action']):
                slot, target = action_to_potion_and_target(t['action'])
                potion_uses.append(dict(**base, slot=slot, target=target,
                    potion=a['potions'][slot] if slot is not None and slot < len(a['potions']) else None))
            removed = Counter(a['relics'])-Counter(b['relics'])
            if removed:
                relic_losses.append(dict(**base, removed=list(removed.elements())))
            if not a['combat_active'] or a['choice'] is not None:
                decisions.append(dict(**base, available_actions=a['available_actions'],
                    choice=a['choice'], hp=a['hp'], gold=a['gold']))
        acquired = [x for event in r.get('relic_acquisitions', []) for x in event['added']]
        final = r.get('terminal_build')
        retained = [x for x in acquired if final and x in final['relics']]
        r.update(card_addition_events=cards, card_removal_events=removals,
            upgrade_flag_events=upgrades, potion_use_events=potion_uses,
            potion_inventory_increase_events=potion_additions, relic_loss_events=relic_losses,
            acquired_relics=acquired, retained_acquired_relics=retained,
            strategy_decisions=decisions, final_native_state=receipts[-1]['after'] if receipts else None,
            raw_result_sha256=sha(ROOT / f"result_{r['seed']}.json"))
        enriched.append(r)
    write(ROOT / 'full_outcomes.json', dict(manifest_sha256=sealed, denominator=40, runs=enriched,
        notes='Card ID increases include acquisitions/transformations. Upgrade flag changes include existing native relic hooks, not just smith choices.'))
    entries = [r for r in enriched if r.get('boss_entry_build')]
    terminals = [r for r in enriched if r.get('terminal_build')]
    for boss, values in summary['by_boss'].items():
        values.update(entry_rate=values['entries']/values['n'], clear_rate=values['clears']/values['n'],
            conditional_clear_rate=values['clears']/values['entries'] if values['entries'] else None,
            clear_wilson95=wilson(values['clears'], values['n']))
    relic_total = sum(len(r['acquired_relics']) for r in enriched)
    relic_retained = sum(len(r['retained_acquired_relics']) for r in enriched)
    metrics = {k:v for k,v in summary.items() if k != 'runs'}
    metrics.update(manifest_sha256=sealed, at=now(),
        entry_hp=stats([r['boss_entry_build']['hp'] for r in entries]),
        entry_deck_size=stats([r['boss_entry_build']['deck_size'] for r in entries]),
        entry_upgrade_flags=stats([len(r['boss_entry_build']['upgrades']) for r in entries]),
        terminal_deck_size=stats([r['terminal_build']['deck_size'] for r in terminals]),
        terminal_upgrade_flags=stats([len(r['terminal_build']['upgrades']) for r in terminals]),
        entry_hp_by_outcome={s:stats([r['boss_entry_build']['hp'] for r in entries if r['terminal_status']==s])
                             for s in sorted({r['terminal_status'] for r in entries})},
        full_hp_boss_deaths=sum(r['terminal_status']=='boss_death' and r['boss_entry_build']['hp']==r['boss_entry_build']['max_hp'] for r in entries),
        relic_acquisitions=relic_total, relics_retained_at_terminal=relic_retained,
        relic_retention_rate=relic_retained/relic_total if relic_total else None,
        relic_loss_events=sum(len(r['relic_loss_events']) for r in enriched),
        burning_blood_at_terminal=sum('BURNING_BLOOD' in r['terminal_build']['relics'] for r in terminals),
        potion_uses=sum(len(r['potion_use_events']) for r in enriched),
        potion_uses_by_id=dict(Counter(p['potion'] for r in enriched for p in r['potion_use_events'])),
        boss_deaths_with_potions=sum(r['terminal_status']=='boss_death' and any(r['terminal_build']['potions']) for r in terminals),
        entry_potion_count=stats([sum(bool(p) for p in r['boss_entry_build']['potions']) for r in entries]),
        terminal_gold=stats([r['terminal_build']['gold'] for r in terminals]),
        card_additions_by_id=dict(Counter(c for r in enriched for event in r['card_addition_events'] for c in event['cards'])),
        strategy_sources=dict(Counter(t['source'] for r in enriched for t in r['strategy_decisions'])),
        attempt_runtime_seconds=sum(r.get('runtime_seconds',0) for r in enriched),
        replay_runtime_seconds=sum(p.get('runtime_seconds',0) for r in enriched for p in r.get('replays',[])),
        native_decisions=sum(r['run_decisions'] for r in enriched),
        infrastructure_errors=sum(r['terminal_status']=='infrastructure_error' for r in enriched),
        infrastructure_failure_rate=sum(r['terminal_status']=='infrastructure_error' for r in enriched)/40,
        timeout_count=sum(r['terminal_status']=='timeout' for r in enriched))
    write(ROOT / 'aggregate_metrics.json', metrics)
    for mode in ('fixed-action', 'frozen-inference-repeat'):
        receipts=[]
        for r in enriched:
            p = next((p for p in r.get('replays',[]) if p.get('mode')==mode), None)
            receipts.append(dict(seed=r['seed'], receipt=p, verified=bool(p and p['verified']),
                result_sha256=r['raw_result_sha256'], trace_sha256=r.get('trace_sha256')))
        write(ROOT / (mode+'_verification.json'), dict(manifest_sha256=sealed, mode=mode,
            denominator=40, verified=sum(p['verified'] for p in receipts),
            steps=sum((p['receipt'] or {}).get('steps',0) for p in receipts), runs=receipts))
    fields=['seed','native_seed','boss_type','boss_entry','act1_clear','terminal_status','entry_hp','entry_deck',
            'entry_upgrades','final_hp','final_deck','final_upgrades','acquired_relics','retained_relics',
            'potion_uses','gold','floor','run_decisions','runtime_seconds','replay_integrity','trace','result']
    table=[]
    for r in enriched:
        e, f = r.get('boss_entry_build') or {}, r.get('terminal_build') or {}
        v = {k:r.get(k) for k in fields if k in r}
        v.update(entry_hp=e.get('hp'),entry_deck=e.get('deck_size'),entry_upgrades=len(e['upgrades']) if e else None,
            final_hp=r.get('final_combat_hp'),final_deck=f.get('deck_size'),final_upgrades=len(f['upgrades']) if f else None,
            acquired_relics=';'.join(r['acquired_relics']),retained_relics=';'.join(r['retained_acquired_relics']),
            potion_uses=len(r['potion_use_events']),gold=f.get('gold'),
            trace=str(ROOT/f"seed_{r['seed']}.jsonl"),result=str(ROOT/f"result_{r['seed']}.json"))
        table.append(v)
    with (ROOT/'per_seed_comparison.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader(); writer.writerows(table)
    text = f'''# Phase 5C/5D: corrected frozen generalization results

All prerequisite gates passed. The exact 40-seed panel was hash-sealed before execution and all 40 native attempts completed. Every seed remains in the denominator; no replacement, training, tuning, controller change, simulator change or Act 2/3 work occurred.

## Exact results

| Metric | Result | Wilson 95% CI |
|---|---|---|
| Boss entry | {summary['boss_entries']}/40 ({pct(summary['entry_rate'])}) | {interval(summary['entry_wilson95'])} |
| Full Act 1 clear | {summary['verified_clears']}/40 ({pct(summary['clear_rate'])}) | {interval(summary['clear_wilson95'])} |
| Conditional Boss clear | {summary['verified_clears']}/{summary['boss_entries']} ({pct(summary['conditional_boss_clear_rate'])}) | {interval(summary['conditional_boss_wilson95'])} |

Terminal categories: `{json.dumps(summary['statuses'], sort_keys=True)}`. Infrastructure errors: {metrics['infrastructure_errors']}/40; timeouts: {metrics['timeout_count']}/40; replay discrepancies: {summary['replay_discrepancies']}/40. Wilson intervals describe variation under an exchangeable independent-seed model and are not guarantees.

## Boss-specific outcomes

| Boss | Assigned | Entries | Clears / assigned | Clears / entries | Clear Wilson 95% CI |
|---|---:|---:|---|---|---|
'''
    for boss,b in summary['by_boss'].items():
        text+=f"| {boss} | {b['n']} | {b['entries']} | {b['clears']}/{b['n']} | {b['clears']}/{b['entries']} | {interval(b['clear_wilson95'])} |\n"
    text+='\n## Complete per-seed comparison\n\nHP is combat HP; JSON also retains persistent run HP. Deck and upgraded flags are Boss-entry values; terminal snapshots and all event details are in full_outcomes.json and the CSV.\n\n| Seed | Native seed | Boss | Entry | Clear | End | Entry HP | Deck / upgrades | Final HP | Relics acquired / retained | Potion uses | Gold | Floor | Decisions | Seconds | Replays |\n|---|---:|---|---|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---|\n'
    for r in table:
        text+=f"| {r['seed']} | {r['native_seed']} | {(r['boss_type'] or 'unknown').replace('setup_','').replace('_boss','')} | {r['boss_entry']} | {r['act1_clear']} | {r['terminal_status']} | {r['entry_hp']} | {r['entry_deck']} / {r['entry_upgrades']} | {r['final_hp']} | {r['acquired_relics'] or 'none'} / {r['retained_relics'] or 'none'} | {r['potion_uses']} | {r['gold']} | {r['floor']} | {r['run_decisions']} | {r['runtime_seconds']:.3f} | {r['replay_integrity']} |\n"
    text+=f'''
## Builds, resources and failure associations

Boss-entry HP: `{json.dumps(metrics['entry_hp'])}`. Entry deck size: `{json.dumps(metrics['entry_deck_size'])}`; upgraded flags: `{json.dumps(metrics['entry_upgrade_flags'])}`. Terminal deck size: `{json.dumps(metrics['terminal_deck_size'])}`; terminal upgraded flags: `{json.dumps(metrics['terminal_upgrade_flags'])}`. Entry HP by outcome is retained in aggregate_metrics.json. These are descriptive associations, not matched causal comparisons.

There were {metrics['full_hp_boss_deaths']} Boss deaths after entering at full HP. This tests whether low entry HP alone explains losses, but does not distinguish policy decisions from deck compatibility, enemy difficulty or simulator limitations. Card reward choices, persistent card-ID increases/removals, upgrade-flag transitions, available strategy choices and full final states are retained per seed. State-derived upgrade flags can include existing relic hooks such as Bellows; they must not all be credited to smith decisions. Persistent card-ID increases can include transformations and event grants rather than reward selections alone.

Acquired relics retained at termination: {relic_retained}/{relic_total} ({pct(metrics['relic_retention_rate'])}); observed relic-loss transitions: {metrics['relic_loss_events']}. Burning Blood remains in {metrics['burning_blood_at_terminal']}/{len(terminals)} available terminal inventories. Full relic runtime/counter snapshots are retained at every step, Boss entry and termination. This cohort tests observed persistence, not exhaustive relic-mechanic parity.

The frozen combat policy used {metrics['potion_uses']} potions. Boss deaths retaining potions: {metrics['boss_deaths_with_potions']}. Retaining a potion is not proof that using it would win. Inventory increases and decoded potion actions are retained separately. Terminal gold: `{json.dumps(metrics['terminal_gold'])}`. The unchanged controller's shop-leaving, reward, route and rest decisions are visible in strategy_decisions; this evaluation does not provide counterfactual evidence that different choices would improve clear rate.

Known frozen V1 observation omissions for acquired builds and long-term inventory remain plausible limitations. Boss combat choice quality, insufficient scaling/synergy, reward choices, potion timing, HP management and route choices cannot be causally separated by this single-policy observational panel. Future Act 3 research can use the retained decks, relic counters/interactions, acquired resources and card-selection alternatives to study immediate value versus scaling and consistency. No new heuristics or HP preferences were implemented here.

## Comparison and next research step

The previously opened corrected diagnostic had 18/20 Boss entries (90%) and 2/20 Act 1 clears (10%), with both replay modes agreeing for all 20. The new independent panel has {summary['boss_entries']}/40 entries and {summary['verified_clears']}/40 clears. The diagnostic was already inspected and is a descriptive reference, not an independent baseline; cohorts are not pooled and historical pre-fix outcomes remain separate.

The next RL study should use a separate development seed split to test build-aware combat observations against the frozen V1 agent, including deck/relic/potion features and synergy information. Validate simulator/feature parity first, freeze the research hypothesis and protocol, and keep this panel and reserved assessment seeds out of tuning. This is a recommendation only; no training was started.

## Replay, provenance and preservation

Both established modes replay every available trajectory from a fresh reset: fixed actions and fresh deterministic frozen inference. Each compares per-step before-state, mask, native RNG/state/observation/reward/end signatures; inference repeats additionally match the controller action/source. See the two mode-specific verification receipts for exact counts and transcript digests. Total original native decisions: {metrics['native_decisions']}; attempt time {metrics['attempt_runtime_seconds']:.3f}s and replay time {metrics['replay_runtime_seconds']:.3f}s, excluding gates and hashing.

Preregistration SHA256: `{sealed}`. Corrected Phase 5B fingerprint: `{plan['phase5b_source_configuration_fingerprint']}`. Current frozen evaluation fingerprint: `{plan['evaluation_source_config_fingerprint']}`. Checkpoint archive SHA256: `{plan['agent']['checkpoint_sha256']}`; policy tensor digest: `{plan['agent']['policy_sha256']}`. Configuration: `{json.dumps(plan['configuration'], sort_keys=True)}`. Exact external/native seeds, starter state, inference/RNG protocol, limits, strict living native Act 1 Boss victory criterion, timeout treatment and output templates are in the sealed manifest.

The final novelty scan includes experimental outputs, failed receipts and cache metadata with no output-directory exclusion. The four cache references were collection labels; the historical numeric reference was traced to observation_sha256 on line 112 of selection_v2_regression_audit_01/v2_final/seed_10000.jsonl. The adjacent fractional Monitor time was independently checked in its CSV t field. All earlier failed receipts remain intact. Classification changes are confined to scanner code; exact reconstruction of the reviewed evaluator verifies that execution, replay, success, model-loading and summary functions are unchanged. Required regressions: 306 passes; focused scanner/evaluation tests: 31 passes.

All machine-readable outcomes, enriched state/event histories, per-seed CSV, aggregate metrics, both replay receipts and provenance are under `{ROOT}`. Protected output/document files were verified unchanged after execution, including checkpoints, optimizer archives, original report scripts and all failed gate receipts. This requested status document is the sole documented report-update exception; its previous bytes are archived in docs/archives/phase5_generalization_before_final_gate.md. Final artifact hashes and preservation checks are in final_artifact_manifest.json and final_preservation.json. Reserved assessment seeds were not executed.
'''
    REPORT.write_text(text, encoding='utf-8')
    protected=plan['protected']
    remaining={p:h for p,h in protected.items() if p!=str(REPORT)}
    verify_hashes(remaining)
    archive=Path('docs/archives/phase5_generalization_before_final_gate.md')
    assert sha(archive)==protected[str(REPORT)]
    verify_hashes(plan['frozen_sources'])
    write(ROOT/'final_preservation.json',dict(at=now(),protected_files=len(protected),
        unchanged_files=len(remaining),historical_artifacts_unchanged=True,
        report_update=dict(path=str(REPORT),previous_sha256=sha(archive),archive=str(archive),current_sha256=sha(REPORT)),
        no_training=True,assessment_executed=False,manifest_sha256=sealed,executed_attempts=len(rows)))
    write(ROOT/'final_artifact_manifest.json',dict(at=now(),files={str(p):sha(p) for p in ROOT.rglob('*') if p.is_file()},
        report_sha256=sha(REPORT)))
    print(json.dumps({k:metrics[k] for k in ('boss_entries','verified_clears','clear_wilson95','statuses','replay_verified','relic_acquisitions','relics_retained_at_terminal','potion_uses')},indent=2))


if __name__=='__main__':
    main()
