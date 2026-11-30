"""Offline summaries only; never reset an environment or rerun an opened seed."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from scripts.validate_s2e_reward_dispatch import sha, write
from scripts.report_s2d_registered_cohort import distribution, unsupported_key
from sts2_env.gym_env.action_space import is_potion_action, action_to_potion_and_target
from sts2_env.gym_env.run_env import _LAYOUT
from sts2_env.gym_env.shop_event_actions import _hash
from sts2_env.map.acts import ACT_0

ROOT = Path('output/diagnostics/phase_s2f_evaluation_01')
PLAN = Path('output/diagnostics/phase_s2f_readiness_01/preregistration.json')
SEAL = 'b2b6fe45cdbc6d08a08e19ee0dc2c1e5aa208a4ea35490ef085f8f9af796fbce'


def recover_event_identity(record, step):
    """Authenticate a name against the recorded public menu hash, without play.

    The sealed recorder omitted the plain event_id. Reconstruct only public
    fields and try configured IDs; accept a name ONLY on an exact context hash.
    Disabled options absent from the recorded native list may prevent recovery.
    No Event model, RNG, outcome or environment is constructed.
    """
    before = record['before']; p = before['public']
    options = [{k:v for k,v in a.items() if k != 'action'}
               for a in p['available_actions'] if a['action'] == 'event_choice']
    matches = []
    for event in [*ACT_0.event_ids, 'Neow', None]:
        for removable in (True, False):
            for metadata in (options, []):
                public = dict(phase=p['phase'], step=step, hp=p['hp'], max_hp=p['max_hp'],
                    gold=p['gold'], deck=p['deck'], relics=p['relics'], potions=p['potions'],
                    potion_capacity=before['potion_capacity'], can_remove_potions=removable,
                    actions=p['available_actions'], event_id=event)
                if event is not None:
                    public['event_options'] = metadata
                if _hash(public) == record['decision']['context_sha256']:
                    matches.append(event)
    distinct = set(matches)
    return next(iter(distinct)) if len(distinct) == 1 else None


def analyze(root=ROOT):
    from scripts.phase5_evaluation import verify_hashes
    from sts2_env.gym_env.matched_strategy_evaluation import summarize
    root = Path(root)
    assert sha(PLAN) == SEAL
    plan = json.loads(PLAN.read_text())
    verify_hashes(plan['frozen_sources'])
    verify_hashes({plan['agent']['checkpoint']: plan['agent']['checkpoint_sha256']})
    gate = json.loads(PLAN.with_name('seed_gate.json').read_text())
    verify_hashes(gate['census'])
    rows = json.loads((root/'results.json').read_text())
    basic = json.loads((root/'summary.json').read_text())
    assigned = json.loads((root/'assignments.json').read_text())
    pairs = [[s,a] for s in plan['seeds'] for a in 'ABCD']
    assert assigned['plan_sha256'] == SEAL and assigned['assignments'] == pairs
    assert [[r['seed'],r['arm']] for r in rows] == pairs
    assert summarize(plan['seeds'], rows) == basic['arms']
    by_pair = {(r['seed'],r['arm']):r for r in rows}
    paired = {}
    for left,right in (('D','A'),('B','A'),('C','A'),('D','B'),('D','C'),('B','C')):
        counts = Counter((by_pair[s,left]['boss_clear'],by_pair[s,right]['boss_clear']) for s in plan['seeds'])
        paired[left+'-'+right] = dict(assigned_pairs=40, both_clear=counts[True,True],
            left_only_clear=counts[True,False], right_only_clear=counts[False,True], neither_clear=counts[False,False],
            clear_rate_difference=(counts[True,False]-counts[False,True])/40)
    arms = {}; event_rows = []; audits = []; trace_hashes = {}
    for arm in 'ABCD':
        selected = [r for r in rows if r['arm'] == arm]
        numeric = {k:[] for k in ('final_hp','final_max_hp','final_gold','final_floor','final_deck_size',
            'final_upgraded_cards','final_curses','final_relic_count','final_held_potions',
            'boss_entry_hp','boss_entry_gold','completed_steps')}
        decks=Counter(); upgrades=Counter(); relics=Counter(); potions=Counter(); potion_uses=Counter()
        purchases=Counter(); purchased_items=Counter(); event_names=Counter(); event_options=Counter(); unsupported=Counter()
        gold=dict(shop_advertised_prices=0,shop_net_outflow=0,event_net_outflow=0,
                  all_recorded_step_outflows=0,all_recorded_step_inflows=0,missing_shop_prices=0)
        for row in selected:
            if row['status'] == 'unsupported': unsupported[unsupported_key(row)] += 1
            if row.get('final'):
                p = row['final']['public']; deck=p['deck']; held=[x for x in p['potions'] if x]
                for key,source in (('final_hp','hp'),('final_max_hp','max_hp'),('final_gold','gold'),('final_floor','floor')):
                    numeric[key].append(p[source])
                numeric['final_deck_size'].append(len(deck))
                numeric['final_upgraded_cards'].append(sum(c['upgraded'] for c in deck))
                numeric['final_curses'].append(sum(c['type']=='CURSE' for c in deck))
                numeric['final_relic_count'].append(len(p['relics'])); numeric['final_held_potions'].append(len(held))
                decks.update(c['id'] for c in deck); upgrades.update(c['id'] for c in deck if c['upgraded'])
                relics.update(p['relics']); potions.update(held)
            if row.get('boss_entry_state'):
                for key,source in (('boss_entry_hp','hp'),('boss_entry_gold','gold')):
                    numeric[key].append(row['boss_entry_state']['public'][source])
            path = root/f'{row["seed"]}_{arm}_trace.json'
            if not path.exists():
                assert row['status'] in ('not_executed_error_pause','native_error')
                continue
            trace_hashes[path.name] = sha(path)
            trace=json.loads(path.read_text()); numeric['completed_steps'].append(len(trace['records']))
            for mode in ('semantic','decision'):
                proofs=[p for p in row.get('replays',[]) if p.get('mode')==mode]
                # Successful sealed replays include mode/step/endpoint checks.
                assert len(proofs)==1
                proof=proofs[0]
                if proof['passed']:
                    assert proof['steps']==len(trace['records']) and proof['endpoint']==trace['status']
                audits.append(dict(seed=row['seed'],arm=arm,**proof))
            if row['boss_clear']:
                assert trace['boss_clear'] and all(p['passed'] for p in row['replays'])
            for step,record in enumerate(trace['records']):
                before=record['before']['public']; after=record['after']['public']
                loss=before['gold']-after['gold']
                gold['all_recorded_step_outflows']+=max(0,loss)
                gold['all_recorded_step_inflows']+=max(0,-loss)
                decision=record['decision']; command=decision['command']
                if decision['kind']=='token':
                    kind=command['action']
                    if kind.startswith('buy_') or kind=='remove_card':
                        purchases[kind]+=1
                        purchased_items[str(command.get('card_id') or command.get('relic_id') or command.get('potion_id') or kind)]+=1
                        if 'price' in command: gold['shop_advertised_prices']+=command['price']
                        else: gold['missing_shop_prices']+=1
                        gold['shop_net_outflow']+=loss
                    if kind=='event_choice':
                        name=recover_event_identity(record,step)
                        event_names[name or 'UNRECOVERED_PUBLIC_ID']+=1
                        event_options[(name or 'UNRECOVERED_PUBLIC_ID')+':'+command['option_id']]+=1
                        gold['event_net_outflow']+=loss
                        event_rows.append(dict(seed=row['seed'],arm=arm,step=step,event_id=name,
                            identity_evidence='exact-public-context-sha256' if name else 'not recovered; disabled metadata may be absent',
                            context_sha256=decision['context_sha256'],command=command))
                else:
                    combat=record['before'].get('combat')
                    if combat and combat['choice'] is None:
                        local=max(0,min(int(command)-_LAYOUT.combat_start,_LAYOUT.combat_size-1))
                        if is_potion_action(local):
                            slot,_=action_to_potion_and_target(local)
                            if slot is not None and slot<len(before['potions']) and before['potions'][slot]:
                                potion_uses[before['potions'][slot]]+=1
        arms[arm]=dict(**basic['arms'][arm], executed=sum(r['status']!='not_executed_error_pause' for r in selected),
            distributions={k:distribution(v) for k,v in numeric.items()}, shop_purchases=dict(purchases),
            gold=gold,event_names=dict(event_names),event_options=dict(event_options),unsupported_reasons=dict(unsupported),
            purchased_items=dict(purchased_items),
            final_deck_card_counts=dict(decks),final_upgraded_card_counts=dict(upgrades),final_relic_occurrences=dict(relics),
            final_potion_counts=dict(potions),potion_uses=dict(potion_uses),
            replay={m:dict(attempted=sum(a['arm']==arm and a.get('mode')==m for a in audits),
                passed=sum(a['arm']==arm and a.get('mode')==m and a['passed'] for a in audits)) for m in ('semantic','decision')})
    result=dict(plan_sha256=SEAL, assigned=160, executed=sum(a['executed'] for a in arms.values()),
        all_assigned_executed=all(r['status']!='not_executed_error_pause' for r in rows), paused=basic['paused'],
        arms=arms,paired=paired,
        infrastructure_outcomes=[dict(seed=r['seed'],arm=r['arm'],status=r['status'],failure=r.get('failure'),
            infrastructure_error=r.get('infrastructure_error'),replays=r.get('replays')) for r in rows
            if r['status'] in ('native_error','replay_error')],
        verified_source_count=len(plan['frozen_sources']),historical_census_unchanged=len(gate['census']),
        notes=['All statistics describe original trajectories only; fixed 40-seed denominators include errors/unstarted rows.',
            'Resource summaries are observed endpoints, conditional on different survival/run lengths.',
            'Gold summaries measure completed-step net changes, not gross native transfers hidden within a step.',
            'Event names are accepted only when reconstructed public menu fields reproduce the recorded context SHA256.',
            'Unrecoverable Event IDs remain explicit; no environment, RNG or hidden outcome was reconstructed.'])
    write(root/'extended_summary.json',result)
    write(root/'event_identity_receipts.json',event_rows)
    write(root/'replay_audit.json',audits)
    write(root/'post_execution_verification.json',dict(plan_sha256=SEAL, frozen_sources_verified=len(plan['frozen_sources']),
        checkpoint_archive_verified=True, historical_census_unchanged=len(gate['census']), trace_sha256=trace_hashes,
        report_script_sha256=sha(__file__), report_uses_no_environment=True))
    print(json.dumps(dict(assigned=160,executed=result['executed'],paused=result['paused'],
        clears={a:x['boss_clears'] for a,x in arms.items()},paired=paired,
        replay_checks=len(audits),replay_passes=sum(a['passed'] for a in audits),
        named_events=sum(e['event_id'] is not None for e in event_rows),event_decisions=len(event_rows)),indent=2))
    return result


def render_report(result):
    """Concise descriptive report; complete measurement tables remain in JSON."""
    from datetime import datetime
    arms=result['arms']
    def pct(x): return f'{100*x:.1f}%'
    def avg(a,key):
        value=arms[a]['distributions'][key]['mean']
        return f'{value:.2f}' if value is not None else 'N/A'
    lines=['# Phase S2F-2 — Sealed four-arm strategy evaluation', '',
        datetime.now().strftime('%B %d, %Y')+'. '+
        (f'**Completed all160 assigned attempts.**' if result['all_assigned_executed'] else
         f'**Protocol paused: {result["executed"]}/160 attempts executed; all160 retained.**'), '',
        'External seeds920000–920039; ascending seed, then A/B/C/D. A original Shop/Event; B improved Shop/original Event; '
        'C original Shop/improved Event; D improved Shop/Event. All use MatchedControllerV2 and the identical frozen V1 Combat PPO.', '',
        f'Preregistration SHA256: `{SEAL}`. Source/configuration/runtime/checkpoint/seed-gate checks passed before execution. '
        f'Post-execution verification confirms all{result["verified_source_count"]} frozen sources and the checkpoint archive, '
        f'and all{result["historical_census_unchanged"]} historical census files remain unchanged. '
        'Corrected simulator fingerprint: `b00c107f7ab26048480f04d0003e40a893ad985f64114d06c4bd13cb8f3cdf76`.', '',
        '## Registered primary and paired outcomes', '',
        '| Arm | Verified Boss clears /40 | Wilson95% | Boss entries /40 | Clears / entries | Endpoints |',
        '|---|---:|---|---:|---|---|']
    for a,x in arms.items():
        lo,hi=x['wilson95']; cond=x['conditional_boss_clear_rate']
        lines.append(f'| {a} | {x["boss_clears"]}/40 ({pct(x["clear_rate"])}) | {pct(lo)}–{pct(hi)} | '
            f'{x["boss_entries"]}/40 | {x["boss_clears"]}/{x["boss_entries"]} ({pct(cond) if cond is not None else "N/A"}) | '
            +', '.join(f'{k}:{v}' for k,v in x['endpoints'].items())+' |')
    primary=result['paired']['D-A']['clear_rate_difference']
    lines += ['', f'**D–A primary difference: {primary*100:+.1f} percentage points.** '
        'The denominator remains40 in every arm, including unsupported, errors and unstarted pause rows. '
        'Only strict native living Act1 Boss victories passing both replays count as verified clears.', '',
        '| Pair (left–right) | Both clear | Left only | Right only | Neither | Difference (pp) |',
        '|---|---:|---:|---:|---:|---:|']
    for pair,x in result['paired'].items():
        lines.append(f'| {pair} | {x["both_clear"]} | {x["left_only_clear"]} | {x["right_only_clear"]} | '
                     f'{x["neither_clear"]} | {x["clear_rate_difference"]*100:+.1f} |')
    lines += ['', 'These are matched descriptive results for40 common origins with one checkpoint. '
        'The five additional contrasts are exploratory. Item/build associations and endpoint resource means do not establish causal benefits.', '',
        '## Shops and native Events', '',
        '| Arm | Purchases by native kind | Advertised prices | Observed Shop gold outflow | Event decisions |',
        '|---|---|---:|---:|---:|']
    for a,x in arms.items():
        lines.append(f'| {a} | '+(', '.join(f'{k}:{v}' for k,v in x['shop_purchases'].items()) or 'None')+
            f' | {x["gold"]["shop_advertised_prices"]} | {x["gold"]["shop_net_outflow"]} | {sum(x["event_names"].values())} |')
    events=Counter(); choices=Counter(); missing=0
    for x in arms.values():
        events.update(x['event_names']); choices.update(x['event_options'])
    missing=events.pop('UNRECOVERED_PUBLIC_ID',0)
    lines += ['', '| Authenticated native Event | Native option decisions, all arms |', '|---|---|']
    for name in sorted(events):
        options={k.split(':',1)[1]:v for k,v in choices.items() if k.startswith(name+':')}
        lines.append(f'| {name} | '+', '.join(f'{k}:{v}' for k,v in sorted(options.items()))+' |')
    unsupported={a:x['unsupported_reasons'] for a,x in arms.items() if x['unsupported_reasons']}
    lines += ['', f'{sum(events.values())} Event decisions have names authenticated by exact recorded public-context SHA256; '
        f'{missing} have unrecovered plain IDs. No Event models, hidden rewards, RNG or opened origins were reconstructed for this analysis. '
        'The sealed trace omits plain event_id; missing disabled-option metadata can prevent hash reconstruction. '
        'Every exact native choice and its token context remains in the raw trace and `event_identity_receipts.json`.', '',
        'Unsupported endpoints: '+(json.dumps(unsupported,sort_keys=True) if unsupported else '**None.**'), '',
        'Shop spending uses completed-step net gold changes; advertised native prices are separate. '
        'Per-arm Event options, spending/inflows, purchased item identities and inventory frequencies are in `extended_summary.json`.', '',
        '## HP and build summaries', '',
        'Means over recorded endpoint states; Boss-entry means use only actual entries. Full identities, upgrade counts, '
        'relic runtime and potion histories remain in traces; aggregated item frequencies are in the extended summary.', '',
        '| Arm | Endpoints observed | Final HP | Boss-entry HP | Final gold | Cards | Upgraded cards | Relics | Held potions |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a,x in arms.items():
        lines.append(f'| {a} | {x["distributions"]["final_hp"]["n"]} | '+ ' | '.join(avg(a,k) for k in
            ('final_hp','boss_entry_hp','final_gold','final_deck_size','final_upgraded_cards','final_relic_count','final_held_potions'))+' |')
    lines += ['', '## Replay, accounting and preservation', '',
        '| Arm | Fresh semantic replay | Fresh decision replay |', '|---|---:|---:|']
    for a,x in arms.items():
        lines.append(f'| {a} | '+ ' | '.join(f'{x["replay"][m]["passed"]}/{x["replay"][m]["attempted"]}' for m in ('semantic','decision'))+' |')
    lines += ['', 'Infrastructure/native/replay failures: '+
        (json.dumps(result['infrastructure_outcomes'],sort_keys=True) if result['infrastructure_outcomes'] else '**None.**'), '',
        f'Protocol paused: **{result["paused"]}**. Every assigned result is retained. '
        'No automatic retry, replacement, exclusion or extension was performed.', '',
        'Evidence: `output/diagnostics/phase_s2f_evaluation_01/` contains assignments, original journals/traces, '
        'results, summaries, replay audit, Event identity receipts and post-execution source/historical verification. '
        'The old S2D experiment remains distinct historical evidence under different simulator semantics. '
        'No controller, simulator, rewards, model or preregistration settings changed; no tuning, training or follow-on study was started.','']
    path=Path('docs/phase_s2f_evaluation_results.md')
    with path.open('x',encoding='utf-8') as stream:
        stream.write('\n'.join(lines))


if __name__=='__main__':
    render_report(analyze())
