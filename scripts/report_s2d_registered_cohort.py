"""Read-only original-trajectory summaries for the sealed S2D evaluation."""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import statistics

from scripts.phase_s2d_readiness import write
from sts2_env.gym_env.action_space import is_potion_action, action_to_potion_and_target
from sts2_env.gym_env.run_env import _LAYOUT

ROOT=Path('output/diagnostics/phase_s2d_evaluation_01')


def distribution(values):
    return dict(n=len(values),mean=statistics.mean(values) if values else None,
                median=statistics.median(values) if values else None,
                minimum=min(values) if values else None,maximum=max(values) if values else None)


def unsupported_key(row):
    failure=row.get('failure') or {}
    message=failure.get('message','')
    prefix='Unsupported Event/public menu: '
    if message.startswith(prefix):
        public=json.loads(message[len(prefix):])
        return 'event='+str(public['event_id'])+'; options='+','.join(a.get('option_id','') for a in public['actions'])
    return message or failure.get('exception','unknown')


def analyze(root=ROOT):
    root=Path(root)
    rows=json.loads((root/'results.json').read_text())
    basic=json.loads((root/'summary.json').read_text())
    audits=json.loads((root/'replay_audit.json').read_text())
    assigned=json.loads((root/'assignments.json').read_text())['assignments']
    assert [[r['seed'],r['arm']] for r in rows]==assigned
    by_pair={(r['seed'],r['arm']):r for r in rows}
    seeds=list(dict.fromkeys(s for s,a in assigned))
    paired={}
    for left,right in (('D','A'),('B','A'),('C','A'),('D','B'),('D','C'),('B','C')):
        counts=Counter((by_pair[s,left]['boss_clear'],by_pair[s,right]['boss_clear']) for s in seeds)
        paired[left+'-'+right]=dict(assigned_pairs=len(seeds),both_clear=counts[True,True],
            left_only_clear=counts[True,False],right_only_clear=counts[False,True],
            neither_clear=counts[False,False],
            clear_rate_difference=(counts[True,False]-counts[False,True])/len(seeds))
    arms={}
    for arm in 'ABCD':
        selected=[r for r in rows if r['arm']==arm]
        numeric={k:[] for k in ('final_hp','final_max_hp','final_gold','final_floor','final_deck_size',
            'final_upgraded_cards','final_curses','final_relic_count','final_held_potions',
            'boss_entry_hp','boss_entry_gold','completed_steps')}
        decks=Counter(); relics=Counter(); potions=Counter(); potion_uses=Counter()
        purchases=Counter(); events=Counter(); unsupported=Counter()
        gold=dict(shop_advertised_prices=0,shop_net_outflow=0,event_net_outflow=0,
                  all_recorded_step_outflows=0,all_recorded_step_inflows=0,missing_shop_prices=0)
        for row in selected:
            if row['status']=='unsupported': unsupported[unsupported_key(row)]+=1
            final=row.get('final')
            if final:
                public=final['public']
                for key,source in (('final_hp','hp'),('final_max_hp','max_hp'),('final_gold','gold'),('final_floor','floor')):
                    numeric[key].append(public[source])
                deck=public['deck']; owned=public['relics']; held=[p for p in public['potions'] if p]
                numeric['final_deck_size'].append(len(deck))
                numeric['final_upgraded_cards'].append(sum(c['upgraded'] for c in deck))
                numeric['final_curses'].append(sum(c['type']=='CURSE' for c in deck))
                numeric['final_relic_count'].append(len(owned)); numeric['final_held_potions'].append(len(held))
                decks.update(c['id'] for c in deck); relics.update(owned); potions.update(held)
            entry=row.get('boss_entry_state')
            if entry:
                numeric['boss_entry_hp'].append(entry['public']['hp'])
                numeric['boss_entry_gold'].append(entry['public']['gold'])
            path=root/f'{row["seed"]}_{arm}_trace.json'
            if not path.exists(): continue  # Explicit unstarted assignment, not omitted from denominator.
            trace=json.loads(path.read_text())
            numeric['completed_steps'].append(len(trace['records']))
            for record in trace['records']:
                before=record['before']['public']; after=record['after']['public']
                loss=before['gold']-after['gold']
                gold['all_recorded_step_outflows']+=max(0,loss)
                gold['all_recorded_step_inflows']+=max(0,-loss)
                decision=record['decision']; command=decision['command']
                if decision['kind']=='token':
                    kind=command['action']
                    if kind.startswith('buy_') or kind=='remove_card':
                        purchases[kind]+=1
                        if 'price' in command: gold['shop_advertised_prices']+=command['price']
                        else: gold['missing_shop_prices']+=1
                        gold['shop_net_outflow']+=loss
                    if kind=='event_choice':
                        events[command['option_id']]+=1
                        gold['event_net_outflow']+=loss
                else:
                    combat=record['before'].get('combat')
                    if combat and combat['choice'] is None:
                        local=max(0,min(int(command)-_LAYOUT.combat_start,_LAYOUT.combat_size-1))
                        if is_potion_action(local):
                            slot,_=action_to_potion_and_target(local)
                            if slot is not None and slot<len(before['potions']) and before['potions'][slot]:
                                potion_uses[before['potions'][slot]]+=1
        replay_counts={mode:dict(attempted=sum(a['arm']==arm and a['mode']==mode for a in audits),
            passed=sum(a['arm']==arm and a['mode']==mode and a['passed'] for a in audits))
            for mode in ('semantic','decision')}
        arms[arm]=dict(**basic[arm],executed=sum(r['status']!='not_executed_error_pause' for r in selected),
            distributions={k:distribution(v) for k,v in numeric.items()},shop_purchases=dict(purchases),
            gold=gold,event_options=dict(events),unsupported_reasons=dict(unsupported),
            final_deck_card_counts=dict(decks),final_relic_occurrences=dict(relics),
            final_potion_counts=dict(potions),potion_uses=dict(potion_uses),replay=replay_counts)
    result=dict(assigned=len(assigned),executed=sum(a['executed'] for a in arms.values()),
        all_assigned_executed=all(r['status']!='not_executed_error_pause' for r in rows),
        arms=arms,paired=paired,
        infrastructure_outcomes=[dict(seed=r['seed'],arm=r['arm'],status=r['status'],
            failure=r.get('failure'),replay_error=r.get('replay_error')) for r in rows
            if r['status'] in ('native_error','replay_error')],
        notes=['Statistics use original trajectories only; replay copies never add observations.',
            'Every arm denominator remains all assigned seeds, including errors/unstarted assignments.',
            'Final resource/build distributions describe observed endpoints and are conditional on differing run lengths.',
            'Gold outflows are observed completed-step changes; advertised shop prices are separately reported.',
            'Potion-use counts decode completed legal combat actions, not inferred inventory disappearance.'])
    write(root/'extended_summary.json',result)
    print(json.dumps({k:result[k] for k in ('assigned','executed','all_assigned_executed','infrastructure_outcomes')},indent=2))
    return result


if __name__=='__main__':
    analyze()
