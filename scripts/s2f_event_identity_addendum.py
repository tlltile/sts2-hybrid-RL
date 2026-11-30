"""Authenticate omitted SelfHelpBook menu labels offline; no native execution."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from scripts.validate_s2e_reward_dispatch import sha, write
from sts2_env.gym_env.shop_event_actions import _hash

ROOT = Path('output/diagnostics/phase_s2f_evaluation_01')
PLAN = Path('output/diagnostics/phase_s2f_readiness_01/preregistration.json')


def main():
    plan=json.loads(PLAN.read_text())
    assert sha(PLAN)=='b2b6fe45cdbc6d08a08e19ee0dc2c1e5aa208a4ea35490ef085f8f9af796fbce'
    source='sts2_env/events/shared.py'
    assert sha(source)==plan['frozen_sources'][source]
    # Literal public labels/descriptions/order from sealed SelfHelpBook's
    # generate_initial_options. Disabled flags follow the recorded enabled list.
    metadata=(('read_back','Read the Back','Enchant an Attack with Sharp +2'),
              ('read_passage','Read a Passage','Enchant a Skill with Nimble +2'),
              ('read_entire','Read Entire Book','Enchant a Power with Swift +2'))
    receipts=json.loads((ROOT/'event_identity_receipts.json').read_text())
    proofs=[]
    names={a:Counter() for a in 'ABCD'}; options={a:Counter() for a in 'ABCD'}
    for receipt in receipts:
        event=receipt['event_id']
        if event is None:
            assert receipt['command']['option_id']=='read_back'
            path=ROOT/f'{receipt["seed"]}_{receipt["arm"]}_trace.json'
            record=json.loads(path.read_text())['records'][receipt['step']]
            before=record['before']; p=before['public']
            enabled={a['option_id'] for a in p['available_actions'] if a['action']=='event_choice'}
            public=dict(phase=p['phase'], step=receipt['step'], hp=p['hp'], max_hp=p['max_hp'],
                gold=p['gold'], deck=p['deck'], relics=p['relics'], potions=p['potions'],
                potion_capacity=before['potion_capacity'], actions=p['available_actions'], event_id='SelfHelpBook',
                event_options=[dict(option_id=key,label=label,description=desc,enabled=key in enabled)
                               for key,label,desc in metadata])
            matches=[]
            for removable in (True,False):
                candidate=dict(public,can_remove_potions=removable)
                if _hash(candidate)==receipt['context_sha256']:
                    matches.append(candidate)
            assert len(matches)==1, 'Do not infer a name without exact menu authentication'
            event='SelfHelpBook'
            proofs.append(dict(seed=receipt['seed'],arm=receipt['arm'],step=receipt['step'],
                event_id=event,command=receipt['command'],public_menu=matches[0],
                context_sha256=receipt['context_sha256'],trace_sha256=sha(path)))
        names[receipt['arm']][event]+=1
        options[receipt['arm']][event+':'+receipt['command']['option_id']]+=1
    assert len(proofs)==20 and len(receipts)==444
    write(ROOT/'event_identity_addendum.json',dict(resolved_additional=20,authenticated_total=444,unresolved=0,
        original_receipts_sha256=sha(ROOT/'event_identity_receipts.json'),native_source_sha256=sha(source),
        addendum_script_sha256=sha(__file__),uses_no_environment=True,proofs=proofs,
        complete_event_names={a:dict(v) for a,v in names.items()},
        complete_event_options={a:dict(v) for a,v in options.items()}))
    print('All444 native Event decisions authenticated; no origins executed.')


if __name__=='__main__':
    main()
