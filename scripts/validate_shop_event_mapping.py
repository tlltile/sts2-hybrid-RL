"""Bounded S2A component validation. No policies, training or full-run panels."""
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
from functools import wraps
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pytest

from scripts.decision_diagnostics import sha, write
from sts2_env.core.rng import INT_MAX_EXCLUSIVE
from sts2_env.events.act1 import RoomFullOfCheese
from sts2_env.gym_env.act1_env import Act1Env
from sts2_env.gym_env.boss_prefix import state_record
from sts2_env.gym_env.decision_diagnostics import digest
from sts2_env.gym_env.run_env import STS2RunEnv
from sts2_env.gym_env.shop_event_actions import ShopEventActionAdapter, StrategicDispatchRunEnv, guard_seed
from sts2_env.run.run_manager import RunManager

ROOT = Path('output/diagnostics/phase_s2a_mapping_01')


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def guarded_checks():
    """Run recorded non-training regressions with runtime origin guards."""
    legacy = list(load('output/diagnostics/phase5b_relic_fix_01/regression_tests.json')['sources'])
    extra = ['tests/test_shop_event_actions.py', 'tests/test_shop_relic_hooks.py',
        'tests/test_merchant_inventory_pricing_and_rolls.py', 'tests/test_events_act1_parity.py',
        'tests/test_events_shared_state_changes_parity.py',
        'tests/test_events_shared_transform_enchant_parity.py',
        'tests/test_events_shared_trade_bridge_reflection_parity.py',
        'tests/test_events_quest_potion_scriptorium_parity.py']
    suites = legacy+extra
    for name in suites:
        source = Path(name).read_text(encoding='utf-8-sig')
        if any(s in source for s in ('.learn(', 'optimizer.step(', 'MaskablePPO(')):
            raise ValueError('Training-capable test excluded from this task: '+name)
        compile(source, name, 'exec')
    constructed, reset_seeds = [], []
    init = RunManager.__init__
    reset = STS2RunEnv.reset
    @wraps(init)
    def checked_init(self, *args, **kwargs):
        seed = kwargs.get('seed', args[0] if args else None)
        guard_seed(seed)
        constructed.append(int(seed))
        return init(self, *args, **kwargs)
    @wraps(reset)
    def checked_reset(self, seed=None, options=None):
        if seed is None:
            raise ValueError('Unseeded native reset forbidden in S2A validation')
        guard_seed(seed)
        guard_seed(int(np.random.default_rng(seed).integers(0, INT_MAX_EXCLUSIVE)))
        reset_seeds.append(int(seed))
        return reset(self, seed=seed, options=options)
    test_dir = str(Path(tempfile.gettempdir()) / 'sts2-s2a-recorded-regressions-01')
    with (ROOT/'regression_tests.log').open('x', encoding='utf-8') as log:
        with redirect_stdout(log), redirect_stderr(log), patch.object(RunManager,'__init__',checked_init), patch.object(STS2RunEnv,'reset',checked_reset):
            status = pytest.main([*suites,'-q','--tb=short','-p','no:cacheprovider',
                '--basetemp',test_dir,'--junitxml='+str(ROOT/'regression_tests.xml')])
    write(ROOT/'regression_receipt.json',dict(at=datetime.now(timezone.utc).isoformat(),
        passed=status==0, exit_code=int(status), suites=suites,
        sources={p:sha(p) for p in suites}, log_sha256=sha(ROOT/'regression_tests.log'),
        native_construction_count=len(constructed), native_seed_set=sorted(set(constructed)),
        external_reset_seed_set=sorted(set(reset_seeds)), runtime_seed_guards=True,
        training_executed=False, full_run_evaluation_panel=False))
    print((ROOT/'regression_tests.log').read_text(encoding='utf-8')[-2200:])
    if status:
        raise ValueError('Regression gate failed; smoke must not run')


def component(kind):
    base=StrategicDispatchRunEnv(max_steps=16)
    base._mgr=RunManager(seed=42,character_id='Ironclad')
    mgr=base._mgr; mgr.run_state.player.gold=10000
    if kind=='shop':
        mgr._enter_shop()
        commands=[dict(action='buy_potion',index=2),dict(action='remove_card'),
                  dict(action='choose',index=0),dict(action='leave_shop')]
    else:
        event=RoomFullOfCheese(); mgr._phase=mgr.PHASE_EVENT
        mgr._event_model=event; mgr._event_started=True
        event.reset_rng_for_run(mgr.run_state); event.before_event_started(mgr.run_state)
        mgr._event_options=event.generate_initial_options(mgr.run_state)
        commands=[dict(action='event_choice',option_id='gorge'),
                  dict(action='pick_card',index=7),dict(action='pick_card',index=0)]
    env=ShopEventActionAdapter(Act1Env(base)); trace=[]
    initial=dict(gold=mgr.run_state.player.gold,deck=len(mgr.run_state.player.deck))
    try:
        for command in commands:
            before=state_record(env)
            options=env.menu()
            item=next(o for o in options.options if o.enabled and
                all(o.native_action.get(k)==v for k,v in command.items()))
            _,reward,done,truncated,info=env.step_option(item.token)
            assert not done and not truncated and reward==0
            trace.append(dict(before=before,after=state_record(env),
                receipt=info['strategic_action_receipt']))
        p=mgr.run_state.player
        assert mgr.phase==mgr.PHASE_MAP_CHOICE
        if kind=='shop':
            assert len(p.held_potions())==1 and len(p.deck)==initial['deck']-1
            assert p.gold==initial['gold']-trace[0]['receipt']['native_action']['price']-75
        else:
            assert len(p.deck)==initial['deck']+2 and p.gold==initial['gold']
        return dict(kind=kind,native_component_seed=42,synthetic_component_setup=True,
            full_run=False,decisions=len(trace),trace=trace,transcript_sha256=digest(trace))
    finally:
        env.close()


def smoke():
    if not load(ROOT/'regression_receipt.json')['passed']:
        raise ValueError('Need passing recorded regression gate before smoke')
    rows=[]
    for kind in ('shop','event'):
        original=component(kind); repeat=component(kind)
        assert original==repeat
        rows.append(dict(original=original,repeat_transcript_sha256=repeat['transcript_sha256'],verified=True))
    write(ROOT/'isolated_smoke.json',dict(at=datetime.now(timezone.utc).isoformat(),
        passed=True,scope='Opened native seed42 isolated component fixtures; no full routes or policies',
        components=rows,native_decisions_including_repeats=sum(2*r['original']['decisions'] for r in rows),
        no_training=True,no_full_run_panel=True,protected_or_allocated_seeds_executed=False))
    print('Two isolated smoke cases and fresh semantic repeats passed;14 native decisions total.')


if __name__=='__main__':
    stage=sys.argv[1] if len(sys.argv)>1 else 'regression'
    if stage=='regression': guarded_checks()
    elif stage=='smoke': smoke()
    else: raise ValueError(stage)
