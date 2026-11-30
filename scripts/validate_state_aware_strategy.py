"""Non-overwriting S2B regression receipts and bounded opened-fixture smokes."""
from contextlib import redirect_stdout,redirect_stderr
from datetime import datetime,timezone
from functools import wraps
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pytest
from scripts.decision_diagnostics import sha
from sts2_env.core.rng import INT_MAX_EXCLUSIVE
from sts2_env.events.act1 import BrainLeech,RoomFullOfCheese,TeaMaster
from sts2_env.gym_env.boss_prefix import NativeCollector,state_record
from sts2_env.gym_env.run_env import STS2RunEnv
from sts2_env.gym_env.shop_event_actions import make_shop_event_env,guard_seed
from sts2_env.gym_env.state_aware_shop_event import StateAwareShopEventController,CONFIG_PATH
from sts2_env.gym_env.strategic_replay import take_recorded,replay_records
from sts2_env.run.run_manager import RunManager

ROOT=Path('output/diagnostics/phase_s2b_strategy_01')


def write(name,value):
    with (ROOT/name).open('x',encoding='utf-8') as f: json.dump(value,f,indent=2,sort_keys=True,allow_nan=False)


def regression():
    suites=json.loads(Path('output/diagnostics/phase_s2a_mapping_01/regression_receipt.json').read_text())['suites']
    suites=suites+['tests/test_state_aware_shop_event.py']
    for name in suites:
        source=Path(name).read_text(encoding='utf-8-sig')
        if any(s in source for s in ('.learn(', 'optimizer.step(', 'MaskablePPO(')):
            raise ValueError('Training-capable suite: '+name)
    constructed=[]; resets=[]; init=RunManager.__init__; reset=STS2RunEnv.reset
    @wraps(init)
    def checked_init(self,*args,**kwargs):
        seed=kwargs.get('seed',args[0] if args else None); guard_seed(seed); constructed.append(int(seed))
        return init(self,*args,**kwargs)
    @wraps(reset)
    def checked_reset(self,seed=None,options=None):
        guard_seed(seed); guard_seed(int(np.random.default_rng(seed).integers(0,INT_MAX_EXCLUSIVE))); resets.append(int(seed))
        return reset(self,seed=seed,options=options)
    with (ROOT/'regression_tests.log').open('x',encoding='utf-8') as log:
        with redirect_stdout(log),redirect_stderr(log),patch.object(RunManager,'__init__',checked_init),patch.object(STS2RunEnv,'reset',checked_reset):
            status=pytest.main([*suites,'-q','--tb=short','-p','no:cacheprovider',
                '--basetemp',tempfile.mkdtemp(prefix='sts2-s2b-'),
                '--junitxml='+str(ROOT/'regression_tests.xml')])
    write('regression_receipt.json',dict(at=datetime.now(timezone.utc).isoformat(),passed=status==0,
        exit_code=int(status),suites=suites,sources={p:sha(p) for p in suites},
        native_construction_count=len(constructed),native_seed_set=sorted(set(constructed)),
        external_reset_seed_set=sorted(set(resets)),runtime_seed_guards=True,
        no_training=True,no_full_run_evaluation=True,log_sha256=sha(ROOT/'regression_tests.log')))
    print((ROOT/'regression_tests.log').read_text()[-2400:])
    if status: raise RuntimeError('Regression gate failed; no smoke')


def fixtures():
    spec=importlib.util.spec_from_file_location('s2b_fixtures','tests/test_state_aware_shop_event.py')
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def load_frozen_model():
    from scripts.phase5_evaluation import model_load
    manifest=json.loads(Path('output/diagnostics/phase5_corrected_generalization_04/preregistration.json').read_text())
    return model_load(manifest['agent'])


def smoke():
    if not json.loads((ROOT/'regression_receipt.json').read_text())['passed']: raise ValueError('Regression gate')
    from sts2_env.gym_env.hp_curriculum import policy_digest
    t=fixtures(); model=load_frozen_model(); tensor_before=policy_digest(model)
    frozen=lambda:StateAwareShopEventController(model)
    cases=[]
    def shop():
        env=t.shop_fixture(); t.offered_card(env,price=100)
        inv=env.unwrapped._mgr._shop_inventory
        inv.relics[0].relic_id='ANCHOR'; inv.relics[0].price=50
        inv.potions[0].potion_id='BlockPotion'; inv.potions[0].price=10
        inv.removal_used=False
        env.unwrapped._mgr.run_state.player.deck.append(t.create_card(t.CardId.CLUMSY))
        return env,t.observation(env)
    factories={'shop':shop}
    for event in (BrainLeech,RoomFullOfCheese,TeaMaster):
        def factory(event=event):
            env=t.event_fixture(event()); return env,t.observation(env)
        factories[event.event_id]=factory
    # Explicit bounded short route on an already-open external origin42.
    def route():
        env=make_shop_event_env(max_steps=2000); obs,_=env.reset(seed=42); return env,obs
    factories['short_route_42']=route
    for name,factory in factories.items():
        env,obs=factory(); c=frozen(); baseline=NativeCollector(model); rows=[]; delegated=0
        initial=state_record(env)
        try:
            cap=24 if name.startswith('short_route') else 16
            for _ in range(cap):
                mgr=env.unwrapped._mgr
                if not name.startswith('short_route') and mgr.phase==mgr.PHASE_MAP_CHOICE: break
                d=c.choose(env,obs)
                if isinstance(d.action,int):
                    assert (d.action,d.source)==baseline.choose(env,obs); delegated+=1
                result,row=take_recorded(env,c,obs,d); rows.append(row); obs=result[0]
                if result[2] or result[3]: break
            if not name.startswith('short_route'): assert mgr.phase==mgr.PHASE_MAP_CHOICE
            final=state_record(env)
            if name=='shop':
                p=mgr.run_state.player
                purchases=[r['decision']['command'] for r in rows if r['decision']['kind']=='token'
                           and r['decision']['command']['action'] in ('buy_card','buy_relic','buy_potion','remove_card')]
                assert p.gold==10000-sum(a['price'] for a in purchases)
                assert 'ANCHOR' in p.relics and len(p.held_potions())==1
                assert all(card.card_id!=t.CardId.CLUMSY for card in p.deck)
        finally: env.close()
        replays=[replay_records(factory,frozen,rows,decisions=mode) for mode in (False,True)]
        cases.append(dict(name=name,initial=initial,final=final,records=rows,replays=replays,
            bounded_cap=cap,delegated_decisions=delegated,full_run=False,synthetic_setup=name!='short_route_42'))
    tensor_after=policy_digest(model)
    assert tensor_after==tensor_before
    write('bounded_smoke.json',dict(passed=True,cases=cases,external_route_seed=42,component_native_seed=42,
        native_decisions=sum(3*len(c['records']) for c in cases),no_training=True,no_full_evaluation=True,
        frozen_checkpoint_sha256=sha('output/hp_matched_v1_20261030/curriculum_seed1/final_model.zip'),
        frozen_tensor_before=tensor_before,frozen_tensor_after=tensor_after,
        controller_config_sha256=sha(CONFIG_PATH)))
    print([(c['name'],len(c['records']),c['delegated_decisions']) for c in cases])


if __name__=='__main__':
    {'regression':regression,'smoke':smoke}[sys.argv[1]]()
