"""Validation only: opened seed42, bounded prefixes/components, fresh-process replays."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path('output/diagnostics/phase_s2e_corrected_integration_01')
PARENT=Path('output/diagnostics/phase_s2d_readiness_02/preregistration.json')
IDENTITY=Path('output/diagnostics/phase_s2e_event_bootstrap_01/corrected_simulator_identity.json')
CASES=[('route',a) for a in 'ABCD']+[(name,a) for name in ('brain','tea','cheese','future','dense') for a in 'AD']+[
    ('interrupted','D'),('empty','D')]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2,sort_keys=True,allow_nan=False)


def verify():
    from scripts.phase5_evaluation import verify_hashes
    identity=json.loads(IDENTITY.read_text())
    payload=dict(schema=identity['schema'],sources=identity['sources'])
    fingerprint=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert fingerprint==identity['fingerprint_sha256']=='f14782c17de3140cf1335c942b0bd5e5686bf27350df3f52ffe3979d5cf6bc66'
    verify_hashes(identity['sources'])
    assert sha(PARENT)=='bb9e9769b5f026f7bc7258355b3429326618ce0e9a29a9931816a1a1a4882250'
    plan=json.loads(PARENT.read_text())
    verify_hashes({p:h for p,h in plan['frozen_sources'].items() if p!='sts2_env/run/run_manager.py'})
    verify_hashes({plan['agent']['checkpoint']:plan['agent']['checkpoint_sha256']})
    return plan,dict(corrected_simulator=fingerprint,unchanged_frozen_inputs=143,
        checkpoint_archive_sha256=plan['agent']['checkpoint_sha256'],
        checkpoint_policy_sha256=plan['agent']['policy_sha256'],validation_source_sha256=sha(__file__))


def worker(case,arm,mode,root):
    from scripts.phase5_evaluation import model_load
    from sts2_env.run import events
    from sts2_env.run.run_manager import RunManager
    from sts2_env.gym_env.matched_strategy_evaluation import MatchedController,collect,replay,guarded_factory
    from sts2_env.gym_env.shop_event_actions import ShopEventActionAdapter,StrategicDispatchRunEnv,guard_seed
    from sts2_env.gym_env.act1_env import Act1Env
    from sts2_env.gym_env.hp_curriculum import policy_digest
    from sts2_env.core.enums import RoomType
    from sts2_env.potions.base import create_potion
    assert 'sts2_env.events' not in sys.modules and not events.all_events()
    plan,identity=verify()
    model=model_load(plan['agent'])
    assert 'sts2_env.events' not in sys.modules
    observed=[]; origins=[]; factory_states=[]

    def factory():
        if case=='route':
            env,obs=guarded_factory(42)()
        else:
            guard_seed(42)
            base=StrategicDispatchRunEnv(); base._mgr=RunManager(seed=42,character_id='Ironclad')
            env=ShopEventActionAdapter(Act1Env(base)); mgr=base._mgr; p=mgr.run_state.player
            assert len(mgr.run_state.current_act.event_ids)==31
            assert all(events.get_event(x) is not None for x in mgr.run_state.current_act.event_ids)
            p.gold=200; p.current_hp=1 if case=='dense' else 60
            for name in (('DexterityPotion','DexterityPotion') if case=='future' else ('FirePotion',)):
                p.add_potion(create_potion(name))
            names=dict(brain='BrainLeech',tea='TeaMaster',cheese='RoomFullOfCheese',
                       future='TheFutureOfPotions',dense='DenseVegetation',interrupted='DenseVegetation')
            mgr.run_state.current_act.event_ids[:]=[] if case=='empty' else [names[case]]
            mgr._enter_room(RoomType.EVENT)
            if case=='interrupted':
                option=next(o for o in env.menu().options if o.native_action.get('option_id')=='trudge_on')
                env.step_option(option.token)
                p.current_hp=1  # Explicit interrupted-resource fixture, not an outcome claim.
            obs=base._encode_obs()
        origins.append(env.unwrapped._mgr.run_state.seed)
        if case!='route': factory_states.append(env.menu().public)
        return env,obs

    class ObservedController(MatchedController):
        def choose(self,env,obs):
            mgr=env.unwrapped._mgr
            if mgr.get_combat_state() is None and mgr.phase==mgr.PHASE_EVENT:
                observed.append(env.menu().public)
            return super().choose(env,obs)

    controller=lambda:ObservedController(model,arm)
    stem=root/f'{case}_{arm}'
    bound=96 if case=='route' else 12 if case=='dense' else 2 if case in ('interrupted','empty') else 10
    if mode=='original':
        trace=collect(factory,controller,bound=bound,diagnostic=True)
        write(str(stem)+'_trace.json',trace)
        result=dict(passed=trace['status']!='native_error',endpoint=trace['status'],steps=len(trace['records']))
    else:
        trace=json.loads(Path(str(stem)+'_trace.json').read_text())
        try:
            result=replay(factory,controller,trace,decisions=mode=='decision')
        except Exception as exc:
            result=dict(passed=False,mode=mode,error=repr(exc))
    assert origins and set(origins)<=set((42,191664964))
    assert policy_digest(model)==plan['agent']['policy_sha256']
    receipt=dict(case=case,arm=arm,mode=mode,result=result,identity=identity,
        fresh_python_process=True,event_package_absent_before_first_factory=True,
        registry_count_after=len(events.all_events()),native_origins=origins,
        initial_component_public=factory_states,observed_event_menus=observed,
        active_ppo_unchanged=True)
    write(str(stem)+'_'+mode+'.json',receipt)


def main(root):
    root=Path(root); root.mkdir(parents=True,exist_ok=False)
    _,identity=verify(); write(root/'preflight.json',identity)
    receipts=[]
    for case,arm in CASES:
        for mode in ('original','semantic','decision'):
            command=[sys.executable,'-m','scripts.validate_s2e_corrected_integration',
                     '--worker',case,arm,mode,'--output',str(root)]
            process=subprocess.run(command,text=True,capture_output=True)
            if process.returncode:
                write(root/f'{case}_{arm}_{mode}_process_failure.json',dict(returncode=process.returncode,
                    stdout=process.stdout,stderr=process.stderr))
                raise RuntimeError(f'Fresh-process validation failure: {case} {arm} {mode}')
            receipts.append(json.loads((root/f'{case}_{arm}_{mode}.json').read_text()))
        original=receipts[-3]
        trace=json.loads((root/f'{case}_{arm}_trace.json').read_text())
        named=sorted({m['event_id'] for m in original['observed_event_menus'] if m['event_id']})
        print(f'{case} {arm}: {trace["status"]}, {len(trace["records"])} steps, named={named}, '
              f'semantic={receipts[-2]["result"]["passed"]}, decision={receipts[-1]["result"]["passed"]}',flush=True)
    write(root/'process_receipts.json',receipts)
    verify()
    print('All bounded processes finished; production source identities remain unchanged.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT)
    parser.add_argument('--worker',nargs=3,metavar=('CASE','ARM','MODE'))
    args=parser.parse_args()
    if args.worker: worker(*args.worker,args.output)
    else: main(args.output)
