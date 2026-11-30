"""Opened seed42 only: fresh-process V2 route/Cheese replay with frozen V1 PPO."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path('output/diagnostics/phase_s2e_mandatory_reward_01')
PARENT=Path('output/diagnostics/phase_s2d_readiness_02/preregistration.json')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2,sort_keys=True,allow_nan=False)


def verify():
    from scripts.phase5_evaluation import verify_hashes
    identity=json.loads((ROOT/'corrected_identity.json').read_text())
    payload=dict(schema=identity['schema'],sources=identity['sources'])
    assert hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()==identity['fingerprint_sha256']
    verify_hashes(identity['sources'])
    assert sha(PARENT)=='bb9e9769b5f026f7bc7258355b3429326618ce0e9a29a9931816a1a1a4882250'
    plan=json.loads(PARENT.read_text())
    verify_hashes({p:h for p,h in plan['frozen_sources'].items()
                   if p not in ('sts2_env/run/run_manager.py','sts2_env/run/reward_objects.py')})
    return plan,identity


def worker(case,arm,mode):
    from scripts.phase5_evaluation import model_load
    from sts2_env.run import events
    from sts2_env.run.run_manager import RunManager
    from sts2_env.core.enums import RoomType
    from sts2_env.gym_env.shop_event_actions import StrategicDispatchRunEnv,ShopEventActionAdapter,guard_seed
    from sts2_env.gym_env.act1_env import Act1Env
    from sts2_env.gym_env.matched_strategy_evaluation import collect,replay,guarded_factory
    from sts2_env.gym_env.matched_strategy_evaluation_v2 import MatchedControllerV2
    from sts2_env.gym_env.hp_curriculum import policy_digest
    assert 'sts2_env.events' not in sys.modules and not events.all_events()
    plan,identity=verify(); model=model_load(plan['agent']); origins=[]

    def factory():
        if case=='route': env,obs=guarded_factory(42)()
        else:
            guard_seed(42); base=StrategicDispatchRunEnv(); base._mgr=RunManager(seed=42)
            env=ShopEventActionAdapter(Act1Env(base)); mgr=base._mgr
            mgr.run_state.current_act.event_ids[:]=['RoomFullOfCheese']; mgr._enter_room(RoomType.EVENT)
            assert env.menu().public['event_id']=='RoomFullOfCheese'
            obs=base._encode_obs()
        origins.append(env.unwrapped._mgr.run_state.seed)
        return env,obs

    cf=lambda:MatchedControllerV2(model,arm)
    stem=ROOT/f'{case}_{arm}'
    if mode=='original':
        trace=collect(factory,cf,bound=96 if case=='route' else 6,diagnostic=True)
        write(str(stem)+'_trace.json',trace)
        assert trace['status'] in ('bounded_prefix','bounded_boss_entry','death','unsupported')
        if case=='cheese':
            assert [r['decision']['command']['action'] for r in trace['records'][:3]]==['event_choice','pick_card','pick_card']
            assert len(trace['records'][2]['after']['public']['deck'])==12
            assert trace['records'][2]['after']['public']['phase']=='MAP_CHOICE'
        result=dict(passed=True,status=trace['status'],steps=len(trace['records']))
    else:
        trace=json.loads(Path(str(stem)+'_trace.json').read_text())
        result=replay(factory,cf,trace,decisions=mode=='decision')
    assert set(origins)<=set((42,191664964)) and origins
    assert policy_digest(model)==plan['agent']['policy_sha256']
    write(str(stem)+'_'+mode+'.json',dict(case=case,arm=arm,mode=mode,result=result,
        cold_process=True,origins=origins,ppo_tensor_unchanged=True,
        simulator=identity['fingerprint_sha256'],runner=MatchedControllerV2.identifier))


def main():
    verify(); receipts=[]
    for case in ('route','cheese'):
        for arm in 'ABCD':
            for mode in ('original','semantic','decision'):
                result=subprocess.run([sys.executable,'-m','scripts.validate_s2e_reward_dispatch',
                    '--worker',case,arm,mode],text=True,capture_output=True)
                if result.returncode:
                    write(ROOT/f'{case}_{arm}_{mode}_failure.json',dict(stdout=result.stdout,stderr=result.stderr))
                    raise RuntimeError(f'Fresh-process V2 validation failure: {case} {arm} {mode}')
                receipts.append(json.loads((ROOT/f'{case}_{arm}_{mode}.json').read_text()))
            print(f'{case} {arm}: {receipts[-3]["result"]}; both fresh-process replays passed',flush=True)
    write(ROOT/'real_ppo_replay_receipts.json',receipts)
    verify()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--worker',nargs=3)
    args=parser.parse_args()
    if args.worker: worker(*args.worker)
    else: main()
