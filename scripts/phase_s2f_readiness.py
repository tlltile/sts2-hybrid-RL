"""Prepare-only corrected four-arm readiness; never executes proposed origins."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from scripts.validate_s2e_reward_dispatch import sha, write, verify

ROOT = Path('output/diagnostics/phase_s2f_readiness_01')
PROPOSED = tuple(range(920000, 920040))


def worker(case, arm, mode):
    """Fresh-process terminal seed42 or already-open native42 component."""
    from scripts.phase5_evaluation import model_load
    from sts2_env.run import events
    from sts2_env.gym_env.matched_strategy_evaluation import collect, replay, guarded_factory
    from sts2_env.gym_env.matched_strategy_evaluation_v2 import MatchedControllerV2
    from sts2_env.gym_env.hp_curriculum import policy_digest
    assert 'sts2_env.events' not in sys.modules and not events.all_events()
    plan, identity = verify()
    model = model_load(plan['agent'])
    if case == 'terminal':
        factory = guarded_factory(42)
        bound = 2000
    else:
        from tests import test_state_aware_shop_event as fixtures
        from sts2_env.core.enums import RoomType

        def factory():
            if case == 'native_unsupported':
                from tests.test_phase_s2c_event_coverage import fixture
                env = fixture('TheFutureOfPotions', potions=())
            elif case == 'shop':
                env = fixtures.shop_fixture()
                fixtures.offered_card(env, price=10)
            else:
                env = fixtures.fixture(shop=False)
                mgr = env.unwrapped._mgr
                mgr.run_state.current_act.event_ids[:] = ['RoomFullOfCheese']
                mgr._enter_room(RoomType.EVENT)
                if case == 'unsupported':
                    # Existing fail-closed identity fixture, not a claimed native Event.
                    mgr._event_model.event_id = 'UnreviewedFixture'
            return env, fixtures.observation(env)
        bound = 3 if case == 'cheese' else 4
    cf = lambda: MatchedControllerV2(model, arm)
    stem = ROOT / f'{case}_{arm}'
    if mode == 'original':
        with Path(str(stem)+'_journal.jsonl').open('x', encoding='utf-8') as stream:
            def save(row):
                stream.write(json.dumps(row, sort_keys=True)+'\n')
                stream.flush()
            trace = collect(factory, cf, bound=bound, diagnostic=case != 'terminal', on_record=save)
        write(str(stem)+'_trace.json', trace)
        result = dict(passed=trace['status'] != 'native_error', endpoint=trace['status'],
                      steps=len(trace['records']), failure=trace['failure'])
    else:
        trace = json.loads(Path(str(stem)+'_trace.json').read_text())
        try:
            result = replay(factory, cf, trace, decisions=mode == 'decision')
        except Exception as exc:
            result = dict(passed=False, error=repr(exc))
    assert policy_digest(model) == plan['agent']['policy_sha256']
    write(str(stem)+'_'+mode+'.json', dict(case=case, arm=arm, mode=mode, result=result,
        cold_process=True, runner=MatchedControllerV2.identifier,
        simulator=identity['fingerprint_sha256'], ppo_tensor_unchanged=True))


def validate():
    verify()
    ROOT.mkdir(parents=True, exist_ok=False)
    receipts = []
    # Four terminal checks only. No outcome-dependent seed search or replacement.
    cases = [(case, arm) for case in ('terminal', 'shop', 'cheese') for arm in 'ABCD']
    cases += [('unsupported', arm) for arm in 'CD']
    for case, arm in cases:
        for mode in ('original', 'semantic', 'decision'):
            process = subprocess.run([sys.executable, '-m', 'scripts.phase_s2f_readiness',
                '--worker', case, arm, mode], text=True, capture_output=True)
            if process.returncode:
                write(ROOT/f'{case}_{arm}_{mode}_process_failure.json',
                      dict(stdout=process.stdout, stderr=process.stderr))
                raise RuntimeError(f'{case}/{arm}/{mode} worker failed; evidence retained')
            receipts.append(json.loads((ROOT/f'{case}_{arm}_{mode}.json').read_text()))
        print(f'{case} {arm}: '+json.dumps([r['result'] for r in receipts[-3:]]), flush=True)
        if any(not r['result']['passed'] for r in receipts[-3:]):
            write(ROOT/'validation_failure.json', receipts)
            raise RuntimeError('Native/replay gate failed; stop without repairs or new fixtures')
    write(ROOT/'terminal_replay_verification.json', receipts)
    verify()


def seed_gate(output):
    """One output-only novelty pass plus all inherited reserved allocations."""
    from unittest.mock import patch
    import numpy as np
    from scripts import phase_s2d_readiness as parent
    from sts2_env.core.rng import INT_MAX_EXCLUSIVE
    with patch.object(parent, 'PROPOSED', PROPOSED):
        receipt = parent.seed_gate(output)
    ranges = receipt['allocated_ranges'] + [[910000, 910039], [42, 42]]
    allocated = {s for lo, hi in ranges for s in range(lo, hi+1)}
    derived = {int(np.random.default_rng(s).integers(0, INT_MAX_EXCLUSIVE)) for s in allocated}
    targets = set(PROPOSED) | set(receipt['targets_native'])
    collisions = sorted(targets & (allocated | derived))
    receipt.update(schema='s2f-seed-gate-1', allocated_ranges=ranges,
        allocated_native_count=len(derived), allocation_collisions=collisions,
        clean=receipt['clean'] and not collisions,
        note='Includes S2D opened panel and development42 in addition to inherited protected/Phase6/S1 allocations.')
    return receipt


def terminal_gate(receipts):
    """Full native terminal checks in every arm, both fresh-process replay modes."""
    for arm in 'ABCD':
        rows = [r for r in receipts if r['case'] == 'terminal' and r['arm'] == arm]
        if {r['mode'] for r in rows} != {'original', 'semantic', 'decision'}:
            return False
        if any(not r['result']['passed'] or r['result']['endpoint'] not in
               ('boss_clear', 'death', 'timeout', 'unsupported', 'run_failure') for r in rows):
            return False
    return all(r['result']['passed'] for r in receipts)


def integration_summary():
    """Check actual native resource delivery, terminal flags and retained failures."""
    result = dict(terminals={}, cheese={}, shop={}, unsupported={})
    for arm in 'ABCD':
        trace = json.loads((ROOT/f'terminal_{arm}_trace.json').read_text())
        final = trace['final']['public']
        assert trace['boss_entry'] and trace['status'] == 'death'
        assert final['hp'] == 0 and trace['records'][-1]['terminated']
        result['terminals'][arm] = dict(steps=len(trace['records']), endpoint=trace['status'],
            boss_entry=trace['boss_entry'], final_hp=final['hp'], gold=final['gold'],
            deck_size=len(final['deck']), relics=final['relics'], potions=final['potions'],
            shop_purchases=trace['shop_purchases'], event_choices=trace['event_decisions'])
        cheese = json.loads((ROOT/f'cheese_{arm}_trace.json').read_text())
        rows = cheese['records']
        assert [r['decision']['command']['action'] for r in rows] == ['event_choice','pick_card','pick_card']
        assert [r['decision']['command']['index'] for r in rows[1:]] == [6,3]
        assert len(rows[-1]['after']['public']['deck']) == len(rows[0]['before']['public']['deck']) + 2
        assert rows[-1]['after']['public']['phase'] == 'MAP_CHOICE'
        result['cheese'][arm] = dict(indices=[6,3], cards=[r['decision']['command']['card_id'] for r in rows[1:]],
                                    cards_delivered=2, phase='MAP_CHOICE')
        shop = json.loads((ROOT/f'shop_{arm}_trace.json').read_text())
        first = shop['records'][0]
        before, after = first['before']['public'], first['after']['public']
        if arm in 'BD':
            assert first['decision']['command']['action'] == 'buy_card'
            assert after['gold'] == before['gold']-10 and len(after['deck']) == len(before['deck'])+1
        else:
            assert first['decision']['command']['action'] == 'leave_shop'
            assert after['gold'] == before['gold'] and after['deck'] == before['deck']
        result['shop'][arm] = dict(action=first['decision']['command']['action'],
            gold_delta=after['gold']-before['gold'], deck_delta=len(after['deck'])-len(before['deck']))
    for case in ('unsupported', 'native_unsupported'):
        for arm in 'CD':
            trace = json.loads((ROOT/f'{case}_{arm}_trace.json').read_text())
            assert trace['status'] == 'unsupported' and not trace['records'] and not trace['boss_clear']
            result['unsupported'][f'{case}_{arm}'] = dict(endpoint='unsupported', steps=0,
                note='Injected unknown identity' if case=='unsupported' else 'Forced empty-inventory native FutureOfPotions menu; not a reachable-pool claim')
    return result


def preflight(plan_path):
    """Authenticate the new V2 protocol; this function does not construct an env."""
    from scripts.phase5_evaluation import verify_hashes
    from sts2_env.gym_env.matched_strategy_evaluation_v2 import RUNNER_VERSION, REWARD_BRIDGE_VERSION
    plan_path = Path(plan_path)
    plan = json.loads(plan_path.read_text())
    seal = json.loads(plan_path.with_name('preregistration_seal.json').read_text())
    if sha(plan_path) != seal['sha256'] or not plan['go']:
        raise ValueError('Failed preregistration seal/readiness gate')
    if plan['runner'] != RUNNER_VERSION or plan['reward_bridge'] != REWARD_BRIDGE_VERSION:
        raise ValueError('V2 identity mismatch')
    verify_hashes(plan['frozen_sources'])
    verify_hashes({plan['agent']['checkpoint']: plan['agent']['checkpoint_sha256']})
    for name, expected in plan['evidence_hashes'].items():
        if sha(plan_path.parent/name) != expected:
            raise ValueError('Readiness evidence drift: '+name)
    from importlib.metadata import version
    import platform
    for name, expected in plan['versions'].items():
        if (platform.python_version() if name == 'python' else version(name)) != expected:
            raise ValueError('Runtime identity drift: '+name)
    gate = json.loads(plan_path.with_name('seed_gate.json').read_text())
    if not gate['clean'] or gate['targets_external'] != plan['seeds'] or gate['targets_native'] != plan['native_seeds']:
        raise ValueError('Seed gate mismatch')
    verify_hashes(gate['census'])
    previous = {Path(p).as_posix() for p in gate['census']}
    current = {p.as_posix() for p in Path('output').rglob('*') if p.is_file()}
    allowed = {(plan_path.parent/n).as_posix() for n in
               (*plan['evidence_hashes'], 'preregistration.json', 'preregistration_seal.json')}
    if current - previous != allowed:
        raise ValueError('Unreviewed post-gate output artifacts; new gate/seal required')
    return plan


def execute_registered(plan_path, output, *, authorized=False):
    """V2 only, retained fixed assignments. No CLI exposes cohort execution."""
    if not authorized:
        raise ValueError('Separate explicit evaluation authorization required')
    from scripts.phase5_evaluation import model_load
    from sts2_env.gym_env.matched_strategy_evaluation import collect, replay, guarded_factory, summarize
    from sts2_env.gym_env.matched_strategy_evaluation_v2 import MatchedControllerV2
    plan = preflight(plan_path)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    pairs = [(s, a) for s in plan['seeds'] for a in 'ABCD']
    rows = [dict(seed=s, arm=a, diagnostic=False, status='not_executed_error_pause',
                 boss_clear=False, boss_entry=False) for s, a in pairs]
    write(output/'assignments.json', dict(plan_sha256=sha(plan_path), assignments=pairs))
    pause = False
    active_index = 0
    try:
        model = model_load(plan['agent'])
        for index, (seed, arm) in enumerate(pairs):
            active_index = index
            cf = lambda arm=arm: MatchedControllerV2(model, arm)
            factory = guarded_factory(seed, max_steps=plan['settings']['max_steps'],
                                      max_combat_turns=plan['settings']['max_combat_turns'])
            with (output/f'{seed}_{arm}_journal.jsonl').open('x', encoding='utf-8') as stream:
                def save(record):
                    stream.write(json.dumps(record, sort_keys=True)+'\n'); stream.flush()
                trace = collect(factory, cf, bound=plan['settings']['max_steps'], on_record=save)
            write(output/f'{seed}_{arm}_trace.json', trace)
            row = dict(seed=seed, arm=arm, **{k:v for k,v in trace.items() if k != 'records'})
            rows[index] = row
            row['replays'] = []
            for decisions in (False, True):
                try:
                    proof = replay(factory, cf, trace, decisions=decisions)
                except Exception as exc:
                    proof = dict(passed=False, mode='decision' if decisions else 'semantic', error=repr(exc))
                row['replays'].append(proof)
            if not all(p['passed'] for p in row['replays']):
                row.update(native_boss_clear=row['boss_clear'], boss_clear=False, status='replay_error')
            pause = trace['status'] == 'native_error' or row['status'] == 'replay_error'
            write(output/f'{seed}_{arm}_result.json', row)
            if pause:
                break
        from sts2_env.gym_env.hp_curriculum import policy_digest
        if policy_digest(model) != plan['agent']['policy_sha256']:
            raise ValueError('Frozen PPO tensor identity changed')
    except Exception as exc:
        pause = True
        write(output/'infrastructure_failure.json', dict(error=repr(exc)))
        # Keep every assignment, including a load/reset/storage failure before a trace.
        failed = rows[active_index]
        failed.update(native_boss_clear=failed['boss_clear'], boss_clear=False,
                      status='native_error', infrastructure_error=repr(exc))
    finally:
        write(output/'results.json', rows)
        write(output/'summary.json', dict(paused=pause, arms=summarize(plan['seeds'], rows)))


def prepare():
    """Seal after validation/tests. No candidate-origin reset or model inference."""
    from datetime import datetime, timezone
    from scripts import phase_s2d_readiness as parent
    from scripts.phase5_evaluation import verify_hashes
    from sts2_env.gym_env.matched_strategy_evaluation_v2 import RUNNER_VERSION, REWARD_BRIDGE_VERSION
    old, identity = verify()
    receipts = json.loads((ROOT/'terminal_replay_verification.json').read_text())
    for arm in 'CD':
        for mode in ('original', 'semantic', 'decision'):
            receipts.append(json.loads((ROOT/f'native_unsupported_{arm}_{mode}.json').read_text()))
    write(ROOT/'replay_readiness.json', receipts)
    write(ROOT/'integration_summary.json', integration_summary())
    gate = seed_gate(ROOT)
    write(ROOT/'seed_gate.json', gate)
    import xml.etree.ElementTree as ET
    test_ok = all(int(s.get('failures', 0)) == int(s.get('errors', 0)) == 0
        for name in ('focused_tests.xml', 'readiness_tests_final.xml')
        for s in ET.parse(ROOT/name).getroot().iter('testsuite'))
    frozen = parent.freeze_sources()
    for path in ('scripts/phase_s2f_readiness.py', 'tests/test_phase_s2f_readiness.py',
                 'tests/test_semantic_card_reward_bridge.py', 'scripts/validate_s2e_reward_dispatch.py'):
        frozen[path] = sha(path)
    verify_hashes(frozen)
    names = [p.name for p in ROOT.iterdir() if p.is_file()]
    plan = {k:old[k] for k in ('arms','agent','versions','settings','primary','success',
                               'endpoints','secondary','analysis')}
    plan.update(schema='s2f-four-arm-preregistration-1', at=datetime.now(timezone.utc).isoformat(),
        evaluation_executed=False, execution_authorized=False,
        go=bool(gate['clean'] and terminal_gate(receipts) and test_ok),
        seeds=list(PROPOSED), native_seeds=gate['targets_native'], assigned_per_arm=40,
        execution_order='Ascending external seed, then A/B/C/D; exactly 160 assigned attempts.',
        runner=RUNNER_VERSION, reward_bridge=REWARD_BRIDGE_VERSION,
        controller_factory='sts2_env.gym_env.matched_strategy_evaluation_v2.MatchedControllerV2',
        execution_entrypoint='scripts.phase_s2f_readiness.execute_registered; authorized=False by default; no execution CLI',
        native_skip_contract=identity['native_skip_contract'], simulator=identity,
        frozen_sources=frozen, parent_s2d_seal=sha(parent.ROOT.parent/'phase_s2d_readiness_02/preregistration.json'),
        accounting='All 160 assignments retained. Every non-verified-clear, including unsupported, error, timeout and unstarted pause rows, counts zero; no omission, replacement or automatic retry.',
        pause_rules='First native/reset/infrastructure or replay error pauses the batch. Attempt both replay modes once on every available trace, including failures. Preserve raw native clear on replay failure. Unstarted rows remain in denominator. Separately authorized same-manifest resume only.',
        replay='Fresh environment/reset semantic-token replay and decision replay for every executed trace, including endpoint. No save-state substitution. Terminal development proofs used fresh Python processes.',
        acceptance='Technical gates only: exact corrected identity/PPO, V2 all arms, focused tests, terminal development and component replay agreement, clean external/native seed gate. No minimum development or cohort clear count.',
        limitations='Four terminal runs share opened development42 and are engineering checks, not performance estimates or exhaustive Event coverage. Existing unsupported states retained. No evaluation executed.',
        evidence_hashes={n:sha(ROOT/n) for n in sorted(names)})
    write(ROOT/'preregistration.json', plan)
    write(ROOT/'preregistration_seal.json', dict(sha256=sha(ROOT/'preregistration.json'), go=plan['go'],
        evaluation_executed=False, proposed_origins_executed=[]))
    preflight(ROOT/'preregistration.json') if plan['go'] else None
    print(json.dumps(dict(go=plan['go'], seed_gate_clean=gate['clean'],
        seal=sha(ROOT/'preregistration.json'), blockers=gate['artifact_blockers'],
        issues=gate['verification_issues'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', nargs=3)
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    if args.worker:
        worker(*args.worker)
    elif args.prepare:
        prepare()
    else:
        validate()
