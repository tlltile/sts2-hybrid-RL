"""Launch the sealed S2D cohort unchanged, adding preflight/per-mode audit receipts."""
from __future__ import annotations

import importlib.metadata
import json
import logging
from pathlib import Path
import platform
from unittest.mock import patch

import numpy as np

from scripts import phase_s2d_readiness as registered
from sts2_env.core.rng import INT_MAX_EXCLUSIVE
from sts2_env.gym_env.hp_curriculum import policy_digest
from sts2_env.gym_env.matched_strategy_evaluation import ARMS, MatchedController, guarded_factory
from sts2_env.gym_env.shop_event_actions import guard_seed

PLAN = Path('output/diagnostics/phase_s2d_readiness_02/preregistration.json')
OUTPUT = Path('output/diagnostics/phase_s2d_evaluation_01')
EXPECTED_SEAL = 'bb9e9769b5f026f7bc7258355b3429326618ce0e9a29a9931816a1a1a4882250'


def preflight(plan_path=PLAN):
    plan_path = Path(plan_path)
    plan = json.loads(plan_path.read_text())
    seal = json.loads(plan_path.with_name('preregistration_seal.json').read_text())
    assert registered.sha(plan_path) == seal['sha256'] == EXPECTED_SEAL
    assert plan['go'] and plan['seeds'] == list(range(910000,910040))
    assert plan['arms'] == {a:dict(improved_shop=s,improved_event=e) for a,(s,e) in ARMS.items()}
    registered.historical.verify_hashes(plan['frozen_sources'])
    registered.historical.verify_hashes({plan['agent']['checkpoint']:plan['agent']['checkpoint_sha256']})
    assert platform.python_version() == plan['versions']['python']
    for package, version in plan['versions'].items():
        if package != 'python': assert importlib.metadata.version(package) == version
    for name in ('seed_gate','replay_readiness'):
        assert registered.sha(plan_path.with_name(name+'.json')) == plan[name+'_sha256']
    gate = json.loads(plan_path.with_name('seed_gate.json').read_text())
    assert gate['clean'] and not gate['artifact_blockers'] and not gate['verification_issues']
    derived = [int(np.random.default_rng(s).integers(0,INT_MAX_EXCLUSIVE)) for s in plan['seeds']]
    assert derived == plan['native_seeds'] == gate['targets_native']
    assert gate['targets_external'] == plan['seeds'] and len(set(plan['seeds']+derived)) == 80
    for seed in plan['seeds']+derived: guard_seed(seed)
    # Incremental seed gate: authenticate the complete old artifact census and
    # require that the only additions are the sealed, never-executed readiness
    # plans and development42 proof files. No repeated historical metadata scan.
    registered.historical.verify_hashes(gate['census'])
    previous = {Path(p).as_posix() for p in gate['census']}
    current = {p.as_posix() for p in Path('output').rglob('*') if p.is_file()}
    common = {'preregistration.json','preregistration_seal.json','seed_gate.json','replay_readiness.json'}
    allowed = {f'output/diagnostics/phase_s2d_readiness_02/{n}' for n in common}
    allowed |= {f'output/diagnostics/phase_s2d_readiness_01/{n}' for n in common | {f'dev42_{a}_trace.json' for a in ARMS}}
    assert current-previous == allowed, 'Unreviewed post-gate artifacts or prior cohort execution'
    parent = Path(plan['evidence_directory'])
    assert registered.sha(parent/'preregistration.json') == plan['parent_plan_sha256']
    proof = json.loads(plan_path.with_name('replay_readiness.json').read_text())
    for arm, item in proof.items():
        assert registered.sha(parent/f'dev42_{arm}_trace.json') == item['trace_sha256']
    assert registered.replay_gate(proof)
    return plan, dict(plan_sha256=EXPECTED_SEAL, frozen_sources_verified=len(plan['frozen_sources']),
        historical_artifacts_unchanged=len(previous), authenticated_readiness_additions=len(allowed),
        seed_gate_clean=True, proposed_origins_executed_before_launch=[],
        checkpoint_archive_sha256=plan['agent']['checkpoint_sha256'], runtime_versions=plan['versions'],
        harness_sha256=registered.sha(__file__))


def execute(output=OUTPUT):
    output = Path(output)
    if output.exists(): raise FileExistsError(output)
    plan, gate = preflight()
    assignments = [(s,a) for s in plan['seeds'] for a in ARMS]
    original_load = registered.historical.model_load
    original_replay = registered.replay
    receipts = []
    held = {}

    def load(provenance):
        registered.write(output/'execution_preflight.json',gate)
        model = original_load(provenance)
        held['model'] = model
        registered.write(output/'checkpoint_before.json',dict(policy_sha256=policy_digest(model)))
        print('Seal, sources, checkpoint, runtime and incremental seed gate passed. Executing registered order.',flush=True)
        return model

    def audited_replay(factory, controller, trace, *, decisions):
        seed, arm = assignments[len(receipts)//2]
        mode = 'decision' if decisions else 'semantic'
        try:
            result = original_replay(factory,controller,trace,decisions=decisions)
            receipt = dict(seed=seed,arm=arm,mode=mode,passed=True,verification=result)
        except Exception as exc:
            receipt = dict(seed=seed,arm=arm,mode=mode,passed=False,error=repr(exc))
            raise
        finally:
            registered.write(output/f'{seed}_{arm}_{mode}_replay.json',receipt)
            receipts.append(receipt)
            if decisions or not receipt['passed']:
                print(f'{seed} {arm}: native={trace["status"]}, {mode} replay={receipt["passed"]}',flush=True)
        return result

    try:
        with patch.object(registered.historical,'model_load',load), patch.object(registered,'replay',audited_replay):
            registered.execute_registered(PLAN,output,authorized=True)
        # The frozen list comprehension pauses immediately on a semantic error.
        # Run the other required mode once, after the pause; never retry the failed
        # mode, never resume or advance an assigned attempt, never change its row.
        if len(receipts)%2:
            seed,arm = assignments[len(receipts)//2]
            trace=json.loads((output/f'{seed}_{arm}_trace.json').read_text())
            try:
                audited_replay(guarded_factory(seed),lambda:MatchedController(held['model'],arm),trace,decisions=True)
            except Exception:
                pass  # Failed verification is already preserved; cohort stays paused.
    except Exception as exc:
        registered.write(output/'launch_failure.json',dict(error=repr(exc),replay_receipts=len(receipts)))
        raise
    finally:
        if 'model' in held:
            after=policy_digest(held['model'])
            registered.write(output/'checkpoint_after.json',dict(policy_sha256=after,
                unchanged=after==plan['agent']['policy_sha256'],archive_sha256=registered.sha(plan['agent']['checkpoint'])))
            assert after==plan['agent']['policy_sha256']
    registered.write(output/'replay_audit.json',receipts)
    print('Cohort function returned. Results and every replay-mode receipt preserved.',flush=True)


if __name__=='__main__':
    execute()
