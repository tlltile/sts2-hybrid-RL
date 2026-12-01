"""Prepare-only seed gating and V2 retained accounting; no proposed seeds reset."""
from __future__ import annotations

import json

import pytest

from scripts import phase_s2f_readiness as readiness
from sts2_env.gym_env.matched_strategy_evaluation_v2 import MatchedControllerV2


def test_terminal_gate_requires_all_arms_modes_and_real_terminal_endpoints():
    proofs = [dict(case='terminal', arm=a, mode=m, result=dict(passed=True, endpoint='death'))
              for a in 'ABCD' for m in ('original', 'semantic', 'decision')]
    assert readiness.terminal_gate(proofs)
    assert not readiness.terminal_gate(proofs[:-1])
    proofs[-1]['result']['endpoint'] = 'bounded_prefix'
    assert not readiness.terminal_gate(proofs)
    proofs[-1]['result']['endpoint'] = 'native_error'
    assert not readiness.terminal_gate(proofs)


def test_new_seed_gate_excludes_previous_panel_and_never_constructs_environment(tmp_path, monkeypatch):
    from scripts import phase_s2d_readiness as parent
    from sts2_env.gym_env import matched_strategy_evaluation as matched
    import numpy as np
    from sts2_env.core.rng import INT_MAX_EXCLUSIVE
    monkeypatch.setattr(matched, 'guarded_factory', lambda *_: pytest.fail('Candidate origin executed'))
    monkeypatch.setattr(parent.historical, 'novelty_search', lambda **_: dict(
        novelty_established=True, artifact_blockers=[], verification_issues=[],
        targets_native=[int(np.random.default_rng(s).integers(0, INT_MAX_EXCLUSIVE)) for s in readiness.PROPOSED]))
    gate = readiness.seed_gate(tmp_path)
    assert gate['clean'] and gate['proposed_origins_executed'] == []
    assert [910000, 910039] in gate['allocated_ranges']
    monkeypatch.setattr(readiness, 'PROPOSED', tuple(range(910000, 910040)))
    assert not readiness.seed_gate(tmp_path)['clean']


def test_preflight_rejects_seal_evidence_and_postgate_output_drift(tmp_path, monkeypatch):
    from scripts import phase5_evaluation as historical
    from sts2_env.gym_env.matched_strategy_evaluation_v2 import RUNNER_VERSION, REWARD_BRIDGE_VERSION
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(historical, 'verify_hashes', lambda _: None)
    root = __import__('pathlib').Path('output/ready'); root.mkdir(parents=True)
    gate = dict(clean=True, targets_external=[42], targets_native=[191664964], census={})
    readiness.write(root/'seed_gate.json', gate)
    plan = dict(go=True, runner=RUNNER_VERSION, reward_bridge=REWARD_BRIDGE_VERSION,
        frozen_sources={}, agent=dict(checkpoint='fixture', checkpoint_sha256='fixture'),
        evidence_hashes={'seed_gate.json': readiness.sha(root/'seed_gate.json')}, versions={},
        seeds=[42], native_seeds=[191664964])
    readiness.write(root/'preregistration.json', plan)
    readiness.write(root/'preregistration_seal.json', dict(sha256=readiness.sha(root/'preregistration.json')))
    assert readiness.preflight(root/'preregistration.json') == plan
    (root/'unreviewed.json').write_text('{}')
    with pytest.raises(ValueError, match='post-gate'):
        readiness.preflight(root/'preregistration.json')
    # A changed receipt is rejected even before the output-delta gate.
    (root/'seed_gate.json').write_text('{"clean":false}')
    with pytest.raises(ValueError, match='evidence drift'):
        readiness.preflight(root/'preregistration.json')
    (root/'preregistration.json').write_text('{}')
    with pytest.raises(ValueError, match='seal'):
        readiness.preflight(root/'preregistration.json')


@pytest.mark.parametrize('failure', ['none', 'native', 'semantic', 'decision', 'load'])
def test_v2_execution_retains_every_assignment_and_both_modes(tmp_path, monkeypatch, failure):
    from scripts import phase5_evaluation as historical
    from sts2_env.gym_env import matched_strategy_evaluation as matched
    from sts2_env.gym_env import hp_curriculum
    plan = dict(seeds=[42], agent=dict(policy_sha256='frozen'),
                settings=dict(max_steps=2000, max_combat_turns=200))
    monkeypatch.setattr(readiness, 'preflight', lambda _: plan)
    def load(_):
        if failure == 'load':
            raise RuntimeError('load failure fixture')
        return object()
    monkeypatch.setattr(historical, 'model_load', load)
    monkeypatch.setattr(hp_curriculum, 'policy_digest', lambda _: 'frozen')
    monkeypatch.setattr(matched, 'guarded_factory', lambda *a, **k: None)
    factories = []
    modes = []
    def collect(factory, cf, **kwargs):
        c = cf()
        assert type(c) is MatchedControllerV2
        factories.append(c.arm)
        return dict(records=[], diagnostic=False, boss_clear=False, boss_entry=False,
                    status='native_error' if failure == 'native' else 'death')
    def replay(factory, cf, trace, *, decisions):
        assert type(cf()) is MatchedControllerV2
        modes.append(decisions)
        if failure == ('decision' if decisions else 'semantic'):
            raise RuntimeError('replay fixture')
        return dict(passed=True)
    monkeypatch.setattr(matched, 'collect', collect)
    monkeypatch.setattr(matched, 'replay', replay)
    path = tmp_path/'plan.json'; path.write_text('{}')
    destination = tmp_path/'results'
    with pytest.raises(ValueError, match='authorization'):
        readiness.execute_registered(path, destination)
    assert not destination.exists()
    readiness.execute_registered(path, destination, authorized=True)
    rows = json.loads((destination/'results.json').read_text())
    assert len(rows) == 4 and [r['arm'] for r in rows] == list('ABCD')
    assert all(r['seed'] == 42 and not r['boss_clear'] for r in rows)
    if failure == 'none':
        assert factories == list('ABCD') and modes == [False, True]*4
        assert all(r['status'] == 'death' for r in rows)
    else:
        assert modes == ([] if failure == 'load' else [False, True])
        assert rows[0]['status'] == ('native_error' if failure in ('native', 'load') else 'replay_error')
        assert all(r['status'] == 'not_executed_error_pause' for r in rows[1:])
    summary = json.loads((destination/'summary.json').read_text())
    assert all(a['assigned'] == 1 for a in summary['arms'].values())
    with pytest.raises(FileExistsError):
        readiness.execute_registered(path, destination, authorized=True)
