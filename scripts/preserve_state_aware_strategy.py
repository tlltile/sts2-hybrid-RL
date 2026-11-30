"""Seal S2B evidence without running environments or overwriting prior files."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
from zipfile import ZipFile,ZIP_DEFLATED

ROOT=Path('output/diagnostics/phase_s2b_strategy_01')
LOG=Path('docs/final_report_research_log.md')
NEW=['sts2_env/gym_env/state_aware_shop_event.py',
     'sts2_env/gym_env/state_aware_shop_event_v1.json',
     'sts2_env/gym_env/strategic_replay.py','tests/test_state_aware_shop_event.py',
     'scripts/validate_state_aware_strategy.py','scripts/preserve_state_aware_strategy.py',
     'docs/phase_s2b_state_aware_strategy.md']


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(name,value):
    with (ROOT/name).open('x',encoding='utf-8') as f: json.dump(value,f,indent=2,sort_keys=True)


def main():
    baseline=json.loads((ROOT/'preservation_baseline.json').read_text())
    for path,expected in baseline.items():
        if sha(path)!=expected: raise ValueError('Pre-finalization source/evidence drift: '+path)
    regression=json.loads((ROOT/'regression_receipt.json').read_text())
    smoke=json.loads((ROOT/'bounded_smoke.json').read_text())
    assert regression['passed'] and smoke['passed']
    assert all(sha(p)==h for p,h in regression['sources'].items())
    assert smoke['frozen_tensor_before']==smoke['frozen_tensor_after']
    original=LOG.read_bytes()
    with (ROOT/'research_log_before_s2b.md').open('xb') as f: f.write(original)
    entry='''

## 16. November 1, 2026 — Phase S2B rule-based Shop/Event controller

[S2B strategy report](<docs/phase_s2b_state_aware_strategy.md>) documents the opt-in `state-aware-shop-event-v1` controller and versioned public-information utility configuration. It consumes the unchanged S2A token adapter, never numeric menu positions. Known Shop values, gold reserves, duplicate/deck/upgrade/synergy/scaling adjustments, a three-purchase cap and bounded native follow-ups are deterministic heuristics, not learned returns. Four reviewed Events use explicit public description/cost/risk rules; unsupported Events fail closed. Hidden outcomes/RNG never enter scoring. Frozen route/rest/ordinary card reward/combat behavior and the `visible-survival-1` source remain unchanged. Owned Event reward chains reuse the frozen card ranking through native tokens, including eight-option rewards beyond the old projection.

**526 regression tests passed** (489 retained plus37 new), with runtime origin guards and exact suite/source/seed receipts. Afterward, Shop, Brain Leech, Cheese, Tea Master and an incomplete24-decision external42 short route passed both semantic-token and recomputed-decision replay. There were36 original plus72 replay native decisions (108 total). Shop gold fell10000→9865 for actual curse removal, Anchor and BlockPotion delivery; the cap produced legal exit. Every short-route decision matched the frozen controller. The PPO archive/tensor digests remained unchanged. No training, independent panel, protected/Phase6 origin execution or Act2/3 implementation occurred.

Evidence is preserved non-overwriting in `output/diagnostics/phase_s2b_strategy_01/`: regression XML/log/receipt, bounded traces and replay receipts, full source snapshot, provenance, before-log archive, preservation checks and SHA-sealed artifact manifest. The baseline contained2450 existing files; testing left every one unchanged, and finalization permits only this exact-prefix research-log append. Historical results, checkpoints, failed receipts and dirty source changes are retained.

**NO-GO for an immediate unrestricted matched full Act1 comparison** because the four-Event registry does not cover the full reachable pool and full-run token replay has not been demonstrated. A future separately approved protocol must close that coverage/fallback gate, seal fresh novel external/native origins and freeze config/checkpoint/settings, then use matched Shop/Event ablations and report every assigned run including unsupported states. No comparison was executed. Phase5 remains3/40 clears and34/40 Boss entries; these engineering checks imply no RL or win-rate improvement. This entry is append-only.
'''
    with LOG.open('ab') as f: f.write(entry.encode('utf-8'))
    assert LOG.read_bytes().startswith(original)
    unchanged=[p for p,h in baseline.items() if sha(p)==h]
    changed=[p for p in baseline if p not in unchanged]
    assert changed==[str(LOG)] or changed==[str(LOG).replace('/','\\')]
    write('preservation.json',dict(baseline_files=len(baseline),unchanged_files=len(unchanged),
        changed_files=changed,only_exact_prefix_log_append=True,original_log_sha256=hashlib.sha256(original).hexdigest(),
        original_log_archive_sha256=sha(ROOT/'research_log_before_s2b.md'),
        historical_evidence_overwritten=False,new_sources=NEW))
    frozen='output/hp_matched_v1_20261030/curriculum_seed1/final_model.zip'
    manifest='output/diagnostics/phase5_corrected_generalization_04/preregistration.json'
    assert sha(frozen)==smoke['frozen_checkpoint_sha256']
    assert sha(manifest)=='80221789ead6ee93dc61d3850f108653fc2c214b935f9ca3af4bed2dc88c4032'
    write('provenance.json',dict(controller='state-aware-shop-event-v1',
        new_sources={p:sha(p) for p in NEW},frozen_checkpoint=frozen,
        frozen_checkpoint_sha256=sha(frozen),frozen_tensor_sha256=smoke['frozen_tensor_after'],
        frozen_controller_sha256=sha('sts2_env/gym_env/boss_prefix.py'),
        unchanged_adapter_sha256=sha('sts2_env/gym_env/shop_event_actions.py'),
        historical_preregistration=manifest,historical_preregistration_sha256=sha(manifest),
        python=platform.python_version(),dependencies={name:importlib.metadata.version(name)
            for name in ('numpy','gymnasium','torch','stable-baselines3','sb3-contrib','pytest')},
        regression_passed=True,bounded_smoke_passed=True,
        no_training=True,no_full_evaluation=True,no_native_mechanics_or_interface_changes=True,
        gate='NO-GO unrestricted matched comparison until Event coverage and full-run replay protocol gates'))
    with ZipFile(ROOT/'source_snapshot.zip','x',ZIP_DEFLATED) as z:
        for top in ('sts2_env','scripts','tests'):
            for p in sorted(Path(top).rglob('*')):
                if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.json'):
                    z.write(p,p.as_posix())
        for p in (Path('pyproject.toml'),Path('docs/phase_s2b_state_aware_strategy.md'),LOG):
            z.write(p,p.as_posix())
    evidence={p.name:sha(p) for p in ROOT.iterdir() if p.is_file()}
    write('artifact_manifest.json',dict(schema='s2b-evidence-sha256-1',files=evidence,
        self_exclusion=['artifact_manifest.json','artifact_manifest.sha256'],
        source_hashes={p:sha(p) for p in NEW+[str(LOG)]}))
    with (ROOT/'artifact_manifest.sha256').open('x') as f:
        f.write(sha(ROOT/'artifact_manifest.json')+'  artifact_manifest.json\n')
    print('Preserved',len(unchanged),'unchanged files plus exact-prefix log append; manifest',sha(ROOT/'artifact_manifest.json'))


if __name__=='__main__': main()
