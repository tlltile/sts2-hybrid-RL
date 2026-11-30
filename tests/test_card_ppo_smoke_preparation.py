"""Metadata/read-only synthetic smoke checks; no game or optimizer update."""
import copy
from pathlib import Path

import pytest
import torch

from scripts import prepare_card_ppo_smoke as preparation
from scripts import report_card_ppo_smoke as report
from sts2_env.core.rng import Rng
from tests.test_card_ppo import test_future_plan_gate_metadata_only as gate_fixture


@pytest.fixture(autouse=True)
def no_game(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(Rng,'__init__',lambda *_a,**_k:pytest.fail('Preparation cannot construct native RNG'))


@pytest.mark.parametrize('kind',[None,'external','projection','learner','cross_owner','validation_reserved'])
def test_single_proposal_novelty_no_replacement(kind):
    origins=[42,43,44,45];streams=[7,11,17];history=set();hard=set()
    if kind=='external':history.add(42)
    if kind=='projection':history.add(preparation.p.native_origin(42))
    if kind=='learner':history.add(7)
    if kind=='cross_owner':streams[1]=7
    if kind=='validation_reserved':hard.update(preparation.p.projected(42))
    if kind:
        with pytest.raises(ValueError):preparation.allocation(origins,streams,history,hard)
    else:
        rows,owners=preparation.allocation(origins,streams,history,hard)
        assert [a['external_origin'] for a in rows]==origins
        assert all(owners[str(s)]==f'origin:{a["external_origin"]}' for a in rows for s in a['projected_streams'])
        assert len([v for v in owners.values() if v.startswith('learner:')])==3


@pytest.mark.parametrize('mutation',[None,'schema','controller','owner','history','opened','validation','source'])
def test_current_runner_acceptance_and_rejections(tmp_path,monkeypatch,mutation):
    if mutation=='source':
        original=preparation.p.load
        def changed(path):
            value=original(path)
            if Path(path).name=='manifest.json':value['source_manifest']={'incorrect':'hash'}
            return value
        monkeypatch.setattr(preparation.p,'load',changed)
        # Existing fixture expects success; source mutation must prevent that.
        with pytest.raises(ValueError,match='source snapshot mismatch'):gate_fixture(tmp_path,monkeypatch,None)
    else:gate_fixture(tmp_path,monkeypatch,mutation)


@pytest.mark.parametrize('tamper',[False,True])
def test_reporter_reads_saved_synthetic_evidence_without_training(tmp_path,monkeypatch,tamper):
    p=preparation.p
    original=p.ROOT/'output/phase7e1_card_ppo_v1/synthetic_success'
    plan=p.load(original/'configuration.json')
    plan['architecture']=p.load(p.ROOT/'output/phase7e1_card_ppo_v1/architecture.json')['architecture']
    path=tmp_path/'manifest.json';p.write(path,plan)
    p.write(tmp_path/'seal.json',dict(manifest_sha256='synthetic-only',artifacts={}))
    sha=p.sha
    # The saved synthetic runner fixture deliberately used this non-research ID.
    monkeypatch.setattr(p,'sha',lambda candidate:'synthetic-only' if Path(candidate)==path else sha(candidate))
    if tamper:
        read=report.jsonl
        def altered(candidate):
            rows=copy.deepcopy(read(candidate))
            for row in rows:
                if row.get('kind')=='decision':row['log_probability']-=.1
            return rows
        monkeypatch.setattr(report,'jsonl',altered)
        with pytest.raises(ValueError,match='metadata mismatch'):report.analyze(path,original,'synthetic-only')
    else:
        result=report.analyze(path,original,'synthetic-only')
        assert result['completed_runs']==2 and result['card_decisions']==4
        assert result['old_metadata_verification']['decisions_verified']==4
        assert result['old_metadata_verification']['max_log_probability_abs_error']<2e-5
        assert result['parameter_changes']['actor_heads']['changed_elements']>0
        assert result['parameter_changes']['critic_head']['changed_elements']>0
        assert result['optimizer_and_timing']['optimizer_steps']==4
        assert result['advantage_variance']==1. and not result['gameplay_improvement_claim']
