import json

import pytest

from scripts.phase5_evaluation import novelty_search


@pytest.mark.parametrize('text', [
    'report = """Future registration: freeze seeds770000–770039 before execution."""',
    'No generalization seed770000–770039 was executed.',
    'Proposed panel 770000–770039',
    'SEEDS = tuple(range(770000, 770040))',
    'GO for preparing a frozen evaluation with entire-panel preregistration; freeze seeds770000–770039 before execution.',
])
def test_report_declarations_are_scoped_and_explained(tmp_path, monkeypatch, text):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'output').mkdir()
    path = tmp_path / 'output/report.py'
    path.write_text(text, encoding='utf-8')
    receipt = novelty_search()
    assert receipt['novelty_established']
    assert receipt['hits']
    assert all(h['context'] and h['reason'] and h['path'] for h in receipt['hits'])
    path.write_text(text + '\ncompleted seed=770001 runtime 1.2', encoding='utf-8')
    assert novelty_search()['artifact_blockers'][0]['classification'] == 'genuine-execution'


def test_ambiguous_reference_requires_review(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'output').mkdir()
    (tmp_path / 'output/note.txt').write_text('Candidate reference 770001')
    receipt = novelty_search()
    assert not receipt['novelty_established']
    assert receipt['artifact_blockers'][0]['classification'] == 'ambiguous-reference'


def test_failed_receipt_references_do_not_exempt_added_execution(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'output').mkdir()
    document = dict(schema='phase5-seed-novelty-2', executed_seeds=[], census={},
                    targets_external=[770001], artifact_blockers=[dict(tokens=['770001'])])
    path = tmp_path / 'output/receipt.json'
    path.write_text(json.dumps(document))
    assert novelty_search()['novelty_established']
    document['actual_runs'] = [dict(seed=770001, terminal_status='death')]
    path.write_text(json.dumps(document))
    assert not novelty_search()['novelty_established']


def test_unexecuted_candidate_and_actual_run_in_same_document(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'output').mkdir()
    document = dict(candidates=[dict(seed=770001, status='not_executed_gate_blocked',
                                   boss_entry=None, act1_clear=None, replay=None)])
    path = tmp_path / 'output/candidates.json'
    path.write_text(json.dumps(document))
    assert novelty_search()['novelty_established']
    document['runs'] = [dict(native_seed=2066711051)]
    path.write_text(json.dumps(document))
    assert not novelty_search()['novelty_established']


def test_candidate_with_execution_fields_is_not_exempt(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'output').mkdir()
    (tmp_path / 'output/record.json').write_text(json.dumps(dict(
        seed=770001, status='not_executed_gate_blocked', terminal_status='death')))
    assert not novelty_search()['novelty_established']


@pytest.mark.parametrize('name,text', [
    ('notes.md', 'Completed seed=770001'),
    ('run.json', '{"seed": 770001}'),
    ('unknown.log', '770001'),
])
def test_execution_and_ambiguity_outside_output_are_not_excluded(tmp_path, monkeypatch, name, text):
    monkeypatch.chdir(tmp_path)
    (tmp_path / name).write_text(text)
    assert not novelty_search()['novelty_established']


@pytest.mark.parametrize('nodeid', [
    'tests/test_seed_novelty_classification.py::test_execution_and_ambiguity_outside_output_are_not_excluded[notes.md-Completed seed=770001]',
    'tests/test_seed_novelty_classification.py::test_execution_and_ambiguity_outside_output_are_not_excluded[run.json-{"seed": 770001}]',
    'tests/test_seed_novelty_classification.py::test_execution_and_ambiguity_outside_output_are_not_excluded[unknown.log-770001]',
    'tests/test_seed_novelty_classification.py::test_report_declarations_are_scoped_and_explained[SEEDS = tuple(range(770000, 770040))]',
], ids=['markdown_fixture', 'json_fixture', 'ambiguous_fixture', 'range_fixture'])
def test_cached_nodeid_is_not_an_execution_but_mixed_records_block(tmp_path, monkeypatch, nodeid):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / '.pytest_cache/v/cache/nodeids'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps([nodeid]))
    r = novelty_search()
    assert r['novelty_established']
    assert all(h['classification'] == 'test-collection-metadata' for h in r['hits'])
    path.write_text(json.dumps([nodeid, {'seed': 770001, 'terminal_status': 'death'}]))
    assert not novelty_search()['novelty_established']
    path.write_text(json.dumps([nodeid, 'unexplained 770001']))
    assert not novelty_search()['novelty_established']


def test_markdown_hash_substring_explanation_and_execution_counterexample(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / 'report.md'
    text = ('artifacts: `126.770013` is a Monitor elapsed runtime and `770028` is embedded\n'
            'inside an observation SHA256. Neither is prior seed use. These findings do not\n'
            'substitute for completing the comprehensive search.\n')
    path.write_text(text)
    r = novelty_search()
    assert r['novelty_established']
    assert r['hits'][0]['classification'] == 'incidental-numeric-text'
    path.write_text(text + 'Completed seed=770028 terminal_status=death\n')
    assert not novelty_search()['novelty_established']
    path.write_text(text.replace('Neither is prior seed use.', 'Completed seed=770028.'))
    assert not novelty_search()['novelty_established']


def test_failed_gate_quoted_references_do_not_exempt_actual_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / 'gate.json'
    value = dict(panel_executed=False, executed_attempts=0, novelty_receipt_sha256='a'*64,
                 blockers=[dict(tokens=['770001'], context='Completed seed=770001')])
    path.write_text(json.dumps(value))
    assert novelty_search()['novelty_established']
    value['actual_run'] = dict(seed=770001)
    path.write_text(json.dumps(value))
    assert not novelty_search()['novelty_established']
