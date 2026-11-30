"""Exact, hash-bound negative-fixture classification; no gameplay or allocation."""
import hashlib
import json

import pytest

from sts2_env.gym_env import card_coverage_protocol as p


def test_only_reviewed_one_byte_fixture_has_zero_seed_data(tmp_path,monkeypatch):
    monkeypatch.setattr(p,'ROOT',tmp_path)
    relative='output/known/bad.json';path=tmp_path/relative
    path.parent.mkdir(parents=True);path.write_bytes(b'{')
    monkeypatch.setattr(p,'REVIEWED_EMPTY_NEGATIVE_JSON',{relative:hashlib.sha256(b'{').hexdigest()})
    values={123};p.file_seeds(path,values)
    assert values=={123} and p.reviewed_empty_negative_json(path)


@pytest.mark.parametrize('payload',[b'{"seed":123}',b'{"seed":',b'{\n'])
def test_any_changed_reviewed_fixture_fails_closed(tmp_path,monkeypatch,payload):
    monkeypatch.setattr(p,'ROOT',tmp_path)
    path=tmp_path/'bad.json';path.write_bytes(payload)
    monkeypatch.setattr(p,'REVIEWED_EMPTY_NEGATIVE_JSON',{'bad.json':hashlib.sha256(b'{').hexdigest()})
    with pytest.raises(ValueError,match='fixture changed'):p.file_seeds(path,set())


def test_unknown_malformed_json_still_fails_closed(tmp_path):
    path=tmp_path/'bad.json';path.write_bytes(b'{')
    with pytest.raises(json.JSONDecodeError):p.file_seeds(path,set())


def test_valid_unreviewed_json_still_collects_seeds(tmp_path):
    path=tmp_path/'good.json';path.write_text('{"seed":12345}')
    values=set();p.file_seeds(path,values)
    assert 12345 in values


@pytest.mark.parametrize('payload',[b'{',b'{\n',b'{"seed":'])
def test_reviewed_seedless_payload_variants_are_exact(tmp_path,monkeypatch,payload):
    monkeypatch.setattr(p,'ROOT',tmp_path)
    path=tmp_path/'negative.json';path.write_bytes(payload)
    monkeypatch.setattr(p,'REVIEWED_EMPTY_NEGATIVE_JSON',{'negative.json':hashlib.sha256(payload).hexdigest()})
    values=set();p.file_seeds(path,values)
    assert not values


def test_numeric_content_cannot_be_classified_seedless_even_with_matching_hash(tmp_path,monkeypatch):
    monkeypatch.setattr(p,'ROOT',tmp_path)
    path=tmp_path/'negative.json';payload=b'{"seed":123}';path.write_bytes(payload)
    monkeypatch.setattr(p,'REVIEWED_EMPTY_NEGATIVE_JSON',{'negative.json':hashlib.sha256(payload).hexdigest()})
    with pytest.raises(ValueError,match='fixture changed'):p.file_seeds(path,set())
