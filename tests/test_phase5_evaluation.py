import json
from types import SimpleNamespace

import pytest

from scripts.phase5_evaluation import SEEDS, novelty_search, strict_clear, summary, wilson, verify_hashes


def test_primary_denominator_retains_every_failure_category():
    rows = [dict(seed=seed, terminal_status="pre_boss_death", act1_clear=False,
                 boss_entry=False, replay_integrity=True, boss_type="boss") for seed in SEEDS]
    rows[0].update(act1_clear=True, boss_entry=True, terminal_status="act1_clear")
    rows[1].update(terminal_status="infrastructure_error", replay_integrity=False)
    rows[2].update(terminal_status="replay_discrepancy", boss_entry=True, replay_integrity=False)
    rows[3].update(terminal_status="timeout")
    result = summary(rows)
    assert result["primary_denominator"] == 40 and result["verified_clears"] == 1
    assert result["clear_rate"] == .025 and result["boss_entries"] == 2
    assert result["conditional_boss_clear_rate"] == .5
    with pytest.raises(ValueError, match="exact 40"):
        summary(rows[:-1])


def test_success_requires_native_boss_defeat_and_never_act2_arrival():
    info = dict(is_success=True, boss_defeated=True, termination_reason="act1_boss_defeated")
    mgr = SimpleNamespace(run_state=SimpleNamespace(player=SimpleNamespace(current_hp=10), current_act_index=0),
                          _current_room_type=SimpleNamespace(name="BOSS"), is_over=False)
    combat = SimpleNamespace(is_over=True, player_won=True, player=SimpleNamespace(current_hp=10))
    assert strict_clear(info, 1, True, False, mgr, combat)
    assert not strict_clear(info, 1, True, True, mgr, combat)
    mgr.run_state.current_act_index = 1
    assert not strict_clear(info, 1, True, False, mgr, combat)
    mgr.run_state.current_act_index = 0
    info["boss_defeated"] = False
    assert not strict_clear(info, 1, True, False, mgr, combat)


def test_novelty_distinguishes_runtime_hash_and_proposal_from_seed_use(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "output").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/plan.md").write_text("Proposed panel 770000–770039", encoding="utf-8")
    (tmp_path / "output/incidental.csv").write_text("126.770013,fccd770028f5522", encoding="utf-8")
    assert not novelty_search()["artifact_blockers"]
    (tmp_path / "output/used.json").write_text(json.dumps({"seed": 770001}))
    assert novelty_search()["artifact_blockers"]


def test_derived_native_seed_collision_is_searched(tmp_path, monkeypatch):
    from sts2_env.gym_env.decision_diagnostics import check_seed
    monkeypatch.chdir(tmp_path)
    (tmp_path / "output").mkdir()
    (tmp_path / "output/native.json").write_text(json.dumps({"run_seed": check_seed(SEEDS[0])}))
    assert novelty_search()["artifact_blockers"]


def test_wilson_boundary_cases_and_frozen_hash_gate(tmp_path):
    assert wilson(0, 40)[0] == 0
    assert wilson(40, 40)[1] == 1
    assert wilson(1, 40)[0] < .025 < wilson(1, 40)[1]
    path = tmp_path / "input.json"
    path.write_text("original")
    with pytest.raises(ValueError, match="drift"):
        verify_hashes({str(path): "wrong"})


def test_plain_text_zip_is_scanned_not_assumed_to_be_archive(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "output").mkdir()
    fixture = tmp_path / "output/model.zip"
    fixture.write_text("original")
    r = novelty_search()
    assert r["novelty_established"] and r["formats"]["text-with-zip-extension"] == 1
    fixture.write_text('checkpoint fixture: seed=770001')
    assert novelty_search()["artifact_blockers"]


def test_real_archive_detected_by_bytes_with_misleading_extension(tmp_path, monkeypatch):
    import zipfile
    monkeypatch.chdir(tmp_path)
    (tmp_path / "output").mkdir()
    with zipfile.ZipFile(tmp_path / "output/metadata.bin", "w") as archive:
        archive.writestr("run.json", json.dumps({"seed": 770001.0}))
    assert novelty_search()["artifact_blockers"]


def test_unknown_binary_and_unknown_archive_members_block_verification(tmp_path, monkeypatch):
    import zipfile
    monkeypatch.chdir(tmp_path)
    (tmp_path / "output").mkdir()
    (tmp_path / "output/broken.zip").write_bytes(b"PK\x03\x04\xff\x00truncated")
    with zipfile.ZipFile(tmp_path / "output/unknown.zip", "w") as archive:
        archive.writestr("unknown.bin", b"\xff\x00")
    r = novelty_search()
    assert not r["novelty_established"] and len(r["verification_issues"]) == 2


def test_object_npz_not_unpickled_or_silently_skipped(tmp_path, monkeypatch):
    import numpy as np
    monkeypatch.chdir(tmp_path)
    (tmp_path / "output").mkdir()
    np.savez(tmp_path / "output/seeds.npz", seeds=np.array([{"seed": 770001}], dtype=object))
    assert novelty_search()["verification_issues"]


def test_search_receipt_is_a_declaration_but_actual_use_still_blocks(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "output").mkdir()
    initial = novelty_search()
    (tmp_path / "output/novelty.json").write_text(json.dumps(initial))
    r = novelty_search()
    assert r["novelty_established"] and r["hits"]
    assert all(h["classification"] == "search-receipt-declaration" for h in r["hits"])
    (tmp_path / "output/actual.json").write_text(json.dumps({"episode_seed": 770001}))
    assert not novelty_search()["novelty_established"]


def test_unreadable_artifact_is_explicit_issue(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "output").mkdir()
    path = tmp_path / "output/unreadable.json"
    path.write_text('{}')
    from pathlib import Path
    original = Path.read_bytes
    def unreadable(self):
        if self.name == "unreadable.json":
            raise PermissionError("test denied")
        return original(self)
    monkeypatch.setattr(Path, "read_bytes", unreadable)
    assert novelty_search()["verification_issues"]


def test_corrupt_tensorboard_tail_is_not_silently_accepted(tmp_path, monkeypatch):
    import struct
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.tensorflow_stub.pywrap_tensorflow import masked_crc32c
    monkeypatch.chdir(tmp_path)
    (tmp_path / "output").mkdir()
    payload = Event(file_version="brain.Event:2").SerializeToString()
    length = struct.pack("<Q", len(payload))
    framed = length+struct.pack("<I", masked_crc32c(length))+payload+struct.pack("<I", masked_crc32c(payload))
    path = tmp_path / "output/events.out.tfevents.test"
    path.write_bytes(framed)
    assert novelty_search()["novelty_established"]
    path.write_bytes(framed+b"bad tail")
    assert novelty_search()["verification_issues"]


def test_unreadable_directory_is_explicit_issue(monkeypatch):
    import scripts.phase5_evaluation as module
    def denied(*args, **kwargs):
        kwargs["onerror"](PermissionError(13, "test denied", "output/locked"))
        return iter(())
    monkeypatch.setattr(module.os, "walk", denied)
    r = novelty_search()
    assert r["verification_issues"] and not r["novelty_established"]
