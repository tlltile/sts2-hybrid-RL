"""Metadata-only Phase6R-3 guards; no native episode or policy construction."""
from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import zipfile

import pytest
import torch

from scripts import prepare_compact_protocol as seal
from sts2_env.core.rng import Rng
from sts2_env.gym_env import compact_ppo_protocol as protocol


@pytest.fixture(autouse=True)
def forbid_native_rng(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Metadata preparation constructed a native Rng")
    monkeypatch.setattr(Rng, "__init__", forbidden)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def test_recorded_seed42_constructor_metadata_matches_engineering_receipt():
    assert seal.first_combat_seeds(42) == {645508841, 1402773979}
    assert seal.candidate_streams(42) >= protocol.static_streams(42)


def test_seed_fields_ranges_roles_and_no_incidental_hashes():
    found = set()
    seal.seed_fields(dict(seed=11, worker_seeds=[12, 13], targets_external=[14],
                          allocated_ranges=[[20, 23]], panel=[["starter", 24]],
                          hash="770000e64", damage=99), found)
    assert found == {11, 12, 13, 14, 20, 21, 22, 23, 24}


@pytest.mark.parametrize("suffix,text,expected", [
    (".json", '{"episode_seed": 11, "run_seed": 12}', {11, 12}),
    (".jsonl", '{"seed":11}\n{"rng":{"seed":12,"counter":99}}\n', {11, 12}),
    (".csv", '#{"t_start":1}\nr,episode_seed,run_seed\n1,11,12\n', {11, 12}),
    (".log", 'seed=11\nworker_seed: 12\nscore 999\n', {11, 12}),
    (".md", '| Panel | 870000–870039 | reserved |', set(range(870000, 870040))),
    (".py", 'PROPOSED=tuple(range(920000,920040))', set(range(920000, 920040))),
])
def test_supported_metadata_formats(suffix, text, expected):
    found = set()
    seal.read_metadata(io.StringIO(text), suffix, found)
    assert found == expected


def test_allocation_scope_budget_schedules_and_disjointness():
    config = seal.allocation()
    assert config["budget"] == 200704
    assert config["checkpoints"] == [0, 40960, 81920, 122880, 163840, 200704]
    assert config["ppo"]["n_envs"] * config["ppo"]["n_steps"] == 2048
    assert [len(protocol.cases(config, s)) for s in protocol.SPLITS] == [1024, 64, 96, 192]
    allocated = [n for s in protocol.SPLITS for n in config["splits"][s]["origins"]]
    assert len(allocated) == len(set(allocated)) == 80
    assert not any(protocol.protected(n) or protocol.opened(n) for n in allocated)
    for root in config["roots"]:
        order = protocol.ordered_cases(protocol.cases(config, "train"), root["schedule_seed"])
        assert len(order) == 1024 and len(set(order)) == 1024
        assert order == protocol.ordered_cases(tuple(reversed(order)), root["schedule_seed"])


def test_collision_checks_all_roles_and_no_silent_substitution():
    config = seal.allocation()
    original = copy.deepcopy(config)
    history = dict(origin_seeds=[config["random_seed"]], rng_seeds=[], learner_seeds=[])
    receipt = seal.novelty(config, history)
    assert not receipt["clean"]
    assert any(r["role"] == "baseline" for r in receipt["collisions"])
    assert config == original


def test_cross_split_and_native_constructor_collisions():
    config = seal.allocation()
    config["splits"]["validation"]["origins"][0] = config["splits"]["train"]["origins"][0]
    receipt = seal.novelty(config, dict(origin_seeds=[], rng_seeds=[], learner_seeds=[]))
    assert any(r["reason"] == "cross-origin/role stream collision" for r in receipt["collisions"])
    config = seal.allocation()
    native = next(iter(seal.first_combat_seeds(config["splits"]["train"]["origins"][0])))
    receipt = seal.novelty(config, dict(origin_seeds=[], rng_seeds=[native], learner_seeds=[]))
    assert any(r["seed"] == native for r in receipt["collisions"])


def test_budget_and_unseen_encounter_claim_are_not_expanded():
    config = seal.allocation()
    assert config["device"] == "cpu"
    assert len(config["roots"]) == 3
    assert config["splits"]["train"]["encounters"] == config["splits"]["final"]["encounters"]
    assert not any("unseen enemy" in c for c in config["research_claims"])


def test_invalid_inventory_stops_without_complete_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(seal, "ROOT", tmp_path)
    (tmp_path / "output").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/final_report_research_log.md").write_text("seed42", encoding="utf-8")
    (tmp_path / "output/broken.json").write_text("{", encoding="utf-8")
    monkeypatch.setattr(seal, "SOURCE_PLANS", ())
    with pytest.raises(ValueError, match="parse failures"):
        seal.inventory(tmp_path / "output/new_inventory")
    assert (tmp_path / "output/new_inventory/inventory_issues.json").exists()
    assert not (tmp_path / "output/new_inventory/historical_seed_inventory.json").exists()


def test_inventory_and_seal_refuse_existing_output(tmp_path):
    with pytest.raises(FileExistsError):
        seal.inventory(tmp_path)
    path = tmp_path / "receipt.json"
    protocol.write_new(path, {"initial": True})
    with pytest.raises(FileExistsError):
        protocol.write_new(path, {"initial": False})
    assert json.loads(path.read_text()) == {"initial": True}


def test_recoverable_snapshot_and_receipt_tampering(tmp_path, monkeypatch):
    monkeypatch.setattr(seal, "ROOT", tmp_path)
    monkeypatch.setattr(seal, "validate", lambda c, l: {"protocol_hash": protocol.digest(c)})
    monkeypatch.setattr(seal, "novelty", lambda c, l: {"clean": True})
    directory = tmp_path / "sealed"
    directory.mkdir()
    (tmp_path / "docs").mkdir()
    log = tmp_path / "docs/final_report_research_log.md"
    log.write_bytes(b"preserved prefix")
    (tmp_path / "source.py").write_bytes(b"# original source\n")
    source = {"source.py": protocol.file_hash(tmp_path / "source.py")}
    with zipfile.ZipFile(directory / "source_snapshot.zip", "x") as archive:
        archive.write(tmp_path / "source.py", "source.py")
    config = {"synthetic_metadata_only": True}
    ledger = dict(artifacts=[], research_log_prefix=dict(bytes=16, sha256=seal.sha_bytes(b"preserved prefix")))
    for name, data in (("protocol.json", config), ("seed_inventory.json", ledger), ("source_snapshot_manifest.json", source)):
        protocol.write_new(directory / name, data)
    record = dict(protocol_hash=protocol.digest(config), inventory_hash=protocol.digest(ledger),
                  source_runtime=protocol.runtime_manifest(),
                  artifacts={p.name: protocol.file_hash(p) for p in directory.iterdir()})
    protocol.write_new(directory / "seal.json", record)
    # Later append-only documentation is permitted; prior bytes remain bound.
    with log.open("ab") as stream:
        stream.write(b"\nnew entry")
    assert seal.verify(directory)["verified"]
    (directory / "protocol.json").write_text("{}")
    with pytest.raises(ValueError, match="Sealed artifact changed"):
        seal.verify(directory)


def test_inventory_review_binds_opaque_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(seal, "ROOT", tmp_path)
    (tmp_path / "opaque.bin").write_bytes(b"unparsed binary")
    raw = tmp_path / "raw.json"
    protocol.write_new(raw, dict(artifacts=[], opaque_files=[dict(path="opaque.bin")]))
    output = tmp_path / "reviewed.json"
    seal.review_inventory(raw, output)
    reviewed = json.loads(output.read_text())
    assert reviewed["reviewed"]
    assert reviewed["opaque_files"][0]["sha256"] == protocol.file_hash(tmp_path / "opaque.bin")
    assert len(reviewed["artifacts"]) == 2


def test_worker_historical_cache_is_exact_immutable_and_not_recomputed(tmp_path, monkeypatch):
    ledger = dict(origin_seeds=[42], rng_seeds=[11, 12])
    cached = protocol.historical_rng_seeds(ledger)
    assert isinstance(cached, frozenset)
    assert cached == frozenset({11, 12} | protocol.static_streams(42))
    def forbidden(*args):
        pytest.fail("Historical streams were recomputed at decision time")
    monkeypatch.setattr(protocol, "historical_rng_seeds", forbidden)
    for _ in range(3):
        with protocol.rng_guard(tmp_path / "rng.db", "validation", ledger,
                                tmp_path / "events.jsonl", historical_seeds=cached):
            # Direct guarded init on a sentinel must reject before native forwarding.
            with pytest.raises(ValueError, match="historical"):
                Rng.__init__(object(), 42)
    assert cached == frozenset({11, 12} | protocol.static_streams(42))
