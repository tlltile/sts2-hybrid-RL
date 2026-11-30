"""Phase6R-3 metadata-only inventory, allocation and recoverable protocol seal.

Never constructs an environment, native Rng, policy, or experimental episode.
Archive metadata is read without unpickling models. Outputs are exclusive-create.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import zipfile
from importlib.metadata import distributions

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

from sts2_env.core.rng import _DotNetCompatRandom, _to_int32, INT_MAX, deterministic_hash_code
from sts2_env.gym_env.compact_mvp_env import ENCOUNTERS, TRAIN_BUILDS, HELDOUT_BUILDS
from sts2_env.gym_env.compact_ppo_protocol import (
    SPLITS, cases, digest, file_hash, named_seed, opened, ordered_cases, protected,
    reserve_static_streams, runtime_manifest, source_manifest, static_streams, template,
    validate, write_new,
)

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".json", ".jsonl", ".csv", ".log", ".txt", ".md"}
SEED_KEY = re.compile(r"seed|origin|targets_(?:native|external)|allocated_ranges|forbidden|PROPOSED", re.I)
TEXT_SEED = re.compile(r"\b(?:seed|origin|rng_seed|worker_seed|learner_seed)(?:_start)?\s*[:=_ ]\s*(\d{1,10})\b", re.I)
RANGE = re.compile(r"(?<![\da-f])(\d{1,10})\s*[–−-]\s*(\d{1,10})(?![\da-f])", re.I)
SOURCE_PLANS = (
    "sts2_env/gym_env/shop_event_actions.py", "sts2_env/gym_env/hp_curriculum.py",
    "scripts/phase_s2d_readiness.py", "scripts/phase_s2f_readiness.py",
    "scripts/train_combat.py", "scripts/train_full_run.py", "scripts/train_combat_hp.py",
)


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def numeric(value):
    if type(value) is int and -(2**31) <= value <= 0xFFFFFFFF:
        return value & 0xFFFFFFFF
    if isinstance(value, str) and re.fullmatch(r"-?\d{1,10}(?:\.0)?", value):
        value = int(float(value))
        if -(2**31) <= value <= 0xFFFFFFFF:
            return value & 0xFFFFFFFF
    return None


def seed_fields(value, found: set[int], *, active=False):
    """Conservative metadata reservation, never a claim that a mention executed."""
    if isinstance(value, dict):
        for key, child in value.items():
            selected = bool(SEED_KEY.search(key))
            if key in ("allocated_ranges", "forbidden_ranges", "reserved_ranges") and isinstance(child, list):
                for bounds in child:
                    if isinstance(bounds, list) and len(bounds) == 2 and all(type(n) is int for n in bounds):
                        lo, hi = bounds
                        if not 0 <= hi-lo <= 100000:
                            raise ValueError("Unreviewed large allocation range")
                        found.update(range(lo, hi+1))
            # Some old panels encode [scenario_name, origin] tuples.
            seed_fields(child, found, active=active or selected or key in ("panel", "evaluation_panel"))
    elif isinstance(value, list):
        for child in value:
            seed_fields(child, found, active=active)
    elif active and (seed := numeric(value)) is not None:
        found.add(seed)


def text_metadata(text: str, found: set[int]):
    for line in text.splitlines():
        if not SEED_KEY.search(line) and not any(int(m.group(1)) >= 10000 for m in RANGE.finditer(line)):
            continue
        found.update(int(m.group(1)) for m in TEXT_SEED.finditer(line))
        for match in RANGE.finditer(line):
            lo, hi = map(int, match.groups())
            if 0 <= hi-lo <= 100000:
                found.update(range(lo, hi+1))
        # Source declarations, e.g. PROPOSED=tuple(range(...)); metadata only.
        for match in re.finditer(r"range\(\s*(\d+)\s*,\s*(\d+)\s*\)", line):
            lo, stop = map(int, match.groups())
            if 0 <= stop-lo <= 100000:
                found.update(range(lo, stop))


def read_metadata(stream, suffix: str, found: set[int]):
    if suffix == ".json":
        seed_fields(json.load(stream), found)
    elif suffix == ".jsonl":
        for line in stream:
            if line.strip():
                seed_fields(json.loads(line), found)
    elif suffix == ".csv":
        reader = csv.DictReader(line for line in stream if not line.startswith("#"))
        for row in reader:
            seed_fields(row, found)
    else:
        text_metadata(stream.read(), found)


def first_combat_seeds(origin: int) -> set[int]:
    """Pure metadata derivation of manager's first combat/encounter constructor seeds.

    Current pre-entry manager uses its offset RNG only at first combat. Reproduce
    the two inclusive [0,INT_MAX] calls, including their large-range semantics.
    This operates a standalone arithmetic generator, never native Rng or gameplay.
    """
    generator = _DotNetCompatRandom(_to_int32(named_seed(origin + 9999)))
    return {int(generator.get_sample_for_large_range() * (INT_MAX+1)) for _ in range(2)}


def candidate_streams(origin: int) -> set[int]:
    return static_streams(origin) | first_combat_seeds(origin)


def inventory(output: Path):
    output.mkdir(parents=True, exist_ok=False)
    found, artifacts, observations, issues, opaque = set(), [], [], [], []
    paths = set(p for p in (ROOT / "output").rglob("*") if p.is_file()
                and not p.relative_to(ROOT / "output").parts[0].startswith("phase6r3_"))
    paths.update(p for p in (ROOT / "docs").rglob("*") if p.is_file() and p.suffix in TEXT_SUFFIXES
                 and p.name not in ("phase6r3_experiment_protocol.md",))
    paths.update(ROOT / p for p in SOURCE_PLANS)
    # Hash only seed-relevant documentation lines from the mutable research log.
    log = ROOT / "docs/final_report_research_log.md"
    log_bytes = log.read_bytes()
    log_excerpt = output / "research_log_seed_lines.txt"
    excerpt = "\n".join(line for line in log_bytes.decode("utf-8-sig").splitlines() if SEED_KEY.search(line))
    log_excerpt.write_text(excerpt, encoding="utf-8")
    paths.discard(log)
    artifacts.append(dict(path=str(log_excerpt.resolve()), sha256=file_hash(log_excerpt)))
    text_metadata(excerpt, found)
    for index, path in enumerate(sorted(paths)):
        if index and index % 500 == 0:
            print(f"metadata files visited: {index}/{len(paths)}", flush=True)
        relative = path.relative_to(ROOT).as_posix()
        if path.suffix not in TEXT_SUFFIXES | {".zip", ".sqlite", ".npz", ".py"}:
            opaque.append(dict(path=relative, bytes=path.stat().st_size, reason="No supported seed metadata format; not decoded"))
            continue
        before = len(found)
        try:
            if path.suffix == ".sqlite":
                with sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True) as connection:
                    tables = {r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                    if "rng" in tables:
                        found.update(r[0] for r in connection.execute("SELECT seed FROM rng"))
            elif path.suffix == ".zip":
                # Reviewed prior negative-test payloads, not corrupt trained models.
                if not zipfile.is_zipfile(path):
                    payload = path.read_bytes()
                    reviewed = re.fullmatch(rb"original|fixture|changed|preserve|checkpoint_[123]|(?:control|curriculum)[123]", payload)
                    if "/test_" not in relative or not reviewed:
                        raise ValueError("Unreviewed non-ZIP checkpoint payload")
                    opaque.append(dict(path=relative, bytes=len(payload), reason="Reviewed synthetic test checkpoint payload; no executable model metadata"))
                    artifacts.append(dict(path=str(path.resolve()), sha256=file_hash(path)))
                    continue
                with zipfile.ZipFile(path) as archive:
                    for name in archive.namelist():
                        suffix = Path(name).suffix
                        if name == "data" or suffix in TEXT_SUFFIXES:
                            with archive.open(name) as member:
                                read_metadata(io.TextIOWrapper(member, encoding="utf-8-sig"), ".json" if name == "data" else suffix, found)
            elif path.suffix == ".npz":
                with np.load(path, allow_pickle=False) as archive:
                    for name in archive.files:
                        if SEED_KEY.search(name):
                            seed_fields(archive[name].tolist(), found, active=True)
            else:
                with path.open(encoding="utf-8-sig") as stream:
                    read_metadata(stream, path.suffix, found)
            # Explicit filenames reserve origins even if the trace omits its seed.
            found.update(int(m.group(1)) for m in re.finditer(r"(?:seed[_-]?|run_)(\d+)\b", relative, re.I))
            artifacts.append(dict(path=str(path.resolve()), sha256=file_hash(path)))
            observations.append(dict(path=relative, additional_unique_values=len(found)-before))
        except Exception as error:
            issues.append(dict(path=relative, error=type(error).__name__, message=str(error)))
    if issues:
        write_new(output / "inventory_issues.json", issues)
        raise ValueError("Inventory parse failures require review; no complete inventory emitted")
    # All roles deliberately reserve the union, avoiding ambiguous old seed labels.
    known = set(found)
    known.update(range(400000, 400100))
    known.update(range(770000, 770040))
    known.update((0, 1, 2, 3, 4, 11, 42, 101, 102, 103, 6885, 9999))
    native = set(known)
    for seed in known:
        native.update(static_streams(seed))
        native.update(first_combat_seeds(seed))
        # Legacy Gym reset's first NumPy->native mapping; no environment/reset.
        native.add(int(np.random.default_rng(seed).integers(0, 2**31)))
    statement = ("Complete metadata pass over retained output JSON/JSONL/CSV/log/text/archive metadata, "
                 "read-only RNG registries, seed-bearing NPZ fields, retained docs and reviewed seed-source declarations. "
                 "All mentions conservatively reserved, not classified as execution. No unpickling, native episodes, "
                 "model execution or outcome-based selection. Deleted/absent/off-workspace artifacts were NOT scanned. "
                 "Opaque binary tensors/TensorBoard/pickle and unrecorded later dynamic RNG constructors cannot certify "
                 "a universal historical seed census; novelty is relative to retained recorded/derived metadata and allocations.")
    ledger = dict(version="phase6r3-retained-seed-inventory-v1", complete=True, coverage_statement=statement,
                  origin_seeds=sorted(known), rng_seeds=sorted(native), learner_seeds=sorted(known),
                  artifacts=artifacts, observations=observations, opaque_files=opaque,
                  research_log_prefix=dict(bytes=len(log_bytes), sha256=sha_bytes(log_bytes)),
                  excluded_new_directory="output/phase6r3_* (this milestone's metadata-only outputs)", native_episodes_executed=0)
    write_new(output / "historical_seed_inventory.json", ledger)
    print(json.dumps(dict(files=len(artifacts), reserved_values=len(known), native_values=len(native), opaque=len(opaque))))


def allocation() -> dict:
    """Explicit prospective IDs. Fail on any collision; never search replacements."""
    config = template()
    config["protocol_revision"] = "phase6r3-v2-immutable-worker-history-cache"
    config["roots"] = [dict(label=f"root{i+1}", learner_seed=1500100+i*100, schedule_seed=1501100+i*100) for i in range(3)]
    config["random_seed"] = 1502100
    all_builds = [r.name for r in TRAIN_BUILDS + HELDOUT_BUILDS]
    for split, start, count in (("train", 1100000, 64), ("development", 1400000, 4),
                                 ("validation", 1200000, 4), ("final", 1300000, 8)):
        config["splits"][split] = dict(origins=list(range(start, start+count)),
                                      builds=all_builds if split in ("validation", "final") else [r.name for r in TRAIN_BUILDS],
                                      encounters=list(ENCOUNTERS))
    config["research_claims"] = ["new origins, trained encounter types", "held-out controlled build recombinations"]
    config["final_model_rule"] = "all three pairs at checkpoint0 and final-budget only; no best-checkpoint selection"
    config["optimizer_details"] = dict(class_name="torch.optim.Adam", eps=1e-5, betas=[0.9, 0.999],
                                       weight_decay=0, amsgrad=False, fresh_state=True)
    config["initialization_details"] = dict(orthogonal=True, hidden_gain="sqrt(2)", actor_head_gain=0.01,
        critic_head_gain=1.0, linear_bias=0, build_columns="zeroed after ordinary initialization; trainable",
        features="shared stateless FlattenExtractor; separate actor/critic MLPs", historical_checkpoint=None)
    config["decision_rules"] = dict(primary_checkpoint=200704, automatic_best_selection=False,
        errors="stop, preserve every assigned case; no replacement or outcome-based filtering",
        timeout="existing absorbing sparse loss at 2000 decisions or 200 combat turns",
        final_opening="only after all six arms complete, protocol/model seal, explicit later authorization")
    return config


def review_inventory(path: Path, output: Path):
    """Bind opaque retained files too; preserve raw scan and its explicit limits."""
    ledger = json.loads(path.read_text())
    paths = {record["path"] for record in ledger["artifacts"]}
    for record in ledger["opaque_files"]:
        source = ROOT / record["path"]
        record["sha256"] = file_hash(source)
        if str(source.resolve()) not in paths:
            ledger["artifacts"].append(dict(path=str(source.resolve()), sha256=record["sha256"]))
            paths.add(str(source.resolve()))
    ledger["artifacts"].append(dict(path=str(path.resolve()), sha256=file_hash(path)))
    ledger["reviewed"] = True
    ledger["review_notes"] = (
        "Reviewed 105 tiny synthetic checkpoint payloads after first-pass failure; retained/hash-bound, "
        "not represented as real trained models. Remaining opaque binary files are hash-bound but not "
        "claimed seed-decoded. All declared origin/stream roles conservatively reserve the recorded union. "
        "Raw inventory and the pre-milestone research-log prefix remain immutable. No native episodes.")
    write_new(output, ledger)
    print(json.dumps(dict(reviewed=True, files=len(ledger["artifacts"]), sha256=file_hash(output))))


def novelty(config: dict, ledger: dict) -> dict:
    historical = set(ledger["origin_seeds"]) | set(ledger["rng_seeds"]) | set(ledger["learner_seeds"])
    records, owners, collisions = {}, {}, []
    roles = {s: list(config["splits"][s]["origins"]) for s in SPLITS}
    roles["learner_worker_scheduler"] = [n for r in config["roots"] for n in
        [r["schedule_seed"], *range(r["learner_seed"], r["learner_seed"]+config["ppo"]["n_envs"])]]
    roles["baseline"] = [config["random_seed"]]
    for role, origins in roles.items():
        for origin in origins:
            seeds = candidate_streams(origin) if role in SPLITS else {origin}
            records[str(origin)] = dict(role=role, streams=sorted(seeds))
            for seed in seeds:
                if seed in historical or protected(seed) or opened(seed):
                    collisions.append(dict(origin=origin, role=role, seed=seed, reason="historical/protected/opened"))
                if seed in owners and owners[seed] != (role, origin):
                    collisions.append(dict(origin=origin, role=role, seed=seed, reason="cross-origin/role stream collision", other=owners[seed]))
                owners[seed] = (role, origin)
    return dict(version="phase6r3-allocation-v1", allocations=records, collisions=collisions,
                clean=not collisions, actual_native_constructors_executed=0,
                derivation="native hash/named/offset streams plus arithmetic first combat/encounter seeds; learner+rank; SHA256 case schedule")


def seal(inventory_path: Path, output: Path):
    ledger = json.loads(inventory_path.read_text())
    if ledger.get("reviewed") is not True:
        raise ValueError("Review retained inventory limitations before sealing")
    config = allocation()
    receipt = novelty(config, ledger)
    if not receipt["clean"]:
        print(json.dumps(receipt["collisions"], indent=2))
        raise ValueError("Proposed pre-outcome allocation collided; revise explicitly, no substitution")
    validation = validate(config, ledger)
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "protocol.json", config)
    write_new(output / "seed_inventory.json", ledger)
    write_new(output / "allocation_registry.json", receipt)
    write_new(output / "validation.json", validation)
    registry = output / "declared_rng_registry.sqlite"
    reserve_static_streams(registry, config)
    with sqlite3.connect(registry) as connection:
        for split in SPLITS:
            for origin in config["splits"][split]["origins"]:
                for seed in first_combat_seeds(origin):
                    connection.execute("INSERT OR IGNORE INTO rng VALUES (?,?)", (seed, split))
    schedules = {r["label"]: {s: [asdict(c) for c in ordered_cases(cases(config, s), r["schedule_seed"])] for s in SPLITS}
                 for r in config["roots"]}
    write_new(output / "case_schedules.json", schedules)
    snapshot_paths = set(source_manifest()) | {p.relative_to(ROOT).as_posix() for p in (ROOT / "scripts").glob("*.py")}
    snapshot_paths.update(("AGENTS.md", "CONTRIBUTING.md", "tests/test_compact_ppo_runner.py", "tests/test_compact_protocol_seal.py"))
    source_hashes = {p: file_hash(ROOT / p) for p in sorted(snapshot_paths)}
    with zipfile.ZipFile(output / "source_snapshot.zip", "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(snapshot_paths):
            archive.write(ROOT / name, name)
    with zipfile.ZipFile(output / "source_snapshot.zip") as archive:
        if any(sha_bytes(archive.read(p)) != h for p, h in source_hashes.items()):
            raise ValueError("Recoverable source snapshot failed verification")
    write_new(output / "source_snapshot_manifest.json", source_hashes)
    write_new(output / "installed_distributions.json", sorted(
        [dict(name=d.metadata["Name"], version=d.version) for d in distributions()], key=lambda d: d["name"].lower()))
    write_new(output / "working_tree.json", dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        status=subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
        snapshot_includes_uncommitted_and_untracked_source=True))
    paths = sorted(p for p in output.iterdir() if p.is_file())
    write_new(output / "seal.json", dict(version="phase6r3-protocol-seal-v1", protocol_hash=digest(config),
        inventory_hash=digest(ledger), source_runtime=runtime_manifest(), artifacts={p.name: file_hash(p) for p in paths},
        native_episodes_executed=0, final_opened=False, main_training_started=False))
    print(json.dumps(dict(protocol=str(output / "protocol.json"), protocol_hash=digest(config),
                          inventory_hash=digest(ledger), validation_cases=len(cases(config, "validation")),
                          final_cases=len(cases(config, "final")), source_files=len(source_hashes))))


def verify(directory: Path) -> dict:
    """Read-only seal verification, including retained inputs and mutable-log prefix."""
    seal_record = json.loads((directory / "seal.json").read_text())
    for name, expected in seal_record["artifacts"].items():
        if file_hash(directory / name) != expected:
            raise ValueError(f"Sealed artifact changed: {name}")
    config = json.loads((directory / "protocol.json").read_text())
    ledger = json.loads((directory / "seed_inventory.json").read_text())
    if digest(config) != seal_record["protocol_hash"] or digest(ledger) != seal_record["inventory_hash"]:
        raise ValueError("Protocol/inventory digest mismatch")
    validation = validate(config, ledger)
    if not novelty(config, ledger)["clean"]:
        raise ValueError("Allocation collision")
    prefix = ledger["research_log_prefix"]
    with (ROOT / "docs/final_report_research_log.md").open("rb") as stream:
        if sha_bytes(stream.read(prefix["bytes"])) != prefix["sha256"]:
            raise ValueError("Pre-milestone research log prefix changed")
    source = json.loads((directory / "source_snapshot_manifest.json").read_text())
    with zipfile.ZipFile(directory / "source_snapshot.zip") as archive:
        if set(archive.namelist()) != set(source) or any(sha_bytes(archive.read(p)) != h for p, h in source.items()):
            raise ValueError("Recoverable source archive mismatch")
    if any(file_hash(ROOT / p) != h for p, h in source.items()):
        raise ValueError("Working source changed since snapshot")
    if seal_record["source_runtime"] != runtime_manifest():
        raise ValueError("Runtime mismatch")
    if (directory / "final_opened.json").exists():
        raise ValueError("Final panel already marked opened")
    return dict(verified=True, protocol_hash=validation["protocol_hash"], seal_sha256=file_hash(directory / "seal.json"),
                source_files=len(source), historical_files=len(ledger["artifacts"]),
                native_episodes_executed=0, main_training_started=False, final_opened=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inventory", "review", "seal", "verify"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--inventory", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.command == "inventory":
        inventory(args.output)
    elif args.command == "verify":
        print(json.dumps(verify(args.output), indent=2))
    elif args.command == "review":
        if args.inventory is None:
            parser.error("--inventory is required")
        review_inventory(args.inventory, args.output)
    else:
        if args.inventory is None:
            parser.error("--inventory is required")
        seal(args.inventory, args.output)


if __name__ == "__main__":
    main()
