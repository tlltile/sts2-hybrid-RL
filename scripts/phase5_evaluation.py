"""Pre-registered frozen V1 hybrid evaluation. No training or V2 modifications."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import re
import struct
from time import perf_counter
import traceback
import zipfile

import numpy as np

from scripts.decision_diagnostics import sha, write
from sts2_env.gym_env.boss_prefix import (
    NativeCollector, STRATEGY_VERSION, LIMITS, make_env, native_step, state_record, boss_entry,
)
from sts2_env.gym_env.decision_diagnostics import check_seed, digest

SEEDS = tuple(range(770000, 770040))
HISTORICAL = Path("output/diagnostics/boss_prefix_collection_03")
AUDIT = Path("output/diagnostics/acquired_build_audit_04")
EXCLUDED = {".git", ".venv", ".python-runtime", "__pycache__", "node_modules"}


def now():
    return datetime.now(timezone.utc).isoformat()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sources():
    return {str(p): sha(p) for root in (Path("sts2_env"), Path("scripts")) for p in root.rglob("*")
            if p.is_file() and p.suffix in (".py", ".json")}


def verify_hashes(mapping):
    drift = [p for p,h in mapping.items() if not Path(p).is_file() or sha(p) != h]
    if drift:
        raise ValueError("Frozen input/source drift: " + repr(drift[:8]))


def _text_bytes(data):
    encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    value = data.decode(encoding)
    if any(ord(c) < 32 and c not in "\n\r\t\x1b\f" for c in value):
        raise ValueError("Control bytes in purported text")
    return value


def _seed_numbers(value, targets, context=""):
    """Catch numeric seed fields (including JSON 770001.0), not time fractions."""
    result = []
    if isinstance(value, dict):
        for key, child in value.items():
            result.extend(_seed_numbers(child, targets, context+"/"+key))
    elif isinstance(value, list):
        for child in value:
            result.extend(_seed_numbers(child, targets, context))
    elif "seed" in context.lower() and isinstance(value, (int, float)) and not isinstance(value, bool) and value in targets:
        result.append(("structured:"+context, str(int(value))))
    return result


def _event_texts(data):
    """Validate full TFRecord framing/CRCs; do not silently stop on a bad tail."""
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.tensorflow_stub.pywrap_tensorflow import masked_crc32c
    offset, rows = 0, []
    while offset < len(data):
        if offset+12 > len(data):
            raise ValueError("Truncated TensorBoard record header")
        length = struct.unpack("<Q", data[offset:offset+8])[0]
        if masked_crc32c(data[offset:offset+8]) != struct.unpack("<I", data[offset+8:offset+12])[0]:
            raise ValueError("TensorBoard header CRC mismatch")
        end = offset+12+length
        if end+4 > len(data) or masked_crc32c(data[offset+12:end]) != struct.unpack("<I", data[end:end+4])[0]:
            raise ValueError("Truncated/corrupt TensorBoard payload")
        rows.append((f"event:{len(rows)}", str(Event.FromString(data[offset+12:end]))))
        offset = end+4
    return rows


def _scan_payload(path, data, targets):
    """Identify format from bytes. Return texts, numeric hits, issues and format."""
    texts, numbers, issues = [], [], []
    if "tfevents" in path.name:
        try:
            return _event_texts(data), numbers, issues, "tensorboard-tfrecord"
        except Exception as exc:
            return texts, numbers, [repr(exc)], "invalid-tfrecord"
    if zipfile.is_zipfile(io.BytesIO(data)):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                members = archive.namelist()
                bad = archive.testzip()
                if bad:
                    raise ValueError("Archive CRC failure: "+bad)
                sb3 = "data" in members and "policy.pth" in members
                numpy_archive = bool(members) and all(m.endswith(".npy") for m in members)
                if numpy_archive:
                    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
                        for key in arrays.files:
                            try:
                                array = arrays[key]
                                if array.dtype.kind in "iuf":
                                    numbers.extend(("npz:"+key, str(int(n))) for n in np.intersect1d(array, list(targets)))
                                elif array.dtype.kind in "US":
                                    texts.append(("npz:"+key, "\n".join(map(str, array.ravel()))))
                                elif array.dtype.kind != "b":
                                    issues.append("Unrecognized NPZ dtype: "+key+" "+str(array.dtype))
                            except ValueError as exc:
                                issues.append("Unreadable NPZ member (no pickle loading): "+key+" "+str(exc))
                    return texts, numbers, issues, "numpy-archive"
                for member in members:
                    if member.endswith("/"):
                        continue
                    payload = archive.read(member)
                    try:
                        text = _text_bytes(payload)
                        if member == "data" or member.endswith(".json"):
                            numbers.extend(_seed_numbers(json.loads(text), targets, member))
                        texts.append(("zip:"+member, text))
                    except (UnicodeError, ValueError) as exc:
                        # Tensor weights/pickles are not seed execution metadata.
                        # Only recognize them within a validated SB3 archive.
                        if not (sb3 and member.endswith(".pth")):
                            issues.append("Unrecognized/unreadable archive member: "+member+" "+repr(exc))
                return texts, numbers, issues, "sb3-archive" if sb3 else "zip-archive"
        except Exception as exc:
            return texts, numbers, [*issues, repr(exc)], "invalid-archive"
    try:
        text = _text_bytes(data)
        if path.suffix == ".json":
            numbers.extend(_seed_numbers(json.loads(text), targets))
        texts.append(("file", text))
        return texts, numbers, issues, "text-with-zip-extension" if path.suffix == ".zip" else "text"
    except (UnicodeError, ValueError) as exc:
        # Do not treat an unreadable relevant artifact as proof of no seed use.
        texts.append(("binary-printable", data.decode("utf-8", errors="ignore")))
        return texts, numbers, [repr(exc)], "unrecognized-binary-or-malformed-text"


def _reference_classification(context, *, source=False):
    """Classify a single reference; a proposal never exempts the rest of a file."""
    # Remove explicit negatives before looking for positive execution evidence.
    positive = re.sub(r"\b(?:no|not|never)\s+[^.\n;]*?\b(?:executed|run|launched)\b",
                      "", context, flags=re.I)
    if re.search(r"\b(?:executed|completed|episode_reward|terminal_status|act1_clear|boss_defeat)\b|\b(?:seed|runtime)\s*[:=]", positive, re.I):
        return "genuine-execution", "Execution field or affirmative execution evidence"
    if re.search(r"`\d+` is embedded\s+inside an? observation SHA256", context):
        return "incidental-numeric-text", "Documentation explicitly identifies a numeric substring inside an observation hash"
    if re.search(r"^\s*[A-Z_]*SEEDS\s*=\s*(?:tuple\()?range\(", context):
        return "documented-declaration", "Static seed-range constant, not an execution call"
    if re.search(r"\b(?:proposed|planned|future|predeclare|preregister|preregistered|preregistering|preregistration|registration|not executed|not evidence|no .*executed|unexecuted|not independent)\b", context, re.I):
        return "documented-declaration", "Explicit proposal, nonexecution or future registration context"
    if source:
        return "source-or-doc-declaration", "Source/document reference, retained for inspection"
    return "ambiguous-reference", "No explicit declaration or execution evidence; manual review required"


def _json_references(value, pattern, targets, context="", declaration=None, test_metadata=False):
    """Walk fields independently, including mixed receipts with added actual runs."""
    if isinstance(value, dict):
        receipt = (value.get("schema") in ("phase5-seed-novelty-2", "phase5-seed-novelty-3")
                   and value.get("executed_seeds") == [] and isinstance(value.get("census"), dict))
        candidate = (value.get("status") == "not_executed_gate_blocked"
                     and all(value.get(k) is None for k in (
                         "boss_entry", "act1_clear", "replay", "terminal_status", "run_decisions",
                         "runtime_seconds", "termination_reason", "replays", "trace_sha256")))
        registration = (value.get("schema") == "phase5-corrected-frozen-v1-1"
                        and value.get("gates_passed") is True and value.get("no_training") is True)
        for key, child in value.items():
            reason = declaration
            if receipt and key in {"targets_external", "targets_native", "hits", "artifact_blockers", "verification_issues", "census"}:
                reason = "search-receipt-declaration"
            elif candidate and key in {"seed", "native_seed"}:
                reason = "documented-declaration"
            elif registration and key in {"seeds", "native_seeds"}:
                reason = "documented-declaration"
            elif value.get("panel_executed") is False and key == "novelty":
                reason = "documented-declaration"
            elif (value.get("panel_executed") is False and value.get("executed_attempts") == 0
                  and re.fullmatch(r"[0-9a-f]{64}", str(value.get("novelty_receipt_sha256", "")))
                  and key in {"blockers", "original_report_reference_classifications"}):
                reason = "search-receipt-declaration"
            yield from _json_references(child, pattern, targets, context+"/"+key, reason)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _json_references(child, pattern, targets, context+f"/{index}", declaration, test_metadata)
    else:
        tokens = pattern.findall(str(value))
        if "seed" in context.lower() and isinstance(value, (int, float)) and not isinstance(value, bool) and value in targets:
            tokens.append(str(int(value)))
        for token in sorted(set(tokens)):
            classification, reason = _reference_classification(context+"="+str(value))
            if declaration:
                classification, reason = declaration, "Scoped candidate/reference metadata; not an execution field"
            elif (test_metadata and isinstance(value, str) and re.fullmatch(
                    r"(?:[^:\r\n]+/)*test_[^/:\r\n]+\.py::(?:Test\w+::)?test_\w+(?:\[[^\r\n]*\])?", value)):
                classification, reason = "test-collection-metadata", "Pytest cache collection node ID; parameter text is a fixture label, not a run record"
            yield dict(member="structured:"+context, tokens=[token], context=str(value),
                       classification=classification, reason=reason)


def novelty_search(exclude=None):
    """Whole-project artifact census, including ignored output and archive metadata.

    Dependencies/git caches are excluded, not experiment outputs. Source/docs
    declarations are not executions. Integer tokens exclude float fractions and
    hash substrings; seed-bearing NPZ arrays and ZIP JSON metadata are inspected.
    """
    native = [check_seed(seed) for seed in SEEDS]
    targets = set(SEEDS) | set(native)
    if len(targets) != 80:
        raise ValueError("Panel external/native seed collision")
    pattern = re.compile(r"(?<![A-Za-z0-9_.])(?:"+"|".join(map(str, sorted(targets)))+r")(?![A-Za-z0-9_.])")
    census, hits, blockers, binary, issues, formats = {}, [], [], [], [], Counter()
    excluded_path = Path(exclude).resolve() if exclude else None
    def walk_error(exc):
        issues.append(dict(path=str(exc.filename), error=repr(exc)))
    for base, dirs, names in os.walk(".", followlinks=False, onerror=walk_error):
        dirs[:] = [d for d in dirs if d not in EXCLUDED and
                   (excluded_path is None or (Path(base)/d).resolve() != excluded_path)]
        for directory in list(dirs):
            candidate = Path(base)/directory
            if candidate.is_symlink() or candidate.is_junction():
                issues.append(dict(path=str(candidate), error="Directory link not followed; census incomplete"))
                dirs.remove(directory)
        for name in names:
            path = Path(base)/name
            is_artifact = path.parts[0] == "output" or "baselines" in path.parts
            try:
                data = path.read_bytes()
                census[str(path)] = __import__("hashlib").sha256(data).hexdigest()
            except OSError as exc:
                census[str(path)] = None
                if is_artifact:
                    issues.append(dict(path=str(path), error=repr(exc)))
                continue
            texts, numeric, file_issues, fmt = _scan_payload(path, data, targets)
            formats[fmt] += 1
            if fmt not in ("text", "text-with-zip-extension"):
                binary.append(str(path))
            if is_artifact:
                issues.extend(dict(path=str(path), error=error) for error in file_issues)
            references = []
            for member, text in texts+[("path", str(path))]:
                if not pattern.search(text):
                    continue
                try:
                    document = json.loads(text) if member != "path" else None
                except ValueError:
                    document = None
                if isinstance(document, (dict, list)):
                    test_metadata = (path.name == "nodeids" and path.parent.name == "cache"
                                     and path.parent.parent.name == "v" and ".pytest_cache" in path.parts
                                     and isinstance(document, list))
                    references.extend(_json_references(document, pattern, targets, test_metadata=test_metadata))
                    continue
                for line, context in enumerate(text.splitlines(), 1):
                    found = pattern.findall(context)
                    if found:
                        if path.suffix == ".md" and re.search(r"`\d+` is embedded", context):
                            context = "\n".join(text.splitlines()[line-1:line+2])
                        classification, reason = _reference_classification(context,
                            source=not is_artifact and path.suffix in {".py", ".md", ".rst", ".toml"})
                        references.append(dict(member=member, line=line, tokens=sorted(set(found)),
                            context=context, classification=classification, reason=reason))
            # Numeric array/float metadata may have no matching integer text.
            for member, value in numeric:
                if not any(value in h["tokens"] for h in references):
                    references.append(dict(member=member, tokens=[value], context=member+"="+value,
                        classification="genuine-execution", reason="Numeric seed-bearing artifact metadata"))
            for reference in references:
                hit = dict(path=str(path), **reference)
                hits.append(hit)
                if (hit["classification"] == "ambiguous-reference" or
                    hit["classification"] == "genuine-execution" and (is_artifact or path.suffix != ".py")):
                    blockers.append(hit)
    return dict(schema="phase5-seed-novelty-3", executed_seeds=[], checked_at=now(), targets_external=list(SEEDS), targets_native=native,
                files=len(census), census=census, hits=hits, artifact_blockers=blockers,
                binary_files=binary, formats=dict(formats), verification_issues=issues,
                novelty_established=not blockers and not issues, exclusions=sorted(EXCLUDED),
                limits="No claim about deleted/external/unrecorded experiments; object pickle/tensor contents are not executed. "
                       "Monitor/JSON/CSV/logs, paths, printable binary metadata, ZIP data JSON and numeric NPZ arrays searched.")


def strict_clear(info, reward, done, truncated, mgr, combat):
    return bool(info.get("is_success") is True and info.get("boss_defeated") is True and
        info.get("termination_reason") == "act1_boss_defeated" and reward == 1 and done and not truncated and
        combat is not None and combat.is_over and combat.player_won and combat.player.current_hp > 0 and
        mgr.run_state.player.current_hp > 0 and mgr.run_state.current_act_index == 0 and
        mgr._current_room_type.name == "BOSS" and not mgr.is_over)


def execute(seed, model, trace, *, expected_actions=None):
    """One complete native Act 1 attempt; exceptions become explicit failed rows."""
    check_seed(seed)
    start = perf_counter()
    env = make_env()
    controller = NativeCollector(model, strategy="survival")
    row = dict(seed=seed, native_seed=check_seed(seed), terminal_status="infrastructure_error",
               boss_type=None, boss_entry=False, boss_defeat=False, act1_clear=False,
               floor=0, remaining_hp=None, run_decisions=0, error=None)
    receipts = []
    last_combat = None
    try:
        obs, _ = env.reset(seed=seed)
        mgr = env.unwrapped._mgr
        # Evaluation metadata only; never supplied to controller/model.
        boss_setup = mgr.run_state.act_rooms[0].boss
        row["boss_type"] = boss_setup.__name__ if boss_setup else None
        with trace.open("x", encoding="utf-8") as stream:
            while True:
                before = state_record(env)
                if boss_entry(env):
                    row["boss_entry"] = True
                last_combat = mgr.get_combat_state()
                action, source = controller.choose(env, obs)
                mask = env.action_masks()
                if not 0 <= action < len(mask) or not mask[action]:
                    raise ValueError("Frozen controller emitted an illegal action")
                index = row["run_decisions"]
                if expected_actions is not None and (index >= len(expected_actions) or action != expected_actions[index]):
                    raise ValueError(f"Historical frozen agent action drift at {index}")
                obs, reward, done, truncated, info = native_step(env, action)
                row["run_decisions"] += 1
                after = state_record(env)
                signature = digest(dict(state=after, observation=obs.tolist(),
                    legal=np.flatnonzero(env.action_masks()).tolist(), reward=reward, done=done, truncated=truncated))
                receipt = dict(step=row["run_decisions"], action=action, source=source,
                    before=before, mask=np.flatnonzero(mask).tolist(), after=after,
                    observation_sha256=__import__("hashlib").sha256(obs.tobytes()).hexdigest(),
                    signature=signature, reward=reward, done=done, truncated=truncated,
                    info={k:v for k,v in info.items() if k != "action_mask"})
                stream.write(json.dumps(receipt)+"\n")
                receipts.append(receipt)
                row.update(floor=after["public"]["floor"], remaining_hp=after["public"]["hp"],
                           boss_defeat=bool(info.get("boss_defeated", False)))
                if done or truncated:
                    clear = strict_clear(info, reward, done, truncated, mgr, last_combat)
                    if bool(info.get("is_success")) != clear:
                        raise ValueError("Native success flags violate strict Phase 5 criterion")
                    row.update(act1_clear=clear, termination_reason=info.get("termination_reason"),
                        terminal_status="act1_clear" if clear else "timeout" if truncated or info.get("termination_reason") == "combat_timeout"
                        else "boss_death" if row["boss_entry"] and info.get("termination_reason") == "death"
                        else "pre_boss_death" if info.get("termination_reason") == "death" else "run_failure",
                        final_combat_hp=last_combat.player.current_hp if last_combat else None,
                        final_enemies=[dict(id=e.monster_id, hp=e.current_hp) for e in last_combat.enemies] if last_combat else [],
                        final_state_sha256=digest(after))
                    break
        if expected_actions is not None and row["run_decisions"] != len(expected_actions):
            raise ValueError("Historical trajectory length drift")
    except Exception as exc:
        row.update(terminal_status="infrastructure_error", act1_clear=False,
                   error=repr(exc), traceback=traceback.format_exc())
        if "before" in locals():
            row["failed_attempt"] = dict(before=before, action=locals().get("action"),
                                         source=locals().get("source"))
    finally:
        env.close()
    row["runtime_seconds"] = perf_counter()-start
    row["trace_sha256"] = sha(trace) if trace.exists() else None
    return row, receipts


def replay(seed, receipts, *, model=None):
    """Fresh full-prefix replay; optional frozen inference repeat as second receipt."""
    check_seed(seed)
    env = make_env()
    start = perf_counter()
    try:
        obs, _ = env.reset(seed=seed)
        controller = NativeCollector(model, strategy="survival") if model is not None else None
        for index, receipt in enumerate(receipts):
            if digest(state_record(env)) != digest(receipt["before"]):
                raise ValueError(f"Replay before-state drift at {index}")
            if np.flatnonzero(env.action_masks()).tolist() != receipt["mask"]:
                raise ValueError(f"Replay mask drift at {index}")
            action = receipt["action"]
            if controller is not None and controller.choose(env, obs) != (action, receipt["source"]):
                raise ValueError(f"Frozen inference repeat drift at {index}")
            obs, reward, done, truncated, info = native_step(env, action)
            signature = digest(dict(state=state_record(env), observation=obs.tolist(),
                legal=np.flatnonzero(env.action_masks()).tolist(), reward=reward, done=done, truncated=truncated))
            if signature != receipt["signature"]:
                raise ValueError(f"Replay after-state/observation/reward/end drift at {index}")
            if (done or truncated) and index != len(receipts)-1:
                raise ValueError("Replay terminated before recorded end")
        return dict(verified=True, mode="frozen-inference-repeat" if model is not None else "fixed-action",
                    steps=len(receipts), transcript_sha256=digest([r["signature"] for r in receipts]),
                    runtime_seconds=perf_counter()-start)
    finally:
        env.close()


def wilson(wins, n):
    if n == 0:
        return None
    z = 1.959963984540054
    p = wins/n
    center = (p+z*z/(2*n))/(1+z*z/n)
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0., center-half), min(1., center+half)]


def summary(rows):
    if [r["seed"] for r in rows] != list(SEEDS):
        raise ValueError("Primary denominator must contain the exact 40 registered seeds")
    verified_wins = sum(r["act1_clear"] and r.get("replay_integrity") for r in rows)
    entries = sum(r["boss_entry"] for r in rows)
    return dict(primary_denominator=40, verified_clears=verified_wins, clear_rate=verified_wins/40,
        clear_wilson95=wilson(verified_wins, 40), boss_entries=entries, entry_rate=entries/40,
        entry_wilson95=wilson(entries, 40), conditional_boss_clear_rate=verified_wins/entries if entries else None,
        conditional_boss_wilson95=wilson(verified_wins, entries),
        statuses=dict(Counter(r["terminal_status"] for r in rows)),
        replay_verified=sum(bool(r.get("replay_integrity")) for r in rows),
        replay_discrepancies=sum(r.get("terminal_status") == "replay_discrepancy" for r in rows),
        by_boss={boss: dict(n=sum(r["boss_type"] == boss for r in rows),
            entries=sum(r["boss_entry"] for r in rows if r["boss_type"] == boss),
            clears=sum(r["act1_clear"] and r.get("replay_integrity") for r in rows if r["boss_type"] == boss))
            for boss in sorted({r["boss_type"] for r in rows if r["boss_type"] is not None})}, runs=rows)


def model_load(provenance):
    import torch
    from sb3_contrib import MaskablePPO
    from sts2_env.gym_env.hp_curriculum import policy_digest
    torch.set_num_threads(1)
    verify_hashes({provenance["checkpoint"]: provenance["checkpoint_sha256"]})
    model = MaskablePPO.load(provenance["checkpoint"], device="cpu")
    if model.observation_space.shape != (217,) or model.action_space.n != 115 or policy_digest(model) != provenance["policy_sha256"]:
        raise ValueError("Frozen model interface/tensor provenance failure")
    return model


def prepare(output):
    output = Path(output).resolve()
    if output.parent != Path("output/diagnostics").resolve() or output.exists():
        raise ValueError("Require a fresh immediate child of output/diagnostics")
    output.mkdir()
    try:
        provenance = load(HISTORICAL / "manifest.json")
        verify_hashes(provenance["source"])
        verify_hashes(load(AUDIT / "manifest.json")["sources"])
        if provenance["strategy"] != STRATEGY_VERSION or provenance["limits"] != LIMITS:
            raise ValueError("Frozen controller version/limits mismatch")
        novelty = novelty_search(exclude=output)
        write(output / "seed_novelty.json", novelty)
        if novelty["artifact_blockers"] or novelty["verification_issues"]:
            raise ValueError("Seed novelty gate failed: artifact seed references or explicit format/readability issues; do not execute")
        protected = {str(p): sha(p) for root in (Path("output"), Path("docs/baselines")) for p in root.rglob("*")
                     if p.is_file() and output not in p.resolve().parents}
        model = model_load(provenance)
        original = load(HISTORICAL / "run_760016.json")
        terminal = load(AUDIT / "terminal_760016.json")
        expected = original["actions"]+terminal["actions"]
        verified, receipts = execute(760016, model, output / "verification_760016.jsonl", expected_actions=expected)
        if not verified["act1_clear"] or verified["final_combat_hp"] != terminal["final_combat_hp"] or digest(receipts[-1]["after"]) != digest(terminal["final"]):
            raise ValueError("Original 760016 frozen-agent success failed independent verification")
        if [r["signature"] for r in receipts[:len(original["actions"])]] != original["transitions"][:len(original["actions"])]:
            raise ValueError("Original full native prefix signature drift")
        verified["replays"] = [replay(760016, receipts), replay(760016, receipts, model=model)]
        write(output / "verification_760016.json", verified)
        verify_hashes(protected)
        plan = dict(schema="phase5-frozen-v1-1", preregistered_at=now(), seeds=list(SEEDS), primary_denominator=40,
            native_seeds=[check_seed(seed) for seed in SEEDS], gates_passed=True,
            historical_opened_panel=dict(n=20, clears=1, boss_entries=14, boss_deaths=13, pre_boss_deaths=6),
            agent=provenance, frozen_sources=sources(), protected=protected,
            execution=dict(strategy="survival", device="cpu", deterministic=True, scalar=True, torch_threads=1,
                           run_observations=237, run_actions=157, combat_observations=217, combat_actions=115, limits=LIMITS),
            strict_success="native Act 1 boss victory + living player + is_success=True + boss_defeated=True + "
                           "termination_reason=act1_boss_defeated + terminated + reward1 + no truncation; no Act2 proxy",
            replay="fresh complete fixed-action and frozen-inference repeats, all state/RNG/observation/mask/reward/end signatures",
            reliability_checkpoint="After exactly first10: report only; no tuning/replacements/inference or controller changes",
            failures="All40 retained; infrastructure errors/timeouts/replay discrepancies score zero. No seed replacement. "
                     "Source/agent drift stops further simulation, remaining slots explicitly infrastructure_error/unexecuted.",
            limitations=["Known V2 choice aliasing and acquired inventory omissions unchanged; V2 not evaluated",
                         "Shop purchase overflow unchanged; frozen controller leaves shops",
                         "40 fixed seeds, common pretrained policy, no training replication; Wilson intervals assume exchangeable independent run seeds"],
            versions={name: importlib.metadata.version(name) for name in ("numpy", "gymnasium", "torch", "stable-baselines3", "sb3-contrib")},
            novelty_receipt_sha256=sha(output / "seed_novelty.json"),
            original_verification_sha256=sha(output / "verification_760016.json"), trained=False, assessment_used=False)
        write(output / "preregistration.json", plan)
        write(output / "preregistration_receipt.json", dict(sha256=sha(output / "preregistration.json"), ready=True))
        print("All verification gates passed; all40 seeds registered; panel not executed.", flush=True)
    except Exception as exc:
        write(output / "gate_failure.json", dict(error=repr(exc), traceback=traceback.format_exc(), panel_executed=False))
        raise


def evaluate(output):
    from sts2_env.gym_env.hp_curriculum import policy_digest
    output = Path(output).resolve()
    plan = load(output / "preregistration.json")
    if sha(output / "preregistration.json") != load(output / "preregistration_receipt.json")["sha256"] or not plan["gates_passed"]:
        raise ValueError("Unsealed pre-registration")
    if plan["seeds"] != list(SEEDS) or (output / "execution_started.json").exists():
        raise ValueError("Panel mismatch or execution already started; never resume/overwrite")
    verify_hashes(plan["frozen_sources"])
    verify_hashes(plan["protected"])
    novelty = novelty_search(exclude=output)
    if novelty["artifact_blockers"] or novelty["verification_issues"]:
        raise ValueError("Seed novelty changed after registration; stop before panel")
    model = model_load(plan["agent"])
    write(output / "execution_started.json", dict(at=now(), preregistration_sha256=sha(output / "preregistration.json"),
          repeated_seed_search_sha256=digest(novelty)))
    rows = []
    fatal = None
    for seed in SEEDS:
        try:
            if fatal:
                raise RuntimeError("Unexecuted after integrity drift: "+fatal)
            verify_hashes(plan["frozen_sources"])
            if policy_digest(model) != plan["agent"]["policy_sha256"]:
                fatal = "policy tensor drift"
                raise RuntimeError(fatal)
            row, receipts = execute(seed, model, output / f"seed_{seed}.jsonl")
            replays = []
            for replay_model in (None, model):
                try:
                    replays.append(replay(seed, receipts, model=replay_model))
                except Exception as exc:
                    replays.append(dict(verified=False, error=repr(exc), traceback=traceback.format_exc()))
            row["replays"] = replays
            row["replay_integrity"] = all(r["verified"] for r in replays) and row["terminal_status"] != "infrastructure_error"
            if not all(r["verified"] for r in replays) and row["terminal_status"] != "infrastructure_error":
                row.update(terminal_status="replay_discrepancy", act1_clear=False)
        except Exception as exc:
            row = dict(seed=seed, native_seed=check_seed(seed), terminal_status="infrastructure_error", boss_type=None,
                boss_entry=False, boss_defeat=False, act1_clear=False, floor=None, remaining_hp=None,
                run_decisions=0, runtime_seconds=0, replay_integrity=False, error=repr(exc))
            if "Frozen input/source drift" in str(exc):
                fatal = str(exc)
        row["agent_preregistration_sha256"] = sha(output / "preregistration.json")
        rows.append(row)
        write(output / f"result_{seed}.json", row)
        print(json.dumps({k:row[k] for k in ("seed", "terminal_status", "boss_entry", "act1_clear", "run_decisions", "replay_integrity")}), flush=True)
        if len(rows) == 10:
            write(output / "first10_reliability.json", dict(report_only=True, no_adaptation=True,
                statuses=dict(Counter(r["terminal_status"] for r in rows)),
                replay_verified=sum(r["replay_integrity"] for r in rows), next_seed=SEEDS[10]))
    report = summary(rows)
    write(output / "summary.json", report)
    verify_hashes(plan["protected"])
    verify_hashes(plan["frozen_sources"])
    if policy_digest(model) != plan["agent"]["policy_sha256"]:
        raise RuntimeError("Frozen policy changed")
    write(output / "preservation.json", dict(files=len(plan["protected"]), unchanged=True, source_unchanged=True,
          policy_unchanged=True, preregistration_unchanged=sha(output / "preregistration.json") == load(output / "preregistration_receipt.json")["sha256"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "run"), required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    (prepare if args.stage == "prepare" else evaluate)(args.output_dir)
