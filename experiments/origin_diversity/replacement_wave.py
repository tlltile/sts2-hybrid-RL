"""Phase 8E-6 one-shot exploratory replacement. Preparation is metadata only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import MappingProxyType
import zipfile

from experiments.origin_diversity import development_wave as wave
from experiments.origin_diversity.combat_admission import CombatAuthority, VERSION as COMBAT_VERSION
from experiments.origin_diversity.evaluation import write
from experiments.origin_diversity.development_reuse import Authority, Ticket, constructor_identity, inventory, load, runtime, sha
from experiments.origin_diversity.contracts import CHECKPOINTS, LEARNERS, ValidatedStudy, digest, require
from experiments.origin_diversity.training import error_record, verify_snapshot
from experiments.origin_diversity.event_admission import EVIDENCE, EVIDENCE_SHA, EventCatalog, VERSION as EVENT_VERSION
from experiments.origin_diversity.recovery_state import FORENSIC_SHA, PARENT_SHA, PARENT_SEAL_SHA

ROOT = Path(__file__).resolve().parents[2]
VERSION = "phase8e6-replacement-development-wave-1"
PROTOCOL = ROOT / "output/phase8e6_replacement_protocol_v1"
OUTPUT = ROOT / "output/phase8e6_replacement_wave_v1"
PARENT = ROOT / "output/phase8d_diversity_protocol_v1"
RECOVERY = ROOT / "output/phase8e_recovery_protocol_v1"
TRAINING = ROOT / "output/phase8e_recovery_training_v1"
PARENT_RUN = ROOT / "output/phase8d_diversity_training_v1"
RECOVERY_SHA = "48aa2d062c061bdcd1df60b6e09e070762b768619aefcf9c5f0829fed17d4b86"
RECOVERY_SEAL = "b6f7fac3c019e11f3acc62054ab4dcf5c84bdd65b58f7743ad8fc5dc4890abfb"
RULE = dict(version=VERSION, low=1900000000, high=1910000000, step=6180339,
            order="first admissible in modular permutation, master then sealed case order")
ADMISSION = dict(event=EVENT_VERSION, combat=COMBAT_VERSION, evidence_sha256=EVIDENCE_SHA)
ANALYSIS = dict(
    primary="Exploratory Sparse128 minus Sparse64 boss-clear rate at update 032, paired by root and common origin",
    secondary="All five checkpoint curves, return, floor, card choices/Skip, and boss entry versus boss clear",
    uncertainty="Within-root discordances and exact McNemar with Holm over three roots; joint origin bootstrap "
                "preserves pairing across roots; report root differences and cross-root sensitivity",
    accounting="Report completed, errors, unsupported, timeout and not-run; infer only on a complete wave",
    interpretation="No old wave outcomes, checkpoint selection, independent-final claims or pooling as 384 learners",
)
COMPANIONS = {"allocation_rule.json", "manifest.json", "cases.json", "scalar_ledger.jsonl",
              "owner_reservations.json", "carry_forward.json", "historical_inventory.json",
              "checkpoint_roles.json", "runtime.json", "source_snapshot.zip"}


def checked(path, expected):
    require(sha(path) == expected, f"SHA256 mismatch: {path}")


def canonical_paths():
    require(PROTOCOL.resolve() == PROTOCOL and OUTPUT.resolve() == OUTPUT,
            "Noncanonical replacement destination")


def unopened():
    canonical_paths()
    require(not any(path.exists() for path in (OUTPUT, PROTOCOL / "wave_opened.json",
                                             PROTOCOL / "STOP_FOR_REVIEW.json")),
            "Replacement already opened or stopped; no retry")


def old_release(directory, manifest_sha, seal_sha):
    checked(directory / "seal.json", seal_sha)
    checked(directory / "manifest.json", manifest_sha)
    for name, expected in load(directory / "seal.json")["artifacts"].items():
        checked(directory / name, expected)
    return load(directory / "manifest.json")


def checkpoint_metadata(parent, recovery, owners):
    forensic = ROOT / "docs/phase8e1_failure_evidence_v1.json"
    checked(forensic, FORENSIC_SHA)
    old = PARENT_RUN / LEARNERS[0]
    evidence = load(forensic)
    for name, key in (("output_hashes.json", "output_index_sha256"),
                      ("receipt.json", "learner_receipt_sha256"),
                      ("runtime_rng_registry.json", "runtime_registry_sha256")):
        checked(old / name, evidence[key])
    parent_index = load(old / "output_hashes.json")
    parent_registry = load(old / "runtime_rng_registry.json")
    require(parent_registry == recovery["owner_continuity"]
            and all(owners.get(k) == v for k, v in parent_registry.items()), "Parent owner continuity")
    require(all(recovery[k] == parent[k] for k in ("learners", "initializations", "training_pool",
                "training_projections", "native_origins", "frozen", "runtime")), "Matched training identity drift")
    for init in recovery["initializations"]:
        checked(ROOT / init["artifact"], init["artifact_sha256"])
    bindings, closures = [], {}
    allowed = {f"phase8-matched-training-origin:{o}" for o in recovery["training_pool"]}
    for learner in LEARNERS:
        child = TRAINING / learner
        marker = RECOVERY / f"{learner}_complete.json"
        closure = load(marker)
        require(closure["manifest_sha256"] == RECOVERY_SHA, "Learner closure provenance")
        checked(child / "output_hashes.json", closure["output_index_sha256"])
        checked(child / "receipt.json", closure["receipt_sha256"])
        index = load(child / "output_hashes.json")
        receipt = load(child / "receipt.json")
        start = 1024 if learner == LEARNERS[0] else 0
        require(receipt["status"] == "complete" and receipt["episodes"] == 2048
                and receipt["updates"] == 32 and receipt["parent_complete_runs"] == start
                and receipt["child_complete_runs"] == 2048 - start
                and receipt["manifest_sha256"] == RECOVERY_SHA
                and receipt["learner"] == learner and receipt["frozen_combat_verified"],
                "Incomplete or foreign training closure")
        checked(child / "runtime_rng_registry.json", index["runtime_rng_registry.json"])
        registry = load(child / "runtime_rng_registry.json")
        require(all(registry.get(k) == v for k, v in owners.items())
                and all(v in allowed for k, v in registry.items() if k not in owners), "Runtime owner drift")
        owners = registry
        closures[learner] = dict(closure_sha256=sha(marker), **closure,
                                 runtime_registry_sha256=index["runtime_rng_registry.json"])
        for update in CHECKPOINTS:
            name = f"checkpoint_{update:03}.pt"
            is_parent = learner == LEARNERS[0] and update <= 16
            path = (old if is_parent else child) / name
            key = f"{learner}/{name}" if is_parent else name
            source = parent_index if is_parent else index
            sidecar = Path(str(path) + ".sha256")
            expected = source[key]
            checked(path, expected)
            checked(sidecar, source[key + ".sha256"])
            require(sidecar.read_text().strip() == expected, "Checkpoint sidecar identity")
            bindings.append(dict(learner=learner, checkpoint=update, path=str(path), sha256=expected,
                                 sidecar_sha256=source[key + ".sha256"],
                                 provenance_sha256=PARENT_SHA if is_parent else RECOVERY_SHA))
    require([{k: b[k] for k in ("learner", "checkpoint", "path")} for b in bindings]
            == recovery["checkpoint_mapping"], "Exact parent/child checkpoint mapping")
    return bindings, closures, owners


def historical_inventory(evidence):
    current = inventory(ROOT)
    # Only exact, independently authenticated protocol additions may differ
    # from the original ownership inventory. Ignore this release's own files.
    keys = ("manifest.json", "owner_reservations.json", "prospective_allocations.jsonl")
    for name in keys:
        current.pop((PROTOCOL / name).relative_to(ROOT).as_posix(), None)
    old_additions = {(p / n).relative_to(ROOT).as_posix() for p in (PARENT, RECOVERY) for n in keys}
    require(set(current) == set(evidence["inventory"]) | old_additions
            and all(current[k] == v for k, v in evidence["inventory"].items()),
            "Unknown or changed historical ownership inventory")
    return current


def source_bindings(recovery, catalog):
    sources = dict(recovery["source_bindings"])
    for name, expected in catalog.bindings.items():
        if name.startswith("sts2_env/"):
            require(sources.get(name, expected) == expected, "Event source binding conflict")
            sources[name] = expected
    for name in ("experiments/origin_diversity/combat_admission.py", "experiments/origin_diversity/replacement_wave.py",
                 "tests/test_phase8e6_replacement_wave.py", "tests/test_phase8e5_combat_admission.py"):
        sources[name] = sha(ROOT / name)
    for name, expected in sources.items():
        checked(ROOT / name, expected)
    return sources


def metadata():
    parent = old_release(PARENT, PARENT_SHA, PARENT_SEAL_SHA)
    recovery = old_release(RECOVERY, RECOVERY_SHA, RECOVERY_SEAL)
    for name, expected in recovery["artifact_bindings"].items():
        checked(ROOT / name, expected)
    checked(ROOT / EVIDENCE, EVIDENCE_SHA)
    evidence = load(ROOT / EVIDENCE)
    historical = historical_inventory(evidence)
    history = set()
    # These are sealed exclusion identities only. No final episodes or results are read.
    for name in evidence["history_inputs"]:
        checked(ROOT / name, evidence["bindings"][name])
        history.update(map(int, load(ROOT / name)))
    require(len(history) == evidence["history_count"]
            and digest(sorted(history)) == evidence["history_digest"], "Retained history drift")
    hard = frozenset(load(ROOT / evidence["hard_input"]))
    base = Authority(ROOT, evidence, history, hard)
    catalog = EventCatalog.load(ROOT)
    sources = source_bindings(recovery, catalog)
    carry = load(RECOVERY / "owner_reservations.json")
    bindings, closures, owners = checkpoint_metadata(parent, recovery, carry)
    require(len(owners) == 1055292 and len(carry) == 1055280, "Committed owner totals")
    require(tuple(base.scopes) == tuple(row["external_origin"]
            for row in recovery["development_wave"]["cases"][:128]), "Original development panel order")
    for scope in base.scopes.values():
        require(all(owners.get(str(v)) == scope["owner"] and v in base.history
                    for v in scope["projected_values"]), "Development projection owner drift")
    for origin, projection in parent["training_projections"].items():
        require(all(owners.get(str(v)) == f"phase8-matched-training-origin:{origin}"
                    for v in projection), "Training projection owner drift")
    require(all(owners[str(row["action_seed"])] == wave.action_owner(row)
                for row in recovery["development_wave"]["cases"])
            and owners[str(recovery["development_wave"]["master"])] == "phase8-wave2:master",
            "Stopped-wave owner continuity")
    witnesses = {v for row in parent["all_capacity_witnesses"] for v in row["projected_values"]}
    require(len(parent["all_capacity_witnesses"]) == 143, "Capacity witness set drift")
    old_wave = TRAINING / "development_wave"
    old_index = load(old_wave / "output_hashes.json")
    require({p.relative_to(old_wave).as_posix() for p in old_wave.rglob("*") if p.is_file()}
            == set(old_index) | {"output_hashes.json"}, "Stopped wave file membership drift")
    for name, expected in old_index.items():
        checked(old_wave / name, expected)
    receipt = load(old_wave / "receipt.json")
    require([receipt[k] for k in ("assigned", "attempted", "completed", "failed", "not_run", "status")]
            == [3840, 1242, 1241, 1, 2598, "STOP_FOR_REVIEW"], "Stopped-wave accounting drift")
    preserved = {str(p.relative_to(ROOT)): sha(p) for p in
                 (PARENT / "STOP_FOR_REVIEW.json", RECOVERY / "STOP_FOR_REVIEW.json",
                  RECOVERY / "wave_opened.json", old_wave / "output_hashes.json",
                  PARENT_RUN / LEARNERS[0] / "output_hashes.json")}
    require(all(load(p / "STOP_FOR_REVIEW.json")["no_retry"] for p in (PARENT, RECOVERY)),
            "Existing permanent stops required")
    require(load(RECOVERY / "wave_opened.json") == dict(attempts=1, cases=3840, manifest_sha256=RECOVERY_SHA),
            "Stopped wave opening identity")
    historical = dict(entries=historical, history_inputs={n: evidence["bindings"][n]
                      for n in evidence["history_inputs"]}, history_count=len(history),
                      history_digest=evidence["history_digest"], hard_input=evidence["hard_input"],
                      witness_count=143, witness_entries=sum(len(row["projected_values"])
                      for row in parent["all_capacity_witnesses"]))
    return recovery, base, catalog, sources, bindings, closures, owners, witnesses, historical, preserved


def action_owner(row):
    return f'{VERSION}:{row["learner"]}:u{row["checkpoint"]:03}:{row["external_origin"]}'


def allocation(base, owners, witnesses, bindings):
    """One fixed permutation of the band, filtered by exact exclusions."""
    low, high, step = (RULE[k] for k in ("low", "high", "step"))
    from math import gcd
    require(gcd(step, high - low) == 1, "Allocation rule must permute entire band")
    found = []
    for index in range(high - low):
        value = low + index * step % (high - low)
        if (value in base.history or value in base.hard or value in witnesses
                or str(value) in owners or base.forbidden(value)):
            continue
        found.append(value)
        if len(found) == 3841:
            break
    require(len(found) == 3841, "Fixed band exhausted; no fallback")
    panel = tuple(base.scopes)
    roles = {(b["learner"], b["checkpoint"]): b["sha256"] for b in bindings}
    rows = []
    ledger = [dict(role="master", value=found[0], owner=f"{VERSION}:master")]
    for ordinal, (slot, seed) in enumerate(zip(wave.slots(panel), found[1:], strict=True), 1):
        scope = base.scopes[slot["external_origin"]]
        row = dict(slot, assignment_id=slot["assignment_id"].replace("wave2_", "wave3_", 1),
                   ordinal=ordinal, action_seed=seed, native_origin=scope["native_origin"],
                   rng_owner=scope["owner"], checkpoint_sha256=roles[(slot["learner"], slot["checkpoint"])])
        rows.append(row)
        ledger.append(dict(role="action", value=seed, owner=action_owner(row),
                           assignment_id=row["assignment_id"], ordinal=ordinal))
    combined = dict(owners)
    for entry in ledger:
        key = str(entry["value"])
        require(key not in combined, "Fresh allocation collision")
        combined[key] = entry["owner"]
    return rows, ledger, combined


class ReplacementAuthority(CombatAuthority):
    """Case capabilities for the exact validated replacement schedule."""

    def bind(self, manifest_sha, rows, owners):
        require(not self._studies and len(rows) == 3840, "Replacement study binding")
        study = ValidatedStudy(manifest_sha, LEARNERS, tuple(MappingProxyType(r) for r in rows), str(OUTPUT))
        self._studies[manifest_sha] = study
        self._owner_maps[manifest_sha] = owners
        self._cursor = 0
        return study

    def ticket(self, study, row, owners, forbidden):
        require(not self._failed and self._active is None
                and self._studies.get(study.plan_digest) is study
                and self._owner_maps.get(study.plan_digest) is owners and forbidden == self.forbidden
                and self._cursor < len(study.evaluation) and study.evaluation[self._cursor] == row,
                "Foreign, repeated or out-of-order replacement case")
        scope = self.scopes.get(row["external_origin"])
        seed = row["action_seed"]
        require(scope and row["native_origin"] == scope["native_origin"] and row["rng_owner"] == scope["owner"]
                and type(seed) is int and RULE["low"] <= seed < RULE["high"]
                and seed not in self.history and seed not in self.hard and not forbidden(seed)
                and owners.get(str(seed)) == action_owner(row), "Replacement origin/action ownership")
        ticket = Ticket(self.key, study.plan_digest, row["assignment_id"], row["external_origin"],
                        scope["native_origin"], scope["owner"], seed)
        self._issued[(study.plan_digest, ticket.assignment_id)] = ticket
        self._cursor += 1
        return ticket


def qualify_runtime(authority, expected):
    require(runtime() == expected == authority.evidence["runtime"], "Sealed production runtime drift")
    from sts2_env.core.rng import Rng
    from sts2_env.gym_env.compact_ppo_protocol import named_seed

    authority._live_sites(Rng, named_seed)
    require(constructor_identity(Rng.__init__) == authority.evidence["native_constructor_identity"],
            "Original native constructor bytecode drift")


def contract(recovery, sources, historical, preserved, bindings, closures, owners, ledger):
    return dict(version=VERSION, canonical_protocol=str(PROTOCOL), canonical_output=str(OUTPUT),
                parent_manifest_sha256=PARENT_SHA, recovery_manifest_sha256=RECOVERY_SHA,
                admission=ADMISSION, rule=RULE, analysis=ANALYSIS, label=wave.LABEL,
                assigned=3840, original_origins=128, checkpoint_roles=30,
                source_bindings=sources, runtime=recovery["runtime"], frozen=recovery["frozen"],
                initializations=recovery["initializations"], checkpoint_digest=digest(bindings),
                carry_forward=dict(owners=len(owners), owner_digest=digest(owners), closures=closures),
                historical_inventory_digest=digest(historical), preserved=preserved,
                master=ledger[0]["value"], independent_final=False,
                opening="exclusive permanent marker; exclusive output; first error stops; no retry")


def ledger_text(ledger):
    return "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in ledger)


def preflight(manifest_sha, seal_sha, *, require_runtime=True):
    unopened()
    checked(PROTOCOL / "seal.json", seal_sha)
    checked(PROTOCOL / "manifest.json", manifest_sha)
    seal = load(PROTOCOL / "seal.json")
    require(set(seal) == {"manifest_sha256", "artifacts"} and seal["manifest_sha256"] == manifest_sha
            and set(seal["artifacts"]) == COMPANIONS, "Unexpected replacement seal members")
    for name, expected in seal["artifacts"].items():
        checked(PROTOCOL / name, expected)
    require(load(PROTOCOL / "allocation_rule.json") == RULE, "Allocation rule drift")
    recovery, base, catalog, sources, bindings, closures, owners, witnesses, historical, preserved = metadata()
    rows, ledger, combined = allocation(base, owners, witnesses, bindings)
    expected = contract(recovery, sources, historical, preserved, bindings, closures, owners, ledger)
    require(load(PROTOCOL / "manifest.json") == expected
            and load(PROTOCOL / "checkpoint_roles.json") == bindings
            and load(PROTOCOL / "cases.json") == rows
            and load(PROTOCOL / "carry_forward.json") == expected["carry_forward"]
            and load(PROTOCOL / "historical_inventory.json") == historical
            and load(PROTOCOL / "runtime.json") == recovery["runtime"]
            and load(PROTOCOL / "owner_reservations.json") == combined
            and (PROTOCOL / "scalar_ledger.jsonl").read_text(encoding="utf-8") == ledger_text(ledger),
            "Replacement manifest, schedule or owner ledger drift")
    verify_snapshot(PROTOCOL / "source_snapshot.zip", sources)
    authority = ReplacementAuthority.from_verified_base(base, catalog)
    if require_runtime:
        qualify_runtime(authority, recovery["runtime"])
    combined = MappingProxyType(combined)
    study = authority.bind(manifest_sha, rows, combined)
    unopened()
    return expected, bindings, combined, authority, study


def wrappers(manifest_sha, seal_sha):
    for name, mode in (("PREFLIGHT.cmd", "--preflight"),
                       ("DEVELOPMENT_WAVE.cmd", "--execute-development-wave")):
        with (PROTOCOL / name).open("x", encoding="ascii", newline="") as stream:
            stream.write(f'@echo off\r\ncd /d "{ROOT}" || exit /b 1\r\n'
                         f'".venv\\Scripts\\python.exe" -B -m experiments.origin_diversity.replacement_wave {mode} '
                         f'--manifest-sha256 {manifest_sha} --seal-sha256 {seal_sha}\r\n'
                         'exit /b %ERRORLEVEL%\r\n')


def prepare(*, require_runtime=True):
    unopened()
    PROTOCOL.mkdir(exist_ok=False)
    write(PROTOCOL / "allocation_rule.json", RULE)
    recovery, base, catalog, sources, bindings, closures, owners, witnesses, historical, preserved = metadata()
    if require_runtime:
        qualify_runtime(ReplacementAuthority.from_verified_base(base, catalog), recovery["runtime"])
    rows, ledger, combined = allocation(base, owners, witnesses, bindings)
    manifest = contract(recovery, sources, historical, preserved, bindings, closures, owners, ledger)
    for name, value in (("manifest.json", manifest), ("cases.json", rows), ("checkpoint_roles.json", bindings),
                        ("owner_reservations.json", combined), ("carry_forward.json", manifest["carry_forward"]),
                        ("runtime.json", recovery["runtime"]), ("historical_inventory.json", historical)):
        write(PROTOCOL / name, value)
    with (PROTOCOL / "scalar_ledger.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(ledger_text(ledger))
    with zipfile.ZipFile(PROTOCOL / "source_snapshot.zip", "x", zipfile.ZIP_DEFLATED) as snapshot:
        for name in sorted(sources):
            snapshot.write(ROOT / name, name)
    manifest_sha = sha(PROTOCOL / "manifest.json")
    write(PROTOCOL / "seal.json", dict(manifest_sha256=manifest_sha,
          artifacts={n: sha(PROTOCOL / n) for n in sorted(COMPANIONS)}))
    seal_sha = sha(PROTOCOL / "seal.json")
    del recovery, base, catalog, sources, bindings, closures, owners, witnesses, historical, preserved, rows, ledger, combined
    preflight(manifest_sha, seal_sha, require_runtime=require_runtime)
    wrappers(manifest_sha, seal_sha)
    receipt = dict(status="VERIFIED_UNOPENED" if require_runtime else "METADATA_VERIFIED_RUNTIME_PENDING",
                   manifest_sha256=manifest_sha, seal_sha256=seal_sha, output=str(OUTPUT),
                   runtime_verified=require_runtime, learners=6, checkpoints=30, cases=3840,
                   new_scalar_roles=3841, new_native_origins=0, gameplay_executed=False,
                   wrappers={name: sha(PROTOCOL / name) for name in ("PREFLIGHT.cmd", "DEVELOPMENT_WAVE.cmd")})
    write(PROTOCOL / "seal_verification_receipt.json", receipt)
    return receipt


def collect_opened(plan, bindings, owners, authority, study):
    ledger = wave.WaveLedger(study.evaluation, readiness_verified=True)
    error = None
    try:
        import torch
        from experiments.origin_diversity.evaluation import native_case
        from scripts import card_reliability as reliability
        from sts2_env.gym_env.card_ppo_model import CardActorCritic, ModelConfig, policy_digest
        from sts2_env.gym_env.card_training_evaluation import collect_case

        torch.set_num_threads(1)
        combat = reliability.load_frozen_combat()
        for binding in bindings:
            path = Path(binding["path"])
            checked(path, binding["sha256"])
            initial = plan["initializations"][int(binding["learner"][-1]) - 1]
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(initial["seed"])
                model = CardActorCritic(ModelConfig(**plan["frozen"]["model"]))
            state = torch.load(path, map_location="cpu", weights_only=True)
            require(state["provenance"]["learner"] == binding["learner"]
                    and state["provenance"]["manifest_sha256"] == binding["provenance_sha256"]
                    and state["counters"]["update_count"] == binding["checkpoint"],
                    "Loaded checkpoint provenance drift")
            model.load_state_dict(state["policy"])
            model.eval()
            before = policy_digest(model)
            require(before == state["policy_sha256"], "Loaded policy tensor drift")
            del state
            for immutable in study.evaluation[ledger.cursor:ledger.cursor + 128]:
                row = dict(immutable)
                require((row["learner"], row["checkpoint"], row["checkpoint_sha256"])
                        == (binding["learner"], binding["checkpoint"], binding["sha256"]),
                        "Case checkpoint mismatch")
                ledger.claim(row)
                case = OUTPUT / row["assignment_id"]
                endpoint = accounting = None
                created = False
                try:
                    case.mkdir(exist_ok=False)
                    created = True
                    ticket = authority.ticket(study, row, owners, authority.forbidden)
                    with native_case(authority, ticket, case, combat, owners, authority.forbidden) as env:
                        try:
                            result = collect_case(model, row, env)
                        finally:
                            endpoint, accounting = env.journal.endpoint, env.journal.accounting()
                    require(policy_digest(model) == before, "Replacement mutated policy")
                    reliability.verify_frozen_combat(combat)
                    require(result["assignment_id"] == row["assignment_id"]
                            and result["external_origin"] == row["external_origin"]
                            and result["training_eligible"] is False
                            and result["outcome"] in ("boss_clear", "death", "timeout")
                            and result["terminal_reward"] == (1 if result["outcome"] == "boss_clear" else -1),
                            "Invalid replacement case result")
                    write(case / "receipt.json", dict(assignment=row, result=result, error=None,
                          endpoint=endpoint, accounting=accounting, training_eligible=False,
                          terminal_reward=result["terminal_reward"]))
                    ledger.finish(result=result)
                except BaseException as exc:
                    case_error = reliability.exception_diagnostic(exc)
                    if ledger.pending is not None:
                        try:
                            ledger.finish(error=case_error)
                        except ValueError:
                            pass
                    if created and not (case / "receipt.json").exists():
                        write(case / "receipt.json", dict(assignment=row, result=None, error=case_error,
                              endpoint=endpoint, accounting=accounting, training_eligible=False,
                              terminal_reward=None))
                    raise
        require(ledger.accounting()["complete"], "Incomplete replacement wave")
    except BaseException as exc:
        error = error_record(exc)
        raise
    finally:
        accounting = ledger.accounting()
        del accounting["old_wave"]
        if error is not None:
            accounting.update(status="STOP_FOR_REVIEW", complete=False)
        write(OUTPUT / "receipt.json", dict(accounting, manifest_sha256=study.plan_digest,
              error=error, results=ledger.results, independent_final=False))
        write(OUTPUT / "output_hashes.json", {p.relative_to(OUTPUT).as_posix(): sha(p)
              for p in OUTPUT.rglob("*") if p.is_file()})


def execute(manifest_sha, seal_sha):
    plan, bindings, owners, authority, study = preflight(manifest_sha, seal_sha)
    unopened()
    # The exclusive marker is the race arbiter and survives interruption.
    write(PROTOCOL / "wave_opened.json", dict(manifest_sha256=manifest_sha, seal_sha256=seal_sha,
          attempts=1, assigned=3840))
    try:
        OUTPUT.mkdir(exist_ok=False)
        collect_opened(plan, bindings, owners, authority, study)
    except BaseException as exc:
        write(PROTOCOL / "STOP_FOR_REVIEW.json", dict(error=error_record(exc), no_retry=True))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--execute-development-wave", action="store_true")
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--seal-sha256")
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(prepare(), sort_keys=True))
        return
    if not args.manifest_sha256 or not args.seal_sha256:
        parser.error("Exact manifest and seal SHA256 required")
    if args.preflight:
        preflight(args.manifest_sha256, args.seal_sha256)
        print(json.dumps(dict(status="VERIFIED_UNOPENED", learners=6, checkpoints=30, cases=3840,
                              new_scalar_roles=3841, gameplay_executed=False), sort_keys=True))
    else:
        execute(args.manifest_sha256, args.seal_sha256)


if __name__ == "__main__":
    main()
