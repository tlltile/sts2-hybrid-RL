"""Source-bound combat constructor admission for a future sealed wave.

This module adds an admission port only. It cannot authorize or open a wave.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import sys
from types import CodeType, FrameType, MappingProxyType

from experiments.origin_diversity.development_reuse import Ticket, exact_constructor_guard, runtime, sha
from experiments.origin_diversity.contracts import require
from experiments.origin_diversity.event_admission import EventAuthority, TABLE_SHA

VERSION = "phase8-source-bound-combat-admission-1"
MANAGER = "sts2_env/run/run_manager.py"
COMBAT = "sts2_env/core/combat.py"
RNG = "sts2_env/core/rng.py"
PROTOCOL = "sts2_env/gym_env/compact_ppo_protocol.py"
SOURCE_SHA256 = MappingProxyType({
    MANAGER: "9692c34731bae799fd5af8e3ce93f9c6047eb2907e5786eca39fd3309af4545e",
    COMBAT: "695672727ee25da05266ec07f58baa84e01f0210c6a2bb18f63962d982f48d19",
    RNG: "9ebd62dbba4a1cf45568574ac9f5461c35d9be6381a37793d498ddff23346f56",
    PROTOCOL: "0fc0a45cb5ba1b4776199c872384e85ac4cfb80d7aeb86e61cc82f86e455cb47",
})
INT_MAX = 2**31 - 1
MANAGER_OFFSET = 9999
MANAGER_PREFIX = 4000
_GUARDED_CODE = next(
    code for code in exact_constructor_guard.__wrapped__.__code__.co_consts
    if isinstance(code, CodeType) and code.co_name == "guarded"
)


def _code_at(code: CodeType, *path: str) -> CodeType:
    for name in path:
        code = next(part for part in code.co_consts
                    if isinstance(part, CodeType) and part.co_name == name)
    return code


@dataclass(frozen=True)
class _Sites:
    rng_class: type
    manager_class: type
    combat_class: type
    manager_init_line: int
    combat_init_line: int
    entries: tuple[tuple[CodeType, int, int], ...]

    def prove(self, caller: FrameType, ticket: Ticket, seed: int,
              manager_stream: tuple | None) -> tuple[str, int]:
        manager_frame = caller
        if caller.f_code is self.combat_class.__init__.__code__:
            require(caller.f_lineno == self.combat_init_line
                    and type(caller.f_locals.get("self")) is self.combat_class
                    and caller.f_locals.get("rng_seed") == seed
                    and caller.f_globals.get("Rng") is self.rng_class,
                    "Unproven CombatState initializer site")
            manager_frame = caller.f_back
            family = "CombatState"
        else:
            family = "EncounterSetup"

        require(manager_frame is not None, "Missing combat manager caller")
        entry_line = next((combat_line if family == "CombatState" else encounter_line
                           for code, combat_line, encounter_line in self.entries
                           if manager_frame.f_code is code), None)
        require(entry_line == manager_frame.f_lineno, "Unknown source-bound combat constructor site")
        manager = manager_frame.f_locals.get("self")
        require(type(manager) is self.manager_class and manager._seed == ticket.native_origin,
                "Combat manager origin mismatch")
        require(manager_frame.f_globals.get("INT_MAX") == INT_MAX
                and manager_frame.f_globals.get("CombatState") is self.combat_class
                and manager_frame.f_globals.get("Rng") is self.rng_class,
                "Combat constructor globals drift")
        if family == "CombatState":
            require(manager_frame.f_locals.get("combat_seed") == seed, "Combat draw mismatch")
        stream = manager._rng
        require(type(stream) is self.rng_class
                and manager_stream is not None
                and manager_stream[0] is manager and manager_stream[1] is stream
                and not vars(stream).keys() & {"next_int", "seed", "counter"}
                and stream.seed == ((ticket.native_origin + MANAGER_OFFSET) & 0xFFFFFFFF)
                and 1 <= stream.counter <= MANAGER_PREFIX,
                "Unproven combat manager stream")
        return f"{family}:{manager_frame.f_code.co_name}", stream.counter


class CombatAuthority(EventAuthority):
    """Exact G1 ownership and v2 Event admission plus narrowly bound combat sites."""

    def authorize_wave(self, *args, **kwargs):
        raise ValueError("Combat admission requires a separately sealed replacement authorizer")

    def _verify_source_runtime(self) -> None:
        require(runtime() == self.evidence["runtime"], "Combat admission runtime drift")
        for path, expected in SOURCE_SHA256.items():
            require(sha(self.root / path) == expected, f"Combat admission source drift: {path}")

    def _live_sites(self, rng_class: type, named_seed) -> _Sites:
        self._verify_source_runtime()
        from sts2_env.core import combat, rng
        from sts2_env.gym_env import compact_ppo_protocol as protocol
        from sts2_env.run import run_manager as manager

        require(rng_class is rng.Rng and named_seed is protocol.named_seed, "Foreign RNG implementation")

        def verify(path, fn, *qualname):
            # Compile pinned bytes without importing or running the source.
            key = (path, fn.__code__.co_filename)
            if key not in compiled:
                compiled[key] = compile((self.root / path).read_bytes(), key[1], "exec",
                                        dont_inherit=True, optimize=sys.flags.optimize)
            require(fn.__code__ == _code_at(compiled[key], *qualname),
                    f"Live combat admission code drift: {'.'.join(qualname)}")

        compiled = getattr(self, "_compiled_sites", None)
        if compiled is None:
            compiled = self._compiled_sites = {}
        verify(PROTOCOL, named_seed, "named_seed")
        verify(MANAGER, manager.RunManager.__init__, "RunManager", "__init__")
        verify(MANAGER, manager.RunManager._enter_combat, "RunManager", "_enter_combat")
        verify(MANAGER, manager.RunManager._enter_event_combat, "RunManager", "_enter_event_combat")
        verify(COMBAT, combat.CombatState.__init__, "CombatState", "__init__")
        for fn in (rng.Rng.__init__, rng.Rng.next_int, rng.Rng.seed.fget, rng.Rng.counter.fget,
                   rng.Rng.fast_forward_counter, rng._DotNetCompatRandom.__init__,
                   rng._DotNetCompatRandom._initialize, rng._DotNetCompatRandom.internal_sample,
                   rng._DotNetCompatRandom.sample, rng._DotNetCompatRandom.get_sample_for_large_range,
                   rng._to_int32, rng._to_uint32, rng.deterministic_hash_code):
            verify(RNG, fn, *fn.__qualname__.split("."))
        require(manager.RUN_MANAGER_RNG_SEED_OFFSET == MANAGER_OFFSET and rng.INT_MAX == INT_MAX,
                "Combat stream constants drift")
        return _Sites(rng_class, manager.RunManager, combat.CombatState, 221, 125, (
            (manager.RunManager._enter_combat.__code__, 514, 544),
            (manager.RunManager._enter_event_combat.__code__, 572, 589),
        ))

    def admit(self, ticket, supplied_seed, name, counter, effective, owners, forbidden):
        origin = getattr(ticket, "external_origin", None)
        signature = (supplied_seed, name, effective)
        if origin in self.signatures and signature in self.signatures[origin]:
            return super().admit(ticket, supplied_seed, name, counter, effective, owners, forbidden)

        require(not self._failed and isinstance(ticket, Ticket) and ticket.authority is self.key
                and self._active is ticket
                and self._issued.get((ticket.study_digest, ticket.assignment_id)) is ticket
                and self._owner_maps.get(ticket.study_digest) is owners,
                "Inactive or foreign combat capability")
        scope = self.scopes.get(origin)
        require(scope and ticket.native_origin == scope["native_origin"] and ticket.owner == scope["owner"],
                "Combat scope identity mismatch")
        require(type(supplied_seed) is int and type(effective) is int
                and supplied_seed == effective and 0 <= effective <= INT_MAX
                and name is None and type(counter) is int and counter == 0,
                "Invalid combat constructor signature")
        require(effective in self.projected[origin] and effective in self.history
                and effective not in self.hard and not forbidden(effective)
                and owners.get(str(effective)) == scope["owner"],
                "Combat projection, history, protection or owner mismatch")
        sites = getattr(self, "_active_sites", None)
        guard_frame = sys._getframe(1)
        require(sites is not None and guard_frame.f_code is _GUARDED_CODE
                and guard_frame.f_locals.get("authority") is self
                and guard_frame.f_locals.get("ticket") is ticket,
                "Missing live combat constructor guard")
        self._combat_proof = sites.prove(guard_frame.f_back, ticket, supplied_seed, self._manager_stream)
        return scope["owner"]

    @contextmanager
    def guard(self, ticket, owners, journal, rng_class, named_seed, forbidden):
        class TaggedJournal:
            def append(_, kind, **row):
                row["development_reuse_contract"] = VERSION
                row["event_catalog_sha256"] = TABLE_SHA
                if kind == "rng_constructor":
                    frame = sys._getframe(1)
                    caller = frame.f_back
                    if (frame.f_code is _GUARDED_CODE
                            and caller.f_code is sites.manager_class.__init__.__code__
                            and caller.f_lineno == sites.manager_init_line):
                        manager = caller.f_locals["self"]
                        require(self._manager_stream is None and type(manager) is sites.manager_class
                                and manager._seed == ticket.native_origin
                                and row["name"] is None
                                and row["supplied_seed"] == ticket.native_origin + MANAGER_OFFSET,
                                "Unexpected run manager RNG initialization")
                        self._manager_stream = (manager, frame.f_locals["instance"])
                    signature = (row["supplied_seed"], row["name"], row["effective_seed"])
                    origin = ticket.external_origin
                    if signature in self.observed[origin]:
                        row["admission_proof"] = "observed"
                    elif signature in self.catalog.tuples[origin]:
                        row["admission_proof"] = self.catalog.tuples[origin][signature]
                    else:
                        row["admission_proof"], row["manager_draw_counter"] = self._combat_proof
                        self._combat_proof = None
                journal.append(kind, **row)

        require(self._active is None, "Nested combat constructor guard")
        try:
            require(self._owner_maps.get(ticket.study_digest) is owners,
                    "Foreign combat wave owner map")
            require(forbidden == self.forbidden, "Foreign combat protection predicate")
            self.catalog.assert_live()
            sites = self._active_sites = self._live_sites(rng_class, named_seed)
            self._manager_stream = None
            with exact_constructor_guard(self, ticket, owners, TaggedJournal(), rng_class, named_seed, forbidden):
                yield
            self.catalog.assert_live()
        except BaseException:
            self._failed = True
            raise
        finally:
            self._active_sites = None
            self._combat_proof = None
            self._manager_stream = None
