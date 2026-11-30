"""Synthetic constructor calls only. No simulator, model, or research RNG."""
import dis
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from phase8.combat_admission_v1 import COMBAT, MANAGER, CombatAuthority, INT_MAX, _Sites, _code_at
from phase8.development_reuse_v1 import Authority, Ticket, constructor_identity
from phase8.development_wave_v2 import WaveLedger, slots

ORIGIN = 12293738
NATIVE = 906741555
FAILED = 2045784879
MASTER = NATIVE + 9999
EVENT = -1002469614
OWNER = f"development-eval-origin:{ORIGIN}"
ROOT = Path(__file__).resolve().parents[1]


def named_seed(seed, name=None):
    return (seed + (1 if name else 0)) & 0xFFFFFFFF


class Rng:
    calls = []

    def __init__(self, seed=0, name=None, counter=0):
        self._seed = named_seed(seed, name)
        self._counter = counter
        self.calls.append((seed, name, counter))

    @property
    def seed(self):
        return self._seed

    @property
    def counter(self):
        return self._counter

    def next_int(self, low, high):
        self._counter += 1
        return (FAILED, 31, FAILED, 32)[self.counter - 1]


class CombatState:
    def __init__(self, rng_seed):
        self.rng = Rng(rng_seed)


class Manager:
    def __init__(self, seed=NATIVE):
        self._seed = seed
        self._rng = Rng(seed + 9999)

    def _enter_combat(self):
        combat_seed = self._rng.next_int(0, INT_MAX)
        self.combat = CombatState(combat_seed)
        self.encounter = Rng(self._rng.next_int(0, INT_MAX))

    def _enter_event_combat(self):
        combat_seed = self._rng.next_int(0, INT_MAX)
        self.combat = CombatState(combat_seed)
        self.encounter = Rng(self._rng.next_int(0, INT_MAX))


def site(entry):
    return entry.__code__, entry.__code__.co_firstlineno + 2, entry.__code__.co_firstlineno + 3


SITES = _Sites(Rng, Manager, CombatState, Manager.__init__.__code__.co_firstlineno + 2,
               CombatState.__init__.__code__.co_firstlineno + 1,
               (site(Manager._enter_combat), site(Manager._enter_event_combat)))


class AdmissionTests(TestCase):
    def fixture(self, *, history_missing=None, hard=(), owner=OWNER, projected=True,
                native=NATIVE, external=ORIGIN, bound_map=True, forbid=False):
        Rng.calls.clear()
        event = (EVENT, None, named_seed(EVENT))
        identities = {MASTER, named_seed(EVENT), FAILED, 31, 32, 71}
        scope = dict(external_origin=ORIGIN, native_origin=NATIVE, owner=OWNER,
                     constructors=[(MASTER, None, MASTER)],
                     projected_values=sorted(identities - (set() if projected else {FAILED})))
        evidence = dict(development=[scope], runtime={"fixture": True},
                        native_constructor_identity=constructor_identity(Rng.__init__))
        catalog = SimpleNamespace(root=ROOT, evidence=evidence, assert_live=lambda: None,
                                  tuples={ORIGIN: {event: "ByrdonisNest"}})
        base = Authority(ROOT, evidence, identities - {history_missing}, hard)
        authority = CombatAuthority.from_verified_base(base, catalog)
        authority.forbidden = lambda value: forbid and value == FAILED
        ticket = Ticket(authority.key, "fixture", "one", external, native, OWNER, 99)
        authority._issued[("fixture", "one")] = ticket
        owners = {str(value): OWNER for value in identities}
        owners[str(FAILED)] = owner
        authority._owner_maps["fixture"] = owners if bound_map else dict(owners)
        rows = []
        journal = SimpleNamespace(append=lambda kind, **row: rows.append(dict(kind=kind, **row)))
        return authority, ticket, owners, rows, journal

    def test_observed_event_exact_failed_tuple_and_repeated_distinct_sites(self):
        a, t, owners, rows, journal = self.fixture()
        before = dict(owners)
        with patch.object(a, "_live_sites", return_value=SITES):
            with a.guard(t, owners, journal, Rng, named_seed, a.forbidden):
                manager = Manager()
                Rng(EVENT)
                manager._enter_combat()
                manager._enter_event_combat()
        self.assertEqual(Rng.calls, [(MASTER, None, 0), (EVENT, None, 0), (FAILED, None, 0),
                                    (31, None, 0), (FAILED, None, 0), (32, None, 0)])
        self.assertEqual([row["admission_proof"] for row in rows],
                         ["observed", "ByrdonisNest", "CombatState:_enter_combat",
                          "EncounterSetup:_enter_combat", "CombatState:_enter_event_combat",
                          "EncounterSetup:_enter_event_combat"])
        self.assertEqual([row["manager_draw_counter"] for row in rows[2:]], [1, 2, 3, 4])
        self.assertEqual(owners, before)
        self.assertNotIn((FAILED, None, FAILED), a.signatures[ORIGIN])
        self.assertIsNone(a._manager_stream)

    def test_real_site_still_requires_projection_history_and_exact_owner(self):
        for options, forbid in [
            ({"projected": False}, False), ({"history_missing": FAILED}, False),
            ({"hard": {FAILED}}, False), ({"owner": "foreign"}, False), ({}, True),
            ({"native": NATIVE + 1}, False), ({"external": ORIGIN + 1}, False),
            ({"bound_map": False}, False),
        ]:
            with self.subTest(options=options, forbid=forbid):
                a, t, owners, rows, journal = self.fixture(**options, forbid=forbid)
                before = dict(owners)
                original = Rng.__init__
                with patch.object(a, "_live_sites", return_value=SITES):
                    with self.assertRaises(ValueError):
                        with a.guard(t, owners, journal, Rng, named_seed, a.forbidden):
                            Manager()._enter_combat()
                self.assertNotIn((FAILED, None, 0), Rng.calls)
                self.assertTrue(a._failed)
                self.assertIs(Rng.__init__, original)
                self.assertEqual(owners, before)

    def test_unknown_callers_and_bad_constructor_parameters(self):
        for args in [(FAILED,), (71,), (FAILED + 2**32,), (FAILED, ""), (FAILED, None, 1)]:
            with self.subTest(args=args):
                a, t, owners, rows, journal = self.fixture()
                with patch.object(a, "_live_sites", return_value=SITES):
                    with self.assertRaises(ValueError):
                        with a.guard(t, owners, journal, Rng, named_seed, a.forbidden):
                            Manager()
                            Rng(*args)
                self.assertEqual(Rng.calls, [(MASTER, None, 0)])
                self.assertEqual(rows[-1]["kind"], "rng_constructor_rejected")

    def test_detached_combat_and_replaced_manager_rng_are_rejected(self):
        for detached in (True, False):
            a, t, owners, _, journal = self.fixture()
            replacement = Rng(MASTER)
            with patch.object(a, "_live_sites", return_value=SITES):
                with self.assertRaises(ValueError):
                    with a.guard(t, owners, journal, Rng, named_seed, a.forbidden):
                        manager = Manager()
                        if detached:
                            CombatState(FAILED)
                        else:
                            manager._rng = replacement
                            manager._enter_combat()
            self.assertNotIn((FAILED, None, 0), Rng.calls)

    def test_source_and_runtime_drift_fail_before_guard_installation(self):
        a, t, owners, _, journal = self.fixture()
        with patch("phase8.combat_admission_v1.runtime", return_value={}):
            with self.assertRaisesRegex(ValueError, "runtime drift"):
                with a.guard(t, owners, journal, Rng, named_seed, a.forbidden):
                    self.fail("Guard opened despite runtime drift")
        a, t, owners, _, journal = self.fixture()
        with patch("phase8.combat_admission_v1.runtime", return_value=a.evidence["runtime"]):
            a._verify_source_runtime()
            with patch("phase8.combat_admission_v1.sha", return_value="drift"):
                with self.assertRaisesRegex(ValueError, "source drift"):
                    with a.guard(t, owners, journal, Rng, named_seed, a.forbidden):
                        self.fail("Guard opened despite source drift")
        self.assertEqual(Rng.calls, [])

    def test_frozen_bytecode_has_expected_call_lines(self):
        manager = compile((ROOT / MANAGER).read_bytes(), MANAGER, "exec", dont_inherit=True)
        combat = compile((ROOT / COMBAT).read_bytes(), COMBAT, "exec", dont_inherit=True)
        for module, cls, method, expected in (
            (manager, "RunManager", "__init__", {221}),
            (manager, "RunManager", "_enter_combat", {514, 544}),
            (manager, "RunManager", "_enter_event_combat", {572, 589}),
            (combat, "CombatState", "__init__", {125}),
        ):
            code = _code_at(module, cls, method)
            lines = {i.positions.lineno for i in dis.get_instructions(code)
                     if i.opname in {"CALL", "CALL_KW"}}
            self.assertTrue(expected <= lines, (method, expected - lines))

    def test_no_sealed_wave_authorization_and_first_error_has_null_reward(self):
        a, *_ = self.fixture()
        with self.assertRaisesRegex(ValueError, "separately sealed"):
            a.authorize_wave(None, None, None, None, None)
        rows = [dict(row, action_seed=i) for i, row in enumerate(slots(tuple(range(128))))]
        ledger = WaveLedger(rows, readiness_verified=True)
        ledger.claim(rows[0])
        with self.assertRaises(ValueError):
            ledger.finish(error="constructor rejection")
        self.assertIsNone(ledger.results[0]["terminal_reward"])
        self.assertFalse(ledger.results[0]["training_eligible"])
        self.assertEqual(ledger.accounting()["not_run"], 3839)
        with self.assertRaises(ValueError):
            ledger.claim(rows[1])
