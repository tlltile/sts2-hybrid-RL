"""Metadata and synthetic wiring checks for the one-shot replacement launcher."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType, SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from experiments.origin_diversity import replacement_wave as replacement
from experiments.origin_diversity.contracts import CHECKPOINTS, LEARNERS
from tests import test_origin_diversity_combat_admission as fixture
from tests.test_origin_diversity_combat_admission import Manager, NATIVE, ORIGIN, Rng, SITES, named_seed


class ReplacementTests(TestCase):
    def allocation_fixture(self):
        panel = (ORIGIN, *range(1000, 1127))
        scopes = {o: dict(native_origin=NATIVE + i, owner=f"development-eval-origin:{o}")
                  for i, o in enumerate(panel)}
        low = replacement.RULE["low"]
        step = replacement.RULE["step"]
        blocked = [low + i * step % 10000000 for i in range(5)]
        base = SimpleNamespace(scopes=scopes, history={blocked[0]}, hard={blocked[1]},
                               forbidden=lambda v: v == blocked[2])
        owners = {str(blocked[3]): "prior-action", "51": "prior-training"}
        bindings = [dict(learner=name, checkpoint=u, sha256=f"{name}/{u}")
                    for name in LEARNERS for u in CHECKPOINTS]
        rows, ledger, combined = replacement.allocation(base, owners, {blocked[4]}, bindings)
        return rows, ledger, combined, owners, blocked

    def test_full_schedule_owner_separation_and_prior_exclusions(self):
        rows, ledger, combined, old, blocked = self.allocation_fixture()
        self.assertEqual(len(rows), 3840)
        self.assertEqual(len({entry["value"] for entry in ledger}), 3841)
        self.assertFalse(set(blocked) & {entry["value"] for entry in ledger})
        self.assertEqual({k: combined[k] for k in old}, old)
        self.assertEqual(len(combined), len(old) + 3841)
        for i, (row, entry) in enumerate(zip(rows, ledger[1:], strict=True), 1):
            self.assertEqual((row["ordinal"], row["assignment_id"], row["action_seed"]),
                             (i, entry["assignment_id"], entry["value"]))
            self.assertEqual(combined[str(entry["value"])], replacement.action_owner(row))
            self.assertEqual(row["checkpoint_sha256"], f'{row["learner"]}/{row["checkpoint"]}')
        self.assertEqual(len({row["assignment_id"] for row in rows}), 3840)

    def test_replacement_ticket_reaches_combat_guard_with_original_owner(self):
        from experiments.origin_diversity.evaluation import native_case
        from scripts import card_reliability as reliability
        from sts2_env.core import rng
        from sts2_env.gym_env import compact_ppo_protocol

        rows, _, combined, _, _ = self.allocation_fixture()
        source, _, old, journal_rows, journal = fixture.AdmissionTests().fixture()
        combined.update(old)
        owners = MappingProxyType(combined)
        authority = replacement.ReplacementAuthority.from_verified_base(source, source.catalog)
        authority.forbidden = source.forbidden
        study = authority.bind("synthetic", rows, owners)
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            authority.ticket(study, rows[1], owners, authority.forbidden)
        wrong = dict(owners)
        wrong[str(rows[0]["action_seed"])] = "foreign"
        other = replacement.ReplacementAuthority.from_verified_base(source, source.catalog)
        other.forbidden = source.forbidden
        other_study = other.bind("synthetic", rows, wrong)
        with self.assertRaisesRegex(ValueError, "ownership"):
            other.ticket(other_study, rows[0], wrong, other.forbidden)
        ticket = authority.ticket(study, rows[0], owners, authority.forbidden)

        def native_fixture(**kwargs):
            manager = Manager()
            Rng(fixture.EVENT)
            manager._enter_combat()
            manager._enter_event_combat()
            return manager

        env = SimpleNamespace(close=lambda: None)
        with patch.object(authority, "_live_sites", return_value=SITES), \
                patch.object(rng, "Rng", Rng), patch.object(compact_ppo_protocol, "named_seed", named_seed), \
                patch.multiple(reliability, ReliabilityJournal=lambda _: journal,
                               StrategicDispatchRunEnv=native_fixture, Act1Env=lambda obj: obj,
                               PublicTraceAdapter=lambda *args, **kwargs: None,
                               MatchedControllerV2=lambda *args: None, TraceController=lambda _: None,
                               CardDecisionEnv=lambda *args, **kwargs: env):
            with native_case(authority, ticket, None, None, owners, authority.forbidden) as opened:
                self.assertIs(opened, env)
        self.assertEqual([r["admission_proof"] for r in journal_rows],
                         ["observed", "ByrdonisNest", "CombatState:_enter_combat", "EncounterSetup:_enter_combat",
                          "CombatState:_enter_event_combat", "EncounterSetup:_enter_event_combat"])
        with self.assertRaisesRegex(ValueError, "repeated"):
            authority.ticket(study, rows[0], owners, authority.forbidden)

    def test_opening_is_permanent_and_exclusive_even_after_failure(self):
        with TemporaryDirectory() as directory:
            protocol = Path(directory).resolve() / "protocol"
            output = Path(directory).resolve() / "output"
            protocol.mkdir()
            with patch.multiple(replacement, PROTOCOL=protocol, OUTPUT=output), \
                    patch.object(replacement, "preflight", return_value=(None,) * 5), \
                    patch.object(replacement, "collect_opened", side_effect=ValueError("synthetic")) as run:
                with self.assertRaisesRegex(ValueError, "synthetic"):
                    replacement.execute("manifest", "seal")
                self.assertTrue(output.is_dir())
                self.assertEqual(replacement.load(protocol / "wave_opened.json")["attempts"], 1)
                self.assertTrue(replacement.load(protocol / "STOP_FOR_REVIEW.json")["no_retry"])
                with self.assertRaisesRegex(ValueError, "no retry"):
                    replacement.execute("manifest", "seal")
                run.assert_called_once()

    def test_noncanonical_destination_is_refused(self):
        with patch.object(replacement, "OUTPUT", replacement.ROOT / "output/../output/synthetic"):
            with self.assertRaisesRegex(ValueError, "Noncanonical"):
                replacement.unopened()
