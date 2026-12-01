"""Synthetic tensor-only format checks; no native environments or trained files required."""
from pathlib import Path
import copy
import json
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import run_agent
from sts2_env.gym_env import inference_checkpoint as inference
from sts2_env.gym_env.card_ppo_model import CardActorCritic, ModelConfig, policy_digest


class InferenceExportTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "card_root_1.pt"
        self.config = json.loads((ROOT / "models.json").read_text(encoding="utf-8"))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.model = CardActorCritic(ModelConfig(**self.config["card_model_config"]))
        self.config["card"]["1"]["tensor_sha256"] = policy_digest(self.model)
        self.payload = inference.make_card_payload(self.model, self.config, "1")

    def save(self, payload=None):
        payload = self.payload if payload is None else payload
        torch.save(payload, self.path)
        return dict(path="checkpoints/card_root_1.pt", format=inference.CARD_FORMAT,
                    sha256=inference.archive_digest(self.path), bytes=self.path.stat().st_size,
                    tensor_sha256=inference.tensor_digest(payload["policy"]))

    def test_card_round_trip_preserves_every_parameter_and_buffer(self):
        loaded = inference.load_card(self.path, self.save(), self.config, "1")
        self.assertEqual(set(loaded.state_dict()), set(self.model.state_dict()))
        for name, tensor in self.model.state_dict().items():
            self.assertTrue(torch.equal(tensor, loaded.state_dict()[name]), name)
        self.assertFalse(loaded.training)
        self.assertFalse(any(p.requires_grad for p in loaded.parameters()))
        self.assertIn("run_scale", loaded.state_dict())
        self.assertIn("offer_scale", loaded.state_dict())

    def test_unknown_archive_is_rejected_before_deserialization(self):
        record = self.save()
        record["sha256"] = "0" * 64
        with patch("torch.load", side_effect=AssertionError("deserialization attempted")):
            with self.assertRaisesRegex(ValueError, "archive identity"):
                inference.read_payload(self.path, record, self.config, "1")

    def test_training_fields_and_unrelated_provenance_are_rejected(self):
        for key in ("optimizer", "action_rng", "owner_registry", "run_state"):
            with self.subTest(key=key):
                payload = copy.deepcopy(self.payload)
                payload[key] = {}
                with self.assertRaisesRegex(ValueError, "format/interface/provenance"):
                    inference.load_card(self.path, self.save(payload), self.config, "1")
        payload = copy.deepcopy(self.payload)
        payload["provenance"]["owner_registry"] = {}
        with self.assertRaisesRegex(ValueError, "provenance"):
            inference.load_card(self.path, self.save(payload), self.config, "1")

    def test_role_parent_update_and_interface_mismatches_are_rejected(self):
        for block, field, value in (("provenance", "root", "2"), ("provenance", "update", 31),
                                    ("provenance", "parent_archive_sha256", "0" * 64),
                                    ("interface", "skip", 15), ("interface", "observations", 2811)):
            with self.subTest(field=field):
                payload = copy.deepcopy(self.payload)
                payload[block][field] = value
                with self.assertRaises(ValueError):
                    inference.load_card(self.path, self.save(payload), self.config, "1")

    def test_architecture_schema_cannot_be_changed(self):
        payload = copy.deepcopy(self.payload)
        payload["architecture"]["schema_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "architecture/schema"):
            inference.load_card(self.path, self.save(payload), self.config, "1")

    def test_names_shapes_and_dtypes_are_checked_before_loading(self):
        for mutation in ("dtype", "shape", "missing"):
            with self.subTest(mutation=mutation):
                payload = copy.deepcopy(self.payload)
                name = "run_scale"
                if mutation == "dtype":
                    payload["policy"][name] = payload["policy"][name].double()
                elif mutation == "shape":
                    payload["policy"][name] = payload["policy"][name][:-1]
                else:
                    del payload["policy"][name]
                payload["policy_sha256"] = inference.tensor_digest(payload["policy"])
                with self.assertRaisesRegex(ValueError, "name, dtype or shape"):
                    inference.load_card(self.path, self.save(payload), self.config, "1")

    def test_tensor_changes_cannot_pass_historical_identity(self):
        payload = copy.deepcopy(self.payload)
        payload["policy"]["run_scale"][0] += 1
        payload["policy_sha256"] = inference.tensor_digest(payload["policy"])
        with self.assertRaisesRegex(ValueError, "Historical Card tensor"):
            inference.load_card(self.path, self.save(payload), self.config, "1")

    def test_clone_does_not_preserve_unrelated_backing_storage(self):
        backing = torch.arange(1000)
        cloned = inference.clone_policy({"buffer": backing[:2]})["buffer"]
        self.assertTrue(torch.equal(cloned, backing[:2]))
        self.assertEqual(cloned.untyped_storage().nbytes(), 2 * cloned.element_size())

    def test_dual_format_selection_is_explicit_and_hash_based(self):
        record = self.save()
        self.config["public_inference"] = {"card": {"1": record}}
        _, chosen = run_agent.choose_artifact(self.config, "card", "1", self.path.parent, "public")
        self.assertEqual(chosen, record)
        with self.assertRaises(ValueError):
            run_agent.choose_artifact(self.config, "card", "1", self.path.parent, "historical")
        self.config["card"]["1"]["checkpoint_sha256"] = record["sha256"]
        _, chosen = run_agent.choose_artifact(self.config, "card", "1", self.path.parent, "historical")
        self.assertIsNone(chosen)

    def test_inference_optimizer_has_no_recovery_state_and_rejects_updates(self):
        optimizer = inference.InferenceOptimizer()
        self.assertEqual(vars(optimizer), {})
        with self.assertRaises(RuntimeError):
            optimizer.step()
        with self.assertRaises(RuntimeError):
            optimizer.zero_grad()

    def test_existing_export_directory_is_preserved(self):
        exporter = runpy.run_path(str(ROOT / "tools/export_inference_models.py"))["export"]
        marker = self.path.parent / "retained.txt"
        marker.write_text("existing evidence", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "new export directory"):
            exporter(Path("unused"), self.path.parent)
        self.assertEqual(marker.read_text(), "existing evidence")


if __name__ == "__main__":
    unittest.main()
