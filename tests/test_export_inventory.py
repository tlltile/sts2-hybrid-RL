"""Current publication drift must fail independently of original source identities."""
from pathlib import Path
import copy
import json
import runpy
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
verify = runpy.run_path(str(ROOT / "tools/verify_package.py"))["verify_inventory"]
verify_frozen = runpy.run_path(str(ROOT / "tools/verify_package.py"))["verify_frozen_publication"]


class ExportInventoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "provenance").mkdir()
        self.manifest = {"files": {"README.md": {"sha256": "abc", "bytes": 3},
                                  "provenance/source_inventory.json": {"sha256": "def", "bytes": 9}}}
        self.records = {"repository/README.md": {"export_sha256": "abc", "bytes": 3,
                                                "original_sha256": "historical"}}
        for name in ("provenance/source_inventory.json", "EXPORT_MANIFEST.json"):
            self.records["repository/" + name] = {"export_sha256": None, "bytes": None}

    def check_records(self, records=None):
        (self.root / "provenance/source_inventory.json").write_text(
            json.dumps({"files": self.records if records is None else records}), encoding="utf-8")
        return verify(self.root, self.manifest)

    def test_current_bindings_accept_distinct_original_hash_and_null_self_hashes(self):
        self.assertEqual(self.check_records(), 3)

    def test_stale_current_hash_or_length_is_rejected(self):
        for field, value in (("export_sha256", "old"), ("bytes", 4)):
            with self.subTest(field=field):
                records = copy.deepcopy(self.records)
                records["repository/README.md"][field] = value
                with self.assertRaisesRegex(ValueError, "Stale current"):
                    self.check_records(records)

    def test_missing_and_obsolete_records_are_rejected(self):
        records = copy.deepcopy(self.records)
        del records["repository/README.md"]
        with self.assertRaisesRegex(ValueError, "membership"):
            self.check_records(records)
        records = dict(self.records, obsolete={})
        with self.assertRaisesRegex(ValueError, "membership"):
            self.check_records(records)

    def test_cyclic_hashes_are_rejected(self):
        for name in ("provenance/source_inventory.json", "EXPORT_MANIFEST.json"):
            with self.subTest(name=name):
                records = copy.deepcopy(self.records)
                records["repository/" + name]["export_sha256"] = "cyclic"
                with self.assertRaises(ValueError):
                    self.check_records(records)


class FrozenPublicationTests(unittest.TestCase):
    def setUp(self):
        import hashlib
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = b"frozen source"
        self.digest = hashlib.sha256(self.data).hexdigest()
        (self.root / "source.py").write_bytes(self.data)
        self.source = {"files": {"source.py": {"sha256": self.digest},
                                  "external.md": {"sha256": self.digest}},
                       "derived_export": {"missing_external_inputs": ["external.md"]}}

    def check_source(self):
        (self.root / "frozen_source.json").write_text(json.dumps(self.source), encoding="utf-8")
        return verify_frozen(self.root)

    def test_missing_declared_external_input_is_reported_without_loading(self):
        self.assertEqual(self.check_source(), {"verified": 1, "missing_external_inputs": ["external.md"]})

    def test_packaging_pin_drift_and_unexpected_missing_source_fail(self):
        self.source["files"]["source.py"]["sha256"] = "stale packaging hash"
        with self.assertRaisesRegex(ValueError, "source mismatch"):
            self.check_source()
        self.source["files"]["source.py"]["sha256"] = self.digest
        (self.root / "source.py").unlink()
        with self.assertRaisesRegex(ValueError, "Missing frozen"):
            self.check_source()

    def test_supplied_external_input_must_match(self):
        path = self.root / "external.md"
        path.write_bytes(b"wrong reference")
        with self.assertRaisesRegex(ValueError, "source mismatch"):
            self.check_source()
        path.write_bytes(self.data)
        self.assertEqual(self.check_source()["verified"], 2)

    def test_external_declaration_does_not_allow_path_escape(self):
        self.source["files"]["../outside.py"] = {"sha256": self.digest}
        self.source["derived_export"]["missing_external_inputs"].append("../outside.py")
        with self.assertRaisesRegex(ValueError, "Unsafe frozen"):
            self.check_source()


if __name__ == "__main__":
    unittest.main()
