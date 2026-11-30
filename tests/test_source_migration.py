"""Pure migration proof and fail-closed historical-binding tests."""
import base64
import hashlib
import json
from pathlib import Path
import runpy
import sys
import unittest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
proof = runpy.run_path(str(ROOT / "tools/verify_migration.py"))


class MigrationTests(unittest.TestCase):
    def test_all_source_and_data_hashes_restore(self):
        self.assertEqual(proof["verify"](ROOT)["verified_migrations"], 29)

    def test_tampering_is_rejected(self):
        h = {"start": 1, "end": 2, "before": base64.b64encode(b"a").decode(),
             "after": base64.b64encode(b"b").decode()}
        self.assertEqual(proof["restore_original"](b"XbY", [h]), b"XaY")
        with self.assertRaises(ValueError):
            proof["restore_original"](b"XcY", [h])

    def test_overlap_and_unsafe_hunks_rejected(self):
        h = {"start": -1, "end": 2, "before": "", "after": ""}
        with self.assertRaises(ValueError):
            proof["restore_original"](b"abc", [h])

    def test_old_sealed_source_binding_is_not_reauthorized(self):
        from experiments.origin_diversity.development_reuse import Authority, runtime
        migration = json.loads((ROOT / "provenance/path_migration.json").read_text())
        old = "phase8/diversity_contract_v1.py"
        evidence = {"development": [], "runtime": runtime(),
                    "bindings": {old: migration["records"][old]["original_sha256"]},
                    "inventory": {}}
        authority = Authority(ROOT, evidence, set(), set())
        with self.assertRaises(FileNotFoundError):
            authority.assert_live()

    def test_historical_statistics_manifest_retains_original_bytes(self):
        m = json.loads((ROOT / "provenance/path_migration.json").read_text())
        r = m["records"]["release/phase9c_v1/artifact_manifest.json"]
        self.assertEqual(hashlib.sha256((ROOT / r["new_path"]).read_bytes()).hexdigest(),
                         r["original_sha256"])


if __name__ == "__main__":
    unittest.main()
