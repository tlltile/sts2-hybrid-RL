"""Offline delivery checks: release metadata, hashes, interrupted downloads and preservation."""
from pathlib import Path
import hashlib
import io
import json
import runpy
import tempfile
import unittest
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[1]
delivery = runpy.run_path(str(ROOT / "tools/checkpoints.py"))


class CheckpointDeliveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.payload = b"known checkpoint fixture"
        self.record = dict(bytes=len(self.payload), sha256=hashlib.sha256(self.payload).hexdigest())

    def test_real_metadata_covers_exactly_all_four_models(self):
        self.assertEqual(set(delivery["expected_models"]()),
                         {"combat_v1.zip", "card_root_1.pt", "card_root_2.pt", "card_root_3.pt"})

    def test_public_and_historical_archive_identities_are_distinct(self):
        public = delivery["expected_models"]()
        historical = delivery["expected_models"](historical=True)
        self.assertEqual(set(public), set(historical))
        for name in public:
            self.assertNotEqual(public[name]["sha256"], historical[name]["sha256"])
            self.assertLess(public[name]["bytes"], historical[name]["bytes"])

    def test_verify_detects_missing_wrong_length_and_same_length_corruption(self):
        path = self.root / "model.pt"
        for value in (None, b"short", b"X" * len(self.payload)):
            with self.subTest(value=value):
                if value is not None:
                    path.write_bytes(value)
                with self.assertRaises(ValueError):
                    delivery["verify_file"](path, self.record)
        path.write_bytes(self.payload)
        delivery["verify_file"](path, self.record)

    def test_download_is_verified_before_publishing(self):
        path = self.root / "model.pt"
        delivery["download_file"]("unused", path, self.record, lambda _: io.BytesIO(self.payload))
        self.assertEqual(path.read_bytes(), self.payload)
        self.assertEqual(list(self.root.glob("*.part")), [])

    def test_corrupt_download_never_creates_model(self):
        path = self.root / "model.pt"
        for value in (b"bad", b"X" * len(self.payload), self.payload + b"oversized"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    delivery["download_file"]("unused", path, self.record, lambda _: io.BytesIO(value))
                self.assertFalse(path.exists())
                self.assertEqual(list(self.root.iterdir()), [])

    def test_existing_mismatched_file_is_preserved_without_network(self):
        path = self.root / "model.pt"
        path.write_bytes(b"retain existing evidence")
        with self.assertRaises(ValueError):
            delivery["download_file"]("unused", path, self.record, lambda _: self.fail("network called"))
        self.assertEqual(path.read_bytes(), b"retain existing evidence")

    def test_existing_verified_file_is_reused_without_network(self):
        path = self.root / "model.pt"
        path.write_bytes(self.payload)
        self.assertEqual(delivery["download_file"]("unused", path, self.record,
                         lambda _: self.fail("network called")), "already verified")

    def test_interrupted_download_cleans_only_its_temporary_file(self):
        class Interrupted(io.BytesIO):
            def read(self, *args):
                raise OSError("interrupted")
        with self.assertRaises(OSError):
            delivery["download_file"]("unused", self.root / "model.pt", self.record,
                                      lambda _: Interrupted(self.payload))
        self.assertEqual(list(self.root.iterdir()), [])

    def metadata(self, **changes):
        value = dict(tag_name="v1", draft=False, published_at="2026-11-30", assets=[dict(
            name="model.pt", state="uploaded", size=len(self.payload),
            browser_download_url="https://github.com/owner/repo/releases/download/v1/model.pt")])
        value.update(changes)
        return lambda _: io.BytesIO(json.dumps(value).encode())

    def test_published_metadata_supplies_download_url(self):
        urls = delivery["release_assets"]("owner/repo", "v1", {"model.pt": self.record}, self.metadata())
        self.assertEqual(urls["model.pt"], "https://github.com/owner/repo/releases/download/v1/model.pt")

    def test_draft_wrong_tag_missing_and_duplicate_assets_are_rejected(self):
        duplicate = [dict(name="model.pt", state="uploaded", size=len(self.payload),
                         browser_download_url="https://github.com/owner/repo/releases/download/v1/model.pt")] * 2
        for values in (dict(draft=True), dict(tag_name="other"), dict(assets=[]),
                       dict(published_at=None), dict(assets=duplicate)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                delivery["release_assets"]("owner/repo", "v1", {"model.pt": self.record}, self.metadata(**values))

    def test_foreign_download_url_is_rejected(self):
        assets = [dict(name="model.pt", state="uploaded", size=len(self.payload),
                       browser_download_url="https://example.com/model.pt")]
        with self.assertRaises(ValueError):
            delivery["release_assets"]("owner/repo", "v1", {"model.pt": self.record}, self.metadata(assets=assets))

    def test_unpublished_tag_has_clear_error(self):
        def missing(_):
            raise HTTPError("unused", 404, "Not Found", None, None)
        with self.assertRaisesRegex(ValueError, "not published"):
            delivery["release_assets"]("owner/repo", "v1", {"model.pt": self.record}, missing)


if __name__ == "__main__":
    unittest.main()
