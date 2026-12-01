"""Reference setup rejects changed corpora and preserves already supplied files."""
from pathlib import Path
import hashlib
import runpy
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
setup = runpy.run_path(str(ROOT / "tools/setup_references.py"))


class ReferenceSetupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "A.cs"
        self.source.write_bytes(b"metadata fixture")
        self.sha = hashlib.sha256(self.source.read_bytes()).hexdigest()

    def test_exact_corpus_passes(self):
        self.assertEqual(setup["verify_corpus"](self.root, {"A.cs": self.sha}), 1)

    def test_missing_extra_and_changed_corpus_are_rejected(self):
        for expected in ({}, {"B.cs": self.sha}, {"A.cs": "wrong"}):
            with self.subTest(expected=expected), self.assertRaises(ValueError):
                setup["verify_corpus"](self.root, expected)

    def test_install_exact_bytes_and_reuse_identical_input(self):
        destination = self.root / "docs/CARDS_REFERENCE.md"
        setup["install_exact"](self.source, destination, self.sha)
        setup["install_exact"](self.source, destination, self.sha)
        self.assertEqual(destination.read_bytes(), self.source.read_bytes())

    def test_wrong_source_does_not_create_destination(self):
        destination = self.root / "CARDS_REFERENCE.md"
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            setup["install_exact"](self.source, destination, "wrong")
        self.assertFalse(destination.exists())

    def test_different_existing_markdown_is_never_overwritten(self):
        destination = self.root / "CARDS_REFERENCE.md"
        destination.write_bytes(b"existing evidence")
        with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
            setup["install_exact"](self.source, destination, self.sha)
        self.assertEqual(destination.read_bytes(), b"existing evidence")


if __name__ == "__main__":
    unittest.main()
