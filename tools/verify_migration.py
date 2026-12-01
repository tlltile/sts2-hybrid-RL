"""Verify physical relocation against original hashes and, optionally, Git objects."""
from pathlib import Path
import argparse
import base64
import hashlib
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def restore_original(data, hunks):
    previous = len(data)
    for h in reversed(hunks):
        start, end = h["start"], h["end"]
        if not 0 <= start <= end <= previous:
            raise ValueError("Overlapping or unsafe migration hunk")
        expected = base64.b64decode(h["after"], validate=True)
        if data[start:end] != expected:
            raise ValueError("Migration hunk no longer matches source")
        data = data[:start] + base64.b64decode(h["before"], validate=True) + data[end:]
        previous = start
    return data


def verify_records(root, manifest, git_baseline=False):
    baseline = manifest["baseline_commit"]
    if not re.fullmatch("[0-9a-f]{40}", baseline):
        raise ValueError("Invalid baseline commit")
    for old, r in manifest["records"].items():
        path = (root / r["new_path"]).resolve()
        old_path = (root / old).resolve()
        if not path.is_relative_to(root) or not old_path.is_relative_to(root):
            raise ValueError("Unsafe migration path")
        if old_path.exists():
            raise ValueError("Legacy implementation/data copy remains: " + old)
        data = path.read_bytes()
        if len(data) != r["bytes"] or hashlib.sha256(data).hexdigest() != r["sha256"]:
            raise ValueError("Migrated bytes changed: " + r["new_path"])
        original = restore_original(data, r["hunks"])
        if len(original) != r["original_bytes"] or hashlib.sha256(original).hexdigest() != r["original_sha256"]:
            raise ValueError("Original source/evidence identity mismatch: " + old)
        if git_baseline:
            result = subprocess.run(
                ["git", "-c", "safe.directory=" + root.as_posix(), "-C", str(root),
                 "show", baseline + ":" + old], capture_output=True, check=True)
            if result.stdout != original:
                raise ValueError("Independent baseline Git bytes differ: " + old)
    return len(manifest["records"])


def verify(root=ROOT, git_baseline=False):
    root = Path(root).resolve()
    manifest = json.loads((root / "provenance/path_migration.json").read_text(encoding="utf-8"))
    migrated = verify_records(root, manifest, git_baseline)
    semantic_path = root / "provenance/semantic_migration.json"
    semantic = (verify_records(root, json.loads(semantic_path.read_text(encoding="utf-8")), git_baseline)
                if semantic_path.exists() else 0)
    if (root / "phase8").exists() or (root / "release/phase9c_v1").exists():
        raise ValueError("Phase-named directories remain")
    return {"status": "PASS", "verified_migrations": migrated, "verified_semantic_migrations": semantic,
            "git_baseline_compared": git_baseline}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--git-baseline", action="store_true",
                        help="Independently compare every restored file with the original Git commit")
    args = parser.parse_args()
    print(json.dumps(verify(git_baseline=args.git_baseline)))
