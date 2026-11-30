"""Verify the clean source export, not simulator behavior or execution permissions."""
from pathlib import Path
import hashlib
import json
import runpy

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / "EXPORT_MANIFEST.json").read_text(encoding="utf-8"))
    for name, record in manifest["files"].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError("Missing/unsafe export member: " + name)
        if path.stat().st_size != record["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError("Export byte mismatch: " + name)
    migration = runpy.run_path(str(ROOT / "tools/verify_migration.py"))["verify"](ROOT)
    print(json.dumps(dict(migration=migration, status="PASS", verified_files=len(manifest["files"]),
                          tier3="NOT VERIFIED; weights/reference access and runtime checks remain separate")))


if __name__ == "__main__":
    main()
