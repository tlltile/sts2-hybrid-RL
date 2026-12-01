"""Verify the clean source export, not simulator behavior or execution permissions."""
from pathlib import Path
import hashlib
import json
import runpy

ROOT = Path(__file__).resolve().parents[1]


def verify_inventory(root, manifest):
    """Check current publication bindings separately from historical source hashes."""
    inventory = json.loads((root / "provenance/source_inventory.json").read_text(encoding="utf-8"))
    records = inventory["files"]
    expected = {"repository/" + name for name in manifest["files"]} | {"repository/EXPORT_MANIFEST.json"}
    if set(records) != expected:
        raise ValueError("Source inventory membership differs from current export")
    for name, entry in manifest["files"].items():
        record = records["repository/" + name]
        if name == "provenance/source_inventory.json":
            if record.get("export_sha256") is not None or record.get("bytes") is not None:
                raise ValueError("Source inventory must not hash itself")
        elif record.get("export_sha256") != entry["sha256"] or record.get("bytes") != entry["bytes"]:
            raise ValueError("Stale current source inventory binding: " + name)
    self_record = records["repository/EXPORT_MANIFEST.json"]
    if self_record.get("export_sha256") is not None or self_record.get("bytes") is not None:
        raise ValueError("Export manifest must not have a cyclic inventory binding")
    return len(records)


def verify_frozen_publication(root):
    """Verify available launcher pins; report explicitly excluded reference inputs."""
    root = root.resolve()
    source = json.loads((root / "frozen_source.json").read_text(encoding="utf-8"))
    external = set(source["derived_export"]["missing_external_inputs"])
    missing = []
    verified = 0
    for name, entry in source["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Unsafe frozen source path: " + name)
        if not path.is_file():
            if name not in external:
                raise ValueError("Missing frozen source: " + name)
            missing.append(name)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("Frozen publication source mismatch: " + name)
        else:
            verified += 1
    return dict(verified=verified, missing_external_inputs=sorted(missing))


def main():
    manifest = json.loads((ROOT / "EXPORT_MANIFEST.json").read_text(encoding="utf-8"))
    for name, record in manifest["files"].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError("Missing/unsafe export member: " + name)
        if path.stat().st_size != record["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError("Export byte mismatch: " + name)
    inventory_files = verify_inventory(ROOT, manifest)
    frozen_publication = verify_frozen_publication(ROOT)
    migration = runpy.run_path(str(ROOT / "tools/verify_migration.py"))["verify"](ROOT)
    print(json.dumps(dict(migration=migration, status="PASS", verified_files=len(manifest["files"]),
                          inventory_files=inventory_files,
                          frozen_publication=frozen_publication,
                          tier3="Not exercised by this command; external assets and runtime checks remain separate")))


if __name__ == "__main__":
    main()
