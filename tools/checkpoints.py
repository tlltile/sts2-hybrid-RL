"""Verify local model archives or download a published, hash-matched GitHub Release."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def expected_models(root=ROOT, historical=False):
    models = json.loads((root / "models.json").read_text(encoding="utf-8"))
    external = json.loads((root / "provenance/external_assets.json").read_text(encoding="utf-8"))["assets"]
    if historical:
        entries = [(models["combat_path"], models["combat_sha256"])]
        entries += [(models["card"][r]["path"], models["card"][r]["checkpoint_sha256"]) for r in ("1", "2", "3")]
    else:
        records = [models["public_inference"]["combat"], *[models["public_inference"]["card"][r] for r in ("1", "2", "3")]]
        entries = [(record["path"], record["sha256"]) for record in records]
        external = json.loads((root / "provenance/external_assets.json").read_text(encoding="utf-8"))["public_inference_assets"]
    result = {}
    for name, digest in entries:
        path = Path(name)
        if path.as_posix() != "checkpoints/" + path.name or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid checkpoint identity/path in models.json")
        if path.name in result:
            raise ValueError("Duplicate checkpoint asset name")
        record = external[name]
        if record["sha256"] != digest or type(record["bytes"]) is not int or record["bytes"] <= 0:
            raise ValueError("External size/identity disagrees with models.json: " + name)
        result[path.name] = dict(sha256=digest, bytes=record["bytes"])
    return result


def verify_file(path, expected):
    if not path.is_file():
        raise ValueError("Missing checkpoint: " + path.name)
    if path.stat().st_size != expected["bytes"]:
        raise ValueError("Checkpoint size mismatch: " + path.name)
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected["sha256"]:
        raise ValueError("Checkpoint SHA256 mismatch: " + path.name)


def verify_directory(directory, expected):
    records = {}
    for name, record in expected.items():
        try:
            verify_file(directory / name, record)
            records[name] = "PASS"
        except ValueError as error:
            records[name] = str(error)
    return records


def open_url(url):
    request = Request(url, headers={"Accept": "application/vnd.github+json", "User-Agent": "sts2-checkpoint-verifier"})
    return urlopen(request, timeout=30)


def release_assets(repository, tag, expected, opener=open_url):
    """Use published API metadata rather than claiming an invented download URL works."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError("Invalid GitHub repository")
    endpoint = "https://api.github.com/repos/" + repository + "/releases/tags/" + quote(tag, safe="")
    try:
        with opener(endpoint) as response:
            payload = response.read(1_000_001)
    except (HTTPError, URLError) as error:
        raise ValueError("Release is not published or accessible; obtain reviewed assets separately") from error
    if len(payload) > 1_000_000:
        raise ValueError("Oversized Release metadata")
    release = json.loads(payload)
    if release.get("draft") is not False or release.get("tag_name") != tag or not release.get("published_at"):
        raise ValueError("Expected a published Release with the exact reviewed tag")
    assets = {}
    prefix = "/" + repository + "/releases/download/" + quote(tag, safe="") + "/"
    for entry in release.get("assets", []):
        name = entry.get("name")
        if name not in expected:
            continue
        url = urlsplit(entry.get("browser_download_url", ""))
        if (name in assets or url.scheme != "https" or url.netloc != "github.com"
                or url.path != prefix + quote(name, safe="") or url.query or url.fragment
                or entry.get("state") != "uploaded" or entry.get("size") != expected[name]["bytes"]):
            raise ValueError("Invalid, duplicate or incompatible Release asset: " + name)
        assets[name] = entry["browser_download_url"]
    if set(assets) != set(expected):
        raise ValueError("Release does not contain all four exact final checkpoint assets")
    return assets


def download_file(url, destination, expected, opener=open_url):
    """Verify a temporary download before exclusively creating the final file."""
    if destination.exists():
        verify_file(destination, expected)
        return "already verified"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".checkpoint-", suffix=".part", delete=False) as stream:
            temporary = Path(stream.name)
            total = 0
            with opener(url) as response:
                while block := response.read(1024 * 1024):
                    total += len(block)
                    if total > expected["bytes"]:
                        raise ValueError("Checkpoint download exceeds expected size")
                    stream.write(block)
        verify_file(temporary, expected)
        # xb refuses to replace a file that appeared during the download.
        created = False
        try:
            with destination.open("xb") as target, temporary.open("rb") as source:
                created = True
                shutil.copyfileobj(source, target)
        except BaseException:
            if created:
                destination.unlink()
            raise
        return "downloaded and verified"
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "download"))
    parser.add_argument("--directory", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--historical", action="store_true", help="Verify original complete archives; never download them")
    args = parser.parse_args()
    try:
        if args.historical and args.action == "download":
            raise ValueError("Historical training archives are not public download assets")
        expected = expected_models(historical=args.historical)
        if args.action == "download":
            # Existing mismatched files are never overwritten, even if a Release is available.
            for name, record in expected.items():
                if (args.directory / name).exists():
                    verify_file(args.directory / name, record)
            config = json.loads((ROOT / "configurations/checkpoint_release.json").read_text(encoding="utf-8"))
            assets = release_assets(config["repository"], config["tag"], expected)
            for name, record in expected.items():
                download_file(assets[name], args.directory / name, record)
        records = verify_directory(args.directory, expected)
        passed = all(v == "PASS" for v in records.values())
        print(json.dumps(dict(status="PASS" if passed else "FAIL", files=records), indent=2))
        return 0 if passed else 1
    except (ValueError, OSError, KeyError) as error:
        print(json.dumps(dict(status="BLOCKED", reason=str(error))))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
