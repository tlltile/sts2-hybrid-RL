"""Create a byte-verified Git tree/archive using an allowlist. No commit or remote."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not output.parent.is_dir() or output.is_relative_to(ROOT):
        parser.error("Use a new output outside the repository, in an existing directory.")
    manifest_name = "EXPORT_MANIFEST.json"
    manifest = json.loads((ROOT / manifest_name).read_text(encoding="utf-8"))
    names = sorted(set(manifest["files"]) | {manifest_name})
    for name, record in manifest["files"].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError("Unverified input: " + name)
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    with TemporaryDirectory(prefix="sts2-tree-export-") as temp:
        meta = Path(temp) / "git"
        subprocess.check_call(["git", "init", "--bare", "-q", str(meta)], env=env)
        def git(*args, data=None):
            return subprocess.check_output(["git", "--git-dir=" + str(meta), *args], input=data, env=env)
        for name in names:
            blob = git("hash-object", "-w", "--stdin", data=(ROOT / name).read_bytes()).decode().strip()
            git("update-index", "--add", "--cacheinfo", "100644," + blob + "," + name)
        tree = git("write-tree").decode().strip()
        archive = Path(temp) / "candidate.zip"
        git("archive", "--format=zip", "-o", str(archive), tree)
        with ZipFile(archive) as z:
            actual = {n for n in z.namelist() if not n.endswith("/")}
            assert actual == set(names)
            assert z.testzip() is None
            for name in names:
                assert z.read(name) == (ROOT / name).read_bytes(), name
        # Exercise checkout filters with autocrlf enabled. .gitattributes must preserve bytes.
        work = Path(temp) / "checkout"
        work.mkdir()
        subprocess.check_call(["git", "--git-dir=" + str(meta), "--work-tree=" + str(work),
                               "-c", "core.autocrlf=true", "checkout-index", "-a"], env=env)
        for name in names:
            assert (work / name).read_bytes() == (ROOT / name).read_bytes(), name
        with output.open("xb") as dst, archive.open("rb") as src:
            shutil.copyfileobj(src, dst)
        print(json.dumps(dict(status="PASS", tree=tree, files=len(names),
                              commits_created=0, archive=str(output.name),
                              autocrlf_checkout_bytes="identical")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
