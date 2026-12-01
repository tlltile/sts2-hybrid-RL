"""Prepare exact frozen references locally; never downloads or publishes game data."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_corpus(directory, expected):
    actual = {p.name: digest(p) for p in directory.glob("*.cs")}
    missing = len(expected.keys() - actual.keys())
    extra = len(actual.keys() - expected.keys())
    changed = sum(actual[n] != expected[n] for n in actual.keys() & expected.keys())
    if missing or extra or changed:
        raise ValueError(f"Frozen Card Reference mismatch: missing={missing}, extra={extra}, changed={changed}")
    return len(actual)


def install_exact(source, destination, expected_sha256):
    """Install required Markdown without overwriting existing mismatched data."""
    if digest(source) != expected_sha256:
        raise ValueError("Reference Markdown SHA256 mismatch")
    if destination.exists():
        if digest(destination) != expected_sha256:
            raise ValueError("Existing reference Markdown differs; refusing to overwrite")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as origin, destination.open("xb") as target:
        shutil.copyfileobj(origin, target)


def generate_markdown(decompiled, destination):
    generator = runpy.run_path(str(ROOT / "scripts/generate_cards_reference.py"))
    previous = sys.argv
    try:
        sys.argv = ["generate_cards_reference.py", "--decompiled", str(decompiled), "--out", str(destination)]
        generator["main"]()
    finally:
        sys.argv = previous


def prepare(decompiled, output, *, markdown=None, install=False):
    source = json.loads((ROOT / "frozen_source.json").read_text(encoding="utf-8"))
    pinned = source["files"]["docs/CARDS_REFERENCE.md"]["sha256"]
    cards = decompiled / "MegaCrit.Sts2.Core.Models.Cards"
    count = verify_corpus(cards, source["external_card_reference"])
    if output.exists():
        raise ValueError("Use a new reference output directory; existing evidence is never overwritten")
    if install and (ROOT / "docs/CARDS_REFERENCE.md").exists() and digest(ROOT / "docs/CARDS_REFERENCE.md") != pinned:
        raise ValueError("Existing reference Markdown differs; refusing to overwrite")
    # Verify all available source pins without waiving the launcher's external input check.
    runpy.run_path(str(ROOT / "tools/verify_package.py"))["verify_frozen_publication"](ROOT)
    sys.path.insert(0, str(ROOT))
    import card_reference_cache as cache
    from run_agent import bind_reference
    from sts2_env.cards import reference_static_metadata as metadata

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".reference-setup-", dir=output.parent) as temporary:
        temporary = Path(temporary)
        generated = temporary / "CARDS_REFERENCE.md"
        if markdown is None:
            generate_markdown(decompiled, generated)
        else:
            install_exact(markdown, generated, pinned)
        if digest(generated) != pinned:
            raise ValueError("Generated Markdown does not match frozen bytes; use the exact game version/CardPools or supply --markdown")
        bind_reference(cards, source["external_card_reference"], False)
        metadata.reference_metadata_by_card_id.cache_clear()
        registry = metadata.reference_metadata_by_card_id()
        rows = cache.encode(registry)
        if cache.digest(rows) != cache.EXPECTED_ROWS_SHA256 or list(cache.decode(rows).items()) != list(registry.items()):
            raise ValueError("Generated typed cache differs from the frozen metadata interface")
        payload = dict(binding=cache.binding(source), rows=rows, rows_sha256=cache.digest(rows))
        (temporary / "local-reference-cache.json").write_bytes(cache.canonical(payload))
        summary = dict(status="PASS", reference_files=count, card_records=len(rows), markdown_sha256=pinned,
                       rows_sha256=cache.EXPECTED_ROWS_SHA256, public_redistribution="not established")
        (temporary / "SETUP.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
        output.mkdir()  # Exclusive creation; no overwrite of another setup attempt.
        for path in temporary.iterdir():
            shutil.copyfile(path, output / path.name)
    if install:
        install_exact(output / "CARDS_REFERENCE.md", ROOT / "docs/CARDS_REFERENCE.md", pinned)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decompiled", required=True, type=Path, help="Local extraction root containing Card and CardPools directories")
    parser.add_argument("--output", type=Path, default=ROOT / "local_runs/reference_setup")
    parser.add_argument("--markdown", type=Path, help="Optional already retained, exact reference Markdown")
    parser.add_argument("--install", action="store_true", help="Exclusively install the verified Markdown into docs/")
    args = parser.parse_args()
    try:
        print(json.dumps(prepare(args.decompiled.resolve(), args.output.resolve(), markdown=args.markdown, install=args.install), indent=2))
        return 0
    except (ValueError, OSError, ImportError) as error:
        print(json.dumps(dict(status="BLOCKED", reason=str(error))))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
