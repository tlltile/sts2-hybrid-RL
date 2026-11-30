"""Generate a local cache of the frozen card parser's typed output."""
import argparse
from dataclasses import fields
from enum import Enum
import hashlib
import json
from pathlib import Path


EXPECTED_ROWS_SHA256 = "4ea5c1a3258787d73f41b5c3999edefc70dcaef1dcb1f5873223c61095cddc82"
ENUM_FIELDS = ("card_id", "card_type", "target_type", "rarity", "orb_evoke_type", "visual_card_pool")


def canonical(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode("ascii")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def binding(source):
    parser = "sts2_env/cards/reference_static_metadata.py"
    return {
        "format": 1,
        "parser_sha256": source["files"][parser]["sha256"],
        "markdown_sha256": source["files"]["docs/CARDS_REFERENCE.md"]["sha256"],
        "inventory_sha256": digest(sorted(source["external_card_reference"].items())),
    }


def encode(registry):
    rows = []
    for card_id, entry in registry.items():
        if entry.card_id != card_id:
            raise ValueError("Card metadata identity mismatch")
        row = {}
        for field in fields(entry):
            value = getattr(entry, field.name)
            if isinstance(value, Enum):
                value = value.name
            elif isinstance(value, frozenset):
                value = sorted(item.name if isinstance(item, Enum) else item for item in value)
            row[field.name] = value
        rows.append(row)
    return rows


def decode(rows):
    from sts2_env.cards import reference_static_metadata as meta

    enum_types = (meta.CardId, meta.CardType, meta.TargetType, meta.CardRarity,
                  meta.OrbEvokeType, meta.CardPoolId)
    template = {field.name for field in fields(meta.ReferenceCardStaticMetadata)}
    registry = {}
    for row in rows:
        if row.keys() != template:
            raise ValueError("Unexpected fields in card cache")
        record = dict(row)
        for key, enum_type in zip(ENUM_FIELDS, enum_types):
            if record[key] is not None or key != "visual_card_pool":
                record[key] = enum_type[record[key]]
        record["tags"] = frozenset(meta.CardTag[tag] for tag in record["tags"])
        record["keywords"] = frozenset(record["keywords"])
        entry = meta.ReferenceCardStaticMetadata(**record)
        if entry.card_id in registry:
            raise ValueError("Duplicate card identity in cache")
        registry[entry.card_id] = entry
    return registry


def install(path, source):
    from sts2_env.cards import reference_static_metadata as meta

    payload = json.loads(path.read_bytes())
    rows = payload["rows"]
    if (payload["binding"] != binding(source) or payload["rows_sha256"] != EXPECTED_ROWS_SHA256
            or digest(rows) != EXPECTED_ROWS_SHA256):
        raise ValueError("Card cache source binding or payload digest mismatch")
    registry = decode(rows)
    if not registry or encode(registry) != rows:
        raise ValueError("Card cache failed canonical round-trip")
    meta.reference_metadata_by_card_id = lambda: registry
    return "locally generated card reference cache"


def main():
    from run_agent import bind_reference, verify_sources
    from sts2_env.cards import reference_static_metadata as meta

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card-reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source = verify_sources()
    bind_reference(args.card_reference, source["external_card_reference"], False)
    registry = meta.reference_metadata_by_card_id()
    rows = encode(registry)
    decoded = decode(rows)
    if digest(rows) != EXPECTED_ROWS_SHA256 or list(decoded.items()) != list(registry.items()):
        raise ValueError("Card metadata round-trip failed")
    payload = {"binding": binding(source), "rows": rows, "rows_sha256": digest(rows)}
    with args.output.open("xb") as stream:
        stream.write(canonical(payload))
    print(f"Wrote {len(rows)} card records, payload SHA-256 {payload['rows_sha256']}")


if __name__ == "__main__":
    main()
