"""Pure proposal checks: no simulator, encoder, model, resets or RNG."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "sts2_env/gym_env/schemas/combat_build_aware_v1.json"
MANIFEST = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def expanded(fields: list[dict]) -> list[dict]:
    """Expand declarative templates for contract inspection only."""
    result = []
    for field in fields:
        if "template" in field:
            result.extend(expanded(MANIFEST["templates"][field["template"]]))
        else:
            result.append(field)
    return result


def width(field: dict) -> int:
    """Count channels from the declared encoding, not stored block sizes."""
    match field["encoding"]:
        case "identity":
            assert field["namespace"] in MANIFEST["identity_encoding"]["namespaces"]
            return MANIFEST["identity_encoding"]["width"]
        case "one_hot":
            return len(MANIFEST["categories"][field["category"]])
        case "numeric":
            assert field["profile"] in MANIFEST["numeric_profiles"]
            return 2 if field["optional"] else 1
        case "optional_boolean":
            return 2
        case "boolean":
            return 1
        case _:
            raise AssertionError(f"Undeclared encoding: {field}")


def test_layout_and_documented_dimensions() -> None:
    assert MANIFEST["schema"] == "combat-build-aware-v1"
    assert MANIFEST["contract_revision"] == 2
    assert MANIFEST["runtime_enabled"] is False
    assert MANIFEST["dtype"] == "float32"
    assert (MANIFEST["legacy_size"], MANIFEST["action_size"]) == (217, 115)
    assert MANIFEST["action_schema"] == "run-prefix-115-v1"
    assert [block["name"] for block in MANIFEST["blocks"]] == [
        "legacy", "tactical", "choice_selection", "deck", "hand", "relics",
        "potions", "build_context",
    ]
    expected_sizes = [217, 327, 7316, 1860, 540, 512, 198, 212]
    document = (ROOT / "docs/combat_build_aware_v1_schema.md").read_text(encoding="utf-8")
    offset = 0
    for block, expected in zip(MANIFEST["blocks"], expected_sizes, strict=True):
        assert block["offset"] == offset
        assert block["size"] == expected
        if block["name"] != "legacy":
            actual = 0
            for group in block["groups"]:
                fields = expanded(group["fields"])
                assert group["rows"] > 0
                names = [field["name"] for field in fields]
                assert len(names) == len(set(names))
                actual += group["rows"] * sum(width(field) for field in fields)
            assert actual == block["size"]
        assert f"[{offset}, {offset + expected}) | {expected} |" in document
        offset += block["size"]
    assert offset == MANIFEST["proposed_observation_size"] == 11182
    assert sum(width(field) for field in expanded([{"template": "card"}])) == 54


def test_capacities_and_fixed_public_state_accounting() -> None:
    blocks = {block["name"]: block for block in MANIFEST["blocks"]}
    for block, group_name, capacity in (
        ("tactical", "enemies", "enemies"),
        ("choice_selection", "candidates", "candidates"),
        ("deck", "multiset", "deck_rows"),
        ("hand", "cards", "hand"),
        ("relics", "inventory", "relic_rows"),
        ("potions", "slots", "potions"),
    ):
        group = next(g for g in blocks[block]["groups"] if g["name"] == group_name)
        assert group["rows"] == MANIFEST["capacities"][capacity]
    assert MANIFEST["capacities"]["candidates"] == MANIFEST["action_size"] - 1
    enemies = blocks["tactical"]["groups"][1]
    assert sum(f["name"].startswith("intent") for f in enemies["fields"]) == 3
    assert MANIFEST["capacities"]["intents_per_enemy"] == 3
    entries = MANIFEST["public_state_allowlist"]
    assert {entry["key"] for entry in entries} == {
        "STRENGTH", "DEXTERITY", "VULNERABLE", "WEAK", "FRAIL", "ARTIFACT",
        "enabled", "is_used_up",
    }
    groups = blocks["build_context"]["groups"][1:]
    assert len(entries) == len(groups)
    for entry, group in zip(entries, groups, strict=True):
        assert entry["slots"] == group["rows"]
        assert all(entry[key] for key in ("source", "unit", "visibility", "absence", "capacity"))
    assert sum(g["rows"] * sum(width(f) for f in g["fields"]) for g in groups) == 200


def test_categorical_and_numeric_contracts() -> None:
    identity = MANIFEST["identity_encoding"]
    assert identity["kind"] == "fixed_binary"
    assert identity["width"] == identity["code_bits"] + 2 == 14
    assert identity["registered_codes"] == [1, 2 ** identity["code_bits"] - 1]
    assert identity["bit_order"] == "least-significant first"
    for values in MANIFEST["categories"].values():
        assert values[:2] == ["UNKNOWN", "NONE"]
        assert len(values) == len(set(values))
    for profile in MANIFEST["numeric_profiles"].values():
        assert profile["scale"] > 0
        assert isinstance(profile["signed"], bool)
        assert profile["unit"]
    assert MANIFEST["numeric_profiles"]["modifier_points"]["signed"]
    assert MANIFEST["numeric_profiles"]["modifier_cost"]["signed"]
    assert MANIFEST["numeric_profiles"]["stacks_signed"]["signed"]
    assert not MANIFEST["numeric_profiles"]["cost"]["signed"]
    assert MANIFEST["numeric_contract"]["formula"] == "x / (scale + abs(x))"
    # No ordinal-token or arbitrary raw-scalar field may enter the extension.
    for block in MANIFEST["blocks"][1:]:
        for group in block["groups"]:
            for field in expanded(group["fields"]):
                width(field)


def test_public_projection_legacy_and_modifier_invariants() -> None:
    assert MANIFEST["visibility"]["order"] == [
        "public_projection", "row_creation", "aggregation", "ordering",
        "capacity_checks", "diagnostics",
    ]
    assert "incoming" in MANIFEST["legacy_contract"]["interface"]
    assert "-1.0, 10.0" in MANIFEST["legacy_contract"]["upstream"]
    assert "never recompute" in MANIFEST["legacy_contract"]["copy"]
    assert "No draw identity rows" in MANIFEST["visibility"]["draw_policy"]
    assert MANIFEST["categories"]["enchantment"] == ["UNKNOWN", "NONE", "Sharp", "Nimble"]
    assert "multiple enchantments" in MANIFEST["modifier_contract"]["unsupported"]
    assert "any affliction" in MANIFEST["modifier_contract"]["unsupported"]
    # Modifier distinctions must survive both descriptors and multiset keys.
    for fields in (
        MANIFEST["templates"]["card"],
        MANIFEST["blocks"][3]["groups"][1]["fields"],
    ):
        assert {"template": "modifier"} in fields
    card_fields = {f["name"]: f for f in expanded(MANIFEST["templates"]["card"])}
    for resource in ("energy", "star"):
        assert not card_fields[f"printed_{resource}_cost"]["optional"]
        assert card_fields[f"effective_{resource}_cost"]["optional"]


def test_external_interfaces_remain_disabled() -> None:
    assert set(MANIFEST["reserved_interfaces"]) == {
        "personal_value_model", "community_statistics",
    }
    for interface in MANIFEST["reserved_interfaces"].values():
        assert interface == {
            "enabled": False, "observation_dimensions": 0, "inputs": [], "outputs": [],
        }
