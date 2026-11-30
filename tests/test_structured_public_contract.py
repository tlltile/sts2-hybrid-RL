"""Seed-free support-contract tests; load no native packages or live environments."""
from __future__ import annotations

import ast
from dataclasses import asdict, replace
import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "sts2_env/gym_env/structured_public_contract.py"
SPEC = importlib.util.spec_from_file_location("phase6_public_contract_test", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)
PublicFact = MODULE.PublicFact
CONTRACT = MODULE.load_contract()


def fact(field: str, value: object, evidence: str = "display", **kwargs: object) -> PublicFact:
    """Make a synthetic public receipt, never a native observation."""
    return PublicFact(field, value, evidence, **kwargs)


class HiddenPayload:
    """Fail if a hidden payload is inspected, coerced, counted or formatted."""

    def __repr__(self) -> str:
        raise AssertionError("hidden repr")

    def __iter__(self) -> object:
        raise AssertionError("hidden iteration")

    def __eq__(self, other: object) -> bool:
        raise AssertionError("hidden comparison")


def test_manifest_shapes_references_and_mappings() -> None:
    manifest = CONTRACT.manifest
    assert manifest["schema"] == "combat-structured-public-v1"
    assert manifest["contract_revision"] == 1
    assert manifest["runtime_enabled"] is False
    assert manifest["extractor_output_size"] is None
    assert manifest["neural_dimensions_frozen"] is False
    assert manifest["legacy"]["shape"] == [217]
    assert "incoming" in manifest["legacy"]["source"]
    assert "[-1,10]" in manifest["legacy"]["source"]
    assert manifest["actions"]["size"] == 115
    assert manifest["actions"]["schema"] == "run-prefix-115-v1"
    nodes = {node["name"]: node for node in manifest["nodes"]}
    assert len(nodes) == len(manifest["nodes"]) == 53
    fields = {field["id"]: field for field in CONTRACT.catalog["fields"]}
    assert len(fields) == len(CONTRACT.catalog["fields"])
    for node in nodes.values():
        assert node["dtype"] in ("int32", "float32", "uint8")
        assert all(type(size) is int and size > 0 for size in node["shape"])
        assert all(field in fields for field in node["fields"])
        vocabularies = node.get("vocabulary", [])
        if isinstance(vocabularies, str):
            vocabularies = [vocabularies]
        assert all(name in CONTRACT.vocabulary["tables"] for name in vocabularies)
        if len(vocabularies) > 1:
            assert len(vocabularies) == node["shape"][-1]
        if node.get("references"):
            assert node["bounds"] == [0, manifest["capacities"]["card_rows"]]
        if node.get("sparse_keys"):
            assert node["shape"] == nodes[node["sparse_keys"]]["shape"]
    for name, columns in manifest["group_fields"].items():
        assert len(columns) == nodes[name]["shape"][-1]
        assert nodes[name]["shape"] == nodes[name.replace("values", "valid")]["shape"]
    assert nodes["card_tokens"]["shape"] == [256, 3]
    assert nodes["zone_counts"]["shape"] == [6, 256]
    assert manifest["zones"] == ["persistent", "hand", "draw", "discard", "exhaust", "play"]
    for name, count in (("hand_refs", 10), ("candidate_refs", 114), ("enemy_ids", 5), ("potion_tokens", 9)):
        assert nodes[name]["shape"][0] == count
        assert nodes[name]["ordered"] is True
    assert nodes["candidate_refs"]["shape"][0] == manifest["actions"]["size"] - 1
    assert nodes["power_ids"]["owners"] == ["player", "enemy0", "enemy1", "enemy2", "enemy3", "enemy4"]
    assert nodes["power_list_known"]["shape"] == [6]
    assert nodes["inventory_known"]["shape"] == [2]
    assert nodes["enemy_list_known"]["shape"] == [1]


def test_source_profiles_and_catalog_requirements_resolve() -> None:
    catalog = CONTRACT.catalog
    field_ids = {entry["id"] for entry in catalog["fields"]}
    for field in catalog["fields"]:
        assert field["source"] and field["visibility"] and field["absence"] and field["unit"]
        assert all(evidence in catalog["evidence_rules"] for evidence in field["evidence"])
        if field["kind"] == "number":
            assert catalog["profiles"][field["profile"]]["scale"] > 0
        else:
            assert field["vocabulary"] in CONTRACT.vocabulary["tables"]
    for namespace, mechanics in catalog["mechanics"].items():
        for name, profile in mechanics.items():
            assert CONTRACT.token(namespace, name) > 2
            assert profile["required"] and set(profile["required"]) <= field_ids
            assert profile["source"] and profile["status"] == "reviewed_conditional"


@pytest.mark.parametrize("namespace,enum,path", [
    ("card", "CardId", "sts2_env/core/enums.py"),
    ("power", "PowerId", "sts2_env/core/enums.py"),
    ("relic", "RelicId", "sts2_env/relics/base.py"),
])
def test_frozen_identity_snapshot_matches_native_names_without_imports(namespace: str, enum: str, path: str) -> None:
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    definition = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == enum)
    native = {
        target.id
        for node in definition.body if isinstance(node, ast.Assign)
        for target in node.targets if isinstance(target, ast.Name) and target.id.isupper()
    }
    assert set(CONTRACT.vocabulary["tables"][namespace]["names"][3:]) == native - {"NONE"}


def test_vocabulary_reserved_values_and_oov_does_not_grant_support() -> None:
    assert CONTRACT.vocabulary["tokens"] == {"padding": 0, "oov": 1, "none": 2}
    for table in CONTRACT.vocabulary["tables"].values():
        assert table["names"][:3] == ["<PAD>", "<OOV>", "<NONE>"]
        assert len(table["names"]) == len(set(table["names"]))
        assert table["revision"] == 1
    assert CONTRACT.token("card", "NOT_A_PUBLIC_CARD") == 1
    assert CONTRACT.assess_mechanic("card", "NOT_A_PUBLIC_CARD", ()).code == "OOV"
    assert CONTRACT.token("card", "ANGER") > 2
    assert CONTRACT.assess_mechanic("card", "ANGER", ()).code == "UNREVIEWED_MECHANIC"
    assert CONTRACT.assess_fact(fact("choice.purpose", "unknown")).code == "EXPLICIT_UNKNOWN"
    assert CONTRACT.assess_fact(fact("card.identity", "NOT_A_PUBLIC_CARD")).status == "unsupported"


def test_hidden_payloads_never_affect_receipts_lookup_capacity_or_diagnostics() -> None:
    public = fact("card.identity", "BASH", "owned_inventory")
    baseline = [asdict(CONTRACT.assess_fact(public))]
    for payload in (HiddenPayload(), "concealed permutation", ("concealed",) * 500):
        hidden = PublicFact(payload, payload, "private_ai", public=False)
        receipts = [CONTRACT.assess_fact(item) for item in (hidden, public, hidden)]
        assert [asdict(item) for item in receipts if item is not None] == baseline
        assert CONTRACT.token("card", payload, public=False) is None
        assert CONTRACT.assess_capacity(payload, payload, public=False) is None
        assert CONTRACT.assess_mechanic(payload, payload, payload, public=False) is None


@pytest.mark.parametrize("field,evidence,complete,code", [
    ("card.effective_energy_cost", "owned_inventory", True, "INVALID_EVIDENCE"),
    ("counter.happy_flower_turn_phase", "history_combat", True, "INVALID_EVIDENCE"),
    ("counter.happy_flower_turn_phase", "history_run", False, "INCOMPLETE_HISTORY"),
    ("counter.juggling_attacks_this_turn", "history_combat", False, "INCOMPLETE_HISTORY"),
    ("card.identity", "complete_public_pile", False, "INCOMPLETE_HISTORY"),
    ("card.modifiers", "owned_inventory", False, "INCOMPLETE_HISTORY"),
])
def test_visibility_precedes_value_inspection(field: str, evidence: str, complete: bool, code: str) -> None:
    decision = CONTRACT.assess_fact(fact(field, HiddenPayload(), evidence, complete=complete))
    assert decision.status == "unavailable" and decision.code == code
    assert "HiddenPayload" not in repr(decision)


def test_unavailable_and_known_zero_are_distinct() -> None:
    hidden_value = fact("card.effective_energy_cost", HiddenPayload(), available=False)
    assert CONTRACT.assess_fact(hidden_value).status == "unavailable"
    assert CONTRACT.assess_fact(fact("card.effective_energy_cost", 0)).status == "supported"
    assert CONTRACT.assess_fact(fact("card.printed_energy_cost", 0, "static_catalog")).status == "supported"


@pytest.mark.parametrize("field,value,status", [
    ("card.combat_damage_progress", -3, "supported"),
    ("card.permanent_energy_delta", -1, "supported"),
    ("card.effective_energy_cost", -1, "unsupported"),
    ("card.printed_star_cost", float("nan"), "unsupported"),
    ("card.current_damage", float("inf"), "unsupported"),
    ("card.current_block", 1.5, "unsupported"),
    ("counter.happy_flower_turn_phase", 3, "unsupported"),
    ("counter.pen_nib_attack_phase", 10, "unsupported"),
    ("counter.slow_display_percent", 15, "unsupported"),
    ("counter.slow_display_percent", 20, "supported"),
])
def test_numeric_units_signedness_and_counter_bounds(field: str, value: object, status: str) -> None:
    mapping = next(item for item in CONTRACT.catalog["fields"] if item["id"] == field)
    evidence = mapping["evidence"][0]
    assert CONTRACT.assess_fact(fact(field, value, evidence, complete=True)).status == status


@pytest.mark.parametrize("name", list(CONTRACT.catalog["limits"]))
def test_capacity_edges_do_not_truncate(name: str) -> None:
    limit = CONTRACT.catalog["limits"][name]
    assert CONTRACT.assess_capacity(name, limit).status == "supported"
    overflow = CONTRACT.assess_capacity(name, limit + 1)
    assert (overflow.status, overflow.code, overflow.actual, overflow.limit) == (
        "unsupported", "CAPACITY", limit + 1, limit,
    )
    assert CONTRACT.assess_capacity(name, -1).code == "INVALID_VALUE"


def test_relic_public_history_requirements_are_not_private_field_defaults() -> None:
    base = (fact("relic.identity", "HAPPY_FLOWER", "owned_inventory"), fact("relic.count", 1, "owned_inventory"))
    assert CONTRACT.assess_mechanic("relic", "HAPPY_FLOWER", base).code == "MISSING_REQUIRED"
    missing_history = fact("counter.happy_flower_turn_phase", HiddenPayload(), "history_run")
    assert CONTRACT.assess_mechanic("relic", "HAPPY_FLOWER", (*base, missing_history)).status == "unavailable"
    complete = fact("counter.happy_flower_turn_phase", 2, "history_run", complete=True)
    assert CONTRACT.assess_mechanic("relic", "HAPPY_FLOWER", (*base, complete)).status == "supported"
    assert CONTRACT.assess_fact(fact("relic.enabled", HiddenPayload(), "native_object")).status == "unavailable"


def test_revival_and_power_counter_requirements() -> None:
    illusion = (fact("power.identity", "ILLUSION"), fact("power.amount", 1))
    assert CONTRACT.assess_mechanic("power", "ILLUSION", illusion).status == "unavailable"
    assert CONTRACT.assess_mechanic("power", "ILLUSION", (*illusion, fact("enemy.phase", "reviving"))).status == "supported"
    assert CONTRACT.assess_fact(fact("enemy.phase", HiddenPayload(), "private_ai")).status == "unavailable"
    juggling = (fact("power.identity", "JUGGLING"), fact("power.amount", 2))
    assert CONTRACT.assess_mechanic("power", "JUGGLING", juggling).status == "unavailable"
    assert CONTRACT.assess_mechanic("power", "JUGGLING", (*juggling, fact("counter.juggling_attacks_this_turn", 2, "history_combat", complete=True))).status == "supported"


def test_strike_multiplicity_requires_all_combat_zones_not_one_public_pile() -> None:
    partial = fact("build.strike_count", HiddenPayload(), "complete_public_pile", complete=True, scope="hand_only")
    assert CONTRACT.assess_fact(partial).status == "unavailable"
    all_zones = fact("build.strike_count", 6, "history_combat", complete=True, scope="all_combat_zones")
    assert CONTRACT.assess_fact(all_zones).status == "supported"


def test_pen_nib_does_not_claim_support_for_unrepresented_inflight_readiness() -> None:
    base = (
        fact("relic.identity", "PEN_NIB", "owned_inventory"),
        fact("relic.count", 1, "owned_inventory"),
        fact("counter.pen_nib_attack_phase", 0, "history_run", complete=True),
    )
    assert CONTRACT.assess_mechanic("relic", "PEN_NIB", base).status == "unavailable"
    inflight = fact("build.settled_card_resolution", 0, "history_combat", complete=True)
    assert CONTRACT.assess_mechanic("relic", "PEN_NIB", (*base, inflight)).status == "unsupported"
    settled = replace(inflight, value=1)
    assert CONTRACT.assess_mechanic("relic", "PEN_NIB", (*base, settled)).status == "supported"


def card_facts(name: str, upgrade: int = 0) -> tuple[PublicFact, ...]:
    """Synthetic descriptor for checking the declarative per-card profile."""
    profile = CONTRACT.catalog["mechanics"]["card"][name]
    static = profile["static_public"]
    values = {
        "card.identity": name, "card.type": static["card_type"],
        "card.target": static["target"], "card.upgrade_level": upgrade,
        "card.printed_energy_cost": static["printed_energy_cost"][upgrade],
        "card.printed_star_cost": static["printed_star_cost"][upgrade],
        "card.keywords": (), "card.tags": (), "card.modifiers": (),
        "card.parameters": tuple(profile["parameters"]),
        "card.current_damage": 0, "card.current_block": 0,
        "card.x_energy": int(static["x_energy"]), "card.x_star": int(static["x_star"]),
        "card.unplayable": 0,
    }
    result = []
    for field in profile["required"]:
        mapping = next(item for item in CONTRACT.catalog["fields"] if item["id"] == field)
        result.append(fact(field, values.get(field, 1), mapping["evidence"][0], complete=True, scope=mapping.get("required_scope")))
    return tuple(result)


@pytest.mark.parametrize("name", list(CONTRACT.catalog["mechanics"]["card"]))
@pytest.mark.parametrize("upgrade", [0, 1])
def test_reviewed_card_profile_requirements(name: str, upgrade: int) -> None:
    assert CONTRACT.assess_mechanic("card", name, card_facts(name, upgrade)).status == "supported"


def test_card_modifiers_progress_and_unrepresented_effects_cannot_alias_silently() -> None:
    profile = CONTRACT.catalog["mechanics"]["card"]["RAMPAGE"]
    assert "card.combat_damage_progress" in profile["required"]
    assert "build.strike_count" in CONTRACT.catalog["mechanics"]["card"]["PERFECTED_STRIKE"]["required"]
    assert "build.block" in CONTRACT.catalog["mechanics"]["card"]["BODY_SLAM"]["required"]
    components = CONTRACT.catalog["signature"]["components"]
    for component in ("card_values", "card_valid", "card_modifier_ids", "card_modifier_values", "card_parameter_values"):
        assert component in components
    assert set(components) <= {node["name"] for node in CONTRACT.manifest["nodes"]}
    assert "before tokenization/scaling/float32 rounding" in CONTRACT.catalog["signature"]["rule"]
    assert CONTRACT.assess_fact(fact("card.modifiers", ("affliction:entangled", "enchantment:Sharp"), "owned_inventory", complete=True)).status == "supported"
    assert CONTRACT.assess_fact(fact("card.modifiers", ("enchantment:Momentum",), "owned_inventory", complete=True)).status == "unsupported"
    facts = card_facts("RAMPAGE")
    extra = fact("parameter.draw_count", 1, "static_catalog")
    assert CONTRACT.assess_mechanic("card", "RAMPAGE", (*facts, extra)).status == "unsupported"
    wrong_type = tuple(replace(item, value="SKILL") if item.field == "card.type" else item for item in facts)
    assert CONTRACT.assess_mechanic("card", "RAMPAGE", wrong_type).status == "unsupported"


def test_hash_tampering_is_rejected(tmp_path: Path) -> None:
    manifest = CONTRACT.manifest
    folder = MODULE.SCHEMA_PATH.parent
    for key in ("catalog_file", "vocabulary_file"):
        (tmp_path / manifest[key]).write_bytes((folder / manifest[key]).read_bytes())
    schema = tmp_path / MODULE.SCHEMA_PATH.name
    schema.write_text(json.dumps(manifest), encoding="utf-8")
    assert MODULE.load_contract(schema).manifest["schema"] == manifest["schema"]
    with (tmp_path / manifest["catalog_file"]).open("ab") as handle:
        handle.write(b" ")
    with pytest.raises(ValueError, match="catalog hash mismatch"):
        MODULE.load_contract(schema)


def test_experimental_ownership_and_disabled_extensions_remain_explicit() -> None:
    manifest = CONTRACT.manifest
    assert "PPO owns" in manifest["protocol"]["isolated"]
    assert "stay fixed" in manifest["protocol"]["full_run"]
    assert "M0/M1" in manifest["support"]
    for interface in manifest["disabled_interfaces"].values():
        assert interface == {"enabled": False, "dimensions": 0}


def test_later_acts_do_not_require_act_one_heuristics() -> None:
    assert CONTRACT.assess_fact(fact("build.act", 3)).status == "supported"
    assert CONTRACT.assess_fact(fact("build.floor", 45)).status == "supported"
    assert "act" not in CONTRACT.catalog["mechanics"]["card"]["PERFECTED_STRIKE"]
