"""Phase 6B public support checks, without native state access or feature extraction.

Inputs are trusted public-projection receipts, not CombatState objects. This
module validates individual public facts, mechanic requirements and capacities;
it neither constructs observations nor certifies a whole live combat state.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


SCHEMA_PATH = Path(__file__).with_name("schemas") / "combat_structured_public_v1.json"


@dataclass(frozen=True)
class PublicFact:
    """A source-provider receipt; hidden payloads must never be inspected.

    The future provider must justify public/evidence/complete using the catalog.
    These booleans are not a substitute for a verified source implementation.
    """

    field: object
    value: object
    evidence: str
    public: bool = True
    available: bool = True
    complete: bool = False
    scope: str | None = None


@dataclass(frozen=True)
class SupportDecision:
    """A fixed public diagnostic with no native object or payload formatting."""

    status: str
    code: str
    field: str | None = None
    actual: int | None = None
    limit: int | None = None


@dataclass(frozen=True)
class SupportContract:
    """Loaded versioned definitions, kept separate from simulator dependencies."""

    manifest: Mapping[str, Any]
    catalog: Mapping[str, Any]
    vocabulary: Mapping[str, Any]

    def token(self, namespace: str, name: object, *, public: bool = True) -> int | None:
        """Look up a public identity; OOV does not imply supported mechanics."""
        if public is not True:
            return None
        names = self.vocabulary["tables"][namespace]["names"]
        if not isinstance(name, str):
            return self.vocabulary["tokens"]["oov"]
        try:
            return names.index(name)
        except ValueError:
            return self.vocabulary["tokens"]["oov"]

    def assess_fact(self, fact: PublicFact) -> SupportDecision | None:
        """Classify one public fact, checking evidence before touching its value."""
        if fact.public is not True:
            return None
        if not isinstance(fact.field, str):
            return SupportDecision("unsupported", "UNREVIEWED_FIELD")
        field = next((f for f in self.catalog["fields"] if f["id"] == fact.field), None)
        if field is None:
            return SupportDecision("unsupported", "UNREVIEWED_FIELD")
        if fact.available is not True:
            return SupportDecision("unavailable", "UNAVAILABLE", field["id"])
        if fact.evidence not in field["evidence"]:
            return SupportDecision("unavailable", "INVALID_EVIDENCE", field["id"])
        rule = self.catalog["evidence_rules"][fact.evidence]
        if (rule.get("requires_complete") or field["kind"] == "token_set") and fact.complete is not True:
            return SupportDecision("unavailable", "INCOMPLETE_HISTORY", field["id"])
        if field.get("required_scope") and fact.scope != field["required_scope"]:
            return SupportDecision("unavailable", "INVALID_EVIDENCE", field["id"])

        value = fact.value
        valid = False
        if field["kind"] == "number":
            profile = self.catalog["profiles"][field["profile"]]
            valid = type(value) in (int, float) or (
                type(value) is bool and field["profile"] == "boolean"
            )
            if valid:
                try:
                    valid = math.isfinite(value)
                except OverflowError:
                    valid = False
            if valid:
                valid = (profile["signed"] or value >= 0) and (
                    not profile.get("integer") or int(value) == value
                ) and ("maximum" not in profile or value <= profile["maximum"])
            if valid:
                valid = ("maximum" not in field or value <= field["maximum"]) and (
                    "multiple_of" not in field or value % field["multiple_of"] == 0
                )
        elif field["kind"] == "token":
            valid = isinstance(value, str)
            if valid and self.token(field["vocabulary"], value) in (0, 1):
                if field.get("allow_oov") and self.token(field["vocabulary"], value) == 1:
                    return SupportDecision("supported", "EXPLICIT_UNKNOWN", field["id"])
                return SupportDecision("unsupported", "OOV", field["id"])
        elif field["kind"] == "token_set":
            valid = type(value) in (tuple, list) and all(isinstance(item, str) for item in value)
            if valid and any(self.token(field["vocabulary"], item) in (0, 1, 2) for item in value):
                return SupportDecision("unsupported", "OOV", field["id"])
            if valid:
                valid = len(value) == len(set(value))
        return SupportDecision(
            "supported" if valid else "unsupported",
            "REPRESENTABLE" if valid else "INVALID_VALUE",
            field["id"],
        )

    def assess_mechanic(
        self,
        namespace: str,
        name: object,
        facts: Sequence[PublicFact],
        *,
        public: bool = True,
    ) -> SupportDecision | None:
        """Check a named mechanic fragment and all its required instance facts.

        Call separately for every public modifier and dependent power/choice.
        The future state provider must additionally enforce role requirements,
        complete public field coverage and the shared whole-state support gate.
        """
        if public is not True:
            return None
        if namespace not in self.catalog["mechanics"] or not isinstance(name, str):
            return SupportDecision("unsupported", "UNREVIEWED_MECHANIC")
        if self.token(namespace, name) in (0, 1, 2):
            return SupportDecision("unsupported", "OOV")
        mechanic = self.catalog["mechanics"][namespace].get(name)
        if mechanic is None:
            return SupportDecision("unsupported", "UNREVIEWED_MECHANIC")

        decisions: dict[str, SupportDecision] = {}
        admitted: dict[str, object] = {}
        for fact in facts:
            decision = self.assess_fact(fact)
            if decision is None:
                continue
            if decision.status == "unsupported":
                return decision
            if decision.field in decisions:
                return SupportDecision("unsupported", "INVALID_VALUE", decision.field)
            decisions[decision.field] = decision
            if decision.status == "supported":
                admitted[decision.field] = fact.value
        identity = f"{namespace}.identity"
        if identity in admitted and admitted[identity] != name:
            return SupportDecision("unsupported", "INVALID_VALUE", identity)
        for required in mechanic["required"]:
            if required not in decisions:
                return SupportDecision("unavailable", "MISSING_REQUIRED", required)
            if decisions[required].status != "supported":
                return decisions[required]
        for key, value in mechanic.get("required_values", {}).items():
            if admitted[key] != value:
                return SupportDecision("unsupported", "UNREVIEWED_MECHANIC", key)
        if namespace == "card":
            upgrade = admitted["card.upgrade_level"]
            if upgrade not in (0, 1):
                return SupportDecision("unsupported", "UNREVIEWED_MECHANIC", "card.upgrade_level")
            static = mechanic["static_public"]
            for key, expected_value in (
                ("card.type", static["card_type"]),
                ("card.target", static["target"]),
                ("card.printed_energy_cost", static["printed_energy_cost"][int(upgrade)]),
                ("card.printed_star_cost", static["printed_star_cost"][int(upgrade)]),
                ("card.x_energy", int(static["x_energy"])),
                ("card.x_star", int(static["x_star"])),
            ):
                if admitted[key] != expected_value:
                    return SupportDecision("unsupported", "INVALID_VALUE", key)
            expected = {"parameter." + key for key in mechanic["parameters"]}
            actual = {key for key in admitted if key.startswith("parameter.")}
            names = admitted["card.parameters"]
            if actual != expected or set(names) != set(mechanic["parameters"]):
                return SupportDecision("unsupported", "UNREVIEWED_MECHANIC", "card.parameters")
        if namespace == "power" and name not in ("STRENGTH", "DEXTERITY"):
            if admitted["power.amount"] < 0:
                return SupportDecision("unsupported", "INVALID_VALUE", "power.amount")
        return SupportDecision("supported", "REQUIREMENTS_MET")

    def assess_capacity(
        self, name: str, count: object, *, public: bool = True
    ) -> SupportDecision | None:
        """Check an already projected public count; never count native objects."""
        if public is not True:
            return None
        if name not in self.catalog["limits"]:
            return SupportDecision("unsupported", "UNREVIEWED_FIELD")
        if type(count) is not int or count < 0:
            return SupportDecision("unsupported", "INVALID_VALUE", name)
        limit = self.catalog["limits"][name]
        return SupportDecision(
            "supported" if count <= limit else "unsupported",
            "WITHIN_CAPACITY" if count <= limit else "CAPACITY",
            name, count, limit,
        )


def load_contract(path: Path = SCHEMA_PATH) -> SupportContract:
    """Read a contract and authenticate its catalog/vocabulary byte hashes."""
    manifest = json.loads(path.read_text(encoding="utf-8"))
    artifacts = []
    for name in ("catalog", "vocabulary"):
        filename = manifest[f"{name}_file"]
        if Path(filename).name != filename:
            raise ValueError("Contract references must be sibling artifact names")
        content = (path.parent / filename).read_bytes()
        if hashlib.sha256(content).hexdigest() != manifest[f"{name}_sha256"]:
            raise ValueError(f"Contract {name} hash mismatch")
        artifacts.append(json.loads(content))
    return SupportContract(manifest, *artifacts)
