"""Deterministic 53-array encoding/validation; no native access or neural model."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any

import numpy as np

from .native_public_state import (
    CardRecord, Issue, ProjectedState, ProjectionResult, PublicStateError,
    _capacity, _check, _f, fail,
)
from .structured_public_contract import SupportContract, load_contract


@dataclass(frozen=True)
class EncodingResult:
    status: str
    observation: dict[str, np.ndarray] | None
    action_mask: np.ndarray | None
    issues: tuple[Issue, ...]
    schema: str
    schema_sha256: str


class StructuredCombatEncoder:
    """Pure encoder of admitted public records; never receives native objects."""

    def __init__(self, *, contract: SupportContract | None = None):
        pinned = load_contract()
        if contract is not None and contract != pinned:
            raise ValueError("Encoder requires the pinned 53-array contract; review other versions separately")
        self.contract = contract or pinned
        self._fields = {field["id"]: field for field in self.contract.catalog["fields"]}
        # The content hash covers the exact installed proposal manifest bytes.
        from .structured_public_contract import SCHEMA_PATH
        self.schema_hash = hashlib.sha256(SCHEMA_PATH.read_bytes()).hexdigest()

    def encode(self, projection: ProjectionResult) -> EncodingResult:
        if projection.status not in ("supported", "unavailable", "unsupported") or (projection.status == "supported" and projection.state is None):
            return EncodingResult("unsupported", None, None, (Issue("unsupported", "INVALID_VALUE", "projection", "inconsistent projection status/payload"),),
                                  self.contract.manifest["schema"], self.schema_hash)
        if projection.status != "supported" or projection.state is None:
            return EncodingResult(projection.status, None, None, projection.issues,
                                  self.contract.manifest["schema"], self.schema_hash)
        try:
            obs = self._encode(projection.state)
            self.validate(obs, projection.state.mask, projection.state.legacy)
            return EncodingResult("supported", obs, projection.state.mask.copy(), (),
                                  self.contract.manifest["schema"], self.schema_hash)
        except PublicStateError as error:
            return EncodingResult(error.issue.status, None, None, (error.issue,),
                                  self.contract.manifest["schema"], self.schema_hash)

    def _token(self, namespace: str, value: str, *, unknown: bool = False) -> int:
        token = self.contract.token(namespace, value)
        if token == 0 or (token == 1 and not unknown):
            fail(namespace, "public token outside reviewed vocabulary")
        return token

    def _scale(self, field: str, value: Any) -> float:
        profile = self.contract.catalog["profiles"][self._fields[field]["profile"]]
        result = value / profile["scale"]
        if profile["transform"] == "signed_log1p":
            result = math.copysign(math.log1p(abs(result)), result)
        with np.errstate(over="ignore", invalid="ignore"):
            if not np.isfinite(np.float32(result)):
                fail(field, "public number exceeds finite representation")
        return result

    def _numbers(self, obs: dict[str, np.ndarray], name: str, fields: tuple | list,
                 values: tuple | list, row: Any = None) -> None:
        target, valid = obs[name + "_values"], obs[name + "_valid"]
        if row is not None:
            target, valid = target[row], valid[row]
        if len(fields) != len(values):
            fail(name, "numeric column count mismatch")
        for column, (field, value) in enumerate(zip(fields, values)):
            if value is not None:
                mapping = self._fields[field]
                fact = _f(field, value, mapping["evidence"][0], scope=mapping.get("required_scope"))
                _check(self.contract, (fact,))
                target[column], valid[column] = self._scale(field, value), 1

    def _sparse(self, obs: dict[str, np.ndarray], prefix: str, row: Any,
                namespace: str, entries: tuple[tuple[str, int], ...], field_prefix: str) -> None:
        ids, values, valid = obs[prefix + "_ids"][row], obs[prefix + "_values"][row], obs[prefix + "_valid"][row]
        if not entries:
            ids[0], valid[0] = 2, 1
        if len(entries) > len(ids) or len({name for name, _ in entries}) != len(entries):
            fail(prefix, "sparse capacity or duplicate public key")
        for column, (name, amount) in enumerate(sorted(entries)):
            field = field_prefix + name if field_prefix.endswith(".") else field_prefix
            mapping = self._fields[field]
            _check(self.contract, (_f(field, amount, mapping["evidence"][0]),))
            ids[column] = self._token(namespace, name)
            values[column], valid[column] = self._scale(field, amount), 1

    def _card(self, obs: dict[str, np.ndarray], index: int, card: CardRecord,
              context: tuple) -> None:
        c, v = self.contract, card.values()
        required = set(c.manifest["group_fields"]["card_values"]) | {
            "card.identity", "card.type", "card.target", "card.keywords", "card.tags", "card.modifiers", "card.parameters",
        }
        if not required <= set(v):
            fail("card_values", "public card record lacks explicit scalar/list availability", unavailable=True)
        _check(c, card.facts + context, "card", v["card.identity"])
        for key, amount in card.modifiers:
            _check(c, (_f("card.modifier_amount", amount, "owned_inventory"),), "modifier", key)
        if tuple(key for key, _ in card.modifiers) != v["card.modifiers"] or tuple(key for key, _ in card.parameters) != v["card.parameters"]:
            fail("card.modifiers", "public named fields disagree with signature")
        obs["card_present"][index] = 1
        obs["card_tokens"][index] = [self._token(ns, v[field]) for ns, field in zip(
            ("card", "card_type", "target"), ("card.identity", "card.type", "card.target"))]
        fields = c.manifest["group_fields"]["card_values"]
        self._numbers(obs, "card", fields, tuple(v[field] for field in fields), index)
        for kind, namespace in (("keyword", "keyword"), ("tag", "tag")):
            entries = v["card." + kind + "s"]
            _capacity(c, kind + "s_per_card", len(entries))
            if not entries:
                obs["card_" + kind + "_ids"][index, 0] = 2
            for column, name in enumerate(sorted(entries)):
                obs["card_" + kind + "_ids"][index, column] = self._token(namespace, name)
        _capacity(c, "modifiers_per_card", len(card.modifiers))
        _capacity(c, "parameters_per_card", len(card.parameters))
        self._sparse(obs, "card_modifier", index, "modifier", card.modifiers, "card.modifier_amount")
        self._sparse(obs, "card_parameter", index, "parameter", card.parameters, "parameter.")

    def _encode(self, state: ProjectedState) -> dict[str, np.ndarray]:
        c = self.contract
        obs = {node["name"]: np.zeros(node["shape"], dtype=node["dtype"]) for node in c.manifest["nodes"]}
        if len(state.zones) != 6 or state.zones[1] is None:
            fail("zone.known", "six zones and a complete public hand required")
        _capacity(c, "hand", len(state.zones[1]))
        _capacity(c, "candidates", len(state.candidates))
        _capacity(c, "enemies", len(state.enemies))
        _capacity(c, "relic_rows", len(state.relics))
        _capacity(c, "potions", state.potion_capacity)
        if len(state.potions) != state.potion_capacity or len(state.powers) != len(state.enemies) + 1:
            fail("inventory.known", "public owner/inventory cardinality mismatch")
        obs["legacy"] = state.legacy.copy()
        context_fields = c.manifest["group_fields"]["context_values"]
        context = tuple(_f(field, value, "complete_public_pile" if field == "build.strike_count" else "history_combat" if field == "build.settled_card_resolution" else "display",
                           scope="all_combat_zones" if field == "build.strike_count" else None)
                        for field, value in zip(context_fields, state.context))
        _check(c, context)
        all_cards = [card for zone in state.zones if zone is not None for card in zone] + [candidate.card for candidate in state.candidates]
        by_signature = {}
        for card in all_cards:
            _check(c, card.facts + context, "card", card.values().get("card.identity", "<OOV>"))
            by_signature[card.signature()] = card
        _capacity(c, "card_rows", len(by_signature))
        # JSON provides a total deterministic order even when optional numeric
        # columns differ between None and an integer. It contains public data only.
        signatures = sorted(by_signature, key=lambda signature: json.dumps(signature, ensure_ascii=True, separators=(",", ":")))
        refs = {signature: i + 1 for i, signature in enumerate(signatures)}
        for index, signature in enumerate(signatures):
            self._card(obs, index, by_signature[signature], context)
        for zone_index, zone in enumerate(state.zones):
            if zone is None:
                continue
            obs["zone_known"][zone_index] = 1
            for card in zone:
                obs["zone_counts"][zone_index, refs[card.signature()] - 1] += 1
        for index, card in enumerate(state.zones[1]):
            obs["hand_refs"][index] = refs[card.signature()]
        for index, candidate in enumerate(state.candidates):
            obs["candidate_refs"][index] = refs[candidate.card.signature()]
            obs["candidate_source_pile"][index] = self._token("pile", candidate.pile)
            obs["candidate_selected"][index], obs["candidate_toggle_eligible"][index] = candidate.selected, candidate.eligible
        fields = next(n["fields"] for n in c.manifest["nodes"] if n["name"] == "choice_values")
        self._numbers(obs, "choice", fields, state.choice_values)
        obs["choice_tokens"][:] = [self._token(ns, name, unknown=ns in ("purpose", "choice_source")) for ns, name in zip(("choice_mode", "purpose", "choice_source"), state.choice_tokens)]
        self._numbers(obs, "context", context_fields, state.context)
        obs["context_tokens"][:] = [self._token(ns, name) for ns, name in zip(("encounter", "decision_owner"), state.context_tokens)]
        for index, enemy in enumerate(state.enemies):
            obs["enemy_ids"][index] = self._token("monster", enemy.name)
            obs["enemy_present"][index] = 1
            self._numbers(obs, "enemy", ("enemy.current_hp", "enemy.max_hp", "enemy.block", "enemy.alive"), enemy.values, index)
            obs["enemy_phase"][index] = 1 if enemy.phase is None else self._token("phase", enemy.phase)
            _capacity(c, "intents", len(enemy.intents))
            for slot in range(3):
                if slot >= len(enemy.intents):
                    obs["intent_ids"][index, slot] = 2
                    continue
                intent = enemy.intents[slot]
                obs["intent_ids"][index, slot] = self._token("intent", intent.kind)
                self._numbers(obs, "intent", ("intent.damage", "intent.hits"), (intent.damage, intent.hits), (index, slot))
        # Pooling groups are sorted on their complete public state, not IDs alone.
        for index, relic in enumerate(sorted(state.relics, key=lambda r: (r.name, r.counters, str(r.enabled), str(r.used_up)))):
            facts = (_f("relic.identity", relic.name, "owned_inventory"), _f("relic.count", 1, "owned_inventory"))
            facts += tuple(_f("counter." + key, amount, "history_run") for key, amount in relic.counters)
            if relic.name == "PEN_NIB":
                facts += (_f("build.settled_card_resolution", state.context[-1], "history_combat"),)
            _check(c, facts, "relic", relic.name)
            obs["relic_ids"][index] = self._token("relic", relic.name)
            obs["relic_present"][index], obs["relic_counts"][index] = 1, 1
            self._numbers(obs, "relic", ("relic.enabled", "relic.used_up"), (relic.enabled, relic.used_up), index)
            _capacity(c, "counters_per_relic", len(relic.counters))
            self._sparse(obs, "relic_counter", index, "counter", relic.counters, "counter.")
        for slot, potion in enumerate(state.potions):
            obs["potion_slots"][slot, 0] = 1
            if potion is None:
                obs["potion_tokens"][slot] = 2
                continue
            _check(c, (_f("potion.identity", potion.name, "owned_inventory"), _f("potion.target", potion.target),
                       _f("potion.usage", potion.usage), _f("potion.slot_available", 1), _f("potion.occupied", 1)), "potion", potion.name)
            obs["potion_tokens"][slot] = [self._token(ns, name) for ns, name in zip(("potion", "potion_target", "potion_usage"), (potion.name, potion.target, potion.usage))]
            obs["potion_slots"][slot, 1] = 1
        for owner, powers in enumerate(state.powers):
            _capacity(c, "powers_per_owner", len(powers))
            if len({power.name for power in powers}) != len(powers):
                fail("power.identity", "duplicate public power rows")
            obs["power_list_known"][owner] = 1
            for index, power in enumerate(sorted(powers, key=lambda p: p.name)):
                facts = (_f("power.identity", power.name), _f("power.amount", power.amount))
                facts += tuple(_f("counter." + key, value, "display" if key == "slow_display_percent" else "history_combat") for key, value in power.counters)
                if power.name == "ILLUSION":
                    facts += (_f("enemy.phase", state.enemies[owner - 1].phase if owner else None),)
                _check(c, facts, "power", power.name)
                obs["power_ids"][owner, index] = self._token("power", power.name)
                obs["power_values"][owner, index], obs["power_valid"][owner, index] = self._scale("power.amount", power.amount), 1
                _capacity(c, "counters_per_power", len(power.counters))
                self._sparse(obs, "power_counter", (owner, index), "counter", power.counters, "counter.")
        obs["inventory_known"][:], obs["enemy_list_known"][:] = 1, 1
        return obs

    def validate(self, obs: dict[str, np.ndarray], mask: np.ndarray, legacy: np.ndarray) -> None:
        """Validate storage, references, multiplicity, padding and action alignment."""
        nodes = {node["name"]: node for node in self.contract.manifest["nodes"]}
        if set(obs) != set(nodes):
            fail("schema", "Dict keys differ from contract")
        for name, node in nodes.items():
            array = obs[name]
            if not isinstance(array, np.ndarray) or array.shape != tuple(node["shape"]) or array.dtype != np.dtype(node["dtype"]) or not np.isfinite(array).all():
                fail(name, "shape/dtype/finite invariant failed")
            if array.dtype == np.uint8 and not np.isin(array, (0, 1)).all():
                fail(name, "boolean invariant failed")
            if array.dtype == np.int32 and (array < 0).any():
                fail(name, "negative token/count/reference")
            vocabulary = node.get("vocabulary")
            if vocabulary:
                vocabularies = [vocabulary] if isinstance(vocabulary, str) else vocabulary
                for column, namespace in enumerate(vocabularies):
                    values = array if isinstance(vocabulary, str) else array[..., column]
                    if (values >= len(self.contract.vocabulary["tables"][namespace]["names"])).any():
                        fail(name, "token outside pinned vocabulary")
        if obs["legacy"].tobytes() != legacy.tobytes() or obs["legacy"].shape != legacy.shape or legacy.dtype != np.float32:
            fail("legacy", "legacy prefix not byte-identical")
        if mask.shape != (115,) or not np.isin(mask, (0, 1)).all() or not mask.any():
            fail("actions", "native mask invalid")
        present = obs["card_present"].astype(bool)
        def names(namespace: str, ids: np.ndarray) -> list[str]:
            table = self.contract.vocabulary["tables"][namespace]["names"]
            return [table[int(token)] for token in ids]

        for indicator in ("card_present", "enemy_present", "relic_present"):
            empty = np.flatnonzero(obs[indicator] == 0)
            if len(empty) and obs[indicator][empty[0]:].any():
                fail(indicator, "noncontiguous public row padding")
        for index in np.flatnonzero(present):
            card_name = names("card", obs["card_tokens"][index, :1])[0]
            profile = self.contract.catalog["mechanics"]["card"].get(card_name)
            if profile is None:
                fail("card.identity", "present card has no reviewed profile")
            required = (0, 1, 2, 7, 8, 9, 10, 11)
            if not obs["card_valid"][index, list(required)].all():
                fail("card_valid", "required card scalar unavailable")
            level = obs["card_values"][index, 0]
            if level not in (0, 1):
                fail("card.upgrade_level", "invalid represented upgrade")
            static = profile["static_public"]
            if names("card_type", obs["card_tokens"][index, 1:2])[0] != static["card_type"] or names("target", obs["card_tokens"][index, 2:3])[0] != static["target"]:
                fail("card_tokens", "card type/target disagrees with reviewed profile")
            for column, raw, field in ((1, static["printed_energy_cost"][int(level)], "card.printed_energy_cost"),
                                       (2, static["printed_star_cost"][int(level)], "card.printed_star_cost"),
                                       (7, int(static["x_energy"]), "card.x_energy"),
                                       (8, int(static["x_star"]), "card.x_star")):
                if obs["card_values"][index, column] != np.float32(self._scale(field, raw)):
                    fail(field, "represented static scalar disagrees with profile")
        for name in ("hand_refs", "candidate_refs"):
            refs = obs[name]
            if (refs > len(present)).any() or any(not present[int(ref) - 1] for ref in refs if ref):
                fail(name, "dangling card reference")
            first_empty = np.flatnonzero(refs == 0)
            if len(first_empty) and np.any(refs[first_empty[0]:]):
                fail(name, "noncontiguous ordered slot padding")
        for name in ("card_tokens", "card_values", "card_valid", "card_keyword_ids", "card_tag_ids",
                     "card_modifier_ids", "card_modifier_values", "card_modifier_valid", "card_parameter_ids", "card_parameter_values", "card_parameter_valid"):
            if obs[name][~present].any():
                fail(name, "nonzero padded card row")
        if (obs["zone_counts"][:, ~present] != 0).any() or obs["zone_counts"][obs["zone_known"] == 0].any():
            fail("zone_counts", "unknown zone or absent card has counts")
        counts = np.bincount(obs["hand_refs"], minlength=257)[1:]
        if not np.array_equal(counts, obs["zone_counts"][1]) or obs["zone_known"][1] != 1:
            fail("hand_refs", "hand multiplicity disagrees with zone counts")
        for prefix in ("card", "choice", "context", "enemy", "intent", "relic", "power", "card_modifier", "card_parameter", "relic_counter", "power_counter"):
            if np.any(obs[prefix + "_values"][obs[prefix + "_valid"] == 0]):
                fail(prefix, "unavailable numeric cells must be zero")
        for prefix in ("card_modifier", "card_parameter", "relic_counter", "power_counter"):
            for ids, values, valid in zip(obs[prefix + "_ids"].reshape(-1, obs[prefix + "_ids"].shape[-1]),
                                          obs[prefix + "_values"].reshape(-1, obs[prefix + "_values"].shape[-1]),
                                          obs[prefix + "_valid"].reshape(-1, obs[prefix + "_valid"].shape[-1])):
                used = ids[ids != 0]
                if len(used) != len(set(used.tolist())) or (ids == 1).any() or ((ids == 0) & ((valid != 0) | (values != 0))).any() or ((ids == 2) & (values != 0)).any():
                    fail(prefix, "sparse key/value/valid alignment failed")
                if (ids == 2).any() and len(used) != 1:
                    fail(prefix, "NONE mixed with real keys")
                if np.any(valid[ids != 0] != 1):
                    fail(prefix, "admitted named parameter/counter lacks its value")
                empty = np.flatnonzero(ids == 0)
                if len(empty) and ids[empty[0]:].any():
                    fail(prefix, "noncontiguous sparse key padding")
        for key in ("card_keyword_ids", "card_tag_ids"):
            for row in obs[key][present]:
                used = row[row != 0]
                if not len(used) or (used == 1).any() or len(set(used.tolist())) != len(used) or (2 in used and len(used) != 1):
                    fail(key, "incomplete or duplicate named public set")
        enemy_present = obs["enemy_present"].astype(bool)
        for name in ("enemy_ids", "enemy_values", "enemy_valid", "enemy_phase", "intent_ids", "intent_values", "intent_valid"):
            if obs[name][~enemy_present].any():
                fail(name, "nonzero padded enemy")
        owner_present = np.r_[True, enemy_present]
        for name in ("power_ids", "power_values", "power_valid", "power_counter_ids", "power_counter_values", "power_counter_valid", "power_list_known"):
            if obs[name][~owner_present].any():
                fail(name, "padded owner has powers")
        if not obs["power_list_known"][owner_present].all() or not obs["inventory_known"].all() or not obs["enemy_list_known"].all():
            fail("inventory_known", "incomplete required public lists")
        for owner in np.flatnonzero(owner_present):
            ids = obs["power_ids"][owner]
            real = ids != 0
            if np.any(ids[real] <= 2) or len(set(ids[real].tolist())) != int(real.sum()):
                fail("power.identity", "invalid or duplicate power identities")
            if not obs["power_valid"][owner, real].all():
                fail("power.amount", "present power has unknown amount")
            for key in ("power_values", "power_valid", "power_counter_ids", "power_counter_values", "power_counter_valid"):
                if obs[key][owner, ~real].any():
                    fail(key, "nonzero padded power row")
            for name in names("power", ids[real]):
                if name not in self.contract.catalog["mechanics"]["power"]:
                    fail("power.identity", "unreviewed represented power")
        relic_present = obs["relic_present"].astype(bool)
        for name in ("relic_ids", "relic_counts", "relic_values", "relic_valid", "relic_counter_ids", "relic_counter_values", "relic_counter_valid"):
            if obs[name][~relic_present].any():
                fail(name, "nonzero padded relic")
        if np.any(obs["relic_counts"][relic_present] <= 0):
            fail("relic_counts", "present relic lacks multiplicity")
        if any(name not in self.contract.catalog["mechanics"]["relic"] for name in names("relic", obs["relic_ids"][relic_present])):
            fail("relic.identity", "unreviewed represented relic")
        for slot in range(9):
            available, occupied = obs["potion_slots"][slot]
            if occupied > available or (not available and obs["potion_tokens"][slot].any()) or (available and not occupied and not np.all(obs["potion_tokens"][slot] == 2)):
                fail("potion_slots", "potion hole/availability invariant failed")
            if occupied and np.any(obs["potion_tokens"][slot] <= 2):
                fail("potion_slots", "occupied potion lacks identity/target/usage")
        candidates = obs["candidate_refs"] != 0
        if any(obs[name][~candidates].any() for name in ("candidate_source_pile", "candidate_selected", "candidate_toggle_eligible")):
            fail("candidate_refs", "nonzero padded candidate")
        if obs["choice_values"][0] == 0:
            if candidates.any() or obs["choice_values"][1:].any() or np.any(obs["choice_tokens"] != 2) or mask[0] != 1:
                fail("choice.active", "inactive choice has candidates")
        else:
            if obs["choice_values"][0] != 1 or not obs["choice_valid"].all():
                fail("choice.active", "active chooser lacks complete header")
            bounds = []
            for column, field in ((1, "choice.minimum"), (2, "choice.maximum")):
                raw = round(float(obs["choice_values"][column]) * 114)
                if raw < 0 or obs["choice_values"][column] != np.float32(self._scale(field, raw)):
                    fail(field, "invalid represented chooser bound")
                bounds.append(raw)
            minimum, maximum = bounds
            selected = int(obs["candidate_selected"].sum())
            if minimum > maximum or selected > maximum or obs["choice_values"][3] not in (0, 1):
                fail("choice.minimum", "inconsistent public selection bounds")
            multi = minimum != 1 or maximum != 1
            if obs["choice_tokens"][0] != self._token("choice_mode", "multi" if multi else "single"):
                fail("choice.mode", "mode disagrees with public selection bounds")
            eligible = candidates & ((not multi) | obs["candidate_selected"].astype(bool) | (selected < maximum))
            confirm = selected >= minimum or (obs["choice_values"][3] == 1 and selected == 0)
            if not np.array_equal(eligible, obs["candidate_toggle_eligible"]) or obs["choice_values"][4] != int(confirm):
                fail("choice.can_confirm", "chooser header/toggles disagree with selection")
            expected = np.r_[obs["choice_values"][4], obs["candidate_toggle_eligible"]]
            if not np.array_equal(expected, mask):
                fail("actions", "candidate legality differs from incoming native mask")
