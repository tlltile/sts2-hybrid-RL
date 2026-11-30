"""Pure opt-in compact public POMDP contract; no legacy encoder invocation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from sts2_env.cards.base import CardInstance
from sts2_env.powers.base import PowerInstance
from sts2_env.powers.common import (
    ArtifactPower, DexterityPower, FrailPower, ShrinkPower, StrengthPower,
    VulnerablePower, WeakPower,
)
from sts2_env.relics.starter import BurningBlood

if TYPE_CHECKING:
    from sts2_env.core.combat import CombatState
    from sts2_env.core.creature import Creature
    from sts2_env.run.run_state import PlayerState

SCHEMA_PATH = Path(__file__).with_name("schemas") / "combat_compact_mvp_v1.json"
SCHEMA_BYTES = SCHEMA_PATH.read_bytes()
MANIFEST = json.loads(SCHEMA_BYTES)
SCHEMA_ID = MANIFEST["schema"]
SCHEMA_HASH = hashlib.sha256(SCHEMA_BYTES).hexdigest()
T_SIZE, B_SIZE, OBS_SIZE = 425, 57, 482
CARD_NAMES = tuple(card["id"] for card in MANIFEST["cards"])
CARDS = {card["id"]: card for card in MANIFEST["cards"]}
ENEMIES = tuple(MANIFEST["enemies"])
CAP = MANIFEST["capacities"]
POWER_CLASSES = {cls.__name__.removesuffix("Power").upper(): cls for cls in (
    StrengthPower, DexterityPower, VulnerablePower, WeakPower, FrailPower, ArtifactPower, ShrinkPower,
)}


class CompactUnsupported(ValueError):
    """Stop the task: no substituted observation, game loss or retry."""

    def __init__(self, field: str, reason: str):
        self.field, self.reason = field, reason
        super().__init__(f"{field}: {reason}")


def require(condition: bool, field: str, reason: str) -> None:
    if not condition:
        raise CompactUnsupported(field, reason)


def integer(value: object, field: str, *, signed: bool = False) -> int:
    require(type(value) is int and abs(value) <= 1_000_000_000 and (signed or value >= 0), field, "invalid public integer")
    return value


def public_powers(creature: Creature, allowed: list[str]) -> dict[str, int]:
    result = {}
    for key, power in creature.powers.items():
        # Visibility/type gating precedes value lookup/counts/diagnostics.
        if not isinstance(power, PowerInstance):
            continue
        name = power.power_id.name
        require(name in allowed, "power", "unreviewed visible status")
        require(key == power.power_id and type(power) is POWER_CLASSES[name], "power", "unreviewed status implementation/binding")
        require(name not in result, "power", "duplicate public status")
        # Infinite Shrink is a Single-stack effect; certify only its visible
        # presence, not an internal negative duration sentinel or applier.
        result[name] = 1 if name == "SHRINK" else integer(power.amount, "power.amount", signed=True)
    return result


def public_card(card: CardInstance, owner: Creature, persistent: bool = False,
                persistent_owner: PlayerState | None = None) -> tuple[int, int, dict[str, Any]]:
    require(type(card) is CardInstance, "card", "unreviewed public card type")
    name = card.card_id.name
    require(name in CARDS, "card.identity", "identity outside compact population")
    require(type(card.upgraded) in (bool, int) and card.upgraded in (0, 1), "card.upgrade", "unsupported level")
    u, spec = int(card.upgraded), CARDS[name]
    require(name != "SLIMED" or not u, "card.upgrade", "Slimed cannot be upgraded")
    require(name != "SLIMED" or not persistent, "deck", "generated status in persistent deck")
    card_owner = getattr(card, "owner", None)
    require(card_owner is owner or (persistent and (card_owner is None or card_owner is persistent_owner)),
            "card.owner", "wrong public inventory owner")
    require(not card.enchantments and not card.combat_vars.get("_affliction"), "card.modifier", "visible modifier not admitted")
    require(card.keywords == frozenset(spec["keywords"]), "card.keywords", "changed public keywords")
    require(card.card_type.name == spec["type"] and card.target_type.name == spec["target"], "card.type", "changed public type/target")
    face = (card.cost, card.base_damage or 0, card.base_block or 0)
    expected = (spec["cost"][u], spec["damage"][u], spec["block"][u])
    require(face == expected and all(type(v) is int for v in face), "card.face", "changed cost/damage/block outside reviewed population")
    star = card.combat_vars.get("_turn_star_cost_override", card.combat_vars.get("_combat_star_cost_override", card.star_cost))
    require(star == 0 and not card.has_energy_cost_x and not card.has_star_cost_x, "card.cost", "star/X cost not admitted")
    for key, expected_value in (("cards", spec["draw"][u]), ("vulnerable", spec["vulnerable"][u])):
        value = card.effect_vars.get(key, 0)
        require(type(value) is int and value == expected_value, "card.effect", "changed public effect parameter")
    return CARD_NAMES.index(name), u, spec


def encode_compact(combat: CombatState, *, arm: str = "M1") -> np.ndarray:
    """Encode complete common admission first, then hide only B for M0.

    Draw, AI, RNG, deck_version, native histories and gameplay hooks are never
    read. All ordered slots retain their native action indices.
    """
    require(arm in ("M0", "M1"), "arm", "expected M0 or M1")
    state, owner = combat.current_player_state, combat.player
    require(len(combat.combat_player_states) == 1 and state.creature is owner, "owner", "single-player only")
    require(combat.ascension_level == 0 and state.player_state.character_id == "Ironclad", "task", "Ironclad A0 only")
    require(combat.pending_choice is None, "choice", "pending choices are outside MVP")
    require(len(state.relics) == 1 and type(state.relics[0]) is BurningBlood and state.relics[0].enabled, "relic", "only enabled Burning Blood admitted")
    require(state.player_state.relics == ["BURNING_BLOOD"], "relic", "persistent relic inventory outside MVP")
    require(all(potion is None for potion in (*state.potions, *state.player_state.potions)), "potion", "held potions outside MVP")
    require(state.base_max_energy == 3, "energy", "maximum energy profile is fixed at three")
    require(len(combat.enemies) <= 5 and len(state.hand) <= 10, "capacity", "action slot capacity exceeded")
    require(not combat.allies, "owner", "allies outside MVP")
    powers = public_powers(owner, MANIFEST["player_powers"])
    zones = (state.player_state.deck, state.hand, state.discard, state.exhaust, state.play)
    rows = []
    for i, zone in enumerate(zones):
        require(len(zone) <= (CAP["persistent"] if i == 0 else CAP["public_combat_zone"]), "capacity", "public card zone capacity exceeded")
        rows.append([public_card(card, owner, i == 0, state.player_state) for card in zone])
    public_combat = [card for zone in zones[1:] for card in zone]
    require(len({id(card) for card in public_combat}) == len(public_combat), "zones", "duplicate physical public combat card")
    require(len({id(card) for card in zones[0]}) == len(zones[0]), "deck", "duplicate persistent instance")
    require(not {id(card) for card in zones[0]}.intersection(map(id, public_combat)), "deck", "F3 scope alias")
    obs = np.zeros(OBS_SIZE, np.float32)
    maximum = integer(owner.max_hp, "max_hp")
    require(maximum > 0, "max_hp", "nonpositive maximum")
    hp, block = integer(owner.current_hp, "hp"), integer(owner.block, "block")
    energy, stars = integer(state.energy, "energy"), integer(state.stars, "stars")
    require(stars == 0, "stars", "stars outside MVP")
    obs[:5] = (hp / maximum, block / 50, energy / 10, 3 / 10, 0)
    for i, name in enumerate(MANIFEST["player_powers"][:6]):
        obs[5+i] = powers.get(name, 0) / 20
    for slot, (identity, u, spec) in enumerate(rows[1]):
        card = state.hand[slot]
        start = 11 + slot * 5
        # Old ordinal identity coordinate intentionally remains redacted.
        obs[start+1:start+5] = (card.cost / 5, (card.base_damage or 0) / 50,
                               (card.base_block or 0) / 50, int(card.is_attack))
        start = 225 + slot * 15
        obs[start] = 1
        obs[start+1+identity] = 1
        obs[start+9:start+15] = (u, spec["draw"][u]/5, spec["vulnerable"][u]/5,
                                spec["hits"]/5, spec["block_damage"], 1)
    obs[62:64] = (len(state.discard)/20, len(state.exhaust)/20)
    for slot, enemy in enumerate(combat.enemies):
        require(enemy.monster_id in ENEMIES, "enemy", "enemy outside reviewed weak population")
        ep = public_powers(enemy, MANIFEST["enemy_powers"])
        ehp, emax, eb = integer(enemy.current_hp, "enemy.hp"), integer(enemy.max_hp, "enemy.max_hp"), integer(enemy.block, "enemy.block")
        require(emax > 0, "enemy.max_hp", "nonpositive maximum")
        start = 67 + slot * 30
        obs[start:start+3] = (int(enemy.is_alive), ehp/emax, eb/50)
        obs[start+11:start+14] = (ep.get("VULNERABLE", 0)/10, 0, ep.get("STRENGTH", 0)/10)
        start = 375 + slot * 10
        obs[start] = 1
        obs[start+1+ENEMIES.index(enemy.monster_id)] = 1
        obs[start+8:start+10] = (ehp/100, emax/100)
    obs[:217] = np.clip(obs[:217], -1, 10)
    obs[217:225] = (hp/100, maximum/100, integer(combat.turn_count, "turn")/20,
                    powers.get("SHRINK", 0), 0, 0, 1, 1)
    for index, zone in enumerate((rows[0], rows[2], rows[3])):
        start = T_SIZE + index * 19
        obs[start:start+3] = (1, len(zone)/20, 0)
        histogram = np.zeros(16, np.int32)
        for identity, upgraded, _ in zone:
            histogram[identity*2+upgraded] += 1
        obs[start+3:start+19] = histogram / 20
    require(np.isfinite(obs).all(), "observation", "nonfinite value")
    if arm == "M0":
        obs[T_SIZE:] = 0
    return obs
