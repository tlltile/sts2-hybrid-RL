"""Versioned public, pre-action card-reward features; no hidden run inspection.

The vocabulary and every feature convention are bound by SCHEMA_HASH. Rewards
are represented by native indices, never sorted/compacted by desirability.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from sts2_env.core.enums import CardRarity, CardType, RoomType
from sts2_env.gym_env.episode_trace import pending_choice
from sts2_env.gym_env.shop_event_actions import MenuToken
from sts2_env.relics.base import RelicId
from sts2_env.run.reward_objects import CardReward

SCHEMA = "public-card-selection-1"
MAX_OFFERS = 16
SKIP = MAX_OFFERS
CARD_NAMES = tuple(json.loads((Path(__file__).with_name("schemas") / "selection_v2_1.json").read_text())["card_names"])
RELIC_NAMES = tuple(sorted(r.name for r in RelicId))
CARD_INDEX = {name: i for i, name in enumerate(CARD_NAMES)}
RELIC_INDEX = {name: i for i, name in enumerate(RELIC_NAMES)}
TYPE_NAMES = tuple(t.name for t in CardType)
RARITY_NAMES = tuple(r.name for r in CardRarity)
RUN_FIELDS = ("hp", "max_hp", "gold", "act_index", "total_floor", "act_floor", "ascension", "deck_size", "relic_count", "held_potions")
CANDIDATE_FIELDS = ("present", "card_token", "upgraded", "cost", "star_cost", "damage", "block", "type_token", "rarity_token", "enchantment_count")
# Explicit reviewed displayed counters only. No reflection over relic __dict__.
VISIBLE_COUNTERS = {"HAPPY_FLOWER": ("_turns_seen", 3), "NUNCHAKU": ("_attacks_played", 10), "PEN_NIB": ("_attacks_played", 10)}
MANIFEST = dict(schema=SCHEMA, max_offers=MAX_OFFERS, skip_action=SKIP, card_names=CARD_NAMES,
                relic_names=RELIC_NAMES, type_names=TYPE_NAMES, rarity_names=RARITY_NAMES,
                run_fields=RUN_FIELDS, candidate_fields=CANDIDATE_FIELDS,
                deck_fields=("base_count", "upgraded_count", "enchantment_count"),
                relic_fields=("present", "counter_known", "counter"), visible_counters=VISIBLE_COUNTERS,
                convention="raw float32; card token=index+1; PAD=0; overflow/unknown rejects; terminal=all-zero")


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


SCHEMA_HASH = hashlib.sha256(canonical(MANIFEST).encode()).hexdigest()


class CardSelectionUnsupported(RuntimeError):
    """Explicit interface/support failure, never a fabricated game loss."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CardSelectionUnsupported(message)


def observation_space() -> gym.spaces.Dict:
    return gym.spaces.Dict(dict(
        run=gym.spaces.Box(0, np.inf, (len(RUN_FIELDS),), np.float32),
        deck=gym.spaces.Box(0, np.inf, (len(CARD_NAMES), 3), np.float32),
        relics=gym.spaces.Box(0, np.inf, (len(RELIC_NAMES), 3), np.float32),
        candidates=gym.spaces.Box(-np.inf, np.inf, (MAX_OFFERS, len(CANDIDATE_FIELDS)), np.float32),
    ))


def empty_observation() -> dict[str, np.ndarray]:
    return {key: np.zeros(space.shape, np.float32) for key, space in observation_space().spaces.items()}


def serialize_observation(obs: dict[str, np.ndarray]) -> dict:
    return {key: value.tolist() for key, value in obs.items()}


def observation_hash(obs: dict[str, np.ndarray]) -> str:
    return hashlib.sha256(canonical(serialize_observation(obs)).encode()).hexdigest()


def card_public(card: Any) -> dict:
    """Only the displayed card identity and printed properties, no owner/pointers."""
    return dict(id=card.card_id.name, upgraded=card.upgraded, cost=card.cost, star_cost=card.star_cost,
                damage=card.base_damage or 0, block=card.base_block or 0, type=card.card_type.name,
                rarity=card.rarity.name, enchantments=dict(card.enchantments))


def encode_public(public: dict) -> dict[str, np.ndarray]:
    """Pure projection of an explicit whitelist, usable independently of a manager."""
    obs = empty_observation()
    obs["run"][:] = [public[name] for name in RUN_FIELDS]
    for card in public["deck"]:
        require(card["id"] in CARD_INDEX and card["upgraded"] in (False, True), "Unknown deck identity/upgrade")
        row = obs["deck"][CARD_INDEX[card["id"]]]
        row[int(card["upgraded"])] += 1
        row[2] += len(card["enchantments"])
    for relic in public["relics"]:
        require(relic["id"] in RELIC_INDEX, "Unknown relic identity")
        index = RELIC_INDEX[relic["id"]]
        require(obs["relics"][index, 0] == 0, "Duplicate relic identity")
        obs["relics"][index] = [1, relic["counter"] is not None, relic["counter"] or 0]
    require(len(public["candidates"]) <= MAX_OFFERS, "Card offer capacity exceeded")
    for i, card in enumerate(public["candidates"]):
        require(card["id"] in CARD_INDEX and card["upgraded"] in (False, True), "Unknown offered card identity/upgrade")
        require(card["type"] in TYPE_NAMES and card["rarity"] in RARITY_NAMES, "Unknown card type/rarity")
        obs["candidates"][i] = [1, CARD_INDEX[card["id"]]+1, card["upgraded"], card["cost"], card["star_cost"],
                                 card["damage"], card["block"], TYPE_NAMES.index(card["type"])+1,
                                 RARITY_NAMES.index(card["rarity"])+1, len(card["enchantments"])]
    require(all(np.isfinite(v).all() for v in obs.values()), "Nonfinite public feature")
    require(observation_space().contains(obs), "Public feature outside declared space")
    return obs


def ordinary_reward(env: Any) -> bool:
    """Route only live encounter-generated single-pick Act1 hallway/elite rewards.

    Event-created rewards and pending choices belong to the frozen controllers.
    A visible ordinary offer beyond capacity is an error, not delegated away.
    """
    mgr = env.unwrapped._mgr
    if mgr is None or mgr.phase != mgr.PHASE_CARD_REWARD or mgr.get_combat_state() is not None:
        return False
    if pending_choice(mgr) is not None:
        return False
    reward = mgr._current_reward
    return (isinstance(reward, CardReward) and reward.cards_to_pick == 1
            and reward.card_creation_source == "encounter" and reward.generation_context == "combat"
            and mgr._current_room_type in (RoomType.MONSTER, RoomType.ELITE))


@dataclass(frozen=True)
class CardMenu:
    observation: dict[str, np.ndarray]
    public: dict
    mask: np.ndarray
    tokens: tuple[MenuToken | None, ...]
    context_hash: str


def read_card_menu(env: Any) -> CardMenu:
    require(ordinary_reward(env), "Not an admitted ordinary encounter card reward")
    menu = env.menu()
    mgr = env.unwrapped._mgr
    player = mgr.run_state.player
    from sts2_env.core.gameplay_revisions import gameplay_revisions_match
    require(gameplay_revisions_match(), "Unverified Pen Nib/Plating gameplay revision")
    if "PEN_NIB" in player.relics:
        # Support validation only: these references never enter public features.
        combat = mgr.get_combat_state()
        require(combat is None or (combat.pending_choice is None and combat.active_card_play_token is None),
                "Unsettled Pen Nib card reward boundary")
        require(all(getattr(r, "_attack_to_double", None) is None for r in player.relic_objects
                    if r.relic_id.name == "PEN_NIB"), "Unsettled Pen Nib source binding")
    require(mgr.run_state.current_act_index == 0, "Only Act1 is currently admitted")
    require(env.unwrapped._character_id == "Ironclad" and mgr.run_state.ascension_level == 0, "Only Ironclad A0 is admitted")
    offered = [o for o in menu.options if o.native_action["action"] == "pick_card"]
    indices = [o.native_action.get("index") for o in offered]
    require(indices == list(range(len(offered))), "Ambiguous/noncontiguous native card indices")
    require(0 < len(offered) <= MAX_OFFERS, "Empty/over-capacity card reward")
    require(len(mgr._offered_cards) == len(offered), "Native offer count mismatch")
    candidates, tokens = [], [None] * (MAX_OFFERS+1)
    mask = np.zeros(MAX_OFFERS+1, dtype=bool)
    for index, option in enumerate(offered):
        card = card_public(mgr._offered_cards[index])
        action = option.native_action
        require((action["card_id"], action["upgraded"], action["enchantments"]) ==
                (card["id"], card["upgraded"], card["enchantments"]), "Displayed/native card identity mismatch")
        candidates.append(card)
        tokens[index] = option.token
        mask[index] = option.enabled
    skips = [o for o in menu.options if o.native_action["action"] == "skip"]
    require(len(skips) <= 1, "Ambiguous native Skip")
    if skips:
        tokens[SKIP] = skips[0].token
        mask[SKIP] = skips[0].enabled
    require(mask.any(), "No admitted legal pick/skip")
    relics = []
    for identity in menu.public["relics"]:
        counter = None
        if identity in VISIBLE_COUNTERS:
            objects = [r for r in player.relic_objects if r.relic_id.name == identity]
            require(len(objects) == 1, "Displayed relic instance mismatch")
            field, modulus = VISIBLE_COUNTERS[identity]
            counter = getattr(objects[0], field) % modulus
        relics.append(dict(id=identity, counter=counter))
    rs = mgr.run_state
    public = dict(hp=player.current_hp, max_hp=player.max_hp, gold=player.gold,
                  act_index=rs.current_act_index, total_floor=rs.total_floor, act_floor=rs.act_floor,
                  ascension=rs.ascension_level, deck_size=len(player.deck), relic_count=len(relics),
                  held_potions=sum(p is not None for p in player.potions),
                  deck=[card_public(c) for c in player.deck], relics=relics, candidates=candidates)
    return CardMenu(encode_public(public), public, mask, tuple(tokens), menu.options[0].token.context_sha256)
