"""Opt-in Selection-first V2: visible prompt state only, 1,179 raw entries.

V1 encoding/masks remain untouched. The V2 selection mask removes only rejected
over-capacity toggles; legal deselection is retained. No policy intervention.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from sts2_env.gym_env.run_env import _LAYOUT

SCHEMA_PATH = Path(__file__).with_name("schemas") / "selection_v2_1.json"
SCHEMA_BYTES = SCHEMA_PATH.read_bytes()
MANIFEST = json.loads(SCHEMA_BYTES)
SCHEMA_ID = MANIFEST["schema"]
SCHEMA_HASH = hashlib.sha256(SCHEMA_BYTES).hexdigest()
CARD_TOKENS = {name: i+2 for i, name in enumerate(MANIFEST["card_names"])}
HEADER = {name: i for i, name in enumerate(MANIFEST["header_fields"])}
CANDIDATE = {name: i for i, name in enumerate(MANIFEST["candidate_fields"])}
MAX_CANDIDATES = 114
RAW_ENTRIES = 1179


def selection_context(mgr):
    """Resolve only the currently displayed choice, never future choices."""
    combat = mgr.get_combat_state()
    if combat is not None:
        return combat.pending_choice, "combat"
    if mgr.run_state.pending_choice is not None:
        return mgr.run_state.pending_choice, "run"
    if mgr.phase == mgr.PHASE_EVENT and mgr._event_model is not None:
        return mgr._event_model.pending_choice, "event"
    return None, None


def selection_mask(choice):
    mask = np.zeros(157, dtype=np.int8)
    mask[0] = choice.can_confirm()
    for i in range(min(choice.num_options, MAX_CANDIDATES)):
        mask[i+1] = not choice.is_multi or choice.can_toggle(i)
    if not mask.any():
        raise RuntimeError("Selection has no representable legal completion action")
    return mask


def capacity_status(mgr, choice):
    flags = np.zeros(8, dtype=np.float32)
    actions = mgr.get_available_actions()
    # get_available_actions prioritizes prompts over the enclosing room.
    if choice is not None:
        flags[5] = choice.num_options > MAX_CANDIDATES
        return flags
    kinds = [a["action"] for a in actions]
    flags[0] = kinds.count("move") > _LAYOUT.map_size
    flags[1] = mgr.phase == mgr.PHASE_SHOP and sum(k != "leave_shop" for k in kinds) > 9
    flags[2] = kinds.count("rest_option") > _LAYOUT.rest_size
    flags[3] = kinds.count("event_choice") > _LAYOUT.event_size
    flags[4] = kinds.count("pick_card") > 6
    flags[6] = "pick_card_bundle" in kinds
    flags[7] = "sacrifice_card_reward" in kinds
    return flags


class SelectionObservationV2(gym.Wrapper):
    """Act 1 observation wrapper; masks and dispatch still use 157 V1 indices."""
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Dict({
            "legacy": env.observation_space,
            "selection_header": gym.spaces.Box(0, np.inf, (22,), np.float32),
            "selection_candidates": gym.spaces.Box(-np.inf, np.inf, (114,8), np.float32),
            "capacity_status": gym.spaces.Box(0, 1, (8,), np.float32),
        })

    def encode(self, legacy):
        mgr = self.unwrapped._mgr
        choice, source = selection_context(mgr)
        header = np.zeros(22, dtype=np.float32)
        candidates = np.zeros((114,8), dtype=np.float32)
        if choice is not None:
            header[HEADER["active"]] = 1
            header[HEADER[f"source_{source}"]] = 1
            purpose = choice.purpose if choice.purpose in MANIFEST["purpose_names"] else "unknown"
            header[HEADER[f"purpose_{purpose}"]] = 1
            for field, value in dict(is_multi=choice.is_multi, allow_skip=choice.allow_skip,
                                     minimum=choice.min_choices, maximum=choice.max_choices,
                                     selected_count=len(choice.selected_indices), can_confirm=choice.can_confirm(),
                                     candidate_count=choice.num_options,
                                     remaining_required=max(0,choice.min_choices-len(choice.selected_indices))).items():
                header[HEADER[field]] = value
            piles = MANIFEST["source_piles"]
            for i, option in enumerate(choice.options[:114]):
                card = option.card
                candidates[i] = [1, CARD_TOKENS.get(card.card_id.name,1), card.upgraded,
                                 i in choice.selected_indices, not choice.is_multi or choice.can_toggle(i),
                                 piles.index(option.source_pile) if option.source_pile in piles else 1,
                                 card.cost, card.star_cost]
        return dict(legacy=legacy, selection_header=header, selection_candidates=candidates,
                    capacity_status=capacity_status(mgr, choice))

    def action_masks(self):
        if self.env.get_wrapper_attr("_ended"):
            return self.env.action_masks()
        choice, _ = selection_context(self.unwrapped._mgr)
        return selection_mask(choice) if choice is not None else self.env.action_masks()

    def _result(self, legacy, info):
        obs = self.encode(legacy)
        return obs, {**info, "action_mask": self.action_masks(),
                     "observation_schema": SCHEMA_ID, "observation_schema_sha256": SCHEMA_HASH}

    def reset(self, **kwargs):
        return self._result(*self.env.reset(**kwargs))

    def step(self, action):
        legacy, reward, terminated, truncated, info = self.env.step(action)
        obs, info = self._result(legacy,info)
        return obs, reward, terminated, truncated, info
