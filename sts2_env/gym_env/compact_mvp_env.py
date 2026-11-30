"""Opt-in controlled native combat task; no training, repair or legacy encoder."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterable
from typing import Any

import gymnasium as gym
import numpy as np

from sts2_env.core.enums import CardId, RoomType
from sts2_env.core.rng import deterministic_hash_code
from sts2_env.encounters.act1 import WEAK_ENCOUNTERS
from sts2_env.gym_env.action_space import action_to_card_and_target, get_action_mask
from sts2_env.gym_env.compact_mvp_observation import (
    OBS_SIZE, SCHEMA_HASH, SCHEMA_ID, CompactUnsupported,
    encode_compact, require,
)
from sts2_env.run.run_manager import RunManager
from sts2_env.run.run_state import ActRoomSet

TASK_VERSION = "ironclad-a0-controlled-compact-v1"
BUILD_VERSION = "compact-native-recipes-v1"
ENCOUNTERS = {setup.__name__: setup for setup in WEAK_ENCOUNTERS}


@dataclass(frozen=True)
class BuildRecipe:
    name: str
    additions: tuple[str, ...] = ()
    upgrades: tuple[tuple[str, int], ...] = ()


TRAIN_BUILDS = (
    BuildRecipe("starter"),
    BuildRecipe("draw", ("POMMEL_STRIKE", "SHRUG_IT_OFF"), (("POMMEL_STRIKE", 0),)),
    BuildRecipe("attack", ("TWIN_STRIKE", "TWIN_STRIKE"), (("STRIKE_IRONCLAD", 0), ("TWIN_STRIKE", 0))),
    BuildRecipe("block", ("SHRUG_IT_OFF", "SHRUG_IT_OFF", "BODY_SLAM"), (("DEFEND_IRONCLAD", 0), ("BODY_SLAM", 0))),
)
HELDOUT_BUILDS = (
    BuildRecipe("attack_draw", ("POMMEL_STRIKE", "TWIN_STRIKE"), (("DEFEND_IRONCLAD", 0), ("STRIKE_IRONCLAD", 0))),
    BuildRecipe("block_draw", ("BODY_SLAM", "POMMEL_STRIKE", "SHRUG_IT_OFF"), (("SHRUG_IT_OFF", 0), ("BODY_SLAM", 0))),
)


def prepare_build(manager: RunManager, recipe: BuildRecipe) -> None:
    """Use native persistent acquisition/upgrades before ordinary room entry."""
    require(manager.phase == manager.PHASE_MAP_CHOICE and manager.get_combat_state() is None,
            "initialization", "build preparation must precede combat")
    player = manager.run_state.player
    counts = {name: sum(card.card_id.name == name for card in player.deck)
              for name in ("STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "BASH")}
    require(len(player.deck) == 10 and counts == {"STRIKE_IRONCLAD": 5, "DEFEND_IRONCLAD": 4, "BASH": 1}
            and not any(card.upgraded for card in player.deck), "initialization", "expected untouched native starter deck")
    require(recipe in TRAIN_BUILDS + HELDOUT_BUILDS, "recipe", "recipe is not predeclared")
    for name in recipe.additions:
        require(player.add_card_to_deck(name), "initialization", "native card acquisition failed")
    for name, index in recipe.upgrades:
        candidates = [card for card in player.deck if card.card_id == CardId[name]]
        card = candidates[index]
        require(player.upgrade_card_instance(card) is card and card.upgraded,
                "initialization", "native permanent upgrade failed")


def checked_seed(seed: int) -> int:
    """Reject protected/opened ranges before any native construction.

    This is a reservation guard, not a comprehensive novelty/derived-stream audit.
    No implicit seed generation or allocation occurs in this environment.
    """
    require(type(seed) is int and 0 <= seed < 2**31, "seed", "explicit nonnegative int32 seed required")
    for candidate in (seed, deterministic_hash_code(str(seed)) & 0xFFFFFFFF, (seed + 9999) & 0xFFFFFFFF):
        require(not (400000 <= candidate <= 400099 or 770000 <= candidate <= 770039),
                "seed", "protected or opened nondevelopment seed range")
    return seed


class CompactBuildCombatEnv(gym.Env):
    """One native hallway combat with a deliberately partial public observation.

    Explicit reset seeds (or a caller-supplied sealed seed iterator) are required.
    Random build/encounter selection is independent of arm; held-out recipes are
    opt-in and never mixed into the default training recipe pool.
    """

    metadata = {"render_modes": []}

    def __init__(self, *, enabled: bool = False, arm: str = "M1", build_pool: str = "train",
                 encounter_ids: tuple[str, ...] | None = None, max_decisions: int = 2000,
                 max_combat_turns: int = 200, seed_schedule: Iterable[int] | None = None) -> None:
        require(enabled is True, "task", "explicit compact MVP opt-in required")
        require(arm in ("M0", "M1") and build_pool in ("train", "heldout"), "task", "invalid arm/build pool")
        require(type(max_decisions) is int and max_decisions > 0 and type(max_combat_turns) is int and max_combat_turns > 0,
                "limits", "positive decision and turn limits required")
        self.arm, self.build_pool = arm, build_pool
        self.recipes = TRAIN_BUILDS if build_pool == "train" else HELDOUT_BUILDS
        self.encounter_ids = tuple(ENCOUNTERS) if encounter_ids is None else tuple(encounter_ids)
        require(bool(self.encounter_ids) and len(set(self.encounter_ids)) == len(self.encounter_ids)
                and all(name in ENCOUNTERS for name in self.encounter_ids), "encounter", "unknown/duplicate encounter")
        self.max_decisions, self.max_combat_turns = max_decisions, max_combat_turns
        self.seed_schedule = None if seed_schedule is None else iter(seed_schedule)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_SIZE,), np.float32)
        self.action_space = gym.spaces.Discrete(115)
        self.manager = self.combat = None
        self._ended, self._failed, self.steps = True, False, 0
        self.attempts = 0
        self.failures: list[dict[str, str | int]] = []

    def _record_failure(self, error: Exception) -> None:
        if self._failed:
            return  # nested reset/step/mask paths retain one original failure
        self._failed = True
        self.failures.append({"attempt": self.attempts, "step": self.steps,
                              "field": error.field if isinstance(error, CompactUnsupported) else "native",
                              "reason": error.reason if isinstance(error, CompactUnsupported) else "native exception; stop experiment"})

    def reset(self, *, seed: int | None = None, options: dict[str, str] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        self.attempts += 1
        self._ended, self._failed, self.steps = True, False, 0
        try:
            if seed is None:
                require(self.seed_schedule is not None, "seed", "reset needs explicit seed or caller-sealed schedule")
                try:
                    seed = next(self.seed_schedule)
                except StopIteration:
                    raise CompactUnsupported("seed", "caller-sealed seed schedule exhausted") from None
            self.episode_seed = checked_seed(seed)
            super().reset(seed=seed)
            options = {} if options is None else dict(options)
            require(not set(options) - {"build_id", "encounter_id"}, "reset", "unknown reset option")
            selector = np.random.default_rng(np.random.SeedSequence([seed, 6885]))
            # Always consume both selectors, even with explicit case overrides.
            bi, ei = int(selector.integers(len(self.recipes))), int(selector.integers(len(self.encounter_ids)))
            build_id = options.get("build_id", self.recipes[bi].name)
            encounter = options.get("encounter_id", self.encounter_ids[ei])
            matches = [recipe for recipe in self.recipes if recipe.name == build_id]
            require(len(matches) == 1 and encounter in self.encounter_ids, "case", "case outside configured population")
            self.recipe, self.encounter_id = matches[0], encounter
            self.manager = RunManager(seed=seed, character_id="Ironclad", ascension_level=0)
            prepare_build(self.manager, self.recipe)
            self.manager.run_state.act_rooms[0] = ActRoomSet([ENCOUNTERS[encounter]], [], None)
            moves = [a for a in self.manager.get_available_actions() if a.get("action") == "move" and a.get("point_type") == "MONSTER"]
            require(bool(moves), "initialization", "no native hallway map entry")
            self.manager.take_action(moves[0])
            self.combat = self.manager.get_combat_state()
            require(self.combat is not None and not self.combat.is_over, "initialization", "native active combat required")
            obs = encode_compact(self.combat, arm=self.arm)
            self._ended = False
            return obs, self._info("ongoing", False)
        except Exception as error:
            self._record_failure(error)
            raise

    def _info(self, reason: str, success: bool) -> dict[str, Any]:
        return dict(task_version=TASK_VERSION, build_version=BUILD_VERSION, observation_schema=SCHEMA_ID,
                    observation_schema_sha256=SCHEMA_HASH, episode_seed=self.episode_seed,
                    build_id=self.recipe.name, encounter_id=self.encounter_id, arm=self.arm,
                    is_success=success, termination_reason=reason, step=self.steps,
                    combat_hp=self.combat.player.current_hp, run_hp=self.manager.run_state.player.current_hp,
                    action_mask=self.action_masks(), unsupported_attempts=len(self.failures))

    def action_masks(self) -> np.ndarray:
        if self._failed:
            raise RuntimeError("Unsupported/native failure: stop and review before reset")
        if self._ended:
            mask = np.zeros(115, np.int8)
            mask[0] = 1
            return mask
        try:
            encode_compact(self.combat, arm="M1")  # identical admission even for M0
            mask = get_action_mask(self.combat).copy()
            require(mask.shape == (115,) and mask.any(), "mask", "invalid native mask")
            return mask
        except Exception as error:
            self._record_failure(error)
            raise

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._failed:
            raise RuntimeError("Unsupported/native failure: stop and review")
        if self._ended:
            raise gym.error.ClosedEnvironmentError("Reset required after task end")
        try:
            require(self.action_space.contains(action) and bool(self.action_masks()[int(action)]), "action", "illegal native action")
            hand, target = action_to_card_and_target(int(action))
            native = {"action": "end_turn"} if hand is None else {"action": "play_card", "hand_index": hand, "target_index": target}
            result = self.manager.take_action(native)
            require(result.get("success", True), "action", "native rejected a masked-legal action")
            self.steps += 1
            won = bool(self.combat.is_over and self.combat.player_won and self.combat.player.current_hp > 0
                       and not self.manager.is_over and self.manager.phase != self.manager.PHASE_COMBAT)
            if not self.combat.is_over and self.combat.turn_count > self.max_combat_turns:
                self.manager.run_state.lose_run()
                reason = "combat_turn_limit"
            elif not self.manager.is_over and self.steps >= self.max_decisions:
                self.manager.run_state.lose_run()
                reason = "decision_limit"
                won = False
            elif won:
                reason = "combat_victory"
            elif self.manager.is_over:
                reason = "death" if self.combat.is_over and not self.combat.player_won else "run_failure"
            else:
                reason = "ongoing"
            self._ended = reason != "ongoing"
            obs = encode_compact(self.combat, arm=self.arm)
            return obs, (1.0 if won else -1.0 if self._ended else 0.0), self._ended, False, self._info(reason, won)
        except Exception as error:
            self._record_failure(error)
            raise

    def close(self) -> None:
        self._ended = True
