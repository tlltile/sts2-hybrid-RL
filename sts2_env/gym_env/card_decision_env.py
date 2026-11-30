"""Card-only Act1 decision boundary over unchanged native/frozen controllers.

reset() can end before any eligible decision: terminal_on_reset=True, no legal
actions, and a durable run_end. A future learner must handle that explicitly;
this wrapper never silently replaces the run or fabricates an RL transition.
"""
from __future__ import annotations

import copy
import json
from typing import Any, Protocol

import gymnasium as gym
import numpy as np

from sts2_env.core.enums import RoomType
from sts2_env.core.rng import INT_MAX_EXCLUSIVE
from sts2_env.gym_env.card_policy_records import CardPolicyJournal, PolicyMetadata
from sts2_env.gym_env.card_selection_observation import (
    SCHEMA, SCHEMA_HASH, MAX_OFFERS, SKIP, CardSelectionUnsupported, empty_observation,
    observation_hash, observation_space, ordinary_reward, read_card_menu, serialize_observation,
)
from sts2_env.gym_env.state_aware_shop_event import UnsupportedStrategicState
from sts2_env.core.gameplay_revisions import GAMEPLAY_REVISION, CARD_SUPPORT_CONTRACT, gameplay_revisions_match

TASK_VERSION = "ironclad-a0-act1-card-decisions-3"
# These are deny reservations, not new allocations. Development defaults to the
# already-open seed42 only. A future experiment still needs a separate novelty seal.
DENIED = ((400000, 400099), (770000, 770039), (800000, 800119), (810000, 810039),
          (820000, 820079), (830000, 830079), (840000, 840003),
          (1100000, 1100063), (1200000, 1200003), (1300000, 1300007),
          (1400000, 1400003), (1500100, 1500103), (1500200, 1500203), (1500300, 1500303))


class FrozenController(Protocol):
    def choose(self, env: Any, observation: Any) -> Any: ...
    def step(self, env: Any, decision: Any) -> tuple: ...


class CardDecisionFailure(RuntimeError):
    """Support/native error with a retained endpoint, not an ordinary game return."""

    def __init__(self, outcome: str, info: dict):
        self.outcome, self.info = outcome, info
        super().__init__(f"{outcome}: {info['error']}")


def check_seed(seed: int, allowed: tuple[int, ...]) -> int:
    if type(seed) is not int or seed < 0 or seed not in allowed:
        raise ValueError("Explicit seed from the caller-approved schedule required (readiness default:42)")
    if any(a <= seed <= b for a, b in DENIED):
        raise ValueError("Protected/opened/Phase6R reservation must not execute")
    native = int(np.random.default_rng(seed).integers(0, INT_MAX_EXCLUSIVE))
    if any(a <= native <= b for a, b in DENIED):
        raise ValueError("Protected/opened/Phase6R reservation must not execute")
    return native


class CardDecisionEnv(gym.Env):
    """No policy optimizer. One admitted pick/skip, then frozen native advancement.

    Learned behavior supplies exact metadata via step_with_policy. Ordinary step
    refuses missing metadata rather than inventing probabilities/critic values.
    All timeouts are absorbing task losses (terminated=True), with native
    truncation and endpoint reason retained in info; never bootstrap past failure.
    """

    metadata = {"render_modes": []}

    def __init__(self, native_env: Any, controller: FrozenController, *, journal: CardPolicyJournal | None = None,
                 allowed_seeds: tuple[int, ...] = (42,), run_id_prefix: str = "card-readiness",
                 max_native_decisions: int = 2000, task_version: str = TASK_VERSION):
        if task_version != TASK_VERSION:
            raise ValueError("Only the explicit Act1 task is implemented; Act2/3 require a new task contract")
        if not gameplay_revisions_match():
            raise ValueError("Unverified Pen Nib/Plating gameplay registration")
        if max_native_decisions <= 0 or not run_id_prefix:
            raise ValueError("Positive native bound and nonempty run-ID prefix required")
        self.native_env, self.controller = native_env, controller
        self.journal = journal if journal is not None else CardPolicyJournal()
        self.allowed_seeds = tuple(allowed_seeds)
        self.run_id_prefix, self.max_native_decisions = run_id_prefix, max_native_decisions
        self.observation_space, self.action_space = observation_space(), gym.spaces.Discrete(MAX_OFFERS+1)
        self._episode = 0
        self._ended, self._closed = True, False
        self._menu = None
        self._legacy_obs = None
        self._native_steps = self._card_steps = 0
        self.run_id = None
        self.last_info: dict = {}

    def action_masks(self) -> np.ndarray:
        return self._menu.mask.copy() if self._menu is not None and not self._ended else np.zeros(MAX_OFFERS+1, bool)

    def _info(self, outcome: str | None = None, **extra) -> dict:
        mgr = self.native_env.unwrapped._mgr
        player = mgr.run_state.player if mgr is not None else None
        return dict(task_version=TASK_VERSION, observation_schema=SCHEMA, observation_schema_sha256=SCHEMA_HASH,
                    gameplay_revision=GAMEPLAY_REVISION, support_contract=CARD_SUPPORT_CONTRACT,
                    run_id=self.run_id, native_decisions=self._native_steps, card_decisions=self._card_steps,
                    floor=mgr.run_state.total_floor if mgr else None, hp=player.current_hp if player else None,
                    outcome=outcome, is_success=outcome == "boss_clear", action_mask=self.action_masks(), **extra)

    def _finish(self, outcome: str, *, reward: float | None, **extra) -> None:
        self._ended, self._menu = True, None
        self.last_info = self._info(outcome, **extra)
        self.journal.append("run_end", run_id=self.run_id, outcome=outcome, terminal_reward=reward,
                            native_decisions=self._native_steps, card_decisions=self._card_steps,
                            floor=self.last_info["floor"], hp=self.last_info["hp"], **extra)

    def _failure(self, error: Exception) -> None:
        outcome = "unsupported" if isinstance(error, (CardSelectionUnsupported, UnsupportedStrategicState)) else "native_error"
        self._finish(outcome, reward=None, error=f"{type(error).__name__}: {error}")
        raise CardDecisionFailure(outcome, self.last_info) from error

    def _accept(self, result: tuple, previous_combat: Any = None, boss_before: bool = False) -> None:
        self._legacy_obs, reward, done, truncated, info = result
        self._native_steps += 1
        self.journal.append("native_accepted", run_id=self.run_id, native_step=self._native_steps)
        if not (done or truncated):
            if reward != 0:
                raise CardSelectionUnsupported("Unexpected nonterminal reward; no shaping is admitted")
            return
        mgr = self.native_env.unwrapped._mgr
        hp = previous_combat.player.current_hp if previous_combat is not None else mgr.run_state.player.current_hp
        clear = bool(boss_before and previous_combat is not None and previous_combat.is_over
                     and previous_combat.player_won and hp > 0 and mgr.run_state.player.current_hp > 0
                     and not truncated and info.get("is_success") and info.get("boss_defeated")
                     and info.get("termination_reason") == "act1_boss_defeated")
        timeout = truncated or info.get("termination_reason") in ("timeout", "combat_timeout")
        if info.get("is_success") and not clear:
            raise CardSelectionUnsupported("Unverified Boss-clear signal")
        outcome = "boss_clear" if clear else "timeout" if timeout else "death" if hp <= 0 else "run_failure"
        self._finish(outcome, reward=1.0 if clear else -1.0, base_truncated=bool(truncated),
                     termination_reason=info.get("termination_reason"), combat_hp=hp,
                     boss_reached=bool(info.get("boss_reached")), boss_defeated=clear)

    def _combat_before(self) -> tuple[Any, bool]:
        mgr = self.native_env.unwrapped._mgr
        combat = mgr.get_combat_state()
        return combat, bool(combat is not None and mgr._current_room_type == RoomType.BOSS
                            and mgr.run_state.current_act_index == 0 and not combat.is_over)

    def _budget(self) -> bool:
        if self._native_steps >= self.max_native_decisions:
            self._finish("timeout", reward=-1.0, base_truncated=False, termination_reason="card_wrapper_native_limit")
            return True
        return False

    def _advance(self) -> None:
        while not self._ended:
            if self._budget():
                break
            if ordinary_reward(self.native_env):
                self._menu = read_card_menu(self.native_env)
                break
            decision = self.controller.choose(self.native_env, self._legacy_obs)
            combat, boss_before = self._combat_before()
            self.journal.append("frozen_attempt", run_id=self.run_id, native_step=self._native_steps+1,
                                source=getattr(decision, "source", "frozen"))
            result = self.controller.step(self.native_env, decision)
            self.journal.append("frozen_step", run_id=self.run_id, native_step=self._native_steps+1,
                                source=getattr(decision, "source", "frozen"))
            self._accept(result, combat, boss_before)

    def reset(self, *, seed=None, options=None):
        if self._closed:
            raise gym.error.ClosedEnvironmentError("Environment closed")
        if not self._ended:
            raise RuntimeError("Active run cannot be silently reset; finish or close it")
        if options:
            raise ValueError("No state-injection/reset options are admitted")
        native_seed = check_seed(seed, self.allowed_seeds)
        super().reset(seed=seed)
        self._episode += 1
        self.run_id = f"{self.run_id_prefix}:{seed}:{self._episode}"
        self._ended, self._menu = False, None
        self._native_steps = self._card_steps = 0
        self.journal.append("run_start", run_id=self.run_id, external_seed=seed, native_seed=native_seed,
                            task_version=TASK_VERSION, observation_schema_sha256=SCHEMA_HASH,
                            gameplay_revision=GAMEPLAY_REVISION, support_contract=CARD_SUPPORT_CONTRACT)
        try:
            self._legacy_obs, _ = self.native_env.reset(seed=seed)
            if self.native_env.unwrapped._mgr.run_state.seed != native_seed:
                raise CardSelectionUnsupported("External/native reset-seed provenance mismatch")
            self._advance()
        except Exception as error:
            self._failure(error)
        if self._ended:
            return empty_observation(), dict(self.last_info, terminal_on_reset=True, needs_reset=True)
        self.last_info = self._info(terminal_on_reset=False, needs_reset=False, public=copy.deepcopy(self._menu.public))
        return {k:v.copy() for k,v in self._menu.observation.items()}, self.last_info

    def step(self, action):
        raise ValueError("Use step_with_policy with actual policy version/log-probability/value; no metadata is fabricated")

    def step_with_policy(self, action: int, metadata: PolicyMetadata):
        if self._ended or self._closed or self._menu is None:
            raise gym.error.ClosedEnvironmentError("No active card decision; reset required")
        metadata.validate()
        if not isinstance(action, (int, np.integer)) or isinstance(action, (bool, np.bool_)):
            raise ValueError("An integer semantic card slot/Skip is required")
        action = int(action)
        if not self.action_space.contains(action) or not self._menu.mask[action]:
            raise ValueError("Illegal card selection; state unchanged")
        try:
            # Bind metadata to the exact observed pre-action state; do not silently
            # accept a mutated offer/deck/floor between prediction and dispatch.
            current = read_card_menu(self.native_env)
            if current.context_hash != self._menu.context_hash or observation_hash(current.observation) != observation_hash(self._menu.observation) or not np.array_equal(current.mask, self._menu.mask):
                raise CardSelectionUnsupported("Stale card-policy observation/menu")
            self._card_steps += 1
            decision_id = f"{self.run_id}:card:{self._card_steps}"
            command = self._menu.tokens[action].command_json
            self.journal.append("decision", run_id=self.run_id, decision_id=decision_id,
                observation=serialize_observation(self._menu.observation), observation_schema_sha256=SCHEMA_HASH,
                observation_sha256=observation_hash(self._menu.observation), action_mask=self._menu.mask.tolist(),
                selected_action=action, semantic_command=json.loads(command),
                policy_version=metadata.version, log_probability=metadata.log_probability,
                value_estimate=metadata.value_estimate, behavior_kind=metadata.behavior_kind,
                floor=self._menu.public["total_floor"], act_index=self._menu.public["act_index"],
                card_identity=None if action == SKIP else self._menu.public["candidates"][action],
                public=self._menu.public, terminal_outcome=None)
            combat, boss_before = self._combat_before()
            result = self.native_env.step_option(self._menu.tokens[action])
            self._menu = None
            self._accept(result, combat, boss_before)
            self._advance()
            reward = (1.0 if self.last_info["outcome"] == "boss_clear" else -1.0) if self._ended else 0.0
            obs = empty_observation() if self._ended else {k:v.copy() for k,v in self._menu.observation.items()}
            if not self._ended:
                self.last_info = self._info(public=copy.deepcopy(self._menu.public))
            self.journal.append("transition", run_id=self.run_id, decision_id=decision_id,
                                next_observation=serialize_observation(obs), reward=reward,
                                terminated=self._ended, truncated=False, terminal_outcome=self.last_info.get("outcome"),
                                native_decisions=self._native_steps)
            return obs, reward, self._ended, False, self.last_info
        except CardDecisionFailure:
            raise
        except Exception as error:
            self._failure(error)

    def close(self) -> None:
        if self._closed:
            return
        if not self._ended:
            self._finish("abandoned", reward=None, termination_reason="closed_before_terminal")
        self.native_env.close()
        self.journal.close()
        self._closed = True
