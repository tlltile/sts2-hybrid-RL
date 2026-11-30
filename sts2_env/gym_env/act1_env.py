"""Project contribution: Act 1 task boundary without changing run mechanics."""

from __future__ import annotations

import gymnasium
import numpy as np

from sts2_env.core.enums import RoomType
from sts2_env.gym_env.run_env import STS2RunEnv


class Act1Env(gymnasium.Wrapper):
    """Stop on a verified first-act boss combat victory, before reward choices.

    RunManager currently has no public room accessor or combat-end event.
    Keep that private-API dependency here: capture the live combat before
    stepping, since get_combat_state() returns None after reward transitions.
    Success never changes RunState.player_won (which means full-run victory).
    A timeout on the killing step takes precedence and remains a failure.
    """

    def __init__(self, env: STS2RunEnv):
        super().__init__(env)
        self._ended = False
        self.boss_reached = False
        self.boss_defeated = False

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._ended = False
        self.boss_reached = self.boss_defeated = False
        return obs, {**info, "is_success": False, "boss_reached": False,
                     "boss_defeated": False}

    def step(self, action):
        if self._ended:
            raise gymnasium.error.ClosedEnvironmentError("Call reset() after episode end")
        mgr = self.env.unwrapped._mgr
        assert mgr is not None, "Must call reset() before step()"
        combat = mgr.get_combat_state()
        boss_combat = (
            mgr.run_state.current_act_index == 0
            and mgr._current_room_type == RoomType.BOSS
            and combat is not None
            and not combat.is_over
        )
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.boss_reached |= bool(boss_combat or (
            mgr.run_state.current_act_index == 0 and mgr._current_room_type == RoomType.BOSS
        ))
        self.boss_defeated |= bool(boss_combat and combat.is_over and combat.player_won)
        success = bool(
            boss_combat and combat.is_over and combat.player_won
            and not truncated and not mgr.is_over
            and mgr.run_state.player.current_hp > 0
        )
        if success:
            reward, terminated = 1.0, True
        # Never interpret an unrelated full-run victory as Act 1 success.
        elif terminated or truncated:
            reward = -1.0
        self._ended = terminated or truncated
        info = {**info, "is_success": success, "boss_reached": self.boss_reached,
                "boss_defeated": self.boss_defeated}
        if self._ended:
            combat_timeout = bool(combat and combat.turn_count > self.env.unwrapped.max_combat_turns)
            info["termination_reason"] = (
                "act1_boss_defeated" if success else "timeout" if truncated else
                "combat_timeout" if combat_timeout else
                "death" if mgr.run_state.player.current_hp <= 0 else "run_failure"
            )
            info["action_mask"] = self.action_masks()
        return obs, reward, terminated, truncated, info

    def action_masks(self):
        if self._ended:
            mask = np.zeros(self.action_space.n, dtype=np.int8)
            mask[0] = 1
            return mask
        return self.env.action_masks()
