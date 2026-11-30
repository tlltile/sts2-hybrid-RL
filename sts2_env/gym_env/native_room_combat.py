"""Opt-in native room initial conditions v1; combat task/217/115 stay v1.

Synthetic starter builds, not played run prefixes. No gameplay overrides.
The old hallway trainer, HP study and diagnostic fixtures are unchanged.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from sts2_env.core.enums import RoomType
from sts2_env.core.rng import INT_MAX_EXCLUSIVE
from sts2_env.encounters.act1 import ELITE_ENCOUNTERS, BOSS_ENCOUNTERS
from sts2_env.gym_env.episode_trace import MethodEvents
from sts2_env.gym_env.run_native_combat import CombatScenario, HALLWAY_SCENARIOS, RunNativeCombatEnv
from sts2_env.run.run_state import ActRoomSet

ROOM_VERSION = "native-room-starter-v1"
ROOM_SCENARIOS = HALLWAY_SCENARIOS + tuple(
    CombatScenario(fn.__name__, group, fn)
    for group, pool in (("elite", ELITE_ENCOUNTERS), ("boss", BOSS_ENCOUNTERS))
    for fn in pool
)
VALIDATION_SEEDS = tuple(range(710000, 710010))
RESERVED_SEEDS = frozenset(range(400000, 400100))


def scenarios_for(pool):
    if pool not in ("hallway", "elite", "boss", "mixed"):
        raise ValueError("Unknown room pool")
    return tuple(s for s in ROOM_SCENARIOS if pool == "mixed" or
                 (s.group in ("weak", "normal") if pool == "hallway" else s.group == pool))


class NativeRoomCombatEnv(RunNativeCombatEnv):
    """Same native combat task with deterministic room and HP sampling.

    Sample room TYPE uniformly, then encounter uniformly within type. Thus a
    mixed pool does not overweight hallways just because it has more setups.
    HP is sampled independently, uniformly from the explicit initial HP list.
    prepare_run hooks are synthetic build fixtures, never validated run snapshots.
    """
    def __init__(self, pool="elite", hp_levels=(80,), *, scenarios=None, forbidden_seeds=(), **kwargs):
        self.hp_levels = tuple(hp_levels)
        if not self.hp_levels or len(set(self.hp_levels)) != len(self.hp_levels) or any(
                not isinstance(h, int) or isinstance(h, bool) or not 1 <= h <= 80 for h in self.hp_levels):
            raise ValueError("Unique integer starting HP values in 1..80 required")
        self.forbidden_seeds = RESERVED_SEEDS | frozenset(forbidden_seeds)
        selected = scenarios_for(pool) if scenarios is None else tuple(scenarios)
        if any(s.group not in ("weak", "normal", "elite", "boss") for s in selected):
            raise ValueError("Unsupported native room group")
        super().__init__(scenarios=selected, curriculum_version=ROOM_VERSION, **kwargs)

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        self._ended = True
        self.episode_seed = int(seed) if seed is not None else int(self.np_random.integers(0, INT_MAX_EXCLUSIVE))
        # Predict only the run seed used by STS2RunEnv.reset, to reject reserved
        # seeds before constructing/simulating that run. Never actor features.
        run_seed = int(np.random.default_rng(self.episode_seed).integers(0, INT_MAX_EXCLUSIVE))
        if self.forbidden_seeds.intersection((self.episode_seed, run_seed)):
            raise ValueError("Reset collided with a reserved seed")
        options = options or {}
        if set(options) - {"scenario_id", "starting_hp"}:
            raise ValueError("Unsupported reset option")
        rng = np.random.default_rng(np.random.SeedSequence([self.episode_seed, 6891]))
        groups = sorted({"hallway" if s.group in ("weak", "normal") else s.group for s in self.scenarios})
        group = groups[int(rng.integers(len(groups)))]
        candidates = [s for s in self.scenarios if ("hallway" if s.group in ("weak", "normal") else s.group) == group]
        self.scenario = candidates[int(rng.integers(len(candidates)))]
        if "scenario_id" in options:
            matches = [s for s in self.scenarios if s.scenario_id == options["scenario_id"]]
            if not matches:
                raise ValueError("Unknown scenario_id")
            self.scenario = matches[0]
        hp_rng = np.random.default_rng(np.random.SeedSequence([self.episode_seed, 6892]))
        self.starting_hp = options.get("starting_hp", self.hp_levels[int(hp_rng.integers(len(self.hp_levels)))])
        if (not isinstance(self.starting_hp, int) or isinstance(self.starting_hp, bool)
                or self.starting_hp not in self.hp_levels):
            raise ValueError("Explicit HP must be in configured initial-condition distribution")
        self.run_env.reset(seed=self.episode_seed)
        mgr = self.run_env._mgr
        rs = mgr.run_state
        if self.scenario.prepare_run is not None:
            self.scenario.prepare_run(mgr)
        if rs.player.max_hp != 80:
            raise ValueError("Starter-room v1 requires max HP 80; acquired builds need a separate schema")
        rs.player.current_hp = self.starting_hp
        group = self.scenario.group
        if group in ("weak", "normal"):
            rs.act_rooms[0] = ActRoomSet([self.scenario.setup], [], None)
            moves = [a for a in mgr.get_available_actions() if a.get("action") == "move" and a.get("point_type") == "MONSTER"]
            if not moves:
                raise RuntimeError("No native hallway entry")
            mgr.take_action(moves[0])
        else:
            room = RoomType.ELITE if group == "elite" else RoomType.BOSS
            rs.act_floor = rs.total_floor = 8 if group == "elite" else 16
            rs.act_rooms[0] = ActRoomSet([], [self.scenario.setup], self.scenario.setup)
            rs.append_to_map_point_history(rs._map_point_type_for_room(room), room)
            # Native room entry fires room relic hooks, pulls the correct queue,
            # marks visits, constructs room context and starts native combat.
            mgr._enter_room(room)
        self.combat = mgr.get_combat_state()
        if self.combat is None or self.combat.is_over:
            raise RuntimeError("Initial condition must enter a live native combat")
        self.steps = 0
        self.hp_lost = self.combat_healing = self.run_healing = 0
        self._ended = False
        self._check_capacity()
        return self._observation(), self._info(False, "ongoing", False)

    def _check_capacity(self):
        # Fail rather than silently hiding an unrepresentable decision. Never
        # remove a legal action or automatically resolve a choice.
        c = self.combat
        if any(e.is_alive for e in c.enemies[5:]) or len(c.hand) > 10 or len(c.potions) > 9:
            raise RuntimeError("State exceeds combat-v1 capacity")
        if c.pending_choice is not None and len(c.pending_choice.options) > 114:
            raise RuntimeError("Selection exceeds combat-v1 capacity")
        if not self.action_masks().any():
            raise RuntimeError("Native state has no representable legal action")

    def _info(self, success, reason, base_truncated):
        return dict(super()._info(success, reason, base_truncated),
                    room_initialization_version=ROOM_VERSION, synthetic_initial_condition=True,
                    starting_hp=self.starting_hp, hp_lost=self.hp_lost,
                    combat_healing=self.combat_healing, run_healing=self.run_healing,
                    room_type=self.run_env._mgr._current_room_type.name)

    def step(self, action):
        with MethodEvents() as observer:
            obs, reward, terminated, truncated, info = super().step(action)
        for event in observer.events:
            if event["type"] == "lose_hp" and event["scope"] == "Creature":
                self.hp_lost += max(0, event["hp_before"] - event["hp_after"])
            if event["type"] == "heal":
                amount = max(0, event["hp_after"] - event["hp_before"])
                if event["scope"] == "Creature":
                    self.combat_healing += amount
                elif event["scope"] == "PlayerState":
                    self.run_healing += amount
        if not terminated:
            self._check_capacity()
        return obs, reward, terminated, truncated, self._info(info["is_success"], info["termination_reason"], info["base_truncated"])
