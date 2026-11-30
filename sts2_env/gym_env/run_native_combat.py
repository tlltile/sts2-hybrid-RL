"""Run-native single-combat task v1. No strategic decisions or shaping.

The decision horizon is an absorbing failure in this *training task*, so limits
return terminated=True, truncated=False and -1. This prevents SB3's TimeLimit
bootstrap on a state that the underlying run has already judged a loss. The
original run environment's truncated signal is retained in info['base_truncated'].
Full-run/Act1Env and legacy STS2CombatEnv contracts are unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import gymnasium as gym
import numpy as np

from sts2_env.core.constants import ACTION_SPACE_SIZE
from sts2_env.core.rng import INT_MAX_EXCLUSIVE
from sts2_env.encounters.act1 import WEAK_ENCOUNTERS, NORMAL_ENCOUNTERS
from sts2_env.gym_env.observation import OBS_SIZE, encode_observation
from sts2_env.gym_env.run_env import STS2RunEnv
from sts2_env.run.run_manager import RunManager
from sts2_env.run.run_state import ActRoomSet

TASK_VERSION = "run-native-combat-v1"
CURRICULUM_VERSION = "ironclad-a0-starter-hallway-v1"


@dataclass(frozen=True)
class CombatScenario:
    """Initial-condition hook for later curricula, never an effect override."""
    scenario_id: str
    group: str
    setup: Callable
    prepare_run: Callable[[RunManager], None] | None = None


HALLWAY_SCENARIOS = tuple(
    CombatScenario(setup.__name__, group, setup)
    for group,pool in (("weak", WEAK_ENCOUNTERS),("normal", NORMAL_ENCOUNTERS))
    for setup in pool
)


class RunNativeCombatEnv(gym.Env):
    """Ironclad A0, one real RunManager hallway combat, 217/115 interface.

    Scenario selection is a training initial-condition distribution, not a run
    route. The actor receives no scenario IDs, seeds, future draws, or outcomes.
    Every submitted action is the identical 0..114 run-environment combat index.
    """
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, scenarios=HALLWAY_SCENARIOS, max_decisions=2000,
                 max_combat_turns=200, render_mode=None, *, curriculum_version=CURRICULUM_VERSION):
        super().__init__()
        if max_decisions < 1 or max_combat_turns < 1:
            raise ValueError("Decision and turn limits must be positive")
        self.scenarios = tuple(scenarios)
        if not self.scenarios or len({s.scenario_id for s in self.scenarios}) != len(self.scenarios):
            raise ValueError("Scenarios must have unique IDs and cannot be empty")
        self.max_decisions,self.max_combat_turns=max_decisions,max_combat_turns
        self.curriculum_version=curriculum_version
        self.render_mode=render_mode
        self.run_env=STS2RunEnv(character_id="Ironclad",ascension_level=0,
                               max_steps=max_decisions,max_combat_turns=max_combat_turns,
                               render_mode=render_mode)
        self.observation_space=gym.spaces.Box(-1.0,10.0,(OBS_SIZE,),np.float32)
        self.action_space=gym.spaces.Discrete(ACTION_SPACE_SIZE)
        self.combat=None
        self._ended=True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.episode_seed=int(seed) if seed is not None else int(self.np_random.integers(0,INT_MAX_EXCLUSIVE))
        self.run_env.reset(seed=self.episode_seed)
        mgr=self.run_env._mgr
        options=options or {}
        if "scenario_id" in options:
            matches=[s for s in self.scenarios if s.scenario_id==options["scenario_id"]]
            if not matches:raise ValueError("Unknown scenario_id")
            self.scenario=matches[0]
        else:
            selector=np.random.default_rng(np.random.SeedSequence([self.episode_seed,6885]))
            self.scenario=self.scenarios[int(selector.integers(len(self.scenarios)))]
        if self.scenario.prepare_run is not None:
            self.scenario.prepare_run(mgr)
        # Preserve native room entry, relic hooks, setup RNG, start-combat flow,
        # and post-combat bookkeeping. Only the training encounter queue differs.
        mgr.run_state.act_rooms[0]=ActRoomSet([self.scenario.setup],[],None)
        moves=[a for a in mgr.get_available_actions()
               if a.get("action")=="move" and a.get("point_type")=="MONSTER"]
        if not moves:
            raise RuntimeError("Scenario requires a reachable hallway map entry")
        mgr.take_action(moves[0])
        self.combat=mgr.get_combat_state()
        if self.combat is None or self.combat.is_over:
            raise RuntimeError("Scenario must start a live combat")
        self.steps=0;self._ended=False
        return self._observation(),self._info(False,"ongoing",False)

    def _observation(self):
        # Same encoding/scales/clipping as the run's combat prefix. Keep final
        # combat observation even after the manager has entered the reward phase.
        return np.clip(encode_observation(self.combat),-1.0,10.0).astype(np.float32)

    def _info(self, success, reason, base_truncated):
        mgr=self.run_env._mgr
        return dict(task_version=TASK_VERSION,curriculum_version=self.curriculum_version,
                    episode_seed=self.episode_seed,run_seed=mgr.run_state.seed,
                    scenario_id=self.scenario.scenario_id,encounter_group=self.scenario.group,
                    step=self.steps,turns=self.combat.turn_count,
                    combat_hp=self.combat.player.current_hp,
                    combat_over=bool(self.combat.is_over),combat_won=bool(self.combat.player_won),
                    run_hp=mgr.run_state.player.current_hp,
                    run_max_hp=mgr.run_state.player.max_hp,
                    is_success=bool(success),outcome="success" if success else "ongoing" if reason=="ongoing" else "failure",
                    termination_reason=reason,base_truncated=bool(base_truncated),
                    timeout=reason in ("decision_limit","combat_turn_limit"),
                    action_mask=self.action_masks())

    def step(self, action):
        if self._ended:
            raise gym.error.ClosedEnvironmentError("Call reset() before stepping")
        if not self.action_space.contains(action) or not self.action_masks()[int(action)]:
            raise ValueError(f"Illegal combat action {action}")
        _,_,base_terminated,base_truncated,_=self.run_env.step(int(action))
        self.steps+=1
        mgr=self.run_env._mgr
        success=bool(self.combat.is_over and self.combat.player_won
                     and self.combat.player.current_hp>0 and not mgr.is_over
                     and not base_truncated and mgr.phase!=mgr.PHASE_COMBAT)
        if base_truncated:
            reason="decision_limit"
        elif self.combat.turn_count > self.max_combat_turns and base_terminated:
            reason="combat_turn_limit"
        elif success:
            reason="combat_victory"
        elif base_terminated:
            reason="death" if self.combat.is_over and not self.combat.player_won else "run_failure"
        else:
            reason="ongoing"
        self._ended=reason!="ongoing"
        if self._ended:
            self.run_env._episode_ended=True
        reward=1.0 if success else -1.0 if self._ended else 0.0
        return self._observation(),reward,self._ended,False,self._info(success,reason,base_truncated)

    def action_masks(self):
        if self._ended:
            mask=np.zeros(ACTION_SPACE_SIZE,dtype=np.int8);mask[0]=1
            return mask
        return self.run_env.action_masks()[:ACTION_SPACE_SIZE].copy()

    def close(self):
        self.run_env.close()

    def render(self):
        return self.run_env.render()
