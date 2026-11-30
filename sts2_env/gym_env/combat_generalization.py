"""Frozen-policy diagnostics. Initial-condition fixtures, never a training task.

Elite/boss fixtures have a synthetic floor (8/16), no simulated route/history,
and the native starter build. They do not represent builds acquired in a run.
All actions, observations, rewards and combat resolution remain those of v1.
"""
from collections import Counter, defaultdict

import gymnasium as gym
import numpy as np

from sts2_env.core.enums import RoomType
from sts2_env.encounters.act1 import ELITE_ENCOUNTERS, BOSS_ENCOUNTERS
from sts2_env.gym_env.episode_trace import MethodEvents
from sts2_env.gym_env.observation import INTENT_TYPES, PLAYER_POWERS, encode_observation
from sts2_env.gym_env.run_native_combat import (
    CombatScenario, HALLWAY_SCENARIOS, RunNativeCombatEnv,
)
from sts2_env.run.run_state import ActRoomSet

SCENARIOS = HALLWAY_SCENARIOS + tuple(
    CombatScenario(fn.__name__, group, fn)
    for group, pool in (("elite", ELITE_ENCOUNTERS), ("boss", BOSS_ENCOUNTERS))
    for fn in pool
)


class CombatDiagnosticEnv(RunNativeCombatEnv):
    """HP fixtures and explicit native elite/boss room entry; evaluation only."""
    def __init__(self, starting_hp=80, **kwargs):
        if not 1 <= starting_hp <= 80:
            raise ValueError("Starter Ironclad HP must be in 1..80")
        self.starting_hp = starting_hp
        super().__init__(scenarios=SCENARIOS, **kwargs)

    def reset(self, *, seed=None, options=None):
        if seed is None or not options or "scenario_id" not in options:
            raise ValueError("Diagnostic reset requires an explicit seed and scenario_id")
        matches = [s for s in SCENARIOS if s.scenario_id == options["scenario_id"]]
        if not matches:
            raise ValueError("Unknown scenario_id")
        scenario = matches[0]
        # Reuse the original hallway reset verbatim via its initial-condition hook.
        if scenario.group in ("weak", "normal"):
            self.scenarios = (CombatScenario(scenario.scenario_id, scenario.group,
                scenario.setup, lambda mgr: setattr(mgr.run_state.player, "current_hp", self.starting_hp)),)
            return super().reset(seed=seed, options=options)
        gym.Env.reset(self, seed=seed)
        self.episode_seed = int(seed)
        self.scenario = scenario
        self.run_env.reset(seed=seed)
        mgr = self.run_env._mgr
        rs = mgr.run_state
        rs.player.current_hp = self.starting_hp
        room = RoomType.ELITE if scenario.group == "elite" else RoomType.BOSS
        rs.act_floor = rs.total_floor = 8 if room == RoomType.ELITE else 16
        rs.act_rooms[0] = ActRoomSet([], [scenario.setup], scenario.setup)
        rs.append_to_map_point_history(rs._map_point_type_for_room(room), room)
        mgr._enter_room(room)
        self.combat = mgr.get_combat_state()
        if self.combat is None or self.combat.is_over:
            raise RuntimeError("Fixture must enter a live native combat")
        self.steps = 0
        self._ended = False
        return self._observation(), self._info(False, "ongoing", False)


def evaluate_episode(env, model, scenario, seed, hp, policy_name):
    obs, info = env.reset(seed=seed, options={"scenario_id": scenario.scenario_id})
    rng = np.random.default_rng(np.random.SeedSequence([seed, 6886]))
    frequencies = Counter()
    selection_steps = 0
    max_candidates = max_enemies = max_hand = 0
    unencoded_player_powers = set()
    unencoded_enemy_powers = set()
    unencoded_intents = set()
    clipped_states = hidden_alive_enemy_states = 0
    with MethodEvents() as events:
        while True:
            combat = env.combat
            max_enemies = max(max_enemies, len(combat.enemies))
            max_hand = max(max_hand, len(combat.hand))
            unencoded_player_powers.update(p.name for p in combat.player.powers if p not in PLAYER_POWERS)
            unencoded_enemy_powers.update(p.name for enemy in combat.enemies for p in enemy.powers
                                         if p.name not in ("VULNERABLE", "WEAK", "STRENGTH"))
            hidden_alive_enemy_states += int(any(e.is_alive for e in combat.enemies[5:]))
            raw = encode_observation(combat)
            clipped_states += int(bool(np.any((raw < -1) | (raw > 10))))
            for enemy in combat.enemies:
                ai = combat.enemy_ais.get(enemy.combat_id)
                if ai is not None and enemy.is_alive:
                    unencoded_intents.update(i.intent_type.name for i in ai.current_move.intents
                                             if i.intent_type not in INTENT_TYPES)
            if combat.pending_choice is not None:
                selection_steps += 1
                max_candidates = max(max_candidates, len(combat.pending_choice.options))
            mask = env.action_masks()
            if model is None:
                action = int(rng.choice(np.flatnonzero(mask)))
            else:
                action, _ = model.predict(obs, action_masks=mask, deterministic=True)
                action = int(action)
            if not mask[action]:
                raise AssertionError("Policy emitted a masked action")
            frequencies[str(action)] += 1
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
    losses = sum(max(0, e["hp_before"]-e["hp_after"]) for e in events.events
                 if e["type"] == "lose_hp" and e["scope"] == "Creature")
    healing = sum(max(0, e["hp_after"]-e["hp_before"]) for e in events.events
                  if e["type"] == "heal" and e["scope"] == "Creature")
    return dict(policy=policy_name, scenario=scenario.scenario_id,
        encounter_type="hallway" if scenario.group in ("weak", "normal") else scenario.group,
        group=scenario.group, seed=seed, run_seed=info["run_seed"], starting_hp=hp,
        win=info["is_success"], reason=info["termination_reason"], timeout=info["timeout"],
        hp_lost=losses, combat_healing=healing, final_hp=info["combat_hp"],
        final_run_hp=info["run_hp"], turns=info["turns"], decisions=info["step"],
        selection_steps=selection_steps, max_candidates=max_candidates,
        max_enemies=max_enemies, max_hand=max_hand, action_counts=dict(frequencies),
        unencoded_player_powers=sorted(unencoded_player_powers),
        unencoded_enemy_powers=sorted(unencoded_enemy_powers),
        unencoded_intents=sorted(unencoded_intents), clipped_states=clipped_states,
        hidden_alive_enemy_states=hidden_alive_enemy_states)


def summarize(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    result = []
    for group, items in sorted(groups.items()):
        record = dict(zip(keys, group))
        record.update(n=len(items), wins=sum(r["win"] for r in items),
                      win_rate=float(np.mean([r["win"] for r in items])),
                      timeouts=sum(r["timeout"] for r in items),
                      timeout_rate=float(np.mean([r["timeout"] for r in items])),
                      reasons=dict(Counter(r["reason"] for r in items)))
        for metric in ("hp_lost", "final_hp", "final_run_hp", "combat_healing", "turns", "decisions"):
            record["mean_" + metric] = float(np.mean([r[metric] for r in items]))
        result.append(record)
    return result
