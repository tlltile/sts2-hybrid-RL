"""Project evaluation metadata and seed schedules; no gameplay changes."""
from collections import Counter, deque

import gymnasium
import numpy as np

class EvaluationSeeds(gymnasium.Wrapper):
    """Cycle explicit reset seeds, including SB3's automatic episode resets."""

    def __init__(self, env, seeds):
        super().__init__(env)
        self.seeds = tuple(int(seed) for seed in seeds)
        if not self.seeds:
            raise ValueError("Evaluation seeds cannot be empty")
        self.rewind_evaluation_seeds()

    def rewind_evaluation_seeds(self):
        self.index = 0

    def reset(self, **kwargs):
        self.episode_seed = self.seeds[self.index % len(self.seeds)]
        self.index += 1
        kwargs["seed"] = self.episode_seed
        obs, info = self.env.reset(**kwargs)
        return obs, {**info, "seed": self.episode_seed}

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if "is_success" not in info:
            success = bool(terminated and not truncated and self.env.unwrapped._mgr.player_won)
            info = {**info, "is_success": success,
                    "termination_reason": "full_run_victory" if success else
                    "timeout" if truncated else "full_run_failure" if terminated else "ongoing"}
        return obs, reward, terminated, truncated, {**info, "seed": self.episode_seed}


def diagnostic_state(env):
    """Human-readable run/combat context, independent of lossy observation encoding."""
    mgr = env.unwrapped._mgr
    combat = mgr.get_combat_state()
    return dict(phase=mgr.phase, act=mgr.run_state.current_act_index,
                floor=mgr.run_state.total_floor, hp=mgr.run_state.player.current_hp,
                room=getattr(mgr._current_room_type, "name", None),
                turn=combat.turn_count if combat else None,
                combat_over=combat.is_over if combat else None,
                combat_won=combat.player_won if combat else None,
                actions=mgr.get_available_actions())


class EpisodeDiagnostics:
    """Record observed stalls without changing actions or early-stopping episodes.

    Unchanged observations are a diagnostic signal, not proof of identical hidden
    simulator state. The tail includes manager actions and combat context.
    """

    def __init__(self):
        self.tail = deque(maxlen=20)
        self.counts = Counter()
        self.streak = self.longest = self.unchanged = 0

    def record(self, env, before, action, obs, next_obs, before_mask, next_mask):
        unchanged = (np.array_equal(obs, next_obs)
                     and np.array_equal(before_mask, next_mask))
        self.streak = self.streak + 1 if unchanged else 0
        self.longest = max(self.longest, self.streak)
        self.unchanged += int(unchanged)
        self.counts[f"{before['phase']}:{action}"] += 1
        self.tail.append(dict(action=action, before=before, after=diagnostic_state(env),
                              observation_and_mask_unchanged=unchanged))

    def summary(self, truncated):
        return dict(unchanged_observation_steps=self.unchanged,
                    longest_unchanged_observation_streak=self.longest,
                    classification=("repeated_no_observed_progress" if self.longest >= 100
                                    else "timeout_requires_review") if truncated else "completed",
                    phase_action_counts=dict(self.counts), tail=list(self.tail) if truncated else [])
