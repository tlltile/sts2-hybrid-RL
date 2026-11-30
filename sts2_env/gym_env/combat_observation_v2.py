"""Opt-in tactical combat V2. Existing combat/run/Selection V2 are untouched."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from sts2_env.core.enums import PowerId

SCHEMA_PATH = Path(__file__).with_name("schemas") / "combat_v2_tactical_1.json"
SCHEMA_BYTES = SCHEMA_PATH.read_bytes()
MANIFEST = json.loads(SCHEMA_BYTES)
SCHEMA_ID = MANIFEST["schema"]
SCHEMA_HASH = hashlib.sha256(SCHEMA_BYTES).hexdigest()
OBS_SIZE = MANIFEST["observation_size"]
MONSTERS = {name: i+2 for i, name in enumerate(MANIFEST["monster_names"])}
INTENTS = {name: i+2 for i, name in enumerate(MANIFEST["intent_names"])}


def tactical_features(combat):
    """Current public state only; no AI state machine, seeds or draw order."""
    if any(e.is_alive for e in combat.enemies[5:]) or len(combat.hand) > 10 or len(combat.potions) > 9:
        raise ValueError("State exceeds combat V1 action capacity")
    features = np.zeros(68, dtype=np.float32)
    features[:3] = [combat.player.current_hp/100., combat.player.max_hp/100.,
                    combat.player.get_power_amount(PowerId.RINGING)/10.]
    for slot, enemy in enumerate(combat.enemies[:5]):
        ai = combat.enemy_ais.get(enemy.combat_id)
        intents = ai.current_move.intents if ai is not None and enemy.is_alive else []
        if len(intents) > 3:
            raise ValueError("Intent count exceeds versioned combat schema")
        slow = enemy.powers.get(PowerId.SLOW)
        row = [MONSTERS.get(enemy.monster_id, 1), enemy.current_hp/100., enemy.max_hp/100.,
               float(slow is not None), getattr(slow, "_slow_amount", 0)/10.,
               *[enemy.get_power_amount(getattr(PowerId, p))/10.
                 for p in ("TERRITORIAL", "INFESTED", "PLOW", "SLIPPERY", "MINION")],
               *[INTENTS.get(i.intent_type.name, 1) for i in intents]]
        start = 3+slot*13
        features[start:start+len(row)] = row
    return features


class CombatObservationV2(gym.Wrapper):
    """Wrap a 217/115 native combat adapter explicitly; no mask changes."""
    def __init__(self, env):
        if env.observation_space.shape != (217,) or env.action_space.n != 115:
            raise ValueError("Tactical V2 requires the 217/115 combat V1 interface")
        super().__init__(env)
        self.observation_space = gym.spaces.Box(
            np.concatenate((env.observation_space.low, np.full(68, -np.inf, dtype=np.float32))),
            np.concatenate((env.observation_space.high, np.full(68, np.inf, dtype=np.float32))), dtype=np.float32)

    def encode(self, legacy):
        return np.concatenate((legacy, tactical_features(self.unwrapped.combat))).astype(np.float32)

    def _result(self, legacy, info):
        return self.encode(legacy), dict(info, observation_schema=SCHEMA_ID,
                                        observation_schema_sha256=SCHEMA_HASH)

    def reset(self, **kwargs):
        return self._result(*self.env.reset(**kwargs))

    def step(self, action):
        legacy, reward, terminated, truncated, info = self.env.step(action)
        obs, info = self._result(legacy, info)
        return obs, reward, terminated, truncated, info

    def action_masks(self):
        return self.env.action_masks()


def require_compatible_checkpoint(model, env):
    """Fail before attaching a V1/untagged policy; never adapt optimizer state."""
    if (model.observation_space != env.observation_space or model.action_space != env.action_space
            or getattr(model, "observation_schema", None) != SCHEMA_ID
            or getattr(model, "observation_schema_sha256", None) != SCHEMA_HASH):
        raise ValueError("Incompatible combat V2 checkpoint; require new architecture and matching schema/hash")
