from types import SimpleNamespace

import numpy as np
import pytest

from sts2_env.core.enums import PowerId
from sts2_env.gym_env.native_room_combat import NativeRoomCombatEnv
from sts2_env.gym_env.combat_observation_v2 import (
    CombatObservationV2, SCHEMA_ID, SCHEMA_HASH, require_compatible_checkpoint,
)


def fixture():
    env = CombatObservationV2(NativeRoomCombatEnv(pool="elite"))
    obs, _ = env.reset(seed=730000, options={"scenario_id": "setup_bygone_effigy_elite"})
    return env, obs


def test_slow_alias_resolved_without_changing_legacy_or_masks():
    env, before = fixture()
    try:
        mask = env.action_masks().copy()
        env.unwrapped.combat.enemies[0].powers[PowerId.SLOW]._slow_amount += 1
        after = env.encode(env.unwrapped._observation())
        np.testing.assert_array_equal(before[:217], after[:217])
        np.testing.assert_array_equal(mask, env.action_masks())
        assert not np.array_equal(before, after)
        assert after.shape == (285,) and env.observation_space.contains(after)
    finally:
        env.close()


def test_absolute_hp_identity_and_public_power_aliases_resolved():
    env, before = fixture()
    try:
        c = env.unwrapped.combat
        e = c.enemies[0]
        e.current_hp *= 2
        e.max_hp *= 2
        after = env.encode(env.unwrapped._observation())
        np.testing.assert_array_equal(before[:217], after[:217])
        assert not np.array_equal(before[217:], after[217:])
        before = after
        e.monster_id = "PHROG_PARASITE"
        e.apply_power(PowerId.INFESTED, 1)
        after = env.encode(env.unwrapped._observation())
        np.testing.assert_array_equal(before[:217], after[:217])
        assert not np.array_equal(before[217:], after[217:])
    finally:
        env.close()


def test_hidden_draw_order_and_rng_not_encoded():
    env, before = fixture()
    try:
        c = env.unwrapped.combat
        c.draw_pile.reverse()
        c.rng.next_int(0, 100)
        np.testing.assert_array_equal(before, env.encode(env.unwrapped._observation()))
    finally:
        env.close()


def test_unencoded_intent_categories_distinguished_and_no_rng_consumption():
    from sts2_env.core.enums import IntentType
    from sts2_env.gym_env.boss_prefix import rng_receipt
    env, before = fixture()
    try:
        c = env.unwrapped.combat
        ai = c.enemy_ais[c.enemies[0].combat_id]
        ai.current_move.intents[0].intent_type = IntentType.STUN
        after = env.encode(env.unwrapped._observation())
        np.testing.assert_array_equal(before[:217], after[:217])
        assert not np.array_equal(before[217:], after[217:])
        # Native wrapper uses run_env internally; receipts include actual streams.
        receipt = rng_receipt(env.unwrapped.run_env)
        env.encode(env.unwrapped._observation())
        assert receipt == rng_receipt(env.unwrapped.run_env)
    finally:
        env.close()


def test_manifest_dimensions_and_vocabularies_are_fixed():
    from sts2_env.gym_env.combat_observation_v2 import MANIFEST, MONSTERS, INTENTS
    from sts2_env.core.enums import IntentType
    assert 217+len(MANIFEST["player_fields"])+5*len(MANIFEST["enemy_fields"]) == 285
    assert len(MONSTERS) == len(MANIFEST["monster_names"])
    assert set(INTENTS) == {i.name for i in IntentType}


def test_capacity_overflow_fails_visibly():
    env, _ = fixture()
    try:
        c = env.unwrapped.combat
        c.enemies.extend([c.enemies[0]]*5)
        with pytest.raises(ValueError, match="capacity"):
            env.encode(env.unwrapped._observation())
    finally:
        env.close()


def test_wrapper_passive_trajectory_and_version_guard():
    env, obs = fixture()
    old = NativeRoomCombatEnv(pool="elite")
    try:
        legacy, _ = old.reset(seed=730000, options={"scenario_id": "setup_bygone_effigy_elite"})
        for _ in range(12):
            np.testing.assert_array_equal(obs[:217], legacy)
            np.testing.assert_array_equal(env.action_masks(), old.action_masks())
            action = int(np.flatnonzero(env.action_masks())[-1])
            obs, r, done, truncated, info = env.step(action)
            legacy, r2, done2, truncated2, _ = old.step(action)
            assert (r, done, truncated) == (r2, done2, truncated2)
            assert info["observation_schema"] == SCHEMA_ID
            if done or truncated:
                break
        v1 = SimpleNamespace(observation_space=old.observation_space, action_space=old.action_space)
        with pytest.raises(ValueError, match="Incompatible"):
            require_compatible_checkpoint(v1, env)
        v2 = SimpleNamespace(observation_space=env.observation_space, action_space=env.action_space,
                             observation_schema=SCHEMA_ID, observation_schema_sha256=SCHEMA_HASH)
        require_compatible_checkpoint(v2, env)
        v2.observation_schema_sha256 = "stale"
        with pytest.raises(ValueError, match="Incompatible"):
            require_compatible_checkpoint(v2, env)
    finally:
        env.close()
        old.close()
