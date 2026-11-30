"""Run-native task and potion dispatch contracts; fixtures only simplify states."""
import json
from pathlib import Path

import gymnasium
import numpy as np
import pytest

from sts2_env.core.constants import POTION_ACTION_START
from sts2_env.core.enums import CardId,RoomType
from sts2_env.encounters.act1 import WEAK_ENCOUNTERS
from sts2_env.gym_env.run_native_combat import (
    RunNativeCombatEnv,CombatScenario,HALLWAY_SCENARIOS,TASK_VERSION,
)
from sts2_env.gym_env.combat_training import evaluation_panel,CombatEvaluationSchedule,evaluate_combat
from sts2_env.gym_env.run_env import STS2RunEnv
from sts2_env.gym_env.act1_env import Act1Env
from sts2_env.gym_env.observation_v2 import SelectionObservationV2
from sts2_env.potions.base import create_potion


def scenario(prepare=None):
    return (CombatScenario("shrinker_fixture","weak",WEAK_ENCOUNTERS[0],prepare),)


def potion_start(mgr):
    mgr.run_state.player.current_hp=40
    mgr.run_state.player.add_potion(create_potion("ExplosiveAmpoule"))


def test_reset_reproducibility_projection_and_future_reset_seed():
    env=RunNativeCombatEnv()
    a,i=env.reset(seed=42)
    enemies=[(e.monster_id,e.current_hp) for e in env.combat.enemies]
    b,j=env.reset(seed=42)
    np.testing.assert_array_equal(a,b)
    assert i["scenario_id"]==j["scenario_id"] and i["run_seed"]==j["run_seed"]
    assert enemies==[(e.monster_id,e.current_hp) for e in env.combat.enemies]
    assert env.observation_space.contains(a) and a.shape==(217,) and env.action_space.n==115
    np.testing.assert_array_equal(a,env.run_env._encode_obs()[:217])
    np.testing.assert_array_equal(env.action_masks(),env.run_env.action_masks()[:115])
    assert env.run_env._mgr.run_state.total_floor==1
    assert env.run_env._mgr._current_room_type==RoomType.MONSTER
    obs,info=env.reset()
    replay,_=env.reset(seed=info["episode_seed"])
    np.testing.assert_array_equal(obs,replay)


def test_initial_condition_hook_preserves_deck_relics_potions():
    def prepare(mgr):
        from sts2_env.cards.factory import create_card
        potion_start(mgr)
        mgr.run_state.player.deck.append(create_card(CardId.INFLAME,upgraded=True))
        mgr.run_state.player.obtain_relic("Vajra")
    env=RunNativeCombatEnv(scenarios=scenario(prepare));env.reset(seed=10)
    player=env.run_env._mgr.run_state.player
    assert len(player.deck)==11 and player.deck[-1].upgraded
    assert "BURNING_BLOOD" in player.relics and "VAJRA" in player.relics
    assert env.combat.potions[0].potion_id=="ExplosiveAmpoule"
    assert env.combat.player.current_hp==40 and env.combat.room is not None


def test_real_potion_kill_bookkeeping_and_combat_success():
    env=RunNativeCombatEnv(scenarios=scenario(potion_start));env.reset(seed=1)
    for enemy in env.combat.enemies:enemy.current_hp=1
    assert env.action_masks()[POTION_ACTION_START]
    obs,reward,terminated,truncated,info=env.step(POTION_ACTION_START)
    mgr=env.run_env._mgr
    assert (reward,terminated,truncated)==(1.0,True,False)
    assert info["is_success"] and info["termination_reason"]=="combat_victory"
    assert mgr.phase!=mgr.PHASE_COMBAT and not mgr.player_won
    reference=RunNativeCombatEnv(scenarios=scenario(potion_start));reference.reset(seed=1)
    for enemy in reference.combat.enemies:enemy.current_hp=1
    reference.run_env._mgr.take_action(dict(action="use_potion",slot_index=0,target_index=None))
    assert mgr.run_state.player.current_hp==reference.run_env._mgr.run_state.player.current_hp
    assert env.combat.player.current_hp==reference.combat.player.current_hp
    assert mgr.run_state.player.potions[0] is None and env.combat.potions[0] is None
    assert obs.shape==(217,) and info["combat_hp"]==env.combat.player.current_hp
    assert info["run_hp"]==mgr.run_state.player.current_hp
    with pytest.raises(gymnasium.error.ClosedEnvironmentError):env.step(0)
    env.reset(seed=2);assert env.action_masks().any()


@pytest.mark.parametrize("wrapped",["base","act1","selection-v2"])
def test_full_run_potion_dispatch_only_ends_combat_not_act1(wrapped):
    base=STS2RunEnv()
    env=base if wrapped=="base" else Act1Env(base)
    if wrapped=="selection-v2":env=SelectionObservationV2(env)
    env.reset(seed=7)
    mgr=base._mgr;mgr._enter_room(RoomType.MONSTER)
    c=mgr.get_combat_state();c.potions[:]=[create_potion("ExplosiveAmpoule")]
    for enemy in c.enemies:enemy.current_hp=1
    _,reward,terminated,truncated,info=env.step(POTION_ACTION_START)
    assert c.is_over and c.player_won and mgr.phase!=mgr.PHASE_COMBAT
    assert not terminated and not truncated and reward==0
    assert not info.get("is_success",False)


@pytest.mark.parametrize("wrapped",["act1","selection-v2"])
def test_boss_potion_kill_still_act1_success(wrapped):
    base=STS2RunEnv();env=Act1Env(base)
    if wrapped=="selection-v2":env=SelectionObservationV2(env)
    env.reset(seed=7);mgr=base._mgr;mgr._enter_room(RoomType.BOSS)
    c=mgr.get_combat_state();c.potions[:]=[create_potion("ExplosiveAmpoule")]
    for enemy in c.enemies:enemy.current_hp=1
    _,reward,t,tr,info=env.step(POTION_ACTION_START)
    assert (reward,t,tr)==(1.0,True,False) and info["is_success"]
    assert info["boss_defeated"]


def test_nonlethal_dispatch_matches_manager_and_does_not_double_use():
    a,b=RunNativeCombatEnv(scenarios=scenario(potion_start)),RunNativeCombatEnv(scenarios=scenario(potion_start))
    a.reset(seed=15);b.reset(seed=15)
    for env in (a,b):
        for enemy in env.combat.enemies:enemy.current_hp=1000
    before=a.combat.enemies[0].current_hp
    _,reward,t,tr,_=a.step(POTION_ACTION_START)
    b.run_env._mgr.take_action(dict(action="use_potion",slot_index=0,target_index=None))
    assert [e.current_hp for e in a.combat.enemies]==[e.current_hp for e in b.combat.enemies]
    assert a.combat.enemies[0].current_hp < before
    assert a.combat.potions[0] is None and not t and not tr and reward==0


def test_decision_limit_is_absorbing_loss_even_on_killing_step():
    env=RunNativeCombatEnv(scenarios=scenario(potion_start),max_decisions=1)
    env.reset(seed=1)
    for enemy in env.combat.enemies:enemy.current_hp=1
    _,reward,t,tr,info=env.step(POTION_ACTION_START)
    assert (reward,t,tr)==(-1.0,True,False)
    assert not info["is_success"] and info["base_truncated"] and info["timeout"]
    assert info["combat_won"] and info["combat_over"]
    assert info["termination_reason"]=="decision_limit"


def test_death_and_turn_limit_classification():
    env=RunNativeCombatEnv(scenarios=scenario(),max_combat_turns=1);env.reset(seed=1)
    _,reward,t,tr,info=env.step(0)
    assert t and not tr and reward==-1 and info["termination_reason"]=="combat_turn_limit"
    env=RunNativeCombatEnv(scenarios=scenario());env.reset(seed=1)
    env.combat.player.current_hp=1
    for _ in range(20):
        _,reward,t,tr,info=env.step(0)
        if t:break
    assert t and not tr and reward==-1 and info["termination_reason"]=="death"


def test_illegal_action_does_not_advance_state_and_mapping_is_identity():
    env=RunNativeCombatEnv(scenarios=scenario());env.reset(seed=5)
    for action in (-1,115,int(np.flatnonzero(env.action_masks()==0)[0])):
        with pytest.raises(ValueError):env.step(action)
    assert env.steps==0 and env.run_env._step_count==0
    # Compare a real legal card action through both run and combat views.
    other=RunNativeCombatEnv(scenarios=scenario());other.reset(seed=5)
    action=int(np.flatnonzero(env.action_masks())[1])
    obs,reward,t,tr,_=env.step(action)
    run_obs,run_reward,run_t,run_tr,_=other.run_env.step(action)
    np.testing.assert_array_equal(obs,run_obs[:217])
    assert (reward,t,tr)==(run_reward,run_t,run_tr)


def test_balanced_panel_and_rewind_and_random_evaluation():
    panel=evaluation_panel(HALLWAY_SCENARIOS,10000,1)
    assert len(panel)==16 and len({sid for sid,seed in panel})==16
    env=CombatEvaluationSchedule(RunNativeCombatEnv(scenarios=scenario(),max_decisions=2),[("shrinker_fixture",12),("shrinker_fixture",13)])
    assert env.reset()[1]["episode_seed"]==12
    assert env.reset()[1]["episode_seed"]==13
    env.rewind_combat_evaluation();assert env.reset()[1]["episode_seed"]==12
    report=evaluate_combat(scenarios=scenario(),repeats=2,max_decisions=2)
    assert report["overall"]["episodes"]==2 and report["overall"]["timeouts"]==2
    assert report["macro_win_rate"]==0


def test_output_protection(tmp_path):
    from scripts.train_combat import prepare_output_directory
    old=tmp_path/"old";old.mkdir();artifact=old/"model.zip";artifact.write_bytes(b"original")
    with pytest.raises(FileExistsError):prepare_output_directory(old)
    assert artifact.read_bytes()==b"original"


def test_legacy_combat_environment_keeps_original_contract():
    from sts2_env.gym_env.combat_env import STS2CombatEnv
    legacy=STS2CombatEnv(encounter_pool=[WEAK_ENCOUNTERS[0]],max_turns=0)
    obs,_=legacy.reset(seed=42)
    assert obs.shape==(217,) and legacy.action_space.n==115
    _,reward,t,tr,_=legacy.step(0)
    assert (reward,t,tr)==(0.0,False,True)


@pytest.mark.parametrize("subprocess",[False,True])
def test_masked_callback_monitor_seed_schedule_no_bootstrap(tmp_path,subprocess,monkeypatch):
    pytest.importorskip("sb3_contrib")
    import torch
    import warnings
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv,SubprocVecEnv
    from scripts.train_combat import make_env
    from sts2_env.gym_env.combat_callback import CombatEvalCallback
    torch.set_num_threads(1)
    panel=[("shrinker_fixture",11),("shrinker_fixture",12)]
    def factory():return make_env(0,scenarios=scenario(),max_decisions=2,panel=panel)()
    vec=SubprocVecEnv if subprocess else DummyVecEnv
    train,ev=vec([factory]),vec([factory])
    try:
        obs=train.reset();_,rewards,dones,infos=train.step([0]);_,rewards,dones,infos=train.step([0])
        assert dones[0] and rewards[0]==-1 and not infos[0]["TimeLimit.truncated"]
        model=MaskablePPO("MlpPolicy",train,n_steps=8,batch_size=4,n_epochs=1,seed=0)
        model.combat_task_version=TASK_VERSION
        predict=model.predict;mask_calls=[]
        def checked(*args,**kwargs):
            masks=kwargs.get("action_masks");assert masks is not None
            actions,state=predict(*args,**kwargs)
            assert all(mask[int(action)] for mask,action in zip(np.atleast_2d(masks),np.atleast_1d(actions)))
            mask_calls.append(True);return actions,state
        monkeypatch.setattr(model,"predict",checked)
        callback=CombatEvalCallback(ev,episode_directory=tmp_path/"eval",eval_freq=4,n_eval_episodes=2,verbose=0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always");model.learn(8,callback=callback)
        assert mask_calls and not any("Monitor" in str(w.message) or "not of the same type" in str(w.message) for w in caught)
        rows=[json.loads(line) for line in (tmp_path/"eval/episodes.jsonl").read_text().splitlines()]
        assert [r["episode_seed"] for r in rows]==[11,12,11,12]
        assert all(r["timeout"] and not r["is_success"] for r in rows)
    finally:train.close();ev.close()
