"""Selection-first V2: observable state, completion paths, and V1 compatibility."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
from gymnasium.spaces import flatdim

from scripts.train_full_run import make_env, make_masked_env
from sts2_env.core.enums import RoomType
from sts2_env.core.selection import CardChoiceOption, PendingCardChoice
from sts2_env.gym_env.observation_v2 import (
    SelectionObservationV2, HEADER, CARD_TOKENS, SCHEMA_HASH, selection_context, capacity_status,
)


def prompt_env(source="run", count=3):
    env = make_env(observation_version="v2")()
    mgr = env.unwrapped._mgr
    choice = PendingCardChoice("Choose cards", [CardChoiceOption(mgr.run_state.player.deck[0],"deck")
                              for _ in range(count)], lambda cards: None,
                              min_choices=2,max_choices=2,purpose="upgrade")
    if source == "combat":
        mgr._enter_room(RoomType.MONSTER)
        mgr.get_combat_state().pending_choice = choice
    elif source == "event":
        from sts2_env.run.events import EventModel
        mgr._phase = mgr.PHASE_EVENT
        mgr._event_model = EventModel()
        mgr._event_model.pending_choice = choice
    else:
        mgr._phase = mgr.PHASE_CARD_REWARD
        mgr.run_state.pending_choice = choice
    return env, choice


def test_opt_in_shape_padding_and_v1_default():
    v1, v2 = make_env()(), make_env(observation_version="v2")()
    a,_ = v1.reset(seed=42)
    b,info = v2.reset(seed=42)
    assert a.shape == (237,) and flatdim(v2.observation_space) == 1179
    assert v2.observation_space.contains(b)
    assert not b["selection_header"].any() and not b["selection_candidates"].any()
    np.testing.assert_array_equal(a,b["legacy"])
    assert info["observation_schema"] == "v2-selection-1"
    assert v2.action_space.n == 157
    with pytest.raises(ValueError,match="Act 1"):
        make_env(act_count=3,observation_version="v2")


@pytest.mark.parametrize("source",["run","combat","event"])
def test_selection_mask_preserves_deselection_and_confirm(source):
    env,q = prompt_env(source)
    assert not env.action_masks()[0]
    env.step(1)
    obs,_,_,_,info = env.step(2)
    header = obs["selection_header"]
    assert header[HEADER["can_confirm"]] == 1
    assert header[HEADER["remaining_required"]] == 0
    assert header[HEADER["purpose_upgrade"]] == 1
    assert header[HEADER[f"source_{source}"]] == 1
    assert env.action_masks()[1] and env.action_masks()[2]
    assert not env.action_masks()[3]  # Rejected by choice at capacity, not a legal deselection.
    assert not obs["selection_candidates"][2,4]
    np.testing.assert_array_equal(info["action_mask"],env.action_masks())
    obs,*_ = env.step(1)
    assert q.selected_indices == {1} and not env.action_masks()[0]
    assert obs["selection_header"][HEADER["remaining_required"]] == 1
    env.step(1)
    env.step(0)
    assert selection_context(env.unwrapped._mgr)[0] is None


def test_candidate_identity_upgrade_oov_capacity_and_visibility():
    env,q = prompt_env(count=115)
    q.options[0].card.upgraded = True
    before = env.encode(env.unwrapped._encode_obs())
    assert before["selection_candidates"][0,1] == CARD_TOKENS[q.options[0].card.card_id.name]
    assert before["selection_candidates"][0,2] == 1
    assert before["capacity_status"][5] == 1
    assert before["selection_header"][HEADER["candidate_count"]] == 115
    # New extension reads only the displayed prompt; future queues/map resolutions/RNG are absent.
    mgr = env.unwrapped._mgr
    mgr.run_state.seed += 123
    mgr.run_state.act_rooms.clear()
    mgr.run_state.map = None
    mgr._offered_relic = "UNANNOUNCED_FUTURE_RELIC"
    after = env.encode(before["legacy"].copy())
    for key in before:np.testing.assert_array_equal(before[key],after[key])
    from types import SimpleNamespace
    q.options[0].card = SimpleNamespace(card_id=SimpleNamespace(name="NEW_UNKNOWN"),upgraded=False,cost=1,star_cost=0)
    assert env.encode(before["legacy"])["selection_candidates"][0,1] == 1


def test_encoding_does_not_advance_rng_or_modify_choice():
    env,q = prompt_env()
    before = repr(env.unwrapped.np_random.bit_generator.state)
    selected = set(q.selected_indices)
    for _ in range(3):env.encode(env.unwrapped._encode_obs())
    assert repr(env.unwrapped.np_random.bit_generator.state) == before
    assert q.selected_indices == selected


@pytest.mark.parametrize("kind,count,index,phase",[
    ("move",6,0,"MAP_CHOICE"),("buy_card",10,1,"SHOP"),
    ("rest_option",6,2,"REST_SITE"),("event_choice",5,3,"EVENT"),
    ("pick_card",7,4,"CARD_REWARD"),("pick_card_bundle",1,6,"CARD_REWARD"),
    ("sacrifice_card_reward",1,7,"CARD_REWARD"),
])
def test_capacity_flags_report_without_changing_actions(monkeypatch,kind,count,index,phase):
    env=make_env(observation_version="v2")();mgr=env.unwrapped._mgr
    mgr._phase=phase
    actions=[dict(action=kind) for _ in range(count)]
    monkeypatch.setattr(mgr,"get_available_actions",lambda:actions)
    flags=capacity_status(mgr,None)
    assert flags[index] and np.count_nonzero(flags)==1
    assert mgr.get_available_actions() is actions


def test_legacy_prefix_unchanged_under_same_actions():
    v1,v2=make_env()(),make_env(observation_version="v2")()
    a,_=v1.reset(seed=10000);b,_=v2.reset(seed=10000)
    rng=np.random.RandomState(5)
    for _ in range(50):
        np.testing.assert_array_equal(a,b["legacy"])
        np.testing.assert_array_equal(v1.action_masks(),v2.action_masks())
        action=int(rng.choice(np.flatnonzero(v1.action_masks())))
        a,r1,t1,tr1,i1=v1.step(action);b,r2,t2,tr2,i2=v2.step(action)
        assert (r1,t1,tr1)==(r2,t2,tr2)
        if t1 or tr1:break


def test_checkpoint_schema_mismatch_is_explicit():
    from scripts.train_full_run import evaluate
    class OldCheckpoint:
        observation_space=make_env()().observation_space
    with pytest.raises(ValueError,match="schema"):
        evaluate(OldCheckpoint(),n_episodes=1,observation_version="v2")
    class WrongVocabulary:
        observation_space=make_env(observation_version="v2")().observation_space
        observation_schema_sha256="wrong"
    with pytest.raises(ValueError,match="hash"):
        evaluate(WrongVocabulary(),n_episodes=1,observation_version="v2")


@pytest.fixture(scope="module")
def frozen_replay_report():
    if not Path("output/ironclad_a0_sparse_100k/final_model.zip").exists():
        pytest.skip("Local trained checkpoint unavailable")
    pytest.importorskip("sb3_contrib")
    import subprocess
    import sys
    # Existing parity modules can alter global registration during collection.
    # Replay historical policies in the same fresh-process context as the CLI.
    result = subprocess.run([sys.executable,"-B","scripts/check_selection_v2.py"],
                            check=True,capture_output=True,text=True,encoding="utf-8")
    return json.loads(result.stdout)


@pytest.mark.parametrize("seed,purpose",[(10005,"upgrade"),(10036,"exhaust"),(10069,"upgrade"),(10097,"discard")])
def test_real_timeout_prompts_are_distinguishable_and_completable(frozen_replay_report,seed,purpose):
    row=next(r for r in frozen_replay_report["prompts"] if r["seed"]==seed)
    assert row["purpose"]==purpose
    assert row["legacy_equal"] and row["selected_changed"] and row["header_changed"] and row["cleared"]


@pytest.mark.parametrize("model_dir",["ironclad_a0_smoke","ironclad_a0_sparse_100k"])
def test_v1_checkpoint_load_and_saved_seed_10000(frozen_replay_report,model_dir):
    if not (Path("output")/model_dir/"final_model.zip").exists():pytest.skip("Local checkpoint unavailable")
    row=next(r for r in frozen_replay_report["v1_checkpoints"] if r["directory"]==model_dir)
    assert (row["steps"],row["floor"])==((123,6) if model_dir=="ironclad_a0_smoke" else (194,7))


def test_v2_boss_completion_and_timeout(monkeypatch):
    for limit,success in [(2000,True),(1,False)]:
        env=make_env(observation_version="v2")()
        base=env.unwrapped;base.max_steps=limit
        mgr=base._mgr;mgr._enter_room(RoomType.BOSS)
        combat=mgr.get_combat_state()
        def finish(action):
            combat.is_over=True;combat.player_won=True;mgr._resolve_combat_end()
        monkeypatch.setattr(base,"_step_combat",finish)
        obs,reward,terminated,truncated,info=env.step(0)
        assert info["is_success"] == success and info["boss_defeated"]
        assert (terminated,truncated,reward)==((True,False,1.0) if success else (False,True,-1.0))
        assert env.observation_space.contains(obs)


def test_v2_maskable_ppo_smoke_and_save_load(tmp_path):
    pytest.importorskip("sb3_contrib")
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    from sts2_env.gym_env.selection_features import SelectionFeatures
    from sts2_env.gym_env.evaluation_callback import SeededMaskableEvalCallback
    torch.set_num_threads(1)
    def factory():
        env=make_masked_env(0,evaluation_seeds=[10000],observation_version="v2")()
        env.unwrapped.max_steps=4
        return env
    train,ev=DummyVecEnv([factory]),DummyVecEnv([factory])
    try:
        model=MaskablePPO("MultiInputPolicy",train,n_steps=8,batch_size=4,n_epochs=1,seed=0,
                          policy_kwargs=dict(features_extractor_class=SelectionFeatures,net_arch=[32]))
        model.observation_schema_sha256=SCHEMA_HASH
        model.learn(8,callback=SeededMaskableEvalCallback(ev,eval_freq=8,n_eval_episodes=1,verbose=0))
        path=tmp_path/"new_v2_model.zip";model.save(path)
        loaded=MaskablePPO.load(path,device="cpu")
        obs=train.reset();action,_=loaded.predict(obs,action_masks=np.asarray(train.env_method("action_masks")))
        assert loaded.observation_schema_sha256==SCHEMA_HASH and action.shape==(1,)
    finally:train.close();ev.close()


def test_optional_combat_diagnostics_are_descriptive():
    from sts2_env.gym_env.episode_trace import trace_episode
    class EndTurn:
        def predict(self,obs,action_masks,deterministic):
            return (0 if action_masks[0] else np.flatnonzero(action_masks)[0]),None
    env=make_env()();env.unwrapped.max_steps=5
    stream=io.StringIO()
    trace_episode(env,EndTurn(),10000,stream,include_combat_diagnostics=True)
    rows=[json.loads(s) for s in stream.getvalue().splitlines()]
    diag=next(r["combat_diagnostics"] for r in rows if r["combat_diagnostics"])
    assert diag["end_turn"] and diag["energy_remaining_on_end_turn"] >= 0
    assert diag["enemies_before"] and diag["legal_card_alternatives"]
    assert "counterfactual" in diag["note"]
