"""Run-native Ironclad A0 hallway combat training, version 1.

Legacy STS2CombatEnv remains available unchanged. No shaping or strategic agent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from sts2_env.gym_env.run_native_combat import (
    RunNativeCombatEnv,HALLWAY_SCENARIOS,TASK_VERSION,CURRICULUM_VERSION,
)
from sts2_env.gym_env.combat_training import (
    CombatEvaluationSchedule,evaluation_panel,evaluate_combat,
)


def prepare_output_directory(path):
    """Refuse every existing directory, including logs without a model."""
    path=Path(path)
    path.mkdir(parents=True,exist_ok=False)
    return path


def make_env(seed=0,*,scenarios=HALLWAY_SCENARIOS,max_decisions=2000,
             max_combat_turns=200,monitor_path=None,panel=None):
    def init():
        from stable_baselines3.common.monitor import Monitor
        env=RunNativeCombatEnv(scenarios,max_decisions,max_combat_turns)
        if panel is not None:env=CombatEvaluationSchedule(env,panel)
        env.reset(seed=seed)
        return Monitor(env,filename=monitor_path,info_keywords=(
            "episode_seed","run_seed","scenario_id","is_success","termination_reason",
            "turns","combat_hp","run_hp","timeout"))
    return init


def evaluate(model,n_episodes=None,**kwargs):
    if n_episodes is not None:
        raise ValueError("Use repeats for balanced per-encounter evaluation")
    return evaluate_combat(model,**kwargs)


def train(args):
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv,SubprocVecEnv
    from sts2_env.gym_env.combat_callback import CombatEvalCallback
    scenarios=tuple(s for s in HALLWAY_SCENARIOS if args.encounter_pool=="hallway" or s.group==args.encounter_pool)
    output=prepare_output_directory(args.output_dir)
    (output/"train_logs").mkdir()
    panel=evaluation_panel(scenarios,args.eval_seed_start,args.eval_repeats)
    config=dict(vars(args),task_version=TASK_VERSION,curriculum_version=CURRICULUM_VERSION,
                observation_size=217,action_size=115,scenarios=[s.scenario_id for s in scenarios],
                evaluation_panel=panel,timeout_contract="absorbing failure; no TimeLimit bootstrap",
                source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (
                    Path(__file__),Path("sts2_env/gym_env/run_native_combat.py"),Path("sts2_env/gym_env/run_env.py"))})
    with (output/"config.json").open("x",encoding="utf-8") as stream:json.dump(config,stream,indent=2)
    vec=SubprocVecEnv if args.n_envs>1 else DummyVecEnv
    train_env=None;eval_env=None
    try:
        train_env=vec([make_env(args.seed+i,scenarios=scenarios,max_decisions=args.max_decisions,
                               max_combat_turns=args.max_combat_turns,
                               monitor_path=str(output/"train_logs"/f"worker_{i}")) for i in range(args.n_envs)])
        eval_env=vec([make_env(args.eval_seed_start,scenarios=scenarios,max_decisions=args.max_decisions,
                              max_combat_turns=args.max_combat_turns,panel=panel,
                              monitor_path=str(output/"eval_monitor"))])
        train_env.seed(args.seed)
        eval_env.seed(args.eval_seed_start)
        model=MaskablePPO("MlpPolicy",train_env,seed=args.seed,learning_rate=args.lr,
                          n_steps=args.n_steps,batch_size=args.batch_size,n_epochs=args.n_epochs,
                          gamma=args.gamma,ent_coef=args.ent_coef,verbose=1,
                          tensorboard_log=str(output/"tb_logs"),
                          policy_kwargs=dict(net_arch=dict(pi=[256,256],vf=[256,256])))
        model.combat_task_version=TASK_VERSION
        model.combat_curriculum_version=CURRICULUM_VERSION
        model.combat_observation_schema="combat-prefix-217-v1"
        model.combat_action_schema="run-prefix-115-v1"
        callback=CombatEvalCallback(eval_env,episode_directory=output/"eval_logs",
                    best_model_save_path=str(output/"best_model"),log_path=str(output/"eval_logs"),
                    eval_freq=max(args.eval_freq//args.n_envs,1),n_eval_episodes=len(panel),deterministic=True)
        model.learn(total_timesteps=args.total_timesteps,callback=callback)
        model.save(output/"final_model")
        report=evaluate_combat(model,scenarios=scenarios,seed_start=args.eval_seed_start,
                    repeats=args.final_eval_repeats,max_decisions=args.max_decisions,
                    max_combat_turns=args.max_combat_turns,report_path=output/"final_evaluation.json")
        print(json.dumps(dict(overall=report["overall"],macro_win_rate=report["macro_win_rate"]),indent=2))
    finally:
        if train_env is not None:train_env.close()
        if eval_env is not None:eval_env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total-timesteps",type=int,default=100000)
    parser.add_argument("--n-envs",type=int,default=4)
    parser.add_argument("--lr",type=float,default=3e-4)
    parser.add_argument("--batch-size",type=int,default=256)
    parser.add_argument("--n-steps",type=int,default=512)
    parser.add_argument("--n-epochs",type=int,default=10)
    parser.add_argument("--gamma",type=float,default=0.99)
    parser.add_argument("--ent-coef",type=float,default=0.01)
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--encounter-pool",choices=("hallway","weak","normal"),default="hallway")
    parser.add_argument("--max-decisions",type=int,default=2000)
    parser.add_argument("--max-combat-turns",type=int,default=200)
    parser.add_argument("--eval-freq",type=int,default=10000)
    parser.add_argument("--eval-seed-start",type=int,default=10000)
    parser.add_argument("--eval-repeats",type=int,default=2)
    parser.add_argument("--final-eval-repeats",type=int,default=5)
    parser.add_argument("--output-dir",default="output/run_native_combat_v1")
    args=parser.parse_args()
    for name in ("total_timesteps","n_envs","n_steps","n_epochs","batch_size","max_decisions",
                 "max_combat_turns","eval_freq","eval_repeats","final_eval_repeats"):
        if getattr(args,name)<1:parser.error(f"{name} must be positive")
    train(args)


if __name__=="__main__":main()
