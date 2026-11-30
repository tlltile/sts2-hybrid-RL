"""Masked combat callback with a fixed panel and per-encounter reporting."""
import json
from pathlib import Path

from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from sts2_env.gym_env.combat_training import episode_row,summarize


class CombatEvalCallback(MaskableEvalCallback):
    def __init__(self,*args,episode_directory,**kwargs):
        super().__init__(*args,**kwargs)
        self.episode_directory=Path(episode_directory)
        self.rows=[]

    def _on_step(self):
        due=self.eval_freq>0 and self.n_calls%self.eval_freq==0
        if due:
            self.rows=[]
            self.eval_env.env_method("rewind_combat_evaluation")
        result=super()._on_step()
        if due:
            self.episode_directory.mkdir(parents=True,exist_ok=True)
            with (self.episode_directory/f"encounters_{self.num_timesteps}.json").open("x",encoding="utf-8") as stream:
                json.dump(summarize(self.rows),stream,indent=2)
        return result

    def _log_success_callback(self,locals_,globals_):
        super()._log_success_callback(locals_,globals_)
        if locals_["done"]:
            row=episode_row(locals_["info"]);row["training_timesteps"]=self.num_timesteps
            self.rows.append(row)
            self.episode_directory.mkdir(parents=True,exist_ok=True)
            with (self.episode_directory/"episodes.jsonl").open("a",encoding="utf-8") as stream:
                stream.write(json.dumps(row)+"\n")
