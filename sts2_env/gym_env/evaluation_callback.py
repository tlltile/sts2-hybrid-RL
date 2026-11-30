"""Masked periodic evaluation with repeatable seeds and episode JSONL logs."""
import json
from pathlib import Path

from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback


class SeededMaskableEvalCallback(MaskableEvalCallback):
    """Rewind the explicit seed schedule for each evaluation sweep."""

    def __init__(self, *args, episode_log_path=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.episode_log_path = Path(episode_log_path) if episode_log_path else None

    def _on_step(self):
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            self.eval_env.env_method("rewind_evaluation_seeds")
        return super()._on_step()

    def _log_success_callback(self, locals_, globals_):
        super()._log_success_callback(locals_, globals_)
        if not locals_["done"] or self.episode_log_path is None:
            return
        info = locals_["info"]
        row = {key: info.get(key) for key in (
            "seed", "floor", "step", "termination_reason", "is_success",
            "boss_reached", "boss_defeated",
        )}
        row.update(timesteps=self.num_timesteps, steps=info["episode"]["l"],
                   outcome="success" if info.get("is_success", False) else "failure",
                   terminated=not bool(info.get("TimeLimit.truncated", False)),
                   truncated=bool(info.get("TimeLimit.truncated", False)))
        self.episode_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.episode_log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
