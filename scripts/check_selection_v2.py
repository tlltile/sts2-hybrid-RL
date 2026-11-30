"""Fresh-process frozen-checkpoint regressions; no training or artifact writes."""
import json
from pathlib import Path

import numpy as np
import sts2_env.powers  # Match normal simulator registration, without parity-test imports.

from scripts.train_full_run import make_env
from sts2_env.gym_env.observation_v2 import SelectionObservationV2, selection_context


def main():
    import torch
    from sb3_contrib import MaskablePPO
    torch.set_num_threads(1)
    model=MaskablePPO.load("output/ironclad_a0_sparse_100k/final_model.zip",device="cpu")
    prompts=[]
    for seed in (10005,10036,10069,10097):
        env=make_env()();obs,_=env.reset(seed=seed)
        for step in range(500):
            choice,source=selection_context(env.unwrapped._mgr)
            if choice is not None and choice.is_multi:break
            action,_=model.predict(obs,action_masks=env.action_masks(),deterministic=True)
            obs,_,terminated,truncated,_=env.step(int(action))
            assert not terminated and not truncated
        else:raise AssertionError("Expected selection was not reached")
        v2=SelectionObservationV2(env);before=v2.encode(obs.copy())
        index=next(i for i in range(choice.num_options) if choice.can_toggle(i))
        after,*_=v2.step(index+1)
        legacy_equal=np.array_equal(before["legacy"],after["legacy"])
        selected_changed=before["selection_candidates"][index,3] != after["selection_candidates"][index,3]
        header_changed=not np.array_equal(before["selection_header"],after["selection_header"])
        completion=[]
        while not choice.can_confirm():
            i=next(i for i in range(choice.num_options) if i not in choice.selected_indices and choice.can_toggle(i))
            assert v2.action_masks()[i+1];v2.step(i+1);completion.append(i+1)
        assert v2.action_masks()[0];v2.step(0);completion.append(0)
        cleared=selection_context(env.unwrapped._mgr)[0] is None
        assert legacy_equal and selected_changed and header_changed and cleared
        prompts.append(dict(seed=seed,purpose=choice.purpose,prompt=choice.prompt,source=source,
                            reached_at=step+1,legacy_equal=legacy_equal,selected_changed=bool(selected_changed),
                            header_changed=header_changed,completion_actions_after_first_toggle=completion,cleared=cleared))
        v2.close()
    checkpoints=[]
    for directory,expected in [("ironclad_a0_smoke",(123,6)),("ironclad_a0_sparse_100k",(194,7))]:
        path=Path("output")/directory/"final_model.zip"
        if not path.exists():continue
        model=MaskablePPO.load(path,device="cpu");env=make_env()();obs,_=env.reset(seed=10000)
        for steps in range(1,2001):
            action,_=model.predict(obs,action_masks=env.action_masks(),deterministic=True)
            obs,_,terminated,truncated,info=env.step(int(action))
            if terminated or truncated:break
        assert (steps,info["floor"])==expected and obs.shape==(237,)
        checkpoints.append(dict(directory=directory,steps=steps,floor=info["floor"]))
        env.close()
    print(json.dumps(dict(prompts=prompts,v1_checkpoints=checkpoints)))


if __name__=="__main__":main()
