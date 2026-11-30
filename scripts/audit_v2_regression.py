"""Frozen V1/V2 regression audit. Diagnostic outputs only; no optimizer calls."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class AuditedPolicy:
    def __init__(self, model, env, stream, version):
        self.model,self.env,self.stream,self.version=model,env,stream,version
        self.step=0
        self.previous=None
        self.checked=0
        self.selection_feature_changes=[]

    def predict(self, obs, *, action_masks, deterministic):
        import torch
        from sts2_env.gym_env.observation_v2 import selection_context,HEADER,CARD_TOKENS,MANIFEST
        mgr=self.env.unwrapped._mgr
        choice,source=selection_context(mgr)
        if self.version=="v2":
            assert self.env.observation_space.contains(obs)
            np.testing.assert_array_equal(obs["legacy"],self.env.unwrapped._encode_obs())
            h,c=obs["selection_header"],obs["selection_candidates"]
            if choice is None:
                assert not h.any() and not c.any()
            else:
                n=min(114,choice.num_options)
                assert h[HEADER["active"]] and h[HEADER[f"source_{source}"]]
                assert h[HEADER["can_confirm"]]==choice.can_confirm()
                assert h[HEADER["selected_count"]]==len(choice.selected_indices)
                assert h[HEADER["minimum"]]==choice.min_choices and h[HEADER["maximum"]]==choice.max_choices
                assert h[HEADER["remaining_required"]]==max(0,choice.min_choices-len(choice.selected_indices))
                purpose=choice.purpose if choice.purpose in MANIFEST["purpose_names"] else "unknown"
                assert h[HEADER[f"purpose_{purpose}"]]
                assert not c[n:].any()
                expected=np.zeros(157,dtype=np.int8);expected[0]=choice.can_confirm()
                for i,option in enumerate(choice.options[:114]):
                    assert c[i,0]==1 and c[i,1]==CARD_TOKENS.get(option.card.card_id.name,1)
                    assert c[i,2]==option.card.upgraded and c[i,3]==(i in choice.selected_indices)
                    expected[i+1]=not choice.is_multi or choice.can_toggle(i)
                    assert c[i,4]==expected[i+1]
                    pile=MANIFEST["source_piles"].index(option.source_pile) if option.source_pile in MANIFEST["source_piles"] else 1
                    assert c[i,5]==pile and c[i,6]==option.card.cost and c[i,7]==option.card.star_cost
                np.testing.assert_array_equal(expected,action_masks)
            self.checked+=1
        action,state=self.model.predict(obs,action_masks=action_masks,deterministic=deterministic)
        action=int(action);assert action_masks[action]
        tensor,_=self.model.policy.obs_to_tensor(obs)
        with torch.no_grad():
            distribution=self.model.policy.get_distribution(tensor,action_masks=action_masks)
            probs=distribution.distribution.probs[0].cpu().numpy()
            features=self.model.policy.extract_features(tensor)
            if isinstance(features,tuple):features=features[0]
            features=features[0].cpu().numpy()
        assert np.isfinite(features).all() and np.isfinite(probs).all()
        delta=None
        if choice is not None and self.previous is not None and self.previous[0] is choice:
            if self.previous[1]!=frozenset(choice.selected_indices):
                delta=float(np.linalg.norm(features-self.previous[2]))
                self.selection_feature_changes.append(delta)
        self.previous=(choice,frozenset(choice.selected_indices) if choice else None,features.copy())
        top=np.argsort(probs)[-5:][::-1]
        self.step+=1
        row=dict(step=self.step,phase=mgr.phase,floor=mgr.run_state.total_floor,action=action,
                 entropy=float(distribution.entropy().item()),legal_count=int(np.count_nonzero(action_masks)),
                 selected_probability=float(probs[action]),top=[(int(i),float(probs[i])) for i in top],
                 features_norm=float(np.linalg.norm(features)),selection_feature_delta=delta,
                 choice=None if choice is None else dict(prompt=choice.prompt,purpose=choice.purpose,
                    selected=sorted(choice.selected_indices),can_confirm=choice.can_confirm(),
                    min=choice.min_choices,max=choice.max_choices))
        self.stream.write(json.dumps(row)+"\n")
        return action,state


def paired_state_probe(root):
    """Compare distributions on identical V1 trace states; execute trace actions only."""
    import torch
    from sb3_contrib import MaskablePPO
    from scripts.train_full_run import make_env
    from sts2_env.gym_env.observation_v2 import SelectionObservationV2,selection_context
    torch.set_num_threads(1)
    paths={"v1_final":"output/ironclad_a0_sparse_100k/final_model.zip",
           "v2_final":"output/ironclad_a0_selection_v2_100k/final_model.zip",
           "v2_best":"output/ironclad_a0_selection_v2_100k/best_model/best_model.zip"}
    models={key:MaskablePPO.load(path,device="cpu") for key,path in paths.items()}
    values={key:[] for key in models}
    for seed in range(10000,10010):
        env=make_env()();obs,_=env.reset(seed=seed);wrapper=SelectionObservationV2(env)
        with (root/"v1_final"/f"seed_{seed}.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row=json.loads(line);mgr=env.unwrapped._mgr;choice,_=selection_context(mgr)
                mask=env.action_masks();count=int(np.count_nonzero(mask))
                if mgr.get_combat_state() is not None and choice is None and count>=2:
                    v2=wrapper.encode(obs.copy())
                    for label,model in models.items():
                        tensor,_=model.policy.obs_to_tensor(obs if label=="v1_final" else v2)
                        with torch.no_grad():
                            dist=model.policy.get_distribution(tensor,action_masks=mask)
                            probs=dist.distribution.probs[0].cpu().numpy()
                            entropy=float(dist.entropy().item())
                        values[label].append(dict(seed=seed,step=row["step"],entropy=entropy,
                            normalized_entropy=entropy/np.log(count),max_probability=float(probs.max()),
                            top_action=int(probs.argmax())))
                obs,_,_,_,_=env.step(row["action"])
                assert hashlib.sha256(obs.tobytes()).hexdigest()==row["observation_sha256"]
        wrapper.close()
    result={label:dict(states=len(rows),mean_entropy=float(np.mean([r["entropy"] for r in rows])),
                      normalized_entropy=float(np.mean([r["normalized_entropy"] for r in rows])),
                      mean_max_probability=float(np.mean([r["max_probability"] for r in rows])),
                      above_95_percent=float(np.mean([r["max_probability"]>.95 for r in rows])))
            for label,rows in values.items()}
    with (root/"paired_state_probe.json").open("x",encoding="utf-8") as stream:
        json.dump(dict(summary=result,rows=values),stream,indent=2)
    return result


def main():
    import torch
    from sb3_contrib import MaskablePPO
    from scripts.train_full_run import make_env,evaluate
    from sts2_env.gym_env.episode_trace import trace_episode
    from sts2_env.gym_env.observation_v2 import SCHEMA_HASH
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",required=True)
    parser.add_argument("--trace-episodes",type=int,default=10)
    parser.add_argument("--paired-state-probe",action="store_true",
                        help="Also compare all three policies on the same traced V1 combat states")
    args=parser.parse_args()
    if args.trace_episodes < 10:
        parser.error("This audit requires at least ten paired trace episodes")
    root=Path(args.output_dir)
    # Snapshot every existing output file plus baseline files, before creating ours.
    protected={str(p):sha(p) for source in (Path("output"),Path("docs/baselines")) for p in source.rglob("*") if p.is_file()}
    protected.update({str(p):sha(p) for p in Path("sts2_env").rglob("*.py")})
    protected.update({str(p):sha(p) for p in Path("sts2_env/gym_env/schemas").glob("*.json")})
    root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    runs={"v1_final":("v1",Path("output/ironclad_a0_sparse_100k/final_model.zip")),
          "v2_final":("v2",Path("output/ironclad_a0_selection_v2_100k/final_model.zip")),
          "v2_best":("v2",Path("output/ironclad_a0_selection_v2_100k/best_model/best_model.zip"))}
    metadata={};evaluations={};traces={};tensorboard={}
    try:
        for label,(version,path) in runs.items():
            model=MaskablePPO.load(path,device="cpu")
            env=make_env(observation_version=version)()
            assert model.observation_space==env.observation_space
            if version=="v2":assert model.observation_schema_sha256==SCHEMA_HASH
            metadata[label]=dict(path=str(path),sha256=sha(path),timesteps=model.num_timesteps,
                schema=getattr(model,"observation_schema","v1 (legacy unstamped)"),
                schema_hash=getattr(model,"observation_schema_sha256",None),
                current_schema_hash=SCHEMA_HASH if version=="v2" else None,
                policy_type=type(model.policy).__name__,extractor=type(model.policy.features_extractor).__name__,
                parameters=sum(p.numel() for p in model.policy.parameters()),
                extractor_parameters=sum(p.numel() for p in model.policy.features_extractor.parameters()),
                architecture=str(model.policy),
                config={k:getattr(model,k,None) for k in ["seed","n_envs","n_steps","batch_size","n_epochs","gamma","gae_lambda","ent_coef","learning_rate","target_kl"]})
            with (root/f"{label}_evaluation_stdout.txt").open("x",encoding="utf-8") as stream,redirect_stdout(stream):
                report=evaluate(model,seeds=list(range(10000,10100)),observation_version=version,
                                report_path=root/f"{label}_100.json")
            evaluations[label]={k:report[k] for k in ["clear_rate","average_floor","maximum_floor","average_episode_length"]}
            evaluations[label].update(boss_reached=sum(e["boss_reached"] for e in report["episode_results"]),
                                      timeout_seeds=[e["seed"] for e in report["episode_results"] if e["truncated"]])
            print(label,evaluations[label],flush=True)
            if label!="v2_best":
                trace_root=root/label;trace_root.mkdir()
                seeds=list(range(10000,10000+args.trace_episodes))
                if version=="v2" and 10036 not in seeds:seeds.append(10036)
                summaries=[]
                for seed in seeds:
                    with (trace_root/f"seed_{seed}.jsonl").open("x",encoding="utf-8") as stream, \
                         (trace_root/f"policy_{seed}.jsonl").open("x",encoding="utf-8") as policies:
                        audited=AuditedPolicy(model,env,policies,version)
                        summary=trace_episode(env,audited,seed,stream,include_combat_diagnostics=True)
                    summary["observation_checks"]=audited.checked
                    summary["feature_changes_on_selection"]=audited.selection_feature_changes
                    summaries.append(summary)
                    print(label,seed,summary["floor"],summary["steps"],summary["reason"],flush=True)
                with (trace_root/"summary.json").open("x",encoding="utf-8") as stream:json.dump(summaries,stream,indent=2)
                traces[label]=str(trace_root)
            env.close()
        for label,directory in [("v1","ironclad_a0_sparse_100k"),("v2","ironclad_a0_selection_v2_100k")]:
            data={}
            for log in (Path("output")/directory/"tb_logs").glob("*"):
                accumulator=EventAccumulator(str(log),size_guidance={"scalars":0});accumulator.Reload()
                for tag in accumulator.Tags()["scalars"]:
                    data[tag]=[dict(step=e.step,value=e.value) for e in accumulator.Scalars(tag)]
            tensorboard[label]=data
        if args.paired_state_probe:
            print("paired_state_probe",paired_state_probe(root),flush=True)
    finally:
        assert all(sha(Path(path))==digest for path,digest in protected.items()),"Protected file changed"
        with (root/"preservation.json").open("x",encoding="utf-8") as stream:json.dump(protected,stream,indent=2)
    with (root/"audit.json").open("x",encoding="utf-8") as stream:
        json.dump(dict(metadata=metadata,evaluations=evaluations,traces=traces,tensorboard=tensorboard,
                       protected_files_unchanged=True),stream,indent=2)


if __name__=="__main__":main()
