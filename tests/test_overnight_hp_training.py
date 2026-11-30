"""Unattended orchestration tests: no production training is launched."""
import json
from pathlib import Path
import sys

import pytest

import scripts.overnight_hp_training as overnight
from scripts.hp_overnight_artifacts import ArtifactError, ArtifactVerifier


class Clock:
    def __init__(self):self.value=0.0
    def __call__(self):return self.value


class Verifier:
    def __init__(self,root,complete=None,partial=None):
        self.root=root
        self.complete=set(complete if complete is not None else [("control",1),("curriculum",1),("control",2)])
        self.partial=partial
    def verify_run(self,arm,seed):
        if (arm,seed)==self.partial:raise ArtifactError("Existing partial/incompatible run; refusing resume")
        if (arm,seed) not in self.complete:return None
        return dict(arm=arm,seed=seed,final_sha256="fixed",directory=str(self.root/f"{arm}_seed{seed}"),
                    final_timesteps=200704,additional_timesteps=100352)
    def assert_source_unchanged(self):pass


@pytest.fixture
def factory(tmp_path,monkeypatch):
    root=tmp_path/"project with spaces";root.mkdir()
    monkeypatch.setattr(overnight,"code_fingerprint",lambda root:{"scripts/hp_multiseed_report.py":"fixed","scripts/elite_boss_readiness.py":"fixed"})
    import os
    monkeypatch.setattr(overnight,"configure_environment",lambda root:dict(os.environ))
    created=[]
    def make(**kwargs):
        verifier=kwargs.pop("verifier",Verifier(root))
        pipe=overnight.Pipeline(root,root/"output/logs",verifier=verifier,
            activity_check=kwargs.pop("activity_check",lambda:None),**kwargs)
        pipe.compare=lambda verified:True
        pipe.diagnostics=lambda verified:True
        created.append(pipe)
        return pipe
    return root,make


def guard(events):
    class Guard:
        def __enter__(self):events.append("prevent");return self
        def __exit__(self,*exc):events.append("restore")
    return Guard


def test_skip_completed_control2_and_exact_remaining_order(factory):
    root,make=factory;clock=Clock();events=[];calls=[]
    verifier=Verifier(root)
    def execute(argv,log):
        arm=argv[argv.index("--arm")+1];seed=int(argv[argv.index("--seed")+1])
        calls.append((arm,seed));clock.value+=10;verifier.complete.add((arm,seed));log.write_text("fixture child completed")
        assert argv[argv.index("--source")+1]==overnight.SOURCE
        assert argv[argv.index("--total-timesteps")+1]=="100000"
        assert argv[argv.index("--eval-freq")+1]==argv[argv.index("--checkpoint-freq")+1]=="25000"
        assert argv[argv.index("--validation-seeds")+1]=="20"
        assert argv[argv.index("--eval-workers")+1]=="4"
        assert argv[argv.index("--eval-inference")+1]=="scalar"
        return 0
    pipe=make(execute=True,clock=clock,verifier=verifier,executor=execute,sleep_factory=guard(events))
    assert pipe.run()==0
    assert calls==[("curriculum",2),("control",3),("curriculum",3)]
    assert pipe.state["state"]=="completed" and events==["prevent","restore"]
    assert all(t["exit_code"]==0 for t in pipe.state["tasks"])
    assert all(pipe.state["tasks"][i]["seconds"]==10 for i in range(3))
    # Restart: all six completed runs are skipped, without another child.
    again=make(execute=True,verifier=verifier,executor=lambda *args:pytest.fail("Repeated completed experiment"),sleep_factory=guard(events))
    assert again.run()==0 and again.state["tasks"]==[]


def test_dry_run_never_executes_or_prevents_sleep(factory):
    _,make=factory
    pipe=make(execute=False,executor=lambda *args:pytest.fail("Dry-run executed child"),
              sleep_factory=lambda:pytest.fail("Dry-run changed sleep state"))
    assert pipe.run()==0 and pipe.state["state"]=="dry_run_verified"
    plan=json.loads((pipe.session/"plan.json").read_text())
    assert next(p for p in plan["training"] if p["arm"]=="control" and p["seed"]==2)["skip_verified"]
    with pytest.raises(overnight.PipelineError,match="Dry-run"):
        pipe.task("forbidden",[sys.executable,"-c","pass"])


@pytest.mark.parametrize("failure",["partial","child","missing_output","activity","interrupt"])
def test_failures_stop_future_work_and_restore_sleep(factory,failure):
    root,make=factory;events=[];calls=[]
    verifier=Verifier(root,partial=("curriculum",2) if failure=="partial" else None)
    def execute(argv,log):
        calls.append(argv)
        if failure=="interrupt":raise KeyboardInterrupt()
        if failure=="child":return 7
        return 0  # Deliberately no completion artifacts.
    def activity():
        if failure=="activity":raise overnight.PipelineError("Existing external trainer")
    pipe=make(execute=True,verifier=verifier,executor=execute,activity_check=activity,sleep_factory=guard(events))
    assert pipe.run() in (1,130)
    assert pipe.state["state"]=="failed" and events==["prevent","restore"]
    assert len(calls)==(0 if failure in ("partial","activity") else 1)
    if failure=="child":assert pipe.state["tasks"][0]["exit_code"]==7


def test_deadline_allows_current_run_to_finish_but_no_new_run(factory):
    root,make=factory;clock=Clock();events=[];calls=[];verifier=Verifier(root)
    def execute(argv,log):
        calls.append(argv);clock.value=8*3600+1;verifier.complete.add(("curriculum",2));return 0
    pipe=make(execute=True,clock=clock,verifier=verifier,executor=execute,sleep_factory=guard(events))
    assert pipe.run()==0 and pipe.state["state"]=="deadline_reached"
    assert len(calls)==1 and ("curriculum",2) in verifier.complete
    assert pipe.state["deferred_task"]=="train_control_seed3" and events[-1]=="restore"


def test_deadline_is_rechecked_after_slow_preflight(factory):
    _,make=factory;clock=Clock()
    def activity():clock.value=28801
    pipe=make(execute=True,clock=clock,executor=lambda *args:pytest.fail("Late subprocess"),activity_check=activity)
    assert pipe.task("late",[sys.executable,"-c","pass"]) is False


def test_sleep_api_restores_previous_state_even_on_exception():
    calls=[]
    def api(flags):calls.append(flags);return 0x80000000
    with pytest.raises(RuntimeError):
        with overnight.SleepPrevention(api):raise RuntimeError("fixture failure")
    assert calls==[0x80000001,0x80000000]
    with pytest.raises(overnight.PipelineError,match="prevent"):
        with overnight.SleepPrevention(lambda flags:0):pass


def test_lock_is_exclusive_and_recoverable_without_deleting_file(tmp_path):
    path=tmp_path/"lock"
    with pytest.raises(RuntimeError):
        with overnight.PipelineLock(path):
            with pytest.raises(overnight.PipelineError):
                with overnight.PipelineLock(path):pass
            raise RuntimeError("crash-like cleanup")
    assert path.exists()
    with overnight.PipelineLock(path):pass


def test_real_short_child_logs_paths_exit_code_and_verification(factory,tmp_path):
    _,make=factory
    pipe=make(execute=True)
    result=tmp_path/"result with spaces.json"
    code="import json,pathlib,sys; pathlib.Path(sys.argv[1]).write_text(json.dumps({'done':True})); print('short fixture child'); print('stderr fixture',file=sys.stderr)"
    assert pipe.task("fixture_success",[sys.executable,"-B","-c",code,str(result)],lambda:result.exists())
    log=Path(pipe.state["tasks"][0]["log"]).read_text()
    assert "short fixture child" in log and "stderr fixture" in log
    assert pipe.state["tasks"][0]["exit_code"]==0
    with pytest.raises(overnight.PipelineError,match="exited 9"):
        pipe.task("fixture_failure",[sys.executable,"-B","-c","raise SystemExit(9)"])
    assert pipe.state["tasks"][1]["exit_code"]==9


def test_exit_zero_without_verification_marker_is_failure(factory):
    _,make=factory
    pipe=make(execute=True,executor=lambda argv,log:0)
    with pytest.raises(overnight.PipelineError,match="artifacts"):
        pipe.task("missing",["fixture"],lambda:False)


def test_deadline_after_logging_still_cannot_create_a_child(factory,tmp_path):
    _,make=factory;clock=Clock();pipe=make(execute=True,clock=clock)
    original_event=pipe.event
    def event(message,**fields):
        original_event(message,**fields)
        if message=="starting subprocess":clock.value=28801
    pipe.event=event
    marker=tmp_path/"must_not_exist"
    assert not pipe.task("late_spawn",[sys.executable,"-c","raise RuntimeError('must not run')"])
    assert pipe.state["tasks"][0]["state"]=="deferred"


def test_partial_cache_and_modified_report_fail_closed(factory,tmp_path):
    _,make=factory;pipe=make()
    partial=tmp_path/"partial";partial.mkdir()
    with pytest.raises(ArtifactError):pipe.report_cache(partial,[])
    doc=tmp_path/"report.md";doc.write_text("original")
    import hashlib
    (partial/"report.json").write_text(json.dumps(dict(inputs=[],assessment_used=False,report_path=str(doc),
        report_sha256=hashlib.sha256(doc.read_bytes()).hexdigest())))
    assert pipe.report_cache(partial,[])
    doc.write_text("manual edit")
    with pytest.raises(ArtifactError,match="report cache"):pipe.report_cache(partial,[])


def test_real_verifier_rejects_partial_directory_before_loading_models(tmp_path):
    run=tmp_path/overnight.EXPERIMENT/"curriculum_seed2";run.mkdir(parents=True)
    (run/"config.json").write_text("{}")
    verifier=object.__new__(ArtifactVerifier);verifier.root=tmp_path
    with pytest.raises(ArtifactError,match="completion.json"):verifier.verify_run("curriculum",2)


def test_multiseed_sd_uses_training_seeds_and_requires_three():
    from scripts.hp_multiseed_report import stats
    result=stats([0.8,0.9,1.0])
    assert result["mean"]==pytest.approx(0.9) and result["sample_sd"]==pytest.approx(0.1)
    with pytest.raises(ArtifactError):stats([0.8,0.9])


def test_report_writer_does_not_replace_different_existing_report(tmp_path):
    from scripts.hp_multiseed_report import write_report
    path=tmp_path/"existing.md"
    write_report(path,"original");write_report(path,"original")
    with pytest.raises(ArtifactError):write_report(path,"different")
    assert path.read_text()=="original"


def test_environment_configuration_handles_spaces_without_shell_interpolation(tmp_path,monkeypatch):
    root=tmp_path/"path with spaces"
    import os
    for name in ("PYTHONPATH","PYTHONDONTWRITEBYTECODE","OMP_NUM_THREADS","MKL_NUM_THREADS","PYTHONUNBUFFERED","PYTHONIOENCODING"):
        monkeypatch.setenv(name,os.environ.get(name,""))
    monkeypatch.setattr(sys,"path",list(sys.path))
    env=overnight.configure_environment(root)
    assert env["OMP_NUM_THREADS"]==env["MKL_NUM_THREADS"]=="1"
    assert env["PYTHONPATH"].split(os.pathsep)==[str(root),str(root/".venv/Lib/site-packages")]
    command=overnight.training_command(root,"curriculum",2)
    assert command[0].startswith(str(root)) and "--execute" not in command


def test_stage_b_commands_are_final_only_and_follow_six_completed_runs(factory):
    root,make=factory;verifier=Verifier(root,complete=overnight.ALL_RUNS)
    pipe=make(execute=True,verifier=verifier)
    pipe.evaluation_cache=lambda *args:False;pipe.report_cache=lambda *args:False
    commands=[]
    pipe.task=lambda name,argv,verify=None:commands.append((name,argv)) or True
    assert overnight.Pipeline.compare(pipe,pipe.verify_all())
    assert len(commands)==7
    for name,argv in commands[:6]:
        assert name.startswith("evaluate_")
        assert argv[argv.index("--candidates")+1]=="final"
        assert argv[argv.index("--validation-seeds")+1]=="20"
        assert argv[argv.index("--eval-workers")+1]=="4"
        assert "assessment" not in argv
    assert commands[-1][0]=="report_hp_multiseed"


def test_stage_c_uses_existing_frozen_tooling_and_never_training(factory):
    root,make=factory;verifier=Verifier(root,complete=overnight.ALL_RUNS)
    verified=verifier.verify_run
    baseline=root/overnight.SOURCE/"final_model.zip";baseline.parent.mkdir(parents=True);baseline.write_bytes(b"fixture")
    for arm,seed in overnight.ALL_RUNS:
        path=Path(verified(arm,seed)["directory"])/"final_model.zip";path.parent.mkdir(parents=True);path.write_bytes(b"fixture")
    pipe=make(execute=True,verifier=verifier);pipe.report_cache=lambda *args:False
    commands=[];pipe.task=lambda name,argv,verify=None:commands.append((name,argv)) or True
    assert overnight.Pipeline.diagnostics(pipe,pipe.verify_all())
    assert len(commands)==8 and commands[-1][0]=="report_elite_boss"
    assert all("train_combat_hp.py" not in " ".join(argv) for _,argv in commands)
    assert all("400000" not in argv and "--panel" not in argv for _,argv in commands)
    from scripts.elite_boss_readiness import DIAGNOSTIC_SEEDS
    assert set(DIAGNOSTIC_SEEDS).isdisjoint(range(300000,300020))
    assert set(DIAGNOSTIC_SEEDS).isdisjoint(range(400000,400100))


def test_multiseed_report_smoke_with_synthetic_full_panels(tmp_path,monkeypatch):
    """Exercise aggregation/output only; these fixture policies are not models."""
    import scripts.hp_multiseed_report as report_module
    from sts2_env.gym_env.combat_generalization import summarize
    from sts2_env.gym_env.run_native_combat import HALLWAY_SCENARIOS
    from sts2_env.gym_env.hp_curriculum import source_hashes
    from scripts.hp_overnight_artifacts import sha256
    monkeypatch.setattr(report_module,"verify_pair",lambda *args:dict(matched=True))
    experiment=tmp_path/"experiment";entries=[]
    for seed in (1,2,3):
        for arm in ("control","curriculum"):
            run=experiment/f"{arm}_seed{seed}";run.mkdir(parents=True)
            checkpoint=run/"final_model.zip";checkpoint.write_bytes((arm+str(seed)).encode())
            evaluation=tmp_path/"evaluations"/run.name;evaluation.mkdir(parents=True)
            rows=[]
            for hp in (80,60,40):
                for scenario in HALLWAY_SCENARIOS:
                    for sid in range(300000,300020):
                        win=sid-300000 < (10+seed+(2 if arm=="curriculum" else 0))
                        loss=10 if win else hp
                        rows.append(dict(seed=sid,run_seed=sid+1,starting_hp=hp,scenario=scenario.scenario_id,
                            encounter_type="hallway",win=win,hp_lost=loss,combat_healing=0,final_hp=hp-loss,
                            final_run_hp=hp-loss,turns=4,decisions=12,timeout=False,reason="combat_victory" if win else "death"))
            final=dict(seeds=list(range(300000,300020)),workers=4,inference="scalar",episodes=rows,
                by_type_hp=summarize(rows,("encounter_type","starting_hp")),macro_win_rate=sum(r["win"] for r in rows)/960)
            (evaluation/"final.json").write_text(json.dumps(final))
            digest=sha256(checkpoint)
            (evaluation/"selection.json").write_text(json.dumps(dict(candidate_protocol="final",assessment_used=False,
                source_unchanged=True,source_sha256=source_hashes(run),candidates=[dict(checkpoint_sha256=digest)])))
            entries.append(dict(arm=arm,seed=seed,evaluation=str(evaluation),checkpoint_sha256=digest))
    index=tmp_path/"index.json";index.write_text(json.dumps(dict(experiment=str(experiment),runs=entries)))
    report=tmp_path/"fixture_report.md";output=tmp_path/"summary"
    report_module.generate(index,output,report)
    result=json.loads((output/"report.json").read_text())
    assert len(result["per_seed"])==18 and result["assessment_used"] is False
    assert result["paired_macro"]["mean"]==pytest.approx(10)
    assert result["paired_macro"]["sample_sd"]==pytest.approx(0,abs=1e-10)
    assert "sample SD" in report.read_text(encoding="utf-8") and "400000" in report.read_text(encoding="utf-8")


def test_external_training_inventory_catches_scripts_modules_and_permission_errors(monkeypatch):
    import os
    from types import SimpleNamespace
    if os.name!="nt":pytest.skip("Windows process inventory")
    for command in ('python -B "C:/project with spaces/scripts/train_combat_hp.py"',
                    'python -m scripts.train_combat_hp'):
        monkeypatch.setattr(overnight.subprocess,"run",lambda *args,**kwargs:SimpleNamespace(
            returncode=0,stdout=json.dumps([dict(ProcessId=123,CommandLine=command)]),stderr=""))
        with pytest.raises(overnight.PipelineError,match="parallel training"):overnight.ensure_no_external_training()
    monkeypatch.setattr(overnight.subprocess,"run",lambda *args,**kwargs:SimpleNamespace(returncode=1,stdout="",stderr="Access denied"))
    with pytest.raises(overnight.PipelineError,match="Cannot inspect"):overnight.ensure_no_external_training()


def test_readiness_cache_requires_complete_unique_cases_and_matching_metrics(tmp_path):
    from scripts.elite_boss_readiness import verify_diagnostic_report,DIAGNOSTIC_HP,DIAGNOSTIC_SEEDS
    from scripts.hp_overnight_artifacts import sha256
    from sts2_env.gym_env.combat_generalization import SCENARIOS,summarize
    checkpoint=tmp_path/"fixture.zip";checkpoint.write_bytes(b"fixture")
    rows=[dict(seed=seed,starting_hp=hp,scenario=s.scenario_id,encounter_type=s.group,
        win=False,timeout=False,hp_lost=hp,final_hp=0,final_run_hp=0,combat_healing=0,turns=3,decisions=10,reason="death")
        for seed in DIAGNOSTIC_SEEDS for hp in DIAGNOSTIC_HP for s in SCENARIOS if s.group in ("elite","boss")]
    report=dict(seeds=list(DIAGNOSTIC_SEEDS),hp_levels=list(DIAGNOSTIC_HP),episodes=rows,
        checkpoint_sha256=sha256(checkpoint),action_mask_failures=0,source_unchanged=True,assessment_used=False,coverage={},
        by_type_hp=summarize(rows,("encounter_type","starting_hp")),
        by_encounter_hp=summarize(rows,("encounter_type","scenario","starting_hp")))
    verify_diagnostic_report(report,checkpoint)
    with pytest.raises(ArtifactError):verify_diagnostic_report(dict(report,episodes=rows[:-1]+rows[:1]),checkpoint)
    with pytest.raises(ArtifactError):verify_diagnostic_report(dict(report,by_type_hp=[]),checkpoint)
