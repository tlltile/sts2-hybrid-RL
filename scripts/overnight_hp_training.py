"""Fail-closed overnight HP replication pipeline. Default is verified dry-run.

Only --execute launches work. No partial training run is resumed or overwritten.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import ctypes
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
import uuid

EXPERIMENT="output/hp_matched_v1_20261030"
SOURCE="output/combat_hallway_100k_seed0_29259_11153"
ALL_RUNS=tuple((arm,seed) for seed in (1,2,3) for arm in ("control","curriculum"))
TRAIN_ORDER=(("control",1),("curriculum",1),("control",2),("curriculum",2),("control",3),("curriculum",3))
SCRIPT_FILES=("train_combat_hp.py","revalidate_hp_checkpoints.py","overnight_hp_training.py",
              "hp_overnight_artifacts.py","hp_multiseed_report.py","elite_boss_readiness.py","compare_hp_runs.py")


class PipelineError(RuntimeError): pass
class InterruptedAfterChild(PipelineError): pass
class StartDeadlineReached(PipelineError): pass


def utc_now(): return datetime.now(timezone.utc).isoformat()


def atomic_json(path,value):
    path=Path(path)
    temporary=path.with_name(path.name+".tmp")
    with temporary.open("w",encoding="utf-8") as stream: json.dump(value,stream,indent=2)
    os.replace(temporary,path)


def configure_environment(root):
    paths=[str(root),str(root/".venv/Lib/site-packages")]
    for path in reversed(paths):
        if path not in sys.path: sys.path.insert(0,path)
    os.environ.update(PYTHONPATH=os.pathsep.join(paths),PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONUNBUFFERED="1",PYTHONIOENCODING="utf-8")
    return dict(os.environ)


def code_fingerprint(root):
    paths=list((root/"sts2_env").rglob("*.py"))+[root/"scripts"/name for name in SCRIPT_FILES]
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def cache_key(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()[:20]


class PipelineLock:
    """OS file lock; a stale pathname is harmless after process exit/crash."""
    def __init__(self,path): self.path=Path(path);self.stream=None
    def __enter__(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.stream=self.path.open("a+b")
        try:
            self.stream.seek(0,2)
            if self.stream.tell()==0: self.stream.write(b"0");self.stream.flush()
            self.stream.seek(0)
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            self.stream.close();self.stream=None
            raise PipelineError("Another overnight runner holds the lock; no work started") from exc
        return self
    def __exit__(self,*exc):
        if self.stream is not None:
            try:
                self.stream.seek(0)
                if os.name=="nt":
                    import msvcrt
                    msvcrt.locking(self.stream.fileno(),msvcrt.LK_UNLCK,1)
                else:
                    import fcntl
                    fcntl.flock(self.stream.fileno(),fcntl.LOCK_UN)
            finally:self.stream.close();self.stream=None


class SleepPrevention:
    """Thread-local Windows idle-sleep prevention; never changes a power plan."""
    def __init__(self,api=None): self.api=api;self.previous=None
    def __enter__(self):
        if self.api is None:
            if os.name!="nt": raise PipelineError("Actual overnight execution requires Windows sleep-prevention support")
            self.api=ctypes.WinDLL("kernel32",use_last_error=True).SetThreadExecutionState
            self.api.argtypes=[ctypes.c_uint];self.api.restype=ctypes.c_uint
        self.previous=self.api(0x80000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED; display may sleep.
        if not self.previous: raise PipelineError("Could not prevent automatic sleep; no work started")
        return self
    def __exit__(self,*exc):
        if self.previous is not None:
            if not self.api(self.previous): raise PipelineError("Failed to restore previous thread sleep state")
            self.previous=None


def ensure_no_external_training():
    if os.name!="nt": raise PipelineError("Cannot verify Windows process inventory")
    command="[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new(); Get-CimInstance Win32_Process -Filter \"Name='python.exe' OR Name='pythonw.exe'\" | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"
    result=subprocess.run(["powershell.exe","-NoProfile","-NonInteractive","-Command",command],
        capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode: raise PipelineError("Cannot inspect other Python training processes: "+result.stderr.strip())
    try: processes=json.loads(result.stdout or "[]")
    except ValueError as exc: raise PipelineError("Unparseable process inventory") from exc
    if isinstance(processes,dict): processes=[processes]
    for process in processes:
        text=process.get("CommandLine") or ""
        if not text:raise PipelineError(f"Cannot inspect Python process PID {process['ProcessId']}; refusing ambiguous concurrency")
        if re.search(r"(?:train_combat_hp|train_combat|train_full_run)(?:\.py)?(?:[\s\"]|$)",text,re.I):
            raise PipelineError(f"Existing STS2 trainer PID {process['ProcessId']}; refusing parallel training")


def training_command(root,arm,seed):
    return [str(root/".python-runtime/cpython-3.12.13-windows-x86_64-none/python.exe"),"-B",
        str(root/"scripts/train_combat_hp.py"),"--source",SOURCE,"--arm",arm,"--seed",str(seed),
        "--total-timesteps","100000","--n-envs","4","--n-steps","512","--batch-size","256","--n-epochs","10",
        "--eval-freq","25000","--checkpoint-freq","25000","--validation-seeds","20","--eval-workers","4",
        "--eval-inference","scalar","--max-decisions","2000","--max-combat-turns","200",
        "--output-dir",str(root/EXPERIMENT/f"{arm}_seed{seed}")]


class Pipeline:
    def __init__(self,root,log_root,*,execute=False,hours=8,clock=time.monotonic,
                 verifier=None,executor=None,activity_check=ensure_no_external_training,sleep_factory=SleepPrevention):
        self.root=Path(root).resolve();self.log_root=Path(log_root).resolve()
        self.execute=execute;self.clock=clock;self.deadline=clock()+hours*3600
        self.verifier=verifier;self.executor=executor;self.activity_check=activity_check;self.sleep_factory=sleep_factory
        self.environment=configure_environment(self.root)
        self.python=str(self.root/".python-runtime/cpython-3.12.13-windows-x86_64-none/python.exe")
        session_id=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:8]
        self.session=self.log_root/"sessions"/session_id
        self.session.mkdir(parents=True,exist_ok=False)
        self.cache=self.log_root/"cache";self.cache.mkdir(parents=True,exist_ok=True)
        deadline_wall=datetime.now(timezone.utc)+timedelta(hours=hours)
        self.state=dict(state="starting",execute=execute,started_utc=utc_now(),deadline_utc=deadline_wall.isoformat(),
            session=str(self.session),tasks=[],verified_runs={},assessment_used=False)
        try:
            from zoneinfo import ZoneInfo
            self.state["deadline_new_york"]=deadline_wall.astimezone(ZoneInfo("America/New_York")).isoformat()
        except (ImportError,KeyError): pass
        self.code=code_fingerprint(self.root)
        atomic_json(self.session/"code_manifest.json",self.code)
        atomic_json(self.log_root/"latest.json",dict(session=str(self.session),status=str(self.session/"status.json")))
        self._active=False
        self.save()

    def save(self): atomic_json(self.session/"status.json",self.state)

    def event(self,message,**fields):
        value=dict(timestamp_utc=utc_now(),message=message,**fields)
        line=json.dumps(value,ensure_ascii=False)
        with (self.session/"overall.log").open("a",encoding="utf-8") as stream:stream.write(line+"\n")
        print(line,flush=True)
        self.save()

    def verify_all(self):
        result={}
        for arm,seed in ALL_RUNS:
            value=self.verifier.verify_run(arm,seed)
            if value is not None:
                result[arm,seed]=value
                self.state["verified_runs"][f"{arm}_seed{seed}"]=value
        self.save();return result

    def _child(self,argv,log_path):
        flags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name=="nt" else 0
        with log_path.open("x",encoding="utf-8") as stream:
            stream.write(json.dumps(dict(started_utc=utc_now(),argv=argv))+"\n");stream.flush()
            if self.clock()>=self.deadline:raise StartDeadlineReached("Deadline reached immediately before process creation")
            process=subprocess.Popen(argv,cwd=str(self.root),env=self.environment,stdout=stream,stderr=subprocess.STDOUT,
                                     creationflags=flags)
            self.state["active_pid"]=process.pid;self.save()
            try:
                while True:
                    try:return process.wait(timeout=30)
                    except subprocess.TimeoutExpired:self.event("child still running",pid=process.pid,log=str(log_path))
            except KeyboardInterrupt:
                self.event("Interrupted: waiting for the active child to finish/save; no further work will start",pid=process.pid)
                code=process.wait()
                self.state["interrupted_child_exit_code"]=code
                raise InterruptedAfterChild("Stopped by user after active child finished")
            finally:self.state.pop("active_pid",None);self.save()

    def task(self,name,argv,verify=None):
        if not self.execute:raise PipelineError("Dry-run cannot launch subprocess work")
        if self.clock()>=self.deadline:
            self.state.update(state="deadline_reached",deferred_task=name);self.event("Start deadline reached; task deferred",task=name);return False
        self.activity_check()
        if code_fingerprint(self.root)!=self.code: raise PipelineError("Project code changed during the session; stopping")
        self.verifier.assert_source_unchanged()
        if self.clock()>=self.deadline:
            self.state.update(state="deadline_reached",deferred_task=name);self.event("Deadline reached during preflight; task deferred",task=name);return False
        if self._active: raise PipelineError("Sequential execution invariant violated")
        log_path=self.session/f"{len(self.state['tasks']):02d}_{name}.log"
        entry=dict(task=name,state="running",argv=argv,command_line=subprocess.list2cmdline(argv),
                   started_utc=utc_now(),log=str(log_path),exit_code=None)
        self.state["tasks"].append(entry);self._active=True;start=self.clock()
        self.event("starting subprocess",**entry)
        try:
            code=(self.executor or self._child)(argv,log_path)
            entry.update(exit_code=code,ended_utc=utc_now(),seconds=self.clock()-start)
            if code!=0: raise PipelineError(f"{name} exited {code}; see {log_path}")
            if verify is not None and verify() is False:raise PipelineError(f"{name}: expected completion artifacts were not produced")
            self.verifier.assert_source_unchanged()
            entry["state"]="completed";self.event("subprocess completed and verified",task=name,exit_code=code)
            return True
        except StartDeadlineReached:
            entry.update(state="deferred",ended_utc=utc_now(),seconds=self.clock()-start)
            self.state.update(state="deadline_reached",deferred_task=name)
            self.event("Deadline reached before process creation; no subprocess started",task=name)
            return False
        except BaseException:
            entry.update(state="failed",ended_utc=utc_now(),seconds=self.clock()-start)
            self.save();raise
        finally:self._active=False

    def train(self,verified):
        for arm,seed in TRAIN_ORDER:
            name=f"{arm}_seed{seed}"
            if (arm,seed) in verified:
                self.event("skip verified completed training",run=name)
                continue
            # Recheck immediately before launch; never overwrite/resume a directory.
            existing=self.verifier.verify_run(arm,seed)
            if existing is not None:
                verified[arm,seed]=existing;self.event("skip newly completed verified training",run=name);continue
            def verify(arm=arm,seed=seed):
                result=self.verifier.verify_run(arm,seed)
                if result is None:raise PipelineError("Child exited without a completed run")
                verified[arm,seed]=result
                self.state["verified_runs"][f"{arm}_seed{seed}"]=result
            if not self.task("train_"+name,training_command(self.root,arm,seed),verify):return False
        return True

    def evaluation_cache(self,path,run):
        from scripts.hp_overnight_artifacts import ArtifactError,read_json
        from scripts.compare_hp_runs import verify_evaluation
        from sts2_env.gym_env.hp_curriculum import source_hashes
        if not path.exists():return False
        selection=read_json(path/"selection.json")
        if selection.get("candidate_protocol")!="final" or selection.get("source_unchanged") is not True or selection.get("assessment_used") is not False:
            raise ArtifactError(f"Incomplete/incompatible evaluation cache: {path}")
        if len(selection["candidates"])!=1 or selection["candidates"][0]["checkpoint_sha256"]!=run["final_sha256"] or source_hashes(Path(run["directory"]))!=selection["source_sha256"]:
            raise ArtifactError(f"Stale evaluation cache: {path}")
        verify_evaluation(read_json(path/"final.json"))
        if not (path/"final.monitor.csv").is_file():raise ArtifactError(f"Missing evaluation Monitor: {path}")
        return True

    def report_cache(self,path,inputs):
        from scripts.hp_overnight_artifacts import ArtifactError,read_json,sha256
        if not path.exists():return False
        report=read_json(path/"report.json")
        if report.get("inputs")!=inputs or report.get("assessment_used") is not False or sha256(report["report_path"])!=report["report_sha256"]:
            raise ArtifactError(f"Stale/incomplete report cache: {path}")
        return True

    def compare(self,verified):
        runs=[]
        evaluation_code={k:v for k,v in self.code.items() if k.startswith("sts2_env") or k.endswith("revalidate_hp_checkpoints.py")}
        for arm,seed in ALL_RUNS:
            info=verified[arm,seed];name=f"{arm}_seed{seed}"
            path=self.cache/"hp_validation"/(name+"_"+cache_key([info["final_sha256"],evaluation_code]))
            if self.evaluation_cache(path,info):self.event("skip verified frozen evaluation",run=name)
            else:
                command=[self.python,"-B",str(self.root/"scripts/revalidate_hp_checkpoints.py"),"--run-dir",info["directory"],
                    "--output",str(path),"--candidates","final","--validation-seeds","20","--eval-workers","4"]
                if not self.task("evaluate_"+name,command,lambda:self.evaluation_cache(path,info)):return False
            runs.append(dict(arm=arm,seed=seed,evaluation=str(path),checkpoint_sha256=info["final_sha256"]))
        index=self.session/"hp_evaluation_index.json"
        atomic_json(index,dict(experiment=str(self.root/EXPERIMENT),runs=runs))
        path=self.cache/("hp_comparison_"+cache_key([runs,self.code["scripts/hp_multiseed_report.py"]]))
        if not self.report_cache(path,runs):
            command=[self.python,"-B",str(self.root/"scripts/hp_multiseed_report.py"),"--index",str(index),"--output",str(path),
                "--report",str(self.root/"docs/hp_multiseed_comparison.md")]
            if not self.task("report_hp_multiseed",command,lambda:self.report_cache(path,runs)):return False
        self.state["hp_report"]=str(self.root/"docs/hp_multiseed_comparison.md");self.save();return True

    def diagnostics(self,verified):
        from scripts.hp_overnight_artifacts import ArtifactError,read_json,sha256
        from scripts.elite_boss_readiness import DIAGNOSTIC_SEEDS,DIAGNOSTIC_HP,verify_diagnostic_report
        models=[("original_100k",self.root/SOURCE/"final_model.zip")]
        models += [(f"{a}_seed{s}",Path(verified[a,s]["directory"])/"final_model.zip") for a,s in ALL_RUNS]
        inputs=[]
        for name,checkpoint in models:
            fingerprint=cache_key([sha256(checkpoint),self.code,list(DIAGNOSTIC_SEEDS),list(DIAGNOSTIC_HP)])
            path=self.cache/"elite_boss"/(name+"_"+fingerprint)
            def verify(path=path,checkpoint=checkpoint):
                report=read_json(path/"report.json")
                verify_diagnostic_report(report,checkpoint)
            if path.exists():verify();self.event("skip verified readiness diagnostics",model=name)
            else:
                command=[self.python,"-B",str(self.root/"scripts/elite_boss_readiness.py"),"--checkpoint",str(checkpoint),
                         "--output",str(path),"--training-root",str(self.root/"output")]
                try:
                    if not self.task("readiness_"+name,command,verify):return False
                except Exception as exc:
                    from scripts.hp_multiseed_report import write_report
                    report_path=self.root/"docs/elite_boss_readiness.md"
                    limitation="# Elite/Boss readiness: stopped\n\nExisting diagnostic tooling could not safely complete. No gameplay/training changes were attempted.\n\n"+str(exc)+"\n\nSee session logs: `"+str(self.session)+"`. Assessment was not used.\n"
                    if not report_path.exists():write_report(report_path,limitation)
                    raise
            inputs.append(dict(name=name,checkpoint=str(checkpoint),evaluation=str(path)))
        index=self.session/"elite_boss_index.json";atomic_json(index,dict(models=inputs))
        path=self.cache/("readiness_report_"+cache_key([inputs,self.code["scripts/elite_boss_readiness.py"]]))
        if not self.report_cache(path,inputs):
            command=[self.python,"-B",str(self.root/"scripts/elite_boss_readiness.py"),"--index",str(index),"--output",str(path),
                     "--report",str(self.root/"docs/elite_boss_readiness.md")]
            if not self.task("report_elite_boss",command,lambda:self.report_cache(path,inputs)):return False
        self.state["readiness_report"]=str(self.root/"docs/elite_boss_readiness.md");self.save();return True

    def run(self):
        try:
            with self.sleep_factory() if self.execute else nullcontext():
                if self.verifier is None:
                    from scripts.hp_overnight_artifacts import ArtifactVerifier
                    self.verifier=ArtifactVerifier(self.root)
                self.activity_check()
                verified=self.verify_all()  # Any partial directory aborts before starting a new run.
                plan=[dict(arm=a,seed=s,skip_verified=(a,s) in verified,argv=training_command(self.root,a,s)) for a,s in TRAIN_ORDER]
                atomic_json(self.session/"plan.json",dict(training=plan,stages=["A training","B final comparison","C read-only readiness"],assessment_used=False))
                self.event("preflight complete",verified_completed=[f"{a}_seed{s}" for a,s in verified],
                    remaining=[f"{p['arm']}_seed{p['seed']}" for p in plan if not p["skip_verified"]])
                if not self.execute:
                    self.state["state"]="dry_run_verified";self.event("Dry-run only: no training, evaluation or sleep-prevention started");return 0
                self.state["state"]="stage_a";self.save()
                if not self.train(verified):return 0
                verified=self.verify_all()
                if len(verified)!=6:raise PipelineError("Stage B requires six verified complete runs")
                self.state["state"]="stage_b";self.save()
                if not self.compare(verified):return 0
                self.state["state"]="stage_c";self.save()
                if not self.diagnostics(verified):return 0
                self.verifier.assert_source_unchanged()
                self.state["state"]="completed";self.event("All planned work completed; restoring normal sleep behavior")
                return 0
        except BaseException as exc:
            self.state.update(state="failed",error=str(exc),error_type=type(exc).__name__,traceback=traceback.format_exc())
            self.event("Pipeline stopped; no further work will start",error=str(exc))
            return 130 if isinstance(exc,(KeyboardInterrupt,InterruptedAfterChild)) else 1
        finally:
            self.state["remaining_training"]=[f"{a}_seed{s}" for a,s in ALL_RUNS if f"{a}_seed{s}" not in self.state["verified_runs"]]
            self.state["pipeline_exit_code"]=(130 if self.state.get("error_type") in ("KeyboardInterrupt","InterruptedAfterChild") else 1 if self.state["state"]=="failed" else 0)
            self.state["ended_utc"]=utc_now();self.save()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--execute",action="store_true",help="Explicitly launch the real overnight workflow")
    mode.add_argument("--dry-run",action="store_true",help="Verify artifacts and print/save the plan only (default)")
    parser.add_argument("--log-root",type=Path,default=Path("output/overnight_hp_pipeline"))
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    configure_environment(root)
    log_root=(root/args.log_root).resolve()
    output=(root/"output").resolve()
    if output not in log_root.parents or (root/EXPERIMENT).resolve() in log_root.parents or (root/SOURCE).resolve() in log_root.parents or log_root in ((root/EXPERIMENT).resolve(),(root/SOURCE).resolve()):
        parser.error("Log root must be a separate new subtree under output, outside the experiment/source trees")
    try:
        with PipelineLock(root/"output/.overnight_hp_training.lock"):
            pipeline=Pipeline(root,log_root,execute=args.execute)
            raise SystemExit(pipeline.run())
    except PipelineError as exc:
        print(str(exc),file=sys.stderr);raise SystemExit(1)


if __name__=="__main__":main()
