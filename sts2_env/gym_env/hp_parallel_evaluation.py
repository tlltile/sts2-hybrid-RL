"""Persistent process-isolated HP validation; no training or assessment defaults."""
from __future__ import annotations

import csv
import hashlib
import json
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
from time import perf_counter, time
import traceback

import numpy as np

from sts2_env.gym_env.hp_curriculum import HPHallwayEnv, HP_LEVELS, row_from_info
from sts2_env.gym_env.combat_generalization import summarize
from sts2_env.gym_env.run_native_combat import HALLWAY_SCENARIOS

EVALUATION_VERSION = "hp-validation-process-pool-v1"


def _worker(connection, limits, scenarios):
    env = HPHallwayEnv(scenarios=scenarios, **limits)
    try:
        while True:
            command, payload = connection.recv()
            if command == "close":
                connection.send(("ok", None))
                break
            if command == "reset":
                hp, scenario, seed = payload
                obs, info = env.reset(seed=seed, options={"starting_hp": hp, "scenario_id": scenario})
                done = False
            elif command == "step":
                obs, _, terminated, truncated, info = env.step(payload)
                done = terminated or truncated
            else:
                raise ValueError(command)
            connection.send(("ok", (obs, info["action_mask"], done,
                                     row_from_info(info) if done else None)))
    except (EOFError, BrokenPipeError):
        pass
    except BaseException:
        connection.send(("error", traceback.format_exc()))
    finally:
        env.close()
        connection.close()


class ParallelHPEvaluator:
    """Reusable native simulators; each reset still creates a fresh native run.

    Scalar inference preserves the old single-observation prediction path.
    Batched inference is explicit: fixed synchronous scheduling is deterministic,
    but floating-point GEMMs may change near-tied argmax across batch sizes.
    """
    def __init__(self, workers=4, inference="scalar", *, scenarios=HALLWAY_SCENARIOS,
                 max_decisions=2000, max_combat_turns=200):
        if workers < 1 or inference not in ("scalar", "batch"):
            raise ValueError("Invalid evaluation worker count/inference mode")
        self.scenarios = tuple(scenarios)
        self.inference = inference
        self.connections, self.processes = [], []
        start = perf_counter()
        context = mp.get_context("spawn")
        try:
            for _ in range(workers):
                parent, child = context.Pipe()
                process = context.Process(target=_worker, args=(child,
                    dict(max_decisions=max_decisions, max_combat_turns=max_combat_turns), self.scenarios), daemon=True)
                process.start()
                child.close()
                self.connections.append(parent)
                self.processes.append(process)
            # The first evaluation includes pending worker imports/startup.
            self._ready = False
        except BaseException:
            self.close()
            raise
        self.startup_dispatch_seconds = perf_counter() - start

    def _receive(self, index):
        status, result = self.connections[index].recv()
        if status != "ok":
            raise RuntimeError(f"Evaluation worker failed:\n{result}")
        return result

    def close(self):
        # terminate only owned processes if an evaluation failed mid-protocol.
        for connection, process in zip(self.connections, self.processes):
            if process.is_alive():
                try: connection.send(("close", None))
                except (EOFError, BrokenPipeError, OSError): pass
        for connection, process in zip(self.connections, self.processes):
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
            connection.close()
        self.connections, self.processes = [], []

    def evaluate(self, model, seeds, *, directory, tag, hp_levels=HP_LEVELS):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        paths = [directory / f"{tag}{suffix}" for suffix in (".json", ".monitor.csv")]
        if any(p.exists() for p in paths):
            raise FileExistsError(tag)
        jobs = [(hp, s.scenario_id, int(seed)) for hp in hp_levels for s in self.scenarios for seed in seeds]
        if not jobs:
            raise ValueError("Empty validation panel")
        start, wall_start = perf_counter(), time()
        pending = iter(enumerate(jobs))
        active, results, hashes, finished_times = {}, {}, {}, {}
        states = {}
        for worker in range(min(len(jobs), len(self.connections))):
            index, job = next(pending)
            active[worker] = index
            hashes[index] = hashlib.sha256()
            self.connections[worker].send(("reset", job))
        model_seconds = 0.0
        if self.inference == "scalar":
            # Advance each simulator as soon as it is ready. A slow native reset
            # must not stall the other workers behind a synchronous step barrier.
            # Job assignment timing can vary; every job has its own explicit seed
            # and singleton inference, and output is restored to canonical order.
            while active:
                ready = wait([self.connections[w] for w in active])
                for worker in sorted(w for w in active if self.connections[w] in ready):
                    state = self._receive(worker)
                    if state[2]:
                        index = active[worker]
                        results[index] = dict(state[3], action_sha256=hashes[index].hexdigest())
                        finished_times[index] = perf_counter() - start
                        job = next(pending, None)
                        if job is None:
                            del active[worker]
                        else:
                            index, specification = job
                            active[worker] = index
                            hashes[index] = hashlib.sha256()
                            self.connections[worker].send(("reset", specification))
                    else:
                        before = perf_counter()
                        action = int(model.predict(state[0], action_masks=state[1], deterministic=True)[0])
                        model_seconds += perf_counter() - before
                        if not state[1][action]: raise AssertionError("Evaluation action violates mask")
                        hashes[active[worker]].update(action.to_bytes(2, "little"))
                        self.connections[worker].send(("step", action))
        else:
            for worker in active:
                states[worker] = self._receive(worker)
        while active:
            workers = sorted(active)
            before = perf_counter()
            if self.inference == "batch":
                actions, _ = model.predict(np.stack([states[w][0] for w in workers]),
                    action_masks=np.stack([states[w][1] for w in workers]), deterministic=True)
                actions = [int(a) for a in actions]
            else:
                actions = [int(model.predict(states[w][0], action_masks=states[w][1], deterministic=True)[0]) for w in workers]
            model_seconds += perf_counter() - before
            for worker, action in zip(workers, actions):
                if not states[worker][1][action]:
                    raise AssertionError("Evaluation action violates mask")
                hashes[active[worker]].update(int(action).to_bytes(2, "little"))
                self.connections[worker].send(("step", action))
            resets = []
            for worker in workers:
                state = self._receive(worker)
                if state[2]:
                    index = active[worker]
                    results[index] = dict(state[3], action_sha256=hashes[index].hexdigest())
                    finished_times[index] = perf_counter() - start
                    job = next(pending, None)
                    if job is None:
                        del active[worker]
                        del states[worker]
                    else:
                        index, specification = job
                        active[worker] = index
                        hashes[index] = hashlib.sha256()
                        self.connections[worker].send(("reset", specification))
                        resets.append(worker)
                else:
                    states[worker] = state
            for worker in resets:
                states[worker] = self._receive(worker)
        seconds = perf_counter() - start
        rows = [results[index] for index in range(len(jobs))]
        by_type = summarize(rows, ("encounter_type", "starting_hp"))
        report = dict(evaluation_version=EVALUATION_VERSION, inference=self.inference,
            workers=len(self.connections), seeds=list(seeds), hp_levels=hp_levels,
            seconds=seconds, model_inference_seconds=model_seconds,
            startup_included=not self._ready, episodes=rows, by_type_hp=by_type,
            by_group_hp=summarize(rows, ("group", "starting_hp")),
            by_encounter_hp=summarize(rows, ("encounter_type", "scenario", "starting_hp")),
            selection_metric="macro win rate over balanced hallway encounter x HP cells",
            macro_win_rate=float(np.mean([r["win_rate"] for r in by_type])))
        self._ready = True
        with paths[0].open("x", encoding="utf-8") as stream: json.dump(report, stream, indent=2)
        with paths[1].open("x", encoding="utf-8", newline="") as stream:
            stream.write("#" + json.dumps(dict(t_start=wall_start, env_id=None)) + "\n")
            writer = csv.writer(stream)
            writer.writerow(("r", "l", "t", "seed", "scenario", "starting_hp"))
            for index in sorted(finished_times, key=finished_times.get):
                row = rows[index]
                writer.writerow((1 if row["win"] else -1, row["decisions"], finished_times[index],
                                 row["seed"], row["scenario"], row["starting_hp"]))
        return report
