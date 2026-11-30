"""Short frozen validation benchmarks and serial/parallel action parity checks."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from sts2_env.gym_env.hp_curriculum import (
    VALIDATION_SEEDS, evaluate_hp_panel, load_continuation, prepare_output, source_hashes,
)
from sts2_env.gym_env.hp_parallel_evaluation import ParallelHPEvaluator


class RecordingPolicy:
    def __init__(self, model):
        self.model, self.actions = model, []

    def predict(self, *args, **kwargs):
        result = self.model.predict(*args, **kwargs)
        self.actions.append(int(result[0]))
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-seeds", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.validation_seeds <= 20 or args.repeats < 1: parser.error("Invalid benchmark size")
    torch.set_num_threads(1)
    before = source_hashes(args.source)
    output = prepare_output(args.output, args.source)
    model = load_continuation(args.source / "final_model.zip", None, 1)
    seeds = VALIDATION_SEEDS[:args.validation_seeds]
    reference, timings, action_reference = None, [], None
    historical = json.loads((args.source / "validation/validation_100352_final.json").read_text())
    historical_rows = {(r["seed"], r["starting_hp"], r["scenario"]): r for r in historical["episodes"]}
    for name, workers, inference in (("legacy", 0, "scalar"), ("parallel2", 2, "scalar"),
                                     ("parallel4", 4, "scalar"), ("batch4", 4, "batch")):
        evaluator = ParallelHPEvaluator(workers, inference) if workers else None
        try:
            for repeat in range(args.repeats):
                recorder = RecordingPolicy(model) if not workers else model
                start = perf_counter()
                if evaluator:
                    report = evaluator.evaluate(recorder, seeds, directory=output, tag=f"{name}_{repeat}")
                else:
                    report = evaluate_hp_panel(recorder, seeds, directory=output, tag=f"{name}_{repeat}")
                seconds = perf_counter() - start
                rows = report["episodes"]
                if not workers:
                    offset = 0
                    for row in rows:
                        digest = hashlib.sha256()
                        for action in recorder.actions[offset:offset + row["decisions"]]:
                            digest.update(action.to_bytes(2, "little"))
                        row["action_sha256"] = digest.hexdigest()
                        offset += row["decisions"]
                if reference is None: reference = rows
                parity = rows == reference
                if inference == "scalar": assert parity, "Scalar evaluator changed episode/actions"
                historical_parity = all({k:v for k,v in r.items() if k != "action_sha256"} ==
                    historical_rows[(r["seed"], r["starting_hp"], r["scenario"])] for r in rows)
                if inference == "scalar": assert historical_parity, "Historical metrics changed"
                timings.append(dict(mode=name, repeat=repeat, seconds=seconds, episodes=len(rows),
                    action_and_metrics_equal=parity, historical_metrics_equal=historical_parity,
                    inference_seconds=report.get("model_inference_seconds")))
                print(json.dumps(timings[-1]), flush=True)
        finally:
            if evaluator: evaluator.close()
    assert before == source_hashes(args.source)
    with (output / "benchmark.json").open("x") as stream:
        json.dump(dict(timings=timings, source_unchanged=True, source_sha256=before,
            benchmark_seeds=seeds, assessment_used=False), stream, indent=2)


if __name__ == "__main__": main()
