"""Recompute final-report Tables 1–3 from the saved, compact evidence."""
import importlib.util
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev

SCRIPT = Path(__file__).resolve().parent / "reproducibility/saved_statistics/reproduce.py"
spec = importlib.util.spec_from_file_location("phase9c_reproduce", SCRIPT)
evidence = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evidence)


def wilson(wins, n):
    z = 1.959963984540054
    p = wins / n
    center = p + z*z/(2*n)
    radius = z*sqrt(p*(1-p)/n + z*z/(4*n*n))
    scale = 1 + z*z/n
    return [(center-radius)/scale, (center+radius)/scale]


def hp_curriculum():
    per_hp = {}
    per_root = {}
    counts = {(r["arm"], int(r["seed"]), int(r["starting_hp"])):
              (int(r["wins"]), int(r["n"])) for r in evidence.table("hp_per_seed.csv")}
    rows = evidence.table("hp_paired_by_hp.csv")
    evidence.require(len(rows) == 9 and len(counts) == 18, "Incomplete HP panel")
    for row in rows:
        root, hp, n = (int(row[key]) for key in ("seed", "starting_hp", "n"))
        control, curriculum, control_only, curriculum_only, both, neither = (
            int(row[key]) for key in ("control_wins", "curriculum_wins", "control_only_wins",
                                       "curriculum_only_wins", "both_win", "neither_win"))
        evidence.require(control == control_only + both and curriculum == curriculum_only + both
                         and n == both + neither + control_only + curriculum_only
                         and counts["control", root, hp] == (control, n)
                         and counts["curriculum", root, hp] == (curriculum, n),
                         "HP paired marginal mismatch")
        delta = 100 * (curriculum - control) / n
        evidence.require(isclose(delta, float(row["win_rate_difference_pp"])), "HP delta mismatch")
        per_hp.setdefault(hp, []).append(delta)
        per_root.setdefault(root, []).append((control, curriculum, n))
    totals = {root: [sum(c) for c in zip(*cells)] for root, cells in per_root.items()}
    effects = [100*(b-a)/n for a,b,n in totals.values()]
    return dict(root_control_curriculum_n=totals, mean_paired_pp=mean(effects),
                sample_sd_pp=stdev(effects),
                mean_paired_pp_by_hp={hp: mean(xs) for hp, xs in per_hp.items()})


def arm_intervals():
    result = {}
    for row in evidence.table("phase7h_arms.csv"):
        n, clears, entries = (int(row[key]) for key in ("n", "boss_clears", "boss_entries"))
        intervals = {}
        for name, wins, denom, key in (("clear", clears, n, ""),
                                        ("entry", entries, n, "entry_"),
                                        ("conditional_clear", clears, entries, "conditional_")):
            interval = wilson(wins, denom)
            evidence.require(all(isclose(v, float(row[f"{key}wilson95_{bound}"]))
                                 for v, bound in zip(interval, ("low", "high"))), "Wilson mismatch")
            intervals[name] = interval
        result[row["arm"]] = intervals
    return result


def conditional_intervals(comparisons):
    import numpy as np

    payload = evidence.read("phase7h_clear_vectors.json")
    vectors = {arm: np.array(values, dtype=float) for arm, values in payload["arm_vectors"].items()}
    indices = np.random.default_rng(int(payload["statistical_resampling_key"], 16)).integers(
        0, 100, size=(10000, 100))
    for row in comparisons:
        delta = vectors[row["root"]] - vectors[row["comparator"]]
        evidence.require(int((delta > 0).sum()) == int(row["gained"])
                         and int((delta < 0).sum()) == int(row["lost"]), "Anonymized pairing mismatch")
        interval = np.quantile(delta[indices].mean(axis=1), [.025, .975])
        evidence.require(np.allclose(interval, [float(row["bootstrap95_low"]),
                                                float(row["bootstrap95_high"])]), "Paired bootstrap mismatch")
    output = {}
    for row in evidence.table("phase7h_root_mean_sensitivity.csv"):
        control = row["comparator"]
        delta = np.stack([vectors[f"scratch_g1_r{r}"] - vectors[control] for r in (1, 2, 3)])
        interval = np.quantile(delta.mean(axis=0)[indices].mean(axis=1), [.025, .975])
        evidence.require(np.allclose(interval, [float(row["conditional_origin_bootstrap95_low"]),
                                                float(row["conditional_origin_bootstrap95_high"])]),
                         "Conditional joint-origin bootstrap mismatch")
        output[control] = interval.tolist()
    return output


def main():
    verified = evidence.verify_manifest()
    base = evidence.reproduce()
    table2 = dict(**base["phase7h"], wilson95=arm_intervals(),
                  comparisons=evidence.table("phase7h_paired.csv"),
                  conditional_origin_bootstrap95=conditional_intervals(evidence.table("phase7h_paired.csv")))
    print(json.dumps(dict(verified_files=verified, table1=hp_curriculum(), table2=table2,
                          table3=base["phase8"]), indent=2))


if __name__ == "__main__":
    main()
