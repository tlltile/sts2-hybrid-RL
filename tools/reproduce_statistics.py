"""Verify and recover saved results only. No project, simulator or policy imports."""
from pathlib import Path
import csv
import importlib.util
import json
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("saved_tables", ROOT / "reproduce_results.py")
tables = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tables)


def main():
    verified = tables.evidence.verify_manifest()
    base = tables.evidence.reproduce()
    with (ROOT / "reporting/training_updates.csv").open(encoding="utf-8", newline="") as f:
        updates = list(csv.DictReader(f))
    expected = json.loads((ROOT / "reporting/training_summary.json").read_text(encoding="utf-8"))
    training = []
    for root in (1, 2, 3):
        rows = sorted((r for r in updates if int(r["root"]) == root), key=lambda r: int(r["update"]))
        assert [int(r["update"]) for r in rows] == list(range(1, 33))
        assert sum(int(r["completed_episodes"]) for r in rows) == 2048
        assert all(int(r["completed_episodes"]) == 64 for r in rows)
        blocks = {}
        for name, block in (("first8", rows[:8]), ("last8", rows[-8:])):
            blocks[name] = {
                "mean_terminal_return": mean(float(r["mean_terminal_return"]) for r in block),
                "entropy": mean(float(r["entropy"]) for r in block),
                "critic_loss": mean(float(r["critic_loss"]) for r in block),
                "approx_kl": mean(float(r["approx_kl"]) for r in block),
                "skip_share": sum(int(r["skip_count"]) for r in block) / sum(int(r["card_transitions"]) for r in block),
            }
            saved = expected[root - 1][name]
            for key in ("mean_terminal_return", "entropy", "critic_loss", "approx_kl"):
                assert abs(blocks[name][key] - float(saved[key])) < 1e-12
            assert abs(blocks[name]["skip_share"] - saved["skip_count"] / saved["card_transitions"]) < 1e-12
        nulls = [int(r["update"]) for r in rows if not r["explained_variance_preupdate"]]
        assert nulls == ([4, 6, 30] if root == 2 else [])
        training.append(dict(root=root, episodes=2048, clears=sum(int(r["boss_clears"]) for r in rows),
                             median_preupdate_ev=median(float(r["explained_variance_preupdate"]) for r in rows if r["explained_variance_preupdate"]),
                             undefined_ev_updates=nulls, blocks=blocks))
    with (ROOT / "reporting/final_values.csv").open(encoding="utf-8", newline="") as f:
        retained_critic = list(csv.DictReader(f))
    result = dict(
        scope="Saved statistics only; no new evaluation or causal/convergence claim",
        verified_files=verified,
        hp_curriculum_recomputed=tables.hp_curriculum(),
        independent_card_recomputed=dict(**base["phase7h"], wilson95=tables.arm_intervals()),
        diversity_recomputed=base["phase8"],
        training_diagnostics_recomputed=training,
        phase7h_conditional_intervals_retained=tables.evidence.table("phase7h_root_mean_sensitivity.csv"),
        final_critic_metrics_retained=retained_critic,
        interval_boundary="Phase 7H intervals retained here; optional NumPy reproduce_results.py recomputes original 10,000 resamples. Diversity interval recomputed by exact histogram convolution.",
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
