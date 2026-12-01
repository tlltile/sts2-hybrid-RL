# Reproduce the project

The [five-page report](../report/EE6885_Final_Report.pdf) and [two-page appendix](../report/EE6885_Supplementary_Appendix.pdf) describe an individual research project on Ironclad A0 Act 1. The student implemented hybrid dispatch, candidate-aware Card PPO, complete-episode credit accounting and controlled experiments on the inherited simulator. The three predefined Card PPO roots cleared 10, 2 and 8 of 100 paired origins; both controls cleared 4. No Holm-corrected comparison established superiority.

## Workflow A: saved statistics

From the repository root, Python 3.12 and Git suffice:

```powershell
python -I -B tools/reproduce_statistics.py
python -I -B tools/verify_package.py
python -I -B tools/static_dependencies.py
python -I -B tools/verify_migration.py --git-baseline
```

Expected: statistics include the counts above, the HP gain of 4.02778 percentage points and diversity totals 33/384 versus 27/384; package/migration checks print `PASS`, and static analysis reports no missing local import modules. The migration command needs the original Git history, so use a full clone rather than a source ZIP.

The standard-library driver retains explicitly labeled Card bootstrap intervals. To recompute the original 10,000 conditional resamples, use an environment with NumPy:

```powershell
python -I -B reproduce_results.py
```

Expected root-mean difference: +2.66667 percentage points against either control. Conditional intervals are [-1.33333, 6.0] and [-1.0, 6.0] percentage points. These condition on the three fitted learners. Training diagnostics are recomputed from update rows; final critic metrics remain saved summaries, not a fresh prediction pass. No model or gameplay is needed for Workflow A.

## Workflow B: trained-agent demonstration

All four models loaded on CPU and a two-card-decision root-1 demonstration passed in the retained Windows environment on 30 November 2026. This is not a complete-episode, evaluation-panel or training reproduction. Use a separate local copy of this source tree for runtime assets. Supply all four checkpoint files at the paths in [models.json](../models.json), the exact `docs/CARDS_REFERENCE.md`, and the 579 matching C# Card Reference files in a separate local directory. [External asset identities](../provenance/external_assets.json) preserve file hashes and byte lengths; [frozen_source.json](../frozen_source.json) pins each reference file. A qualified local cache is an alternative to the C# corpus, but does not eliminate the Markdown requirement. Do not regenerate or normalize these inputs.

A Windows x64 / Python 3.12 environment matching the recorded dependencies is required. An existing matching environment can be used. For a new environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-frozen.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

Fresh dependency resolution and installation have not been tested in this audit; the CUDA Torch wheel is large. See [environment details](environment.md). After installation and asset placement, with that environment active:

```powershell
python -B -c "import run_agent; run_agent.verify_sources(); print('Frozen source bytes verified')"
python -B run_agent.py --verify-models
$env:STS2_CARD_REFERENCE = (Resolve-Path '.\decompiled\MegaCrit.Sts2.Core.Models.Cards').Path
python -B run_agent.py --root 1 --seed 42 --action-seed 42 --max-card-decisions 2
```

Set the environment variable to the actual supplied corpus directory if it is elsewhere. The first command only hashes the 242 source/resource entries. `--verify-models` **loads** Combat V1 and all three Card roots and checks interfaces, tensor hashes and training provenance; expected JSON has `status: verified`. It also requires the reference Markdown because source checks run first. It does not need the C# corpus until gameplay.

The final command samples the frozen root-1 Card policy, uses masked deterministic Combat V1 and fixed Arm D, and stops after at most two card decisions. JSON reports the root, picks, controller sources and an actual terminal outcome or `demo_cutoff`. The recorded check picked HOWL_FROM_BEYOND and STOMP, executing 46 native decisions (41 Combat V1 and three route decisions between the learned card choices), then stopped at floor 3 with HP 53. A cutoff and boss entry are not boss clears; success is `outcome: boss_clear`. Roots 2 and 3 are equally retained, not retrospectively ranked. A complete development episode would be a separate, longer check.

Keep default development seed 42. Non-default seeds need the withheld `development_origins.json` and existing launcher restrictions. No allowlist is needed for 42. Never reopen protected assessment seeds or the opened final panel. A development demonstration supplies functional evidence, not an independent performance estimate. The reference-free option cannot establish the frozen simulator's fidelity and is not this workflow.

Provide excluded assets through a private course file channel or access-controlled folder, subject to applicable rights, with this relative layout and the pinned metadata. Include all three Card roots. Verify the recipient can access the files; a local path on the author's workstation is insufficient. No checkpoints or game-derived resources are uploaded by these instructions.

## Workflow C: historical training and evaluation

Source entry points include `scripts/train_combat_hp.py`, `scripts/train_card_ppo.py`, `scripts/compact_ppo.py` and the [origin-diversity package](../experiments/origin_diversity/). These are not complete historical run recipes. Exact reruns require each study's original source revision, manifests, role/RNG ledgers, reference inputs, initialization and optimizer checkpoints, and recorded dependency environment. The public source snapshot alone cannot reconstruct them.

Original sealed source hashes intentionally reject the public LF-normalized source in some historical admission paths. Do not rebind those guards or reuse consumed final panels. Recover saved summaries through Workflow A; arrange the necessary original artifacts separately if deeper grading inspection is requested. No new training is needed to support the report's bounded negative findings, and no verified implementation defect currently justifies changing them.
