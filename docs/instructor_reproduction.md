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

All four models loaded on CPU and a two-card-decision root-1 demonstration passed in the retained Windows environment. This is not a complete-episode, evaluation-panel or training reproduction. The practical sequence is: clone, install the recorded environment, download all four public inference derivatives, prepare matching local references, verify, run the bounded demonstration, and recover statistics through Workflow A. [Checkpoint delivery](checkpoints.md) explains the tensor-only formats and [v1.0.0-course-final Release](https://github.com/tlltile/sts2-hybrid-RL/releases/tag/v1.0.0-course-final). [Reference setup](reference_setup.md) generates the exact Markdown and a verified cache locally without distributing game source.

A Windows x64 / Python 3.12 environment matching the recorded dependencies is required. An existing matching environment can be used. For a new environment (complete-runtime installation remains unverified):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-frozen.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

The CUDA Torch wheel is large and recorded versions may require the matching wheel source. See [environment details](environment.md); do not silently substitute versions. After installation, with that environment active, verify supplied checkpoints and prepare references from your matching local extraction:

```powershell
python -I -B tools/checkpoints.py download
python -I -B tools/checkpoints.py verify
python -I -B tools/setup_references.py --decompiled .\local_runs\decompiled --output .\local_runs\reference_setup --install
python -B -c "import run_agent; run_agent.verify_sources(); print('Frozen source bytes verified')"
python -B run_agent.py --verify-models --model-format public
python -B run_agent.py --model-format public --root 1 --seed 42 --action-seed 42 --max-card-decisions 2 --card-reference-cache .\local_runs\reference_setup\local-reference-cache.json
```

Use the actual local extraction root if it is elsewhere; it must match all 579 Card identities. The source-only command hashes all 245 source/resource entries (the original 242 plus the current distribution loader and model-metadata bindings) after Markdown installation. `--verify-models` **loads** Combat V1 and all three Card roots and checks interfaces, tensor hashes and training provenance; expected JSON has `status: verified`. It requires exact Markdown because source checks run first. Cache mode does not need C# files at runtime once preparation is complete. Raw-reference mode is still available through --card-reference followed by the matching Card directory.

The final command samples the frozen root-1 Card policy, uses masked deterministic Combat V1 and fixed Arm D, and stops after at most two card decisions. JSON reports the root, picks, controller sources and an actual terminal outcome or `demo_cutoff`. The recorded check picked HOWL_FROM_BEYOND and STOMP, executing 46 native decisions (41 Combat V1 and three route decisions between the learned card choices), then stopped at floor 3 with HP 53. A cutoff and boss entry are not boss clears; success is `outcome: boss_clear`. Roots 2 and 3 are equally retained, not retrospectively ranked. A complete development episode would be a separate, longer check.

Keep default development seed 42. Non-default seeds need the withheld `development_origins.json` and existing launcher restrictions. No allowlist is needed for 42. Never reopen protected assessment seeds or the opened final panel. A development demonstration supplies functional evidence, not an independent performance estimate. The reference-free option cannot establish the frozen simulator's fidelity and is not this workflow.

The downloader retrieves all three roots and Combat V1 from the exact Release tag and checks their recorded bytes before installation. Reference outputs remain local game-derived data; use the supported local-generation procedure rather than publishing decompiled source. The saved-statistics workflow needs neither the models nor external reference inputs.

## Workflow C: historical training and evaluation

Source entry points include `scripts/train_combat_hp.py`, `scripts/train_card_ppo.py`, `scripts/compact_ppo.py` and the [origin-diversity package](../experiments/origin_diversity/). These are not complete historical run recipes. Exact reruns require each study's original source revision, manifests, role/RNG ledgers, reference inputs, initialization and optimizer checkpoints, and recorded dependency environment. The public source snapshot alone cannot reconstruct them.

Original sealed source hashes intentionally reject the public LF-normalized source in some historical admission paths. Do not rebind those guards or reuse consumed final panels. Recover saved summaries through Workflow A; arrange the necessary original artifacts separately if deeper grading inspection is requested. No new training is needed to support the report's bounded negative findings, and no verified implementation defect currently justifies changing them.
